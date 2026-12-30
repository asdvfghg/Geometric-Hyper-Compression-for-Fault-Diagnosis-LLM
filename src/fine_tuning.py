import os
import torch
from src.hyper_config import QWEN_WEIGHTS, env
from torch import nn
from transformers import AutoModelForCausalLM, AutoConfig
import numpy as np
from models.FCN import FeatureEncoder
from functions.mbhm import CorpusDataset


# Environment variables win over .env so that a different backbone / adapter
# directory can be selected per run (e.g. QWEN_WEIGHTS=... LLM_HIDDEN_SIZE=896).
qwen_weights = QWEN_WEIGHTS
bearllm_weights = os.environ.get('BEARLLM_WEIGHTS') or env.get('BEARLLM_WEIGHTS', 'runs/pretrain')
fcn_weights = f'{bearllm_weights}/fcn'
l3_weights = f'{bearllm_weights}/l3.npy'
align_weights = f'{bearllm_weights}/align.pth'
adapter_weights = f'{bearllm_weights}/vibration_adapter.pth'

description_len = 5
llm_hidden_size = 1536
signal_token_id = 151925
m = [4**4, 4**3, 4**2, 4**1, 1]

class HyperParameters:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


description_tokens = [
    [220, 220, 220, 58780, 62890],
    [57024, 220, 36356, 21525, 59149],
    [68623, 349, 36356, 21525, 59149],
    [1514, 19289, 36356, 21525, 59149],
    [57024, 220, 12836, 220, 59149],
    [68623, 349, 12836, 220, 59149],
    [1514, 19289, 12836, 220, 59149],
    [57024, 220, 55197, 21525, 59149],
    [68623, 349, 55197, 21525, 59149],
    [1514, 19289, 55197, 21525, 59149]
]

sys_prompt = ("As an expert in bearing fault diagnosis with extensive knowledge in mechanical engineering and failure "
              "analysis, you can assess the state of bearings. Typically, bearing states are categorized as ["
              "Fault-Free, Minor Inner Ring Fault, Moderate Inner Ring Fault, Severe Inner Ring Fault, Minor Ball "
              "Fault, Moderate Ball Fault, Severe Ball Fault, Minor Outer Ring Fault, Moderate Outer Ring Fault, "
              "Severe Outer Ring Fault]. Based on the description of the bearing state, answer my questions.")


def initialize_l3_weight():
    llm = AutoModelForCausalLM.from_pretrained(qwen_weights)
    embedding = llm.get_input_embeddings()
    tokens = torch.tensor(description_tokens)
    embeds = embedding(tokens).to(torch.float32).detach().cpu().numpy()
    np.save(l3_weights, embeds)
    return embeds


def load_l3_weight():
    if not os.path.exists(l3_weights):
        return initialize_l3_weight()
    return np.load(l3_weights)


class AlignmentLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(128 * 47, 128)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(128, 10)
        self.softmax = nn.Softmax(dim=1)
        self.linear3 = nn.Linear(10, description_len*llm_hidden_size)

    def forward(self, x):
        x = x.view(-1, 47 * 128) # channel:47, len:128
        x = self.linear1(x) # [batch_size, 128]
        x = self.relu(x)
        x = self.linear2(x) # [batch_size, 10]
        x = self.softmax(x)
        x = self.linear3(x) # [batch_size, description_len*llm_hidden_size]
        x = x.reshape(x.size(0), description_len, llm_hidden_size) # [batch_size, description_len, llm_hidden_size]
        x = x.to(torch.bfloat16)
        return x

    def load_default(self):
        classifier_weights = torch.load(f'{fcn_weights}/classifier.pth', map_location='cpu')
        self.linear1.weight.data = classifier_weights['linear1.weight']
        self.linear1.bias.data = classifier_weights['linear1.bias']
        self.linear2.weight.data = classifier_weights['linear2.weight']
        self.linear2.bias.data = classifier_weights['linear2.bias']
        l3_weight = load_l3_weight()
        l3_weight = torch.from_numpy(l3_weight)
        l3_weight = l3_weight.reshape(l3_weight.size(0), -1)
        self.linear3.weight.data = l3_weight.T
        self.linear3.bias.data = torch.zeros(l3_weight.size(1))

    def save_weights(self):
        torch.save(self.state_dict(), align_weights)

    def load_weights(self, map_location='cpu'):
        self.load_state_dict(torch.load(align_weights, map_location=map_location))


@torch.no_grad()
def decode_sample_id(signal_ids_tensor):
    """
    解码样本ID
    输入大小 [batch_size, description_len]
    输出大小 [batch_size]
    """
    signal_ids_tensor = signal_ids_tensor.view(-1, 5) # [batch_size, 5]
    signal_ids_tensor = signal_ids_tensor - signal_token_id
    m_t = torch.tensor(m).unsqueeze(0).to(signal_ids_tensor.device)  # [1, 5]
    signal_ids = signal_ids_tensor * m_t
    return signal_ids.sum(dim=1) # [batch_size]


class IdConverter:
    def __init__(self, train_mode=True):
        self.hp = HyperParameters()

        self.dataset = None
        if train_mode:
            self.dataset = CorpusDataset()

    @torch.no_grad()
    def get_signal(self, signal_ids_tensor, train_mode=True):
        # signal_ids_tensor is tensor [batch_size*description_len]
        res = []
        if train_mode:
            sample_ids = decode_sample_id(signal_ids_tensor)
            for sample_id in sample_ids:
                sample_id, label_id, vib, instruction, response = self.dataset.__getitem__(sample_id)
                res.append(vib)
        else:
            raise ValueError("Signal tokens are supported only for instruction tuning")
        data = np.array(res)
        return torch.Tensor(data).to(self.hp.device).detach()

class AlignmentAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_encoder = FeatureEncoder()
        self.alignment_layer = AlignmentLayer()

    def forward(self, x):
        # x: [batch_size, 2, 24000]
        x = self.feature_encoder(x)
        return self.alignment_layer(x) # [batch_size, description_len, llm_hidden_size]

    def save_weights(self):
        torch.save(self.state_dict(), adapter_weights)

    def load_default(self):
        self.alignment_layer.load_default()
        self.feature_encoder.load_weights(fcn_weights)

    def load_weights(self, map_location='cpu'):
        if not os.path.exists(adapter_weights):
            self.load_default()
            self.save_weights()
        else:
            self.load_state_dict(torch.load(adapter_weights, map_location=map_location))


class ModifiedEmbedding(nn.Module):
    def __init__(self, embedding, train_mode=True):
        super().__init__()
        self.embedding = embedding
        self.adapter = AlignmentAdapter()
        self.adapter.load_weights()
        self.adapter.to(embedding.weight.device)
        self.signal_converter = IdConverter(train_mode=train_mode)

    def forward(self, x):
        if x.max() >= signal_token_id:
            # x: [batch_size, input_len]
            text_part = x[x < signal_token_id].detach() #[batch_size, text_len]
            signal_part = x[x >= signal_token_id].detach() # [batch_size, description_len]
            text_output = self.embedding(text_part) # [batch_size, text_len, llm_hidden_size]
            signal_output = self.signal_converter.get_signal(signal_part, self.training) # [batch_size, 2, 24000]
            signal_output = self.adapter(signal_output) # [batch_size, description_len, llm_hidden_size]
            output = torch.zeros(x.size(0), x.size(1), llm_hidden_size, dtype=torch.bfloat16).to(x.device)
            output[x < signal_token_id] = text_output
            output[x >= signal_token_id] = signal_output.reshape(x.size(0)*5, llm_hidden_size)
            return output
        else:
            return self.embedding(x)


def get_bearllm(train_mode=True):
    hp = HyperParameters()
    config = AutoConfig.from_pretrained(f'{qwen_weights}/config.json')
    model = AutoModelForCausalLM.from_pretrained(
        qwen_weights,
        torch_dtype="auto",
        trust_remote_code=True,
        config=config
    )
    model = model.to(hp.device)
    embedding = model.get_input_embeddings()
    mod_embedding = ModifiedEmbedding(embedding, train_mode=train_mode)
    model.set_input_embeddings(mod_embedding)
    return model


def mod_xt_for_qwen(xt):
    text_part1 = '<|im_start|>system\n' + sys_prompt + '\n<|im_end|><|im_start|>user\n' + xt.split('#state_place_holder#')[0]
    text_part2 = xt.split('#state_place_holder#')[1] + '<|im_end|>\n<|im_start|>assistant\n'
    return text_part1, text_part2


def collate_fn(batch):
    input_ids = torch.nn.utils.rnn.pad_sequence([x['input_ids'] for x in batch], batch_first=True,
                                                padding_value=0)
    attention_mask = torch.nn.utils.rnn.pad_sequence([x['attention_mask'] for x in batch], batch_first=True,
                                                     padding_value=0)
    labels = torch.nn.utils.rnn.pad_sequence([x['labels'] for x in batch], batch_first=True,
                                             padding_value=-100)
    return {
        'input_ids': input_ids.detach(),
        'attention_mask': attention_mask.detach(),
        'labels': labels.detach()
    }

def encode_sample_id(x):
    result = []
    remainder = x
    for i in range(len(m)):
        digit = remainder // m[i]
        result.append(digit)
        remainder %= m[i]
    return torch.tensor(result, dtype=torch.int)
