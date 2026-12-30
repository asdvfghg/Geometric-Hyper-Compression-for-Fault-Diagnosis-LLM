"""Decode packed GeoHC tensors directly into a dense report model."""
from pathlib import Path

import torch
from safetensors import safe_open

from .decode import decode_param_type_1, decode_param_type_2, restore_from_uint8_tensor


def unpack_chunk(data, offset, length, width, padding, device):
    start = padding + offset * width
    first, skip = divmod(start, 8)
    end = (start + length * width + 7) // 8
    raw = data[first:end].to(device)
    shifts = torch.arange(7, -1, -1, device=device)
    bits = ((raw[:, None] >> shifts) & 1).flatten()
    codes = bits[skip:skip + length * width].view(length, width)
    return (codes << torch.arange(width - 1, -1, -1, device=device)).sum(1)


@torch.no_grad()
def reconstruct(model, path, chunk_pairs=4096):
    """Use chunk_pairs=None for whole-tensor decoding on a large device."""
    if chunk_pairs is not None and chunk_pairs <= 0:
        raise ValueError("chunk_pairs must be positive")
    targets = model.state_dict()
    device = next(model.parameters()).device
    with safe_open(path, framework="pt", device="cpu") as src:
        names = {key.removesuffix(".load_type") for key in src.keys() if key.endswith(".load_type")}
        missing = targets.keys() - names
        if missing == {"lm_head.weight"} and model.config.tie_word_embeddings:
            targets.pop("lm_head.weight")
        if set(targets) != names:
            raise ValueError(f"Weight names differ: {set(targets) ^ names}")
        for name, target in targets.items():
            def get(key):
                return src.get_tensor(f"{name}.{key}")

            kind = int(get("load_type"))
            if kind == 0:
                target.copy_(get("origin_param"))
                continue
            if kind not in (1, 2):
                raise ValueError(f"Unsupported coding type for {name}: {kind}")
            aux = {key: get(key).to(device) for key in ("center_node", "farthest_node", "U", "K", "if_padding")}
            aux.update(rect_l=src.get_tensor("rect_l").to(device),
                       num_inner_list=src.get_tensor("num_inner_list").to(device),
                       original_shape=tuple(get("original_shape").tolist()))
            data = get("encoded_index")
            width, padding = int(get("uint_i")), int(get("padding_bits"))
            count, remainder = divmod(data.numel() * 8 - padding, width)
            if remainder or 2 * count != target.numel() + int(get("if_padding")):
                raise ValueError(f"Invalid packed length for {name}")
            if chunk_pairs is None:
                codes = restore_from_uint8_tensor(data.to(device), width, padding)
                decoded = (decode_param_type_1(codes, aux, device) if kind == 1 else
                           decode_param_type_2(codes, aux, device, "standard"))
                target.copy_(decoded)
                continue
            aux["if_padding"] = torch.zeros_like(aux["if_padding"])
            for offset in range(0, count, chunk_pairs):
                length = min(chunk_pairs, count - offset)
                codes = unpack_chunk(data, offset, length, width, padding, device)
                aux["original_shape"] = (2 * length,) if kind == 1 else (length, 2)
                pairs = (decode_param_type_1(codes, aux, device) if kind == 1 else
                         decode_param_type_2(codes, aux, device, "standard"))
                dest = target.view(-1)[2 * offset:2 * (offset + length)]
                dest.copy_(pairs.flatten()[:dest.numel()])
    if "lm_head.weight" in missing:
        model.tie_weights()
        if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
            raise RuntimeError("Failed to restore tied embeddings")
    return model


def load_report_model(directory, device, chunk_pairs=4096):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    directory = Path(directory)
    skeleton = directory / "bearllm_skeleton"
    tokenizer = AutoTokenizer.from_pretrained(skeleton, local_files_only=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    config = AutoConfig.from_pretrained(skeleton, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    # Rotary frequencies are non-persistent buffers and are absent from the archive.
    # Preserve their initialized values across to_empty(), which also clears buffers.
    buffers = dict(model.named_buffers())
    model.to_empty(device=device)
    for name, target in model.named_buffers():
        target.copy_(buffers[name])
    reconstruct(model, directory / "hyper_model.safetensors", chunk_pairs)
    return model.eval(), tokenizer
