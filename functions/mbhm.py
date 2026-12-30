from pathlib import Path
import json
import h5pickle as h5py
import numpy as np
from src.hyper_config import MBHM_DATASET

class CorpusDataset:
    def __init__(self):
        self.vib_data = h5py.File(str(Path(MBHM_DATASET)/"data.hdf5"), 'r')['vibration']
        self.corpus = json.loads((Path(MBHM_DATASET)/"corpus.json").read_text())

    def __len__(self):
        return len(self.corpus)

    def __getitem__(self, idx):
        corpus_data = self.corpus[idx]
        sample_id = corpus_data['id']
        instruction = corpus_data['instruction']
        response = corpus_data['response']
        ref_id = corpus_data['ref_id']
        vib_id = corpus_data['vib_id']
        ref_data = self.vib_data[ref_id]
        vib_data = self.vib_data[vib_id]
        vib = np.array([vib_data, ref_data])
        label_id = corpus_data['label_id']
        return sample_id, label_id, vib,  instruction, response
