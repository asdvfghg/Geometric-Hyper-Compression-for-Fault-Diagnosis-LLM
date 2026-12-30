# Geometric Hyper-Compression for Fault Diagnosis LLMs

## 1. Overview

**Don't Fear Compression: A Lightweight and Deployable Multimodal Fault Diagnosis Large Language Model Empowered by Geometric Hyper-Compression**

Jing-Xiao Liao, Shaojun Nie, Ying Yan, Meiyan Zhang, and Chao He

### Abstract

Multimodal fault diagnosis large language models (FD-LLMs) unify vibration analysis with natural-language maintenance reporting, however, deploying them on edge hardware faces two obstacles: high decision latency when autoregressive decoding lies on the diagnostic path, and prohibitive weight storage and transient memory spikes during weight reconstruction. To resolve these bottlenecks, we propose a decoupled FD-LLM framework compressed with data-free Geometric Hyper-Compression (`GeoHC`). First, for the FD-LLM framework, a source-routed ensemble of multi-branch vibration experts processes time-domain, envelope-spectrum, and short-time Fourier transform representations to predict fault presence, bearing state, and severity level in milliseconds, while a deterministic interface writes those fixed predictions into a structured header and conditions four bounded calls to a task-adapted LLM backbone for report generation. Second, `GeoHC` encodes adjacent weight pairs directly from the weights into composite lattice-node and radial-shell indices, decoupling dynamic range from centroid resolution and yielding a tighter worst-case tensor MAE bound than both unclipped and clipped uniform scalar quantization under large outlier ranges. Paired with a chunk-wise streaming loader that decodes packed byte slices directly into preallocated dense BF16 parameters, `GeoHC` shrinks the complete pipeline to 0.995 GiB without calibration data, compressing the report backbone to 0.989 GiB (5.81×) and five vibration experts to 6.38 MiB (5.74×). We conduct experiments on the Multimodal Bearing Health Management (MBHM) datasets. The vibration experts achieve the highest mean accuracy among specialized classifiers, while the compressed pipeline preserves diagnostic accuracy on held-out runs at 14.9 ms/query on a server GPU—trading multi-class state accuracy. Under matched upstream decisions on 54 long-form reports, `GeoHC` achieves the highest whole-report advice coverage among compressed baselines. Finally, chunk-wise streaming cuts peak server loading memory by 85.7% with bit-identical weights and enables co-resident execution on an 8 GB NVIDIA Jetson Orin, averaging 40 ms for diagnosis and 22.16 s for complete reports. We have shared our code at <https://github.com/asdvfghg/Geometric-Hyper-Compression-for-Fault-Diagnosis-LLM.git> for readers' validation.

![Figure 1. Source-routed vibration experts, geometric compression, and decision-conditioned report generation on an edge device.](assets/Figure1.png)

**Figure 1.** Overall framework of the proposed method. [Vector PDF](assets/Figure1.pdf)

## 2. Code organization

| Path | Purpose |
| --- | --- |
| `infer.py` | Run a single vibration pair. Tasks (i) and (ii) return a decision. Tasks (iii) and (iv) also generate a report. |
| `models/FCN.py`, `models/multitask_fcn.py` | Time-domain encoder, envelope spectrum and STFT branches, feature fusion, and prediction heads. |
| `src/train_grouped_fcn.py`, `src/train_multitask_fcn.py` | Train the shared vibration encoder and source-specific experts. |
| `src/train_grouped_lora.py`, `src/fine_tuning.py`, `functions/mbhm.py` | Align vibration features with Qwen embeddings and tune the task adapter on the training queries. |
| `geohc/encode.py`, `geohc/decode.py`, `geohc/loading.py` | Encode weight pairs, reconstruct their coordinates, and load the report backbone in chunks. |
| `src/geohc_multitask.py`, `src/compress_report.py` | Compress an expert or merge and compress the locally trained Qwen backbone. |
| `src/report.py`, `src/audit.py`, `src/eval_reports.py` | Generate four sections under fixed state and risk predictions and audit the output. |
| `src/eval_domain_ensemble.py`, `src/benchmark_domain_ensemble.py` | Evaluate held-out decisions and time expert forwards on CUDA. |
| `splits/`, `src/group_split.py` | Run-group partition, full ten-state evaluation manifest, and split construction. |
| `weights/ensemble/`, `weights/SHA256SUMS` | Five packed experts, their reconstructed checkpoints, and integrity checks. |

## 3. How to run

Run the commands from the repository root in a Python 3.12 environment. CPU inference is sufficient for the expert-only example. For the full training and compression workflow, use a CUDA-capable GPU with BF16 support and a compatible PyTorch build. Train and compress on the server, then transfer the resulting report directory and the expert weights to the edge device.

```bash
git clone https://github.com/asdvfghg/Geometric-Hyper-Compression-for-Fault-Diagnosis-LLM.git
cd Geometric-Hyper-Compression-for-Fault-Diagnosis-LLM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

### Run the included experts

The following smoke test uses a synthetic waveform pair. It checks routing and inference without downloading MBHM or Qwen. Its prediction has no diagnostic significance.

```bash
python infer.py --synthetic-smoke --source XJTU --task ii --device cpu
```

For a real sample, supply a query and its healthy reference as one-dimensional arrays of 24,000 raw samples each. Supported sources are `XJTU`, `JUST`, and `PU`. The source determines which experts run. For the paper protocol, use the original sample length and avoid external spectral preprocessing.

```bash
python infer.py --source JUST --task i --query query.npy --reference reference.npy
```

The JSON output includes fault presence, the ten-class state, the four-level risk prediction, and probabilities. Task (i) selects the binary prediction. Task (ii) selects the state. Tasks (iii) and (iv) use the predicted state and risk for maintenance planning and risk assessment, respectively.

### Evaluate the held-out queries

Download the three MBHM files in [Dataset](#4-dataset). The supplied split keeps all ten states eligible. The command below evaluates all 109 queries using the included reconstructed experts. On the paper split, the reference counts are 63 correct task decisions and 94 correct risk predictions.

```bash
EXPERTS='XJTU=weights/ensemble/xjtu_warp_seed42+weights/ensemble/xjtu_warp_seed43+weights/ensemble/xjtu_warp_seed44,JUST=weights/ensemble/just_seed42,PU=weights/ensemble/pu_seed42'
python -m src.eval_domain_ensemble --split splits/full10.json \
  --dataset-dir data/mbhm_dataset --experts "$EXPERTS" --state-mode direct \
  --device cpu --tag geohc
```

For GPU timing, reuse the same `EXPERTS` variable. This benchmark times the routed expert forwards with inputs already on the GPU.

```bash
python -m src.benchmark_domain_ensemble --split splits/full10.json \
  --dataset-dir data/mbhm_dataset --experts "$EXPERTS" --device cuda \
  --warmup 10 --tag expert_forward
```

### Build the report backbone

Download MBHM and the official Qwen checkpoint as described below. The grouped FCN initializes the vibration adapter used during instruction tuning. Train the rank-8 LoRA on the 432 training queries, merge it into Qwen, and compress the merged weights. The reporter uses text prompts carrying the expert decisions at inference time.

```bash
python -m src.train_grouped_fcn --split splits/full10.json --run-dir runs/pretrain \
  --epochs 50 --batch-size 512 --max-pairs 12000 --seed 42 --device cuda
python -m src.train_grouped_lora --split splits/full10.json --run-dir runs/task \
  --adapter-source runs/pretrain --epochs 20 --batch-size 4 --seed 42 \
  --lora-r 8 --lora-alpha 32 --lora-dropout 0.1 --learning-rate 0.0001
python -m src.compress_report --lora runs/task/lora --device cuda \
  --output weights/report/geohc
```

For a new compression run, choose an empty output directory. The packed file and the tokenizer/configuration directory are both required at inference time. The loader restores the tied output projection and reconstructs BF16 parameters in blocks of 4,096 pairs.

```bash
python infer.py --source JUST --task iii --query query.npy --reference reference.npy \
  --report-dir weights/report/geohc --device cuda
python -m src.eval_reports --predictions results/domain_ensemble_geohc.json \
  --report-dir weights/report/geohc --batch-size 8 --device cuda
```

The evaluation writes `results/reports.json` for the 28 maintenance and 26 risk-assessment queries. It scores whole-report advice and the stricter Maintenance Actions section separately. The lexical checks measure coverage and consistency with the supplied diagnosis. A maintenance engineer must assess the appropriateness of the advice. A fresh training run can produce different wording and scores.

### Retrain the experts (optional)

The included checkpoints are ready for inference. To retrain, first build `runs/pretrain` above. The XJTU ensemble uses three seeds, time warping, and class-balanced sampling. JUST and PU use one expert each.

```bash
for seed in 42 43 44; do
  python -m src.train_multitask_fcn --datasets XJTU --use-transforms \
    --init-fcn runs/pretrain --run-dir "runs/xjtu_warp_seed${seed}" \
    --seed "$seed" --epochs 35 --max-pairs 4260 --augment \
    --time-warp-fraction 0.2 --balanced-sampler-power 1.0
done
python -m src.train_multitask_fcn --datasets JUST --use-transforms \
  --init-fcn runs/pretrain --run-dir runs/just_seed42 --epochs 25 --max-pairs 12000
python -m src.train_multitask_fcn --datasets PU --use-transforms \
  --init-fcn runs/pretrain --run-dir runs/pu_seed42 --epochs 25 --max-pairs 3660
for name in xjtu_warp_seed42 xjtu_warp_seed43 xjtu_warp_seed44 just_seed42 pu_seed42; do
  python -m src.geohc_multitask --run-dir "runs/$name" --out-dir "runs/packed/$name"
done
```

To evaluate these new models, replace `weights/ensemble` with `runs/packed` in the `EXPERTS` mapping.

## 4. Dataset

The [Multimodal Bearing Health Management dataset (MBHM)](https://huggingface.co/datasets/SIA-IDE/MBHM) is available from SIA-IDE on Hugging Face. The [file list](https://huggingface.co/datasets/SIA-IDE/MBHM/tree/main) includes the vibration archive, condition metadata, and instruction corpus. The full download requires approximately 13 GB.

```bash
hf download SIA-IDE/MBHM corpus.json metadata.sqlite data.hdf5 \
  --repo-type dataset --local-dir data/mbhm_dataset
```

The split groups channels by dataset, bearing code, speed, and load. It assigns 432 queries to training, 59 to calibration, and 109 to testing. The GeoHC encoder uses the weights alone. The test groups come from XJTU, JUST, and PU. Use `splits/full10.json` for the reported results. The original partition metadata in `splits/grouped.json` also records a historical closed-set protocol.

**Dataset citation** — Haotian Peng, Jiawei Liu, Jinsong Du, Jie Gao, and Wei Wang. [BearLLM: A Prior Knowledge-Enhanced Bearing Health Management Framework with Unified Vibration Signal Representation](https://doi.org/10.1609/aaai.v39i19.34188). *Proceedings of the AAAI Conference on Artificial Intelligence*, 39(19), 19866–19874, 2025.

## 5. Weights

### Included vibration experts

The repository contains the five compressed experts from the grouped experiment. Each directory contains `hyper_model.safetensors` (packed GeoHC weights) and `multitask.pth` (the corresponding reconstructed checkpoint used by `infer.py`). The packed files total 6.38 MiB. The reconstructed copies are included for immediate inference and increase the download size.

| Source | Directory under `weights/ensemble/` |
| --- | --- |
| XJTU | `xjtu_warp_seed42`, `xjtu_warp_seed43`, `xjtu_warp_seed44` |
| JUST | `just_seed42` |
| PU | `pu_seed42` |

Verify the files with `sha256sum -c weights/SHA256SUMS` on Linux or `shasum -a 256 -c weights/SHA256SUMS` on macOS.

### Report backbone

Download the official [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) checkpoint and tokenizer.

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir data/qwen_weights
```

The report backbone and task adapter are built locally using [the training and compression commands](#build-the-report-backbone). The paper's 0.989 GiB figure refers to the packed report weights after merging the task LoRA. The original Qwen checkpoint alone lacks this adaptation. The default GeoHC profile uses an inner side length of 0.1, candidate node counts of 196, 225, 289, and 324, and up to five outer shells. The file `weights/report/geohc/hyper_metadata.json` records the resulting size.

## 6. References

- Jing-Xiao Liao, Shaojun Nie, Ying Yan, Meiyan Zhang, and Chao He. *Don't Fear Compression: A Lightweight and Deployable Multimodal Fault Diagnosis Large Language Model Empowered by Geometric Hyper-Compression*. Manuscript. [Project repository](https://github.com/asdvfghg/Geometric-Hyper-Compression-for-Fault-Diagnosis-LLM).
- Haotian Peng et al. *BearLLM: A Prior Knowledge-Enhanced Bearing Health Management Framework with Unified Vibration Signal Representation*. AAAI 2025. The vibration encoder and instruction-tuning components build on the [BearLLM implementation](https://github.com/SIA-IDE/BearLLM). [Paper and dataset citation](https://doi.org/10.1609/aaai.v39i19.34188).
- Qwen Team. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115), 2024.
- Edward J. Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022.

```bibtex
@article{peng2025bearllm,
  title = {{BearLLM}: A Prior Knowledge-Enhanced Bearing Health Management Framework with Unified Vibration Signal Representation},
  author = {Peng, Haotian and Liu, Jiawei and Du, Jinsong and Gao, Jie and Wang, Wei},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2025},
  volume = {39},
  number = {19},
  pages = {19866--19874},
  doi = {10.1609/aaai.v39i19.34188}
}
```

The repository retains its [Apache 2.0 license](LICENSE). Consult the dataset and model cards for the terms of the external resources.
