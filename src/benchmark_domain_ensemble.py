"""Benchmark source-routed multi-task vibration ensembles."""

from __future__ import annotations

import argparse
import gc
import json
import sqlite3
import time
from pathlib import Path

import h5pickle as h5py
import numpy as np
import torch

from models.multitask_fcn import MultiTaskFaultNetwork


def parse_paths(value):
    result = {}
    for item in value.split(","):
        if not item.strip():
            continue
        name, paths = item.split("=", 1)
        result[name.strip()] = [
            Path(path.strip()).resolve()
            for path in paths.split("+")
            if path.strip()
        ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="splits/full10.json")
    parser.add_argument("--dataset-dir", default="data/mbhm_dataset")
    parser.add_argument("--experts", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    split = json.loads(Path(args.split).read_text())
    test_ids = set(split["splits"]["test"]["query_ids"])
    dataset_dir = Path(args.dataset_dir)
    corpus = json.loads((dataset_dir / "corpus.json").read_text())
    rows = [row for row in corpus if int(row["id"]) in test_ids]
    with sqlite3.connect(dataset_dir / "metadata.sqlite") as connection:
        condition_dataset = {
            int(condition_id): dataset
            for condition_id, dataset in connection.execute(
                "SELECT condition_id,dataset FROM condition"
            )
        }
    for row in rows:
        row["dataset"] = condition_dataset[int(row["condition_id"])]
    vibration = h5py.File(str(dataset_dir / "data.hdf5"), "r")["vibration"]

    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        parser.error("The forward benchmark requires CUDA")
    device = args.device
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    models = {}
    load_started = time.perf_counter()
    for dataset, run_dirs in parse_paths(args.experts).items():
        dataset_models = []
        for run_dir in run_dirs:
            checkpoint = torch.load(
                run_dir / "multitask.pth", map_location="cpu"
            )
            model = MultiTaskFaultNetwork(
                use_transforms=checkpoint["use_transforms"]
            )
            model.load_state_dict(checkpoint["state_dict"], strict=False)
            dataset_models.append(model.to(device).eval())
        models[dataset] = dataset_models
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started

    signals = {
        int(row["id"]): torch.from_numpy(
            np.stack(
                [
                    np.asarray(vibration[int(row["vib_id"])], dtype=np.float32),
                    np.asarray(vibration[int(row["ref_id"])], dtype=np.float32),
                ]
            )
        ).unsqueeze(0).to(device)
        for row in rows
    }
    route = {int(row["id"]): row["dataset"] for row in rows}

    with torch.no_grad():
        for row in rows[: args.warmup]:
            for model in models[route[int(row["id"])]]:
                model(signals[int(row["id"])])
        torch.cuda.synchronize()
        latencies = []
        for row in rows:
            torch.cuda.synchronize()
            started = time.perf_counter()
            for model in models[route[int(row["id"])]]:
                model(signals[int(row["id"])])
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - started) * 1000)

    latencies = np.asarray(latencies)
    result = {
        "split_fingerprint_sha256": split["fingerprint_sha256"],
        "queries": len(rows),
        "models": {
            name: [str(path) for path in paths]
            for name, paths in parse_paths(args.experts).items()
        },
        "device": device,
        "model_load_seconds": load_seconds,
        "mean_latency_ms": float(latencies.mean()),
        "p50_latency_ms": float(np.quantile(latencies, 0.5)),
        "p95_latency_ms": float(np.quantile(latencies, 0.95)),
        "peak_allocated_mb": torch.cuda.max_memory_allocated() / (1024**2),
        "steady_allocated_mb": torch.cuda.memory_allocated() / (1024**2),
    }
    Path("results").mkdir(exist_ok=True)
    output = Path("results") / f"{args.tag}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"saved: {output}")
    del models, signals
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
