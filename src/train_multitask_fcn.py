"""Train shared fault/state/risk vibration heads on grouped training records."""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import time
from pathlib import Path

import h5pickle as h5py
import numpy as np
import torch
from src.hyper_config import MBHM_DATASET
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

from models.multitask_fcn import (  # noqa: E402
    MultiTaskFaultNetwork,
    risk_target_from_state,
)
from src.train_grouped_fcn import cap_training_pairs  # noqa: E402


class MultiTaskPairs(Dataset):
    def __init__(
        self,
        records,
        vibration,
        query_only=False,
        augment=False,
        time_warp_fraction=0.0,
        amplitude_fraction=0.1,
    ):
        self.records = records
        self.vibration = vibration
        self.query_only = query_only
        self.augment = augment
        self.time_warp_fraction = float(time_warp_fraction)
        self.amplitude_fraction = float(amplitude_fraction)
        needed_ids = sorted(
            {int(record["vib_id"]) for record in records}
            | {
                int(record["ref_id"])
                for record in records
                if int(record["ref_id"]) >= 0
            }
        )
        self.cache = {
            signal_id: np.asarray(vibration[signal_id], dtype=np.float32)
            for signal_id in needed_ids
        }

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        query = self.cache[int(record["vib_id"])]
        reference = (
            self.cache[int(record["ref_id"])]
            if int(record["ref_id"]) >= 0
            else np.zeros_like(query)
        )
        if self.query_only:
            reference = np.zeros_like(reference)
        if self.augment:
            shift = np.random.randint(-512, 513)
            query = np.roll(query, shift)
            reference = np.roll(reference, shift)
            scale = np.random.uniform(
                1.0 - self.amplitude_fraction,
                1.0 + self.amplitude_fraction,
            )
            query = query * scale
            reference = reference * scale
            query = query + np.random.normal(
                0.0, 0.005 * float(np.std(query) + 1e-6), query.shape
            ).astype(np.float32)
            reference = reference + np.random.normal(
                0.0, 0.005 * float(np.std(reference) + 1e-6), reference.shape
            ).astype(np.float32)
            if self.time_warp_fraction > 0:
                factor = np.random.uniform(
                    1.0 - self.time_warp_fraction,
                    1.0 + self.time_warp_fraction,
                )
                query = self._time_warp(query, factor)
                reference = self._time_warp(reference, factor)
        state = int(record["label_id"])
        return (
            torch.from_numpy(np.stack([query, reference])),
            torch.tensor(int(state > 0), dtype=torch.long),
            torch.tensor([0, 1, 1, 1, 2, 2, 2, 3, 3, 3][state], dtype=torch.long),
            torch.tensor(state, dtype=torch.long),
            torch.tensor([0, 1, 2, 3, 1, 2, 3, 1, 2, 3][state], dtype=torch.long),
        )

    @staticmethod
    def _time_warp(signal, factor):
        length = signal.shape[-1]
        warped_length = max(16, int(round(length * factor)))
        warped = np.interp(
            np.linspace(0, length - 1, warped_length),
            np.arange(length),
            signal,
        ).astype(np.float32)
        if warped_length >= length:
            start = (warped_length - length) // 2
            return warped[start : start + length]
        left = (length - warped_length) // 2
        right = length - warped_length - left
        return np.pad(warped, (left, right), mode="reflect")


def build_training_records(
    dataset_dir: Path,
    split: dict,
    max_pairs: int,
    seed: int,
    dataset_filter=None,
):
    excluded_groups = set(split["protocol"]["test_groups"]) | set(
        split["protocol"]["calibration_groups"]
    )
    with sqlite3.connect(dataset_dir / "metadata.sqlite") as connection:
        metadata = {
            int(row[0]): "|".join(map(str, row[1:]))
            for row in connection.execute(
                "SELECT condition_id,dataset,code,rpm,load FROM condition"
            )
        }
        file_rows = list(
            connection.execute("SELECT condition_id,file_id,label FROM file_info")
        )
        refs = {}
        for condition_id, file_id in connection.execute(
            "SELECT condition_id,file_id FROM file_info WHERE label=0"
        ):
            refs.setdefault(int(condition_id), []).append(int(file_id))

    records = []
    zero_reference_fallbacks = 0
    for condition_id, file_id, label in file_rows:
        group = metadata.get(int(condition_id))
        if group is None or group in excluded_groups:
            continue
        dataset_name = group.split("|", 1)[0]
        if dataset_filter and dataset_name not in dataset_filter:
            continue
        condition_refs = refs.get(int(condition_id), [])
        if condition_refs:
            ref_id = condition_refs[int(file_id) % len(condition_refs)]
        else:
            ref_id = -1
            zero_reference_fallbacks += 1
        records.append(
            {
                "dataset": group.split("|", 1)[0],
                "vib_id": int(file_id),
                "ref_id": ref_id,
                "label_id": int(label),
            }
        )
    selected, coverage = cap_training_pairs(records, max_pairs, seed)
    return selected, coverage, zero_reference_fallbacks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="splits/full10.json")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-pairs", type=int, default=12_000)
    parser.add_argument("--use-transforms", action="store_true")
    parser.add_argument("--query-only", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--time-warp-fraction", type=float, default=0.0)
    parser.add_argument("--amplitude-fraction", type=float, default=0.1)
    parser.add_argument(
        "--balanced-sampler-power",
        type=float,
        default=0.0,
        help="0 disables; 0.5 uses inverse-frequency square-root sampling",
    )
    parser.add_argument(
        "--datasets",
        default="",
        help="optional comma-separated source dataset filter for a domain expert",
    )
    parser.add_argument(
        "--init-fcn",
        default="",
        help="optional run directory containing fcn/feature_encoder.pth",
    )
    parser.add_argument("--fault-loss-weight", type=float, default=0.5)
    parser.add_argument("--location-loss-weight", type=float, default=0.5)
    parser.add_argument("--state-loss-weight", type=float, default=1.0)
    parser.add_argument("--risk-loss-weight", type=float, default=0.25)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)


    dataset_dir = Path(MBHM_DATASET)
    split = json.loads(Path(args.split).read_text())
    dataset_filter = {
        item.strip() for item in args.datasets.split(",") if item.strip()
    }
    records, coverage, zero_reference_fallbacks = build_training_records(
        dataset_dir,
        split,
        args.max_pairs,
        args.seed,
        dataset_filter=dataset_filter or None,
    )
    vibration = h5py.File(str(dataset_dir / "data.hdf5"), "r")["vibration"]
    dataset = MultiTaskPairs(
        records,
        vibration,
        query_only=args.query_only,
        augment=args.augment,
        time_warp_fraction=args.time_warp_fraction,
        amplitude_fraction=args.amplitude_fraction,
    )
    sampler = None
    if args.balanced_sampler_power > 0:
        counts = {}
        for record in records:
            label = int(record["label_id"])
            counts[label] = counts.get(label, 0) + 1
        weights = [
            (1.0 / counts[int(record["label_id"])])
            ** args.balanced_sampler_power
            for record in records
        ]
        sampler = WeightedRandomSampler(
            weights, num_samples=len(records), replacement=True
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=0,
    )

    device = args.device if torch.cuda.is_available() else "cpu"
    model = MultiTaskFaultNetwork(use_transforms=args.use_transforms).to(device)
    if args.init_fcn:
        model.time_encoder.load_weights(str(Path(args.init_fcn) / "fcn"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.01)
    history = []
    started = time.time()

    for epoch in range(args.epochs):
        model.train()
        totals = {
            "loss": 0.0,
            "fault": 0,
            "location": 0,
            "state": 0,
            "risk": 0,
            "count": 0,
        }
        for signals, fault, location, state, risk in loader:
            signals = signals.to(device)
            fault = fault.to(device)
            location = location.to(device)
            state = state.to(device)
            risk = risk.to(device)
            logits = model(signals)
            loss = (
                args.fault_loss_weight * criterion(logits["fault"], fault)
                + args.location_loss_weight * criterion(logits["location"], location)
                + args.state_loss_weight * criterion(logits["state"], state)
                + args.risk_loss_weight * criterion(logits["risk"], risk)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = len(state)
            totals["loss"] += float(loss.detach()) * count
            totals["fault"] += int((logits["fault"].argmax(1) == fault).sum())
            totals["location"] += int(
                (logits["location"].argmax(1) == location).sum()
            )
            totals["state"] += int((logits["state"].argmax(1) == state).sum())
            totals["risk"] += int((logits["risk"].argmax(1) == risk).sum())
            totals["count"] += count
        row = {
            "epoch": epoch + 1,
            "loss": totals["loss"] / max(totals["count"], 1),
            "fault_accuracy": totals["fault"] / max(totals["count"], 1),
            "location_accuracy": totals["location"] / max(totals["count"], 1),
            "state_accuracy": totals["state"] / max(totals["count"], 1),
            "risk_accuracy": totals["risk"] / max(totals["count"], 1),
        }
        history.append(row)
        print(row, flush=True)

    run_dir = Path(args.run_dir).resolve()
    model.save_weights(str(run_dir))
    metadata = {
        "split_fingerprint_sha256": split["fingerprint_sha256"],
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "use_transforms": bool(args.use_transforms),
        "query_only": bool(args.query_only),
        "augment": bool(args.augment),
        "time_warp_fraction": args.time_warp_fraction,
        "amplitude_fraction": args.amplitude_fraction,
        "balanced_sampler_power": args.balanced_sampler_power,
        "state_counts": dict(
            sorted(
                {
                    label: sum(
                        int(record["label_id"]) == label for record in records
                    )
                    for label in {int(record["label_id"]) for record in records}
                }.items()
            )
        ),
        "dataset_filter": sorted(dataset_filter),
        "init_fcn": str(Path(args.init_fcn).resolve()) if args.init_fcn else None,
        "train_pairs": len(records),
        "coverage": coverage,
        "zero_reference_fallbacks": zero_reference_fallbacks,
        "loss_weights": {
            "fault": args.fault_loss_weight,
            "location": args.location_loss_weight,
            "state": args.state_loss_weight,
            "risk": args.risk_loss_weight,
        },
        "risk_mapping": [0, 1, 2, 3, 1, 2, 3, 1, 2, 3],
        "location_mapping": [0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
        "elapsed_seconds": time.time() - started,
        "history": history,
        "test_used_during_training": False,
        "calibration_used_during_training": False,
    }
    (run_dir / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"saved multi-task model to {run_dir}")


if __name__ == "__main__":
    main()
