"""Train the vibration encoder/classifier on training groups only."""

import argparse
import json
import os
import random
import sqlite3
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)


def cap_training_pairs(records, max_pairs, seed):
    """Cap pairs while retaining every dataset/label bucket."""
    if max_pairs <= 0 or len(records) <= max_pairs:
        return records, {}
    rng = random.Random(seed)
    buckets = {}
    for record in records:
        buckets.setdefault((record["dataset"], int(record["label_id"])), []).append(record)
    for rows in buckets.values():
        rng.shuffle(rows)
    selected = []
    offset = 0
    keys = sorted(buckets)
    while len(selected) < max_pairs:
        added = False
        for key in keys:
            if offset < len(buckets[key]) and len(selected) < max_pairs:
                selected.append(buckets[key][offset])
                added = True
        if not added:
            break
        offset += 1
    coverage = {
        dataset: sum(1 for record in selected if record["dataset"] == dataset)
        for dataset in sorted({record["dataset"] for record in selected})
    }
    return selected, coverage


class SplitPairs(Dataset):
    def __init__(self, records, vibration, query_only=False):
        self.records = records
        self.vibration = vibration
        self.query_only = query_only
        needed_ids = sorted(
            {int(record["vib_id"]) for record in records}
            | {int(record["ref_id"]) for record in records if int(record["ref_id"]) >= 0}
        )
        print(f"caching {len(needed_ids)} unique training signals", flush=True)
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
        return np.stack([query, reference]), int(record["label_id"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="splits/full10.json")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pair-source", choices=["file_info", "corpus"], default="file_info")
    parser.add_argument(
        "--query-only",
        action="store_true",
        help="zero the reference channel while keeping the architecture unchanged",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=12_000,
        help="cap training pairs while retaining every dataset/label bucket; 0 disables",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    (run_dir / "fcn").mkdir(parents=True, exist_ok=True)
    os.environ["BEARLLM_WEIGHTS"] = str(run_dir)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    from src.hyper_config import MBHM_DATASET

    from models.FCN import FaultClassificationNetwork

    dataset_dir = Path(MBHM_DATASET)
    corpus = json.loads((dataset_dir / "corpus.json").read_text())
    split = json.loads(Path(args.split).read_text())
    if args.pair_source == "corpus":
        train_ids = set(split["splits"]["train"]["query_ids"])
        train_records = [record for record in corpus if int(record["id"]) in train_ids]
        if len(train_records) != len(train_ids):
            raise RuntimeError("training split contains IDs absent from the corpus")
    else:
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

        train_records = []
        zero_reference_fallbacks = 0
        for condition_id, file_id, label in file_rows:
            group = metadata.get(int(condition_id))
            if group is None or group in excluded_groups:
                continue
            condition_refs = refs.get(int(condition_id), [])
            if not condition_refs:
                zero_reference_fallbacks += 1
                ref_id = -1
            else:
                # Deterministic reference choice; the earlier sample split did the same.
                ref_id = condition_refs[int(file_id) % len(condition_refs)]
            train_records.append(
                {
                    "dataset": group.split("|", 1)[0],
                    "vib_id": int(file_id),
                    "ref_id": ref_id,
                    "label_id": int(label),
                }
            )
        print(
            f"file-info training pairs={len(train_records)} "
            f"excluded_groups={len(excluded_groups)} "
            f"zero_reference_fallbacks={zero_reference_fallbacks}",
            flush=True,
        )

    import h5pickle as h5py

    vibration = h5py.File(str(dataset_dir / "data.hdf5"), "r")["vibration"]
    train_records, coverage = cap_training_pairs(train_records, args.max_pairs, args.seed)
    print(f"training pairs after cap={len(train_records)} coverage={coverage}", flush=True)
    loader = DataLoader(
        SplitPairs(train_records, vibration, query_only=args.query_only),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    device = args.device if torch.cuda.is_available() else "cpu"
    model = FaultClassificationNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    history = []
    running = 0.0
    for epoch in range(args.epochs):
        model.train()
        total = 0
        correct = 0
        loss_sum = 0.0
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            total += len(labels)
            correct += int((logits.argmax(1) == labels).sum())
        running = loss_sum / max(total, 1)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": running,
                "train_accuracy": correct / max(total, 1),
            }
        )
        print(
            f"epoch {epoch + 1}/{args.epochs} loss={running:.6f} "
            f"train_acc={correct / max(total, 1):.4f}",
            flush=True,
        )

    model.save_weights(str(run_dir / "fcn"))

    # Build the adapter only from the grouping-safe FCN and the base Qwen token
    # embeddings. The released final adapter is never loaded into this run.
    from src.fine_tuning import AlignmentAdapter, initialize_l3_weight

    initialize_l3_weight()
    adapter = AlignmentAdapter()
    adapter.load_default()
    adapter.save_weights()

    shutil.copy2(args.split, run_dir / "split.json")
    metadata = {
        "split_fingerprint_sha256": split["fingerprint_sha256"],
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "train_pairs": len(train_records),
        "coverage": coverage,
        "zero_reference_fallbacks": zero_reference_fallbacks if args.pair_source == "file_info" else 0,
        "pair_source": args.pair_source,
        "query_only": bool(args.query_only),
        "train_groups": len(split["splits"]["train"]["groups"]),
        "history": history,
        "test_used_during_training": False,
        "source": "training run groups only",
    }
    (run_dir / "fcn_training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"saved FCN and adapter to {run_dir}")


if __name__ == "__main__":
    main()
