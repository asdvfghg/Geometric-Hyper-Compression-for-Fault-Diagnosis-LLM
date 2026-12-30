"""Regenerate the run-group partition and verify disjoint groups and signals."""
import argparse
import collections
import hashlib
import json
import os
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "mbhm_dataset"

TEST_GROUPS = {
    ("XJTU", "LDK UER204", "40", "10000N"),
    ("JUST", "-", "2", "30N"),
    ("PU", "6203", "25", "0.7Nm+400N"),
}
CALIBRATION_GROUPS = {
    ("JUST", "-", "2", "60N"),
    ("HIT", "inter-shaft 6306", "13", "-"),
    ("PU", "6203", "25", "0.1Nm+1000N"),
}
CLOSED_SET_LABELS = [0, 1, 2, 3, 5, 7, 8, 9]
EXCLUDED_CLOSED_SET_LABELS = [4, 6]


def group_key(metadata):
    return (
        metadata["dataset"],
        metadata["code"],
        metadata["rpm"],
        metadata["load"],
    )


def distributions(rows, metadata):
    return {
        "queries": len(rows),
        "conditions": sorted({int(row["condition_id"]) for row in rows}),
        "groups": sorted(
            {
                "|".join(map(str, group_key(metadata[int(row["condition_id"])])))
                for row in rows
            }
        ),
        "query_ids": sorted(int(row["id"]) for row in rows),
        "signal_ids": sorted(
            {int(row[key]) for row in rows for key in ("vib_id", "ref_id")}
        ),
        "datasets": dict(
            sorted(
                collections.Counter(
                    metadata[int(row["condition_id"])]["dataset"] for row in rows
                ).items()
            )
        ),
        "classes": dict(
            sorted(collections.Counter(int(row["label_id"]) for row in rows).items())
        ),
        "tasks": dict(
            sorted(collections.Counter(int(row["task_id"]) for row in rows).items())
        ),
        "task_class": {
            str(task): dict(
                sorted(
                    collections.Counter(
                        int(row["label_id"]) for row in rows if int(row["task_id"]) == task
                    ).items()
                )
            )
            for task in range(4)
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET))
    parser.add_argument("--out", default="results/regenerated.json")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    corpus = json.loads((dataset_dir / "corpus.json").read_text())
    with sqlite3.connect(dataset_dir / "metadata.sqlite") as connection:
        columns = "condition_id,dataset,code,channel,rpm,load"
        metadata = {
            int(row[0]): {
                "dataset": row[1],
                "code": row[2],
                "channel": int(row[3]),
                "rpm": row[4],
                "load": row[5],
            }
            for row in connection.execute(f"SELECT {columns} FROM condition")
        }

    partitions = {"train": [], "calibration": [], "test": []}
    for row in corpus:
        key = group_key(metadata[int(row["condition_id"])])
        if key in TEST_GROUPS:
            partition = "test"
        elif key in CALIBRATION_GROUPS:
            partition = "calibration"
        else:
            partition = "train"
        partitions[partition].append(row)

    split_groups = {
        name: sorted(
            {
                "|".join(map(str, group_key(metadata[int(row["condition_id"])])))
                for row in rows
            }
        )
        for name, rows in partitions.items()
    }
    group_sets = {name: set(groups) for name, groups in split_groups.items()}
    if group_sets["train"] & group_sets["calibration"]:
        raise SystemExit("train/calibration group overlap")
    if group_sets["train"] & group_sets["test"]:
        raise SystemExit("train/test group overlap")
    if group_sets["calibration"] & group_sets["test"]:
        raise SystemExit("calibration/test group overlap")

    signal_sets = {
        name: {int(row[key]) for row in rows for key in ("vib_id", "ref_id")}
        for name, rows in partitions.items()
    }
    overlaps = {
        "train_calibration": len(signal_sets["train"] & signal_sets["calibration"]),
        "train_test": len(signal_sets["train"] & signal_sets["test"]),
        "calibration_test": len(signal_sets["calibration"] & signal_sets["test"]),
    }
    if any(overlaps.values()):
        raise SystemExit(f"signal leakage detected: {overlaps}")

    corpus_datasets = {
        metadata[int(row["condition_id"])]["dataset"] for row in corpus
    }
    train_datasets = {
        metadata[int(row["condition_id"])]["dataset"]
        for row in partitions["train"]
    }
    if corpus_datasets != train_datasets:
        missing = sorted(corpus_datasets - train_datasets)
        raise SystemExit(f"datasets absent from training partition: {missing}")

    payload = {
        "protocol": {
            "group_key": ["dataset", "code", "rpm", "load"],
            "closed_set_labels": CLOSED_SET_LABELS,
            "excluded_closed_set_labels": EXCLUDED_CLOSED_SET_LABELS,
            "test_groups": sorted("|".join(map(str, group)) for group in TEST_GROUPS),
            "calibration_groups": sorted(
                "|".join(map(str, group)) for group in CALIBRATION_GROUPS
            ),
            "test_policy": (
                "Test groups are excluded from FCN training, adapter construction, LoRA "
                "fine-tuning, temperature fitting, threshold selection and model selection."
            ),
        },
        "splits": {
            name: distributions(rows, metadata) for name, rows in partitions.items()
        },
        "overlap_audit": {
            "group_overlap": 0,
            **overlaps,
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["fingerprint_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["splits"], indent=2))
    print(f"fingerprint: {payload['fingerprint_sha256']}")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
