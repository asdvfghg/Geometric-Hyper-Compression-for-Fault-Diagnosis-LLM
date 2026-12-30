"""Evaluate source-dataset-conditioned multi-task vibration experts."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import h5pickle as h5py
import numpy as np
import torch

from models.multitask_fcn import MultiTaskFaultNetwork
from src.metrics import (
    bin_confusion,
    factorized_state_probability,
    macro_f1,
)


def parse_experts(value):
    experts = {}
    for item in value.split(","):
        if not item.strip():
            continue
        name, path = item.split("=", 1)
        experts[name.strip()] = [
            Path(part.strip()).resolve()
            for part in path.split("+")
            if part.strip()
        ]
    return experts


def parse_severe_heads(value):
    heads = {}
    for item in value.split(","):
        if not item.strip():
            continue
        name, path = item.split("=", 1)
        heads[name.strip()] = Path(path.strip()).resolve()
    return heads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="splits/full10.json")
    parser.add_argument("--dataset-dir", default="data/mbhm_dataset")
    parser.add_argument(
        "--experts",
        required=True,
        help="comma-separated mapping, e.g. XJTU=runs/x,JUST=runs/j,PU=runs/p",
    )
    parser.add_argument("--tag", default="domain_ensemble")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--severe-heads",
        default="",
        help="optional dataset=head mapping for severe inner/outer adjudication",
    )
    parser.add_argument(
        "--state-mode",
        choices=["direct", "factorized"],
        default="direct",
    )
    args = parser.parse_args()

    experts = parse_experts(args.experts)
    severe_heads = parse_severe_heads(args.severe_heads)
    dataset_dir = Path(args.dataset_dir)
    split = json.loads(Path(args.split).read_text())
    corpus = json.loads((dataset_dir / "corpus.json").read_text())
    test_ids = set(split["splits"]["test"]["query_ids"])
    rows = [row for row in corpus if int(row["id"]) in test_ids]
    with sqlite3.connect(dataset_dir / "metadata.sqlite") as connection:
        condition_dataset = {
            int(condition_id): dataset
            for condition_id, dataset in connection.execute(
                "SELECT condition_id,dataset FROM condition"
            )
        }
    vibration = h5py.File(str(dataset_dir / "data.hdf5"), "r")["vibration"]
    device = args.device if torch.cuda.is_available() else "cpu"
    closed_labels = sorted(
        int(label) for label in split["protocol"]["closed_set_labels"]
    )
    closed_mask = torch.zeros(10, device=device)
    closed_mask[closed_labels] = 1.0

    records = []
    for dataset_name, run_dirs in experts.items():
        dataset_rows = [
            row
            for row in rows
            if condition_dataset[int(row["condition_id"])] == dataset_name
        ]
        if not dataset_rows:
            continue
        models = []
        model_has_factorized = []
        severe_head_path = severe_heads.get(dataset_name)
        for run_dir in run_dirs:
            checkpoint = torch.load(run_dir / "multitask.pth", map_location="cpu")
            model = MultiTaskFaultNetwork(
                use_transforms=checkpoint["use_transforms"]
            )
            model.load_state_dict(checkpoint["state_dict"], strict=False)
            model_has_factorized.append(
                any(
                    key.startswith("location_head.")
                    for key in checkpoint["state_dict"]
                )
            )
            models.append(model.to(device).eval())
        if severe_head_path:
            models[0].severe_location_head.load_state_dict(
                torch.load(severe_head_path, map_location=device)
            )
        use_factorized = all(model_has_factorized)
        with torch.no_grad():
            for row in dataset_rows:
                signal = torch.from_numpy(
                    np.stack(
                        [
                            np.asarray(
                                vibration[int(row["vib_id"])], dtype=np.float32
                            ),
                            np.asarray(
                                vibration[int(row["ref_id"])], dtype=np.float32
                            ),
                        ]
                    )
                ).unsqueeze(0).to(device)
                fault_probability = None
                state_probability = None
                location_probability = None
                severity_probability = None
                risk_probability = None
                severe_probability = None
                for model_index, (model, has_factorized) in enumerate(
                    zip(models, model_has_factorized)
                ):
                    logits = model(signal)
                    fault = torch.softmax(logits["fault"].float(), dim=-1)
                    state = torch.softmax(logits["state"].float(), dim=-1)
                    risk = torch.softmax(logits["risk"].float(), dim=-1)
                    fault_probability = fault if fault_probability is None else fault_probability + fault
                    state_probability = state if state_probability is None else state_probability + state
                    risk_probability = risk if risk_probability is None else risk_probability + risk
                    if has_factorized:
                        location = torch.softmax(
                            logits["location"].float(), dim=-1
                        )
                        severity = risk
                        location_probability = (
                            location
                            if location_probability is None
                            else location_probability + location
                        )
                        severity_probability = (
                            severity
                            if severity_probability is None
                            else severity_probability + severity
                        )
                    if severe_head_path and model_index == 0:
                        severe_probability = torch.softmax(
                            logits["severe_location"].float(), dim=-1
                        )
                if severe_probability is not None:
                    pair = state_probability[:, [3, 9]].clone()
                    state_probability[:, [3, 9]] = (
                        pair * severe_probability
                    )
                state_probability = state_probability * closed_mask
                direct_state = int(state_probability.argmax(1).item())
                factorized_state = direct_state
                if use_factorized:
                    factorized_probability = (
                        factorized_state_probability(
                            location_probability, severity_probability
                        )
                        * closed_mask
                    )
                    factorized_state = int(factorized_probability.argmax(1).item())
                state_prediction = direct_state
                if args.state_mode == "factorized" and use_factorized:
                    state_prediction = int(
                        factorized_state
                    )
                records.append(
                    {
                        "id": int(row["id"]),
                        "dataset": dataset_name,
                        "task_id": int(row["task_id"]),
                        "label_id": int(row["label_id"]),
                        "fault_prediction": int(
                            fault_probability.argmax(1).item()
                        ),
                        "state_prediction": int(
                            state_prediction
                        ),
                        "state_prediction_direct": direct_state,
                        "state_prediction_factorized": factorized_state,
                        "risk_prediction": int(
                            risk_probability.argmax(1).item()
                        ),
                    }
                )
        del models

    if len(records) != len(rows):
        missing = sorted(set(int(row["id"]) for row in rows) - {r["id"] for r in records})
        raise RuntimeError(f"missing expert predictions for query ids: {missing[:10]}")

    risk_mapping = [0, 1, 2, 3, 1, 2, 3, 1, 2, 3]
    per_task = {}
    hybrid_correct = 0
    for task_id in range(4):
        task_rows = [row for row in records if row["task_id"] == task_id]
        if task_id == 0:
            true = [int(row["label_id"] > 0) for row in task_rows]
            pred = [row["fault_prediction"] for row in task_rows]
            confusion = bin_confusion(true, pred)
        else:
            true = [row["label_id"] for row in task_rows]
            pred = [row["state_prediction"] for row in task_rows]
            confusion = None
        correct = sum(t == p for t, p in zip(true, pred))
        hybrid_correct += correct
        per_task[str(task_id)] = {
            "count": len(task_rows),
            "correct": correct,
            "total": len(task_rows),
            "accuracy": correct / len(task_rows),
            "macro_f1": macro_f1(true, pred),
            "confusion": confusion,
        }
        if task_id > 0:
            direct_correct = sum(
                row["label_id"] == row["state_prediction_direct"]
                for row in task_rows
            )
            per_task[str(task_id)]["state_direct_accuracy"] = (
                direct_correct / len(task_rows)
            )
            per_task[str(task_id)]["state_factorized_accuracy"] = (
                per_task[str(task_id)]["accuracy"]
            )

    risk_true = [risk_mapping[row["label_id"]] for row in records]
    risk_pred = [row["risk_prediction"] for row in records]
    task4_rows = [row for row in records if row["task_id"] == 3]
    summary = {
        "split_fingerprint_sha256": split["fingerprint_sha256"],
        "test_queries": len(records),
        "routing_unit": "source dataset metadata",
        "use_factorized_state": use_factorized,
        "state_mode": args.state_mode,
        "experts": {
            name: [str(path) for path in paths]
            for name, paths in experts.items()
        },
        "severe_heads": {
            name: str(path) for name, path in severe_heads.items()
        },
        "hybrid_correct": hybrid_correct,
        "hybrid_accuracy": hybrid_correct / len(records),
        "risk": {
            "correct": sum(t == p for t, p in zip(risk_true, risk_pred)),
            "total": len(records),
            "accuracy": sum(t == p for t, p in zip(risk_true, risk_pred))
            / len(records),
            "macro_f1": macro_f1(risk_true, risk_pred),
            "task_iv_accuracy": sum(
                risk_mapping[row["label_id"]] == row["risk_prediction"]
                for row in task4_rows
            )
            / len(task4_rows),
        },
        "per_task": per_task,
        "records": records,
    }
    Path("results").mkdir(exist_ok=True)
    output = Path("results") / f"domain_ensemble_{args.tag}.json"
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
