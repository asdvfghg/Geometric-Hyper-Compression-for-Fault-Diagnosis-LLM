"""Evaluate the four-section reporter on fixed decisions from the grouped test split."""
import argparse
import json
from pathlib import Path

import torch

from geohc.loading import load_report_model
from src.audit import CLASSES, SEVERITY, SEVERITY_NAMES, advice_score
from src.hyper_config import MBHM_DATASET
from src.report import generate_report_records, summarize


def section_pass(record):
    state = record["fixed_state"]
    body = record["sections"]["Maintenance Actions"]
    hits = advice_score(body, state)["categories"]
    required = ["inspect", "monitor"]
    if state != "Fault-Free":
        required += ["stop_or_reduce", "repair_or_replace"]
    return all(hits[key] for key in required)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("results/domain_ensemble_geohc.json"))
    parser.add_argument("--report-dir", type=Path, default=Path("weights/report/geohc"))
    parser.add_argument("--split", type=Path, default=Path("splits/full10.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("results/reports.json"))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    split = json.loads(args.split.read_text())
    predictions = json.loads(args.predictions.read_text())
    if predictions["split_fingerprint_sha256"] != split["fingerprint_sha256"]:
        raise ValueError("Predictions and test split do not match")
    ids = set(split["splits"]["test"]["query_ids"])
    corpus = json.loads((Path(MBHM_DATASET) / "corpus.json").read_text())
    rows = [r for r in corpus if r["id"] in ids and r["task_id"] in (2, 3)]
    by_id = {r["id"]: r for r in predictions["records"]}
    if len(rows) != 54 or ids != by_id.keys() or len(by_id) != len(predictions["records"]):
        raise ValueError("Expected 109 distinct test predictions and 54 report queries")
    for row in rows:
        predicted = by_id[row["id"]]
        if any(row[k] != predicted[k] for k in ("label_id", "task_id")):
            raise ValueError(f"Wrong query metadata for {row['id']}")
    device = torch.device(args.device)
    model, tokenizer = load_report_model(args.report_dir, device)
    records = generate_report_records(model, tokenizer, rows, by_id, device, args.batch_size)
    for record in records:
        record["section_pass"] = section_pass(record)
        state = CLASSES.index(record["fixed_state"])
        record["state_risk_agreement"] = SEVERITY_NAMES[SEVERITY[state]] == record["fixed_risk"]
    summary = summarize(records)
    for task in (2, 3):
        group = [r for r in records if r["task_id"] == task]
        summary[str(task)]["section_passes"] = sum(r["section_pass"] for r in group)
        summary[str(task)]["state_risk_agreement"] = sum(r["state_risk_agreement"] for r in group)
    seconds = sum(r["latency_seconds"] for r in records)
    summary["seconds_per_report"] = seconds / len(records)
    summary["retained_tokens_per_second"] = sum(r["generated_tokens"] for r in records) / seconds
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=summary, records=records), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
