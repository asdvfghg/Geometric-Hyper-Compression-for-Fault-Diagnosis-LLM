#!/usr/bin/env python3
"""Standalone inference entry point for the GeoHC pipeline.

The diagnostic decision is produced by the source-routed vibration ensemble.
For Tasks (iii) and (iv), the fixed state and risk are passed to the
GeoHC-compressed Qwen report backbone, which writes four report sections.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
from src.audit import CLASSES, SEVERITY_NAMES as RISK_NAMES

TASKS = {"i": 0, "ii": 1, "iii": 2, "iv": 3}
EXPERT_FILES = {
    "XJTU": ["xjtu_warp_seed42", "xjtu_warp_seed43", "xjtu_warp_seed44"],
    "JUST": ["just_seed42"],
    "PU": ["pu_seed42"],
}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _load_array(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    elif suffix == ".json":
        payload = json.loads(path.read_text())
        if isinstance(payload, dict):
            for key in ("signal", "data", "vib_data", "query_signal"):
                if key in payload:
                    array = payload[key]
                    break
            else:
                raise ValueError(f"no signal array found in {path}")
        else:
            array = payload
    elif suffix in {".csv", ".txt"}:
        delimiter = "," if suffix == ".csv" else None
        with path.open(newline="") as handle:
            rows = list(csv.reader(handle, delimiter=delimiter))
        values = []
        for row in rows:
            values.extend(float(value) for value in row if value.strip())
        array = values
    else:
        raise ValueError(f"unsupported signal format: {path}")
    array = np.asarray(array, dtype=np.float32).squeeze()
    if array.ndim != 1:
        raise ValueError(f"expected a one-dimensional signal in {path}, got {array.shape}")
    return array


def _resample(array: np.ndarray, length: int = 24_000) -> np.ndarray:
    if array.size == length:
        return array.astype(np.float32, copy=False)
    if array.size < 2:
        raise ValueError("a vibration signal must contain at least two samples")
    old_axis = np.linspace(0.0, 1.0, array.size, dtype=np.float64)
    new_axis = np.linspace(0.0, 1.0, length, dtype=np.float64)
    return np.interp(new_axis, old_axis, array).astype(np.float32)


def load_input(args):
    payload = {}
    if args.input_json:
        payload = json.loads(Path(args.input_json).expanduser().read_text())
        source = args.source or payload.get("source") or payload.get("dataset")
        query = payload.get("query_signal", payload.get("vib_data"))
        reference = payload.get("reference_signal", payload.get("ref_data"))
        if query is None or reference is None:
            raise ValueError(
                "input JSON must provide query_signal/reference_signal or vib_data/ref_data"
            )
        return (
            _resample(np.asarray(query, dtype=np.float32)),
            _resample(np.asarray(reference, dtype=np.float32)),
            source,
        )

    if args.query and args.reference:
        return (
            _resample(_load_array(Path(args.query).expanduser())),
            _resample(_load_array(Path(args.reference).expanduser())),
            args.source,
        )

    if args.demo:
        demo_path = ROOT / "data" / "mbhm_dataset" / "demo_data.json"
        payload = json.loads(demo_path.read_text())
        return (
            _resample(np.asarray(payload["vib_data"], dtype=np.float32)),
            _resample(np.asarray(payload["ref_data"], dtype=np.float32)),
            args.source or "XJTU",
        )

    if args.synthetic_smoke:
        t = np.arange(24_000, dtype=np.float32)
        query = (
            np.sin(2 * np.pi * 0.011 * t)
            + 0.2 * np.sin(2 * np.pi * 0.073 * t)
        ).astype(np.float32)
        reference = np.sin(2 * np.pi * 0.011 * t).astype(np.float32)
        return query, reference, args.source or "XJTU"

    raise ValueError("provide --query and --reference, --input-json, --demo, or --synthetic-smoke")


def load_ensemble(source, device):
    from models.multitask_fcn import MultiTaskFaultNetwork

    source = str(source).upper()
    if source not in EXPERT_FILES:
        supported = ", ".join(sorted(EXPERT_FILES))
        raise ValueError(f"unknown source '{source}'; supported sources: {supported}")
    models = []
    base = ROOT / "weights" / "ensemble"
    for filename in EXPERT_FILES[source]:
        checkpoint = torch.load(
            base / filename / "multitask.pth",
            map_location="cpu",
            weights_only=True,
        )
        model = MultiTaskFaultNetwork(
            use_transforms=bool(checkpoint["use_transforms"])
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        models.append(model.to(device).eval())
    return source, models


@torch.no_grad()
def diagnose(models, query, reference, device):
    signal = torch.from_numpy(np.stack([query, reference]).astype(np.float32))
    signal = signal.unsqueeze(0).to(device)
    fault_probability = None
    state_probability = None
    risk_probability = None
    for model in models:
        logits = model(signal)
        fault = torch.softmax(logits["fault"].float(), dim=-1)
        state = torch.softmax(logits["state"].float(), dim=-1)
        risk = torch.softmax(logits["risk"].float(), dim=-1)
        fault_probability = fault if fault_probability is None else fault_probability + fault
        state_probability = state if state_probability is None else state_probability + state
        risk_probability = risk if risk_probability is None else risk_probability + risk
    count = len(models)
    fault_probability = fault_probability / count
    state_probability = state_probability / count
    risk_probability = risk_probability / count
    fault_index = int(fault_probability.argmax(dim=-1).item())
    state_index = int(state_probability.argmax(dim=-1).item())
    risk_index = int(risk_probability.argmax(dim=-1).item())
    return {
        "fault_present": bool(fault_index),
        "fault_index": fault_index,
        "fault_probability": fault_probability[0].cpu().tolist(),
        "state_index": state_index,
        "state": CLASSES[state_index],
        "state_probability": state_probability[0].cpu().tolist(),
        "risk_index": risk_index,
        "risk": RISK_NAMES[risk_index],
        "risk_probability": risk_probability[0].cpu().tolist(),
    }


def generate_report(diagnosis, task_id, device, report_dir):
    from src.report import generate_report_records
    from geohc.loading import load_report_model

    model, tokenizer = load_report_model(report_dir, device)
    row = {"id": 0, "task_id": task_id, "label_id": diagnosis["state_index"]}
    fixed = {0: {"state_prediction_direct": diagnosis["state_index"],
                 "risk_prediction": diagnosis["risk_index"]}}
    record = generate_report_records(model, tokenizer, [row], fixed, device, 1)[0]
    return {key: record[key] for key in ("sections", "response", "generated_tokens",
                                          "latency_seconds", "tokens_per_second")}


def main():
    parser = argparse.ArgumentParser(
        description="Run the source-routed vibration ensemble and optional GeoHC report model."
    )
    parser.add_argument("--source", choices=["XJTU", "JUST", "PU", "xjtu", "just", "pu"])
    parser.add_argument("--task", choices=sorted(TASKS), default="iv")
    parser.add_argument("--query", help="query vibration file (.npy/.csv/.txt/.json)")
    parser.add_argument("--reference", help="fault-free reference vibration file")
    parser.add_argument("--input-json", help="JSON containing signal arrays")
    parser.add_argument("--demo", action="store_true", help="run the downloaded MBHM demo record")
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="run deterministic synthetic signals without reading any recorded example",
    )
    parser.add_argument("--report-dir", type=Path, default=ROOT / "weights/report/geohc")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--output", help="optional output JSON path")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    query, reference, source = load_input(args)
    if not source:
        raise ValueError("a source is required; pass --source XJTU, JUST, or PU")
    source, models = load_ensemble(source, device)

    torch.cuda.synchronize() if device.type == "cuda" else None
    started = time.perf_counter()
    diagnosis = diagnose(models, query, reference, device)
    torch.cuda.synchronize() if device.type == "cuda" else None
    diagnosis_latency = time.perf_counter() - started

    task_id = TASKS[args.task]
    result = {
        "source": source,
        "task": args.task,
        "prediction": (
            diagnosis["fault_present"] if task_id == 0 else diagnosis["state"]
        ),
        "diagnosis": diagnosis,
        "diagnosis_latency_seconds": diagnosis_latency,
    }

    needs_report = task_id in {2, 3} and not args.no_report
    if needs_report:
        result["report"] = generate_report(diagnosis, task_id, device, args.report_dir)

    rendered = json.dumps(_jsonable(result), indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).expanduser().write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
