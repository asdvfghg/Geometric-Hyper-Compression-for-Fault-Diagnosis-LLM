"""Apply the GeoHC codec to a multi-task vibration expert."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file


from geohc.encode import compress_params
from models.multitask_fcn import MultiTaskFaultNetwork  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rect-l", type=float, default=0.1)
    parser.add_argument("--num-inner", default="196,225,289,324")
    parser.add_argument("--class-max", type=int, default=5)
    parser.add_argument("--loss-max", type=float, default=1e-3)
    parser.add_argument("--loss-hope", type=float, default=1e-3)
    parser.add_argument("--stop-mae", type=float, default=6e-3)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(run_dir / "multitask.pth", map_location="cpu")
    model = MultiTaskFaultNetwork(
        use_transforms=checkpoint["use_transforms"]
    )
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    device = args.device if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    origin_state = {
        key: value.detach().to(torch.float32).cpu()
        for key, value in model.state_dict().items()
    }
    origin_size = sum(
        value.numel() * value.element_size() for value in origin_state.values()
    )
    configured_state = {
        key: value.to(device) for key, value in model.state_dict().items()
    }
    model.load_state_dict(configured_state)

    started = time.time()
    encoded, reconstructed = compress_params(
        model,
        args.rect_l,
        [int(value) for value in args.num_inner.split(",")],
        args.class_max,
        args.loss_max,
        args.loss_hope,
        [True, args.stop_mae],
        torch.device(device),
        origin_dtype=torch.float32,
    )
    elapsed = time.time() - started
    artifact_path = out_dir / "hyper_model.safetensors"
    save_file(
        {
            key: value.detach().cpu().contiguous()
            for key, value in encoded.items()
        },
        artifact_path,
    )

    def reconstructed_tensor(name):
        if name in reconstructed:
            return reconstructed[name]
        origin_name = name + ".origin_param"
        if origin_name in reconstructed:
            return reconstructed[origin_name]
        return None

    missing = [
        name
        for name in model.state_dict()
        if reconstructed_tensor(name) is None
    ]
    missing = sorted(missing)
    if missing:
        raise RuntimeError(f"codec did not reconstruct tensors: {missing[:10]}")
    decompressed_state = {
        key: reconstructed_tensor(key).detach().cpu().to(torch.float32)
        for key in model.state_dict()
    }
    torch.save(
        {
            "state_dict": decompressed_state,
            "use_transforms": bool(checkpoint["use_transforms"]),
        },
        out_dir / "multitask.pth",
    )

    max_abs_error = 0.0
    weighted_abs_error = 0.0
    total_parameters = 0
    for key, original in origin_state.items():
        restore = decompressed_state[key]
        if original.numel() == 0:
            continue
        error = float((restore - original).abs().max())
        max_abs_error = max(max_abs_error, error)
        weighted_abs_error += float((restore - original).abs().sum())
        total_parameters += original.numel()

    artifact_size = artifact_path.stat().st_size
    metadata = {
        "source_run_dir": str(run_dir),
        "output_dir": str(out_dir),
        "use_transforms": bool(checkpoint["use_transforms"]),
        "profile": {
            "rect_l": args.rect_l,
            "num_inner": [int(value) for value in args.num_inner.split(",")],
            "class_max": args.class_max,
            "loss_max": args.loss_max,
            "loss_hope": args.loss_hope,
            "stop_mae": args.stop_mae,
        },
        "origin_size_bytes": origin_size,
        "artifact_size_bytes": artifact_size,
        "compression_ratio": origin_size / artifact_size,
        "max_abs_reconstruction_error": max_abs_error,
        "mean_abs_reconstruction_error": weighted_abs_error
        / max(total_parameters, 1),
        "compression_seconds": elapsed,
    }
    (out_dir / "geohc_compression.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
