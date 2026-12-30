"""Merge a local task adapter into Qwen, then encode the report backbone."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from geohc.encode import compress_params
from src.hyper_config import QWEN_WEIGHTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=QWEN_WEIGHTS)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("weights/report/geohc"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if not (args.lora / "adapter_config.json").is_file():
        parser.error("Expected the task LoRA directory with adapter_config.json")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32, local_files_only=True)
    model = PeftModel.from_pretrained(model, args.lora).merge_and_unload().eval().to(device)
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError("Expected tied input and output embeddings")
    profile = dict(rect_l=0.1, num_inner_list=[196, 225, 289, 324], class_max=5,
                   loss_max=0.001, loss_hope=0.001, stop_threshold=[True, 0.006])
    options = {**profile, "stop_threshold": profile["stop_threshold"].copy()}
    with torch.no_grad():
        packed, reconstructed = compress_params(model, **options, device=device)
    del reconstructed
    packed = {k: v.detach().cpu().contiguous() for k, v in packed.items()
              if not k.startswith("lm_head.weight.")}
    args.output.mkdir(exist_ok=True, parents=True)
    dest = args.output / "hyper_model.safetensors"
    save_file(packed, dest)
    skeleton = args.output / "bearllm_skeleton"
    AutoTokenizer.from_pretrained(args.base, local_files_only=True).save_pretrained(skeleton)
    model.config.save_pretrained(skeleton)
    metadata = dict(profile=profile, tied_output=True, packed_bytes=dest.stat().st_size,
                    unique_fp32_bytes=sum(p.numel() * 4 for p in model.parameters()))
    (args.output / "hyper_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
