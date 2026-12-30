"""Fine-tune BearLLM LoRA on the grouped training split only."""

import argparse
import json
import os
import random
import sqlite3
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _disable_unused_peft_torchao_dispatch():
    """Keep ordinary LoRA loading independent of an incompatible torchao install."""
    try:
        import peft.tuners.lora.torchao as peft_lora_torchao

        peft_lora_torchao.is_torchao_available = lambda: False
    except ImportError:
        pass


_disable_unused_peft_torchao_dispatch()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)


class GroupedCorpusDataset(Dataset):
    def __init__(self, corpus, split, tokenizer, dataset_filter=None):
        train_ids = set(split["splits"]["train"]["query_ids"])
        selected = [record for record in corpus if int(record["id"]) in train_ids]
        if len(selected) != len(train_ids):
            raise RuntimeError("training split contains IDs absent from the corpus")
        if dataset_filter:
            from src.hyper_config import MBHM_DATASET


            with sqlite3.connect(
                Path(MBHM_DATASET) / "metadata.sqlite"
            ) as connection:
                condition_dataset = {
                    int(condition_id): dataset
                    for condition_id, dataset in connection.execute(
                        "SELECT condition_id,dataset FROM condition"
                    )
                }
            self.records = [
                record
                for record in selected
                if condition_dataset[int(record["condition_id"])]
                in dataset_filter
            ]
        else:
            self.records = selected
        self.tokenizer = tokenizer

        # Imported lazily so BEARLLM_WEIGHTS points at the grouped run directory.
        from src.fine_tuning import (
            encode_sample_id,
            mod_xt_for_qwen,
            signal_token_id,
        )

        self.encode_sample_id = encode_sample_id
        self.mod_xt_for_qwen = mod_xt_for_qwen
        self.signal_token_id = signal_token_id

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        signal_ids = self.signal_token_id + self.encode_sample_id(int(record["id"]))
        user_part1, user_part2 = self.mod_xt_for_qwen(record["instruction"])
        ids1 = self.tokenizer(
            user_part1, return_tensors="pt", add_special_tokens=False
        ).input_ids[0]
        ids2 = self.tokenizer(
            user_part2, return_tensors="pt", add_special_tokens=False
        ).input_ids[0]
        user_ids = torch.cat([ids1, signal_ids, ids2])
        response_ids = self.tokenizer(
            record["response"], return_tensors="pt", add_special_tokens=False
        ).input_ids[0]
        input_ids = torch.cat(
            [user_ids, response_ids, torch.tensor([self.tokenizer.pad_token_id])]
        )
        labels = torch.cat(
            [
                torch.full_like(user_ids, -100),
                response_ids,
                torch.tensor([self.tokenizer.pad_token_id]),
            ]
        )
        return {
            "input_ids": input_ids.long(),
            "attention_mask": torch.ones_like(input_ids, dtype=torch.long),
            "labels": labels.long(),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="splits/full10.json")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=4)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument(
        "--adapter-source",
        default="",
        help=(
            "Directory containing vibration_adapter.pth. Defaults to --run-dir; "
            "use this to share the locked split's encoder across tuning runs."
        ),
    )
    parser.add_argument(
        "--datasets",
        default="",
        help="optional comma-separated source dataset filter for a domain expert",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_source = (
        Path(args.adapter_source).resolve() if args.adapter_source else run_dir
    )
    os.environ["BEARLLM_WEIGHTS"] = str(adapter_source)
    if adapter_source != run_dir:
        link = run_dir / "vibration_adapter.pth"
        if not link.exists():
            link.symlink_to(adapter_source / "vibration_adapter.pth")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    from peft import LoraConfig, TaskType, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, Trainer, TrainingArguments

    from src.fine_tuning import collate_fn, get_bearllm
    from src.hyper_config import MBHM_DATASET, QWEN_WEIGHTS

    corpus = json.loads(Path(MBHM_DATASET, "corpus.json").read_text())
    split = json.loads(Path(args.split).read_text())
    tokenizer = AutoTokenizer.from_pretrained(QWEN_WEIGHTS)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    dataset_filter = {
        item.strip() for item in args.datasets.split(",") if item.strip()
    }
    dataset = GroupedCorpusDataset(
        corpus,
        split,
        tokenizer,
        dataset_filter=dataset_filter or None,
    )
    if len(dataset) == 0:
        raise RuntimeError("domain dataset filter selected no training queries")

    model = get_bearllm(train_mode=True)
    lora_config = LoraConfig(
        target_modules="all-linear",
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(run_dir / "lora"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        logging_steps=10,
        num_train_epochs=args.epochs,
        save_strategy="no",
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collate_fn,
    )
    trainer.train()
    trainer.model.save_pretrained(run_dir / "lora")

    metadata = {
        "split_fingerprint_sha256": split["fingerprint_sha256"],
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "train_queries": len(dataset),
        "train_groups": len(split["splits"]["train"]["groups"]),
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "adapter_source": str(adapter_source),
        "datasets": sorted(dataset_filter),
        "final_log": trainer.state.log_history[-1] if trainer.state.log_history else None,
        "test_used_during_training": False,
        "calibration_used_during_training": False,
    }
    (run_dir / "lora_training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"saved LoRA to {run_dir / 'lora'}")


if __name__ == "__main__":
    main()
