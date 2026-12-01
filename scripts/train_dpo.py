"""Step 3. DPO on the search-decision pairs. Policy and frozen reference both start from the RL checkpoint.

    accelerate launch --config_file configs/accelerate_zero3.yaml scripts/train_dpo.py --output_dir ckpt/dpo
    # ablations
    ... --pair_types over  --output_dir ckpt/dpo_wo_under
    ... --pair_types under --output_dir ckpt/dpo_wo_over
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from esa import config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=config.MODEL)
    p.add_argument("--pairs", default="data/pairs.jsonl")
    p.add_argument("--pair_types", default="over,under")
    p.add_argument("--output_dir", default="ckpt/dpo")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-7)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--batch_size", type=int, default=64, help="global batch size")
    p.add_argument("--per_device_batch_size", type=int, default=1)
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--max_prompt_length", type=int, default=3584)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    assert a.model, "Set MODEL in esa/config.py or pass --model"

    types = set(a.pair_types.split(","))
    ds = load_dataset("json", data_files=a.pairs, split="train")
    ds = ds.filter(lambda x: x["type"] in types).select_columns(["prompt", "chosen", "rejected"])

    world = int(os.environ.get("WORLD_SIZE", 1))
    grad_accum = max(1, a.batch_size // (a.per_device_batch_size * world))

    args = DPOConfig(
        output_dir=a.output_dir,
        beta=a.beta,
        loss_type="sigmoid",
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.per_device_batch_size,
        gradient_accumulation_steps=grad_accum,
        max_length=a.max_length,
        max_prompt_length=a.max_prompt_length,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=a.seed,
    )

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    ref_model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)

    # Note: TRL appends EOS to chosen/rejected. At inference the turn is cut at </search> or
    # </answer> by the stop strings, so the extra EOS after a search turn is never reached.
    trainer = DPOTrainer(model=model, ref_model=ref_model, args=args, train_dataset=ds, processing_class=tok)
    trainer.train()
    trainer.save_model(a.output_dir)
    tok.save_pretrained(a.output_dir)


if __name__ == "__main__":
    main()
