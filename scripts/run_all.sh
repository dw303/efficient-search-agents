#!/bin/bash
# Full pipeline. Start the retriever first (retriever/server.py) and set MODEL to the RL checkpoint.
set -euo pipefail
MODEL=${MODEL:-PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-grpo-v0.2}
TP=${TP:-4}

python scripts/rollout.py     --model "$MODEL" --tp "$TP" --n_per_dataset 10000
python scripts/build_pairs.py --model "$MODEL" --tp "$TP"

ACC="accelerate launch --config_file configs/accelerate_zero3.yaml scripts/train_dpo.py --model $MODEL"
$ACC --pair_types over,under --output_dir ckpt/dpo
$ACC --pair_types under      --output_dir ckpt/dpo_wo_over    # w/o over-search pairs
$ACC --pair_types over       --output_dir ckpt/dpo_wo_under   # w/o under-search pairs

for CKPT in "$MODEL" ckpt/dpo ckpt/dpo_wo_over ckpt/dpo_wo_under; do
  python scripts/evaluate.py --model "$CKPT" --tp 1 --latency_n 500 \
    --out_dir "results/$(basename "$CKPT")"
done
