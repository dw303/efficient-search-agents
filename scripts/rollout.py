"""Step 1. Generate one trajectory per training question with the RL checkpoint."""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer

from esa import config
from esa.agent import Rollout, is_correct, load_llm, run, sampling_params
from esa.data import build_prompt, load_split, sample
from esa.retrieval import Retriever


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=config.MODEL)
    p.add_argument("--n_per_dataset", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--out", default="data/rollouts.jsonl")
    a = p.parse_args()
    assert a.model, "Set MODEL in esa/config.py or pass --model"

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = []
    for name in config.TRAIN_SETS:
        rows += sample(load_split(name, "train"), a.n_per_dataset, a.seed)
    rollouts = [Rollout(build_prompt(tok, r["question"]), meta=r) for r in rows]

    llm = load_llm(a.model, a.tp, a.seed)
    run(llm, rollouts, sampling_params(a.temperature), Retriever())

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    stats = defaultdict(lambda: {"n": 0, "correct": 0, "search": 0})
    with open(a.out, "w") as f:
        for r in rollouts:
            d = r.to_dict()
            d["correct"] = is_correct(r)
            f.write(json.dumps(d) + "\n")
            s = stats[r.meta["data_source"]]
            s["n"] += 1
            s["correct"] += d["correct"]
            s["search"] += r.n_search
    for name, s in stats.items():
        print(f"{name}: n={s['n']} EM={s['correct'] / s['n']:.3f} avg_search={s['search'] / s['n']:.2f}")


if __name__ == "__main__":
    main()
