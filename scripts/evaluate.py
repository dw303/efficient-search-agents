"""Step 4. Accuracy (EM), average search calls, and latency on the seven QA benchmarks.

Accuracy and search calls use greedy decoding over the full split.
Latency is end-to-end per question (generation + retrieval) with batch size 1;
run it with --tp 1 on a single GPU to match the reported setting.
Per-question trajectories are always written to <out_dir>/<dataset>.jsonl.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer

from esa import config
from esa.agent import Rollout, is_correct, load_llm, run, sampling_params
from esa.data import build_prompt, load_split
from esa.retrieval import Retriever


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=config.MODEL)
    p.add_argument("--datasets", default=",".join(config.EVAL_SETS))
    p.add_argument("--limit", type=int, default=None, help="questions per dataset (default: all)")
    p.add_argument("--latency_n", type=int, default=0, help="questions per dataset timed at batch size 1")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--out_dir", default="results")
    a = p.parse_args()
    assert a.model, "Set MODEL in esa/config.py or pass --model"

    tok = AutoTokenizer.from_pretrained(a.model)
    llm = load_llm(a.model, a.tp)
    sp = sampling_params(a.temperature)
    retriever = Retriever()
    os.makedirs(a.out_dir, exist_ok=True)

    summary = {}
    for name in a.datasets.split(","):
        rows = load_split(name, config.EVAL_SETS[name])[: a.limit]
        rollouts = [Rollout(build_prompt(tok, r["question"]), meta=r) for r in rows]
        run(llm, rollouts, sp, retriever)

        with open(os.path.join(a.out_dir, f"{name}.jsonl"), "w") as f:
            for r in rollouts:
                d = r.to_dict()
                d["correct"] = is_correct(r)
                d["n_search"] = r.n_search
                f.write(json.dumps(d) + "\n")

        res = {
            "n": len(rollouts),
            "acc": sum(map(is_correct, rollouts)) / len(rollouts),
            "avg_search_calls": sum(r.n_search for r in rollouts) / len(rollouts),
        }

        if a.latency_n:
            timed = rows[: a.latency_n]
            for r in timed[:5]:  # warm-up
                run(llm, [Rollout(build_prompt(tok, r["question"]), meta=r)], sp, retriever)
            lat = []
            for r in timed:
                ro = Rollout(build_prompt(tok, r["question"]), meta=r)
                t0 = time.perf_counter()
                run(llm, [ro], sp, retriever)
                lat.append(time.perf_counter() - t0)
            res["avg_latency_s"] = sum(lat) / len(lat)
            res["latency_n"] = len(lat)

        summary[name] = res
        print(name, json.dumps(res))

    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
