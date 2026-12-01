"""Step 2. Build DPO preference pairs from the rollouts.

Over-search (correct trajectories only):
    Starting after the first search result, at every point where the agent was about to search
    again, force the turn to start with OVER_SEARCH_PREFILL and let the model finish the answer.
    The first point where that answer is correct gives one pair, and we stop there.
        chosen   = forced answer turn
        rejected = the search turn the agent actually took at that point

Under-search (wrong trajectories only):
    Replace the final answer turn with UNDER_SEARCH_PREFILL, let the model write the query,
    and continue the episode once to the end (search, read, answer). If it ends correct:
        chosen   = the new search turn (prefill + query)
        rejected = the wrong answer turn the agent actually took
    The continuation is only used to check correctness; it is not part of the pair.

Every pair is one turn vs. one turn after the same context.
"""
import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from esa import config
from esa.agent import Rollout, is_correct, load_llm, run, sampling_params
from esa.metrics import em_check
from esa.retrieval import Retriever


def make_pair(kind, r, k, context, chosen, rejected):
    return {
        "type": kind,
        "id": r.meta["id"],
        "data_source": r.meta["data_source"],
        "k": k,
        "prompt": context,
        "chosen": chosen,
        "rejected": rejected,
    }


def over_search_pairs(llm, sp, retriever, rollouts, log):
    pairs = []
    # turns[0..m-2] are searches, turns[m-1] is the answer; points are k = 1..m-2
    cands = [(r, 1) for r in rollouts if is_correct(r) and len(r.turns) >= 3]
    while cands:
        branches = [r.branch(k, config.OVER_SEARCH_PREFILL) for r, k in cands]
        contexts = [b.context for b in branches]
        run(llm, branches, sp, retriever)
        nxt = []
        for (r, k), b, ctx in zip(cands, branches, contexts):
            t = b.turns[k]
            ok = t.kind == "answer" and em_check(t.answer, r.meta["golden_answers"])
            log.append({"type": "over", "id": r.meta["id"], "k": k, "turn": asdict(t), "correct": ok})
            if ok:
                pairs.append(make_pair("over", r, k, ctx, chosen=t.text, rejected=r.turns[k].text))
            elif k + 1 <= len(r.turns) - 2:
                nxt.append((r, k + 1))
        cands = nxt
    return pairs


def under_search_pairs(llm, sp, retriever, rollouts, log):
    pairs = []
    cands = [
        r for r in rollouts
        if r.answer is not None and not is_correct(r) and r.n_search < config.MAX_SEARCH
    ]
    branches = [r.branch(len(r.turns) - 1, config.UNDER_SEARCH_PREFILL) for r in cands]
    contexts = [b.context for b in branches]
    run(llm, branches, sp, retriever)
    for r, b, ctx in zip(cands, branches, contexts):
        k = len(r.turns) - 1
        t = b.turns[k]
        ok = t.kind == "search" and is_correct(b)
        log.append({
            "type": "under", "id": r.meta["id"], "k": k,
            "continuation": [asdict(x) for x in b.turns[k:]], "correct": ok,
        })
        if ok:
            pairs.append(make_pair("under", r, k, ctx, chosen=t.text, rejected=r.turns[k].text))
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=config.MODEL)
    p.add_argument("--rollouts", default="data/rollouts.jsonl")
    p.add_argument("--out", default="data/pairs.jsonl")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tp", type=int, default=1)
    a = p.parse_args()
    assert a.model, "Set MODEL in esa/config.py or pass --model"

    with open(a.rollouts) as f:
        rollouts = [Rollout.from_dict(json.loads(line)) for line in f]

    llm = load_llm(a.model, a.tp, a.seed)
    sp = sampling_params(a.temperature)
    retriever = Retriever()
    log = []
    pairs = over_search_pairs(llm, sp, retriever, rollouts, log)
    pairs += under_search_pairs(llm, sp, retriever, rollouts, log)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for x in pairs:
            f.write(json.dumps(x) + "\n")
    base = os.path.splitext(a.out)[0]
    with open(base + "_branches.jsonl", "w") as f:
        for x in log:
            f.write(json.dumps(x) + "\n")

    stats = {
        "rollouts": len(rollouts),
        "pairs": dict(Counter(f"{x['type']}/{x['data_source']}" for x in pairs)),
        "over_k": dict(Counter(x["k"] for x in pairs if x["type"] == "over")),
        "branches_tried": dict(Counter(x["type"] for x in log)),
    }
    with open(base + "_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
