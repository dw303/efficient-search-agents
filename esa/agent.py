"""Multi-turn search agent: generate a turn, run the search, append the results, repeat.

A trajectory is a list of turns. Every turn except the last is a search turn
(<think> ... </think> <search> q </search>, followed by the retrieved <information>);
the last turn is an answer turn (<answer> a </answer>) or an invalid one.
"""
import copy
import re
from dataclasses import asdict, dataclass, field

from vllm import LLM, SamplingParams

from . import config
from .metrics import em_check
from .retrieval import format_info

SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)


@dataclass
class Turn:
    text: str          # what the model wrote in this turn (including any prefill)
    kind: str          # "search" | "answer" | "invalid"
    query: str = ""
    answer: str = ""
    info: str = ""     # retrieved documents appended after a search turn

    def full(self):
        return self.text + self.info


def parse_turn(text: str) -> Turn:
    tail = text.rstrip()
    if tail.endswith("</answer>"):
        m = ANSWER_RE.findall(text)
        if m:
            return Turn(text, "answer", answer=m[-1].strip())
    if tail.endswith("</search>"):
        m = SEARCH_RE.findall(text)
        if m and m[-1].strip():
            return Turn(text, "search", query=m[-1].strip())
    return Turn(text, "invalid")


@dataclass
class Rollout:
    prompt: str                                  # chat-templated question
    turns: list = field(default_factory=list)
    prefill: str = ""                            # forced start of the next turn
    meta: dict = field(default_factory=dict)     # id, data_source, question, golden_answers

    @property
    def context(self):
        return self.prompt + "".join(t.full() for t in self.turns)

    @property
    def n_search(self):
        return sum(t.kind == "search" for t in self.turns)

    @property
    def done(self):
        return bool(self.turns) and self.turns[-1].kind != "search"

    @property
    def answer(self):
        if self.turns and self.turns[-1].kind == "answer":
            return self.turns[-1].answer
        return None

    def branch(self, k: int, prefill: str) -> "Rollout":
        """Copy of this trajectory cut right before turn k, with the next turn forced to start with `prefill`."""
        return Rollout(self.prompt, copy.deepcopy(self.turns[:k]), prefill, dict(self.meta))

    def to_dict(self):
        return {"prompt": self.prompt, "turns": [asdict(t) for t in self.turns], "meta": self.meta}

    @classmethod
    def from_dict(cls, d):
        return cls(d["prompt"], [Turn(**t) for t in d["turns"]], meta=d.get("meta", {}))


def is_correct(r: Rollout) -> bool:
    return em_check(r.answer, r.meta["golden_answers"])


def load_llm(model: str, tp: int = 1, seed: int = 0) -> LLM:
    return LLM(
        model=model,
        tensor_parallel_size=tp,
        dtype="bfloat16",
        max_model_len=config.MAX_MODEL_LEN,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.85,
        seed=seed,
    )


def sampling_params(temperature: float) -> SamplingParams:
    return SamplingParams(
        temperature=temperature,
        top_p=1.0,
        max_tokens=config.MAX_TURN_TOKENS,
        stop=["</search>", "</answer>"],
        include_stop_str_in_output=True,
    )


def run(llm, rollouts, sampling, retriever, max_search=config.MAX_SEARCH):
    """Advance every unfinished rollout until it answers, stops, or runs out of search budget."""
    active = [r for r in rollouts if not r.done]
    while active:
        outs = llm.generate([r.context + r.prefill for r in active], sampling, use_tqdm=False)
        searching = []
        for r, o in zip(active, outs):
            over_budget = r.n_search >= max_search
            turn = parse_turn(r.prefill + o.outputs[0].text)
            r.prefill = ""
            if turn.kind == "search" and over_budget:
                turn.kind = "invalid"   # no budget left: a further search ends the trajectory
            r.turns.append(turn)
            if turn.kind == "search":
                searching.append(r)
        if searching:
            results = retriever.search([r.turns[-1].query for r in searching])
            for r, docs in zip(searching, results):
                r.turns[-1].info = format_info(docs)
        active = [r for r in active if not r.done]
    return rollouts
