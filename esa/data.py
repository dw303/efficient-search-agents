"""Dataset loading and prompt construction."""
import random

from datasets import load_dataset

from . import config


def load_split(name: str, split: str):
    ds = load_dataset("RUC-NLPIR/FlashRAG_datasets", name, split=split)
    return [
        {
            "id": f"{name}_{split}_{i}",
            "data_source": name,
            "question": ex["question"],
            "golden_answers": list(ex["golden_answers"]),
        }
        for i, ex in enumerate(ds)
    ]


def sample(rows, n, seed):
    if n is None or n >= len(rows):
        return rows
    return random.Random(seed).sample(rows, n)


def build_prompt(tokenizer, question: str) -> str:
    q = question.strip()
    if not q.endswith("?"):
        q += "?"
    content = config.PROMPT.format(question=q)
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
        )
    return content
