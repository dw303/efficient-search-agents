"""Exact match, same normalization as Search-R1."""
import re
import string


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_check(pred, golds) -> bool:
    if pred is None:
        return False
    if isinstance(golds, str):
        golds = [golds]
    p = normalize_answer(pred)
    return any(normalize_answer(g) == p for g in golds)
