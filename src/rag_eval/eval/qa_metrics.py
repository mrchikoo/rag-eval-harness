"""Answer-level metrics, matching the official HotpotQA evaluation script.

normalize: lowercase, strip punctuation and articles (a/an/the), collapse whitespace.
F1: token overlap; if either side normalises to yes/no/noanswer, it must match exactly.
"""

from __future__ import annotations

import re
import string
from collections import Counter

ABSTAIN = "i don't know"


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> float:
    p, g = normalize_answer(prediction), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (p in special or g in special) and p != g:
        return 0.0
    p_toks, g_toks = p.split(), g.split()
    common = Counter(p_toks) & Counter(g_toks)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p_toks), same / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def is_abstention(prediction: str) -> bool:
    return normalize_answer(prediction) in {normalize_answer(ABSTAIN), "unknown", "i dont know"}
