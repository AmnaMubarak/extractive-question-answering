"""SQuAD 1.1 Exact Match and token-level F1.

Normalization follows the official SQuAD evaluation script: lowercase, strip
punctuation, drop the articles a/an/the, and collapse whitespace. A question
with several gold answers is scored by the best gold span.
"""

from __future__ import annotations

import collections
import re
import string


ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text: str) -> str:
    lowered = text.lower()
    without_punct = "".join(ch for ch in lowered if ch not in set(string.punctuation))
    without_articles = ARTICLES.sub(" ", without_punct)
    return " ".join(without_articles.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_over_golds(metric, prediction: str, golds: list[str]) -> float:
    if not golds:
        return 0.0
    return max(metric(prediction, gold) for gold in golds)


def score_predictions(examples, predictions: dict[str, str]) -> dict:
    """Return Exact Match and F1 on the 0-100 scale used by the SQuAD leaderboard."""
    em_total = 0.0
    f1_total = 0.0
    for example in examples:
        golds = [answer["text"] for answer in example.answers]
        prediction = predictions.get(example.qid, "")
        em_total += best_over_golds(exact_match, prediction, golds)
        f1_total += best_over_golds(token_f1, prediction, golds)
    n = max(1, len(examples))
    return {
        "exact_match": 100.0 * em_total / n,
        "f1": 100.0 * f1_total / n,
        "n": len(examples),
    }


def score_one(example, prediction: str) -> dict:
    golds = [answer["text"] for answer in example.answers]
    return {
        "exact_match": best_over_golds(exact_match, prediction, golds),
        "f1": best_over_golds(token_f1, prediction, golds),
    }
