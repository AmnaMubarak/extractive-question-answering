"""Error groups and the paragraph-length study that motivates sliding windows."""

from __future__ import annotations

import re

from src.metrics import normalize_answer, score_one


MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
NUMBER_RE = re.compile(r"\d")
NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")


def _has_month(text: str) -> bool:
    return any(re.search(rf"\b{month}\b", text.lower()) for month in MONTHS)


def answer_category(example) -> str:
    """A single primary label, used so the category table partitions the dev set."""
    text = example.first_answer()["text"]
    if _has_month(text) or re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", text):
        return "date"
    if NUMBER_RE.search(text):
        return "number"
    if NAME_RE.search(text) or re.fullmatch(r"[A-Z][a-z]+", text):
        return "name"
    if len(text.split()) >= 3:
        return "multi-word"
    if len(text.split()) == 1:
        return "single-word"
    return "other"


def category_breakdown(examples, predictions: dict[str, str], answerable: dict[str, bool] | None = None) -> list[dict]:
    buckets = {}
    for example in examples:
        label = answer_category(example)
        scores = score_one(example, predictions.get(example.qid, ""))
        row = buckets.setdefault(label, {"category": label, "n": 0, "em": 0.0, "f1": 0.0, "covered": 0})
        row["n"] += 1
        row["em"] += scores["exact_match"]
        row["f1"] += scores["f1"]
        if answerable is None or answerable.get(example.qid, True):
            row["covered"] += 1
    table = []
    for row in buckets.values():
        n = max(1, row["n"])
        table.append(
            {
                "category": row["category"],
                "n": row["n"],
                "exact_match": 100.0 * row["em"] / n,
                "f1": 100.0 * row["f1"] / n,
                "answer_visible_pct": 100.0 * row["covered"] / n,
            }
        )
    order = ["single-word", "multi-word", "name", "number", "date", "other"]
    table.sort(key=lambda item: order.index(item["category"]) if item["category"] in order else 99)
    return table


def _snippet(context: str, answer_start: int, answer_text: str, radius: int = 80) -> str:
    left = max(0, answer_start - radius)
    right = min(len(context), answer_start + len(answer_text) + radius)
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(context) else ""
    return prefix + context[left:right].replace("\n", " ") + suffix


def explain_error(example, prediction: str, answerable: bool) -> str:
    gold = example.first_answer()["text"]
    gold_tokens = set(normalize_answer(gold).split())
    pred_tokens = set(normalize_answer(prediction).split())
    reasons = []
    if not answerable:
        reasons.append(
            "The gold answer does not fit inside the paragraph tokens this model was allowed to read, "
            "so the correct span was never an option."
        )
    if not prediction.strip():
        reasons.append("The model declined the span, which yields an empty answer.")
    elif gold_tokens and pred_tokens and gold_tokens < pred_tokens:
        reasons.append(
            "The prediction contains the gold answer plus extra words, so the end boundary is too wide "
            "and exact match fails."
        )
    elif gold_tokens and pred_tokens and pred_tokens < gold_tokens:
        reasons.append("The prediction is only a piece of the gold answer, so the span is too tight.")
    elif gold_tokens and pred_tokens and gold_tokens & pred_tokens:
        reasons.append("Some gold words were recovered, but the boundaries do not match.")
    elif prediction.strip():
        reasons.append(
            "The predicted words do not overlap the gold answer. The paragraph usually contains another "
            "entity of a similar type, and the model selected that one."
        )
    label = answer_category(example)
    if label in {"number", "date"}:
        reasons.append("Several numbers or dates in one paragraph are a common source of this confusion.")
    elif label == "name":
        reasons.append("Person and place names in the same passage are easy to swap when the question is underspecified to the model.")
    elif label == "multi-word":
        reasons.append("Multi-word answers leave more chances to start or stop on the wrong token.")
    return " ".join(reasons)


def collect_errors(examples, predictions: dict[str, str], answerable: dict[str, bool], limit: int = 12) -> list[dict]:
    """Pick a diverse set of mistakes rather than the first failures in the file."""
    grouped = {label: [] for label in ("date", "number", "name", "multi-word", "single-word", "other")}
    for example in examples:
        prediction = predictions.get(example.qid, "")
        scores = score_one(example, prediction)
        if scores["exact_match"] == 1.0:
            continue
        label = answer_category(example)
        grouped[label].append((example, prediction, scores))

    selected = []
    per_group = 3
    for label in ("date", "number", "name", "multi-word", "single-word", "other"):
        # Prefer mistakes with little overlap, then partial overlaps, so the report shows real failures.
        rows = sorted(grouped[label], key=lambda item: item[2]["f1"])
        for example, prediction, scores in rows[:per_group]:
            gold = example.first_answer()
            selected.append(
                {
                    "id": example.qid,
                    "title": example.title,
                    "category": label,
                    "question": example.question,
                    "gold": gold["text"],
                    "prediction": prediction,
                    "exact_match": scores["exact_match"],
                    "f1": scores["f1"],
                    "answer_visible": bool(answerable.get(example.qid, False)),
                    "context_snippet": _snippet(example.context, gold["answer_start"], gold["text"]),
                    "reason": explain_error(example, prediction, bool(answerable.get(example.qid, False))),
                }
            )
            if len(selected) >= limit:
                return selected
    return selected


def recovered_by_windows(examples, trunc_predictions, window_predictions, limit: int = 8) -> list[dict]:
    """Questions the truncated model misses and the windowed model gets mostly right."""
    recovered = []
    for example in examples:
        trunc = score_one(example, trunc_predictions.get(example.qid, ""))
        window = score_one(example, window_predictions.get(example.qid, ""))
        if trunc["f1"] < 0.3 and window["f1"] >= 0.8:
            gold = example.first_answer()
            recovered.append(
                {
                    "id": example.qid,
                    "question": example.question,
                    "gold": gold["text"],
                    "truncation_prediction": trunc_predictions.get(example.qid, ""),
                    "window_prediction": window_predictions.get(example.qid, ""),
                    "answer_start": gold["answer_start"],
                    "context_chars": len(example.context),
                }
            )
    recovered.sort(key=lambda row: row["answer_start"], reverse=True)
    return recovered[:limit]
