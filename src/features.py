"""Turn question-paragraph pairs into encoder features with answer spans.

The question and paragraph are packed into one sequence:

    [CLS] question tokens [SEP] paragraph tokens [SEP]

Two input policies share this format.

* Truncation keeps only the first paragraph tokens that fit.
* Overlapping windows slide that paragraph budget forward. The stride is the
  number of tokens shared by consecutive windows, which is how answers past
  the encoder limit are brought back into view.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from src.data import Example


WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass
class InputFeature:
    example_id: str
    input_ids: list
    attention_mask: list
    token_type_ids: list
    start_position: int
    end_position: int
    offset_mapping: list
    sequence_ids: list
    answerable: bool
    window_index: int


class WordTokenizer:
    """Whitespace and punctuation tokenizer with a vocabulary learned from the training pool.

    Character offsets point into the original string, so a predicted token span can be
    converted back to the paragraph without losing capitalization.
    """

    def __init__(self) -> None:
        self.token_to_id = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3}

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def cls_id(self) -> int:
        return 1

    @property
    def sep_id(self) -> int:
        return 2

    @property
    def unk_id(self) -> int:
        return 3

    def __len__(self) -> int:
        return len(self.token_to_id)

    def train(self, texts: list[str], min_freq: int = 2, max_size: int = 20000) -> None:
        counts = {}
        for text in texts:
            for match in WORD_RE.finditer(text.lower()):
                token = match.group()
                counts[token] = counts.get(token, 0) + 1
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        for token, count in ranked:
            if len(self.token_to_id) >= max_size:
                break
            if count < min_freq:
                break
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids = []
        offsets = []
        for match in WORD_RE.finditer(text):
            token = match.group().lower()
            ids.append(self.token_to_id.get(token, self.unk_id))
            offsets.append((match.start(), match.end()))
        return ids, offsets

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"token_to_id": self.token_to_id}, handle)

    @classmethod
    def load(cls, path) -> "WordTokenizer":
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        tokenizer = cls()
        tokenizer.token_to_id = {token: int(index) for token, index in payload["token_to_id"].items()}
        return tokenizer


def wordpiece_encode(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_attention_mask=False,
        verbose=False,
    )
    ids = [int(token_id) for token_id in encoded["input_ids"]]
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    return ids, offsets


def _question_limit(n_question_tokens: int, max_length: int) -> int:
    # Leave room for three special tokens and at least 16 paragraph tokens.
    cap = min(64, n_question_tokens, max_length - 19)
    return max(1, cap)


def slice_windows(ids: list[int], offsets: list, budget: int, doc_stride: int):
    """Return paragraph slices. doc_stride is the overlap between consecutive windows."""
    if budget <= 0:
        raise ValueError("The sequence budget leaves no room for paragraph tokens.")
    if doc_stride <= 0 or len(ids) <= budget:
        return [(ids[:budget], offsets[:budget])]
    overlap = min(doc_stride, budget - 1)
    step = max(1, budget - overlap)
    windows = []
    start = 0
    while start < len(ids):
        windows.append((ids[start : start + budget], offsets[start : start + budget]))
        if start + budget >= len(ids):
            break
        start += step
    return windows


def align_answer(offsets, sequence_ids, answers, cls_index: int = 0):
    """Map a character answer onto token indexes inside the paragraph segment.

    Returns the [CLS] position when truncation or the current window does not
    contain the full answer. Those features are kept so the model can learn
    that the answer is absent from this view.
    """
    context_positions = [index for index, segment in enumerate(sequence_ids) if segment == 1]
    if not context_positions or not answers:
        return cls_index, cls_index, False

    for answer in answers:
        start_char = int(answer["answer_start"])
        end_char = start_char + len(answer["text"])
        first = context_positions[0]
        last = context_positions[-1]
        if offsets[first][0] > start_char or offsets[last][1] < end_char:
            continue
        start = first
        while start <= last and offsets[start][0] <= start_char:
            start += 1
        span_start = start - 1
        end = last
        while end >= first and offsets[end][1] >= end_char:
            end -= 1
        span_end = end + 1
        if first <= span_start <= span_end <= last:
            return span_start, span_end, True
    return cls_index, cls_index, False


def featurize_example(example: Example, encode_fn, cls_id: int, sep_id: int, max_length: int, doc_stride: int):
    question_ids, _ = encode_fn(example.question)
    context_ids, context_offsets = encode_fn(example.context)
    question_ids = question_ids[: _question_limit(len(question_ids), max_length)]
    context_budget = max_length - len(question_ids) - 3
    windows = slice_windows(context_ids, context_offsets, context_budget, doc_stride)

    features = []
    for window_index, (window_ids, window_offsets) in enumerate(windows):
        input_ids = [cls_id] + question_ids + [sep_id] + window_ids + [sep_id]
        token_type_ids = [0] * (len(question_ids) + 2) + [1] * (len(window_ids) + 1)
        sequence_ids = [-1] + [0] * len(question_ids) + [-1] + [1] * len(window_ids) + [-1]
        offset_mapping = [(0, 0)] * (len(question_ids) + 2) + list(window_offsets) + [(0, 0)]
        if not (len(input_ids) == len(token_type_ids) == len(sequence_ids) == len(offset_mapping)):
            raise RuntimeError("Feature fields drifted out of alignment.")
        if len(input_ids) > max_length:
            raise RuntimeError("Feature exceeded max_length.")
        start, end, answerable = align_answer(offset_mapping, sequence_ids, example.answers)
        features.append(
            InputFeature(
                example_id=example.qid,
                input_ids=input_ids,
                attention_mask=[1] * len(input_ids),
                token_type_ids=token_type_ids,
                start_position=start,
                end_position=end,
                offset_mapping=offset_mapping,
                sequence_ids=sequence_ids,
                answerable=answerable,
                window_index=window_index,
            )
        )
    return features


def build_features(examples: list[Example], encode_fn, cls_id: int, sep_id: int, max_length: int, doc_stride: int):
    features = []
    for example in examples:
        features.extend(featurize_example(example, encode_fn, cls_id, sep_id, max_length, doc_stride))
    return features


def coverage_stats(examples: list[Example], encode_fn, max_length: int, doc_stride: int) -> dict:
    """Share of gold answers that survive truncation, and that survive windowing."""
    truncated = 0
    windowed = 0
    window_count = 0
    for example in examples:
        features = featurize_example(example, encode_fn, cls_id=0, sep_id=1, max_length=max_length, doc_stride=doc_stride)
        window_count += len(features)
        if features and features[0].answerable:
            truncated += 1
        if any(feature.answerable for feature in features):
            windowed += 1
    n = max(1, len(examples))
    return {
        "max_length": max_length,
        "doc_stride": doc_stride,
        "n": len(examples),
        "truncation_coverage": 100.0 * truncated / n,
        "window_coverage": 100.0 * windowed / n,
        "avg_windows": window_count / n,
    }


def character_truncation_coverage(examples: list[Example], limits: list[int]) -> list[dict]:
    """Oracle: how often the gold answer sits inside the first K characters."""
    rows = []
    n = max(1, len(examples))
    for limit in limits:
        kept = 0
        for example in examples:
            answer = example.first_answer()
            end = answer["answer_start"] + len(answer["text"])
            if end <= limit:
                kept += 1
        rows.append({"first_chars": limit, "coverage": 100.0 * kept / n, "n": len(examples)})
    return rows


def span_text(context: str, feature: InputFeature, start: int, end: int) -> str:
    if start < 0 or end >= len(feature.offset_mapping) or end < start:
        return ""
    char_start, _ = feature.offset_mapping[start]
    _, char_end = feature.offset_mapping[end]
    if char_end <= char_start:
        return ""
    return context[char_start:char_end]
