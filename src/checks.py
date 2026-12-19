"""Alignment, metric, and windowing checks that do not need a trained model."""

from __future__ import annotations

from src.data import Example
from src.features import WordTokenizer, build_features, featurize_example, span_text
from src.metrics import exact_match, token_f1


TURING_CONTEXT = (
    "Alan Turing was a British mathematician and computer scientist. "
    "He introduced the concept of the Turing machine in 1936."
)
TURING_QUESTION = "In which year did Alan Turing introduce the Turing machine?"


def _example(qid, context, question, answer, title="Synthetic") -> Example:
    return Example(
        qid=qid,
        title=title,
        context_id=title + "::0",
        context=context,
        question=question,
        answers=[{"text": answer, "answer_start": context.index(answer)}],
    )


def _assert_span(feature, context, expected):
    text = span_text(context, feature, feature.start_position, feature.end_position)
    if text != expected:
        raise AssertionError(f"Expected span {expected!r}, got {text!r}")


def run_self_check() -> None:
    if exact_match("The 1936", "1936") != 1.0:
        raise AssertionError("Article removal should make 'The 1936' match '1936'.")
    if exact_match("Paris", "London") != 0.0:
        raise AssertionError("Different strings must not exact-match.")
    f1 = token_f1("New York City", "New York")
    if abs(f1 - 0.8) > 1e-6:
        raise AssertionError(f"Expected token F1 0.8, got {f1}")
    if token_f1("", "") != 1.0 or token_f1("", "Paris") != 0.0:
        raise AssertionError("Empty-answer F1 cases failed.")

    tokenizer = WordTokenizer()
    tokenizer.train([TURING_CONTEXT, TURING_QUESTION], min_freq=1, max_size=1000)
    example = _example("turing", TURING_CONTEXT, TURING_QUESTION, "1936")
    features = featurize_example(
        example, tokenizer.encode, tokenizer.cls_id, tokenizer.sep_id, max_length=64, doc_stride=0
    )
    if len(features) != 1 or not features[0].answerable:
        raise AssertionError("The Turing answer should fit in one truncated window.")
    _assert_span(features[0], TURING_CONTEXT, "1936")

    words = ["word" + str(i) for i in range(120)]
    words.append("TARGETANSWER")
    long_context = " ".join(words)
    long_example = _example("long", long_context, "Which token is last?", "TARGETANSWER")
    truncated = featurize_example(
        long_example, tokenizer.encode, tokenizer.cls_id, tokenizer.sep_id, max_length=48, doc_stride=0
    )
    windowed = featurize_example(
        long_example, tokenizer.encode, tokenizer.cls_id, tokenizer.sep_id, max_length=48, doc_stride=16
    )
    if truncated[0].answerable:
        raise AssertionError("Truncation should drop an answer sitting at the end of a long paragraph.")
    if not any(feature.answerable for feature in windowed):
        raise AssertionError("A later window should contain the answer.")
    if len(windowed) < 2:
        raise AssertionError("The long paragraph should produce more than one window.")
    kept = next(feature for feature in windowed if feature.answerable)
    _assert_span(kept, long_context, "TARGETANSWER")

    # build_features just concatenates per-example features.
    packed = build_features(
        [example, long_example],
        tokenizer.encode,
        tokenizer.cls_id,
        tokenizer.sep_id,
        max_length=48,
        doc_stride=16,
    )
    if len(packed) != 1 + len(windowed):
        raise AssertionError("build_features did not keep every window.")
    print("Self-check passed: metrics, span alignment, truncation, and overlapping windows.")


def run_wordpiece_check(tokenizer) -> None:
    from src.features import wordpiece_encode

    def encode(text):
        return wordpiece_encode(tokenizer, text)

    example = _example("turing-wp", TURING_CONTEXT, TURING_QUESTION, "1936")
    features = featurize_example(
        example, encode, tokenizer.cls_token_id, tokenizer.sep_token_id, max_length=64, doc_stride=0
    )
    if not features or not features[0].answerable:
        raise AssertionError("WordPiece features did not mark the Turing answer as answerable.")
    _assert_span(features[0], TURING_CONTEXT, "1936")
    print("WordPiece self-check passed.")
