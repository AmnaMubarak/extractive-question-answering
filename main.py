"""Train, evaluate, and compare the extractive QA models for DS5007 Assignment 2.

Approach 1  A small Transformer encoder trained from scratch.
Approach 2  DistilBERT fine-tuned with truncated paragraphs.
Approach 3  The same fine-tuning setup with overlapping paragraph windows.

Run `python main.py all` to prepare SQuAD, train every reported model, and write
the tables and graphs. Individual stages are available as subcommands.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src.analysis import category_breakdown, collect_errors, recovered_by_windows
from src.checks import run_self_check, run_wordpiece_check
from src.data import build_splits, index_examples, prepare_squad, take_ids
from src.engine import evaluate_model, train_model
from src.features import (
    WordTokenizer,
    build_features,
    character_truncation_coverage,
    coverage_stats,
    wordpiece_encode,
)
from src.metrics import score_one
from src.modeling import (
    DistilBertExtractiveQA,
    ExtractiveTransformerQA,
    parameter_count,
)
from src.plotting import load_runs, plot_bars, plot_cost, plot_coverage, plot_training, write_csv


DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
PRED_DIR = RESULTS_DIR / "predictions"
FIG_DIR = RESULTS_DIR / "figures"

SEED = 42
VAL_SIZE = 400
DEV_SIZE = 1000
CODE_VERSION = "1"
MAX_ANSWER_LEN = 30

# Fixed plan used by `python main.py all`. Sizes are for a CPU machine.
# Increase distilbert_train_size, epochs, and max_length on a GPU.
PLAN = {
    "scratch_epochs": 5,
    "scratch_batch": 32,
    "scratch_lr": 3e-4,
    "distilbert_epochs": 2,
    "distilbert_batch": 8,
    "distilbert_train_size": 1500,
    "distilbert_max_length": 128,
    "distilbert_stride": 48,
    "distilbert_body_lr": 3e-5,
    "distilbert_head_lr": 1e-4,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_corpus():
    train, dev = prepare_squad(DATA_DIR)
    splits = build_splits(
        train,
        dev,
        val_size=VAL_SIZE,
        dev_size=DEV_SIZE,
        seed=SEED,
        cache_path=DATA_DIR / f"splits_val{VAL_SIZE}_dev{DEV_SIZE}_seed{SEED}.json",
    )
    train_by_id = index_examples(train)
    dev_by_id = index_examples(dev)
    val_examples = take_ids(train_by_id, splits["val_ids"])
    dev_examples = take_ids(dev_by_id, splits["dev_ids"])
    train_pool = take_ids(train_by_id, splits["train_pool_ids"])
    everything = {}
    everything.update(train_by_id)
    everything.update(dev_by_id)
    return {
        "train_pool": train_pool,
        "val": val_examples,
        "dev": dev_examples,
        "by_id": everything,
    }


def word_tokenizer(train_pool) -> WordTokenizer:
    path = DATA_DIR / "word_vocab.json"
    if path.exists():
        tokenizer = WordTokenizer.load(path)
        print(f"Loaded word vocabulary ({len(tokenizer)} tokens)")
        return tokenizer
    texts = []
    seen = set()
    for example in train_pool:
        if example.context_id not in seen:
            seen.add(example.context_id)
            texts.append(example.context)
        texts.append(example.question)
    tokenizer = WordTokenizer()
    tokenizer.train(texts, min_freq=2, max_size=20000)
    tokenizer.save(path)
    print(f"Built word vocabulary ({len(tokenizer)} tokens) from the training pool")
    return tokenizer


def unk_rate(examples, tokenizer: WordTokenizer) -> float:
    total = 0
    unknown = 0
    for example in examples:
        ids, _ = tokenizer.encode(example.context)
        total += len(ids)
        unknown += sum(1 for token_id in ids if token_id == tokenizer.unk_id)
    return 100.0 * unknown / max(1, total)


def distilbert_tokenizer_and_encoder(pretrained: bool):
    from transformers import DistilBertConfig, DistilBertModel, DistilBertTokenizerFast

    name = "distilbert-base-uncased"
    tokenizer = DistilBertTokenizerFast.from_pretrained(name)
    if pretrained:
        encoder = DistilBertModel.from_pretrained(name)
    else:
        encoder = DistilBertModel(DistilBertConfig.from_pretrained(name))
    return tokenizer, encoder


def run_record_path(name: str) -> Path:
    return RUNS_DIR / f"{name}.json"


def is_done(name: str, force: bool) -> bool:
    path = run_record_path(name)
    if force or not path.exists():
        return False
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload.get("status") == "completed" and payload.get("code_version") == CODE_VERSION


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def save_predictions(name: str, examples, predictions, details) -> None:
    rows = []
    for example in examples:
        scores = score_one(example, predictions.get(example.qid, ""))
        detail = details.get(example.qid, {})
        rows.append(
            {
                "id": example.qid,
                "title": example.title,
                "question": example.question,
                "context": example.context,
                "answers": example.answers,
                "prediction": predictions.get(example.qid, ""),
                "exact_match": scores["exact_match"],
                "f1": scores["f1"],
                "answerable": bool(detail.get("answerable", False)),
                "n_windows": int(detail.get("n_windows", 0)),
            }
        )
    write_json(PRED_DIR / f"{name}.json", rows)


def answerable_fraction(features) -> float:
    if not features:
        return 0.0
    by_example = {}
    for feature in features:
        by_example[feature.example_id] = by_example.get(feature.example_id, False) or feature.answerable
    return 100.0 * sum(1 for value in by_example.values() if value) / len(by_example)


def train_and_eval(
    name: str,
    model,
    train_examples,
    val_examples,
    dev_examples,
    by_id,
    encode_fn,
    cls_id: int,
    sep_id: int,
    max_length: int,
    doc_stride: int,
    epochs: int,
    batch_size: int,
    body_lr: float,
    head_lr: float,
    weight_decay: float,
    approach: str,
    extra_config: dict,
    force: bool,
    hf_tokenizer=None,
):
    if is_done(name, force):
        print(f"Skipping {name}; a completed run is already saved. Use --force to retrain.")
        with run_record_path(name).open(encoding="utf-8") as handle:
            return json.load(handle)

    device = get_device()
    set_seed(SEED)
    print(f"\n=== {name} ===")
    print(f"Device: {device} | train questions: {len(train_examples)} | max_length: {max_length} | stride: {doc_stride}")
    train_features = build_features(train_examples, encode_fn, cls_id, sep_id, max_length, doc_stride)
    val_features = build_features(val_examples, encode_fn, cls_id, sep_id, max_length, doc_stride)
    dev_features = build_features(dev_examples, encode_fn, cls_id, sep_id, max_length, doc_stride)
    print(
        f"Features: train {len(train_features)}, val {len(val_features)}, dev {len(dev_features)}. "
        f"Train answers visible: {answerable_fraction(train_features):.1f}%"
    )
    model.to(device)
    started = time.perf_counter()
    trained = train_model(
        model=model,
        train_features=train_features,
        val_features=val_features,
        val_examples=val_examples,
        examples_by_id=by_id,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        body_lr=body_lr,
        head_lr=head_lr,
        weight_decay=weight_decay,
        max_answer_len=MAX_ANSWER_LEN,
        use_null=False,
    )
    dev_metrics, predictions, details = evaluate_model(
        model,
        dev_features,
        dev_examples,
        by_id,
        device,
        batch_size,
        MAX_ANSWER_LEN,
        use_null=False,
    )
    print(
        f"Dev EM {dev_metrics['exact_match']:.2f}  Dev F1 {dev_metrics['f1']:.2f}  "
        f"over {dev_metrics['n']} questions"
    )
    config = {
        "max_length": max_length,
        "doc_stride": doc_stride,
        "epochs": epochs,
        "batch_size": batch_size,
        "body_lr": body_lr,
        "head_lr": head_lr,
        "weight_decay": weight_decay,
        "max_answer_len": MAX_ANSWER_LEN,
        "seed": SEED,
        "train_questions": len(train_examples),
    }
    config.update(extra_config)
    record = {
        "name": name,
        "approach": approach,
        "status": "completed",
        "code_version": CODE_VERSION,
        "device": str(device),
        "n_params": parameter_count(model),
        "train_features": len(train_features),
        "val_features": len(val_features),
        "dev_features": len(dev_features),
        "train_answer_visible_pct": answerable_fraction(train_features),
        "dev_answer_visible_pct": answerable_fraction(dev_features),
        "config": config,
        "history": trained["history"],
        "best_epoch": trained["best_epoch"],
        "best_val_f1": trained["best_val_f1"],
        "train_seconds": trained["train_seconds"],
        "wall_seconds": time.perf_counter() - started,
        "dev": dev_metrics,
    }
    save_model(name, model, config, approach, hf_tokenizer=hf_tokenizer)
    save_predictions(name, dev_examples, predictions, details)
    write_json(run_record_path(name), record)
    del train_features, val_features, dev_features, predictions
    gc.collect()
    return record


def save_model(name: str, model, config: dict, approach: str, hf_tokenizer=None) -> None:
    directory = CKPT_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_type": "distilbert" if approach.startswith("distilbert") else "scratch",
        "approach": approach,
        "max_length": config["max_length"],
        "doc_stride": config["doc_stride"],
        "max_answer_len": config["max_answer_len"],
        "use_null": False,
    }
    write_json(directory / "meta.json", meta)
    if meta["model_type"] == "scratch":
        torch.save({"state_dict": model.state_dict(), "config": config}, directory / "model.pt")
        vocab_path = DATA_DIR / "word_vocab.json"
        if vocab_path.exists():
            (directory / "vocab.json").write_text(vocab_path.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        model.encoder.config.save_pretrained(directory)
        torch.save(model.state_dict(), directory / "pytorch_model.bin")
        if hf_tokenizer is None:
            raise RuntimeError("Saving DistilBERT requires the tokenizer that was used to build features.")
        hf_tokenizer.save_pretrained(directory)


def scratch_model(vocab_size: int, max_length: int, layers: int, d_model: int, dropout: float):
    return ExtractiveTransformerQA(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=4 if d_model % 4 == 0 else 2,
        num_layers=layers,
        dropout=dropout,
        max_length=max_length,
        pad_id=0,
    )


def run_scratch(corpus, tokenizer: WordTokenizer, args, name, train_size, max_length, layers, d_model, epochs, dropout=0.1):
    train_examples = corpus["train_pool"][:train_size]
    return train_and_eval(
        name=name,
        model=scratch_model(len(tokenizer), max_length, layers, d_model, dropout),
        train_examples=train_examples,
        val_examples=corpus["val"],
        dev_examples=corpus["dev"],
        by_id=corpus["by_id"],
        encode_fn=tokenizer.encode,
        cls_id=tokenizer.cls_id,
        sep_id=tokenizer.sep_id,
        max_length=max_length,
        doc_stride=0,
        epochs=epochs,
        batch_size=args.batch_size or PLAN["scratch_batch"],
        body_lr=PLAN["scratch_lr"],
        head_lr=PLAN["scratch_lr"],
        weight_decay=0.01,
        approach="scratch",
        extra_config={
            "layers": layers,
            "d_model": d_model,
            "nhead": 4,
            "dropout": dropout,
            "vocab_size": len(tokenizer),
            "unk_rate_dev_pct": unk_rate(corpus["dev"], tokenizer),
        },
        force=args.force,
    )


def run_distilbert(corpus, args, name, doc_stride):
    tokenizer, encoder = distilbert_tokenizer_and_encoder(pretrained=True)
    model = DistilBertExtractiveQA(encoder)
    train_examples = corpus["train_pool"][: PLAN["distilbert_train_size"]]

    def encode(text):
        return wordpiece_encode(tokenizer, text)

    return train_and_eval(
        name=name,
        model=model,
        train_examples=train_examples,
        val_examples=corpus["val"],
        dev_examples=corpus["dev"],
        by_id=corpus["by_id"],
        encode_fn=encode,
        cls_id=tokenizer.cls_token_id,
        sep_id=tokenizer.sep_token_id,
        max_length=PLAN["distilbert_max_length"],
        doc_stride=doc_stride,
        epochs=PLAN["distilbert_epochs"],
        batch_size=args.batch_size or PLAN["distilbert_batch"],
        body_lr=PLAN["distilbert_body_lr"],
        head_lr=PLAN["distilbert_head_lr"],
        weight_decay=0.01,
        approach="distilbert_window" if doc_stride > 0 else "distilbert_trunc",
        extra_config={"pretrained": "distilbert-base-uncased"},
        force=args.force,
        hf_tokenizer=tokenizer,
    )


def run_overfit(corpus, force: bool) -> None:
    """Memorize a handful of short questions. Failure here means the span labels are wrong."""
    flag = RESULTS_DIR / "overfit.json"
    if flag.exists() and not force:
        print("Overfit check already passed.")
        return
    pool = [
        example
        for example in corpus["train_pool"]
        if example.first_answer()["answer_start"] < 80 and len(example.context) < 350
    ][:20]
    tokenizer = WordTokenizer()
    texts = [example.context for example in pool] + [example.question for example in pool]
    tokenizer.train(texts, min_freq=1, max_size=5000)
    features = build_features(pool, tokenizer.encode, tokenizer.cls_id, tokenizer.sep_id, 128, 0)
    if not all(feature.answerable for feature in features):
        raise RuntimeError("Overfit examples were truncated. Choose shorter passages.")
    print(f"\n=== overfit check on {len(pool)} questions ===")
    model = scratch_model(len(tokenizer), max_length=128, layers=2, d_model=128, dropout=0.0)
    by_id = index_examples(pool)
    device = get_device()
    train_model(
        model=model,
        train_features=features,
        val_features=features,
        val_examples=pool,
        examples_by_id=by_id,
        device=device,
        epochs=35,
        batch_size=8,
        body_lr=1e-3,
        head_lr=1e-3,
        weight_decay=0.0,
        max_answer_len=MAX_ANSWER_LEN,
        use_null=False,
    )
    metrics, predictions, _ = evaluate_model(
        model, features, pool, by_id, device, 8, MAX_ANSWER_LEN, use_null=False
    )
    print(f"Overfit train EM {metrics['exact_match']:.1f}  F1 {metrics['f1']:.1f}")
    if metrics["exact_match"] < 70:
        for example in pool[:5]:
            print(f"  Q: {example.question}")
            print(f"  gold: {example.first_answer()['text']!r}")
            print(f"  pred: {predictions.get(example.qid, '')!r}")
        raise RuntimeError(
            "The scratch model could not memorize 20 short examples. Span alignment or the loss is wrong."
        )
    write_json(flag, {"exact_match": metrics["exact_match"], "f1": metrics["f1"], "n": metrics["n"]})
    print("Overfit check passed.")


def run_retention(corpus, word_tok: WordTokenizer) -> dict:
    dev = corpus["dev"]
    char_rows = character_truncation_coverage(dev, [100, 200, 400, 600, 800, 1200, 2000])
    lengths = [48, 64, 96, 128, 192, 256, 384]
    # Cap the overlap at half of a typical paragraph budget. A stride of 48
    # is wider than the paragraph budget at length 48 or 64, and the window
    # loop would otherwise advance one token at a time.
    def stride_for(max_length: int) -> int:
        budget = max(8, max_length - 24)
        return min(48, max(8, budget // 2))

    word_rows = [
        coverage_stats(dev, word_tok.encode, max_length=length, doc_stride=stride_for(length))
        for length in lengths
    ]
    payload = {"character": char_rows, "word_tokenizer": word_rows}
    try:
        tokenizer, _ = distilbert_tokenizer_and_encoder(pretrained=False)
        run_wordpiece_check(tokenizer)

        def encode(text):
            return wordpiece_encode(tokenizer, text)

        payload["wordpiece"] = [
            coverage_stats(dev, encode, max_length=length, doc_stride=stride_for(length)) for length in lengths
        ]
    except Exception as exc:
        print(f"WordPiece retention skipped: {exc}")
        payload["wordpiece_error"] = str(exc)
    write_json(RESULTS_DIR / "retention.json", payload)
    print("Wrote results/retention.json")
    for row in char_rows:
        print(f"  first {row['first_chars']:4d} chars -> {row['coverage']:.1f}% of answers kept")
    return payload


def run_analysis() -> None:
    """Error analysis uses the fine-tuned models when they exist, otherwise the best scratch run."""
    available = []
    for name in ("distilbert_window", "distilbert_trunc", "scratch_data_2500"):
        path = PRED_DIR / f"{name}.json"
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                available.append((name, json.load(handle)))
    if not available:
        raise RuntimeError("No predictions found. Train a model before analysis.")

    def as_maps(rows):
        class _Ex:
            def __init__(self, row):
                self.qid = row["id"]
                self.title = row["title"]
                self.question = row["question"]
                self.context = row["context"]
                self.answers = row["answers"]

            def first_answer(self):
                return self.answers[0]

        examples = [_Ex(row) for row in rows]
        predictions = {row["id"]: row["prediction"] for row in rows}
        answerable = {row["id"]: row["answerable"] for row in rows}
        return examples, predictions, answerable

    primary_name, primary_rows = available[0]
    examples, predictions, answerable = as_maps(primary_rows)
    breakdown = category_breakdown(examples, predictions, answerable)
    errors = collect_errors(examples, predictions, answerable, limit=12)
    recovery = []
    by_name = {name: rows for name, rows in available}
    if "distilbert_trunc" in by_name and "distilbert_window" in by_name:
        trunc_examples, trunc_predictions, _ = as_maps(by_name["distilbert_trunc"])
        _, window_predictions, _ = as_maps(by_name["distilbert_window"])
        recovery = recovered_by_windows(trunc_examples, trunc_predictions, window_predictions, limit=8)

    payload = {
        "model": primary_name,
        "breakdown": breakdown,
        "errors": errors,
        "recovered_by_windows": recovery,
    }
    write_json(RESULTS_DIR / "error_analysis.json", payload)
    lines = [
        f"# Error analysis ({primary_name})",
        "",
        "Scores below use the official SQuAD normalization. Exact match and F1 are for one question, so they are 0 or 1 for exact match and between 0 and 1 for F1.",
        "",
        "## Scores by answer type",
        "",
        "| Category | N | Exact Match | F1 | Answer visible (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in breakdown:
        lines.append(
            f"| {row['category']} | {row['n']} | {row['exact_match']:.1f} | {row['f1']:.1f} | {row['answer_visible_pct']:.1f} |"
        )
    lines.extend(["", "## Incorrect predictions", ""])
    for index, error in enumerate(errors, start=1):
        lines.extend(
            [
                f"### {index}. {error['category']} ({error['id']})",
                "",
                f"- Question: {error['question']}",
                f"- Gold: {error['gold']}",
                f"- Predicted: {error['prediction'] or '[empty]'}",
                f"- F1: {error['f1']:.2f}. Answer visible to the model: {error['answer_visible']}.",
                f"- Context: {error['context_snippet']}",
                f"- Why this is plausible: {error['reason']}",
                "",
            ]
        )
    if recovery:
        lines.extend(["## Answers recovered by overlapping windows", ""])
        for row in recovery:
            lines.extend(
                [
                    f"- {row['question']}",
                    f"  Gold: {row['gold']}",
                    f"  Truncation predicted: {row['truncation_prediction'] or '[empty]'}",
                    f"  Windows predicted: {row['window_prediction']}",
                    "",
                ]
            )
    (RESULTS_DIR / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote error analysis for {primary_name} ({len(errors)} examples).")


def run_plots() -> None:
    retention_path = RESULTS_DIR / "retention.json"
    if retention_path.exists():
        with retention_path.open(encoding="utf-8") as handle:
            retention = json.load(handle)
        token_rows = retention.get("wordpiece") or retention.get("word_tokenizer") or []
        if token_rows:
            plot_coverage(retention["character"], token_rows, FIG_DIR / "answer_retention.png")
    runs = load_runs(RUNS_DIR)
    if not runs:
        print("No completed runs to plot.")
        return
    main_names = ["scratch_data_2500", "distilbert_trunc", "distilbert_window"]
    main_runs = [run for run in runs if run["name"] in main_names]
    if main_runs:
        plot_training(main_runs, FIG_DIR / "training_curves.png")
        plot_bars(
            [
                {
                    "label": {
                        "distilbert_trunc": "DistilBERT\ntruncated",
                        "distilbert_window": "DistilBERT\nwindows",
                        "scratch_data_2500": "From scratch\n2,500 questions",
                    }.get(run["name"], run["name"].replace("_", "\n")),
                    "exact_match": run["dev"]["exact_match"],
                    "f1": run["dev"]["f1"],
                }
                for run in main_runs
            ],
            FIG_DIR / "approach_comparison.png",
            xlabel="",
            title="Dev set: the three approaches",
        )
        plot_cost(main_runs, FIG_DIR / "time_vs_f1.png")

    def rows_for(prefix_check):
        chosen = [run for run in runs if prefix_check(run)]
        return [
            {
                "label": label_for(run),
                "exact_match": run["dev"]["exact_match"],
                "f1": run["dev"]["f1"],
            }
            for run in chosen
        ]

    def label_for(run):
        config = run["config"]
        if "data_" in run["name"]:
            return str(config["train_questions"])
        if run["name"].startswith("scratch_len_"):
            return str(config["max_length"])
        if run["name"].startswith("scratch_layers_"):
            return str(config["layers"]) + " layers"
        return run["name"]

    data_rows = rows_for(lambda run: run["name"].startswith("scratch_data_"))
    if data_rows:
        plot_bars(data_rows, FIG_DIR / "data_size.png", "Training questions", "Effect of training set size (from-scratch model)")
    length_rows = rows_for(lambda run: run["name"].startswith("scratch_len_") or run["name"] == "scratch_data_2500")
    # scratch_data_2500 is the length-128 point. Keep length order.
    length_runs = [
        run
        for run in runs
        if run["name"] in {"scratch_len_64", "scratch_data_2500", "scratch_len_192"}
    ]
    length_runs.sort(key=lambda run: run["config"]["max_length"])
    if length_runs:
        plot_bars(
            [
                {
                    "label": str(run["config"]["max_length"]),
                    "exact_match": run["dev"]["exact_match"],
                    "f1": run["dev"]["f1"],
                }
                for run in length_runs
            ],
            FIG_DIR / "sequence_length.png",
            "Maximum tokens",
            "Effect of truncating the paragraph (from-scratch model)",
        )
    layer_runs = [run for run in runs if run["name"] in {"scratch_layers_1", "scratch_data_2500", "scratch_layers_4"}]
    layer_runs.sort(key=lambda run: run["config"]["layers"])
    if layer_runs:
        plot_bars(
            [
                {
                    "label": str(run["config"]["layers"]) + " layers",
                    "exact_match": run["dev"]["exact_match"],
                    "f1": run["dev"]["f1"],
                }
                for run in layer_runs
            ],
            FIG_DIR / "depth.png",
            "Encoder depth",
            "Effect of Transformer depth (from-scratch model)",
        )

    comparison = []
    for run in runs:
        comparison.append(
            {
                "name": run["name"],
                "approach": run["approach"],
                "params": run["n_params"],
                "train_questions": run["config"].get("train_questions"),
                "max_length": run["config"].get("max_length"),
                "doc_stride": run["config"].get("doc_stride"),
                "layers": run["config"].get("layers", ""),
                "epochs": run["config"].get("epochs"),
                "train_minutes": round(run["train_seconds"] / 60.0, 2),
                "best_epoch": run["best_epoch"],
                "best_val_f1": round(run["best_val_f1"], 2),
                "dev_em": round(run["dev"]["exact_match"], 2),
                "dev_f1": round(run["dev"]["f1"], 2),
                "dev_n": run["dev"]["n"],
                "dev_answer_visible_pct": round(run.get("dev_answer_visible_pct", 0.0), 2),
                "device": run["device"],
            }
        )
    write_csv(RESULTS_DIR / "comparison.csv", comparison)
    write_json(RESULTS_DIR / "comparison.json", comparison)
    print(f"Wrote {len(comparison)} rows to results/comparison.csv and the figures in results/figures.")


def run_bench(corpus, tokenizer: WordTokenizer) -> None:
    """Time a few steps so the full plan can be resized before a long run."""
    device = get_device()
    train_examples = corpus["train_pool"][:64]
    print(f"Benchmark device: {device}")
    model = scratch_model(len(tokenizer), 128, 2, 128, 0.1).to(device)
    features = build_features(train_examples, tokenizer.encode, tokenizer.cls_id, tokenizer.sep_id, 128, 0)
    _time_steps("scratch", model, features, device, batch_size=32, steps=15)

    try:
        wp_tokenizer, encoder = distilbert_tokenizer_and_encoder(pretrained=True)
        distil = DistilBertExtractiveQA(encoder).to(device)

        def encode(text):
            return wordpiece_encode(wp_tokenizer, text)

        distil_features = build_features(
            train_examples, encode, wp_tokenizer.cls_token_id, wp_tokenizer.sep_token_id, 128, 0
        )
        _time_steps("distilbert", distil, distil_features, device, batch_size=4, steps=8)
    except Exception as exc:
        print(f"DistilBERT benchmark skipped: {exc}")


def _time_steps(label, model, features, device, batch_size, steps):
    from src.engine import collate_features, move_batch

    loader = torch.utils.data.DataLoader(features, batch_size=batch_size, shuffle=True, collate_fn=collate_features)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    taken = []
    iterator = iter(loader)
    for _ in range(steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = move_batch(batch, device)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        output = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch["token_type_ids"],
            start_positions=batch["start_positions"],
            end_positions=batch["end_positions"],
        )
        output["loss"].backward()
        optimizer.step()
        taken.append(time.perf_counter() - started)
    per_step = sum(taken) / len(taken)
    print(f"{label}: {per_step:.3f}s/step at batch {batch_size} (mean of {len(taken)} steps, loss {float(output['loss']):.3f})")


def run_all(args) -> None:
    set_seed(SEED)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    run_self_check()
    corpus = load_corpus()
    tokenizer = word_tokenizer(corpus["train_pool"])
    run_overfit(corpus, force=args.force)
    run_retention(corpus, tokenizer)

    # Fine-tunes are the slow runs on CPU, so they go first. The from-scratch
    # sweeps then study data size, truncation, and depth at a much smaller cost.
    run_distilbert(corpus, args, "distilbert_trunc", doc_stride=0)
    run_distilbert(corpus, args, "distilbert_window", doc_stride=PLAN["distilbert_stride"])

    epochs = PLAN["scratch_epochs"]
    run_scratch(corpus, tokenizer, args, "scratch_data_800", 800, 128, 2, 128, epochs)
    run_scratch(corpus, tokenizer, args, "scratch_data_2500", 2500, 128, 2, 128, epochs)
    run_scratch(corpus, tokenizer, args, "scratch_data_5000", 5000, 128, 2, 128, epochs)
    run_scratch(corpus, tokenizer, args, "scratch_len_64", 2500, 64, 2, 128, epochs)
    run_scratch(corpus, tokenizer, args, "scratch_len_192", 2500, 192, 2, 128, epochs)
    run_scratch(corpus, tokenizer, args, "scratch_layers_1", 2500, 128, 1, 128, epochs)
    run_scratch(corpus, tokenizer, args, "scratch_layers_4", 2500, 128, 4, 128, epochs)
    run_analysis()
    run_plots()
    print("\nFinished. Results are in results/, checkpoints are in checkpoints/.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DS5007 extractive question answering")
    parser.add_argument("--force", action="store_true", help="Retrain even if a completed run exists")
    parser.add_argument("--batch-size", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-check")
    sub.add_parser("prepare")
    sub.add_parser("overfit")
    sub.add_parser("retention")
    sub.add_parser("bench")
    sub.add_parser("analyze")
    sub.add_parser("plot")
    sub.add_parser("all")
    scratch = sub.add_parser("train-scratch")
    scratch.add_argument("--name", required=True)
    scratch.add_argument("--train-size", type=int, required=True)
    scratch.add_argument("--max-length", type=int, default=128)
    scratch.add_argument("--layers", type=int, default=2)
    scratch.add_argument("--d-model", type=int, default=128)
    scratch.add_argument("--epochs", type=int, default=PLAN["scratch_epochs"])
    distil = sub.add_parser("train-distilbert")
    distil.add_argument("--name", required=True)
    distil.add_argument("--doc-stride", type=int, default=0)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    set_seed(SEED)
    if args.command == "self-check":
        run_self_check()
        return
    if args.command == "analyze":
        run_analysis()
        return
    if args.command == "plot":
        run_plots()
        return
    if args.command == "all":
        run_all(args)
        return

    corpus = load_corpus()
    if args.command == "prepare":
        word_tokenizer(corpus["train_pool"])
        return
    tokenizer = word_tokenizer(corpus["train_pool"])
    if args.command == "overfit":
        run_overfit(corpus, force=True)
    elif args.command == "retention":
        run_retention(corpus, tokenizer)
    elif args.command == "bench":
        run_bench(corpus, tokenizer)
    elif args.command == "train-scratch":
        run_scratch(
            corpus,
            tokenizer,
            args,
            args.name,
            args.train_size,
            args.max_length,
            args.layers,
            args.d_model,
            args.epochs,
        )
    elif args.command == "train-distilbert":
        if args.doc_stride:
            PLAN["distilbert_stride"] = args.doc_stride
        run_distilbert(corpus, args, args.name, doc_stride=args.doc_stride)
    else:
        parser.error(f"Unknown command {args.command}")


if __name__ == "__main__":
    main()
