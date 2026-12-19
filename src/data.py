"""Download and parse SQuAD 1.1, then freeze the train, validation, and dev splits."""

from __future__ import annotations

import json
import random
import shutil
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


TRAIN_URLS = [
    "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/train-v1.1.json",
]
DEV_URLS = [
    "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v1.1.json",
]


@dataclass
class Example:
    qid: str
    title: str
    context_id: str
    context: str
    question: str
    answers: list = field(default_factory=list)

    def first_answer(self) -> dict:
        return self.answers[0]


def download_file(urls: list[str], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"Already present: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    last_error = None
    for url in urls:
        try:
            print(f"Downloading {url}")
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "DS5007-extractive-qa/1.0"},
            )
            with urllib.request.urlopen(request, timeout=180) as response, dest.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            if dest.stat().st_size < 1000:
                raise RuntimeError(f"Download looked empty: {dest}")
            print(f"Saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except Exception as exc:  # try the next mirror
            last_error = exc
            print(f"Download failed ({exc}). Trying the next mirror.")
            if dest.exists():
                dest.unlink()
    raise RuntimeError(f"Could not download {dest.name}: {last_error}")


def load_squad(path: Path) -> list[Example]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    examples = []
    for article in payload["data"]:
        title = article["title"]
        for paragraph_index, paragraph in enumerate(article["paragraphs"]):
            context = paragraph["context"]
            context_id = f"{title}::{paragraph_index}"
            for qa in paragraph["qas"]:
                answers = []
                for answer in qa.get("answers", []):
                    text = answer["text"]
                    start = int(answer["answer_start"])
                    # Keep the official span when it matches. Otherwise locate the answer text.
                    if context[start : start + len(text)] != text:
                        found = context.find(text)
                        if found >= 0:
                            start = found
                    answers.append({"text": text, "answer_start": start})
                if not answers:
                    continue
                examples.append(
                    Example(
                        qid=qa["id"],
                        title=title,
                        context_id=context_id,
                        context=context,
                        question=qa["question"],
                        answers=answers,
                    )
                )
    return examples


def prepare_squad(data_dir: Path) -> tuple[list[Example], list[Example]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / "train-v1.1.json"
    dev_path = data_dir / "dev-v1.1.json"
    download_file(TRAIN_URLS, train_path)
    download_file(DEV_URLS, dev_path)
    train = load_squad(train_path)
    dev = load_squad(dev_path)
    print(f"SQuAD train questions: {len(train)}")
    print(f"SQuAD dev questions:   {len(dev)}")
    return train, dev


def build_splits(
    train_examples: list[Example],
    dev_examples: list[Example],
    val_size: int,
    dev_size: int,
    seed: int,
    cache_path: Path,
) -> dict:
    """Hold out whole paragraphs for validation so the same passage is not in train and val.

    The official dev set stays untouched and is only used for the final comparison.
    Train-pool ids are shuffled once so smaller training sets are nested inside larger ones.
    """
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as handle:
            splits = json.load(handle)
        if splits.get("val_size") == val_size and splits.get("dev_size") == dev_size and splits.get("seed") == seed:
            print(f"Loaded frozen splits from {cache_path.name}")
            return splits

    by_context = defaultdict(list)
    for example in train_examples:
        by_context[example.context_id].append(example)

    rng = random.Random(seed)
    context_ids = list(by_context)
    rng.shuffle(context_ids)

    val_ids = []
    used = set()
    for context_id in context_ids:
        if len(val_ids) >= val_size:
            break
        used.add(context_id)
        for example in by_context[context_id]:
            if len(val_ids) >= val_size:
                break
            val_ids.append(example.qid)

    train_pool = []
    for context_id in context_ids:
        if context_id in used:
            continue
        train_pool.extend(by_context[context_id])
    rng.shuffle(train_pool)

    dev_ids = [example.qid for example in dev_examples]
    rng.shuffle(dev_ids)

    splits = {
        "seed": seed,
        "val_size": val_size,
        "dev_size": dev_size,
        "val_ids": val_ids,
        "dev_ids": dev_ids[:dev_size],
        "train_pool_ids": [example.qid for example in train_pool],
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump(splits, handle)
    print(
        f"Froze splits: train pool {len(splits['train_pool_ids'])}, "
        f"val {len(splits['val_ids'])}, dev {len(splits['dev_ids'])}"
    )
    return splits


def index_examples(examples: list[Example]) -> dict[str, Example]:
    return {example.qid: example for example in examples}


def take_ids(examples_by_id: dict[str, Example], ids: list[str], limit: int | None = None) -> list[Example]:
    chosen = ids if limit is None else ids[:limit]
    missing = [qid for qid in chosen if qid not in examples_by_id]
    if missing:
        raise KeyError(f"{len(missing)} split ids were not found in the loaded data, e.g. {missing[0]}")
    return [examples_by_id[qid] for qid in chosen]
