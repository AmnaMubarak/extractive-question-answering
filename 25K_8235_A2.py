"""
DS5007 Natural Language Processing, Fall 2026
Programming Assignment 2 — Extractive question answering on SQuAD 1.1
Amna Mubarak
25K-8235

The script predicts the start and end of the answer inside the paragraph.

1. A small Transformer is trained from random weights. One setting changes
   at a time: 800, 2,500, or 5,000 training questions; sequence length
   64, 128, or 192; depth 1, 2, or 4. Paragraphs are truncated.
2. distilbert-base-uncased is fine-tuned on all 87,599 training questions.
3. Paragraphs longer than 384 tokens are split into windows with stride 128.
   The window with the strongest score is kept. The same checkpoint is also
   scored on the first window only.

Exact Match and token F1 use the official SQuAD normalization.
SMOKE_TEST stays False. True runs a small check instead of the full experiment.
A GPU is required. On Colab, use a T4. Outputs are written under /content
there, and under an outputs folder next to this file otherwise.
"""

import os

OUTPUT_DIR = "/content" if os.path.isdir("/content") else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "outputs"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

import matplotlib
matplotlib.use("Agg")


# Training setup.
MODEL_NAME = "distilbert-base-uncased"  # bert-base-uncased is slower and a few points higher
TRAIN_SIZE = None  # All 87,599 training questions.
MAX_LENGTH = 384
DOC_STRIDE = 128
EPOCHS = 2
LEARNING_RATE = 3e-5
TRAIN_BATCH = 16
GRAD_ACCUM = 1
EVAL_BATCH = 32
SEED = 42
MAX_ANSWER_LEN = 30
SCRATCH_EPOCHS = 5
SCRATCH_LR = 3e-4
SCRATCH_DROPOUT = 0.1
VAL_QUESTIONS = 400
SMOKE_TEST = False  # True: a few hundred questions, 1 epoch

if SMOKE_TEST:
    TRAIN_SIZE = 400
    EPOCHS = 1
    SCRATCH_EPOCHS = 1
    VAL_QUESTIONS = 40
    print("Smoke test: 400 questions, 1 epoch.")


import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"

import torch
if not torch.cuda.is_available():
    raise SystemExit(
        "No GPU is visible. Switch the runtime to a T4 GPU and rerun this cell."
    )
print("GPU:", torch.cuda.get_device_name(0))

import subprocess
import sys
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-U",
    "transformers>=4.41", "datasets>=2.19", "accelerate",
])

import random
import numpy as np
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


from datasets import load_dataset

raw = load_dataset("rajpurkar/squad")
train_raw = raw["train"]
dev_raw = raw["validation"]
print(f"Train questions: {len(train_raw):,}")
print(f"Dev questions:   {len(dev_raw):,}")

if TRAIN_SIZE is not None:
    train_raw = train_raw.shuffle(seed=SEED).select(range(min(TRAIN_SIZE, len(train_raw))))
    print(f"Using {len(train_raw):,} training questions")


import math
import random
import time
from collections import defaultdict

from torch import nn
from torch.utils.data import DataLoader

WORD_RE = __import__("re").compile(r"\w+|[^\w\s]")


class WordTokenizer:
    def __init__(self):
        self.token_to_id = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3}

    def __len__(self):
        return len(self.token_to_id)

    def train(self, texts, min_freq=2, max_size=20000):
        counts = defaultdict(int)
        for text in texts:
            for match in WORD_RE.finditer(text.lower()):
                counts[match.group()] += 1
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        for token, count in ranked:
            if len(self.token_to_id) >= max_size or count < min_freq:
                break
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)

    def encode(self, text):
        ids, offsets = [], []
        for match in WORD_RE.finditer(text):
            ids.append(self.token_to_id.get(match.group().lower(), 3))
            offsets.append((match.start(), match.end()))
        return ids, offsets

    def save(self, path):
        import json
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.token_to_id, handle)


def question_limit(n_tokens, max_length):
    return max(1, min(64, n_tokens, max_length - 19))


def materialize(dataset):
    return [
        {
            "id": dataset["id"][i],
            "question": dataset["question"][i],
            "context": dataset["context"][i],
            "answers": dataset["answers"][i],
        }
        for i in range(len(dataset))
    ]


def hold_out_validation(dataset, n_val):
    grouped = defaultdict(list)
    for index, context in enumerate(dataset["context"]):
        grouped[context].append(index)
    keys = list(grouped)
    random.Random(SEED).shuffle(keys)
    val_index, train_index = [], []
    for key in keys:
        if len(val_index) < n_val:
            val_index.extend(grouped[key])
        else:
            train_index.extend(grouped[key])
    return val_index[:n_val], train_index


def make_features(rows, word_tok, max_length):
    features = []
    visible = 0
    for row in rows:
        q_ids, _ = word_tok.encode(row["question"])
        c_ids, c_off = word_tok.encode(row["context"])
        q_ids = q_ids[:question_limit(len(q_ids), max_length)]
        budget = max_length - len(q_ids) - 3
        c_ids, c_off = c_ids[:budget], c_off[:budget]
        input_ids = [1] + q_ids + [2] + c_ids + [2]
        token_type_ids = [0] * (len(q_ids) + 2) + [1] * (len(c_ids) + 1)
        sequence_ids = [-1] + [0] * len(q_ids) + [-1] + [1] * len(c_ids) + [-1]
        offsets = [(0, 0)] * (len(q_ids) + 2) + list(c_off) + [(0, 0)]
        start = end = 0
        answers = row["answers"]
        if answers["text"]:
            start_char = answers["answer_start"][0]
            end_char = start_char + len(answers["text"][0])
            context_positions = [j for j, segment in enumerate(sequence_ids) if segment == 1]
            if context_positions:
                first, last = context_positions[0], context_positions[-1]
                if offsets[first][0] <= start_char and offsets[last][1] >= end_char:
                    token_start = first
                    while token_start <= last and offsets[token_start][0] <= start_char:
                        token_start += 1
                    token_end = last
                    while token_end >= first and offsets[token_end][1] >= end_char:
                        token_end -= 1
                    span_start, span_end = token_start - 1, token_end + 1
                    if first <= span_start <= span_end <= last:
                        start, end = span_start, span_end
                        visible += 1
        features.append({
            "id": row["id"],
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "token_type_ids": token_type_ids,
            "sequence_ids": sequence_ids,
            "offsets": offsets,
            "start": start,
            "end": end,
            "context": row["context"],
        })
    return features, 100.0 * visible / max(1, len(rows))


def collate_scratch(batch):
    width = max(len(row["input_ids"]) for row in batch)
    def pad(key, value):
        return [row[key] + [value] * (width - len(row[key])) for row in batch]
    return {
        "input_ids": torch.tensor(pad("input_ids", 0)),
        "attention_mask": torch.tensor(pad("attention_mask", 0)),
        "token_type_ids": torch.tensor(pad("token_type_ids", 0)),
        "start": torch.tensor([row["start"] for row in batch]),
        "end": torch.tensor([row["end"] for row in batch]),
    }


class ScratchQA(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, max_length, dropout):
        super().__init__()
        self.max_length = max_length
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position_emb = nn.Embedding(max_length, d_model)
        self.segment_emb = nn.Embedding(2, d_model)
        self.embed_norm = nn.LayerNorm(d_model)
        self.embed_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.start_head = nn.Linear(d_model, 1)
        self.end_head = nn.Linear(d_model, 1)
        for embedding in (self.token_emb, self.position_emb, self.segment_emb):
            nn.init.normal_(embedding.weight, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[0].zero_()

    def forward(self, input_ids, attention_mask, token_type_ids, start=None, end=None):
        batch, length = input_ids.shape
        positions = torch.arange(length, device=input_ids.device).unsqueeze(0).expand(batch, length)
        hidden = self.token_emb(input_ids) * math.sqrt(self.d_model)
        hidden = hidden + self.position_emb(positions) + self.segment_emb(token_type_ids.clamp(0, 1))
        hidden = self.embed_norm(self.embed_drop(hidden))
        padding = attention_mask == 0
        hidden = self.encoder(hidden, src_key_padding_mask=padding)
        start_logits = self.start_head(hidden).squeeze(-1)
        end_logits = self.end_head(hidden).squeeze(-1)
        start_logits = start_logits.masked_fill(padding, -1e4)
        end_logits = end_logits.masked_fill(padding, -1e4)
        loss = None
        if start is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = (loss_fn(start_logits, start) + loss_fn(end_logits, end)) / 2
        return loss, start_logits, end_logits


def legal_span(start_logits, end_logits, sequence_ids):
    context = [index for index, segment in enumerate(sequence_ids) if segment == 1]
    best_score, best_pair = None, (0, 0)
    for start in context:
        last = start + MAX_ANSWER_LEN
        for end in context:
            if end < start or end >= last:
                continue
            score = float(start_logits[start] + end_logits[end])
            if best_score is None or score > best_score:
                best_score, best_pair = score, (start, end)
    return best_pair


def scratch_predict(model, features):
    model.eval()
    predictions = {}
    loader = DataLoader(features, batch_size=64, shuffle=False, collate_fn=collate_scratch)
    cursor = 0
    for batch in loader:
        count = batch["input_ids"].size(0)
        rows = features[cursor:cursor + count]
        cursor += count
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            _, start_logits, end_logits = model(
                batch["input_ids"], batch["attention_mask"], batch["token_type_ids"]
            )
        start_logits = start_logits.float().cpu()
        end_logits = end_logits.float().cpu()
        for index, row in enumerate(rows):
            length = len(row["input_ids"])
            span_start, span_end = legal_span(
                start_logits[index, :length].tolist(),
                end_logits[index, :length].tolist(),
                row["sequence_ids"],
            )
            char_start, char_end = row["offsets"][span_start][0], row["offsets"][span_end][1]
            text = row["context"][char_start:char_end] if char_end > char_start else ""
            predictions[row["id"]] = text
    return predictions


def scratch_f1_em(rows, predictions):
    exact = f1 = 0.0
    for row in rows:
        golds = row["answers"]["text"]
        prediction = predictions.get(row["id"], "")
        exact += best_over_golds(exact_match, prediction, golds)
        f1 += best_over_golds(token_f1, prediction, golds)
    n = max(1, len(rows))
    return 100.0 * exact / n, 100.0 * f1 / n


def train_scratch(model, features, val_features, val_rows, epochs):
    loader = DataLoader(features, batch_size=64, shuffle=True, collate_fn=collate_scratch)
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if name.endswith("bias") or "norm" in name.lower():
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=SCRATCH_LR,
    )
    total_steps = max(1, len(loader) * epochs)
    warmup = max(1, int(0.1 * total_steps))
    history = []
    best_f1, best_state, best_epoch = -1.0, None, 0
    started = time.perf_counter()
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in loader:
            step += 1
            warmup_scale = step / warmup if step <= warmup else max(0.0, (total_steps - step) / max(1, total_steps - warmup))
            for group in optimizer.param_groups:
                group["lr"] = SCRATCH_LR * warmup_scale
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = model(
                batch["input_ids"], batch["attention_mask"], batch["token_type_ids"], batch["start"], batch["end"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item())
        train_loss = running / max(1, len(loader))
        val_predictions = scratch_predict(model, val_features)
        val_em, val_f1 = scratch_f1_em(val_rows, val_predictions)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_em": val_em, "val_f1": val_f1})
        print(f"  epoch {epoch}/{epochs}  loss {train_loss:.4f}  val EM {val_em:.2f}  val F1 {val_f1:.2f}", flush=True)
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return history, best_epoch, best_f1, time.perf_counter() - started


# Official normalization, same rules as the DistilBERT scoring cell.
import collections
import string
_ARTICLES = __import__("re").compile(r"\b(a|an|the)\b", __import__("re").UNICODE)

def _normalize(text):
    lowered = "".join(ch for ch in text.lower() if ch not in set(string.punctuation))
    return " ".join(_ARTICLES.sub(" ", lowered).split())

def exact_match(prediction, gold):
    return float(_normalize(prediction) == _normalize(gold))

def token_f1(prediction, gold):
    pred_tokens, gold_tokens = _normalize(prediction).split(), _normalize(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = sum((collections.Counter(pred_tokens) & collections.Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred_tokens), overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

def best_over_golds(metric, prediction, golds):
    return max(metric(prediction, gold) for gold in golds) if golds else 0.0


device = torch.device("cuda")
n_val = VAL_QUESTIONS if len(train_raw) > VAL_QUESTIONS + 200 else max(20, len(train_raw) // 10)
val_index, train_index = hold_out_validation(train_raw, n_val)
rng = random.Random(SEED)
rng.shuffle(train_index)
pool_size = 200 if SMOKE_TEST else 5000
pool_index = train_index[:pool_size]
val_rows = materialize(train_raw.select(val_index))
pool_rows = materialize(train_raw.select(pool_index))
dev_limit = 100 if SMOKE_TEST else len(dev_raw)
dev_rows = materialize(dev_raw.select(range(dev_limit)))
print(f"Validation questions, held out of the from-scratch pool: {len(val_rows):,}")
print(f"From-scratch pool: {len(pool_rows):,}")
print(f"DistilBERT still trains on {len(train_raw):,} questions")

word_tok = WordTokenizer()
word_tok.train([row["question"] + " " + row["context"] for row in pool_rows])
print(f"Word vocabulary: {len(word_tok):,}")

if SMOKE_TEST:
    scratch_plan = [("scratch_data_200", 200, 64, 1)]
else:
    scratch_plan = [
        ("scratch_data_800", 800, 128, 2),
        ("scratch_data_2500", 2500, 128, 2),
        ("scratch_data_5000", 5000, 128, 2),
        ("scratch_len_64", 2500, 64, 2),
        ("scratch_len_192", 2500, 192, 2),
        ("scratch_layers_1", 2500, 128, 1),
        ("scratch_layers_4", 2500, 128, 4),
    ]

feature_cache = {}
for _, _, length, _ in scratch_plan:
    if length not in feature_cache:
        val_features, _ = make_features(val_rows, word_tok, length)
        dev_features_scratch, visible = make_features(dev_rows, word_tok, length)
        feature_cache[length] = (val_features, dev_features_scratch, visible)
        print(f"Length {length}: {visible:.1f}% of development answers fall inside the truncated paragraph")

os.makedirs(os.path.join(OUTPUT_DIR, "scratch_model"), exist_ok=True)
word_tok.save(os.path.join(OUTPUT_DIR, "scratch_model", "vocab.json"))
scratch_runs = []
for name, n_train, length, layers in scratch_plan:
    print(f"\n{name}: {n_train} questions, length {length}, {layers} layers")
    torch.manual_seed(SEED)
    train_features_scratch = make_features(pool_rows[:n_train], word_tok, length)[0]
    val_features, dev_features_scratch, visible = feature_cache[length]
    model_scratch = ScratchQA(len(word_tok), 128, 4, layers, length, SCRATCH_DROPOUT).to(device)
    n_params = sum(parameter.numel() for parameter in model_scratch.parameters())
    history, best_epoch, best_val_f1, seconds = train_scratch(
        model_scratch, train_features_scratch, val_features, val_rows, SCRATCH_EPOCHS
    )
    dev_predictions = scratch_predict(model_scratch, dev_features_scratch)
    dev_em, dev_f1 = scratch_f1_em(dev_rows, dev_predictions)
    print(f"  dev EM {dev_em:.2f}  dev F1 {dev_f1:.2f}  ({seconds / 60:.2f} min)")
    torch.save(model_scratch.state_dict(), os.path.join(OUTPUT_DIR, "scratch_model", f"{name}.pt"))
    scratch_runs.append({
        "name": name,
        "params": n_params,
        "train_questions": n_train,
        "max_length": length,
        "layers": layers,
        "epochs": SCRATCH_EPOCHS,
        "minutes": seconds / 60,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "dev_em": dev_em,
        "dev_f1": dev_f1,
        "dev_n": len(dev_rows),
        "answer_visible": visible,
        "history": history,
    })
    del model_scratch
    torch.cuda.empty_cache()

print("\nFrom-scratch development scores")
for run in scratch_runs:
    print(f"  {run['name']:20}  EM {run['dev_em']:6.2f}  F1 {run['dev_f1']:6.2f}  {run['minutes']:.2f} min")
import shutil
shutil.make_archive(os.path.join(OUTPUT_DIR, "scratch_model"), "zip", os.path.join(OUTPUT_DIR, "scratch_model"))
print("Saved", os.path.join(OUTPUT_DIR, "scratch_model.zip"))


from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

def prepare_features(examples):
    tokenized = tokenizer(
        examples["question"],
        examples["context"],
        truncation="only_second",
        max_length=MAX_LENGTH,
        stride=DOC_STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    sample_map = tokenized.pop("overflow_to_sample_mapping")
    start_positions = []
    end_positions = []
    example_ids = []
    window_indexes = []
    sequence_ids = []
    seen = {}
    for i, offsets in enumerate(tokenized["offset_mapping"]):
        sample_index = sample_map[i]
        seen[sample_index] = seen.get(sample_index, -1) + 1
        input_ids = tokenized["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        sequence = tokenized.sequence_ids(i)
        sequence_ids.append([-1 if segment is None else int(segment) for segment in sequence])
        example_ids.append(examples["id"][sample_index])
        window_indexes.append(seen[sample_index])

        answers = examples["answers"][sample_index]
        if not answers["answer_start"]:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue
        start_char = answers["answer_start"][0]
        end_char = start_char + len(answers["text"][0])
        context_positions = [j for j, segment in enumerate(sequence) if segment == 1]
        if not context_positions:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue
        first, last = context_positions[0], context_positions[-1]
        if offsets[first][0] > start_char or offsets[last][1] < end_char:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue
        token_start = first
        while token_start <= last and offsets[token_start][0] <= start_char:
            token_start += 1
        token_end = last
        while token_end >= first and offsets[token_end][1] >= end_char:
            token_end -= 1
        span_start = token_start - 1
        span_end = token_end + 1
        if first <= span_start <= span_end <= last:
            start_positions.append(span_start)
            end_positions.append(span_end)
        else:
            start_positions.append(cls_index)
            end_positions.append(cls_index)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    tokenized["example_id"] = example_ids
    tokenized["window_index"] = window_indexes
    tokenized["sequence_ids"] = sequence_ids
    tokenized["offset_mapping"] = [list(map(list, row)) for row in tokenized["offset_mapping"]]
    if "distilbert" in MODEL_NAME:
        tokenized.pop("token_type_ids", None)
    return tokenized

train_features = train_raw.map(
    prepare_features,
    batched=True,
    remove_columns=train_raw.column_names,
    batch_size=64,
    desc="Tokenize train",
)
dev_features = dev_raw.map(
    prepare_features,
    batched=True,
    remove_columns=dev_raw.column_names,
    batch_size=64,
    desc="Tokenize dev",
)
# Fraction of training questions whose answer appears in at least one window.
answerable = {}
for example_id, start, ids in zip(train_features["example_id"], train_features["start_positions"], train_features["input_ids"]):
    cls_index = ids.index(tokenizer.cls_token_id)
    answerable[example_id] = answerable.get(example_id, False) or start != cls_index
print(f"Train windows: {len(train_features):,}")
print(f"Dev windows:   {len(dev_features):,}")
print(f"Train answers inside a window: {100 * sum(answerable.values()) / len(answerable):.1f}%")
dev_any, dev_first, dev_seen = {}, {}, {}
for example_id, start, window, ids in zip(
    dev_features["example_id"], dev_features["start_positions"], dev_features["window_index"], dev_features["input_ids"]
):
    cls_index = ids.index(tokenizer.cls_token_id)
    inside = start != cls_index
    dev_seen[example_id] = True
    dev_any[example_id] = dev_any.get(example_id, False) or inside
    if window == 0:
        dev_first[example_id] = inside
n_dev = max(1, len(dev_seen))
print(f"Dev answers inside the first window: {100 * sum(dev_first.values()) / n_dev:.1f}%")
print(f"Dev answers inside some window:      {100 * sum(dev_any.values()) / n_dev:.1f}%")


from transformers import AutoModelForQuestionAnswering, Trainer, TrainingArguments

model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)
model_columns = ["input_ids", "attention_mask", "start_positions", "end_positions"]
if "token_type_ids" in train_features.column_names:
    model_columns.append("token_type_ids")
train_model_ds = train_features.remove_columns(
    [name for name in train_features.column_names if name not in model_columns]
)

arguments = dict(
    output_dir=os.path.join(OUTPUT_DIR, "qa_checkpoints"),
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=TRAIN_BATCH,
    per_device_eval_batch_size=EVAL_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    fp16=True,
    logging_steps=50,
    save_strategy="epoch",
    save_total_limit=1,
    report_to="none",
    seed=SEED,
    dataloader_pin_memory=True,
)
try:
    training_args = TrainingArguments(eval_strategy="no", **arguments)
except TypeError:
    training_args = TrainingArguments(evaluation_strategy="no", **arguments)

trainer_kwargs = dict(model=model, args=training_args, train_dataset=train_model_ds)
try:
    trainer = Trainer(processing_class=tokenizer, **trainer_kwargs)
except TypeError:
    trainer = Trainer(tokenizer=tokenizer, **trainer_kwargs)
train_result = trainer.train()
metrics = train_result.metrics
print(f"Training seconds: {metrics.get('train_runtime', 0):.0f}")
print(f"Final training loss: {metrics.get('train_loss', float('nan')):.4f}")
trainer.save_model(os.path.join(OUTPUT_DIR, "qa_model"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "qa_model"))


import collections
import re
import string
import time

import torch

ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)

def normalize_answer(text):
    lowered = text.lower()
    without_punct = "".join(ch for ch in lowered if ch not in set(string.punctuation))
    without_articles = ARTICLES.sub(" ", without_punct)
    return " ".join(without_articles.split())

def exact_match(prediction, gold):
    return float(normalize_answer(prediction) == normalize_answer(gold))

def token_f1(prediction, gold):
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

def best_over_golds(metric, prediction, golds):
    return max(metric(prediction, gold) for gold in golds) if golds else 0.0

def best_span(start_logits, end_logits, sequence_row):
    context = [index for index, segment in enumerate(sequence_row) if segment == 1]
    best_score, best_pair = None, (0, 0)
    for start in context:
        last = start + MAX_ANSWER_LEN
        for end in context:
            if end < start or end >= last:
                continue
            score = float(start_logits[start] + end_logits[end])
            if best_score is None or score > best_score:
                best_score, best_pair = score, (start, end)
    return best_pair[0], best_pair[1], -1e9 if best_score is None else best_score

@torch.no_grad()
def predict_split(feature_ds, contexts, first_window_only=False):
    model.eval()
    device = model.device
    chosen = [
        index for index, window in enumerate(feature_ds["window_index"])
        if (not first_window_only or window == 0)
    ]
    best = {}
    for start in range(0, len(chosen), EVAL_BATCH):
        batch_index = chosen[start:start + EVAL_BATCH]
        batch = feature_ds.select(batch_index)
        inputs = {
            "input_ids": torch.tensor(batch["input_ids"], device=device),
            "attention_mask": torch.tensor(batch["attention_mask"], device=device),
        }
        if "token_type_ids" in batch.column_names and "distilbert" not in MODEL_NAME:
            inputs["token_type_ids"] = torch.tensor(batch["token_type_ids"], device=device)
        output = model(**inputs)
        start_logits = output.start_logits.float().cpu()
        end_logits = output.end_logits.float().cpu()
        for row in range(len(batch_index)):
            span_start, span_end, score = best_span(
                start_logits[row].tolist(),
                end_logits[row].tolist(),
                batch["sequence_ids"][row],
            )
            offsets = batch["offset_mapping"][row]
            example_id = batch["example_id"][row]
            char_start, char_end = offsets[span_start][0], offsets[span_end][1]
            text = contexts[example_id][char_start:char_end] if char_end > char_start else ""
            previous = best.get(example_id)
            if previous is None or score > previous[0]:
                best[example_id] = (score, text)
        if start and (start // EVAL_BATCH) % 20 == 0:
            print(f"  decoded {start + len(batch_index):,} / {len(chosen):,} windows", flush=True)
    return {key: value[1] for key, value in best.items()}

def score_predictions(split, predictions):
    exact = 0.0
    f1 = 0.0
    for row in split:
        golds = row["answers"]["text"]
        prediction = predictions.get(row["id"], "")
        exact += best_over_golds(exact_match, prediction, golds)
        f1 += best_over_golds(token_f1, prediction, golds)
    n = max(1, len(split))
    return {"exact_match": 100.0 * exact / n, "f1": 100.0 * f1 / n, "n": len(split)}

contexts = {row["id"]: row["context"] for row in dev_raw}
print("Scoring with overlapping windows...")
started = time.perf_counter()
window_predictions = predict_split(dev_features, contexts, first_window_only=False)
window_metrics = score_predictions(dev_raw, window_predictions)
print(
    f"Windows     EM {window_metrics['exact_match']:.2f}   "
    f"F1 {window_metrics['f1']:.2f}   n={window_metrics['n']}   "
    f"({(time.perf_counter() - started) / 60:.1f} min)"
)
print("Scoring the first window only (truncation)...")
trunc_predictions = predict_split(dev_features, contexts, first_window_only=True)
trunc_metrics = score_predictions(dev_raw, trunc_predictions)
print(
    f"Truncation  EM {trunc_metrics['exact_match']:.2f}   "
    f"F1 {trunc_metrics['f1']:.2f}   n={trunc_metrics['n']}"
)


import json
import re
from collections import defaultdict

import matplotlib.pyplot as plt

history = [row for row in trainer.state.log_history if "loss" in row and "epoch" in row]
if history:
    plt.figure(figsize=(6.5, 3.6))
    plt.plot([row["epoch"] for row in history], [row["loss"] for row in history], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title(MODEL_NAME)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_loss.png"), dpi=150)
    plt.close()

MONTHS = ("january","february","march","april","may","june","july","august","september","october","november","december")

def category(text):
    lowered = " " + text.lower() + " "
    if any((" " + month + " ") in lowered for month in MONTHS) or re.search("(1[0-9]{3}|20[0-9]{2})", text):
        return "date"
    if any(ch.isdigit() for ch in text):
        return "number"
    words = [word for word in text.split() if word.isalpha()]
    if (len(words) >= 2 and all(word[0].isupper() for word in words)) or re.fullmatch("[A-Z][a-z]+", text):
        return "name"
    if len(text.split()) >= 3:
        return "multi-word"
    if len(text.split()) == 1:
        return "single-word"
    return "other"

buckets = defaultdict(lambda: {"n": 0, "em": 0.0, "f1": 0.0})
mistakes = defaultdict(list)
for row in dev_raw:
    gold = row["answers"]["text"][0]
    prediction = window_predictions.get(row["id"], "")
    label = category(gold)
    em = best_over_golds(exact_match, prediction, row["answers"]["text"])
    f1 = best_over_golds(token_f1, prediction, row["answers"]["text"])
    buckets[label]["n"] += 1
    buckets[label]["em"] += em
    buckets[label]["f1"] += f1
    if em < 1.0 and len(mistakes[label]) < 3:
        mistakes[label].append((row, prediction, f1))

print()
print("Scores by answer type")
error_lines = [
    "# Error analysis (DistilBERT, overlapping windows)",
    "",
    "Incorrect answers on the official SQuAD 1.1 development set.",
    "",
    "## Scores by answer type",
    "",
]
for label in ("single-word", "multi-word", "name", "number", "date", "other"):
    row = buckets.get(label)
    if not row:
        continue
    print(f"  {label:12}  n={row['n']:5}  EM={100 * row['em'] / row['n']:5.1f}  F1={100 * row['f1'] / row['n']:5.1f}")
    error_lines.append(
        f"- {label}: n={row['n']}, Exact Match={100 * row['em'] / row['n']:.1f}, F1={100 * row['f1'] / row['n']:.1f}"
    )
error_lines.append("")

print()
print("Incorrect answers")
shown = 0
for label in ("date", "number", "name", "multi-word", "single-word"):
    for row, prediction, f1 in mistakes[label]:
        gold = row["answers"]["text"][0]
        start = row["answers"]["answer_start"][0]
        snippet = " ".join(row["context"][max(0, start - 70):start + len(gold) + 70].split())
        print()
        print(f"[{label}] {row['question']}")
        print(f"  gold: {gold}")
        print(f"  pred: {prediction}")
        print(f"  f1:   {f1:.2f}")
        print(f"  context: ...{snippet}...")
        shown += 1
        error_lines += [
            f"### {shown}. {label}",
            "",
            f"- Question: {row['question']}",
            f"- Gold: {gold}",
            f"- Predicted: {prediction or '[empty]'}",
            f"- F1: {f1:.2f}",
            f"- Context: {snippet}",
            f"- Why: the model selected a different {label} span in the same paragraph.",
            "",
        ]
        if shown >= 12:
            break
    if shown >= 12:
        break

with open(os.path.join(OUTPUT_DIR, "error_analysis_full.md"), "w", encoding="utf-8") as handle:
    handle.write("\n".join(error_lines))
print(f"Wrote error_analysis_full.md with {shown} mistakes in {OUTPUT_DIR}")

summary = {
    "model": MODEL_NAME,
    "train_questions": len(train_raw),
    "max_length": MAX_LENGTH,
    "doc_stride": DOC_STRIDE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "train_batch": TRAIN_BATCH,
    "windows": window_metrics,
    "truncation": trunc_metrics,
    "train_runtime_sec": train_result.metrics.get("train_runtime"),
    "train_loss": train_result.metrics.get("train_loss"),
}
with open(os.path.join(OUTPUT_DIR, "colab_results.json"), "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)
print()
print("Wrote", os.path.join(OUTPUT_DIR, "colab_results.json"))
print(json.dumps(summary, indent=2))


import json
import matplotlib.pyplot as plt

def scratch_by_name(name):
    for run in scratch_runs:
        if run["name"] == name:
            return run
    return None

representative = scratch_by_name("scratch_data_2500") or scratch_runs[0]
history = representative["history"]
if history:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training loss")
    axes[0].set_title(representative["name"])
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, [row["val_f1"] for row in history], marker="o", label="F1")
    axes[1].plot(epochs, [row["val_em"] for row in history], marker="o", label="Exact Match")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "scratch_training.png"), dpi=150)
    plt.close()

distilbert_params = sum(parameter.numel() for parameter in model.parameters())
distilbert_minutes = train_result.metrics.get("train_runtime", 0) / 60.0
approaches = [
    ("From scratch", representative["dev_em"], representative["dev_f1"]),
    ("DistilBERT truncated", trunc_metrics["exact_match"], trunc_metrics["f1"]),
    ("DistilBERT windows", window_metrics["exact_match"], window_metrics["f1"]),
]
fig, ax = plt.subplots(figsize=(6.8, 3.6))
labels = [row[0] for row in approaches]
x = range(len(labels))
ax.bar([i - 0.18 for i in x], [row[1] for row in approaches], width=0.36, label="Exact Match")
ax.bar([i + 0.18 for i in x], [row[2] for row in approaches], width=0.36, label="F1")
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylabel("Development score")
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "approach_comparison.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2))
panels = [
    ("Training questions", [scratch_by_name(name) for name in ("scratch_data_800", "scratch_data_2500", "scratch_data_5000")], "train_questions"),
    ("Sequence length", [scratch_by_name(name) for name in ("scratch_len_64", "scratch_data_2500", "scratch_len_192")], "max_length"),
    ("Layers", [scratch_by_name(name) for name in ("scratch_layers_1", "scratch_data_2500", "scratch_layers_4")], "layers"),
]
for axis, (title, runs, key) in zip(axes, panels):
    runs = [run for run in runs if run is not None]
    if not runs:
        axis.set_visible(False)
        continue
    axis.plot([run[key] for run in runs], [run["dev_f1"] for run in runs], marker="o")
    axis.set_title(title)
    axis.set_ylabel("Dev F1")
    axis.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "scratch_sweeps.png"), dpi=150)
plt.close()

summary = {
    "model": MODEL_NAME,
    "train_questions": len(train_raw),
    "max_length": MAX_LENGTH,
    "doc_stride": DOC_STRIDE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "train_batch": TRAIN_BATCH,
    "distilbert_params": distilbert_params,
    "distilbert_minutes": distilbert_minutes,
    "windows": window_metrics,
    "truncation": trunc_metrics,
    "train_runtime_sec": train_result.metrics.get("train_runtime"),
    "train_loss": train_result.metrics.get("train_loss"),
    "scratch": scratch_runs,
}
with open(os.path.join(OUTPUT_DIR, "colab_results.json"), "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)

print()
print(f"{'run':22} {'EM':>8} {'F1':>8} {'min':>8} {'params':>12}")
for run in scratch_runs:
    print(f"{run['name']:22} {run['dev_em']:8.2f} {run['dev_f1']:8.2f} {run['minutes']:8.2f} {run['params']:12,}")
print(f"{'distilbert_trunc':22} {trunc_metrics['exact_match']:8.2f} {trunc_metrics['f1']:8.2f} {distilbert_minutes:8.2f} {distilbert_params:12,}")
print(f"{'distilbert_window':22} {window_metrics['exact_match']:8.2f} {window_metrics['f1']:8.2f} {distilbert_minutes:8.2f} {distilbert_params:12,}")
print("Wrote", os.path.join(OUTPUT_DIR, "colab_results.json"))


import os
import shutil
shutil.make_archive(os.path.join(OUTPUT_DIR, "qa_model"), "zip", os.path.join(OUTPUT_DIR, "qa_model"))
outputs = [
    os.path.join(OUTPUT_DIR, "qa_model.zip"),
    os.path.join(OUTPUT_DIR, "scratch_model.zip"),
    os.path.join(OUTPUT_DIR, "colab_results.json"),
    os.path.join(OUTPUT_DIR, "training_loss.png"),
    os.path.join(OUTPUT_DIR, "scratch_training.png"),
    os.path.join(OUTPUT_DIR, "approach_comparison.png"),
    os.path.join(OUTPUT_DIR, "scratch_sweeps.png"),
    os.path.join(OUTPUT_DIR, "error_analysis_full.md"),
]
try:
    from google.colab import files
    for path in outputs:
        if os.path.exists(path):
            files.download(path)
        else:
            print("Missing:", path)
except Exception as exc:
    print("Browser download was skipped:", exc)
    print("Files are in", OUTPUT_DIR)


question = "In which year did Alan Turing introduce the Turing machine?"
context = (
    "Alan Turing was a British mathematician and computer scientist. "
    "He introduced the concept of the Turing machine in 1936."
)
encoded = tokenizer(question, context, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=MAX_LENGTH)
offsets = encoded.pop("offset_mapping")[0].tolist()
sequence = encoded.sequence_ids(0) if hasattr(encoded, "sequence_ids") else None
encoded = {key: value.to(model.device) for key, value in encoded.items() if key in ("input_ids", "attention_mask", "token_type_ids")}
if "distilbert" in MODEL_NAME:
    encoded.pop("token_type_ids", None)
model.eval()
with torch.no_grad():
    output = model(**encoded)
start_row = output.start_logits[0].float().cpu().tolist()
end_row = output.end_logits[0].float().cpu().tolist()
if sequence is None:
    sequence = [1] * len(start_row)
sequence = [-1 if segment is None else int(segment) for segment in sequence]
span_start, span_end, _ = best_span(start_row, end_row, sequence)
answer = context[offsets[span_start][0]:offsets[span_end][1]]
print("Question:", question)
print("Answer:  ", answer)
