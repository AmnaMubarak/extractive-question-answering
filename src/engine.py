"""Training loop and span decoding shared by the scratch and DistilBERT models."""

from __future__ import annotations

import time
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from src.features import span_text
from src.metrics import score_one, score_predictions


def collate_features(features):
    """Pad a batch on the right. Dynamic padding avoids spending CPU time on extra pad tokens."""
    width = max(len(feature.input_ids) for feature in features)
    input_ids = []
    attention_mask = []
    token_type_ids = []
    start_positions = []
    end_positions = []
    for feature in features:
        pad_by = width - len(feature.input_ids)
        input_ids.append(feature.input_ids + [0] * pad_by)
        attention_mask.append(feature.attention_mask + [0] * pad_by)
        token_type_ids.append(feature.token_type_ids + [0] * pad_by)
        start_positions.append(feature.start_position)
        end_positions.append(feature.end_position)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "token_type_ids": torch.tensor(token_type_ids, dtype=torch.long),
        "start_positions": torch.tensor(start_positions, dtype=torch.long),
        "end_positions": torch.tensor(end_positions, dtype=torch.long),
    }


def move_batch(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def adamw_groups(model, body_lr: float, head_lr: float, weight_decay: float):
    groups = {
        "body_decay": [],
        "body_nodecay": [],
        "head_decay": [],
        "head_nodecay": [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_head = name.startswith("start_head") or name.startswith("end_head")
        no_decay = name.endswith("bias") or "norm" in name.lower() or "LayerNorm" in name
        if is_head and no_decay:
            groups["head_nodecay"].append(parameter)
        elif is_head:
            groups["head_decay"].append(parameter)
        elif no_decay:
            groups["body_nodecay"].append(parameter)
        else:
            groups["body_decay"].append(parameter)
    named = [
        ("body_decay", body_lr, weight_decay),
        ("body_nodecay", body_lr, 0.0),
        ("head_decay", head_lr, weight_decay),
        ("head_nodecay", head_lr, 0.0),
    ]
    return [
        {"params": groups[name], "lr": lr, "weight_decay": decay}
        for name, lr, decay in named
        if groups[name]
    ]


def _schedule(step: int, warmup: int, total_steps: int) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    remain = total_steps - step
    span = max(1, total_steps - warmup)
    return max(0.0, float(remain) / float(span))


def best_span(start_logits, end_logits, sequence_ids, max_answer_len: int):
    """Highest-scoring span that lies inside the paragraph and is not longer than the cap.

    Start and end are trained independently, so the argmax of each head can be an
    illegal span. Decoding searches the legal pairs instead.
    """
    context_indexes = [index for index, segment in enumerate(sequence_ids) if segment == 1]
    null_score = float(start_logits[0] + end_logits[0])
    if not context_indexes:
        return 0, 0, null_score, null_score
    best_score = None
    best_pair = (context_indexes[0], context_indexes[0])
    for start in context_indexes:
        last = start + max_answer_len
        for end in context_indexes:
            if end < start or end >= last:
                continue
            score = float(start_logits[start] + end_logits[end])
            if best_score is None or score > best_score:
                best_score = score
                best_pair = (start, end)
    return best_pair[0], best_pair[1], best_score if best_score is not None else null_score, null_score


@torch.no_grad()
def predict(model, features, examples_by_id, device, batch_size: int, max_answer_len: int, use_null: bool):
    """Decode one answer per question. Windows of the same question compete by score."""
    model.eval()
    loader = DataLoader(features, batch_size=batch_size, shuffle=False, collate_fn=collate_features)
    candidates = defaultdict(list)
    # Batches are padded to different widths, so each batch is decoded before the next one.
    cursor = 0
    for batch in loader:
        width = batch["input_ids"].size(0)
        batch_features = features[cursor : cursor + width]
        cursor += width
        batch = move_batch(batch, device)
        output = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch["token_type_ids"],
        )
        start_logits = output["start_logits"].cpu()
        end_logits = output["end_logits"].cpu()
        for index, feature in enumerate(batch_features):
            length = len(feature.input_ids)
            start, end, score, null_score = best_span(
                start_logits[index, :length].tolist(),
                end_logits[index, :length].tolist(),
                feature.sequence_ids,
                max_answer_len,
            )
            if use_null and score < null_score:
                text = ""
                score = null_score
            else:
                text = span_text(examples_by_id[feature.example_id].context, feature, start, end)
            candidates[feature.example_id].append(
                {
                    "text": text,
                    "score": score,
                    "answerable_window": feature.answerable,
                    "window_index": feature.window_index,
                }
            )

    predictions = {}
    details = {}
    for example_id, rows in candidates.items():
        best = max(rows, key=lambda row: row["score"])
        predictions[example_id] = best["text"]
        details[example_id] = {
            "prediction": best["text"],
            "score": best["score"],
            "answerable": any(row["answerable_window"] for row in rows),
            "n_windows": len(rows),
        }
    return predictions, details


def evaluate_model(model, features, examples, examples_by_id, device, batch_size, max_answer_len, use_null):
    predictions, details = predict(
        model, features, examples_by_id, device, batch_size, max_answer_len, use_null
    )
    metrics = score_predictions(examples, predictions)
    return metrics, predictions, details


def per_example_scores(examples, predictions: dict[str, str]) -> dict[str, dict]:
    return {example.qid: score_one(example, predictions.get(example.qid, "")) for example in examples}


def train_model(
    model,
    train_features,
    val_features,
    val_examples,
    examples_by_id,
    device,
    epochs: int,
    batch_size: int,
    body_lr: float,
    head_lr: float,
    weight_decay: float,
    max_answer_len: int,
    use_null: bool,
    grad_clip: float = 1.0,
):
    loader = DataLoader(train_features, batch_size=batch_size, shuffle=True, collate_fn=collate_features)
    optimizer = torch.optim.AdamW(adamw_groups(model, body_lr, head_lr, weight_decay))
    total_steps = max(1, len(loader) * epochs)
    warmup = max(1, int(0.1 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _schedule(step, warmup, total_steps),
    )

    history = []
    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    started = time.perf_counter()
    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        epoch_started = time.perf_counter()
        total_batches = len(loader)
        for batch in loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch["token_type_ids"],
                start_positions=batch["start_positions"],
                end_positions=batch["end_positions"],
            )
            loss = output["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            running += float(loss.item())
            seen += 1
            if total_batches >= 80 and seen % 40 == 0:
                print(f"    step {seen}/{total_batches}  loss {float(loss.item()):.4f}", flush=True)
        train_loss = running / max(1, seen)
        val_metrics, _, _ = evaluate_model(
            model,
            val_features,
            val_examples,
            examples_by_id,
            device,
            batch_size,
            max_answer_len,
            use_null,
        )
        current_lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_em": val_metrics["exact_match"],
            "val_f1": val_metrics["f1"],
            "val_n": val_metrics["n"],
            "epoch_seconds": time.perf_counter() - epoch_started,
            "lr": current_lr,
        }
        history.append(row)
        print(
            f"  epoch {epoch}/{epochs}  loss {train_loss:.4f}  "
            f"val EM {val_metrics['exact_match']:.2f}  val F1 {val_metrics['f1']:.2f}  "
            f"({row['epoch_seconds']:.1f}s)",
            flush=True,
        )
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "train_seconds": time.perf_counter() - started,
    }
