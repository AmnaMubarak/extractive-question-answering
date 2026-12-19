"""Save the tables and graphs required by the assignment."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {
    "scratch": "#0072B2",
    "distilbert_trunc": "#E69F00",
    "distilbert_window": "#009E73",
    "neutral": "#555555",
}


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
        }
    )


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_coverage(char_rows: list[dict], token_rows: list[dict], path: Path):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    axes[0].plot(
        [row["first_chars"] for row in char_rows],
        [row["coverage"] for row in char_rows],
        marker="o",
        color=COLORS["neutral"],
    )
    axes[0].set_xlabel("Characters kept from the start of the paragraph")
    axes[0].set_ylabel("Gold answers still inside the paragraph (%)")
    axes[0].set_title("Shortening the paragraph")
    axes[0].set_ylim(0, 105)

    lengths = [row["max_length"] for row in token_rows]
    axes[1].plot(
        lengths,
        [row["truncation_coverage"] for row in token_rows],
        marker="o",
        color=COLORS["distilbert_trunc"],
        label="Truncation",
    )
    axes[1].plot(
        lengths,
        [row["window_coverage"] for row in token_rows],
        marker="o",
        color=COLORS["distilbert_window"],
        label="Overlapping windows",
    )
    axes[1].set_xlabel("Maximum tokens")
    axes[1].set_ylabel("Gold answers fully inside the input (%)")
    axes[1].set_title("Truncation versus sliding windows")
    axes[1].set_ylim(0, 105)
    axes[1].legend()
    _save(fig, path)


DISPLAY_NAMES = {
    "distilbert_trunc": "DistilBERT, truncated",
    "distilbert_window": "DistilBERT, windows",
    "scratch_data_2500": "From scratch, 2,500",
    "scratch_data_800": "From scratch, 800",
    "scratch_data_5000": "From scratch, 5,000",
}


def display_name(name: str) -> str:
    return DISPLAY_NAMES.get(name, name.replace("_", " "))


def plot_training(runs: list[dict], path: Path):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for run in runs:
        history = run["history"]
        epochs = [row["epoch"] for row in history]
        label = display_name(run["name"])
        axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label=label)
        axes[1].plot(epochs, [row["val_f1"] for row in history], marker="o", label=label)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training loss")
    axes[0].set_title("Training loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation F1")
    axes[1].set_title("Validation F1")
    axes[1].legend(fontsize=8)
    _save(fig, path)


def plot_bars(rows: list[dict], path: Path, xlabel: str, title: str):
    _style()
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    labels = [row["label"] for row in rows]
    xs = range(len(rows))
    width = 0.36
    ax.bar([x - width / 2 for x in xs], [row["exact_match"] for row in rows], width=width, label="Exact Match", color="#0072B2")
    ax.bar([x + width / 2 for x in xs], [row["f1"] for row in rows], width=width, label="Token F1", color="#E69F00")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend()
    _save(fig, path)


def plot_cost(runs: list[dict], path: Path):
    _style()
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for run in runs:
        minutes = run["train_seconds"] / 60.0
        ax.scatter(minutes, run["dev"]["f1"], s=70)
        ax.annotate(display_name(run["name"]), (minutes, run["dev"]["f1"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Training time (minutes)")
    ax.set_ylabel("Dev F1")
    ax.set_title("Accuracy against training time")
    _save(fig, path)


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    # Union of keys, with the first row's order first.
    fields = list(rows[0].keys())
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_runs(runs_dir: Path) -> list[dict]:
    runs = []
    if not runs_dir.exists():
        return runs
    for path in sorted(runs_dir.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("status") == "completed" and "dev" in payload:
            runs.append(payload)
    return runs
