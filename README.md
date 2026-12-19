# DS5007 Assignment 2 — Extractive Question Answering

**Amna Mubarak** (25k-8235)
DS5007 / CS6003 — Natural Language Processing, Fall 2026
FAST-NUCES · Dr Muhammad Rafi

A Transformer extractive QA system on **SQuAD 1.1**. The model reads a paragraph and a question and predicts the start and end of the answer span inside the paragraph.

## Approaches

1. **From scratch** — small Transformer encoder (token, position, and segment embeddings) plus start/end heads (~3M parameters).
2. **Fine-tuned DistilBERT, truncated** — pretrained encoder; paragraphs that do not fit 128 tokens are cut off.
3. **Fine-tuned DistilBERT, overlapping windows** — same model; long paragraphs are split with stride 48 so answers past the length limit can still be read.

## Results (same 1,000 SQuAD 1.1 dev questions)

CPU subset (1,500 DistilBERT questions, max length 128):

| Model | Params | Minutes | EM | F1 | Answer visible |
| --- | ---: | ---: | ---: | ---: | ---: |
| **DistilBERT, windows** | 66.4M | 29.3 | **40.60** | **50.89** | 100% |
| DistilBERT, truncated | 66.4M | 18.3 | 26.80 | 36.25 | 83.1% |
| Scratch, 5,000 questions | 3.0M | 2.1 | 3.10 | 8.19 | 86.5% |

Full SQuAD 1.1 train on a Colab T4 (max length 384, stride 128, 2 epochs) — see `results/colab_results.json`:

| Setting | EM | F1 | n |
| --- | ---: | ---: | ---: |
| Windows | 77.04 | 85.27 | 10,570 |
| Truncation | 76.85 | 85.06 | 10,570 |

## Repository layout

```
assignment/          course brief
main.py              train, evaluate, plot
demo.py              ask a question with a saved checkpoint
src/                 models, features, metrics, engine
notebooks/           Colab full fine-tune + assignment notebook
report/              technical report, model comparison, error analysis
results/             comparison.csv, run logs, figures
data/                frozen split ids (SQuAD JSON is downloaded)
checkpoints/         created when you train (weights are gitignored)
```

Weights are not committed: DistilBERT checkpoints are ~250 MB and GitHub rejects files over 100 MB. Retrain with the commands below.

## Setup

Python 3.8 or newer.

```bash
pip install -r requirements.txt
```

SQuAD 1.1 (`train-v1.1.json`, `dev-v1.1.json`) is downloaded automatically into `data/`.

## Train and evaluate

```bash
python main.py all
```

That command downloads SQuAD, checks span alignment, trains every reported CPU model, and writes `results/comparison.csv` and `results/figures/`. Completed runs are skipped if you start the command again. Add `--force` to retrain.

Useful pieces:

```bash
python main.py self-check
python main.py train-scratch --name scratch_data_2500 --train-size 2500 --max-length 128 --layers 2 --epochs 5
python main.py train-distilbert --name distilbert_trunc --doc-stride 0
python main.py train-distilbert --name distilbert_window --doc-stride 48
python main.py analyze
python main.py plot
```

The CPU plan in `main.py` uses 1,500 fine-tuning questions, two epochs, and a maximum of 128 tokens. On a GPU, raise `distilbert_train_size`, `distilbert_epochs`, and `distilbert_max_length` before running `all`.

**Full DistilBERT fine-tune.** Upload `notebooks/Colab_DistilBERT_SQuAD.ipynb` to Google Colab, set a T4 GPU, and choose Run all (~1–1.5 hours).

## Demo

After training:

```bash
python demo.py --checkpoint checkpoints/distilbert_window
```

Your own paragraph:

```bash
python demo.py --checkpoint checkpoints/distilbert_trunc --question "Your question" --context "Your paragraph"
```

## Report

| File | Contents |
| --- | --- |
| `report/Technical_Report.md` | 4–6 page write-up |
| `report/NLP_Assignment_2_Report.pdf` | submitted PDF |
| `report/Model_Comparison.md` | approach comparison and cost |
| `results/error_analysis.md` | 12 incorrect answers |
| `results/comparison.csv` | Exact Match, F1, time |
