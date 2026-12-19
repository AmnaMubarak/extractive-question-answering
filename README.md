# Extractive Question Answering

A Transformer span-prediction system on **SQuAD 1.1**. Given a paragraph and a question, the model returns the start and end of the answer inside the paragraph — it copies a span; it does not generate new words.

The project compares three setups:

1. **From scratch** — a small Transformer encoder with token, position, and segment embeddings, plus start/end heads (~3M parameters).
2. **Fine-tuned DistilBERT, truncated** — a pretrained encoder; paragraphs that do not fit the length limit are cut off.
3. **Fine-tuned DistilBERT, overlapping windows** — the same model, with long paragraphs split (stride 48) so an answer past the length limit can still be read.

**Best full-data result:** DistilBERT with windows on a Colab T4 — **EM 77.04**, **F1 85.27** on the official 10,570 development questions.

## Results

CPU subset (1,500 DistilBERT questions, max length 128, same 1,000 development questions):

| Model | Params | Minutes | EM | F1 | Answer visible |
| --- | ---: | ---: | ---: | ---: | ---: |
| **DistilBERT, windows** | 66.4M | 29.3 | **40.60** | **50.89** | 100% |
| DistilBERT, truncated | 66.4M | 18.3 | 26.80 | 36.25 | 83.1% |
| Scratch, 5,000 questions | 3.0M | 2.1 | 3.10 | 8.19 | 86.5% |

Full SQuAD 1.1 training (max length 384, stride 128, 2 epochs) from `results/colab_results.json`:

| Setting | EM | F1 | n |
| --- | ---: | ---: | ---: |
| Windows | 77.04 | 85.27 | 10,570 |
| Truncation | 76.85 | 85.06 | 10,570 |

Windows recover answers that truncation never shows the model. At length 384 the two settings are almost tied, because almost every gold span already fits.

## Project layout

```
main.py              train, evaluate, plot
demo.py              ask a question with a saved checkpoint
src/                 models, features, metrics, training loop
notebooks/           Colab full fine-tune and end-to-end notebook
report/              write-up, model comparison, error analysis
results/             comparison.csv, run logs, figures
data/                frozen split ids (SQuAD JSON is downloaded)
checkpoints/         created when you train (weights are gitignored)
```

Weights are not in the repo: DistilBERT checkpoints are ~250 MB and GitHub rejects files over 100 MB. Retrain with the commands below.

## Setup

Python 3.8 or newer.

```bash
pip install -r requirements.txt
```

SQuAD 1.1 (`train-v1.1.json`, `dev-v1.1.json`) downloads automatically into `data/`.

## Train and evaluate

```bash
python main.py all
```

That command downloads SQuAD, checks span alignment, trains every reported CPU model, and writes `results/comparison.csv` and `results/figures/`. Completed runs are skipped if you start again. Add `--force` to retrain.

```bash
python main.py self-check
python main.py train-scratch --name scratch_data_2500 --train-size 2500 --max-length 128 --layers 2 --epochs 5
python main.py train-distilbert --name distilbert_trunc --doc-stride 0
python main.py train-distilbert --name distilbert_window --doc-stride 48
python main.py analyze
python main.py plot
```

The CPU plan in `main.py` uses 1,500 fine-tuning questions, two epochs, and a maximum of 128 tokens. On a GPU, raise `distilbert_train_size`, `distilbert_epochs`, and `distilbert_max_length` before running `all`.

**Full DistilBERT fine-tune.** Upload `notebooks/finetune_distilbert_colab.ipynb` to Google Colab, set a T4 GPU, and choose Run all (~1–1.5 hours).

## Demo

After training:

```bash
python demo.py --checkpoint checkpoints/distilbert_window
```

Your own paragraph:

```bash
python demo.py --checkpoint checkpoints/distilbert_trunc --question "Your question" --context "Your paragraph"
```

## Write-up

| File | Contents |
| --- | --- |
| `report/technical_report.md` | Experiment write-up |
| `report/technical_report.pdf` | PDF version |
| `report/model_comparison.md` | Approach comparison and cost |
| `results/error_analysis.md` | Incorrect predictions |
| `results/comparison.csv` | Exact Match, F1, time |
