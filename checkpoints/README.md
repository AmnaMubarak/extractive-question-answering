# Checkpoints

Trained weights are **not** in this repository (DistilBERT checkpoints are ~250 MB each; GitHub’s file limit is 100 MB).

Train locally:

```bash
python main.py all
```

Then load the windowed DistilBERT system:

```bash
python demo.py --checkpoint checkpoints/distilbert_window
```

`meta.json` and tokenizer files are written next to `pytorch_model.bin` (DistilBERT) or `model.pt` (from-scratch).
