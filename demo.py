"""Load a saved checkpoint and extract an answer from a paragraph.

Examples
--------
The assignment's Alan Turing question, using a fine-tuned DistilBERT checkpoint:

    python demo.py --checkpoint checkpoints/distilbert_window

Your own question:

    python demo.py --checkpoint checkpoints/distilbert_trunc ^
        --question "In which year did Alan Turing introduce the Turing machine?" ^
        --context "Alan Turing was a British mathematician and computer scientist. He introduced the concept of the Turing machine in 1936."
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import Example
from src.engine import predict
from src.features import WordTokenizer, build_features, wordpiece_encode
from src.modeling import DistilBertExtractiveQA, ExtractiveTransformerQA


def load_checkpoint(directory: Path, device: torch.device):
    with (directory / "meta.json").open(encoding="utf-8") as handle:
        meta = json.load(handle)
    if meta["model_type"] == "scratch":
        payload = torch.load(directory / "model.pt", map_location="cpu")
        config = payload["config"]
        model = ExtractiveTransformerQA(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            nhead=config.get("nhead", 4),
            num_layers=config["layers"],
            dropout=0.0,
            max_length=config["max_length"],
            pad_id=0,
        )
        model.load_state_dict(payload["state_dict"])
        tokenizer = WordTokenizer.load(directory / "vocab.json")
        encode = tokenizer.encode
        cls_id, sep_id = tokenizer.cls_id, tokenizer.sep_id
    else:
        from transformers import DistilBertConfig, DistilBertModel, DistilBertTokenizerFast

        config = DistilBertConfig.from_pretrained(directory)
        model = DistilBertExtractiveQA(DistilBertModel(config))
        state = torch.load(directory / "pytorch_model.bin", map_location="cpu")
        model.load_state_dict(state)
        tokenizer = DistilBertTokenizerFast.from_pretrained(directory)
        encode = lambda text: wordpiece_encode(tokenizer, text)
        cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    model.to(device)
    model.eval()
    return model, encode, cls_id, sep_id, meta


def answer_question(directory: Path, question: str, context: str) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, encode, cls_id, sep_id, meta = load_checkpoint(directory, device)
    example = Example(
        qid="demo",
        title="demo",
        context_id="demo::0",
        context=context,
        question=question,
        answers=[{"text": "", "answer_start": 0}],
    )
    features = build_features(
        [example],
        encode,
        cls_id,
        sep_id,
        max_length=meta["max_length"],
        doc_stride=meta["doc_stride"],
    )
    # The empty gold answer must not affect decoding. Mark windows as ordinary paragraph views.
    predictions, _ = predict(
        model,
        features,
        {"demo": example},
        device,
        batch_size=8,
        max_answer_len=meta.get("max_answer_len", 30),
        use_null=bool(meta.get("use_null", False)),
    )
    return predictions.get("demo", "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract an answer span with a saved model")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--question", default="In which year did Alan Turing introduce the Turing machine?")
    parser.add_argument(
        "--context",
        default=(
            "Alan Turing was a British mathematician and computer scientist. "
            "He introduced the concept of the Turing machine in 1936."
        ),
    )
    args = parser.parse_args()
    prediction = answer_question(args.checkpoint, args.question, args.context)
    print("Question:  ", args.question)
    print("Paragraph: ", args.context)
    print("Answer:    ", prediction or "[empty]")


if __name__ == "__main__":
    main()
