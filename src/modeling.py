"""Question-answering models.

Both models read the packed question and paragraph and emit one start logit and
one end logit per token. The answer is the span with the best legal start-end pair.

Approach 1 trains a small Transformer encoder from random weights.
Approach 2 and 3 fine-tune a pretrained DistilBERT encoder and train new heads.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class ExtractiveTransformerQA(nn.Module):
    """Transformer encoder with a start head and an end head, trained from scratch.

    Segment embeddings tell the encoder which tokens belong to the question and
    which belong to the paragraph. DistilBERT itself has no token-type embeddings,
    so this is one place the from-scratch model is explicit about the two inputs.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        max_length: int = 128,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward or (4 * d_model)
        self.dropout_p = dropout
        self.max_length = max_length
        self.pad_id = pad_id

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_emb = nn.Embedding(max_length, d_model)
        self.segment_emb = nn.Embedding(2, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.embed_norm = nn.LayerNorm(d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.start_head = nn.Linear(d_model, 1)
        self.end_head = nn.Linear(d_model, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.segment_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[self.pad_id].zero_()
        for head in (self.start_head, self.end_head):
            nn.init.normal_(head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(head.bias)

    def forward(self, input_ids, attention_mask, token_type_ids=None, start_positions=None, end_positions=None):
        batch, length = input_ids.shape
        if length > self.max_length:
            raise ValueError(f"Sequence length {length} exceeds model max_length {self.max_length}.")
        positions = torch.arange(length, device=input_ids.device).unsqueeze(0).expand(batch, length)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        hidden = self.token_emb(input_ids) * math.sqrt(self.d_model)
        hidden = hidden + self.position_emb(positions) + self.segment_emb(token_type_ids.clamp(0, 1))
        hidden = self.embed_norm(self.embed_dropout(hidden))
        # True marks positions the encoder must ignore.
        padding_mask = attention_mask == 0
        hidden = self.encoder(hidden, src_key_padding_mask=padding_mask)
        start_logits = self.start_head(hidden).squeeze(-1)
        end_logits = self.end_head(hidden).squeeze(-1)
        very_negative = torch.finfo(start_logits.dtype).min / 4
        start_logits = start_logits.masked_fill(padding_mask, very_negative)
        end_logits = end_logits.masked_fill(padding_mask, very_negative)
        loss = _span_loss(start_logits, end_logits, start_positions, end_positions)
        return {"loss": loss, "start_logits": start_logits, "end_logits": end_logits}


class DistilBertExtractiveQA(nn.Module):
    """Pretrained DistilBERT encoder plus two new span heads.

    The encoder already encodes the packed question and paragraph. Only the
    start and end heads are new. Fine-tuning updates the encoder as well.
    """

    def __init__(self, encoder) -> None:
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.dim
        self.start_head = nn.Linear(hidden, 1)
        self.end_head = nn.Linear(hidden, 1)
        for head in (self.start_head, self.end_head):
            nn.init.normal_(head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(head.bias)

    def forward(self, input_ids, attention_mask, token_type_ids=None, start_positions=None, end_positions=None):
        del token_type_ids  # DistilBERT has no segment embedding; the [SEP] tokens mark the boundary.
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        start_logits = self.start_head(hidden).squeeze(-1)
        end_logits = self.end_head(hidden).squeeze(-1)
        padding_mask = attention_mask == 0
        very_negative = torch.finfo(start_logits.dtype).min / 4
        start_logits = start_logits.masked_fill(padding_mask, very_negative)
        end_logits = end_logits.masked_fill(padding_mask, very_negative)
        loss = _span_loss(start_logits, end_logits, start_positions, end_positions)
        return {"loss": loss, "start_logits": start_logits, "end_logits": end_logits}


def _span_loss(start_logits, end_logits, start_positions, end_positions):
    if start_positions is None or end_positions is None:
        return None
    limit = start_logits.size(1) - 1
    start_positions = start_positions.clamp(0, limit)
    end_positions = end_positions.clamp(0, limit)
    start_loss = nn.functional.cross_entropy(start_logits, start_positions)
    end_loss = nn.functional.cross_entropy(end_logits, end_positions)
    return (start_loss + end_loss) / 2


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
