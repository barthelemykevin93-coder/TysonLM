"""TysonLM v0.2 : petit Transformer causal entraîné de zéro sur CPU."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, dim, heads, context=128, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        mask = torch.ones(context, context, dtype=torch.bool).triu(1)
        self.register_buffer("mask", mask, persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.norm1(x)
        y, _ = self.attn(y, y, y, need_weights=False, is_causal=True,
                         attn_mask=self.mask[:y.size(1), :y.size(1)])
        x = x + self.dropout(y)
        return x + self.dropout(self.ff(self.norm2(x)))


class TysonLM(nn.Module):
    def __init__(self, vocab, context=128, dim=128, heads=4, layers=3, dropout=0.0):
        super().__init__()
        if min(vocab, context, dim, heads, layers) < 1 or dim % heads:
            raise ValueError("Dimensions incompatibles avec les têtes d’attention.")
        self.context = context
        self.token = nn.Embedding(vocab, dim)
        self.position = nn.Embedding(context, dim)
        self.blocks = nn.Sequential(*(Block(dim, heads, context, dropout) for _ in range(layers)))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2 or not (1 <= ids.size(1) <= self.context) or ids.size(0) == 0:
            raise ValueError("Forme attendue [lot, séquence] non vide dans le contexte.")
        if ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("Identifiants entiers requis.")
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(pos)
        return self.head(self.norm(self.blocks(x)))
