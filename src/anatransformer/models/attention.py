"""Multi-head attention, shared by all projection variants."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from anatransformer.config import Site

from .projections import QKVProjection


@dataclass
class AttentionCache:
    """Keys and values split into heads, retained between generation steps."""

    key: Tensor | None = None
    value: Tensor | None = None


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention with pluggable Q/K/V projections."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        projection: QKVProjection,
        site: Site,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5
        self.site = site

        self.projection = projection
        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

    def _join_heads(self, x: Tensor) -> Tensor:
        batch, _, length, _ = x.shape
        return x.transpose(1, 2).reshape(batch, length, self.n_heads * self.head_dim)

    def _attend(
        self, query: Tensor, key: Tensor, value: Tensor, blocked: Tensor | None
    ) -> Tensor:
        scores = torch.matmul(query * self.scale, key.transpose(-2, -1))
        if blocked is not None:
            scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)

        weights = self.dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(weights, value)
        return self.output(self._join_heads(context))

    def forward(
        self,
        query_input: Tensor,
        kv_input: Tensor,
        query_mask: Tensor,
        kv_mask: Tensor,
        blocked: Tensor | None = None,
    ) -> Tensor:
        """`blocked` is a boolean mask, True where a query may not read a key."""
        query, key, value = self.projection(query_input, kv_input, query_mask, kv_mask)
        return self._attend(
            self._split_heads(query),
            self._split_heads(key),
            self._split_heads(value),
            blocked,
        )

    def step(
        self,
        query_input: Tensor,
        kv_input: Tensor | None,
        query_mask: Tensor,
        kv_mask: Tensor | None,
        cache: AttentionCache,
        blocked: Tensor | None = None,
    ) -> Tensor:
        """One query position, reading keys and values that were computed earlier.

        Cross-attention computes encoder keys/values once. Decoder self-attention
        appends the current position to its cache. Queries have shape (B, 1, D).
        """
        query = self._split_heads(self.projection.query_only(query_input, query_mask))

        if self.site is Site.CROSS:
            if cache.key is None:
                key, value = self.projection.key_value(kv_input, kv_mask)
                cache.key = self._split_heads(key)
                cache.value = self._split_heads(value)
        else:
            key, value = self.projection.key_value(query_input, query_mask)
            key = self._split_heads(key)
            value = self._split_heads(value)
            if cache.key is None:
                cache.key, cache.value = key, value
            else:
                cache.key = torch.cat([cache.key, key], dim=2)
                cache.value = torch.cat([cache.value, value], dim=2)

        return self._attend(query, cache.key, cache.value, blocked)
