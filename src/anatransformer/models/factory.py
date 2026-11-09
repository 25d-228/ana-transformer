"""Build the eight public model variants from one encoder-decoder."""

import torch
from torch import nn

from anatransformer.config import ModelConfig, Site

from .analogy import (
    AfterProjectionAnalogy,
    BeforeProjectionAnalogy,
    CrossAttentionBranches,
    LinearRoleBranches,
    LowRankProjection,
)
from .attention import MultiHeadAttention
from .projections import (
    DiagonalRescale,
    FullPermutationProjection,
    LocalPermutationMixing,
    SeparateQKV,
    SharedQKV,
)
from .transformer import Seq2SeqTransformer

MODEL_LABELS = {
    "transformer": "Original Transformer",
    "shared_projection": "Transformer with one projection",
    "local_all_attention": "Local (all attention)",
    "full_permutation": "Full permutation",
    "ordered_analogy": "Ordered analogy",
    "ordered_low_rank": "Ordered low-rank (without analogy)",
    "ordered_analogy_before": "Ordered analogy (before projection)",
    "adaptive_ordered_analogy": "Adaptive ordered analogy",
}
MODEL_NAMES = tuple(MODEL_LABELS)


def _backbone(name: str, shape: ModelConfig) -> Seq2SeqTransformer:
    def attention(site: Site) -> MultiHeadAttention:
        if name == "transformer":
            projection = SeparateQKV(shape.d_model)
        elif name == "full_permutation" and site is Site.ENCODER_SELF:
            projection = FullPermutationProjection(shape.d_model)
        else:
            role = (
                LocalPermutationMixing
                if name == "local_all_attention"
                else DiagonalRescale
            )
            projection = SharedQKV(shape.d_model, role)
        return MultiHeadAttention(
            shape.d_model,
            shape.n_heads,
            projection,
            site,
            shape.dropout,
        )

    return Seq2SeqTransformer(shape, attention)


def _copy_branches(target: nn.Module, source: nn.Module) -> None:
    with torch.no_grad():
        for name, layer in target.down.items():
            layer.weight.copy_(source.down[name].weight)
        for name, layer in target.up.items():
            layer.weight.copy_(source.up[name].weight)


def build_model(
    name: str,
    shape: ModelConfig,
    seed: int = 42,
) -> Seq2SeqTransformer:
    """Seed construction so a configuration reproduces its initial weights."""
    if name not in MODEL_LABELS:
        raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
    torch.manual_seed(seed)
    if name in MODEL_NAMES[:4]:
        return _backbone(name, shape)

    model = _backbone("shared_projection", shape)
    encoder_originals = [layer.self_attention.projection for layer in model.encoder]
    cross_originals = [layer.cross_attention.projection for layer in model.decoder]
    # Additions use a private RNG scope. Every ordered model begins with the
    # same backbone, branch weights, and ordinary analogy initialization.
    with torch.random.fork_rng(devices=[]):
        for layer in model.encoder:
            layer.self_attention.projection = BeforeProjectionAnalogy(
                layer.self_attention.projection,
            )
        for layer in model.decoder:
            layer.cross_attention.projection = CrossAttentionBranches(
                layer.cross_attention.projection,
                shape.d_model,
            )

    with torch.random.fork_rng(devices=[]):
        if name == "adaptive_ordered_analogy":
            for layer in model.encoder:
                for change in layer.self_attention.projection.changes.values():
                    change.refine(adaptive_strength=True, scale_per_form=True)
        elif name == "ordered_low_rank":
            for layer in model.encoder:
                layer.self_attention.projection = LowRankProjection(
                    layer.self_attention.projection,
                )
        elif name == "ordered_analogy":
            for layer, original in zip(model.encoder, encoder_originals, strict=True):
                previous = layer.self_attention.projection
                projection = AfterProjectionAnalogy(original)
                _copy_branches(projection, previous)
                layer.self_attention.projection = projection
            for layer, original in zip(model.decoder, cross_originals, strict=True):
                previous = layer.cross_attention.projection
                projection = LinearRoleBranches(original)
                _copy_branches(projection, previous)
                layer.cross_attention.projection = projection
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
