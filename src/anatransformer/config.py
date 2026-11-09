"""Model dimensions and optimizer settings shared by the command-line tools."""

from dataclasses import dataclass, replace
from enum import Enum


class Site(Enum):
    ENCODER_SELF = "encoder_self"
    DECODER_SELF = "decoder_self"
    CROSS = "cross"

    @property
    def query_stream_is_complete(self) -> bool:
        return self is Site.ENCODER_SELF


ALL_SITES = frozenset(Site)
ENCODER_ONLY = frozenset({Site.ENCODER_SELF})


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    n_encoder_layers: int = 4
    n_decoder_layers: int = 4
    dropout: float = 0.1
    label_smoothing: float = 0.1
    max_positions: int = 256
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("Model width must be divisible by the head count.")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_attention_sites(self) -> int:
        return self.n_encoder_layers + 2 * self.n_decoder_layers


@dataclass(frozen=True)
class TrainingConfig:
    max_steps: int = 20000
    batch_size: int = 256
    learning_rate: float = 0.005
    warmup_steps: int = 2000
    schedule: str = "inverse_sqrt"
    selection: str = "best_dev_bleu"
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    adam_betas: tuple[float, float] = (0.9, 0.98)
    adam_eps: float = 1e-9
    eval_every: int = 1000
    dev_bleu_every: int = 1000
    seed: int = 42
    microbatch: int = 64
    decode_batch_size: int = 16
    beam_size: int = 5

    def learning_rate_at(self, step: int) -> float:
        if self.schedule == "constant" or self.warmup_steps <= 0:
            return self.learning_rate
        if step <= self.warmup_steps:
            return self.learning_rate * max(step, 1) / self.warmup_steps
        return self.learning_rate * (self.warmup_steps / step) ** 0.5

    def with_overrides(self, **values) -> "TrainingConfig":
        return replace(self, **values)
