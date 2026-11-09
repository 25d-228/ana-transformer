"""Task-specific model dimensions, training settings, and text locations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from .config import ModelConfig, TrainingConfig
from .metrics import Bleu, ExactMatch, Metric

if TYPE_CHECKING:
    from .data import Example


@dataclass(frozen=True)
class Task:
    name: str
    source_language: str
    target_language: str
    model: ModelConfig
    training: TrainingConfig
    max_source_length: int = 80
    max_target_length: int = 80
    max_decode_length: int = 80
    tokenizer_type: str = "bpe"
    character_coverage: float = 0.9995

    @property
    def vocab_size(self) -> int:
        return self.model.vocab_size

    @property
    def max_positions(self) -> int:
        return self.model.max_positions

    @property
    def metric(self) -> Metric:
        return ExactMatch() if self.name == "cogs" else Bleu()

    @property
    def splits(self) -> tuple[str, ...]:
        return (
            ("train", "dev", "test", "gen")
            if self.name == "cogs"
            else ("train", "dev", "test")
        )

    def model_config(self, vocab_size: int) -> ModelConfig:
        return replace(self.model, vocab_size=vocab_size)

    def training_config(self) -> TrainingConfig:
        return self.training

    def tokenizer_path(self, data_dir: str | Path) -> Path:
        return Path(data_dir) / self.name / "tokenizer.model"

    def load_split(
        self, split: str, data_dir: str | Path, limit: int | None = None
    ) -> list[Example]:
        from .data import read_examples

        if split not in self.splits:
            raise ValueError(
                f"{self.name} has no split {split!r}; choose {self.splits}."
            )
        return read_examples(self, split, Path(data_dir), limit)


_MULTI30K_MODEL = ModelConfig(
    vocab_size=10000,
    d_model=128,
    n_heads=4,
    d_ff=256,
    n_encoder_layers=4,
    n_decoder_layers=4,
    dropout=0.3,
    label_smoothing=0.1,
)

_TASKS = {
    f"multi30k_en_{language}": Task(
        name=f"multi30k_en_{language}",
        source_language="en",
        target_language=language,
        model=_MULTI30K_MODEL,
        training=TrainingConfig(),
    )
    for language in ("de", "fr", "cs")
}
_TASKS["cogs"] = Task(
    name="cogs",
    source_language="en",
    target_language="logical_form",
    model=ModelConfig(
        vocab_size=1000,
        d_model=512,
        n_heads=8,
        d_ff=512,
        n_encoder_layers=2,
        n_decoder_layers=2,
        dropout=0.1,
        label_smoothing=0.0,
        max_positions=640,
    ),
    training=TrainingConfig(
        max_steps=50000,
        batch_size=128,
        learning_rate=0.0001,
        warmup_steps=0,
        schedule="constant",
        selection="final",
        adam_betas=(0.9, 0.999),
        dev_bleu_every=0,
        microbatch=32,
    ),
    max_source_length=96,
    max_target_length=512,
    max_decode_length=512,
    tokenizer_type="word",
    character_coverage=1.0,
)
_TASKS["iwslt14_de_en"] = Task(
    name="iwslt14_de_en",
    source_language="de",
    target_language="en",
    model=ModelConfig(
        vocab_size=10000,
        d_model=512,
        n_heads=4,
        d_ff=1024,
        n_encoder_layers=6,
        n_decoder_layers=6,
        dropout=0.3,
        label_smoothing=0.1,
    ),
    training=TrainingConfig(
        max_steps=50000,
        batch_size=160,
        learning_rate=0.0005,
        warmup_steps=4000,
        weight_decay=0.0001,
        dev_bleu_every=5000,
        microbatch=20,
    ),
    max_source_length=96,
    max_target_length=96,
    max_decode_length=96,
)

TASK_NAMES = tuple(_TASKS)


def get_task(name: str) -> Task:
    try:
        return _TASKS[name]
    except KeyError:
        choices = ", ".join(TASK_NAMES)
        raise ValueError(f"Unknown task {name!r}; choose from {choices}.") from None
