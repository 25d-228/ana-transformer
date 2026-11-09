"""Corpus BLEU and whitespace-normalized exact match."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import sacrebleu
from sacrebleu.metrics import BLEU


class Metric(ABC):
    name: str

    @abstractmethod
    def score(self, hypotheses: list[str], references: list[str]) -> float:
        """A single number, higher is better."""

    @abstractmethod
    def statistics(self, hypotheses: list[str], references: list[str]) -> list[Any]:
        """Extract per-sentence counts once, in order, for bootstrap resampling."""

    @abstractmethod
    def from_statistics(self, statistics: list[Any]) -> float:
        """Aggregate sentence statistics to recover the exact corpus score."""


class Bleu(Metric):
    """Case-sensitive corpus BLEU through SacreBLEU."""

    def __init__(self, tokenize: str = "13a") -> None:
        self.tokenize = tokenize
        self.name = f"BLEU/{tokenize}"
        self._bleu = BLEU(tokenize=tokenize)

    def score(self, hypotheses: list[str], references: list[str]) -> float:
        return sacrebleu.corpus_bleu(
            hypotheses, [references], tokenize=self.tokenize
        ).score

    def statistics(self, hypotheses: list[str], references: list[str]) -> list[Any]:
        """Use SacreBLEU's n-gram matches, totals, and sentence lengths."""
        return self._bleu._extract_corpus_statistics(hypotheses, [references])

    def from_statistics(self, statistics: list[Any]) -> float:
        return self._bleu._aggregate_and_compute(statistics).score


class ExactMatch(Metric):
    """Percentage of outputs that match after whitespace normalization."""

    name = "exact match"

    @staticmethod
    def _normalise(text: str) -> str:
        return " ".join((text or "").split())

    def score(self, hypotheses: list[str], references: list[str]) -> float:
        return self.from_statistics(self.statistics(hypotheses, references))

    def statistics(self, hypotheses: list[str], references: list[str]) -> list[Any]:
        return [
            1.0 if self._normalise(h) == self._normalise(r) else 0.0
            for h, r in zip(hypotheses, references, strict=True)
        ]

    def from_statistics(self, statistics: list[Any]) -> float:
        return 100.0 * sum(statistics) / max(len(statistics), 1)
