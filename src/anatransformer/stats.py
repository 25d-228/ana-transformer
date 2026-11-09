"""Example-bootstrap confidence intervals for fixed model predictions."""

import random
from dataclasses import dataclass

from anatransformer.metrics import Metric


@dataclass(frozen=True)
class Interval:
    """The observed score and percentile bounds from resampled examples."""

    score: float
    low: float
    high: float
    n: int
    what_varies: str

    @property
    def half_width(self) -> float:
        """Half the interval width, used for the table's symmetric ± display."""
        return (self.high - self.low) / 2


def bootstrap_score(
    system: list[str],
    references: list[str],
    metric: Metric,
    resamples: int = 1_000,
    seed: int = 12_345,
) -> Interval:
    """Estimate a 95% percentile interval by sampling examples with replacement.

    Sentence statistics are extracted once, then resampled. Corpus BLEU is
    recomputed from each sample's aggregate counts, not averaged by sentence.
    """
    if len(system) != len(references):
        raise ValueError("the system and the references must have the same length")
    if not references or resamples < 40:
        raise ValueError("Use nonempty predictions and at least 40 resamples.")

    statistics = metric.statistics(system, references)
    observed = metric.from_statistics(statistics)

    rng = random.Random(seed)
    size = len(references)
    scores = []
    for _ in range(resamples):
        picks = [rng.randrange(size) for _ in range(size)]
        scores.append(metric.from_statistics([statistics[i] for i in picks]))

    scores.sort()
    return Interval(
        score=observed,
        low=scores[int(0.025 * resamples)],
        high=scores[int(0.975 * resamples) - 1],
        n=size,
        what_varies="the test set",
    )
