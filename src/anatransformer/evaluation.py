"""Generate text, score a split, and preserve training's random-number stream."""

from __future__ import annotations

import json
import os
import random
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch

from anatransformer.decoding import beam_decode
from anatransformer.metrics import Bleu, ExactMatch
from anatransformer.stats import bootstrap_score


def random_state() -> dict:
    """Do not initialize a GPU when the user selected CPU execution."""
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": (torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []),
    }


def restore_random_state(state: dict) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def evaluation_mode(model):
    """Evaluation must not consume the next training dropout random numbers."""
    state = random_state()
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        restore_random_state(state)
        model.train(was_training)


def metric_for(task):
    return ExactMatch() if task.name == "cogs" else Bleu()


def translate_texts(
    model,
    texts: list[str],
    tokenizer,
    task,
    device,
    *,
    batch_size: int = 16,
    beam_size: int = 5,
    max_length: int | None = None,
) -> list[str]:
    """Use the same cached decoder for evaluation and interactive translation."""
    if batch_size < 1:
        raise ValueError("Decode batch size must be positive.")
    encoded = [tokenizer.encode(text, task.max_source_length) for text in texts]
    # Similar lengths share a decode batch, so short sentences avoid paying for
    # the longest sentence in the split. Restore the caller's order afterwards.
    order = sorted(range(len(encoded)), key=lambda index: len(encoded[index]))
    predictions = [""] * len(texts)
    limit = max_length or task.max_decode_length
    with evaluation_mode(model):
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch = [encoded[index] for index in indices]
            width = max(len(ids) for ids in batch)
            source = torch.full(
                (len(batch), width),
                model.config.pad_id,
                dtype=torch.long,
                device=device,
            )
            for index, ids in enumerate(batch):
                source[index, : len(ids)] = torch.tensor(
                    ids,
                    dtype=torch.long,
                    device=device,
                )
            mask = (source != model.config.pad_id).long()
            generated = beam_decode(
                model,
                source,
                mask,
                limit,
                beam_size=beam_size,
            )
            for index, ids in zip(indices, generated.tolist(), strict=True):
                predictions[index] = tokenizer.decode(ids).strip()
    return predictions


def score_examples(
    model,
    examples,
    tokenizer,
    task,
    device,
    *,
    batch_size=16,
    beam_size=5,
    max_length=None,
) -> tuple[float, list[str], list[str]]:
    predictions = translate_texts(
        model,
        [example.source for example in examples],
        tokenizer,
        task,
        device,
        batch_size=batch_size,
        beam_size=beam_size,
        max_length=max_length,
    )
    references = [example.target for example in examples]
    return metric_for(task).score(predictions, references), predictions, references


def _write_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def evaluate_split(
    model,
    examples,
    tokenizer,
    task,
    device,
    out_dir: Path,
    split: str,
    *,
    batch_size: int = 16,
    beam_size: int = 5,
    resamples: int = 1000,
    max_length: int | None = None,
    dry_run: bool = False,
) -> dict:
    """Save the actual predictions beside the metric and bootstrap interval."""
    if not examples:
        raise ValueError(f"The {split} split has no examples.")
    out_dir.mkdir(parents=True, exist_ok=True)
    score, predictions, references = score_examples(
        model,
        examples,
        tokenizer,
        task,
        device,
        batch_size=batch_size,
        beam_size=beam_size,
        max_length=max_length,
    )
    metric = metric_for(task)
    report = {
        "split": split,
        "metric": metric.name,
        "score": score,
        "examples": len(examples),
        "beam_size": beam_size,
        "max_decode_length": max_length or task.max_decode_length,
        "dry_run": dry_run,
    }
    if resamples:
        if resamples < 40:
            raise ValueError("Use at least 40 bootstrap resamples, or 0 to disable.")
        interval = bootstrap_score(predictions, references, metric, resamples)
        report["confidence_interval"] = {
            **asdict(interval),
            "half_width": interval.half_width,
            "confidence": 0.95,
            "resamples": resamples,
            "seed": 12345,
        }
    _write_text(out_dir / f"{split}.predictions.txt", "\n".join(predictions) + "\n")
    _write_text(out_dir / f"{split}.references.txt", "\n".join(references) + "\n")
    samples = [
        {"source": example.source, "reference": reference, "prediction": prediction}
        for example, reference, prediction in zip(
            examples[:4],
            references[:4],
            predictions[:4],
            strict=True,
        )
    ]
    _write_text(
        out_dir / f"{split}.examples.json",
        json.dumps(samples, indent=2, ensure_ascii=False) + "\n",
    )
    _write_text(
        out_dir / f"{split}.json",
        json.dumps(report, indent=2, allow_nan=False) + "\n",
    )
    if dry_run:
        print("Dry-run output: these few updates do not measure model quality.")
        for sample in samples:
            print(f"Source:     {sample['source']}")
            print(f"Reference:  {sample['reference']}")
            print(f"Prediction: {sample['prediction']}\n", flush=True)
    return report
