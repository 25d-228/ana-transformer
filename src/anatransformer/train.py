"""FP32 training with token-weighted accumulation and restartable checkpoints."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Callable
from pathlib import Path

import torch

from anatransformer.data import collate
from anatransformer.evaluation import (
    evaluation_mode,
    random_state,
    restore_random_state,
)
from anatransformer.models import optimizer_parameter_groups


def write_json(path: Path, value: dict) -> None:
    """Keep the previous complete report until its replacement is ready."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def save_checkpoint(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_state(model) -> dict:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


class SentenceBatches:
    """Shuffle full sentence batches and save the exact position for resuming."""

    def __init__(self, examples, batch_size: int, seed: int):
        if len(examples) < batch_size:
            raise ValueError("Training data is smaller than the effective batch.")
        self.examples = examples
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.order = list(range(len(examples)))
        self.position = len(examples)

    def next(self):
        # Drop an incomplete epoch tail, as in the recorded sentence-batch recipe.
        if self.position + self.batch_size > len(self.order):
            self.rng.shuffle(self.order)
            self.position = 0
        indices = self.order[self.position : self.position + self.batch_size]
        self.position += self.batch_size
        return [self.examples[index] for index in indices]

    def state_dict(self) -> dict:
        return {
            "order": self.order,
            "position": self.position,
            "rng": self.rng.getstate(),
        }

    def load_state_dict(self, state: dict) -> None:
        if len(state["order"]) != len(self.examples):
            raise ValueError("The resumed training data has a different size.")
        self.order = state["order"]
        self.position = state["position"]
        self.rng.setstate(state["rng"])


def development_loss(model, examples, device, microbatch: int) -> float:
    """Average cross entropy by target tokens rather than sentence count."""
    total_loss = 0.0
    total_tokens = 0
    with evaluation_mode(model):
        for start in range(0, len(examples), microbatch):
            batch = collate(
                examples[start : start + microbatch],
                model.config.pad_id,
            ).to(device)
            tokens = int((batch.labels != -100).sum())
            loss, logits = model(batch.source_ids, batch.source_mask, batch.labels)
            total_loss += float(loss) * tokens
            total_tokens += tokens
            del loss, logits, batch
    return total_loss / max(total_tokens, 1)


def train(
    model,
    train_examples,
    dev_examples,
    config,
    device,
    out_dir: Path,
    *,
    context: dict,
    score_dev=None,
    resume: bool = False,
    time_budget: float | None = None,
    on_step: Callable[[int, float], None] | None = None,
) -> dict:
    """Train and restore the selected weights; retain a full resume checkpoint.

    ``time_budget`` is reserved for the dry run. Ordinary runs always complete
    their recipe's update count, even when a development score stops improving.
    ``on_step`` receives the completed update number and its training loss.
    """
    if not 0 < config.microbatch <= config.batch_size:
        raise ValueError("Microbatch must be between 1 and the effective batch.")
    if config.max_steps < 1 or config.eval_every < 1:
        raise ValueError("Training steps and evaluation interval must be positive.")
    if config.selection not in ("best_dev_bleu", "best_dev_loss", "final"):
        raise ValueError(f"Unknown checkpoint selection: {config.selection}")
    if config.selection == "best_dev_bleu" and (
        score_dev is None or config.dev_bleu_every < 1
    ):
        raise ValueError("BLEU selection requires a scorer and positive interval.")
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "checkpoint.pt"
    if checkpoint_path.exists() and not resume:
        raise FileExistsError(
            "Checkpoint already exists; use --resume or a new --out-dir."
        )
    if resume and not checkpoint_path.is_file():
        raise FileNotFoundError(f"No resume checkpoint at {checkpoint_path}")

    model.to(device).train()
    set_seed(config.seed)
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(model),
        lr=config.learning_rate,
        betas=config.adam_betas,
        eps=config.adam_eps,
        weight_decay=config.weight_decay,
    )
    sampler = SentenceBatches(train_examples, config.batch_size, config.seed)
    step = 0
    seconds_before = 0.0
    best_bleu = None
    best_loss = None
    best_step = None
    best_state = None
    history = []
    if resume:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved["context"] != context:
            raise ValueError(
                "Checkpoint configuration differs. Keep the task, model, recipe, "
                "seed and microbatch unchanged, or use a new --out-dir."
            )
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler.load_state_dict(saved["sampler"])
        restore_random_state(saved["rng"])
        step = saved["step"]
        seconds_before = saved["seconds"]
        best_bleu = saved["best_dev_bleu"]
        best_loss = saved["best_dev_loss"]
        best_step = saved["best_step"]
        best_state = saved["best_state_dict"]
        history = saved["history"]
        print(json.dumps({"phase": "resumed", "step": step}), flush=True)

    start_step = step
    started = time.monotonic()

    def checkpoint() -> None:
        save_checkpoint(
            checkpoint_path,
            {
                "context": context,
                "state_dict": cpu_state(model),
                "optimizer": optimizer.state_dict(),
                "sampler": sampler.state_dict(),
                "rng": random_state(),
                "step": step,
                "seconds": seconds_before + time.monotonic() - started,
                "best_dev_loss": best_loss,
                "best_dev_bleu": best_bleu,
                "best_step": best_step,
                "best_state_dict": best_state,
                "history": history,
            },
        )

    for step in range(start_step + 1, config.max_steps + 1):
        rate = config.learning_rate_at(step)
        for group in optimizer.param_groups:
            group["lr"] = rate * group.get("lr_scale", 1.0)
        examples = sampler.next()
        total_tokens = sum(len(target) for _, target in examples)
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        for start in range(0, len(examples), config.microbatch):
            batch = collate(
                examples[start : start + config.microbatch],
                model.config.pad_id,
            ).to(device)
            tokens = int((batch.labels != -100).sum())
            loss, logits = model(batch.source_ids, batch.source_mask, batch.labels)
            fraction = tokens / total_tokens
            (loss * fraction).backward()
            train_loss += float(loss.detach()) * fraction
            del loss, logits, batch
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.max_grad_norm,
            )
        )
        if not math.isfinite(train_loss + grad_norm):
            raise FloatingPointError(f"Non-finite loss or gradient at step {step}.")
        optimizer.step()
        if on_step is not None:
            on_step(step, train_loss)

        elapsed = time.monotonic() - started
        timed_out = time_budget is not None and elapsed >= time_budget
        if step == 1 or step % 100 == 0 or timed_out:
            speed = (step - start_step) / max(elapsed, 1e-9)
            progress = {
                "phase": "training",
                "step": step,
                "max_steps": config.max_steps,
                "train_loss": train_loss,
                "gradient_norm": grad_norm,
                "learning_rate": rate,
                "seconds": seconds_before + elapsed,
                "steps_per_second": speed,
                "remaining_seconds": (config.max_steps - step) / max(speed, 1e-9),
                "best_dev_bleu": best_bleu,
                "best_step": best_step,
            }
            write_json(out_dir / "progress.json", progress)
            print(json.dumps(progress, allow_nan=False), flush=True)

        if time_budget is None and (
            step % config.eval_every == 0 or step == config.max_steps
        ):
            current_loss = development_loss(
                model,
                dev_examples,
                device,
                config.microbatch,
            )
            improved_loss = best_loss is None or current_loss < best_loss
            if improved_loss:
                best_loss = current_loss
                if config.selection == "best_dev_loss":
                    best_state, best_step = cpu_state(model), step
            row = {"step": step, "dev_loss": current_loss}
            if config.selection == "best_dev_bleu" and (
                step % config.dev_bleu_every == 0 or step == config.max_steps
            ):
                write_json(
                    out_dir / "progress.json",
                    {
                        "phase": "development_decoding",
                        "step": step,
                        "max_steps": config.max_steps,
                    },
                )
                with evaluation_mode(model):
                    bleu = float(score_dev())
                row["dev_bleu"] = bleu
                if best_bleu is None or bleu > best_bleu:
                    best_bleu, best_step = bleu, step
                    best_state = cpu_state(model)
            history.append(row)
            checkpoint()
            write_json(out_dir / "history.json", {"evaluations": history})
            print(json.dumps({"phase": "evaluation", **row}), flush=True)
        if timed_out:
            break

    # Save current training state before loading the chosen inference weights.
    checkpoint()
    if config.selection != "final":
        if best_state is None:
            raise RuntimeError("No development checkpoint was selected.")
        model.load_state_dict(best_state)
        scored_step = best_step
    else:
        scored_step = step
    save_checkpoint(
        out_dir / "weights.pt",
        {
            "context": context,
            "state_dict": cpu_state(model),
            "step": scored_step,
        },
    )
    summary = {
        "steps_run": step,
        "scored_step": scored_step,
        "best_step": best_step,
        "best_dev_loss": best_loss,
        "best_dev_bleu": best_bleu,
        "selection": config.selection,
        "seconds": seconds_before + time.monotonic() - started,
    }
    write_json(out_dir / "training.json", summary)
    return summary
