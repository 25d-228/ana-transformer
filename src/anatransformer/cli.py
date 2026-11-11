"""Command-line entry points for data preparation, training, and prediction."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import torch

from anatransformer.config import ModelConfig
from anatransformer.data import (
    TASK_NAMES,
    default_data_dir,
    encode_examples,
    get_task,
    prepare_task,
)
from anatransformer.evaluation import evaluate_split, score_examples, translate_texts
from anatransformer.models import (
    MODEL_LABELS,
    MODEL_NAMES,
    build_model,
    count_parameters,
)
from anatransformer.recipes import training_config
from anatransformer.tokenization import Tokenizer
from anatransformer.train import train, write_json


def _device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose --device cuda, cuda:INDEX, or cpu.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Install CUDA-enabled PyTorch and check the "
                "GPU driver, or pass --device cpu explicitly."
            )
        index = device.index if device.index is not None else 0
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} does not exist.")
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)
    return device


def _tokenizer(task, data_dir: Path, run: Path | None = None):
    path = task.tokenizer_path(data_dir)
    if run is not None and (run / "tokenizer.model").is_file():
        path = run / "tokenizer.model"
    if not path.is_file():
        raise FileNotFoundError(
            f"Tokenizer missing at {path}. Run "
            f"`python -m anatransformer prepare --task {task.name}` first "
            "(add the same --data-dir if using a custom directory)."
        )
    return Tokenizer(path)


def _software() -> dict:
    versions = {"python": platform.python_version()}
    for name in ("torch", "sentencepiece", "sacrebleu"):
        versions[name] = importlib.metadata.version(name)
    return versions


def _normalise(value: dict) -> dict:
    """Configuration equality must survive JSON's tuple-to-list conversion."""
    return json.loads(json.dumps(value))


def _train(args, *, on_step: Callable[[int, float], None] | None = None) -> None:
    device = _device(args.device)
    task = get_task(args.task)
    tokenizer = _tokenizer(task, args.data_dir)
    config = training_config(task, args.model)
    overrides = {}
    for option, field in (
        (args.microbatch, "microbatch"),
        (args.steps, "max_steps"),
        (args.seed, "seed"),
    ):
        if option is not None:
            overrides[field] = option
    config = config.with_overrides(**overrides)
    if args.seconds <= 0:
        raise ValueError("--seconds must be positive.")
    if args.dry_run:
        if args.resume:
            raise ValueError("Dry runs are fresh checks; use a new output directory.")
        config = config.with_overrides(
            batch_size=4,
            microbatch=min(config.microbatch, 4),
            max_steps=args.steps if args.steps is not None else 1000,
            selection="final",
            decode_batch_size=3,
            beam_size=1,
        )

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = Path("runs") / task.name / args.model
        if args.dry_run:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            out_dir = Path("runs/dry-run") / task.name / args.model / stamp
    out_dir = out_dir.resolve()
    shape = task.model_config(len(tokenizer))
    context = _normalise(
        {
            "task": task.name,
            "model": args.model,
            "shape": asdict(shape),
            "training": asdict(config),
            "dry_run": args.dry_run,
        }
    )
    config_path = out_dir / "configuration.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if any(previous["context"].get(key) != value for key, value in context.items()):
            raise ValueError(
                "Output directory has a different configuration. "
                "Choose a new --out-dir."
            )
        if not args.resume:
            raise FileExistsError(
                "Output directory already contains a run; use --resume "
                "or choose a new --out-dir."
            )
    elif args.resume:
        raise FileNotFoundError(f"No saved configuration at {config_path}")
    saved_tokenizer = out_dir / "tokenizer.model"
    tokenizer_path = task.tokenizer_path(args.data_dir)
    if args.resume:
        if not saved_tokenizer.is_file():
            raise FileNotFoundError(f"Run tokenizer missing at {saved_tokenizer}")
        if saved_tokenizer.read_bytes() != tokenizer_path.read_bytes():
            raise ValueError(
                "The prepared tokenizer differs from this run's saved tokenizer. "
                "Resume with the original tokenizer, or choose a new --out-dir."
            )

    # Data preparation is separate. The dry-run timer starts once files are ready.
    started = time.monotonic()
    train_raw = task.load_split(
        "train",
        args.data_dir,
        limit=256 if args.dry_run else None,
    )
    dev_raw = task.load_split(
        "dev",
        args.data_dir,
        limit=3 if args.dry_run else None,
    )
    train_encoded = encode_examples(train_raw, tokenizer, task)
    dev_encoded = encode_examples(dev_raw, tokenizer, task)
    context["training_examples"] = len(train_encoded)
    context["development_examples"] = len(dev_encoded)
    if config_path.exists():
        previous_context = json.loads(config_path.read_text(encoding="utf-8"))[
            "context"
        ]
        if previous_context != context:
            raise ValueError("The loaded data sizes differ from this saved run.")

    model = build_model(args.model, shape, seed=config.seed).to(device)
    parameters = count_parameters(model)
    preparation_path = args.data_dir / task.name / "preparation.json"
    preparation = (
        json.loads(preparation_path.read_text(encoding="utf-8"))
        if preparation_path.is_file()
        else None
    )
    write_json(
        config_path,
        {
            "context": context,
            "model_label": MODEL_LABELS[args.model],
            "parameters": parameters,
            "runtime": {
                "device": str(device),
                "gpu": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None,
                "software": _software(),
                "data_preparation": preparation,
                "precision": "float32",
                "tf32": False,
            },
        },
    )
    if not saved_tokenizer.exists():
        shutil.copyfile(tokenizer_path, saved_tokenizer)
    if preparation_path.is_file() and not (out_dir / "preparation.json").exists():
        shutil.copyfile(preparation_path, out_dir / "preparation.json")
    print(
        json.dumps(
            {
                "phase": "ready",
                "task": task.name,
                "model": args.model,
                "parameters": parameters,
                "device": str(device),
                "effective_batch": config.batch_size,
                "microbatch": config.microbatch,
                "output": str(out_dir),
                "dry_run": args.dry_run,
            }
        ),
        flush=True,
    )

    def score_dev() -> float:
        score, _, _ = score_examples(
            model,
            dev_raw,
            tokenizer,
            task,
            device,
            batch_size=config.decode_batch_size,
            beam_size=config.beam_size,
        )
        return score

    budget = None
    if args.dry_run:
        # Leave time for saving, reloading and actual autoregressive generation.
        budget = max(0.0, args.seconds * 0.65 - (time.monotonic() - started))
    summary = train(
        model,
        train_encoded,
        dev_encoded,
        config,
        device,
        out_dir,
        context=context,
        score_dev=score_dev,
        resume=args.resume,
        time_budget=budget,
        on_step=on_step,
    )
    if args.dry_run:
        # A generation after reload exercises the checkpoint used by translate.
        saved = torch.load(
            out_dir / "weights.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(saved["state_dict"])
        report = evaluate_split(
            model,
            dev_raw,
            tokenizer,
            task,
            device,
            out_dir,
            "dry-run",
            batch_size=3,
            beam_size=1,
            resamples=0,
            max_length=min(task.max_decode_length, 24),
            dry_run=True,
        )
        reports = {"dry-run": report}
    else:
        splits = ("gen",) if task.name == "cogs" else ("dev", "test")
        reports = {}
        for split in splits:
            print(json.dumps({"phase": "decoding", "split": split}), flush=True)
            examples = (
                dev_raw if split == "dev" else task.load_split(split, args.data_dir)
            )
            reports[split] = evaluate_split(
                model,
                examples,
                tokenizer,
                task,
                device,
                out_dir,
                split,
                batch_size=config.decode_batch_size,
                beam_size=config.beam_size,
            )
    result = {
        "task": task.name,
        "model": args.model,
        "parameters": parameters,
        "dry_run": args.dry_run,
        "training": summary,
        "results": reports,
        "compute_seconds": time.monotonic() - started,
    }
    write_json(out_dir / "results.json", result)
    write_json(
        out_dir / "progress.json",
        {
            "phase": "complete",
            "steps": summary["steps_run"],
            "compute_seconds": result["compute_seconds"],
        },
    )
    print(json.dumps({"phase": "complete", **result}, allow_nan=False), flush=True)


def _load_run(args):
    device = _device(args.device)
    run = args.run.resolve()
    config = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
    context = config["context"]
    task = get_task(context["task"])
    tokenizer = _tokenizer(task, args.data_dir, run=run)
    shape = ModelConfig(**context["shape"])
    if len(tokenizer) != shape.vocab_size:
        raise ValueError("Tokenizer vocabulary size does not match the saved model.")
    model = build_model(context["model"], shape, seed=context["training"]["seed"])
    saved = torch.load(run / "weights.pt", map_location="cpu", weights_only=True)
    if saved["context"] != context:
        raise ValueError("Selected weights belong to a different run configuration.")
    model.load_state_dict(saved["state_dict"])
    model.to(device)
    return run, config, task, tokenizer, model, device


def _evaluate(args) -> None:
    run, config, task, tokenizer, model, device = _load_run(args)
    split = args.split or ("gen" if task.name == "cogs" else "test")
    examples = task.load_split(split, args.data_dir, limit=args.limit)
    recipe = config["context"]["training"]
    out_dir = run
    if args.limit is not None:
        # A quick subset check must not replace full-split prediction files.
        out_dir = run / "evaluation" / f"{split}-first-{args.limit}"
    report = evaluate_split(
        model,
        examples,
        tokenizer,
        task,
        device,
        out_dir,
        split,
        batch_size=args.batch_size or recipe["decode_batch_size"],
        beam_size=recipe["beam_size"],
        resamples=args.resamples,
        dry_run=config["context"]["dry_run"],
    )
    report["output"] = str(out_dir)
    report["example_limit"] = args.limit
    write_json(out_dir / f"{split}.json", report)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def _translate(args) -> None:
    _, config, task, tokenizer, model, device = _load_run(args)
    texts = (
        args.text if args.text else [line.strip() for line in sys.stdin if line.strip()]
    )
    if not texts:
        raise ValueError("Provide --text TEXT or pipe one source sentence per line.")
    recipe = config["context"]["training"]
    predictions = translate_texts(
        model,
        texts,
        tokenizer,
        task,
        device,
        batch_size=recipe["decode_batch_size"],
        beam_size=recipe["beam_size"],
    )
    for prediction in predictions:
        print(prediction, flush=True)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="Compact Transformer models with ordered analogy."
    )
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Download data and prepare its production tokenizer."
    )
    prepare.add_argument("--task", choices=(*TASK_NAMES, "all"), required=True)
    prepare.add_argument("--data-dir", type=Path, default=default_data_dir())

    training = commands.add_parser(
        "train", help="Train with the recorded task/model recipe."
    )
    training.add_argument("--task", choices=TASK_NAMES, required=True)
    training.add_argument("--model", choices=MODEL_NAMES, required=True)
    training.add_argument("--out-dir", type=Path)
    training.add_argument(
        "--resume",
        action="store_true",
        help="Resume the complete saved optimizer and random state.",
    )
    training.add_argument("--microbatch", type=int)
    training.add_argument(
        "--steps", type=int, help="Override the recipe's update count."
    )
    training.add_argument("--seed", type=int)
    training.add_argument(
        "--dry-run",
        action="store_true",
        help="Train briefly, reload, and show generated examples.",
    )
    training.add_argument(
        "--seconds",
        type=float,
        default=60.0,
        help="Approximate dry-run compute budget after data preparation.",
    )

    evaluate = commands.add_parser(
        "evaluate",
        help=(
            "Generate predictions with saved weights. "
            "Calculate a bootstrap confidence interval."
        ),
    )
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--split", choices=("dev", "test", "gen"))
    evaluate.add_argument("--limit", type=int, help="Decode only the first N examples.")
    evaluate.add_argument("--batch-size", type=int)
    evaluate.add_argument("--resamples", type=int, default=1000)

    translate = commands.add_parser(
        "translate", help="Translate --text or lines from standard input."
    )
    translate.add_argument("--run", type=Path, required=True)
    translate.add_argument(
        "--text", action="append", help="A source sentence; may be repeated."
    )
    for command in (training, evaluate, translate):
        command.add_argument("--data-dir", type=Path, default=default_data_dir())
        command.add_argument(
            "--device",
            default="cuda",
            help="cuda (default), cuda:INDEX, or cpu; no automatic fallback.",
        )
        command.add_argument(
            "--threads", type=int, default=2, help="PyTorch CPU threads."
        )
    results = commands.add_parser(
        "results", help="Show the recorded results supplied with the project."
    )
    results.add_argument("--json", action="store_true", dest="as_json")
    return root


def main(argv=None, *, on_step: Callable[[int, float], None] | None = None) -> None:
    """Run a command, with an optional training progress callback for notebooks."""
    root = parser()
    args = root.parse_args(argv)
    try:
        if hasattr(args, "threads"):
            if args.threads < 1:
                raise ValueError("--threads must be positive.")
            torch.set_num_threads(args.threads)
        if args.command == "prepare":
            names = TASK_NAMES if args.task == "all" else (args.task,)
            for name in names:
                print(
                    json.dumps(prepare_task(name, args.data_dir), indent=2), flush=True
                )
        elif args.command == "train":
            _train(args, on_step=on_step)
        elif args.command == "evaluate":
            _evaluate(args)
        elif args.command == "translate":
            _translate(args)
        elif args.command == "results":
            name = "results.json" if args.as_json else "results.md"
            print(files("anatransformer").joinpath(name).read_text(encoding="utf-8"))
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        root.exit(1, f"Error: {error}\n")
