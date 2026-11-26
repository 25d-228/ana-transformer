"""Train and reload the small model used in the example notebook."""

import json
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path

import torch
from tqdm.notebook import tqdm

from ..cli import _load_run, main
from ..data import default_data_dir
from ..models import Seq2SeqTransformer
from ..tasks import Task
from ..tokenization import Tokenizer


def configure_demo(device: str) -> Path:
    """Set the notebook's PyTorch options and find the project directory."""
    current = Path.cwd()
    root = next(
        (p for p in (current, *current.parents) if (p / "src/anatransformer").is_dir()),
        None,
    )
    if root is None:
        raise RuntimeError("Start Jupyter from the project root or notebooks folder.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Set DEVICE = 'cpu' and rerun this cell."
        )
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return root


def _print_training_log(log: str, root: Path, data_dir: Path) -> None:
    log = log.replace(str(data_dir), "[data cache]").replace(str(root), ".")
    for line in log.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            print(line)
            continue
        if event.get("phase") == "training":
            print(
                f"Update {event['step']}: loss {event['train_loss']:.2f}, "
                f"elapsed {event['seconds']:.2f} s"
            )
        elif event.get("phase") == "complete":
            print(
                f"Completed {event['training']['steps_run']} updates "
                f"in {event['compute_seconds']:.2f} s."
            )
        else:
            print(line)


def train_demo(
    task: str,
    model: str,
    *,
    device: str,
    seconds: int,
    data_dir: Path,
    root: Path,
) -> Path:
    """Run the CLI's short training recipe with an in-process progress bar."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = root / "runs" / "notebook" / task / model / stamp
    arguments = [
        "train",
        "--task",
        task,
        "--model",
        model,
        "--device",
        device,
        "--data-dir",
        str(data_dir),
        "--dry-run",
        "--seconds",
        str(seconds),
        "--out-dir",
        str(run_dir),
    ]
    log = StringIO()
    tqdm.monitor_interval = 0
    with tqdm(desc="Training", unit="update") as progress:

        def on_step(step: int, loss: float) -> None:
            progress.set_postfix(loss=f"{loss:.2f}", refresh=False)
            progress.update(step - progress.n)

        try:
            with redirect_stdout(log):
                main(arguments, on_step=on_step)
        finally:
            _print_training_log(log.getvalue(), root, data_dir)
    return run_dir


def load_demo(
    run_dir: Path, device: str
) -> tuple[Seq2SeqTransformer, Tokenizer, Task, dict]:
    """Load the demo checkpoint and its tokenizer for evaluation."""
    arguments = Namespace(run=run_dir, device=device, data_dir=default_data_dir())
    _, config, task, tokenizer, model, _ = _load_run(arguments)
    return model.eval(), tokenizer, task, config["context"]
