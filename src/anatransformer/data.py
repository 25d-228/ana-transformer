"""Download pinned public corpora and turn aligned text into padded batches."""

from __future__ import annotations

import csv
import gzip
import json
import os
import shutil
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

import torch
from torch import Tensor

from .tasks import TASK_NAMES as TASK_NAMES
from .tasks import Task
from .tasks import get_task as get_task
from .tokenization import Tokenizer, train_or_load

MULTI30K_REVISION = "a3d2e0d26b56f3846f66a952536ffed4e401d05a"
MULTI30K_DE_REVISION = "4589883f3d09d4ef6361784e03f0ead219836469"
IWSLT14_REVISION = "02a681075b9cfc28bbe36f2c81f086b8d5d4dae6"
COGS_REVISION = "165a7b669eade971fa47bf568a2e51925360fed8"


@dataclass(frozen=True)
class Example:
    source: str
    target: str


@dataclass
class Batch:
    source_ids: Tensor
    source_mask: Tensor
    labels: Tensor

    def to(self, device: torch.device | str) -> Batch:
        return Batch(
            self.source_ids.to(device),
            self.source_mask.to(device),
            self.labels.to(device),
        )

    def __len__(self) -> int:
        return self.source_ids.size(0)


def default_data_dir() -> Path:
    override = os.environ.get("ANATRANSFORMER_DATA")
    return (
        Path(override).expanduser()
        if override
        else (Path.home() / ".cache" / "ana-transformer" / "data")
    )


def collate(
    examples: list[tuple[list[int], list[int]]],
    pad_id: int = 0,
    ignore_index: int = -100,
) -> Batch:
    """Right-pad sources and labels; padded labels do not contribute to loss."""
    if not examples:
        raise ValueError("Cannot collate an empty batch.")
    source_len = max(len(source) for source, _ in examples)
    target_len = max(len(target) for _, target in examples)
    source_ids = torch.full((len(examples), source_len), pad_id, dtype=torch.long)
    source_mask = torch.zeros_like(source_ids)
    labels = torch.full((len(examples), target_len), ignore_index, dtype=torch.long)
    for row, (source, target) in enumerate(examples):
        source_ids[row, : len(source)] = torch.tensor(source, dtype=torch.long)
        source_mask[row, : len(source)] = 1
        labels[row, : len(target)] = torch.tensor(target, dtype=torch.long)
    return Batch(source_ids, source_mask, labels)


def encode_examples(
    examples: list[Example], tokenizer: Tokenizer, task: Task
) -> list[tuple[list[int], list[int]]]:
    return [
        (
            tokenizer.encode(example.source, task.max_source_length),
            tokenizer.encode_target(example.target, task.max_target_length),
        )
        for example in examples
    ]


def read_examples(
    task: Task, split: str, data_dir: Path, limit: int | None = None
) -> list[Example]:
    """Read only the requested rows when a dry run supplies a limit."""
    if limit is not None and limit < 0:
        raise ValueError("Example limit must be non-negative.")
    folder = data_dir / task.name
    if not folder.exists():
        raise FileNotFoundError(
            f"Missing data at {folder}. Run "
            f"`ana-transformer prepare --task {task.name}`."
        )
    if limit == 0:
        return []
    examples = []
    if task.name == "cogs":
        with (folder / f"{split}.tsv").open(encoding="utf-8") as handle:
            rows = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            for row in rows:
                if len(row) >= 2:
                    examples.append(Example(row[0], row[1]))
                    if limit is not None and len(examples) >= limit:
                        break
    else:
        source_path = folder / f"{split}.{task.source_language}"
        target_path = folder / f"{split}.{task.target_language}"
        with (
            source_path.open(encoding="utf-8") as sources,
            target_path.open(encoding="utf-8") as targets,
        ):
            for source, target in zip(sources, targets, strict=True):
                source, target = source.strip(), target.strip()
                if source and target and "__NULL__" not in (source, target):
                    examples.append(Example(source, target))
                    if limit is not None and len(examples) >= limit:
                        break
    return examples


def _download(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "ana-transformer/0.1"})
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            with urlopen(request, timeout=90) as response:
                shutil.copyfileobj(response, handle)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_lines(path: Path, lines: list[str]) -> None:
    if not path.exists():
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as handle:
                temporary = Path(handle.name)
                handle.write("\n".join(lines) + "\n")
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _prepare_multi30k(task: Task, folder: Path) -> list[str]:
    urls = []
    if task.target_language == "de":
        base = (
            "https://huggingface.co/datasets/bentrevett/multi30k/resolve/"
            f"{MULTI30K_DE_REVISION}"
        )
        for split, upstream in (("train", "train"), ("dev", "val"), ("test", "test")):
            url = f"{base}/{upstream}.jsonl"
            urls.append(url)
            raw = folder / "downloads" / f"{upstream}.jsonl"
            _download(url, raw)
            sources, targets = [], []
            with raw.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    source = row["en"].replace("\n", " ").strip()
                    target = row["de"].replace("\n", " ").strip()
                    if source and target:
                        sources.append(source)
                        targets.append(target)
            _write_lines(folder / f"{split}.en", sources)
            _write_lines(folder / f"{split}.de", targets)
    else:
        base = (
            "https://raw.githubusercontent.com/multi30k/dataset/"
            f"{MULTI30K_REVISION}/data/task1/raw"
        )
        split_names = (("train", "train"), ("dev", "val"), ("test", "test_2016_flickr"))
        for split, upstream in split_names:
            for language in (task.source_language, task.target_language):
                url = f"{base}/{upstream}.{language}.gz"
                urls.append(url)
                raw = folder / "downloads" / f"{upstream}.{language}.gz"
                _download(url, raw)
                with gzip.open(raw, "rt", encoding="utf-8") as handle:
                    lines = [line.rstrip("\r\n") for line in handle]
                _write_lines(folder / f"{split}.{language}", lines)
    return urls


def _prepare_iwslt(folder: Path) -> list[str]:
    url = (
        "https://huggingface.co/datasets/bbaaaa/iwslt14-de-en/resolve/"
        f"{IWSLT14_REVISION}/data/de-en.zip"
    )
    raw = folder / "downloads" / "de-en.zip"
    _download(url, raw)
    with ZipFile(raw) as archive:
        for split, upstream in (("train", "train"), ("dev", "valid"), ("test", "test")):
            sources = archive.read(f"de-en/{upstream}.de").decode("utf-8").splitlines()
            targets = archive.read(f"de-en/{upstream}.en").decode("utf-8").splitlines()
            pairs = [
                (source.strip(), target.strip())
                for source, target in zip(sources, targets, strict=True)
                if source.strip() and target.strip()
            ]
            _write_lines(folder / f"{split}.de", [source for source, _ in pairs])
            _write_lines(folder / f"{split}.en", [target for _, target in pairs])
    return [url]


def _prepare_cogs(task: Task, folder: Path) -> list[str]:
    base = f"https://raw.githubusercontent.com/najoungkim/COGS/{COGS_REVISION}/data"
    urls = []
    for split in task.splits:
        url = f"{base}/{split}.tsv"
        urls.append(url)
        _download(url, folder / f"{split}.tsv")
    return urls


def prepare_task(task_name: str, data_dir: str | Path | None = None) -> dict:
    """Prepare all splits and the full vocabulary, including before a dry run.

    Public source revisions are pinned below. Tokenizer fitting uses training
    text only, in source-then-target order; evaluation text never enters it.
    """
    task = get_task(task_name)
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    folder = data_dir / task.name
    folder.mkdir(parents=True, exist_ok=True)
    if task.name.startswith("multi30k_"):
        urls = _prepare_multi30k(task, folder)
        expected = {"train": 29000, "dev": 1014, "test": 1000}
    elif task.name == "iwslt14_de_en":
        urls = _prepare_iwslt(folder)
        expected = {"train": 160239, "dev": 7283, "test": 6750}
    else:
        urls = _prepare_cogs(task, folder)
        expected = {"train": 24155, "dev": 3000, "test": 3000, "gen": 21000}

    counts = {}
    train = []
    for split, expected_count in expected.items():
        examples = task.load_split(split, data_dir)
        counts[split] = len(examples)
        if len(examples) != expected_count:
            raise ValueError(
                f"{task.name}/{split}: expected {expected_count} examples, "
                f"found {len(examples)} in {folder}."
            )
        if split == "train":
            train = examples
    sentences = chain(
        (example.source for example in train),
        (example.target for example in train),
    )
    tokenizer = train_or_load(
        task.tokenizer_path(data_dir),
        sentences,
        task.vocab_size,
        task.character_coverage,
        task.tokenizer_type,
    )
    metadata = {
        "task": task.name,
        "source_urls": urls,
        "split_examples": counts,
        "tokenizer": {
            "type": task.tokenizer_type,
            "requested_vocabulary": task.vocab_size,
            "actual_vocabulary": len(tokenizer),
            "character_coverage": task.character_coverage,
            "training_split": "train",
            "sentencepiece_version": "0.2.0",
        },
    }
    _write_lines(
        folder / "preparation.json",
        json.dumps(metadata, indent=2, ensure_ascii=False).splitlines(),
    )
    return metadata
