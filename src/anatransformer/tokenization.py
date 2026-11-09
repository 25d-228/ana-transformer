"""A joint source/target SentencePiece vocabulary trained on training text only."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import sentencepiece as spm

PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3


class Tokenizer:
    def __init__(self, model_path: str | Path) -> None:
        self.processor = spm.SentencePieceProcessor(model_file=str(model_path))
        ids = (
            self.processor.pad_id(),
            self.processor.bos_id(),
            self.processor.eos_id(),
            self.processor.unk_id(),
        )
        if ids != (PAD_ID, BOS_ID, EOS_ID, UNK_ID):
            raise ValueError(
                "Tokenizer special IDs must be pad=0, bos=1, eos=2, unk=3."
            )

    def __len__(self) -> int:
        return self.processor.get_piece_size()

    def encode(self, text: str, max_length: int) -> list[int]:
        """Wrap source tokens in the start and end symbols."""
        if max_length < 2:
            raise ValueError("Source length must allow both start and end symbols.")
        pieces = self.processor.encode(text, out_type=int)[: max_length - 2]
        return [BOS_ID, *pieces, EOS_ID]

    def encode_target(self, text: str, max_length: int) -> list[int]:
        """Labels end in EOS; the model supplies BOS when shifting them right."""
        if max_length < 1:
            raise ValueError("Target length must allow an end symbol.")
        pieces = self.processor.encode(text, out_type=int)[: max_length - 1]
        return [*pieces, EOS_ID]

    def decode(self, ids: list[int]) -> str:
        kept = [int(i) for i in ids if i not in (PAD_ID, BOS_ID, EOS_ID)]
        return self.processor.decode(kept)


def train_or_load(
    model_path: str | Path,
    sentences: Iterable[str],
    vocab_size: int,
    character_coverage: float = 0.9995,
    model_type: str = "bpe",
) -> Tokenizer:
    """Reuse a vocabulary, or train it once from the complete training split.

    Temporary text and generated tokenizer files stay alongside the external
    data cache. The published model is replaced only after training succeeds.
    """
    model_path = Path(model_path)
    if model_path.exists():
        return Tokenizer(model_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="tokenizer-", dir=model_path.parent) as folder:
        corpus_file = Path(folder) / "train.txt"
        prefix = Path(folder) / "tokenizer"
        with corpus_file.open("w", encoding="utf-8") as handle:
            for sentence in sentences:
                handle.write(sentence.replace("\n", " ") + "\n")
        spm.SentencePieceTrainer.train(
            input=str(corpus_file),
            model_prefix=str(prefix),
            model_type=model_type,
            vocab_size=vocab_size,
            character_coverage=character_coverage,
            hard_vocab_limit=False,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            unk_id=UNK_ID,
            pad_piece="<pad>",
            bos_piece="<bos>",
            eos_piece="<eos>",
            unk_piece="<unk>",
            minloglevel=1,
        )
        os.replace(prefix.with_suffix(".vocab"), model_path.with_suffix(".vocab"))
        os.replace(prefix.with_suffix(".model"), model_path)
    return Tokenizer(model_path)
