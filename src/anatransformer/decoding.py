"""Greedy and length-normalized beam decoding with attention caches."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from anatransformer.models.transformer import Seq2SeqTransformer


@torch.no_grad()
def greedy_decode(
    model: Seq2SeqTransformer,
    source_ids: Tensor,
    source_mask: Tensor,
    max_length: int,
) -> Tensor:
    """Generate IDs without BOS, padding each sentence after its EOS."""
    model.eval()
    config = model.config
    batch = source_ids.size(0)
    device = source_ids.device

    memory = model.encode(source_ids, source_mask)
    cache = model.new_cache()

    token = torch.full((batch, 1), config.bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    produced: list[Tensor] = []

    limit = min(max_length, config.max_positions - 1)
    for position in range(limit):
        scores = model.decode_step(token, memory, source_mask, cache, position)
        chosen = scores.argmax(dim=-1)

        # Completed sentences emit only padding while other rows finish.
        chosen = chosen.masked_fill(finished, config.pad_id)
        produced.append(chosen)

        finished |= chosen == config.eos_id
        if bool(finished.all()):
            break
        token = chosen.unsqueeze(1)

    return torch.stack(produced, dim=1)


@torch.no_grad()
def beam_decode(
    model: Seq2SeqTransformer,
    source_ids: Tensor,
    source_mask: Tensor,
    max_length: int,
    beam_size: int = 5,
    length_penalty: float = 1.0,
) -> Tensor:
    """Return the best beam per sentence using a length-normalized score.

    A sentence's beams occupy adjacent rows. Cache entries follow surviving
    beams at each step so their keys and values retain the correct history.
    Final scores divide accumulated log probability by hypothesis length.
    """
    if beam_size <= 1:
        return greedy_decode(model, source_ids, source_mask, max_length)

    model.eval()
    config = model.config
    device = source_ids.device
    rows, width = source_ids.size(0), beam_size
    vocab = config.vocab_size

    memory = model.encode(source_ids, source_mask)
    length, dim = memory.size(1), memory.size(2)
    memory = (
        memory.unsqueeze(1)
        .expand(rows, width, length, dim)
        .reshape(rows * width, length, dim)
    )
    mask = (
        source_mask.unsqueeze(1)
        .expand(rows, width, length)
        .reshape(rows * width, length)
    )

    cache = model.new_cache()
    token = torch.full(
        (rows * width, 1), config.bos_id, dtype=torch.long, device=device
    )

    # Start with one live beam; identical live beams would duplicate top tokens.
    scores = torch.full((rows, width), float("-inf"), device=device)
    scores[:, 0] = 0.0
    scores = scores.view(rows * width)

    finished = torch.zeros(rows * width, dtype=torch.bool, device=device)
    sequences = torch.zeros(rows * width, 0, dtype=torch.long, device=device)
    offset = torch.arange(rows, device=device).unsqueeze(1) * width

    limit = min(max_length, config.max_positions - 1)
    for position in range(limit):
        logits = model.decode_step(token, memory, mask, cache, position)
        log_probs = F.log_softmax(logits.float(), dim=-1)

        # Keep finished beams eligible with a free padding continuation.
        log_probs = log_probs.masked_fill(finished.unsqueeze(1), float("-inf"))
        log_probs[finished, config.pad_id] = 0.0

        total = (scores.unsqueeze(1) + log_probs).view(rows, width * vocab)
        best, index = total.topk(width, dim=-1)

        source_beam = (offset + index // vocab).view(-1)
        next_token = (index % vocab).view(-1)

        sequences = torch.cat([sequences[source_beam], next_token.unsqueeze(1)], dim=1)
        finished = finished[source_beam] | (next_token == config.eos_id)
        scores = best.view(-1)

        # Reorder cached keys and values to follow each surviving beam.
        for self_cache, cross_cache in cache:
            for held in (self_cache, cross_cache):
                if held.key is not None:
                    held.key = held.key[source_beam]
                    held.value = held.value[source_beam]

        if bool(finished.all()):
            break
        token = next_token.unsqueeze(1)

    counts = (sequences != config.pad_id).sum(dim=1).clamp(min=1).to(scores.dtype)
    normalised = (scores / counts**length_penalty).view(rows, width)
    winner = (offset.squeeze(1) + normalised.argmax(dim=-1)).view(-1)
    return sequences[winner]


@torch.no_grad()
def greedy_decode_uncached(
    model: Seq2SeqTransformer,
    source_ids: Tensor,
    source_mask: Tensor,
    max_length: int,
) -> Tensor:
    """The same thing, rerunning the whole prefix each step. Kept to check the cache."""
    model.eval()
    config = model.config
    batch = source_ids.size(0)
    device = source_ids.device

    memory = model.encode(source_ids, source_mask)
    generated = torch.full((batch, 1), config.bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)

    limit = min(max_length, config.max_positions - 1)
    for _ in range(limit):
        target_mask = torch.ones_like(generated)
        hidden = model.decode(generated, memory, source_mask, target_mask)
        scores = model.embedding.project(hidden[:, -1])

        chosen = scores.argmax(dim=-1).masked_fill(finished, config.pad_id)
        generated = torch.cat([generated, chosen.unsqueeze(1)], dim=1)

        finished |= chosen == config.eos_id
        if bool(finished.all()):
            break

    return generated[:, 1:]
