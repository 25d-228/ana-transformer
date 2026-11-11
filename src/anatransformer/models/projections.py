"""Dense projections and the two local permutation variants.

The local mixer predicts a soft blend of the eight forms. It does not enforce
positive, ordered quadruples; that constraint belongs to the ordered models.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

EQUIVALENT_FORMS = (
    (0, 1, 2, 3),
    (0, 2, 1, 3),
    (3, 2, 1, 0),
    (2, 0, 3, 1),
    (1, 0, 3, 2),
    (1, 3, 0, 2),
    (2, 3, 0, 1),
    (3, 1, 2, 0),
)


class RoleTransform(nn.Module, ABC):
    """Transform the shared projection into one attention role."""

    @abstractmethod
    def forward(self, z: Tensor, pad_mask: Tensor) -> Tensor: ...


class DiagonalRescale(RoleTransform):
    """A learned channel scale for each of Q, K, and V."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, z: Tensor, pad_mask: Tensor) -> Tensor:
        return z * self.scale


class LocalPermutationMixing(RoleTransform):
    """One token chooses a blend of eight forms for all its channel groups."""

    def __init__(
        self,
        d_model: int,
        *,
        magnitude: bool = True,
        gate_init: float = -2.0,
    ) -> None:
        super().__init__()
        if d_model % 4:
            raise ValueError("Local permutation mixing requires a width divisible by 4")
        self.router = nn.Linear(d_model, 8)
        if magnitude:
            self.magnitude = nn.Linear(d_model, 1)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.scale = nn.Parameter(torch.ones(d_model))
        self.register_buffer(
            "permutations",
            F.one_hot(torch.tensor(EQUIVALENT_FORMS), 4).float(),
            persistent=False,
        )
        self.reset_role_parameters()

    def reset_role_parameters(self) -> None:
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        if hasattr(self, "magnitude"):
            nn.init.zeros_(self.magnitude.weight)
            nn.init.constant_(self.magnitude.bias, math.log(math.expm1(1.0)))
        nn.init.ones_(self.scale)

    def forward(self, z: Tensor, pad_mask: Tensor) -> Tensor:
        weights = F.softmax(self.router(z), dim=-1)
        matrix = torch.einsum("bnc,cji->bnji", weights, self.permutations)
        magnitude = torch.ones_like(z[..., :1])
        if hasattr(self, "magnitude"):
            magnitude = F.softplus(self.magnitude(z).clamp(-5.0, 5.0))
        batch, length, width = z.shape
        chunks = z.view(batch, length, width // 4, 4)
        mixed = torch.einsum("blji,blgi->blgj", matrix, chunks)
        mixed = mixed * magnitude.view(batch, length, 1, 1)
        mixed = mixed.reshape(batch, length, width)
        gated = z + torch.sigmoid(self.gate) * (mixed - z)
        return gated * self.scale


RoleFactory = Callable[[int], RoleTransform]


class QKVProjection(nn.Module, ABC):
    """Produce Q/K/V jointly or separately for cached decoding."""

    @abstractmethod
    def query_only(self, query_input: Tensor, query_mask: Tensor) -> Tensor: ...

    @abstractmethod
    def key_value(self, kv_input: Tensor, kv_mask: Tensor) -> tuple[Tensor, Tensor]: ...

    @abstractmethod
    def forward(
        self,
        query_input: Tensor,
        kv_input: Tensor,
        query_mask: Tensor,
        kv_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]: ...


class SeparateQKV(QKVProjection):
    """Three independent projections. The usual arrangement."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

    def query_only(self, query_input: Tensor, query_mask: Tensor) -> Tensor:
        return self.query(query_input)

    def key_value(self, kv_input: Tensor, kv_mask: Tensor) -> tuple[Tensor, Tensor]:
        return self.key(kv_input), self.value(kv_input)

    def forward(
        self,
        query_input: Tensor,
        kv_input: Tensor,
        query_mask: Tensor,
        kv_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self.query(query_input), self.key(kv_input), self.value(kv_input)


class SharedQKV(QKVProjection):
    """One dense projection, followed by a small operator for each role."""

    def __init__(self, d_model: int, role_factory: RoleFactory) -> None:
        super().__init__()
        self.shared = nn.Linear(d_model, d_model)
        self.query_role = role_factory(d_model)
        self.key_role = role_factory(d_model)
        self.value_role = role_factory(d_model)

    def query_only(self, query_input: Tensor, query_mask: Tensor) -> Tensor:
        return self.query_role(self.shared(query_input), query_mask)

    def key_value(self, kv_input: Tensor, kv_mask: Tensor) -> tuple[Tensor, Tensor]:
        z = self.shared(kv_input)
        return self.key_role(z, kv_mask), self.value_role(z, kv_mask)

    def forward(
        self,
        query_input: Tensor,
        kv_input: Tensor,
        query_mask: Tensor,
        kv_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        z_query = self.shared(query_input)
        z_kv = z_query if kv_input is query_input else self.shared(kv_input)

        query = self.query_role(z_query, query_mask)
        key = self.key_role(z_kv, kv_mask)
        value = self.value_role(z_kv, kv_mask)
        return query, key, value


def _strides(d_model: int) -> tuple[int, ...]:
    if d_model < 4 or d_model & (d_model - 1):
        raise ValueError("Beneš requires a power-of-two width of at least four")
    ascending = tuple(1 << bit for bit in range(d_model.bit_length() - 1))
    return ascending + ascending[-2::-1]


class BinarySwapPermutation(nn.Module):
    """A static permutation learned through independent binary keep/swap switches.

    Beneš wiring covers every permutation with ``2 log2(d) - 1`` stages of ``d/2``
    switches. Each stage pairs channels whose indices differ in one bit.

    Both training and evaluation apply hard switches. Training supplies an approximate
    sigmoid gradient to each switch; it never applies a soft feature mixture forward.
    Evaluation composes the switches into one index vector and gathers the features.
    Neither path constructs a dense d-by-d matrix.
    """

    def __init__(
        self,
        d_model: int,
        logit_init: float = -0.25,
    ) -> None:
        super().__init__()
        self.strides = _strides(d_model)
        self.d_model = d_model
        self.logit_init = float(logit_init)
        self.logits = nn.Parameter(torch.empty(len(self.strides), d_model // 2))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Default identity, with deterministic jitter to separate mirrored stages."""
        # Unequal distances from zero discourage mirrored Beneš stages from crossing
        # their thresholds together and undoing each other's swaps. No RNG is consumed.
        with torch.no_grad():
            index = torch.arange(self.logits.numel(), device=self.logits.device)
            jitter = ((index * 37) % 101).to(dtype=self.logits.dtype) / 50.0 - 1.0
            values = self.logit_init + 0.2 * abs(self.logit_init) * jitter
            self.logits.copy_(values.reshape_as(self.logits))

    @torch.no_grad()
    def permutation_indices(self) -> Tensor:
        """Input channel taken by each output channel."""
        indices = torch.arange(self.d_model, device=self.logits.device)
        for stage, stride in enumerate(self.strides):
            pairs = indices.reshape(-1, 2, stride)
            swap = self.logits[stage].reshape(-1, 1, stride) >= 0
            indices = torch.where(swap, pairs.flip(-2), pairs).reshape(self.d_model)
        return indices

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.d_model:
            raise ValueError(
                f"expected {self.d_model} feature channels, got {z.shape[-1]}"
            )
        if not self.training:
            return z.index_select(-1, self.permutation_indices())

        original_shape = z.shape
        for stage, stride in enumerate(self.strides):
            pairs = z.reshape(*original_shape[:-1], -1, 2, stride)
            partners = pairs.flip(-2)
            logits = self.logits[stage].reshape(-1, 1, stride)
            hard = torch.where(logits >= 0, partners, pairs)
            soft = torch.sigmoid(logits).to(dtype=z.dtype)
            # Zero forward, sigmoid gradient backward. Detaching the feature difference
            # leaves the input gradient exactly that of the hard permutation.
            correction = (soft - soft.detach()) * (partners - pairs).detach()
            z = (hard + correction).reshape(original_shape)
        return z


class FullPermutationProjection(SharedQKV):
    """Static K/V Beneš permutations followed by local eight-form mixing."""

    def __init__(
        self,
        d_model: int,
        gate_init: float = -2.0,
        logit_init: float = -0.25,
    ) -> None:
        # Register role operators before the global switches, preserving the
        # initialized local model when every switch chooses to keep its pair.
        super().__init__(
            d_model,
            lambda width: LocalPermutationMixing(
                width,
                magnitude=False,
                gate_init=gate_init,
            ),
        )
        self.key_shuffle = BinarySwapPermutation(d_model, logit_init)
        self.value_shuffle = BinarySwapPermutation(d_model, logit_init)

    def reset_role_parameters(self) -> None:
        # Child roles are reset separately by the Transformer initializer.
        self.key_shuffle.reset_parameters()
        self.value_shuffle.reset_parameters()

    def key_value(self, kv_input: Tensor, kv_mask: Tensor) -> tuple[Tensor, Tensor]:
        z = self.shared(kv_input)
        return (
            self.key_role(self.key_shuffle(z), kv_mask),
            self.value_role(self.value_shuffle(z), kv_mask),
        )

    def forward(
        self,
        query_input: Tensor,
        kv_input: Tensor,
        query_mask: Tensor,
        kv_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        z_query = self.shared(query_input)
        z_kv = z_query if kv_input is query_input else self.shared(kv_input)
        return (
            self.query_role(z_query, query_mask),
            self.key_role(self.key_shuffle(z_kv), kv_mask),
            self.value_role(self.value_shuffle(z_kv), kv_mask),
        )
