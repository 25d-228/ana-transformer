"""Positive, ordered numerical analogy inside attention projections.

The preservation statement is local: an accepted quadraple receives one of
the eight equivalent forms and a common positive scale. Grouping, signed
combination, low-rank branches, and attention are outside that statement.
No power is estimated or learned by these permutation models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .projections import EQUIVALENT_FORMS, QKVProjection, SharedQKV

POSITIVE_EPSILON = 1e-6
ROLE_NAMES = ("query", "key", "value")


class DiagnosticModule(nn.Module):
    """Optional counters; disabled during ordinary training."""

    diagnostic_names: tuple[str, ...] = ()

    def __init__(self) -> None:
        super().__init__()
        self.diagnostics_enabled = False
        self.register_buffer(
            "diagnostic_counts",
            torch.zeros(len(self.diagnostic_names), dtype=torch.float64),
            persistent=False,
        )

    def _record(self, *values: Tensor) -> None:
        if self.diagnostics_enabled:
            with torch.no_grad():
                self.diagnostic_counts.add_(torch.stack(values).to(torch.float64))


class DynamicBenes(DiagnosticModule):
    """Input-dependent hard swaps with sigmoid straight-through gradients.

    A Beneš network can represent any channel permutation. Each token chooses
    its switches from its own values. The inverse restores channel positions
    after the protected local operation.
    """

    diagnostic_names = ("global_switches", "global_swaps")

    def __init__(self, d_model: int) -> None:
        super().__init__()
        if d_model < 4 or d_model & (d_model - 1):
            raise ValueError("Beneš requires a power-of-two feature width")
        strides = tuple(1 << bit for bit in range(d_model.bit_length() - 1))
        self.strides = strides + strides[-2::-1]
        index = torch.arange(len(self.strides) * (d_model // 2))
        jitter = ((index * 37) % 101).float() / 50.0 - 1.0
        self.bias = nn.Parameter(
            (0.02 * jitter).reshape(len(self.strides), d_model // 2)
        )
        self.context = nn.Parameter(
            torch.tensor([0.05, -0.05]).repeat(len(self.strides), 1)
        )

    def forward(self, values: Tensor, pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        shape = values.shape  # (batch, source tokens, channels)
        positions = torch.arange(shape[-1], device=values.device).expand(shape)
        indices = positions
        real = pad_mask.bool()[..., None, None]
        for stage, stride in enumerate(self.strides):
            pairs = values.reshape(*shape[:-1], -1, 2, stride)
            left, right = pairs.unbind(dim=-2)
            rms = (0.5 * (left.square() + right.square()) + 1e-6).sqrt()
            logits = (
                self.bias[stage].reshape(-1, stride)
                + (self.context[stage, 0] * left + self.context[stage, 1] * right) / rms
            )
            swaps = logits >= 0
            flipped = pairs.flip(-2)
            hard = torch.where(swaps.unsqueeze(-2), flipped, pairs)
            if self.training and torch.is_grad_enabled():
                probability = logits.sigmoid().unsqueeze(-2)
                hard = (
                    hard
                    + (probability - probability.detach()) * (flipped - pairs).detach()
                )
            values = hard.reshape(shape)
            paired_indices = indices.reshape(pairs.shape)
            indices = torch.where(
                swaps.unsqueeze(-2), paired_indices.flip(-2), paired_indices
            ).reshape(shape)
            if self.diagnostics_enabled:
                self._record(real.expand_as(swaps).sum(), (swaps & real).sum())
        inverse = torch.empty_like(indices).scatter_(-1, indices, positions)
        return values, inverse


def valid_canonical_quadraples(values: Tensor) -> Tensor:
    """Require 0 < a < b <= c < d, including finiteness and the middle tie."""
    a, b, c, d = values.unbind(dim=-1)
    return torch.isfinite(values).all(dim=-1) & (a > 0) & (a < b) & (b <= c) & (c < d)


@dataclass
class CanonicalInput:
    positive: Tensor
    negative: Tensor
    inverse_local: Tensor
    inverse_global: Tensor
    local_input: Tensor
    token_input: Tensor
    eligible: Tensor
    real: Tensor


class CanonicalPreparation(nn.Module):
    """Prepare two positive rails once, shared by Q, K, and V."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.shuffle = DynamicBenes(d_model)

    def forward(self, values: Tensor, pad_mask: Tensor) -> CanonicalInput:
        base = values.float()
        shuffled, inverse_global = self.shuffle(base, pad_mask)
        shape = shuffled.shape
        # Each rail has shape (batch, tokens, channel groups, 4).
        positive = (F.softplus(shuffled) + POSITIVE_EPSILON).reshape(*shape[:-1], -1, 4)
        negative = (F.softplus(-shuffled) + POSITIVE_EPSILON).reshape_as(positive)
        positive, sorting = positive.sort(dim=-1)
        negative = negative.gather(-1, sorting.flip(-1))
        inverse_local = torch.empty_like(sorting).scatter_(
            -1,
            sorting,
            torch.arange(4, device=sorting.device).expand_as(sorting),
        )
        real = pad_mask.bool().unsqueeze(-1).expand(positive.shape[:-1])
        eligible = (
            valid_canonical_quadraples(positive)
            & valid_canonical_quadraples(negative)
            & real
        )
        canonical_signed = positive - negative.flip(-1)
        rms = (canonical_signed.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        return CanonicalInput(
            positive=positive,
            negative=negative,
            inverse_local=inverse_local,
            inverse_global=inverse_global,
            local_input=canonical_signed / rms,
            token_input=F.layer_norm(base, (shape[-1],)),
            eligible=eligible,
            real=real,
        )


class AnalogyChange(DiagnosticModule):
    """One hard equivalent form and common scale, then a signed combination."""

    diagnostic_names = (
        "quadraples_seen",
        "eligible_quadraples",
        "nonidentity_routes",
        "scaled_quadraples",
        "changed_quadraples",
    )

    def __init__(self, d_model: int) -> None:
        super().__init__()
        permutations = torch.tensor(EQUIVALENT_FORMS)
        conjugates = 3 - permutations.flip(-1)
        self.register_buffer("permutations", permutations)
        self.register_buffer("conjugate_permutations", conjugates)
        self.register_buffer(
            "permutation_matrices",
            F.one_hot(permutations, num_classes=4).float(),
        )
        self.router = nn.Linear(d_model, 8)
        self.local_router = nn.Linear(4, 8, bias=False)
        self.magnitude = nn.Linear(4, 1)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        with torch.no_grad():
            self.router.bias[0] = 0.5
        nn.init.zeros_(self.local_router.weight)
        nn.init.zeros_(self.magnitude.weight)
        nn.init.zeros_(self.magnitude.bias)
        self.gain_logit = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.local_gain = None
        self.scale_per_form = False

    def refine(
        self, *, adaptive_strength: bool = False, scale_per_form: bool = False
    ) -> None:
        """Add zero-initialized local strength and per-form scale predictors."""
        if adaptive_strength:
            self.local_gain = nn.Linear(4, 1, bias=False)
            nn.init.zeros_(self.local_gain.weight)
        if scale_per_form:
            self.magnitude = nn.Linear(4, 8)
            nn.init.zeros_(self.magnitude.weight)
            nn.init.zeros_(self.magnitude.bias)
            self.scale_per_form = True

    def selected_magnitude(self, prepared: CanonicalInput, routes: Tensor) -> Tensor:
        """Return the common positive scale of the selected hard form."""
        magnitudes = (0.1 * self.magnitude(prepared.local_input).tanh()).exp()
        if self.scale_per_form:
            return magnitudes.gather(-1, routes.unsqueeze(-1))
        return magnitudes

    def correction_gain(self, prepared: CanonicalInput) -> Tensor:
        """Control the signed combination, outside the preservation claim."""
        if self.local_gain is None:
            return self.gain_logit.sigmoid()
        return (self.gain_logit + self.local_gain(prepared.local_input)).sigmoid()

    def _scaled_form_changes(
        self,
        prepared: CanonicalInput,
        route_logits: Tensor,
        routes: Tensor,
        temperature: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Hard forward; router gradients see every scaled candidate form.

        Scale and feature gradients follow the selected form. The soft
        straight-through route gradient uses each candidate's own scale.
        """
        magnitudes = (0.1 * self.magnitude(prepared.local_input).tanh()).exp()
        magnitude = magnitudes.gather(-1, routes.unsqueeze(-1))
        positive = prepared.positive.gather(-1, self.permutations[routes])
        negative = prepared.negative.gather(-1, self.conjugate_permutations[routes])
        positive = positive * magnitude
        negative = negative * magnitude
        if self.training and torch.is_grad_enabled():
            probabilities = (route_logits / temperature).softmax(dim=-1)
            # (batch, tokens, groups, eight forms, four coordinates).
            shape = (*prepared.positive.shape[:-1], 8, 4)
            candidates_positive = prepared.positive.unsqueeze(-2).expand(shape)
            candidates_negative = prepared.negative.unsqueeze(-2).expand(shape)
            candidates_positive = candidates_positive.gather(
                -1,
                self.permutations.expand(shape),
            ) * magnitudes.unsqueeze(-1)
            candidates_negative = candidates_negative.gather(
                -1,
                self.conjugate_permutations.expand(shape),
            ) * magnitudes.unsqueeze(-1)
            soft_positive = torch.einsum(
                "...k,...kj->...j",
                probabilities,
                candidates_positive.detach(),
            )
            soft_negative = torch.einsum(
                "...k,...kj->...j",
                probabilities,
                candidates_negative.detach(),
            )
            positive = positive + (soft_positive - soft_positive.detach())
            negative = negative + (soft_negative - soft_negative.detach())
        return (
            positive - prepared.positive,
            negative - prepared.negative,
            magnitude,
        )

    def forward(self, prepared: CanonicalInput) -> Tensor:
        logits = self.router(prepared.token_input).unsqueeze(-2)
        logits = logits + self.local_router(prepared.local_input)
        route_logits = logits
        routes = route_logits.argmax(dim=-1)
        temperature = 1.0
        if self.scale_per_form:
            positive_change, negative_change, magnitude = self._scaled_form_changes(
                prepared,
                route_logits,
                routes,
                temperature,
            )
        else:
            # The common scale is applied after choosing the hard form.
            magnitude = (0.1 * self.magnitude(prepared.local_input).tanh()).exp()
            positive = prepared.positive.gather(-1, self.permutations[routes])
            negative = prepared.negative.gather(-1, self.conjugate_permutations[routes])
            if self.training and torch.is_grad_enabled():
                probabilities = (route_logits / temperature).softmax(dim=-1)
                matrix = torch.einsum(
                    "...k,kij->...ij", probabilities, self.permutation_matrices
                )
                soft_positive = torch.einsum(
                    "...ij,...j->...i", matrix, prepared.positive.detach()
                )
                soft_negative = torch.einsum(
                    "...ij,...j->...i",
                    matrix.flip((-2, -1)),
                    prepared.negative.detach(),
                )
                positive = positive + (soft_positive - soft_positive.detach())
                negative = negative + (soft_negative - soft_negative.detach())
            positive_change = positive * magnitude - prepared.positive
            negative_change = negative * magnitude - prepared.negative
        eligible = prepared.eligible.unsqueeze(-1)
        positive_change = torch.where(eligible, positive_change, 0.0)
        negative_change = torch.where(eligible, negative_change, 0.0)
        positive_change = positive_change.gather(-1, prepared.inverse_local)
        negative_change = negative_change.gather(-1, 3 - prepared.inverse_local)
        signed_change = positive_change - negative_change
        signed_change = self.correction_gain(prepared) * signed_change
        restored = signed_change.flatten(-2).gather(-1, prepared.inverse_global)
        if self.diagnostics_enabled:
            routed = prepared.eligible & (routes != 0)
            scaled = prepared.eligible & (magnitude.squeeze(-1) != 1)
            self._record(
                prepared.real.sum(),
                prepared.eligible.sum(),
                routed.sum(),
                scaled.sum(),
                (routed | scaled).sum(),
            )
        return restored


class BeforeProjectionAnalogy(QKVProjection):
    """Analogy before the shared projection, plus private rank-d/8 branches."""

    def __init__(self, original: SharedQKV) -> None:
        super().__init__()
        d_model = original.shared.in_features
        self.shared = original.shared
        self.roles = nn.ModuleDict(
            {name: getattr(original, f"{name}_role") for name in ROLE_NAMES}
        )
        self.preparation = CanonicalPreparation(d_model)
        self.changes = nn.ModuleDict(
            {name: AnalogyChange(d_model) for name in ROLE_NAMES}
        )
        rank = d_model // 8
        self.down = nn.ModuleDict(
            {name: nn.Linear(d_model, rank, bias=False) for name in ROLE_NAMES}
        )
        self.up = nn.ModuleDict(
            {name: nn.Linear(rank, d_model, bias=False) for name in ROLE_NAMES}
        )
        for projection in self.up.values():
            nn.init.zeros_(projection.weight)

    def _project(
        self, values: Tensor, mask: Tensor, role_names: tuple[str, ...]
    ) -> tuple[Tensor, ...]:
        prepared = self.preparation(values, mask)
        outputs = []
        for name in role_names:
            change = self.changes[name](prepared).to(values.dtype)
            conditioned = values + change
            projected = self.roles[name](self.shared(conditioned), mask)
            residual = self.up[name](self.down[name](conditioned))
            outputs.append(projected + residual)
        return tuple(outputs)

    def query_only(self, query_input: Tensor, query_mask: Tensor) -> Tensor:
        return self._project(query_input, query_mask, ("query",))[0]

    def key_value(self, kv_input: Tensor, kv_mask: Tensor) -> tuple[Tensor, Tensor]:
        return self._project(kv_input, kv_mask, ("key", "value"))

    def forward(
        self,
        query_input: Tensor,
        kv_input: Tensor,
        query_mask: Tensor,
        kv_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if kv_input is query_input:
            return self._project(query_input, query_mask, ROLE_NAMES)
        query = self.query_only(query_input, query_mask)
        key, value = self.key_value(kv_input, kv_mask)
        return query, key, value


class LowRankProjection(QKVProjection):
    """Keep the shared projection and private branches, without analogy."""

    def __init__(self, original: BeforeProjectionAnalogy) -> None:
        super().__init__()
        self.shared = original.shared
        self.roles = original.roles
        self.down = original.down
        self.up = original.up

    def _project(
        self, values: Tensor, mask: Tensor, role_names: tuple[str, ...]
    ) -> tuple[Tensor, ...]:
        projected = self.shared(values)
        return tuple(
            self.roles[name](projected, mask) + self.up[name](self.down[name](values))
            for name in role_names
        )

    def query_only(self, query_input: Tensor, query_mask: Tensor) -> Tensor:
        return self._project(query_input, query_mask, ("query",))[0]

    def key_value(self, kv_input: Tensor, kv_mask: Tensor) -> tuple[Tensor, Tensor]:
        return self._project(kv_input, kv_mask, ("key", "value"))

    def forward(
        self,
        query_input: Tensor,
        kv_input: Tensor,
        query_mask: Tensor,
        kv_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if kv_input is query_input:
            return self._project(query_input, query_mask, ROLE_NAMES)
        query = self.query_only(query_input, query_mask)
        key, value = self.key_value(kv_input, kv_mask)
        return query, key, value


class CrossAttentionBranches(QKVProjection):
    """Ordinary rank-d/8 cross-attention branches, not protected analogies."""

    def __init__(self, original: QKVProjection, d_model: int) -> None:
        super().__init__()
        self.original = original
        rank = d_model // 8
        self.down = nn.ModuleDict(
            {name: nn.Linear(d_model, rank, bias=False) for name in ROLE_NAMES}
        )
        self.up = nn.ModuleDict(
            {name: nn.Linear(rank, d_model, bias=False) for name in ROLE_NAMES}
        )
        for projection in self.up.values():
            nn.init.zeros_(projection.weight)

    def _adjust(self, name: str, output: Tensor, values: Tensor) -> Tensor:
        return output + self.up[name](self.down[name](values))

    def query_only(self, query_input: Tensor, query_mask: Tensor) -> Tensor:
        query = self.original.query_only(query_input, query_mask)
        return self._adjust("query", query, query_input)

    def key_value(self, kv_input: Tensor, kv_mask: Tensor) -> tuple[Tensor, Tensor]:
        key, value = self.original.key_value(kv_input, kv_mask)
        return (
            self._adjust("key", key, kv_input),
            self._adjust("value", value, kv_input),
        )

    def forward(
        self,
        query_input: Tensor,
        kv_input: Tensor,
        query_mask: Tensor,
        kv_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        query, key, value = self.original(query_input, kv_input, query_mask, kv_mask)
        return (
            self._adjust("query", query, query_input),
            self._adjust("key", key, kv_input),
            self._adjust("value", value, kv_input),
        )


def optimizer_parameter_groups(model: nn.Module) -> list[dict]:
    """Keep the corpus schedule; slow only routing controllers to 0.1."""
    routing_ids = set()
    for module in model.modules():
        if isinstance(module, DynamicBenes):
            routing_ids.update(id(value) for value in module.parameters())
        elif isinstance(module, AnalogyChange):
            controllers = (module.router, module.local_router, module.magnitude)
            for controller in controllers:
                routing_ids.update(id(value) for value in controller.parameters())
    ordinary, routing = [], []
    for parameter in model.parameters():
        group = routing if id(parameter) in routing_ids else ordinary
        group.append(parameter)
    groups = [
        {
            "params": ordinary,
            "lr_scale": 1.0,
            "group_name": "backbone_and_combination",
        }
    ]
    if routing:
        groups.append(
            {
                "params": routing,
                "lr_scale": 0.1,
                "group_name": "routing_controllers",
            }
        )
    return groups


def reset_diagnostics(model: nn.Module, enabled: bool = True) -> None:
    for module in model.modules():
        if isinstance(module, DiagnosticModule):
            module.diagnostic_counts.zero_()
            module.diagnostics_enabled = enabled


def collect_diagnostics(
    model: nn.Module, reset: bool = False, disable: bool = True
) -> dict:
    totals: dict[str, int] = {}
    by_module, correction_gains = {}, {}
    for name, module in model.named_modules():
        if not isinstance(module, DiagnosticModule):
            continue
        values = module.diagnostic_counts.detach().cpu().tolist()
        counts = dict(
            zip(module.diagnostic_names, (int(value) for value in values), strict=True)
        )
        by_module[name] = counts
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value
        if isinstance(module, AnalogyChange):
            correction_gains[name] = float(module.gain_logit.detach().sigmoid().cpu())
        if reset:
            module.diagnostic_counts.zero_()
        if disable:
            module.diagnostics_enabled = False
    fractions = {}
    for numerator, denominator, label in (
        ("eligible_quadraples", "quadraples_seen", "eligible_fraction"),
        (
            "nonidentity_routes",
            "eligible_quadraples",
            "routed_fraction_of_eligible",
        ),
        (
            "changed_quadraples",
            "eligible_quadraples",
            "changed_fraction_of_eligible",
        ),
        ("global_swaps", "global_switches", "global_swap_fraction"),
    ):
        count = totals.get(denominator, 0)
        fractions[label] = totals.get(numerator, 0) / count if count else None
    return {
        "counts": totals,
        "fractions": fractions,
        "by_module": by_module,
        "correction_gains": correction_gains,
    }


class NonlinearAnalogyChange(AnalogyChange):
    """Add a small nonlinear combination of the two signed rail changes."""

    def __init__(self, d_model: int) -> None:
        super().__init__(d_model)
        self.rail_combination = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.GELU(),
            nn.Linear(8, 4, bias=False),
        )
        # A random input matrix lets the zero output matrix begin learning.
        nn.init.zeros_(self.rail_combination[-1].weight)

    def _rail_changes(
        self,
        prepared: CanonicalInput,
        logits: Tensor,
        routes: Tensor,
        temperature: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Hard forward form, with a soft surrogate only for router gradients."""
        if self.scale_per_form:
            return self._scaled_form_changes(
                prepared,
                logits,
                routes,
                temperature,
            )
        magnitude = self.selected_magnitude(prepared, routes)
        positive = prepared.positive.gather(-1, self.permutations[routes])
        negative = prepared.negative.gather(
            -1,
            self.conjugate_permutations[routes],
        )
        if self.training and torch.is_grad_enabled():
            probabilities = (logits / temperature).softmax(dim=-1)
            matrix = torch.einsum(
                "...k,kij->...ij",
                probabilities,
                self.permutation_matrices,
            )
            soft_positive = torch.einsum(
                "...ij,...j->...i",
                matrix,
                prepared.positive.detach(),
            )
            soft_negative = torch.einsum(
                "...ij,...j->...i",
                matrix.flip((-2, -1)),
                prepared.negative.detach(),
            )
            positive = positive + (soft_positive - soft_positive.detach())
            negative = negative + (soft_negative - soft_negative.detach())
        return (
            positive * magnitude - prepared.positive,
            negative * magnitude - prepared.negative,
            magnitude,
        )

    def forward(self, prepared: CanonicalInput) -> Tensor:
        token = self.router(prepared.token_input).unsqueeze(-2)
        logits = token + self.local_router(prepared.local_input)
        temperature = 1.0
        routes = logits.argmax(dim=-1)
        positive, negative, magnitude = self._rail_changes(
            prepared,
            logits,
            routes,
            temperature,
        )
        eligible = prepared.eligible.unsqueeze(-1)
        positive = torch.where(eligible, positive, 0.0)
        negative = torch.where(eligible, negative, 0.0)
        positive = positive.gather(-1, prepared.inverse_local)
        negative = negative.gather(-1, 3 - prepared.inverse_local)
        signed_change = positive - negative
        rail_changes = torch.cat((positive, negative), dim=-1)
        signed_change = signed_change + self.rail_combination(rail_changes)
        signed_change = self.correction_gain(prepared) * signed_change
        restored = signed_change.flatten(-2).gather(
            -1,
            prepared.inverse_global,
        )
        if self.diagnostics_enabled:
            routed = prepared.eligible & (routes != 0)
            scaled = prepared.eligible & (magnitude.squeeze(-1) != 1)
            self._record(
                prepared.real.sum(),
                prepared.eligible.sum(),
                routed.sum(),
                scaled.sum(),
                (routed | scaled).sum(),
            )
        return restored


class AfterProjectionAnalogy(BeforeProjectionAnalogy):
    """Prepare the shared output; ordinary branches still receive raw input."""

    def __init__(self, original: SharedQKV) -> None:
        QKVProjection.__init__(self)
        d_model = original.shared.in_features
        self.shared = original.shared
        self.roles = nn.ModuleDict(
            {name: getattr(original, f"{name}_role") for name in ROLE_NAMES}
        )
        self.preparation = CanonicalPreparation(d_model)
        self.changes = nn.ModuleDict(
            {name: NonlinearAnalogyChange(d_model) for name in ROLE_NAMES}
        )
        rank = d_model // 8
        self.down = nn.ModuleDict(
            {name: nn.Linear(d_model, rank, bias=False) for name in ROLE_NAMES}
        )
        self.up = nn.ModuleDict(
            {name: nn.Linear(rank, d_model, bias=False) for name in ROLE_NAMES}
        )
        for projection in self.up.values():
            nn.init.zeros_(projection.weight)

    def _project(
        self,
        values: Tensor,
        mask: Tensor,
        role_names: tuple[str, ...],
    ) -> tuple[Tensor, ...]:
        shared = self.shared(values)
        prepared = self.preparation(shared, mask)
        outputs = []
        for name in role_names:
            change = self.changes[name](prepared).to(shared.dtype)
            output = self.roles[name](shared + change, mask)
            outputs.append(output + self.up[name](self.down[name](values)))
        return tuple(outputs)


class LinearRoleBranches(LowRankProjection):
    """Construct private low-rank branches around an existing shared projection."""

    def __init__(self, original: SharedQKV) -> None:
        QKVProjection.__init__(self)
        d_model = original.shared.in_features
        self.shared = original.shared
        self.roles = nn.ModuleDict(
            {name: getattr(original, f"{name}_role") for name in ROLE_NAMES}
        )
        rank = d_model // 8
        self.down = nn.ModuleDict(
            {name: nn.Linear(d_model, rank, bias=False) for name in ROLE_NAMES}
        )
        self.up = nn.ModuleDict(
            {name: nn.Linear(rank, d_model, bias=False) for name in ROLE_NAMES}
        )
        for projection in self.up.values():
            nn.init.zeros_(projection.weight)
