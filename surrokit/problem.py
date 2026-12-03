"""Problem declaration for the surrokit engine.

Math-space contract: the engine sees only numbers. Every Y axis is
MAXIMIZED; axis 0 is the primary objective. Clients transform/negate on
their side and keep their units to themselves.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass


class NotEnoughData(RuntimeError):
    """Fewer than 2 history rows: a GP cannot be fit."""


class InfeasibleError(RuntimeError):
    """constrained_max found zero feasible candidates even at k=0."""


@dataclass(frozen=True)
class Constraint:
    """Feasibility rule on one output axis: mean - k_sigma*sigma >= min."""
    axis: int
    min: float
    k_sigma: float = 1.0

    def __post_init__(self):
        if self.axis < 0:
            raise ValueError(f"Constraint.axis must be >= 0, got {self.axis}")
        if self.k_sigma < 0:
            raise ValueError(
                f"Constraint.k_sigma must be >= 0, got {self.k_sigma}")


@dataclass(frozen=True)
class Problem:
    """Search-space declaration: box bounds, integer dims, per-axis noise
    sigma (ABSOLUTE, in the client's Y-space; None = free MLL noise;
    fit/ask's Ysigma replaces it with one sigma per row), optional budget
    Constraint (required by the constrained_max picker).

    features: optional function of the knobs whose outputs the GP gets as
    extra inputs -- quantities the client knows the response depends on,
    so the GP need not learn them from the rows. Torch in, torch out:
    (..., n, d) knobs in the client's units -> (..., n, k), any leading
    batch dimensions, differentiable (flat regions are fine). The pickers
    still search the knobs alone.
    """
    bounds_lo: tuple[float, ...]
    bounds_hi: tuple[float, ...]
    int_dims: tuple[int, ...] = ()
    noise: tuple[float, ...] | None = None
    constraint: Constraint | None = None
    features: Callable | None = None

    def __post_init__(self):
        if self.features is not None and not callable(self.features):
            raise ValueError(
                f"features must be callable, got {type(self.features).__name__}")
        if len(self.bounds_lo) != len(self.bounds_hi):
            raise ValueError(
                f"bounds length mismatch: {len(self.bounds_lo)} lo vs "
                f"{len(self.bounds_hi)} hi")
        if not self.bounds_lo:
            raise ValueError("empty bounds")
        for i, (lo, hi) in enumerate(zip(self.bounds_lo, self.bounds_hi)):
            if not lo < hi:
                raise ValueError(f"dim {i}: lo {lo} must be < hi {hi}")
        for i in self.int_dims:
            if not 0 <= i < len(self.bounds_lo):
                raise ValueError(f"int_dim {i} out of range for "
                                 f"{len(self.bounds_lo)}D bounds")
            if math.floor(self.bounds_hi[i]) < math.ceil(self.bounds_lo[i]):
                raise ValueError(
                    f"int_dim {i}: no integer in [{self.bounds_lo[i]}, "
                    f"{self.bounds_hi[i]}]")

    @property
    def dim(self) -> int:
        return len(self.bounds_lo)
