"""Chromosome encoding for GA search over (K, R) space."""

from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Chromosome:
    """Single GA candidate encoding client count K and LoRA rank R.

    Attributes:
        K: Number of clients selected per round (decision variable).
        R: LoRA rank per adapter (decision variable).
        fitness: Evaluated fitness score; None until evaluated.
    """

    K: int
    R: int
    fitness: float | None = None
