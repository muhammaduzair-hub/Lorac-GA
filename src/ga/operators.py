"""GA genetic operators: selection, crossover, mutation (Solat & Lee, Sec. 4.3)."""

from __future__ import annotations

import random
from typing import Sequence

from src.ga.chromosome import Chromosome


def tournament_selection(
    population: Sequence[Chromosome],
    rng: random.Random,
    tournament_size: int = 3,
) -> Chromosome:
    """Select one parent via tournament selection.

    Ties broken by lower comm cost: prefer smaller K, then smaller R.

    Args:
        population: Current population of evaluated chromosomes.
        rng: Random generator (owned by the caller so runs are reproducible).
        tournament_size: Number of candidates drawn per tournament.

    Returns:
        Winning chromosome with highest fitness in the tournament.

    Raises:
        ValueError: If the population is empty or a chromosome is unevaluated.
    """
    if not population:
        raise ValueError("population must not be empty.")
    contenders = rng.sample(list(population), min(tournament_size, len(population)))
    if any(c.fitness is None for c in contenders):
        raise ValueError("tournament_selection needs evaluated chromosomes.")
    return max(contenders, key=lambda c: (c.fitness, -c.K, -c.R))


def crossover(
    parent_a: Chromosome,
    parent_b: Chromosome,
    rng: random.Random,
    p_c: float = 0.5,
) -> Chromosome:
    """Produce one offspring from two parents (per-gene crossover).

    Each gene (K, R) recombines with probability p_c; otherwise inherits
    from parent_a. When recombination happens, choose uniformly from parents.
    Extends paper Sec. 4.3 to 2D.

    Args:
        parent_a: First parent chromosome.
        parent_b: Second parent chromosome.
        rng: Random generator.
        p_c: Crossover probability (per gene).

    Returns:
        New (unevaluated) child chromosome.
    """
    K = rng.choice((parent_a.K, parent_b.K)) if rng.random() < p_c else parent_a.K
    R = rng.choice((parent_a.R, parent_b.R)) if rng.random() < p_c else parent_a.R
    return Chromosome(K=K, R=R)


def mutate(
    chromosome: Chromosome,
    K_min: int,
    K_max: int,
    R_min: int,
    R_max: int,
    rng: random.Random,
    p_m: float = 0.2,
) -> Chromosome:
    """Mutate each gene independently with probability p_m.

    Each gene (K or R) is replaced with uniform random in its range with
    probability p_m; otherwise unchanged.

    Args:
        chromosome: Chromosome to mutate.
        K_min: Minimum allowed K value.
        K_max: Maximum allowed K value.
        R_min: Minimum allowed R value.
        R_max: Maximum allowed R value.
        rng: Random generator.
        p_m: Mutation probability (per gene).

    Returns:
        New (unevaluated) chromosome.
    """
    K = rng.randint(K_min, K_max) if rng.random() < p_m else chromosome.K
    R = rng.randint(R_min, R_max) if rng.random() < p_m else chromosome.R
    return Chromosome(K=K, R=R)
