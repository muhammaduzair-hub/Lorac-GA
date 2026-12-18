"""Search loops for the optimal client count K: LoRaC-GA plus two baselines.

``ga_search`` follows Algorithm 1 of Solat & Lee (2025). ``random_search`` and
``greedy_search`` are the comparison curves of their Fig. 3; the paper does not
define them precisely, so the definitions here are ours (see each docstring).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from src.ga.chromosome import Chromosome
from src.ga.operators import crossover, mutate, tournament_selection


@dataclass
class SearchResult:
    """Outcome of a (K, R) search.

    Attributes:
        K_star: Best client count found.
        R_star: Best LoRA rank found.
        fitness: Fitness of (K_star, R_star).
        history: Best-so-far fitness after each iteration (generation).
    """

    K_star: int
    R_star: int
    fitness: float
    history: list[float] = field(default_factory=list)


def _best(candidates: list[Chromosome]) -> Chromosome:
    return max(candidates, key=lambda c: (c.fitness, -c.K, -c.R))


def ga_search(
    fitness_fn: Callable[[int, int], float],
    K_min: int,
    K_max: int,
    R_min: int,
    R_max: int,
    population_size: int = 20,
    generations: int = 30,
    p_c: float = 0.5,
    p_m: float = 0.2,
    elitism: float = 0.1,
    tournament_size: int = 3,
    seed: int = 42,
) -> SearchResult:
    """Run LoRaC-GA to find (K*, R*) maximizing fitness under bandwidth budget.

    Args:
        fitness_fn: Callable mapping (K, R) -> fitness score.
        K_min: Minimum candidate K value.
        K_max: Maximum candidate K value (budget-feasible upper bound).
        R_min: Minimum candidate R value (LoRA rank).
        R_max: Maximum candidate R value.
        population_size: Chromosomes per generation (P).
        generations: Number of GA generations (G).
        p_c: Crossover probability.
        p_m: Mutation probability.
        elitism: Fraction of top individuals carried over unchanged (rho).
        tournament_size: Candidates per tournament.
        seed: Random seed for reproducibility.

    Returns:
        ``SearchResult`` with (K*, R*), its fitness and the per-generation best.

    Raises:
        ValueError: If bounds invalid or the population is empty.
    """
    if K_min > K_max or R_min > R_max:
        raise ValueError(f"Invalid bounds: K=[{K_min}, {K_max}], R=[{R_min}, {R_max}]")
    if population_size < 1:
        raise ValueError("population_size must be >= 1.")

    rng = random.Random(seed)
    n_elite = max(1, round(elitism * population_size))
    population = [
        Chromosome(K=rng.randint(K_min, K_max), R=rng.randint(R_min, R_max))
        for _ in range(population_size)
    ]
    history: list[float] = []

    for _ in range(generations):
        for c in population:
            c.fitness = fitness_fn(c.K, c.R)
        population.sort(key=lambda c: (c.fitness, -c.K, -c.R), reverse=True)
        history.append(population[0].fitness)

        offspring = []
        for _ in range(population_size - n_elite):
            a = tournament_selection(population, rng, tournament_size)
            b = tournament_selection(population, rng, tournament_size)
            child = crossover(a, b, rng, p_c)
            offspring.append(mutate(child, K_min, K_max, R_min, R_max, rng, p_m))
        population = population[:n_elite] + offspring

    for c in population:
        c.fitness = fitness_fn(c.K, c.R)
    best = _best(population)
    return SearchResult(best.K, best.R, best.fitness, history)


def ga_search_k(
    fitness_fn: Callable[[int], float],
    K_min: int,
    K_max: int,
    population_size: int = 20,
    generations: int = 30,
    p_c: float = 0.5,
    p_m: float = 0.2,
    elitism: float = 0.1,
    tournament_size: int = 3,
    seed: int = 42,
) -> SearchResult:
    """Run LoRaC-GA as a K-only search (single fixed rank), as in Solat & Lee (2025).

    Thin wrapper over :func:`ga_search` for a scalar fitness ``f(K)``: the rank axis is
    pinned to 0 and ignored by the fitness, matching ``random_search``/``greedy_search``
    which also report ``R_star == 0`` for K-only runs.

    Args:
        fitness_fn: Callable mapping K -> fitness score.
        K_min: Minimum candidate K value.
        K_max: Maximum candidate K value (budget-feasible upper bound).
        population_size: Chromosomes per generation (P).
        generations: Number of GA generations (G).
        p_c: Crossover probability.
        p_m: Mutation probability.
        elitism: Fraction of top individuals carried over unchanged (rho).
        tournament_size: Candidates per tournament.
        seed: Random seed for reproducibility.

    Returns:
        ``SearchResult`` with K*, its fitness and the per-generation best (``R_star`` is 0).

    Raises:
        ValueError: If bounds invalid or the population is empty.
    """
    return ga_search(
        lambda K, _rank: fitness_fn(K), K_min, K_max, 0, 0,
        population_size=population_size, generations=generations, p_c=p_c, p_m=p_m,
        elitism=elitism, tournament_size=tournament_size, seed=seed,
    )


def random_search_kr(
    fitness_fn: Callable[[int, int], float],
    K_min: int,
    K_max: int,
    R_min: int,
    R_max: int,
    iterations: int = 30,
    seed: int = 42,
) -> SearchResult:
    """Baseline: evaluate one uniform random (K, R) per iteration, keep the best.

    Args:
        fitness_fn: Callable mapping (K, R) -> fitness score.
        K_min: Minimum candidate K value.
        K_max: Maximum candidate K value.
        R_min: Minimum candidate R value.
        R_max: Maximum candidate R value.
        iterations: Number of random evaluations.
        seed: Random seed for reproducibility.

    Returns:
        ``SearchResult`` with the best (K, R) and its best-so-far history.
    """
    rng = random.Random(seed)
    best = Chromosome(K=rng.randint(K_min, K_max), R=rng.randint(R_min, R_max))
    best.fitness = fitness_fn(best.K, best.R)
    history = [best.fitness]
    for _ in range(iterations - 1):
        c = Chromosome(K=rng.randint(K_min, K_max), R=rng.randint(R_min, R_max))
        c.fitness = fitness_fn(c.K, c.R)
        best = _best([best, c])
        history.append(best.fitness)
    return SearchResult(best.K, best.R, best.fitness, history)


def random_search(
    fitness_fn: Callable[[int], float],
    K_min: int,
    K_max: int,
    iterations: int = 30,
    seed: int = 42,
) -> SearchResult:
    """Baseline: evaluate one uniform random K per iteration, keep the best.

    Args:
        fitness_fn: Callable mapping K -> fitness score.
        K_min: Minimum candidate K value.
        K_max: Maximum candidate K value.
        iterations: Number of random evaluations.
        seed: Random seed for reproducibility.

    Returns:
        ``SearchResult`` with the best K seen and its best-so-far history.
    """
    rng = random.Random(seed)
    best = Chromosome(K=rng.randint(K_min, K_max), R=0)
    best.fitness = fitness_fn(best.K)
    history = [best.fitness]
    for _ in range(iterations - 1):
        c = Chromosome(K=rng.randint(K_min, K_max), R=0)
        c.fitness = fitness_fn(c.K)
        best = _best([best, c])
        history.append(best.fitness)
    return SearchResult(best.K, best.R, best.fitness, history)


def greedy_search_kr(
    fitness_fn: Callable[[int, int], float],
    K_min: int,
    K_max: int,
    R_min: int,
    R_max: int,
    iterations: int = 30,
    seed: int = 42,
) -> SearchResult:
    """Baseline: hill-climb from random (K, R) start, moving to 4-neighbors.

    At each step, try K±1, R±1 (respecting bounds), move to best improving neighbor.
    Stops at local optimum (history stays flat).

    Args:
        fitness_fn: Callable mapping (K, R) -> fitness score.
        K_min: Minimum candidate K value.
        K_max: Maximum candidate K value.
        R_min: Minimum candidate R value.
        R_max: Maximum candidate R value.
        iterations: Number of climbing steps.
        seed: Random seed for the starting point.

    Returns:
        ``SearchResult`` with the (K, R) reached and its fitness history.
    """
    rng = random.Random(seed)
    K = rng.randint(K_min, K_max)
    R = rng.randint(R_min, R_max)
    best_f = fitness_fn(K, R)
    history = [best_f]
    for _ in range(iterations - 1):
        neighbours = [
            (k, r)
            for k in (K - 1, K, K + 1)
            for r in (R - 1, R, R + 1)
            if K_min <= k <= K_max and R_min <= r <= R_max and (k, r) != (K, R)
        ]
        scored = [(fitness_fn(k, r), -k, -r, k, r) for k, r in neighbours]
        if scored:
            f, _, _, k, r = max(scored)
            if f > best_f:
                K, R, best_f = k, r, f
        history.append(best_f)
    return SearchResult(K, R, best_f, history)


def greedy_search(
    fitness_fn: Callable[[int], float],
    K_min: int,
    K_max: int,
    iterations: int = 30,
    seed: int = 42,
) -> SearchResult:
    """Baseline: hill-climb from a random start, moving to the better of K-1/K+1.

    Stops improving at the first local optimum (history stays flat).

    Args:
        fitness_fn: Callable mapping K -> fitness score.
        K_min: Minimum candidate K value.
        K_max: Maximum candidate K value.
        iterations: Number of climbing steps.
        seed: Random seed for the starting point.

    Returns:
        ``SearchResult`` with the K reached and its fitness history.
    """
    rng = random.Random(seed)
    K = rng.randint(K_min, K_max)
    best_f = fitness_fn(K)
    history = [best_f]
    for _ in range(iterations - 1):
        neighbours = [k for k in (K - 1, K + 1) if K_min <= k <= K_max]
        scored = [(fitness_fn(k), -k, k) for k in neighbours]
        if scored:
            f, _, k = max(scored)
            if f > best_f:
                K, best_f = k, f
        history.append(best_f)
    return SearchResult(K, 0, best_f, history)
