"""GA fitness functions for bandwidth-aware client selection."""

from __future__ import annotations

from bisect import bisect_left
from typing import Callable, Mapping


def comm_cost(K: int, num_rounds: int, S: float) -> float:
    """Compute total communication cost C(K).

    Args:
        K: Number of clients selected per round.
        num_rounds: Total number of communication rounds.
        S: LoRA adapter size per client in MB.

    Returns:
        Total communication cost num_rounds * K * S in MB.
    """
    return float(num_rounds * K * S)


def comm_cost_kr(K: int, R: int, num_rounds: int, S_base: float) -> float:
    """Compute total communication cost C(K, R) with rank-dependent S(R).

    Args:
        K: Number of clients selected per round.
        R: LoRA rank.
        num_rounds: Total number of communication rounds.
        S_base: Base adapter size (for rank=8, typically).

    Returns:
        Total communication cost num_rounds * K * S(R) in MB.
    """
    S = S_base * (R / 8.0)
    return float(num_rounds * K * S)


def efficiency(K: int, B: float, R: int, S: float) -> float:
    """Compute bandwidth efficiency B / C(K).

    Args:
        K: Number of clients selected per round.
        B: Bandwidth budget in MB.
        R: Total number of communication rounds.
        S: LoRA adapter size per client in MB.

    Returns:
        Bandwidth efficiency B / (R * K * S).

    Raises:
        ValueError: If K is zero.
    """
    if K == 0:
        raise ValueError("K must be > 0; got K=0 causes division by zero in comm_cost.")
    return B / comm_cost(K, R, S)


def fitness(K: int, A_K: float, B: float, R: int, S: float) -> float:
    """Compute GA fitness f(K) = min(A(K), B / C(K)).

    Args:
        K: Number of clients selected per round.
        A_K: Empirical accuracy with K clients (profiled offline).
        B: Bandwidth budget in MB.
        R: Total number of communication rounds.
        S: LoRA adapter size per client in MB.

    Returns:
        Fitness score as minimum of accuracy and bandwidth efficiency.

    Raises:
        ValueError: If K is zero.
    """
    return min(A_K, efficiency(K, B, R, S))


def max_feasible_K(B: float, R: int, S: float, K_max: int) -> int:
    """Largest K satisfying the budget constraint C(K) = R*K*S <= B.

    Args:
        B: Bandwidth budget in MB.
        R: Total number of communication rounds.
        S: LoRA adapter size per client in MB.
        K_max: Total available clients.

    Returns:
        ``min(K_max, floor(B / (R * S)))``; 0 means even K=1 is infeasible.
    """
    return min(K_max, int(B // (R * S)))


def interpolate_accuracy(profile: Mapping[int, float]) -> Callable[[int], float]:
    """Build A(K) from a profiled accuracy table by linear interpolation.

    Values outside the profiled K range are held constant at the nearest end.

    Args:
        profile: Profiled accuracy A(K) keyed by client count.

    Returns:
        Callable mapping K to its (interpolated) accuracy.

    Raises:
        ValueError: If the profile is empty.
    """
    if not profile:
        raise ValueError("profile must contain at least one (K, accuracy) point.")
    ks = sorted(profile)
    accs = [profile[k] for k in ks]

    def A(K: int) -> float:
        i = bisect_left(ks, K)
        if i == 0:
            return accs[0]
        if i == len(ks):
            return accs[-1]
        k0, k1 = ks[i - 1], ks[i]
        return accs[i - 1] + (accs[i] - accs[i - 1]) * (K - k0) / (k1 - k0)

    return A


def make_fitness(
    profile: Mapping[int, float], B: float, R: int, S: float
) -> Callable[[int], float]:
    """Build f(K) = min(A(K), B / C(K)) from a profiled accuracy table.

    Args:
        profile: Profiled accuracy A(K) keyed by client count.
        B: Bandwidth budget in MB.
        R: Total number of communication rounds.
        S: LoRA adapter size per client in MB.

    Returns:
        Callable mapping K to its fitness score.

    Raises:
        ValueError: If the profile is empty.
    """
    A = interpolate_accuracy(profile)
    return lambda K: fitness(K, A(K), B, R, S)


def interpolate_accuracy_2d(
    profile: Mapping[tuple[int, int], float],
) -> Callable[[int, int], float]:
    """Build A(K, R) from a profiled accuracy table via bilinear interpolation.

    Values outside the profiled (K, R) grid are held constant at the nearest grid point.

    Args:
        profile: Profiled accuracy A(K, R) keyed by (client_count, rank) tuples.

    Returns:
        Callable mapping (K, R) to its (interpolated) accuracy.

    Raises:
        ValueError: If the profile is empty.
    """
    if not profile:
        raise ValueError("profile must contain at least one (K, R, accuracy) point.")

    ks = sorted(set(k for k, r in profile.keys()))
    rs = sorted(set(r for k, r in profile.keys()))

    def A(K: int, R: int) -> float:
        k_idx = bisect_left(ks, K)
        r_idx = bisect_left(rs, R)

        k0_idx = max(0, k_idx - 1) if k_idx > 0 else 0
        k1_idx = min(len(ks) - 1, k_idx) if k_idx < len(ks) else len(ks) - 1
        r0_idx = max(0, r_idx - 1) if r_idx > 0 else 0
        r1_idx = min(len(rs) - 1, r_idx) if r_idx < len(rs) else len(rs) - 1

        if k_idx == 0:
            k_frac = 0.0
        elif k_idx >= len(ks):
            k_frac = 1.0
        else:
            k0, k1 = ks[k0_idx], ks[k1_idx]
            k_frac = (K - k0) / (k1 - k0) if k1 > k0 else 0.0

        if r_idx == 0:
            r_frac = 0.0
        elif r_idx >= len(rs):
            r_frac = 1.0
        else:
            r0, r1 = rs[r0_idx], rs[r1_idx]
            r_frac = (R - r0) / (r1 - r0) if r1 > r0 else 0.0

        a00 = profile.get((ks[k0_idx], rs[r0_idx]), 0.0)
        a10 = profile.get((ks[k1_idx], rs[r0_idx]), 0.0)
        a01 = profile.get((ks[k0_idx], rs[r1_idx]), 0.0)
        a11 = profile.get((ks[k1_idx], rs[r1_idx]), 0.0)

        a0 = a00 + (a10 - a00) * k_frac
        a1 = a01 + (a11 - a01) * k_frac
        return a0 + (a1 - a0) * r_frac

    return A


def make_fitness_2d(
    profile: Mapping[tuple[int, int], float],
    B: float,
    num_rounds: int,
    S_base: float,
) -> Callable[[int, int], float]:
    """Build f(K, R) = min(A(K, R), B / C(K, R)) from a profiled accuracy table.

    Args:
        profile: Profiled accuracy A(K, R) keyed by (client_count, rank) tuples.
        B: Bandwidth budget in MB.
        num_rounds: Total number of communication rounds.
        S_base: Base adapter size (for rank=8).

    Returns:
        Callable mapping (K, R) to its fitness score.

    Raises:
        ValueError: If the profile is empty.
    """
    A = interpolate_accuracy_2d(profile)

    def fitness_2d(K: int, R: int) -> float:
        if K == 0:
            raise ValueError("K must be > 0.")
        A_kr = A(K, R)
        eff = B / comm_cost_kr(K, R, num_rounds, S_base)
        return min(A_kr, eff)

    return fitness_2d
