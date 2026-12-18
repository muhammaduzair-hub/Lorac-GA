#!/usr/bin/env python3
"""Compare K-only GA (basePaper) vs (K,R) dynamic GA on EMNIST.

Loads pre-computed A(K) and A(K,R) profiles and runs both search strategies
under various bandwidth budgets, measuring accuracy, K selected, R selected,
and communication cost. Generates comparison table and plots.

Usage:
    python scripts/compare_k_vs_kr.py \
      --profile-k results/m0_profiles/emnist_a_k.json \
      --profile-kr results/m3_profiles/emnist_a_kr.json \
      --budgets 10 50 100 400 1000 \
      --output-dir results/comparison_k_vs_kr
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.ga.fitness import make_fitness, make_fitness_2d
from src.ga.search import ga_search, random_search, greedy_search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PAPER_ROUNDS = 10
EMNIST_S_BASE = 0.0833


def load_profile_k(path: Path) -> Dict[int, float]:
    """Load A(K) profile: {K -> accuracy}."""
    with open(path) as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items()}


def load_profile_kr(path: Path) -> Dict[Tuple[int, int], float]:
    """Load A(K, R) profile: {(K, R) -> accuracy}."""
    with open(path) as f:
        data = json.load(f)
    return {(int(k), int(r)): v for (k, r), v in data.items()}


def run_comparison(
    profile_k: Dict[int, float],
    profile_kr: Dict[Tuple[int, int], float],
    budgets: List[float],
    K_max: int = 100,
    R_min: int = 4,
    R_max: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run both GA searches across budgets, return results."""
    results = {"k_only": {}, "dynamic_kr": {}, "metadata": {}}

    K_min = 1
    K_max = min(K_max, max(k for k in profile_k.keys()))
    R_min = min(R_min, max(r for k, r in profile_kr.keys()))
    R_max = max(r for k, r in profile_kr.keys())

    logger.info(f"K range: [{K_min}, {K_max}], R range: [{R_min}, {R_max}]")
    results["metadata"] = {
        "K_min": K_min,
        "K_max": K_max,
        "R_min": R_min,
        "R_max": R_max,
        "paper_rounds": PAPER_ROUNDS,
        "s_base": EMNIST_S_BASE,
    }

    for budget in budgets:
        logger.info(f"\n=== Budget B = {budget} MB ===")

        f_k = make_fitness(profile_k, budget, PAPER_ROUNDS, EMNIST_S_BASE)
        f_kr = make_fitness_2d(profile_kr, budget, PAPER_ROUNDS, EMNIST_S_BASE)

        res_ga_k = ga_search(
            lambda K, _R: f_k(K),  # K-only fitness; same (K, R) search space as the 2D GA
            K_min,
            K_max,
            R_min,
            R_max,
            population_size=20,
            generations=30,
            seed=seed,
        )

        res_ga_kr = ga_search(
            f_kr,
            K_min,
            K_max,
            R_min,
            R_max,
            population_size=20,
            generations=30,
            seed=seed,
        )

        k_result = {
            "K_star": res_ga_k.K_star,
            "fitness": res_ga_k.fitness,
            "accuracy": profile_k.get(res_ga_k.K_star, 0.0),
            "convergence": res_ga_k.history,
        }

        kr_result = {
            "K_star": res_ga_kr.K_star,
            "R_star": res_ga_kr.R_star,
            "fitness": res_ga_kr.fitness,
            "accuracy": profile_kr.get((res_ga_kr.K_star, res_ga_kr.R_star), 0.0),
            "convergence": res_ga_kr.history,
        }

        results["k_only"][budget] = k_result
        results["dynamic_kr"][budget] = kr_result

        logger.info(
            f"K-only:    K*={k_result['K_star']}, f={k_result['fitness']:.4f}, A={k_result['accuracy']:.4f}"
        )
        logger.info(
            f"Dynamic KR: K*={kr_result['K_star']}, R*={kr_result['R_star']}, f={kr_result['fitness']:.4f}, A={kr_result['accuracy']:.4f}"
        )
        logger.info(f"Gain: {(kr_result['accuracy'] - k_result['accuracy']):.4f}")

    return results


def plot_convergence(results: Dict[str, Any], output_dir: Path):
    """Plot convergence curves for both methods across budgets."""
    budgets = list(results["k_only"].keys())
    n_budgets = len(budgets)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, budget in enumerate(sorted(budgets)):
        ax = axes[idx]
        hist_k = results["k_only"][budget]["convergence"]
        hist_kr = results["dynamic_kr"][budget]["convergence"]

        ax.plot(hist_k, "o-", label="K-only", alpha=0.7)
        ax.plot(hist_kr, "s-", label="Dynamic (K,R)", alpha=0.7)
        ax.set_xlabel("Generation")
        ax.set_ylabel("Fitness")
        ax.set_title(f"B = {budget} MB")
        ax.legend()
        ax.grid(True, alpha=0.3)

    if n_budgets < 6:
        for idx in range(n_budgets, 6):
            fig.delaxes(axes[idx])

    plt.tight_layout()
    plt.savefig(output_dir / "convergence_curves.png", dpi=150)
    logger.info(f"Saved convergence plot to {output_dir / 'convergence_curves.png'}")
    plt.close()


def plot_accuracy_comparison(results: Dict[str, Any], output_dir: Path):
    """Plot accuracy bar chart: K-only vs Dynamic KR across budgets."""
    budgets = sorted(results["k_only"].keys())
    acc_k = [results["k_only"][b]["accuracy"] for b in budgets]
    acc_kr = [results["dynamic_kr"][b]["accuracy"] for b in budgets]

    x = np.arange(len(budgets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, acc_k, width, label="K-only (basePaper)", alpha=0.8)
    ax.bar(x + width / 2, acc_kr, width, label="Dynamic (K,R)", alpha=0.8)

    ax.set_xlabel("Bandwidth Budget (MB)")
    ax.set_ylabel("Accuracy")
    ax.set_title("EMNIST: K-only vs Dynamic (K,R) Accuracy Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(b)}" for b in budgets])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_comparison.png", dpi=150)
    logger.info(f"Saved accuracy plot to {output_dir / 'accuracy_comparison.png'}")
    plt.close()


def save_table_csv(results: Dict[str, Any], output_dir: Path):
    """Save results table as CSV."""
    budgets = sorted(results["k_only"].keys())
    rows = []

    for budget in budgets:
        k_res = results["k_only"][budget]
        kr_res = results["dynamic_kr"][budget]
        rows.append({
            "Budget_MB": budget,
            "K_only_K_star": k_res["K_star"],
            "K_only_Accuracy": f"{k_res['accuracy']:.4f}",
            "K_only_Fitness": f"{k_res['fitness']:.4f}",
            "Dynamic_K_star": kr_res["K_star"],
            "Dynamic_R_star": kr_res["R_star"],
            "Dynamic_Accuracy": f"{kr_res['accuracy']:.4f}",
            "Dynamic_Fitness": f"{kr_res['fitness']:.4f}",
            "Accuracy_Gain": f"{(kr_res['accuracy'] - k_res['accuracy']):.4f}",
        })

    import csv

    csv_path = output_dir / "comparison_table.csv"
    with open(csv_path, "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Saved comparison table to {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare K-only vs (K,R) GA on EMNIST.")
    parser.add_argument(
        "--profile-k",
        type=Path,
        default="results/profiles/emnist_a_k.json",
        help="Path to A(K) profile JSON",
    )
    parser.add_argument(
        "--profile-kr",
        type=Path,
        default="results/profiles/emnist_a_kr.json",
        help="Path to A(K,R) profile JSON",
    )
    parser.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        default=[10, 50, 100, 400, 1000],
        help="Bandwidth budgets to test",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="results/comparison_k_vs_kr",
        help="Output directory for results",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading A(K) profile from {args.profile_k}")
    profile_k = load_profile_k(args.profile_k)
    logger.info(f"Loaded {len(profile_k)} K values")

    logger.info(f"Loading A(K,R) profile from {args.profile_kr}")
    profile_kr = load_profile_kr(args.profile_kr)
    logger.info(f"Loaded {len(profile_kr)} (K,R) cells")

    results = run_comparison(
        profile_k, profile_kr, args.budgets, seed=args.seed
    )

    output_json = args.output_dir / "comparison_results.json"
    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results JSON to {output_json}")

    plot_convergence(results, args.output_dir)
    plot_accuracy_comparison(results, args.output_dir)
    save_table_csv(results, args.output_dir)

    logger.info(f"Comparison complete. Results in {args.output_dir}")


if __name__ == "__main__":
    main()
