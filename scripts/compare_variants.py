#!/usr/bin/env python3
"""Compare ScientistTwo variants.

Load results from each variant, compute metrics, generate:
  - Summary table (LaTeX + CSV)
  - Plots (accuracy vs K, fitness over generation)
  - Winner selection

Usage:
    python scripts/compare_variants.py \
      --variants v1_baseline v2_pareto v3_adaptive v4_tail v5_combo \
      --budgets 100 \
      --output-dir results/variants \
      --latex --plots
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


def load_variant_results(variant_id: str, budget_mb: int) -> Dict:
    """Load GA results for a variant."""
    variant_dir = Path(f"results/variants/{variant_id}")

    results = {}

    # Load GA search results
    ga_file = variant_dir / f"ga_search_budget_{budget_mb}.json"
    if ga_file.exists():
        with open(ga_file) as f:
            results["ga_search"] = json.load(f)
    else:
        logger.warning(f"GA results not found: {ga_file}")

    return results


def extract_metrics(variant_id: str, results: Dict, budget_mb: int) -> Dict:
    """Extract key metrics for comparison."""
    ga = results.get("ga_search", {})

    metrics = {
        "variant_id": variant_id,
        "budget_mb": budget_mb,
        "K_selected": ga.get("K_final", None),
        "accuracy_final": ga.get("accuracy_final", None),
        "fitness_final": ga.get("fitness_final", None),
        "comm_cost": ga.get("comm_cost", None),
        "generations": ga.get("generations", None),
    }

    return metrics


def build_comparison_table(variants: List[str], budgets: List[int]) -> pd.DataFrame:
    """Build comparison DataFrame across variants and budgets."""
    rows = []

    for budget in budgets:
        for variant_id in variants:
            try:
                results = load_variant_results(variant_id, budget)
                metrics = extract_metrics(variant_id, results, budget)
                rows.append(metrics)
            except Exception as e:
                logger.warning(f"Skipping {variant_id} B={budget}: {e}")

    df = pd.DataFrame(rows)
    return df


def write_latex_table(df: pd.DataFrame, output_file: Path) -> None:
    """Write comparison table as LaTeX."""
    # Aggregate by variant (mean across budgets)
    agg_df = df.groupby("variant_id")[
        ["accuracy_final", "K_selected", "comm_cost", "fitness_final"]
    ].mean()

    agg_df.columns = ["Accuracy", "K*", "Comm (MB)", "Fitness"]

    latex_str = agg_df.to_latex(
        float_format=lambda x: f"{x:.4f}" if x < 1 else f"{x:.2f}",
    )

    with open(output_file, "w") as f:
        f.write(latex_str)

    logger.info(f"LaTeX table: {output_file}")


def plot_fitness_convergence(
    variant_ids: List[str], budget_mb: int, output_dir: Path
) -> None:
    """Plot fitness convergence for all variants."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))

    for vid in variant_ids:
        try:
            results = load_variant_results(vid, budget_mb)
            ga = results.get("ga_search", {})

            history = ga.get("fitness_history", [])

            if history:
                plt.plot(range(len(history)), history, marker="o", label=vid, alpha=0.8)
        except Exception as e:
            logger.warning(f"Skipping fitness plot for {vid}: {e}")

    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.title(f"GA Convergence (Budget={budget_mb} MB)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    out_file = output_dir / f"fitness_convergence_budget_{budget_mb}.png"
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    logger.info(f"Convergence plot saved: {out_file}")
    plt.close()


def plot_accuracy_comparison(df: pd.DataFrame, output_dir: Path) -> None:
    """Plot accuracy comparison across variants."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Group by variant, mean accuracy
    agg = df.groupby("variant_id")["accuracy_final"].mean().sort_values(ascending=False)

    plt.figure(figsize=(10, 6))
    plt.barh(agg.index, agg.values, color="steelblue")
    plt.xlabel("Accuracy")
    plt.title("Average Accuracy by Variant")
    plt.grid(True, axis="x", alpha=0.3)

    out_file = output_dir / "accuracy_comparison.png"
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    logger.info(f"Accuracy plot saved: {out_file}")
    plt.close()


def select_winner(df: pd.DataFrame) -> Tuple[str, float]:
    """Select best variant by accuracy."""
    best_idx = df["accuracy_final"].idxmax()
    best_variant = df.loc[best_idx, "variant_id"]
    best_acc = df.loc[best_idx, "accuracy_final"]
    return best_variant, best_acc


def main():
    parser = argparse.ArgumentParser(description="Compare ScientistTwo variants")
    parser.add_argument(
        "--variants", nargs="+", required=True, help="Variant IDs to compare"
    )
    parser.add_argument(
        "--budgets", type=int, nargs="+", default=[100], help="Budgets to include"
    )
    parser.add_argument("--output-dir", default="results/variants", help="Output directory")
    parser.add_argument("--latex", action="store_true", help="Generate LaTeX table")
    parser.add_argument("--plots", action="store_true", help="Generate comparison plots")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Comparing variants: {args.variants}")

    # Build comparison table
    df = build_comparison_table(args.variants, args.budgets)

    if df.empty:
        logger.error("No results found. Run variants first with variant_runner.py")
        return 1

    # Save CSV
    csv_file = output_dir / "comparison_summary.csv"
    df.to_csv(csv_file, index=False)
    logger.info(f"Comparison table: {csv_file}")

    # LaTeX table
    if args.latex:
        latex_file = output_dir / "comparison_summary.tex"
        write_latex_table(df, latex_file)

    # Plots
    if args.plots:
        for budget in args.budgets:
            plot_fitness_convergence(args.variants, budget, output_dir)
        plot_accuracy_comparison(df, output_dir)

    # Summary
    try:
        best_var, best_acc = select_winner(df)
        logger.info(f"\n{'='*60}")
        logger.info(f"Winner: {best_var} (accuracy: {best_acc:.4f})")
        logger.info(f"{'='*60}")
    except Exception as e:
        logger.warning(f"Could not determine winner: {e}")

    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
