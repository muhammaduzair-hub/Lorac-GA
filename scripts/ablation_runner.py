#!/usr/bin/env python3
"""Ablation runner: measure component importance by removal.

For best variant, disable each mutation component and rerun GA.
Compare accuracy/fitness drop to quantify importance.

Usage:
    python scripts/ablation_runner.py \
      --variant v5_combo_adaptive_tail \
      --budget 100 \
      --components fitness aggregation operator
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import yaml
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def load_variant_config(variant_name: str) -> Dict[str, Any]:
    """Load variant YAML."""
    variant_path = Path(f"configs/variants/{variant_name}.yaml")
    if not variant_path.exists():
        raise FileNotFoundError(f"Variant config not found: {variant_path}")

    with open(variant_path) as f:
        variant = yaml.safe_load(f)

    # Load base configs
    base_ga_path = Path(f"configs/{variant['base_ga_config']}")
    base_fl_path = Path(f"configs/{variant['base_fl_config']}")

    with open(base_ga_path) as f:
        base_ga = yaml.safe_load(f)

    with open(base_fl_path) as f:
        base_fl = yaml.safe_load(f)

    merged_ga = {**base_ga, **(variant.get("ga_overrides") or {})}
    return {"variant": variant, "ga": merged_ga, "fl": base_fl}


def disable_component(config: Dict[str, Any], component: str) -> Dict[str, Any]:
    """Disable one mutation component."""
    config_copy = json.loads(json.dumps(config))
    config_copy["variant"]["mutation_targets"][component] = False
    return config_copy


def run_ablation_ga(config: Dict[str, Any], budget_mb: int, variant_id: str) -> Dict:
    """Run GA with modified config."""
    from src.fl.profiler import profile_AKr
    from src.ga.search import ga_search_k
    from src.ga.fitness import interpolate_accuracy, efficiency

    output_dir = Path(f"results/variants/{variant_id}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run profiling
    cfg = OmegaConf.create(config["fl"])
    cfg.output_dir = str(output_dir / "profile_ablation")

    K_sweep = config["variant"]["test_config"]["K_sweep_for_profiling"]
    result = profile_AKr(
        cfg=cfg,
        K_values=K_sweep,
        r_values=[config["fl"].get("r", 8)],
        seeds=[config["fl"].get("seed", 42)],
        surface_path=output_dir / "profiler_A_K_ablation.json",
    )

    # Extract profile
    surface = result.get("surface", [])
    profile_dict = {}
    for cell in surface:
        K = int(cell["K"])
        acc = float(cell["acc_mean"])
        profile_dict[K] = acc

    # Build fitness function
    fitness_type = config["ga"].get("fitness", {}).get("type", "linear_min")
    S = config["fl"].get("target_S_mb", 0.0833)
    R = config["fl"].get("R", 10)

    A = interpolate_accuracy(profile_dict)

    if fitness_type == "linear_min":
        fitness_fn = lambda K: min(A(K), efficiency(K, budget_mb, R, S))
    else:
        fitness_fn = lambda K: min(A(K), efficiency(K, budget_mb, R, S))

    # Run GA
    ga_cfg = config["ga"]
    result = ga_search_k(
        fitness_fn=fitness_fn,
        K_min=1,
        K_max=config["fl"].get("K_max", 100),
        population_size=ga_cfg["population_size"],
        generations=ga_cfg["generations"],
        p_c=ga_cfg["p_c"],
        p_m=ga_cfg["p_m"],
        elitism=ga_cfg.get("elitism", 0.1),
        tournament_size=ga_cfg.get("tournament_size", 3),
        seed=config["fl"].get("seed", 42),
    )

    return {
        "K_final": int(result.K_star),
        "fitness_final": float(result.fitness),
        "accuracy_final": float(profile_dict.get(result.K_star, 0.0)),
    }


def main():
    parser = argparse.ArgumentParser(description="Run ablation analysis")
    parser.add_argument("--variant", required=True, help="Best variant (e.g., v5_combo)")
    parser.add_argument("--budget", type=int, default=100, help="Budget to ablate on")
    parser.add_argument(
        "--components",
        nargs="+",
        default=["fitness", "aggregation", "operator"],
        help="Components to disable",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    # Load baseline (full variant)
    config = load_variant_config(args.variant)
    baseline = run_ablation_ga(config, args.budget, args.variant)

    logger.info(f"\n{'='*60}")
    logger.info(f"BASELINE ({args.variant})")
    logger.info(f"  K* = {baseline['K_final']}")
    logger.info(f"  Accuracy = {baseline['accuracy_final']:.4f}")
    logger.info(f"  Fitness = {baseline['fitness_final']:.4f}")
    logger.info(f"{'='*60}")

    # Ablate each component
    ablation_results = {"baseline": baseline}

    for component in args.components:
        logger.info(f"\n[ABLATION] Disabling: {component}")

        config_ablated = disable_component(config, component)
        try:
            result = run_ablation_ga(config_ablated, args.budget, f"{args.variant}_no_{component}")
            ablation_results[component] = result

            acc_drop = baseline["accuracy_final"] - result["accuracy_final"]
            fit_drop = baseline["fitness_final"] - result["fitness_final"]

            logger.info(f"  K* = {result['K_final']}")
            logger.info(f"  Accuracy = {result['accuracy_final']:.4f} (drop: {acc_drop:.4f})")
            logger.info(f"  Fitness = {result['fitness_final']:.4f} (drop: {fit_drop:.4f})")
        except Exception as e:
            logger.error(f"Ablation failed: {e}", exc_info=True)

    # Save ablation results
    output_file = Path(f"results/variants/{args.variant}/ablation_results.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Compute importance scores (accuracy drop)
    importance = {}
    for component in args.components:
        if component in ablation_results:
            drop = (
                baseline["accuracy_final"]
                - ablation_results[component]["accuracy_final"]
            )
            importance[component] = float(drop)

    with open(output_file, "w") as f:
        json.dump(
            {
                "baseline": baseline,
                "ablations": ablation_results,
                "importance": importance,
            },
            f,
            indent=2,
        )

    logger.info(f"\nAblation results saved: {output_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
