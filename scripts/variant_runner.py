#!/usr/bin/env python3
"""ScientistTwo Variant Test Runner.

Load variant config, apply mutations to base GA, run profiling + GA search,
log metrics for comparison.

Usage:
    python scripts/variant_runner.py --variant v1_baseline --budget 100
    python scripts/variant_runner.py --variant v3_adaptive_mutation --all-budgets
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Dict

import yaml
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def load_variant_config(variant_name: str) -> Dict[str, Any]:
    """Load variant YAML and merge with base configs."""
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

    # Merge: variant overrides base
    merged_ga = {**base_ga, **(variant.get("ga_overrides") or {})}
    merged_config = {
        "variant": variant,
        "ga": merged_ga,
        "fl": base_fl,
    }

    return merged_config


def apply_mutations(config: Dict[str, Any]) -> Dict[str, Any]:
    """Apply variant mutations to merged config."""
    variant = config["variant"]

    # Apply fitness mutation
    if variant["mutation_targets"]["fitness"]:
        config["ga"]["fitness"] = variant["fitness"]

    # Apply aggregation mutation
    if variant["mutation_targets"]["A_K_aggregation"]:
        config["fl"]["accuracy_aggregation"] = variant["accuracy_aggregation"]

    # Apply operator mutations (mutation rate, type)
    if variant["mutation_targets"]["mutation_operator"]:
        config["ga"]["operators"] = variant["operators"]

    # Apply encoding mutation
    if variant["mutation_targets"]["K_encoding"]:
        config["ga"]["encoding"] = variant["encoding"]

    return config


def build_fitness_fn(
    profile: Dict[int, float],
    budget_mb: float,
    R: int,
    S: float,
    fitness_type: str = "linear_min",
) -> Callable[[int], float]:
    """Build fitness function from profiled A(K) and budget."""
    from src.ga.fitness import interpolate_accuracy, efficiency

    A = interpolate_accuracy(profile)

    if fitness_type == "linear_min":
        return lambda K: min(A(K), efficiency(K, budget_mb, R, S))
    elif fitness_type == "pareto":
        # Pareto: weighted sum
        acc_w = 0.6
        return lambda K: acc_w * A(K) + (1 - acc_w) * min(efficiency(K, budget_mb, R, S), 1.0)
    elif fitness_type == "weighted_min":
        alpha = 0.7
        return lambda K: alpha * A(K) + (1 - alpha) * efficiency(K, budget_mb, R, S)
    else:
        raise ValueError(f"Unknown fitness type: {fitness_type}")


def run_profiling(config: Dict[str, Any], budget_mb: int) -> Dict[int, float]:
    """Run A(K) profiling for this variant."""
    from src.fl.profiler import profile_AKr

    variant_id = config["variant"]["variant_id"]
    output_dir = Path(f"{config['variant']['output']['variant_dir']}/{variant_id}")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[PROFILING] {variant_id} for budget {budget_mb} MB")
    K_sweep = config["variant"]["test_config"]["K_sweep_for_profiling"]
    logger.info(f"  K sweep: {K_sweep}")

    # Build OmegaConf config from merged FL config
    cfg = OmegaConf.create(config["fl"])
    cfg.output_dir = str(output_dir / "profile")

    # Run profiler
    result = profile_AKr(
        cfg=cfg,
        K_values=K_sweep,
        r_values=[config["fl"].get("r", 8)],
        seeds=[config["fl"].get("seed", 42)],
        surface_path=output_dir / "profiler_A_K.json",
    )

    # Extract profile: A(K) as dict
    surface = result.get("surface", [])
    profile_dict = {}
    for cell in surface:
        K = int(cell["K"])
        acc = float(cell["acc_mean"])
        profile_dict[K] = acc
        logger.info(f"  A({K}) = {acc:.4f}")

    # Save profile
    profile_file = output_dir / "profile_AK_dict.json"
    with open(profile_file, "w") as f:
        json.dump(profile_dict, f, indent=2)

    logger.info(f"Profile saved: {profile_file}")
    return profile_dict


def run_ga_search(
    config: Dict[str, Any],
    budget_mb: int,
    profile: Dict[int, float],
) -> Dict[str, Any]:
    """Run GA search using profiled A(K)."""
    from src.ga.search import ga_search_k

    variant_id = config["variant"]["variant_id"]
    output_dir = Path(f"{config['variant']['output']['variant_dir']}/{variant_id}")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[GA SEARCH] {variant_id} for budget {budget_mb} MB")

    ga_cfg = config["ga"]
    logger.info(f"  Population: {ga_cfg['population_size']}")
    logger.info(f"  Generations: {ga_cfg['generations']}")

    # Determine fitness type from config
    fitness_type = config["ga"].get("fitness", {}).get("type", "linear_min")

    # Build fitness function
    S = config["fl"].get("target_S_mb", 0.0833)
    R = config["fl"].get("R", 10)

    fitness_fn = build_fitness_fn(profile, budget_mb, R, S, fitness_type)

    # Run GA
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

    # Package results
    ga_results = {
        "K_final": int(result.K_star),
        "fitness_final": float(result.fitness),
        "accuracy_final": float(profile.get(result.K_star, 0.0)),
        "comm_cost": float(R * result.K_star * S),
        "generations": len(result.history),
        "fitness_history": [float(f) for f in result.history],
        "budget_mb": budget_mb,
        "variant_id": variant_id,
    }

    logger.info(f"  K* = {ga_results['K_final']}")
    logger.info(f"  Fitness = {ga_results['fitness_final']:.4f}")
    logger.info(f"  Accuracy @ K* = {ga_results['accuracy_final']:.4f}")
    logger.info(f"  Comm cost = {ga_results['comm_cost']:.1f} MB")

    # Save results
    ga_file = output_dir / f"ga_search_budget_{budget_mb}.json"
    with open(ga_file, "w") as f:
        json.dump(ga_results, f, indent=2)

    logger.info(f"GA results saved: {ga_file}")
    return ga_results


def save_config(config: Dict[str, Any], variant_id: str) -> None:
    """Save applied config to variant output dir for reproducibility."""
    output_dir = Path(f"{config['variant']['output']['variant_dir']}/{variant_id}")
    output_dir.mkdir(parents=True, exist_ok=True)

    config_out = output_dir / "config_applied.yaml"
    with open(config_out, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    logger.info(f"Applied config saved: {config_out}")


def main():
    parser = argparse.ArgumentParser(description="Run ScientistTwo variant test")
    parser.add_argument("--variant", required=True, help="Variant name (e.g., v1_baseline)")
    parser.add_argument("--budget", type=int, help="Single budget (MB) to test")
    parser.add_argument("--all-budgets", action="store_true", help="Test all budgets from config")
    parser.add_argument("--dry-run", action="store_true", help="Print config, don't run")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    # Load and apply variant
    config = load_variant_config(args.variant)
    config = apply_mutations(config)

    variant_id = config["variant"]["variant_id"]
    logger.info(f"Loaded variant: {variant_id} ({config['variant']['variant_name']})")
    logger.info(f"Hypothesis: {config['variant']['hypothesis']}")

    if args.dry_run:
        logger.info("DRY RUN: Config loaded, not running experiments")
        print(json.dumps(config, indent=2, default=str))
        return 0

    # Save applied config
    save_config(config, variant_id)

    # Determine budgets to test
    budgets = []
    if args.all_budgets:
        budgets = config["variant"]["test_config"]["budgets_mb"]
    elif args.budget:
        budgets = [args.budget]
    else:
        logger.error("Specify --budget or --all-budgets")
        return 1

    # Run profiling + GA for each budget
    for budget_mb in budgets:
        logger.info(f"\n{'='*60}")
        logger.info(f"Testing {variant_id} with budget B={budget_mb} MB")
        logger.info(f"{'='*60}")

        try:
            profile = run_profiling(config, budget_mb)
            run_ga_search(config, budget_mb, profile)
        except Exception as e:
            logger.error(f"Budget {budget_mb} failed: {e}", exc_info=True)
            continue

    logger.info(
        f"\nVariant {variant_id} complete. "
        f"Results in {config['variant']['output']['variant_dir']}/{variant_id}/"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
