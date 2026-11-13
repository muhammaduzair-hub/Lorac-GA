# ScientistTwo Setup for LoRaC-GA Thesis

**Goal**: Systematically explore GA variants to improve K-selection on LLMs vs. baseline EMNIST paper.

## Overview

ScientistTwo applied here = **Directed multi-variant testing loop**:

```
Variant Spec (YAML)
     ↓
Load + Apply Mutations
     ↓
Profile A(K)
     ↓
Run GA Search
     ↓
Collect Metrics
     ↓
Compare & Analyze
     ↓
Ablate Winner
     ↓
Draft Methods + Results
```

## Setup Structure

```
configs/
├── variant_template.yaml          # Template with all knobs
├── variants/
│   ├── VARIANTS_REGISTRY.md       # Overview + checklist
│   ├── v1_baseline.yaml           # Paper baseline
│   ├── v2_pareto_fitness.yaml     # Multi-objective fitness
│   ├── v3_adaptive_mutation.yaml  # Adaptive mutation rate
│   ├── v4_tail_aggregation.yaml   # Noise filtering
│   └── v5_combo_adaptive_tail.yaml # Synergy test

scripts/
├── variant_runner.py              # Load variant, run profiling + GA
├── compare_variants.py            # Generate comparison table + plots
└── ablation_runner.py             # (to be created) Component removal

results/
├── variants/
│   ├── v1_baseline/
│   │   ├── config_applied.yaml
│   │   ├── profiler_A_K.json
│   │   ├── ga_search_budget_100.json
│   │   └── metrics_summary.csv
│   ├── v2_pareto_fitness/
│   │   └── ...
│   └── comparison_summary.csv     # All variants
```

## Running the Pipeline

### 1. Single Variant Test

```bash
# Dry run (print config)
python scripts/variant_runner.py --variant v1_baseline --budget 100 --dry-run

# Run profiling + GA for budget B=100 MB
python scripts/variant_runner.py --variant v1_baseline --budget 100

# Run all budgets in variant config
python scripts/variant_runner.py --variant v1_baseline --all-budgets
```

### 2. Batch Run (All Variants)

```bash
# Serial: run each variant sequentially
for v in v1_baseline v2_pareto_fitness v3_adaptive_mutation v4_tail_aggregation v5_combo_adaptive_tail; do
  python scripts/variant_runner.py --variant $v --all-budgets
done
```

### 3. Compare Variants

```bash
python scripts/compare_variants.py \
  --variants v1_baseline v2_pareto_fitness v3_adaptive_mutation v4_tail_aggregation v5_combo_adaptive_tail \
  --budgets 10 50 100 400 1000 \
  --output-dir results/variants \
  --latex \
  --plots
```

Outputs:
- `results/variants/comparison_summary.csv`
- `results/variants/comparison_summary.tex` (LaTeX table)
- `results/variants/accuracy_vs_K_budget_*.png` (plots)

### 4. Ablation Analysis (Optional)

Once winner identified (e.g., v5):

```bash
python scripts/ablation_runner.py \
  --variant v5_combo_adaptive_tail \
  --budget 100 \
  --remove-components fitness aggregation operator
```

## Variant Specifications

### v1_baseline
- **Mutation**: None
- **Hypothesis**: Stock LoRaC-GA from paper; reference
- **Expected**: Establishes floor for v2–v5

### v2_pareto_fitness
- **Mutation**: Fitness function
- **Change**: Linear `f(K) = min(A(K), B/C(K))` → Pareto front
- **Hypothesis**: Pareto balances accuracy + comm; explores both objectives
- **Test**: Does Pareto find K* not dominated by linear?

### v3_adaptive_mutation
- **Mutation**: Mutation operator
- **Change**: Fixed `p_m=0.2` → Adaptive decay from 0.3 to 0.05
- **Hypothesis**: LLM A(K) landscape is rugged; adaptive `p_m` helps explore then converge
- **Test**: Does early exploration improve convergence on GLUE?

### v4_tail_aggregation
- **Mutation**: Accuracy aggregation
- **Change**: `A(K) = mean(all rounds)` → `A(K) = mean(last 5 rounds)`
- **Hypothesis**: Non-IID training has high variance; tail filters noise
- **Test**: Does tail-mean stabilize A(K) profile?

### v5_combo_adaptive_tail
- **Mutation**: Combined (v3 + v4)
- **Hypothesis**: Synergy: noise + exploration stagnation both hurt GA
- **Test**: Does v5 > v3 + v4?

## Metrics Tracked

Per variant, per budget:

| Metric | Description |
|--------|-------------|
| `K_selected` | Optimal K found by GA |
| `accuracy_final` | Model accuracy at K* |
| `accuracy_vs_baseline` | Relative gain vs v1 (%) |
| `fitness_final` | GA fitness at convergence |
| `comm_cost` | Total communication used |
| `generations_to_convergence` | Fitness plateau (early stop) |

## Output Format

### Profiler Results
```json
{
  "K_values": [1, 2, 3, ..., 100],
  "accuracies": [0.72, 0.75, 0.78, ..., 0.81],
  "comm_costs": [10, 20, 30, ..., 8333]
}
```

### GA Search Results
```json
{
  "K_final": 8,
  "accuracy_final": 0.82,
  "fitness_final": 0.75,
  "comm_cost": 667,
  "generations": 25,
  "population_history": [
    {"gen": 0, "best_K": 10, "best_fitness": 0.60},
    {"gen": 1, "best_K": 9, "best_fitness": 0.65},
    ...
  ]
}
```

## Timeline

| Week | Task |
|------|------|
| W1 | Set up configs (done), validate v1 baseline on GLUE |
| W2 | Run v2, v3, v4 (parallel) |
| W3 | Compare results, identify winner, prepare ablation |
| W4 | Ablation on winner; finalize methods + results section |

## For Thesis Writing

Once variants complete:

```bash
python scripts/compare_variants.py ... --latex
```

Generates **Methods section snippet**:
```latex
\subsection{GA Variants}
  [Hypothesis for each variant]
  [Results table: variant | K* | accuracy]
```

**Results section**:
```latex
\subsection{Comparison}
  [Plots: A(K) overlaid, fitness convergence]
  [Winner: v5 achieves X% improvement over baseline]
```

## Reproducibility

- Every variant config saved: `results/variants/{variant_id}/config_applied.yaml`
- Seed fixed: `seed: 42` in all configs
- Checkpoints: GA population saved per generation
- Logs: Full test output timestamped

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `FileNotFoundError: variant config` | Check configs/variants/ has `.yaml` files |
| `No results found` | Run variant_runner.py first; ensure output_dir matches |
| Variant hangs | Check Colab timeout; save checkpoint intermediate |
| OOM on T4 | Reduce K_sweep density or batch_size in fl config |

## Next: Implement Integration Points

- [ ] `variant_runner.py`: Wire `run_profiling()` → `src.fl.server`
- [ ] `variant_runner.py`: Wire `run_ga_search()` → `src.ga.search`
- [ ] `compare_variants.py`: Implement LaTeX table generation
- [ ] Create `ablation_runner.py` (remove components, rerun GA)
- [ ] Integrate checkpoint loading for resumable runs

---

**Reference**: ScientistTwo paper (https://arxiv.org/abs/2609.19644)
