# ScientistTwo Variants Registry

Directed exploration of LoRaC-GA on LLM tasks. Each variant targets a specific hypothesis about why paper's GA might fail on GLUE.

## Variant Bank

| ID | Name | Mutation Type | Hypothesis | Status |
|-----|------|---------------|-----------|--------|
| v1 | Baseline | none | Reference (paper GA on GLUE) | — |
| v2 | Pareto Fitness | fitness | Multi-objective balances accuracy vs comm | — |
| v3 | Adaptive Mutation | operator | Adaptive p_m escapes LLM local optima | — |
| v4 | Tail Aggregation | aggregation | Tail-mean filters non-IID noise in A(K) | — |
| v5 | Combo (v3+v4) | combined | Synergy: exploration + noise filtering | — |

## Run Order

1. **v1_baseline** → Establish reference metrics + A(K) profile
2. **v2, v3, v4** (parallel) → Test single mutations independently
3. **v5** → Validate synergy if v3 + v4 both win
4. **Ablation** → Remove components from v5, measure impact

## Key Metrics (per variant)

- **A_final**: Accuracy at K* selected by GA
- **K_selected**: Optimal K found
- **Convergence**: Fitness improvement per generation
- **Comm_cost**: Total communication (B/C(K*))
- **vs_baseline**: Relative gain over v1

## Testing Checklist

```
[ ] v1 baseline runs cleanly, produces A(K) profile
[ ] v2 pareto: compare Pareto rank vs linear fitness
[ ] v3 adaptive: check mutation rate schedule & early exploration
[ ] v4 tail: compare tail_rounds=5 vs full_mean A(K)
[ ] v5 combo: verify synergy (not just linear average of gains)
[ ] Ablation: remove p_m adaptation from v5 → accuracy drop?
[ ] Ablation: remove tail aggregation from v5 → accuracy drop?
```

## Output Files (per variant)

```
results/variants/
├── v1_baseline/
│   ├── config.yaml
│   ├── profiler_A_K.json          # A(K) curve
│   ├── ga_search_budget_100.json   # GA trace for B=100
│   ├── metrics_summary.csv         # All budgets
│   └── fitness_over_gen.png
├── v2_pareto_fitness/
│   ├── ...
```

## Comparing Variants

Python script (to be created): `scripts/compare_variants.py`

```bash
python scripts/compare_variants.py \
  --variants v1_baseline v2_pareto v3_adaptive v4_tail v5_combo \
  --metric accuracy \
  --output results/variants/comparison_table.csv
```

Generates:
- LaTeX table (methods section)
- Accuracy vs K plots (all variants overlaid)
- Ablation bar chart
