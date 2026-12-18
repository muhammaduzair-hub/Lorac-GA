# ScientistTwo Quick Start

**Status**: Fully integrated. All scripts functional + wired to profiler & GA.

---

## What's Built

**Pipeline**: Variant YAML → Load + Apply Mutations → Profile A(K) → GA Search → Compare → Ablate

### Files
- **Configs**: `configs/variant_template.yaml`, `configs/variants/v1-v5`
- **Scripts**: `scripts/variant_runner.py`, `scripts/compare_variants.py`, `scripts/ablation_runner.py`
- **Docs**: `docs/SCIENTISTTWO_SETUP.md` (full reference)

---

## Quick Commands

### 1. Test One Variant (Dry Run)
```bash
python scripts/variant_runner.py --variant v1_baseline --budget 100 --dry-run
```

### 2. Run Baseline (v1)
```bash
python scripts/variant_runner.py --variant v1_baseline --budget 100
```

### 3. Run All Variants (All Budgets)
```bash
for v in v1_baseline v2_pareto_fitness v3_adaptive_mutation v4_tail_aggregation v5_combo_adaptive_tail; do
  echo "Running $v..."
  python scripts/variant_runner.py --variant $v --all-budgets
done
```

### 4. Compare Results
```bash
python scripts/compare_variants.py \
  --variants v1_baseline v2_pareto_fitness v3_adaptive_mutation v4_tail_aggregation v5_combo_adaptive_tail \
  --budgets 10 50 100 400 1000 \
  --output-dir results/variants \
  --latex --plots
```

**Outputs**:
- `results/variants/comparison_summary.csv`
- `results/variants/comparison_summary.tex` (methods table)
- `results/variants/accuracy_comparison.png`
- `results/variants/fitness_convergence_budget_*.png`

### 5. Ablate Winner
```bash
python scripts/ablation_runner.py \
  --variant v5_combo_adaptive_tail \
  --budget 100 \
  --components fitness aggregation operator
```

**Output**: `results/variants/v5_combo_adaptive_tail/ablation_results.json`

---

## Variant Overview

| ID  | Name | Mutation | Hypothesis |
|-----|------|----------|-----------|
| v1  | Baseline | none | Reference (paper GA) |
| v2  | Pareto Fitness | fitness | Multi-objective fitness |
| v3  | Adaptive Mutation | operator | Adaptive p_m decay |
| v4  | Tail Aggregation | aggregation | Noise-filtered A(K) |
| v5  | Combo (v3+v4) | combined | Synergy test |

---

## Integration Points

**Profiling** (`run_profiling`):
```python
from src.fl.profiler import profile_AKr
result = profile_AKr(cfg, K_values, r_values, seeds)
```

**GA Search** (`run_ga_search`):
```python
from src.ga.search import ga_search_k
result = ga_search_k(fitness_fn, K_min, K_max, ...)
```

**Fitness Function** (`build_fitness_fn`):
```python
from src.ga.fitness import interpolate_accuracy, efficiency
fitness_fn = build_fitness_fn(profile, budget_mb, R, S, fitness_type)
```

All integrated. Ready to run on Colab/local.

---

## Directory Structure

```
results/variants/
├── v1_baseline/
│   ├── config_applied.yaml
│   ├── profile/
│   │   ├── cells/K{K}_r{r}_s{seed}/  (checkpoints)
│   │   └── A_Kr_surface.json
│   ├── profiler_A_K.json
│   ├── profile_AK_dict.json           (extracted A(K))
│   └── ga_search_budget_100.json
├── v2_pareto_fitness/
│   └── ...
└── comparison_summary.csv             (all variants)
```

---

## Expected Metrics

Per variant, per budget:

| Metric | Example |
|--------|---------|
| K* (selected) | 8 |
| Accuracy @ K* | 0.82 |
| Fitness | 0.75 |
| Comm cost (MB) | 667 |
| Generations to convergence | 25 |

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `FileNotFoundError: variant config` | Ensure `configs/variants/v*.yaml` exist |
| Profiler OOM on T4 | Reduce K_sweep density or batch_size in fl config |
| GA takes forever | Check fitness_fn is callable, K_max reasonable |
| Missing results | Run variant_runner.py first; check output_dir |

---

## Next Steps (Thesis)

1. **Run v1**: Establish baseline A(K) + K* for budget scenarios
2. **Run v2–v4**: Test individual mutations (parallel OK)
3. **Compare**: LaTeX table + plots for methods section
4. **Run v5**: Test synergy if v3 OR v4 show gains
5. **Ablate v5**: If v5 wins, measure component importance
6. **Write**: Use tables + plots in results section

---

## Reference

Full docs: [docs/SCIENTISTTWO_SETUP.md](docs/SCIENTISTTWO_SETUP.md)

ScientistTwo paper: https://arxiv.org/abs/2609.19644
