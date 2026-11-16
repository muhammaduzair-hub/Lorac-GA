# M0.5: Dynamic (K, R) Comparison on EMNIST

Compare basePaper (K-only GA) vs dynamic (K,R) GA on EMNIST before moving to real LLM.

## Status

✅ **Complete**: GA extended to (K,R) search space, comparison infrastructure in place.

## Setup

### 1. Profile EMNIST (Prerequisites)

**M0**: A(K) profile (K-only accuracy curve)
```bash
python notebooks/03_m0_emnist.ipynb
# Outputs: results/profiles/emnist_a_k.json
```

**M3**: A(K,R) surface profile (full 2D grid)
```bash
python notebooks/02_m3_profile.ipynb --task emnist
# Outputs: results/profiles/emnist_a_kr.json
```

### 2. Run Comparison

**Option A: Jupyter Notebook** (interactive, with plots)
```bash
jupyter notebook notebooks/05_m0_5_emnist_compare_k_vs_kr.ipynb
```

**Option B: CLI Script** (batch processing)
```bash
python scripts/compare_k_vs_kr.py \
  --profile-k results/profiles/emnist_a_k.json \
  --profile-kr results/profiles/emnist_a_kr.json \
  --budgets 10 50 100 400 1000 \
  --output-dir results/comparison_k_vs_kr
```

## Outputs

- `convergence_curves.png` — fitness convergence per budget (K-only vs Dynamic KR)
- `accuracy_comparison.png` — bar chart of accuracy gains
- `comparison_table.csv` — detailed results (K*, R*, accuracy, fitness)
- `comparison_results.json` — full JSON dump

## What to Look For

| Metric | K-only | Dynamic (K,R) |
|--------|--------|---------------|
| Accuracy at B=100 | ? | ? |
| Accuracy at B=400 | ? | ? |
| Convergence speed | ? | ? |
| Selected K* range | 1–100 | 1–100 |
| Selected R* range | — | 4–16 |

**Hypothesis**: Dynamic (K,R) should maintain or improve accuracy vs K-only by trading off fewer clients (lower K) for richer adapters (higher R), staying within the same bandwidth budget.

## Next Steps

If **Dynamic (K,R) wins or ties** on EMNIST:
→ Move to **M1**: real LLM (DistilBERT/RoBERTa on GLUE text classification)

If K-only remains superior:
→ Debug: profile A(K,R) might be noisy or R variation doesn't help on EMNIST
