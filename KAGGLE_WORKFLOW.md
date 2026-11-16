# Kaggle Workflow: Profile EMNIST (K and K,R), Push Results, Compare Locally

Train M0 (A(K)) and M3 (A(K,R)) on Kaggle, push profiles to GitHub, compare on Mac.

## Step 1: Clone on Kaggle

Create new Kaggle Notebook:
```bash
!git clone https://github.com/YOUR_USER/lorac-ga-implementation.git /kaggle/working/repo
%cd /kaggle/working/repo
```

Mount Google Drive (for checkpoints/logs if needed):
```python
from google.colab import drive
drive.mount('/content/drive')  # In Colab; Kaggle uses /kaggle/input and /kaggle/working
```

## Step 2: Install Dependencies

```bash
!pip install -q -r requirements.txt
```

## Step 3: Run M0 Profiler (A(K))

In Kaggle cell:
```python
%run notebooks/03_m0_emnist.ipynb
```

Or execute key cells:
```python
import torch
from src.fl.profiler import profile_accuracy_grid

# Profile A(K) on EMNIST
A_K = profile_accuracy_grid(
    K_values=[1, 5, 10, 20, 50, 100],
    r_values=[8],  # Fixed R=8 for K-only
    seeds=[42],
    dataset_name="emnist",
    surface_path="results/profiles/emnist_a_k.json"
)
```

**Output**: `results/profiles/emnist_a_k.json`

## Step 4: Run M3 Profiler (A(K,R))

In Kaggle cell:
```python
from src.fl.profiler import profile_accuracy_grid

# Profile A(K,R) surface on EMNIST
A_KR = profile_accuracy_grid(
    K_values=[1, 5, 10, 20, 50, 100],
    r_values=[4, 8, 12, 16],
    seeds=[42],
    dataset_name="emnist",
    surface_path="results/profiles/emnist_a_kr.json"
)
```

**Output**: `results/profiles/emnist_a_kr.json`

⚠️ **Warning**: M3 may take 2–3 hours. If timeout (~12h limit), split grid:
- Run K subset first, then another notebook for remaining K values
- Merge JSONs manually

## Step 5: Commit and Push Results

In Kaggle notebook terminal:
```bash
cd /kaggle/working/repo

git config user.email "your@email.com"
git config user.name "Your Name"

git add results/profiles/emnist_a_k.json
git add results/profiles/emnist_a_kr.json

git commit -m "results(m0.5): EMNIST A(K) and A(K,R) profiles from Kaggle"

git push origin main
```

Or use GitHub token (if needed for auth):
```bash
git remote set-url origin https://YOUR_TOKEN@github.com/YOUR_USER/lorac-ga-implementation.git
git push origin main
```

## Step 6: Verify on GitHub

Check: https://github.com/YOUR_USER/lorac-ga-implementation/tree/main/results/profiles/

Files should appear:
- `emnist_a_k.json` (~2–10 KB)
- `emnist_a_kr.json` (~5–50 KB)

## Step 7: Compare Locally (Mac)

On your Mac:
```bash
git pull origin main

python scripts/compare_k_vs_kr.py \
  --profile-k results/profiles/emnist_a_k.json \
  --profile-kr results/profiles/emnist_a_kr.json \
  --budgets 10 50 100 400 1000 \
  --output-dir results/comparison_k_vs_kr
```

Or use notebook:
```bash
jupyter notebook notebooks/05_m0_5_emnist_compare_k_vs_kr.ipynb
```

**Outputs**:
- `convergence_curves.png`
- `accuracy_comparison.png`
- `comparison_table.csv`
- `comparison_results.json`

## Troubleshooting

**Kaggle timeout (>12h)**:
- Split A(K,R) grid across 2–3 notebooks
- Save intermediate JSON, then merge: `python scripts/merge_profiles.py`

**Git auth fails**:
- Use GitHub CLI token: `gh auth login`
- Or use SSH keys in Kaggle

**Profile JSON format**:
```json
{
  "1": 0.72,
  "5": 0.78,
  "10": 0.82
}
```

For 2D:
```json
{
  "[1, 8]": 0.72,
  "[5, 8]": 0.78,
  "[1, 16]": 0.74
}
```
