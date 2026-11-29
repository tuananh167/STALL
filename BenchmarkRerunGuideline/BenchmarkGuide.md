# Benchmark Guide

- **Working Directory:** `./`
- **Environment Variables:**
  - `PYTHONHASHSEED` = `42`

## Commands (Run Strictly in Order)

1. `./.venv/Scripts/python.exe reports/scripts/analyze_branch1_stats.py --bundle-dir ./cache/embeddings/spatial_failure_bundle --comgenvid-npz ./cache/embeddings/comgenvid/comgenvid_2s_exact.npz --params ./precomputed/stall_params_vatex_dino_v3.npz --out-dir ./reports/data`
2. `./.venv/Scripts/python.exe reports/scripts/analyze_branch2_stats.py --params ./precomputed/stall_params_vatex_dino_v3.npz --comgenvid-dir ./cache/embeddings/comgenvid --vf-emb-dir ./embeddings_2s --vf-scores-csv ./scores_2s.csv --b1-csv ./reports/data/branch1_all453_detailed.csv --out-dir ./reports/data`
3. `./.venv/Scripts/python.exe reports/scripts/evaluate_stall_plus_k.py`
4. `./.venv/Scripts/python.exe reports/scripts/generate_all_figures.py --data-dir ./reports/data --out-dir ./reports/figures`
