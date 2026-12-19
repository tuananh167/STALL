# Benchmark Guide

- **Working Directory:** `./`
- **Environment Variables:**
  - `PYTHONHASHSEED` = `42`

## Commands (Run Strictly in Order)

1. `./.venv/Scripts/python.exe reports/scripts/analyze_branch1_stats.py --bundle-dir ./cache/embeddings/spatial_failure_bundle --comgenvid-npz ./cache/embeddings/comgenvid/comgenvid_2s_exact.npz --params ./precomputed/stall_params_vatex_dino_v3.npz --out-dir ./reports/data`
2. `./.venv/Scripts/python.exe reports/scripts/analyze_branch2_stats.py --params ./precomputed/stall_params_vatex_dino_v3.npz --comgenvid-dir ./cache/embeddings/comgenvid --vf-emb-dir ./embeddings_2s --vf-scores-csv ./scores_2s.csv --b1-csv ./reports/data/branch1_all453_detailed.csv --out-dir ./reports/data`
3. `./.venv/Scripts/python.exe reports/scripts/evaluate_stall_plus_k.py`
4. `./.venv/Scripts/python.exe reports/scripts/generate_all_figures.py --data-dir ./reports/data --out-dir ./reports/figures`
5. `./.venv/Scripts/python.exe reports/scripts/phase1_endoscopy_crop_ablation.py`
6. `./.venv/Scripts/python.exe reports/scripts/phase1_full_ols_covariates.py`
7. `./.venv/Scripts/python.exe reports/scripts/phase1_matched_optical_ai.py`
8. `[MISSING - HUMAN FILL]`
9. `./.venv/Scripts/python.exe reports/scripts/phase1_pixel_robustness.py`
10. `python reports/scripts/colab_phase1e_genvideo.py --work-dir /content/genvideo_work --drive-out /content/drive/MyDrive/STALL_GenVideo --max-real 2500`
11. Copy `/content/drive/MyDrive/STALL_GenVideo/phase1_genvideo_evaluation.json` from Google Drive to `./reports/data/phase1_genvideo_evaluation.json`
12. `./.venv/Scripts/python.exe reports/scripts/plot_phase1_summary.py`
13. `./.venv/Scripts/python.exe reports/scripts/phase2_prototype_screening.py`
14. `./.venv/Scripts/python.exe reports/scripts/phase2_deep_diagnostics.py`
15. `./.venv/Scripts/python.exe reports/scripts/phase2_probit_and_mog_eval.py`
16. `./.venv/Scripts/python.exe reports/scripts/phase2_final_ablation_and_tests.py`
