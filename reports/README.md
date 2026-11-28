# STALL Findings & Improvement Report — Data, Figures, and Reproducible Scripts

This directory holds all statistical tables, diagnostic figures, and portable Python scripts backing the main report ([STALL_Findings_Report.md](../STALL_Findings_Report.md)) and its two archived branch appendices ([B1_Report.md](../B1_Report.md) and [B2_Report.md](../B2_Report.md)).

## Folder Layout

- `data/` — Complete statistical outputs and clip-level score tables used to build every table and chart:
  - `branch1_full_statistics.json` & `branch1_all453_detailed.csv`: Full metrics across all 453 visually audited real videos (5 domains) vs. 3,400 Sora & VEO3 clips.
  - `branch2_full_statistics.json` & `branch2_comgenvid_detailed.csv`: Full metrics across 27,773 AI videos (12 generators) vs. 5,778 real benchmark clips plus white-box spectral & motion diagnostics.
  - `improvement_validation_results.json`: Full 34,004-video comparative benchmark of Official STALL, `ShrinkLog`, `ShrinkPct`, One-Sided STALL+K, and True Two-Sided 4D **STALL+K** across all 10 VideoFeedback generators, all 5 Branch 1 domains, paired bootstrap 95% CIs, reverse-blind DiDeMo+Panda70M calibration swap, adversarial attacks, and static-real false-alarm audits.
- `figures/` — All 11 plain-English diagnostic figures embedded in `STALL_Findings_Report.md` (PNG, 180 DPI, compact PDF-friendly proportions).
- `scripts/` — Self-contained, repository-relative Python scripts:
  - `analyze_branch1_stats.py`: Recomputes `reports/data/branch1_*` from the audited 5-domain embeddings (`Nqhieu517/stall-spatial-optical-embeddings`) and exact 2s ComGenVid embeddings.
  - `analyze_branch2_stats.py`: Recomputes `reports/data/branch2_*` from ComGenVid 2s embeddings, VideoFeedback `embeddings_2s/`, and frozen VATEX STALL parameters.
  - `evaluate_stall_plus_k.py`: Implements and compares Official STALL, `ShrinkLog`, `ShrinkPct`, One-Sided STALL+K, and True Two-Sided **STALL+K** across all 34,004 videos, static-real stress tests, reverse-blind calibration swap, and adversarial attacks, outputting `reports/data/improvement_validation_results.json`.
  - `generate_all_figures.py`: Regenerates all 11 figures in `reports/figures/` directly from `reports/data/` (CPU-only, no external downloads needed).

## Quick Reproduction

Run from the repository root using the project Python environment:

```bash
# Regenerate all 11 figures directly from reports/data/ (fast, CPU-only)
python reports/scripts/generate_all_figures.py

# Re-run STALL+K proof-of-effectiveness validation across all 34,004 videos
python reports/scripts/evaluate_stall_plus_k.py

# Recompute Branch 1 & Branch 2 statistical JSON/CSV tables from local caches
python reports/scripts/analyze_branch1_stats.py
python reports/scripts/analyze_branch2_stats.py
```
