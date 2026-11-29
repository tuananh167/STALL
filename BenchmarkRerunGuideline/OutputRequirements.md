# Output Requirements

Additional auxiliary files generated during execution (logs, checkpoints, plots, metadata) are allowed alongside the required files below.

## Mandatory Output Files

- `./reports/data/branch1_full_statistics.json` — valid non-empty JSON covering Branch 1 (Real → AI optical false alarms) with keys `thresholds`, `section1_core`, `section2_eigenbands`, `section2_spearman`, `section3_confounds`, `section4_muaroi_boundary`, `section5_band_auc_vs_fakes`
- `./reports/data/branch1_all453_detailed.csv` — non-empty CSV (453 rows, 49 columns) with per-clip Branch 1 STALL scores, 6-band PCA energies, motion metrics, and confound columns (`spat_pct`, `temp_pct`, `final_score`, `s_pc_1_64`..`s_pc_769_1024`, `t_pc_1_64`..`t_pc_769_1023`, `id`, `filename`, `group`, `fps`, `duration`, `width`, `height`, `mean_luma`, `pixels`, `aspect`)
- `./reports/data/branch2_full_statistics.json` — valid non-empty JSON covering Branch 2 (AI → Real evasion & spectral fragility across 12 generators) with keys `thresholds`, `section1_fnr_overview`, `section2_evasion_anatomy`, `section3_aggregation_and_cherrypick`, `section4_signatures_and_metadata`, `section5_window_and_spectral_bound`
- `./reports/data/branch2_comgenvid_detailed.csv` — non-empty CSV (5,098 rows, 43 columns) with per-clip ComGenVid STALL scores, 6-band PCA energies, kinematic features, and `archetype_00903` labels (`subset`, `source_model`, `spat_pct`, `temp_pct`, `final_score`, `med_step_norm`, `step_norm_cv`, `dir_coherence`, `frame_spread`, `s_pc_769_1024`, `t_pc_769_1023`, `archetype_00903`)
- `./reports/data/improvement_validation_results.json` — valid non-empty JSON covering the 34,004-video comparative benchmark (Official STALL, FrozenPatch, ShrinkLog, ShrinkPct, One-Sided, Two-Sided STALL+K) with keys `method`, `vatex_npz_keys`, `kin_cov_condition_number_msvd`, `goldilocks_medians`, `natural_zero_frac_audit`, `configs`, `static_real_risk`, `videofeedback_per_model`, `paired_bootstrap`, `reverse_blind_calib_vf_real`
- `./reports/figures/unified_fig0_dual_failure_overview.png` — non-empty PNG (180 DPI) plotting dual-direction score overlap and three collision zones in `(Spatial PC 769-1024, Temporal PC 769-1023)`
- `./reports/figures/branch1_fig1_roc_and_fpr.png` — non-empty PNG (180 DPI) plotting Branch 1 ROC curves and false-alarm rates across 5 audited real domains
- `./reports/figures/branch1_fig2_spatial_temporal_scatter.png` — non-empty PNG (180 DPI) plotting Branch 1 spatial-vs-temporal score scatter and per-branch ROC AUC
- `./reports/figures/branch1_fig3_6band_pca_profiles.png` — non-empty PNG (180 DPI) plotting Branch 1 6-band spatial and temporal PCA energy profiles vs. Sora and VEO3
- `./reports/figures/branch1_fig4_confound_controls.png` — non-empty PNG (180 DPI) plotting Branch 1 brightness/HD confound controls and PC 769-1024 rank correlation
- `./reports/figures/branch2_fig1_fnr_and_12generators.png` — non-empty PNG (180 DPI) plotting Branch 2 FNR across 12 AI generators and FNR-vs-FPR branch-fusion tradeoff
- `./reports/figures/branch2_fig2_evasion_archetypes_and_fusion.png` — non-empty PNG (180 DPI) plotting Branch 2 evasion archetypes (Type A/B/C1/C2) across ComGenVid and VideoFeedback
- `./reports/figures/branch2_fig3_spectral_and_kinematic_signatures.png` — non-empty PNG (180 DPI) plotting Branch 2 6-band mimicry of high-scoring evaders and residual kinematic ROC AUCs
- `./reports/figures/branch2_fig4_spectral_duality_and_perturbation.png` — non-empty PNG (180 DPI) plotting VATEX variance share vs. 498.8x weight boost and white-box tail-damping FNR/AUC curves
- `./reports/figures/improvement_fig10_stall_plus_k.png` — non-empty PNG (180 DPI) plotting real-camera Goldilocks motion band and 4-way ROC AUC comparison (Official, ShrinkLog, One-Sided, Two-Sided STALL+K)
- `./reports/figures/improvement_fig11_vf_and_static_risk.png` — non-empty PNG (180 DPI) plotting per-generator blind VideoFeedback delta AUC across all 10 models and static/slow-camera real FPR audit
- `./B1_Report.md` — non-empty Markdown report covering Branch 1 (Real → AI optical false alarms, 453 clips) with Sections 1–7, statistical tables, and embedded `branch1_fig1..4.png`
- `./B2_Report.md` — non-empty Markdown report covering Branch 2 (AI → Real evasion & spectral fragility, 27,773 AI clips) with Sections 1–7, statistical tables, and embedded `branch2_fig1..4.png`
- `./STALL_Findings_Report.md` — non-empty unified Markdown report covering Branches 1 & 2, white-box proof, and STALL+K comparative validation/tradeoffs with Sections 1–8 and all 11 embedded figures
