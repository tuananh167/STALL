"""Branch 1 Statistical Audit: Real Videos Misclassified as AI (False Positives).

Computes exact STALL scores, 95% Wilson & bootstrap confidence intervals,
6-band PCA whitened-energy profiles, confound controls (HD resolution,
brightness, nested OLS F-test), and boundary-condition checks across the
453 visually audited real clips (5 domains) compared against ComGenVid
(1,698 MSVD real + 3,400 Sora/VEO3 AI clips).

Usage (from repository root):
    python reports/scripts/analyze_branch1_stats.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.linalg import lstsq
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from stall import diff_vec, get_percentile_score, log_likelihood, whitening_transform

CATEGORIES = [
    "Doi_Chung_UCF101",
    "Mua_Roi",
    "Quang_Hoc_Duoi_Nuoc",
    "Phan_Chieu_Mat_Nuoc",
    "Quang_Hoc_Noi_Soi",
]

THR_YOUDEN = 0.0903
THR_CGV = 0.1637626559924652
THR_STRICT = 0.0500


def wilson_ci(k: int, n: int, z: float = 1.95996398454) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Cliff's delta effect size in [-1, 1]: P(X > Y) - P(X < Y)."""
    u, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(2.0 * u / (len(x) * len(y)) - 1.0)


def bootstrap_auc_ap(
    real_sc: np.ndarray, fake_sc: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict:
    """Stratified bootstrap 95% CI for ROC AUC and Average Precision."""
    y = np.r_[np.ones(len(real_sc), dtype=np.int8), np.zeros(len(fake_sc), dtype=np.int8)]
    s = np.r_[real_sc, fake_sc]
    auc0 = float(roc_auc_score(y, s))
    ap_r0 = float(average_precision_score(y, s))
    ap_f0 = float(average_precision_score(1 - y, -s))

    rng = np.random.RandomState(seed)
    nr, nf = len(real_sc), len(fake_sc)
    aucs = np.empty(n_boot, dtype=np.float64)
    aps_r = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ir = rng.randint(0, nr, size=nr)
        ifk = rng.randint(0, nf, size=nf)
        sb = np.r_[real_sc[ir], fake_sc[ifk]]
        aucs[b] = roc_auc_score(y, sb)
        aps_r[b] = average_precision_score(y, sb)

    return {
        "auc": auc0,
        "auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "ap_real_pos": ap_r0,
        "ap_real_ci95": [float(np.percentile(aps_r, 2.5)), float(np.percentile(aps_r, 97.5))],
        "ap_fake_pos": ap_f0,
    }


def extract_detailed_metrics(
    embs: np.ndarray,
    params: dict,
    pc_s: np.ndarray,
    pc_t: np.ndarray,
    calib_s_sorted: np.ndarray,
    calib_t_sorted: np.ndarray,
) -> pd.DataFrame:
    """Compute exact STALL scores, 6-band PCA energies, and motion diagnostics."""
    y_s = whitening_transform(embs, params["mu_spat"], params["W_spat"])[:, :, pc_s]
    spat_ll = log_likelihood(y_s)
    best_f = np.argmax(spat_ll, axis=1)
    spat_agg = spat_ll[np.arange(len(embs)), best_f]
    spat_pct = get_percentile_score(spat_agg, calib_s_sorted)

    y_s_best2 = (y_s[np.arange(len(embs)), best_f]) ** 2
    y_s_all2 = (y_s**2).mean(axis=1)

    diffs = diff_vec(embs)
    step_norms = np.linalg.norm(diffs, axis=-1)
    zero_mask = step_norms == 0
    safe_norms = np.where(zero_mask, 1.0, step_norms)
    dn = (diffs / safe_norms[..., None]).astype(np.float32)
    y_t = whitening_transform(dn, params["mu_temp"], params["W_temp"])[:, :, pc_t]
    temp_ll = log_likelihood(y_t)
    temp_ll[zero_mask] = np.inf

    sorted_tll = np.sort(temp_ll, axis=1)
    worst_p = np.argmin(temp_ll, axis=1)
    temp_min = sorted_tll[:, 0]
    temp_2nd = sorted_tll[:, 1]
    temp_med = np.nanmedian(np.where(np.isinf(temp_ll), np.nan, temp_ll), axis=1)

    temp_pct = get_percentile_score(temp_min, calib_t_sorted)
    temp_pct_2nd = get_percentile_score(temp_2nd, calib_t_sorted)
    temp_pct_med = get_percentile_score(temp_med, calib_t_sorted)

    y_t_worst2 = (y_t[np.arange(len(embs)), worst_p]) ** 2
    y_t_all2 = np.nanmean(np.where(zero_mask[..., None], np.nan, y_t**2), axis=1)

    frame_spread = np.linalg.norm(embs - embs.mean(axis=1, keepdims=True), axis=-1).mean(axis=1)

    out = {
        "spat_pct": spat_pct,
        "temp_pct": temp_pct,
        "temp_pct_2nd": temp_pct_2nd,
        "temp_pct_med": temp_pct_med,
        "final_score": 0.5 * (spat_pct + temp_pct),
        "spat_norm2_best": y_s_best2.sum(axis=1),
        "temp_norm2_worst": y_t_worst2.sum(axis=1),
        "frame_spread": frame_spread,
        "med_step_norm": np.median(step_norms, axis=1),
        "min_step_norm": np.min(step_norms, axis=1),
        "worst_step_norm": step_norms[np.arange(len(embs)), worst_p],
        "n_zero_pairs": zero_mask.sum(axis=1),
    }

    s_bands = [(0, 64), (64, 128), (128, 256), (256, 512), (512, 768), (768, 1024)]
    for a, b in s_bands:
        out[f"s_pc_{a+1}_{b}"] = y_s_best2[:, a:b].mean(axis=1)
        out[f"s_all_pc_{a+1}_{b}"] = y_s_all2[:, a:b].mean(axis=1)

    t_bands = [(0, 64), (64, 128), (128, 256), (256, 512), (512, 768), (768, 1023)]
    for a, b in t_bands:
        out[f"t_pc_{a+1}_{b}"] = y_t_worst2[:, a:b].mean(axis=1)
        out[f"t_all_pc_{a+1}_{b}"] = y_t_all2[:, a:b].mean(axis=1)

    return pd.DataFrame(out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Branch 1 (Real -> AI) statistical audit.")
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=REPO / "cache" / "embeddings" / "spatial_failure_bundle",
        help="Path to the 5-domain audited real embeddings bundle.",
    )
    p.add_argument(
        "--comgenvid-npz",
        type=Path,
        default=REPO / "cache" / "embeddings" / "comgenvid" / "comgenvid_2s_exact.npz",
        help="Path to exact 2s ComGenVid DINOv3 embeddings (.npz).",
    )
    p.add_argument(
        "--params",
        type=Path,
        default=REPO / "precomputed" / "stall_params_vatex_dino_v3.npz",
        help="Path to frozen STALL VATEX parameters (.npz).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "reports" / "data",
        help="Directory to write branch1_full_statistics.json and CSV.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    params = dict(np.load(args.params))
    calib_s_sorted = np.sort(np.max(params["calib_ll_spat"], axis=1))
    calib_t_sorted = np.sort(np.min(params["calib_ll_temp"], axis=1))

    pc_s = np.argsort(np.linalg.norm(params["W_spat"], axis=0))
    pc_t = np.argsort(np.linalg.norm(params["W_temp"], axis=0))

    cgv = np.load(args.comgenvid_npz, allow_pickle=False)
    cgv_df = extract_detailed_metrics(
        cgv["embeddings"], params, pc_s, pc_t, calib_s_sorted, calib_t_sorted
    )
    cgv_df["group"] = cgv["source_model"]
    cgv_df["subset"] = cgv["subset"]

    sora_fin = cgv_df.loc[cgv_df["group"] == "Sora", "final_score"].values
    veo3_fin = cgv_df.loc[cgv_df["group"] == "VEO3", "final_score"].values
    fakes_fin = np.r_[sora_fin, veo3_fin]
    fakes_spat = cgv_df.loc[cgv_df["subset"] == "annotated", "spat_pct"].values
    fakes_temp = cgv_df.loc[cgv_df["subset"] == "annotated", "temp_pct"].values
    msvd_fin = cgv_df.loc[cgv_df["group"] == "MSVD", "final_score"].values

    cat_dfs = []
    for cat in CATEGORIES:
        cdir = args.bundle_dir / cat
        npz = np.load(cdir / "embeddings_2s.npz", allow_pickle=False)
        meta_csv = pd.read_csv(cdir / "scores_stall_baseline.csv")
        det = extract_detailed_metrics(
            npz["embeddings"], params, pc_s, pc_t, calib_s_sorted, calib_t_sorted
        )
        max_d = float(np.max(np.abs(det["final_score"].values - meta_csv["final_score"].values)))
        assert max_d < 1e-4, f"Score mismatch in {cat}: {max_d}"
        det["id"] = npz["ids"]
        det["filename"] = npz["filenames"]
        det["group"] = cat
        for col in ["fps", "duration", "width", "height", "mean_luma"]:
            det[col] = meta_csv[col].values
        det["pixels"] = det["width"] * det["height"]
        det["aspect"] = det["width"] / np.maximum(det["height"], 1)
        cat_dfs.append(det)

    bundle_df = pd.concat(cat_dfs, ignore_index=True)
    bundle_df.to_csv(args.out_dir / "branch1_all453_detailed.csv", index=False)
    ucf_fin = bundle_df.loc[bundle_df["group"] == "Doi_Chung_UCF101", "final_score"].values

    # Section 1: Core Metrics, 95% CIs, and Hypothesis Tests
    sec1 = {}
    opt_df = bundle_df[
        bundle_df["group"].isin(
            ["Quang_Hoc_Duoi_Nuoc", "Phan_Chieu_Mat_Nuoc", "Quang_Hoc_Noi_Soi"]
        )
    ]
    eval_groups = (
        [(c, bundle_df[bundle_df["group"] == c]) for c in CATEGORIES]
        + [("Pooled_3_Optical", opt_df)]
        + [("Ref_ComGenVid_MSVD", cgv_df[cgv_df["group"] == "MSVD"])]
    )

    for gname, gdf in eval_groups:
        n = len(gdf)
        fn = gdf["final_score"].values
        sp = gdf["spat_pct"].values
        tp = gdf["temp_pct"].values

        k_y = int((fn < THR_YOUDEN).sum())
        k_c = int((fn < THR_CGV).sum())
        k_s = int((fn < THR_STRICT).sum())
        ci_y = wilson_ci(k_y, n)
        ci_c = wilson_ci(k_c, n)
        ci_s = wilson_ci(k_s, n)

        b_all = bootstrap_auc_ap(fn, fakes_fin, n_boot=2000, seed=42)
        b_sora = bootstrap_auc_ap(fn, sora_fin, n_boot=1000, seed=42)
        b_veo3 = bootstrap_auc_ap(fn, veo3_fin, n_boot=1000, seed=42)
        b_spat = bootstrap_auc_ap(sp, fakes_spat, n_boot=1000, seed=42)
        b_temp = bootstrap_auc_ap(tp, fakes_temp, n_boot=1000, seed=42)

        _, p_mwu_ucf = stats.mannwhitneyu(fn, ucf_fin, alternative="two-sided")
        cd_ucf = cliffs_delta(fn, ucf_fin)
        or_ucf, p_fish_ucf = stats.fisher_exact(
            [
                [k_y, n - k_y],
                [int((ucf_fin < THR_YOUDEN).sum()), len(ucf_fin) - int((ucf_fin < THR_YOUDEN).sum())],
            ]
        )

        _, p_mwu_msvd = stats.mannwhitneyu(fn, msvd_fin, alternative="two-sided")
        cd_msvd = cliffs_delta(fn, msvd_fin)
        or_msvd, p_fish_msvd = stats.fisher_exact(
            [
                [k_y, n - k_y],
                [int((msvd_fin < THR_YOUDEN).sum()), len(msvd_fin) - int((msvd_fin < THR_YOUDEN).sum())],
            ]
        )

        sec1[gname] = {
            "N": n,
            "final_med": float(np.median(fn)),
            "final_iqr": [float(np.percentile(fn, 25)), float(np.percentile(fn, 75))],
            "final_mean": float(np.mean(fn)),
            "final_sd": float(np.std(fn, ddof=1)),
            "spat_med": float(np.median(sp)),
            "temp_med": float(np.median(tp)),
            "fpr_youden": {"k": k_y, "pct": k_y / n * 100.0, "ci95": list(ci_y)},
            "fpr_cgv": {"k": k_c, "pct": k_c / n * 100.0, "ci95": list(ci_c)},
            "fpr_strict": {"k": k_s, "pct": k_s / n * 100.0, "ci95": list(ci_s)},
            "auc_vs_pooled": b_all,
            "auc_vs_sora": b_sora,
            "auc_vs_veo3": b_veo3,
            "spat_auc_vs_pooled": b_spat,
            "temp_auc_vs_pooled": b_temp,
            "vs_ucf101": {
                "mwu_p": float(p_mwu_ucf),
                "cliffs_delta": cd_ucf,
                "fisher_youden_p": float(p_fish_ucf),
                "odds_ratio": float(or_ucf),
            },
            "vs_msvd": {
                "mwu_p": float(p_mwu_msvd),
                "cliffs_delta": cd_msvd,
                "fisher_youden_p": float(p_fish_msvd),
                "odds_ratio": float(or_msvd),
            },
        }
        print(
            f"{gname:<21} N={n:>4} | med={np.median(fn):.3f} | "
            f"FPR@0.09={k_y/n*100:5.1f}% | AUC={b_all['auc']:.4f} "
            f"(S={b_spat['auc']:.3f}, T={b_temp['auc']:.3f})"
        )

    # Section 2: 6-Band Spatial & Temporal PCA Profiles
    s_cols = ["s_pc_1_64", "s_pc_65_128", "s_pc_129_256", "s_pc_257_512", "s_pc_513_768", "s_pc_769_1024"]
    t_cols = ["t_pc_1_64", "t_pc_65_128", "t_pc_129_256", "t_pc_257_512", "t_pc_513_768", "t_pc_769_1023"]
    sec2 = {}
    all_profile_groups = (
        [(c, bundle_df[bundle_df["group"] == c]) for c in CATEGORIES]
        + [
            ("MSVD", cgv_df[cgv_df["group"] == "MSVD"]),
            ("Sora", cgv_df[cgv_df["group"] == "Sora"]),
            ("VEO3", cgv_df[cgv_df["group"] == "VEO3"]),
        ]
    )
    for gname, gdf in all_profile_groups:
        s_vals = [float(gdf[c].mean()) for c in s_cols]
        t_vals = [float(gdf[c].mean()) for c in t_cols]
        tfail = gdf[gdf["temp_pct"] < 0.05]
        r2nd = float((tfail["temp_pct_2nd"] >= 0.20).mean() * 100) if len(tfail) > 0 else 0.0
        sec2[gname] = {
            "spatial_6band": dict(zip(s_cols, s_vals)),
            "temporal_6band": dict(zip(t_cols, t_vals)),
            "med_frame_spread": float(gdf["frame_spread"].median()),
            "med_step_norm": float(gdf["med_step_norm"].median()),
            "pct_temp_lt_005": float((gdf["temp_pct"] < 0.05).mean() * 100),
            "pct_spat_lt_005": float((gdf["spat_pct"] < 0.05).mean() * 100),
            "temp_2nd_rescue_pct": r2nd,
        }

    rho_s_tail, p_s_tail = stats.spearmanr(bundle_df["s_pc_769_1024"], bundle_df["spat_pct"])
    rho_t_tail, p_t_tail = stats.spearmanr(bundle_df["t_pc_769_1023"], bundle_df["temp_pct"])
    rho_st_fin, p_st_fin = stats.spearmanr(bundle_df["s_pc_769_1024"], bundle_df["final_score"])

    # Section 3: Confound Controls (Resolution, Brightness, FPS, Motion, Nested OLS)
    sec3 = {"per_category": {}, "resolution_matched_hd": {}, "brightness_matched": {}, "ols_rank_model": {}}
    for cat in CATEGORIES:
        sub = bundle_df[bundle_df["group"] == cat]
        corrs = {}
        for feat in ["pixels", "mean_luma", "fps", "frame_spread", "med_step_norm", "s_pc_769_1024", "t_pc_769_1023"]:
            if sub[feat].nunique() > 1:
                r, p = stats.spearmanr(sub[feat], sub["final_score"])
                corrs[feat] = {"rho": float(r), "p": float(p)}
            else:
                corrs[feat] = {"rho": None, "p": None}
        sec3["per_category"][cat] = {
            "med_width": int(sub["width"].median()),
            "med_height": int(sub["height"].median()),
            "pct_hd_ge720p": float((sub["height"] >= 720).mean() * 100),
            "med_luma": float(sub["mean_luma"].median()),
            "med_fps": float(sub["fps"].median()),
            "med_frame_spread": float(sub["frame_spread"].median()),
            "spearman_vs_final": corrs,
        }

    for cat in ["Mua_Roi", "Quang_Hoc_Duoi_Nuoc", "Phan_Chieu_Mat_Nuoc", "Quang_Hoc_Noi_Soi"]:
        sub = bundle_df[(bundle_df["group"] == cat) & (bundle_df["height"] >= 720)]
        if len(sub) >= 5:
            fn = sub["final_score"].values
            sec3["resolution_matched_hd"][cat] = {
                "n": int(len(sub)),
                "med_final": float(np.median(fn)),
                "fpr_youden": float((fn < THR_YOUDEN).mean() * 100),
                "fpr_cgv": float((fn < THR_CGV).mean() * 100),
                "pc_769_1024": float(sub["s_pc_769_1024"].mean()),
            }

    for cat in CATEGORIES:
        sub = bundle_df[(bundle_df["group"] == cat) & (bundle_df["mean_luma"] >= 90)]
        if len(sub) >= 5:
            fn = sub["final_score"].values
            sec3["brightness_matched"][cat] = {
                "n": int(len(sub)),
                "med_luma": float(sub["mean_luma"].median()),
                "med_final": float(np.median(fn)),
                "fpr_youden": float((fn < THR_YOUDEN).mean() * 100),
                "fpr_cgv": float((fn < THR_CGV).mean() * 100),
                "pc_769_1024": float(sub["s_pc_769_1024"].mean()),
            }

    y_reg = bundle_df["final_score"].values
    X_conf = np.column_stack(
        [
            np.ones(len(bundle_df)),
            np.log10(np.maximum(bundle_df["pixels"].values, 1)),
            bundle_df["mean_luma"].values / 255.0,
            bundle_df["fps"].values,
            bundle_df["frame_spread"].values,
        ]
    )
    X_dom = np.column_stack(
        [
            X_conf,
            (bundle_df["group"] == "Mua_Roi").astype(float).values,
            (bundle_df["group"] == "Quang_Hoc_Duoi_Nuoc").astype(float).values,
            (bundle_df["group"] == "Phan_Chieu_Mat_Nuoc").astype(float).values,
            (bundle_df["group"] == "Quang_Hoc_Noi_Soi").astype(float).values,
        ]
    )

    def r2_ols(X: np.ndarray, y: np.ndarray) -> float:
        beta, _, _, _ = lstsq(X, y, rcond=None)
        ss_res = np.sum((y - X @ beta) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1.0 - ss_res / ss_tot)

    r2_conf = r2_ols(X_conf, y_reg)
    r2_full = r2_ols(X_dom, y_reg)
    n_obs, p1, p2 = len(y_reg), X_conf.shape[1], X_dom.shape[1]
    f_stat = ((r2_full - r2_conf) / (p2 - p1)) / ((1.0 - r2_full) / (n_obs - p2))
    p_ftest = float(1.0 - stats.f.cdf(f_stat, p2 - p1, n_obs - p2))
    sec3["ols_rank_model"] = {
        "r2_confounds_only": r2_conf,
        "r2_confounds_plus_domain": r2_full,
        "delta_r2_domain": r2_full - r2_conf,
        "nested_F_stat": float(f_stat),
        "nested_F_p": p_ftest,
    }

    # Section 4: Puppetry (Mua_Roi) Boundary Condition
    mr = bundle_df[bundle_df["group"] == "Mua_Roi"]
    mr_fail = mr[mr["final_score"] < THR_YOUDEN]
    mr_pass = mr[mr["final_score"] >= THR_YOUDEN]
    _, p_luma_mr = stats.mannwhitneyu(mr_fail["mean_luma"], mr_pass["mean_luma"])
    _, p_tail_mr = stats.mannwhitneyu(mr_fail["s_pc_769_1024"], mr_pass["s_pc_769_1024"])
    sec4 = {
        "n_fail": int(len(mr_fail)),
        "n_pass": int(len(mr_pass)),
        "fail_med_luma": float(mr_fail["mean_luma"].median()),
        "pass_med_luma": float(mr_pass["mean_luma"].median()),
        "fail_med_spread": float(mr_fail["frame_spread"].median()),
        "pass_med_spread": float(mr_pass["frame_spread"].median()),
        "fail_pc769": float(mr_fail["s_pc_769_1024"].mean()),
        "pass_pc769": float(mr_pass["s_pc_769_1024"].mean()),
        "p_luma": float(p_luma_mr),
        "p_tail": float(p_tail_mr),
        "fail_clips": mr_fail[
            ["id", "spat_pct", "temp_pct", "final_score", "mean_luma", "s_pc_769_1024"]
        ].to_dict(orient="records"),
    }

    # Section 5: Per-Band Spatial AUC vs. 3,400 Sora+VEO3 AI clips
    sec5 = {}
    for gname, gdf in [(c, bundle_df[bundle_df["group"] == c]) for c in CATEGORIES] + [
        ("Pooled_3_Optical", opt_df)
    ]:
        row_auc = {}
        for col in s_cols:
            sc_r = -gdf[col].values
            sc_f = -cgv_df.loc[cgv_df["subset"] == "annotated", col].values
            row_auc[col] = float(
                roc_auc_score(np.r_[np.ones(len(sc_r)), np.zeros(len(sc_f))], np.r_[sc_r, sc_f])
            )
        sec5[gname] = row_auc

    full_out = {
        "thresholds": {"youden_comgenvid": THR_YOUDEN, "cgv_balanced": THR_CGV, "strict": THR_STRICT},
        "section1_core": sec1,
        "section2_eigenbands": sec2,
        "section2_spearman": {
            "spat_tail_vs_spat_pct": {"rho": float(rho_s_tail), "p": float(p_s_tail)},
            "temp_tail_vs_temp_pct": {"rho": float(rho_t_tail), "p": float(p_t_tail)},
            "spat_tail_vs_final": {"rho": float(rho_st_fin), "p": float(p_st_fin)},
        },
        "section3_confounds": sec3,
        "section4_muaroi_boundary": sec4,
        "section5_band_auc_vs_fakes": sec5,
    }
    out_json = args.out_dir / "branch1_full_statistics.json"
    out_json.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"Saved Branch 1 outputs -> {out_json}")


if __name__ == "__main__":
    main()
