"""Branch 2 Statistical & White-Box Audit: AI Videos Missed as Real (False Negatives).

Analyzes 27,773 AI videos across 12 generative models (3,400 Sora & VEO3 clips
from ComGenVid + 24,373 clips from 10 VideoFeedback generators) against real
benchmarks (1,698 MSVD + 4,080 DiDeMo/Panda70M) and the 33,976-video VATEX
calibration set. Includes:
  1. Miss rates across 12 AI models at standard, 10%, and 5% real false-alarm cutoffs
  2. Evasion archetypes (Type A/B/C) and counterfactual branch-combining ablation
  3. Exact VATEX-recalibrated aggregation ablation and zero-diff frame audit
  4. 6-band PCA profiles, discarded motion clues, and metadata stratification
  5. 1s vs. 2s window instability and white-box tail-damping perturbation bound

Usage (from repository root):
    python reports/scripts/analyze_branch2_stats.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from stall import STALL, diff_normalized_embeddings, diff_vec, get_percentile_score, log_likelihood


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (float(max(0.0, center - half) * 100.0), float(min(1.0, center + half) * 100.0))


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    u, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float((2.0 * u) / (len(x) * len(y)) - 1.0)


def bootstrap_auc(real_scores: np.ndarray, fake_scores: np.ndarray, B: int = 2000, seed: int = 42) -> dict:
    rng = np.random.RandomState(seed)
    y = np.r_[np.ones(len(real_scores)), np.zeros(len(fake_scores))]
    s = np.r_[real_scores, fake_scores]
    auc_pt = float(roc_auc_score(y, s))
    ap_pt = float(average_precision_score(y, s))
    aucs = np.empty(B, dtype=np.float64)
    n_r, n_f = len(real_scores), len(fake_scores)
    for b in range(B):
        ir = rng.randint(0, n_r, size=n_r)
        ifa = rng.randint(0, n_f, size=n_f)
        aucs[b] = roc_auc_score(y, np.r_[real_scores[ir], fake_scores[ifa]])
    return {
        "auc": auc_pt,
        "auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "ap_real_pos": ap_pt,
    }


def fnr_block(scores: np.ndarray, thr: float) -> dict:
    k = int(np.sum(scores >= thr))
    n = int(len(scores))
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "pct": float(100.0 * k / n), "ci95": [lo, hi]}


def fnr_at_fixed_real_fpr(
    real_scores: np.ndarray,
    fake_scores: np.ndarray,
    target_fpr: float,
    B: int = 2000,
    seed: int = 42,
) -> dict:
    tau = float(np.quantile(real_scores, target_fpr))
    actual_real_fpr = float(100.0 * np.mean(real_scores < tau))
    k = int(np.sum(fake_scores >= tau))
    n = int(len(fake_scores))
    pct = float(100.0 * k / n) if n > 0 else 0.0
    rng = np.random.RandomState(seed)
    n_r = len(real_scores)
    boot_fnrs = np.empty(B, dtype=np.float64)
    for b in range(B):
        real_b = real_scores[rng.randint(0, n_r, size=n_r)]
        fake_b = fake_scores[rng.randint(0, n, size=n)]
        tau_b = np.quantile(real_b, target_fpr)
        boot_fnrs[b] = 100.0 * np.mean(fake_b >= tau_b)
    lo, hi = float(np.percentile(boot_fnrs, 2.5)), float(np.percentile(boot_fnrs, 97.5))
    return {
        "k": k,
        "n": n,
        "pct": pct,
        "ci95": [lo, hi],
        "ci95_method": "stratified_two_sample_bootstrap",
        "threshold": tau,
        "actual_real_fpr_pct": actual_real_fpr,
    }


def load_pt_float32(path: Path) -> np.ndarray:
    """Read contiguous float32 [T, 1024] tensor directly from a PyTorch zip .pt file."""
    with zipfile.ZipFile(path, "r") as z:
        data_name = next(n for n in z.namelist() if n.endswith("/data/0") or n == "data/0")
        raw = z.read(data_name)
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 1024)


def score_videofeedback_2s(
    emb_root: Path, scores_csv: Path, params: dict, order_s: np.ndarray
) -> pd.DataFrame:
    """Compute exact per-branch STALL scores & PCA band energies for 28,453 VideoFeedback 2s clips."""
    w_spat_raw = params["W_spat"]
    mu_spat_raw = params["mu_spat"]
    w_temp_raw = params["W_temp"]
    mu_temp_raw = params["mu_temp"]
    calib_s_sorted = np.sort(np.max(params["calib_ll_spat"], axis=1))
    calib_t_sorted = np.sort(np.min(params["calib_ll_temp"], axis=1))

    with scores_csv.open(encoding="utf-8") as f:
        ref_rows = list(csv.DictReader(f))

    rows_out = []
    batch_embs = []
    batch_meta = []

    def flush() -> None:
        if not batch_embs:
            return
        embs = np.stack(batch_embs, axis=0)
        y_spat = np.matmul(embs - mu_spat_raw, w_spat_raw)
        spat_ll = log_likelihood(y_spat)
        best_idx = np.argmax(spat_ll, axis=1)
        spat_agg = spat_ll[np.arange(len(embs)), best_idx]
        spat_pct = get_percentile_score(spat_agg, calib_s_sorted)

        y_best = y_spat[np.arange(len(embs)), best_idx][:, order_s]
        y2 = y_best**2
        e_head = y2[:, :64].mean(axis=1)
        e_mid = y2[:, 64:512].mean(axis=1)
        e_tail = y2[:, 512:].mean(axis=1)

        diffs = embs[:, 1:, :] - embs[:, :-1, :]
        norms = np.linalg.norm(diffs, axis=-1, keepdims=True)
        zero_mask = norms[..., 0] == 0
        safe_norms = np.where(norms == 0, 1.0, norms)
        diff_normed = (diffs / safe_norms).astype(np.float32)
        y_temp = np.matmul(diff_normed - mu_temp_raw, w_temp_raw)
        temp_ll = log_likelihood(y_temp)
        temp_ll[zero_mask] = np.inf
        temp_pct = get_percentile_score(np.min(temp_ll, axis=1), calib_t_sorted)
        all_static = np.all(np.isinf(temp_ll), axis=1)
        fin = np.where(all_static, spat_pct, 0.5 * (spat_pct + temp_pct))

        for i, m in enumerate(batch_meta):
            rows_out.append(
                {
                    "subset": m["subset"],
                    "source_model": m["source_model"],
                    "filename": m["filename"],
                    "spat_pct": float(spat_pct[i]),
                    "temp_pct": float(temp_pct[i]),
                    "final_score": float(fin[i]),
                    "pc_1_64": float(e_head[i]),
                    "pc_65_512": float(e_mid[i]),
                    "pc_513_1024": float(e_tail[i]),
                }
            )
        batch_embs.clear()
        batch_meta.clear()

    for r in ref_rows:
        stem = Path(r["filename"]).stem
        pt_path = emb_root / r["subset"] / r["source_model"] / f"{stem}_2s.pt"
        if not pt_path.exists():
            continue
        batch_embs.append(load_pt_float32(pt_path))
        batch_meta.append(r)
        if len(batch_embs) >= 512:
            flush()
    flush()
    return pd.DataFrame(rows_out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Branch 2 (AI -> Real) statistical & white-box audit.")
    p.add_argument("--params", type=Path, default=REPO / "precomputed" / "stall_params_vatex_dino_v3.npz")
    p.add_argument("--comgenvid-dir", type=Path, default=REPO / "cache" / "embeddings" / "comgenvid")
    p.add_argument("--vf-emb-dir", type=Path, default=REPO / "embeddings_2s")
    p.add_argument("--vf-scores-csv", type=Path, default=REPO / "scores_2s.csv")
    p.add_argument(
        "--vf-precomputed-csv",
        type=Path,
        default=None,
        help="Optional precomputed CSV with VideoFeedback spat_pct/temp_pct/PCA bands to skip .pt reading.",
    )
    p.add_argument(
        "--b1-csv",
        type=Path,
        default=REPO / "reports" / "data" / "branch1_all453_detailed.csv",
        help="Branch 1 CSV used for cross-branch fusion tradeoff verification.",
    )
    p.add_argument("--out-dir", type=Path, default=REPO / "reports" / "data")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading STALL VATEX parameters and ComGenVid embeddings...")
    params = dict(np.load(args.params))
    detector = STALL("cpu", params, load_dino=False)

    W_spat = params["W_spat"].astype(np.float32)
    mu_spat = params["mu_spat"].astype(np.float32)
    W_temp = params["W_temp"].astype(np.float32)
    mu_temp = params["mu_temp"].astype(np.float32)
    calib_ll_spat = params["calib_ll_spat"].astype(np.float64)
    calib_ll_temp = params["calib_ll_temp"].astype(np.float64)

    inv_w_s = np.sum(W_spat.astype(np.float64) ** 2, axis=0)
    order_s = np.argsort(inv_w_s)
    inv_w_s_sorted = inv_w_s[order_s]
    lam_s_reg_sorted = 1.0 / inv_w_s_sorted
    lam_s_raw_sorted = np.maximum(lam_s_reg_sorted - 1e-5, 0.0)
    W_spat_sorted = W_spat[:, order_s]
    V_spat_sorted = (W_spat_sorted.astype(np.float64) * np.sqrt(lam_s_reg_sorted)[None, :]).astype(np.float32)

    inv_w_t = np.sum(W_temp.astype(np.float64) ** 2, axis=0)
    order_t = np.argsort(inv_w_t)
    inv_w_t_sorted = inv_w_t[order_t]
    lam_t_reg_sorted = 1.0 / inv_w_t_sorted
    lam_t_raw_sorted = np.maximum(lam_t_reg_sorted - 1e-5, 0.0)
    W_temp_sorted = W_temp[:, order_t]

    cgv_npz = np.load(args.comgenvid_dir / "comgenvid_2s_exact.npz", allow_pickle=False)
    embs_cgv = cgv_npz["embeddings"].astype(np.float32)
    subsets = cgv_npz["subset"]
    models = cgv_npz["source_model"]
    filenames = cgv_npz["filename"]
    file_names = cgv_npz["file_name"]

    meta_rows = {}
    with (args.comgenvid_dir / "metadata.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            meta_rows[rec["file_name"]] = rec

    out = detector._scores_from_embs(embs_cgv)
    spat_ll, temp_ll = out["spat_ll"], out["temp_ll"]
    spat_agg, temp_agg = out["spat_ll_agg"], out["temp_ll_agg"]
    spat_pct, temp_pct = out["spat_percentile"], out["temp_percentile"]
    final_score = out["final_score"]

    raw_diffs = diff_vec(embs_cgv)
    step_norms = np.linalg.norm(raw_diffs, axis=-1)
    zero_diff_counts = np.sum(step_norms == 0.0, axis=1)
    tiny_diff_counts = np.sum(step_norms < 1e-3, axis=1)

    centroids = embs_cgv.mean(axis=1, keepdims=True)
    frame_spread = np.mean(np.linalg.norm(embs_cgv - centroids, axis=-1), axis=1)
    med_step_norm = np.median(step_norms, axis=1)
    mean_step_norm = np.mean(step_norms, axis=1)
    max_step_norm = np.max(step_norms, axis=1)
    min_step_norm = np.min(step_norms, axis=1)
    step_norm_cv = np.std(step_norms, axis=1) / np.maximum(mean_step_norm, 1e-8)

    u_diffs = diff_normalized_embeddings(embs_cgv)
    dir_cos = np.sum(u_diffs[:, 1:, :] * u_diffs[:, :-1, :], axis=-1)
    valid_pairs = (step_norms[:, 1:] > 0.0) & (step_norms[:, :-1] > 0.0)
    mean_dir_coherence = np.where(
        valid_pairs.sum(axis=1) > 0,
        np.sum(np.where(valid_pairs, dir_cos, 0.0), axis=1) / np.maximum(valid_pairs.sum(axis=1), 1),
        1.0,
    )

    arange_n = np.arange(len(embs_cgv))
    w_s_best2 = ((embs_cgv[arange_n, np.argmax(spat_ll, axis=1), :] - mu_spat) @ W_spat_sorted) ** 2
    w_t_worst2 = ((u_diffs[arange_n, np.argmin(temp_ll, axis=1), :] - mu_temp) @ W_temp_sorted) ** 2

    S_BANDS = [
        ("s_pc_1_64", 0, 64),
        ("s_pc_65_128", 64, 128),
        ("s_pc_129_256", 128, 256),
        ("s_pc_257_512", 256, 512),
        ("s_pc_513_768", 512, 768),
        ("s_pc_769_1024", 768, 1024),
    ]
    T_BANDS = [
        ("t_pc_1_64", 0, 64),
        ("t_pc_65_128", 64, 128),
        ("t_pc_129_256", 128, 256),
        ("t_pc_257_512", 256, 512),
        ("t_pc_513_768", 512, 768),
        ("t_pc_769_1023", 768, 1023),
    ]

    calib_s_flat_sorted = np.sort(calib_ll_spat.ravel())
    frame_spat_pct = get_percentile_score(spat_ll.ravel(), calib_s_flat_sorted).reshape(spat_ll.shape)
    frac_frames_spat_lt005 = np.mean(frame_spat_pct < 0.05, axis=1)
    spat_ll_max_minus_med = np.max(spat_ll, axis=1) - np.median(spat_ll, axis=1)
    spat_ll_max_minus_min = np.max(spat_ll, axis=1) - np.min(spat_ll, axis=1)
    spat_pct_median_frame = np.median(frame_spat_pct, axis=1)
    spat_pct_min_frame = np.min(frame_spat_pct, axis=1)

    rows = []
    for i in range(len(embs_cgv)):
        m = meta_rows.get(str(file_names[i]), {})
        row = {
            "subset": str(subsets[i]),
            "source_model": str(models[i]),
            "filename": str(filenames[i]),
            "file_name": str(file_names[i]),
            "width": int(m.get("width", 0)),
            "height": int(m.get("height", 0)),
            "aspect_ratio": str(m.get("aspect_ratio", "")),
            "duration_seconds": float(m.get("duration_seconds", np.nan)),
            "fps": float(m.get("fps", np.nan)),
            "spat_ll_agg": float(spat_agg[i]),
            "temp_ll_agg": float(temp_agg[i]),
            "spat_pct": float(spat_pct[i]),
            "temp_pct": float(temp_pct[i]),
            "final_score": float(final_score[i]),
            "frame_spread": float(frame_spread[i]),
            "med_step_norm": float(med_step_norm[i]),
            "mean_step_norm": float(mean_step_norm[i]),
            "max_step_norm": float(max_step_norm[i]),
            "min_step_norm": float(min_step_norm[i]),
            "step_norm_cv": float(step_norm_cv[i]),
            "dir_coherence": float(mean_dir_coherence[i]),
            "zero_diff_count": int(zero_diff_counts[i]),
            "tiny_diff_count": int(tiny_diff_counts[i]),
            "spat_ll_max_minus_med": float(spat_ll_max_minus_med[i]),
            "spat_ll_max_minus_min": float(spat_ll_max_minus_min[i]),
            "frac_frames_spat_lt005": float(frac_frames_spat_lt005[i]),
            "spat_pct_median_frame": float(spat_pct_median_frame[i]),
            "spat_pct_min_frame": float(spat_pct_min_frame[i]),
        }
        for name, a, b in S_BANDS:
            row[name] = float(np.mean(w_s_best2[i, a:b]))
        for name, a, b in T_BANDS:
            row[name] = float(np.mean(w_t_worst2[i, a:b]))
        rows.append(row)

    df = pd.DataFrame(rows)
    df["pixels"] = df["width"] * df["height"]
    df["orientation"] = np.where(
        df["width"] > df["height"],
        "landscape",
        np.where(df["width"] < df["height"], "portrait", "square"),
    )

    def assign_arch(r: pd.Series) -> str:
        if r["final_score"] < 0.0903:
            return "Caught"
        if r["spat_pct"] < 0.05 and r["temp_pct"] >= 0.05:
            return "A_TempMasked_SpatFake"
        if r["temp_pct"] < 0.05 and r["spat_pct"] >= 0.05:
            return "B_SpatMasked_TempFake"
        if r["spat_pct"] >= 0.15 and r["temp_pct"] >= 0.15:
            return "C1_DualStrong"
        return "C2_DualModerate"

    df["archetype_00903"] = df.apply(assign_arch, axis=1)

    msvd_df = df[df["source_model"] == "MSVD"]
    sora_df = df[df["source_model"] == "Sora"]
    veo3_df = df[df["source_model"] == "VEO3"]
    fake_df = df[df["subset"] == "annotated"]

    msvd_fin = msvd_df["final_score"].values
    sora_fin = sora_df["final_score"].values
    veo3_fin = veo3_df["final_score"].values
    fake_fin = fake_df["final_score"].values

    tau_youden = 0.0903
    tau_cgv_bal = 0.1637626559924652
    tau_msvd_fpr10 = float(np.quantile(msvd_fin, 0.10))
    tau_msvd_fpr05 = float(np.quantile(msvd_fin, 0.05))
    tau_msvd_med = float(np.median(msvd_fin))

    if args.vf_precomputed_csv is not None:
        vf = pd.read_csv(args.vf_precomputed_csv)
    else:
        print("Scoring 28,453 VideoFeedback 2s clips from embeddings_2s/...")
        vf = score_videofeedback_2s(args.vf_emb_dir, args.vf_scores_csv, params, order_s)
    vf_real = vf[vf["subset"] == "real"]
    vf_fake = vf[vf["subset"] == "annotated"]
    vf_real_fin = vf_real["final_score"].values
    tau_vf_fpr10 = float(np.quantile(vf_real_fin, 0.10))
    tau_vf_fpr05 = float(np.quantile(vf_real_fin, 0.05))

    results = {
        "thresholds": {
            "youden_comgenvid": tau_youden,
            "cgv_balanced_b1": tau_cgv_bal,
            "msvd_real_fpr10": tau_msvd_fpr10,
            "msvd_real_fpr05": tau_msvd_fpr05,
            "msvd_real_median": tau_msvd_med,
            "vatex_median": 0.50,
            "vf_real_fpr10": tau_vf_fpr10,
            "vf_real_fpr05": tau_vf_fpr05,
        }
    }

    # Section 1: Miss Rates Across All 12 AI Generators
    sec1 = {"comgenvid": {}, "videofeedback": {}}
    for label, sub_df in [("Sora", sora_df), ("VEO3", veo3_df), ("Pooled_Sora_VEO3", fake_df)]:
        sc, sp, tp = sub_df["final_score"].values, sub_df["spat_pct"].values, sub_df["temp_pct"].values
        sec1["comgenvid"][label] = {
            "N": int(len(sc)),
            "final_med": float(np.median(sc)),
            "final_iqr": [float(np.percentile(sc, 25)), float(np.percentile(sc, 75))],
            "final_mean": float(np.mean(sc)),
            "final_sd": float(np.std(sc, ddof=1)),
            "spat_med": float(np.median(sp)),
            "temp_med": float(np.median(tp)),
            "fnr_youden_00903": fnr_block(sc, 0.0903),
            "fnr_cgv_01638": fnr_block(sc, tau_cgv_bal),
            "fnr_at_msvd_fpr10": fnr_at_fixed_real_fpr(msvd_fin, sc, 0.10),
            "fnr_at_msvd_fpr05": fnr_at_fixed_real_fpr(msvd_fin, sc, 0.05),
            "fnr_ge_msvd_med": fnr_block(sc, tau_msvd_med),
            "fnr_ge_030": fnr_block(sc, 0.30),
            "fnr_ge_050": fnr_block(sc, 0.50),
            "auc_vs_msvd": bootstrap_auc(msvd_fin, sc),
            "spat_auc_vs_msvd": bootstrap_auc(msvd_df["spat_pct"].values, sp),
            "temp_auc_vs_msvd": bootstrap_auc(msvd_df["temp_pct"].values, tp),
        }

    _, p_sv = stats.mannwhitneyu(sora_fin, veo3_fin, alternative="two-sided")
    _, p_sv_s = stats.mannwhitneyu(sora_df["spat_pct"].values, veo3_df["spat_pct"].values)
    _, p_sv_t = stats.mannwhitneyu(sora_df["temp_pct"].values, veo3_df["temp_pct"].values)
    sec1["sora_vs_veo3"] = {
        "final_mwu_p": float(p_sv),
        "final_cliffs_delta": cliffs_delta(sora_fin, veo3_fin),
        "spat_mwu_p": float(p_sv_s),
        "spat_cliffs_delta": cliffs_delta(sora_df["spat_pct"].values, veo3_df["spat_pct"].values),
        "temp_mwu_p": float(p_sv_t),
        "temp_cliffs_delta": cliffs_delta(sora_df["temp_pct"].values, veo3_df["temp_pct"].values),
    }

    for mname in sorted(vf_fake["source_model"].unique()) + ["Pooled_VideoFeedback"]:
        sub = vf_fake if mname == "Pooled_VideoFeedback" else vf_fake[vf_fake["source_model"] == mname]
        sc, sp, tp = sub["final_score"].values, sub["spat_pct"].values, sub["temp_pct"].values
        sec1["videofeedback"][mname] = {
            "N": int(len(sc)),
            "final_med": float(np.median(sc)),
            "spat_med": float(np.median(sp)),
            "temp_med": float(np.median(tp)),
            "fnr_youden_00903": fnr_block(sc, 0.0903),
            "fnr_cgv_01638": fnr_block(sc, tau_cgv_bal),
            "fnr_at_vf_fpr10": fnr_at_fixed_real_fpr(vf_real_fin, sc, 0.10),
            "fnr_at_vf_fpr05": fnr_at_fixed_real_fpr(vf_real_fin, sc, 0.05),
            "fnr_ge_024": fnr_block(sc, tau_msvd_med),
            "auc_vs_vf_real": float(
                roc_auc_score(np.r_[np.ones(len(vf_real_fin)), np.zeros(len(sc))], np.r_[vf_real_fin, sc])
            ),
            "spat_auc": float(
                roc_auc_score(
                    np.r_[np.ones(len(vf_real)), np.zeros(len(sp))],
                    np.r_[vf_real["spat_pct"].values, sp],
                )
            ),
            "temp_auc": float(
                roc_auc_score(
                    np.r_[np.ones(len(vf_real)), np.zeros(len(tp))],
                    np.r_[vf_real["temp_pct"].values, tp],
                )
            ),
        }
    results["section1_fnr_overview"] = sec1

    # Section 2: Evasion Archetypes & Counterfactual Branch Combining
    def archetype_breakdown(sub_df: pd.DataFrame, thr: float) -> dict:
        ev = sub_df[sub_df["final_score"] >= thr]
        n_tot, n_ev = len(sub_df), len(ev)
        if n_ev == 0:
            return {"n_total": n_tot, "n_evaders": 0}
        s, t = ev["spat_pct"].values, ev["temp_pct"].values
        m_A = (s < 0.05) & (t >= 0.05)
        m_B = (t < 0.05) & (s >= 0.05)
        m_C1 = (s >= 0.15) & (t >= 0.15)
        m_C2 = (s >= 0.05) & (t >= 0.05) & (~m_C1)
        return {
            "threshold": float(thr),
            "n_total": int(n_tot),
            "n_evaders": int(n_ev),
            "evader_pct_of_total": float(100.0 * n_ev / n_tot),
            "type_A_temporal_masked_spatial": {
                "k": int(m_A.sum()),
                "pct_of_evaders": float(100.0 * m_A.mean()),
                "pct_of_total": float(100.0 * m_A.sum() / n_tot),
            },
            "type_B_spatial_masked_temporal": {
                "k": int(m_B.sum()),
                "pct_of_evaders": float(100.0 * m_B.mean()),
                "pct_of_total": float(100.0 * m_B.sum() / n_tot),
            },
            "type_C_dual_branch_all": {
                "k": int((m_C1 | m_C2).sum()),
                "pct_of_evaders": float(100.0 * (m_C1 | m_C2).mean()),
                "pct_of_total": float(100.0 * (m_C1 | m_C2).sum() / n_tot),
            },
            "type_C1_dual_strong_ge015": {
                "k": int(m_C1.sum()),
                "pct_of_evaders": float(100.0 * m_C1.mean()),
                "pct_of_total": float(100.0 * m_C1.sum() / n_tot),
            },
            "type_C2_dual_moderate": {
                "k": int(m_C2.sum()),
                "pct_of_evaders": float(100.0 * m_C2.mean()),
                "pct_of_total": float(100.0 * m_C2.sum() / n_tot),
            },
            "extreme_spatial_lt001_rescued_by_temp": {
                "k": int(((s < 0.01) & (t >= 0.05)).sum()),
                "pct_of_evaders": float(100.0 * ((s < 0.01) & (t >= 0.05)).mean()),
            },
            "extreme_temp_lt001_rescued_by_spat": {
                "k": int(((t < 0.01) & (s >= 0.05)).sum()),
                "pct_of_evaders": float(100.0 * ((t < 0.01) & (s >= 0.05)).mean()),
            },
        }

    sec2_arch = {}
    for name, sdf in [
        ("Sora", sora_df),
        ("VEO3", veo3_df),
        ("Pooled_Sora_VEO3", fake_df),
        ("VideoFeedback_All", vf_fake),
    ]:
        sec2_arch[name] = {
            "at_youden_00903": archetype_breakdown(sdf, 0.0903),
            "at_cgv_01638": archetype_breakdown(sdf, tau_cgv_bal),
            "at_msvd_med_0240": archetype_breakdown(sdf, tau_msvd_med),
        }

    df_b1 = pd.read_csv(args.b1_csv)
    df_b1_opt = df_b1[
        df_b1["group"].isin(["Quang_Hoc_Duoi_Nuoc", "Phan_Chieu_Mat_Nuoc", "Quang_Hoc_Noi_Soi"])
    ]
    df_b1_ucf = df_b1[df_b1["group"] == "Doi_Chung_UCF101"]

    cal_s_max, cal_t_min = np.max(calib_ll_spat, axis=1), np.min(calib_ll_temp, axis=1)
    calib_s_sorted = np.sort(cal_s_max)
    calib_t_sorted = np.sort(cal_t_min)
    n_cal_s, n_cal_t = len(calib_s_sorted), len(calib_t_sorted)
    mu_cs, sd_cs = float(np.mean(cal_s_max)), float(np.std(cal_s_max))
    mu_ct, sd_ct = float(np.mean(cal_t_min)), float(np.std(cal_t_min))

    def apply_fusions(sp, tp, s_ll=None, t_ll=None) -> dict:
        if s_ll is not None and t_ll is not None:
            rs = np.searchsorted(calib_s_sorted, s_ll, side="right").astype(np.float64) + 1.0
            rt = np.searchsorted(calib_t_sorted, t_ll, side="right").astype(np.float64) + 1.0
        else:
            rs = np.round(sp * n_cal_s).astype(np.float64) + 1.0
            rt = np.round(tp * n_cal_t).astype(np.float64) + 1.0
        ns, nt = float(n_cal_s + 1), float(n_cal_t + 1)
        sp_cc = rs / ns
        tp_cc = rt / nt
        # Exact integer rank product before dividing preserves true mathematical ties identically under sqrt and log
        prod_cc = (rs * rt) / (ns * nt)
        out_f = {
            "STALL_Arithmetic_0.5(S+T)": 0.5 * (sp + tp),
            "Geometric_sqrt(ST)": np.sqrt(prod_cc),
            "Harmonic_2ST/(S+T)": (2.0 * prod_cc) / (sp_cc + tp_cc),
            "Min_min(S,T)": np.minimum(sp, tp),
            "Fisher_LogSum": np.log(prod_cc),
            "Spatial_Only": sp,
            "Temporal_Only": tp,
        }
        if s_ll is not None and t_ll is not None:
            out_f["Raw_LL_ZSum"] = (s_ll - mu_cs) / sd_cs + (t_ll - mu_ct) / sd_ct
        return out_f

    f_msvd = apply_fusions(msvd_df["spat_pct"].values, msvd_df["temp_pct"].values, msvd_df["spat_ll_agg"].values, msvd_df["temp_ll_agg"].values)
    f_sora = apply_fusions(sora_df["spat_pct"].values, sora_df["temp_pct"].values, sora_df["spat_ll_agg"].values, sora_df["temp_ll_agg"].values)
    f_veo3 = apply_fusions(veo3_df["spat_pct"].values, veo3_df["temp_pct"].values, veo3_df["spat_ll_agg"].values, veo3_df["temp_ll_agg"].values)
    f_fake = apply_fusions(fake_df["spat_pct"].values, fake_df["temp_pct"].values, fake_df["spat_ll_agg"].values, fake_df["temp_ll_agg"].values)
    f_vfr = apply_fusions(vf_real["spat_pct"].values, vf_real["temp_pct"].values)
    f_vff = apply_fusions(vf_fake["spat_pct"].values, vf_fake["temp_pct"].values)
    f_opt = apply_fusions(df_b1_opt["spat_pct"].values, df_b1_opt["temp_pct"].values)
    f_ucf = apply_fusions(df_b1_ucf["spat_pct"].values, df_b1_ucf["temp_pct"].values)

    sec2_fusion = {}
    for fname in f_msvd:
        sec2_fusion[fname] = {
            "auc_sora": float(roc_auc_score(np.r_[np.ones(len(msvd_df)), np.zeros(len(sora_df))], np.r_[f_msvd[fname], f_sora[fname]])),
            "auc_veo3": float(roc_auc_score(np.r_[np.ones(len(msvd_df)), np.zeros(len(veo3_df))], np.r_[f_msvd[fname], f_veo3[fname]])),
            "auc_cgv_pooled": float(roc_auc_score(np.r_[np.ones(len(msvd_df)), np.zeros(len(fake_df))], np.r_[f_msvd[fname], f_fake[fname]])),
            "fnr_at_5pct_msvd_fpr_sora": fnr_at_fixed_real_fpr(f_msvd[fname], f_sora[fname], 0.05)["pct"],
            "fnr_at_5pct_msvd_fpr_veo3": fnr_at_fixed_real_fpr(f_msvd[fname], f_veo3[fname], 0.05)["pct"],
            "fnr_at_10pct_msvd_fpr_sora": fnr_at_fixed_real_fpr(f_msvd[fname], f_sora[fname], 0.10)["pct"],
            "fnr_at_10pct_msvd_fpr_veo3": fnr_at_fixed_real_fpr(f_msvd[fname], f_veo3[fname], 0.10)["pct"],
            "fnr_at_20pct_msvd_fpr_pooled": fnr_at_fixed_real_fpr(f_msvd[fname], f_fake[fname], 0.20)["pct"],
            "auc_videofeedback_pooled": float(roc_auc_score(np.r_[np.ones(len(vf_real)), np.zeros(len(vf_fake))], np.r_[f_vfr[fname], f_vff[fname]])) if fname in f_vfr else None,
            "auc_branch1_optical_vs_cgv": float(roc_auc_score(np.r_[np.ones(len(df_b1_opt)), np.zeros(len(fake_df))], np.r_[f_opt[fname], f_fake[fname]])) if fname in f_opt else None,
            "auc_branch1_ucf101_vs_cgv": float(roc_auc_score(np.r_[np.ones(len(df_b1_ucf)), np.zeros(len(fake_df))], np.r_[f_ucf[fname], f_fake[fname]])) if fname in f_ucf else None,
        }
    results["section2_evasion_anatomy"] = {"archetypes": sec2_arch, "counterfactual_fusions": sec2_fusion}

    # Section 3: Aggregation Ablation & Zero-Diff Audit
    sec3_zero = {
        m: {
            "n_clips_with_any_zero_diff": int((df[df["source_model"] == m]["zero_diff_count"] > 0).sum()),
            "n_clips_all_zero_diff": int((df[df["source_model"] == m]["zero_diff_count"] == 15).sum()),
            "n_clips_with_tiny_diff": int((df[df["source_model"] == m]["tiny_diff_count"] > 0).sum()),
        }
        for m in ["MSVD", "Sora", "VEO3"]
    }

    def cherry_stats(sub_df: pd.DataFrame) -> dict:
        return {
            "n": int(len(sub_df)),
            "med_ll_max_minus_med": float(sub_df["spat_ll_max_minus_med"].median()),
            "med_ll_max_minus_min": float(sub_df["spat_ll_max_minus_min"].median()),
            "med_frac_frames_lt005": float(sub_df["frac_frames_spat_lt005"].median()),
            "pct_clips_ge50pct_frames_lt005": float(100.0 * (sub_df["frac_frames_spat_lt005"] >= 0.5).mean()),
            "pct_clips_ge75pct_frames_lt005": float(100.0 * (sub_df["frac_frames_spat_lt005"] >= 0.75).mean()),
            "med_spat_pct_max": float(sub_df["spat_pct"].median()),
            "med_spat_pct_median_frame": float(sub_df["spat_pct_median_frame"].median()),
        }

    sec3_cherry = {
        "MSVD_all": cherry_stats(msvd_df),
        "Sora_caught_lt00903": cherry_stats(sora_df[sora_df["final_score"] < 0.0903]),
        "Sora_evader_ge00903": cherry_stats(sora_df[sora_df["final_score"] >= 0.0903]),
        "Sora_evader_ge01638": cherry_stats(sora_df[sora_df["final_score"] >= tau_cgv_bal]),
        "Sora_spatial_evaders_spat_ge005": cherry_stats(sora_df[sora_df["spat_pct"] >= 0.05]),
        "VEO3_caught_lt00903": cherry_stats(veo3_df[veo3_df["final_score"] < 0.0903]),
        "VEO3_evader_ge00903": cherry_stats(veo3_df[veo3_df["final_score"] >= 0.0903]),
        "VEO3_evader_ge01638": cherry_stats(veo3_df[veo3_df["final_score"] >= tau_cgv_bal]),
        "VEO3_spatial_evaders_spat_ge005": cherry_stats(veo3_df[veo3_df["spat_pct"] >= 0.05]),
    }

    idx_msvd = models == "MSVD"
    idx_sora = models == "Sora"
    idx_veo3 = models == "VEO3"
    idx_fake = subsets == "annotated"

    def eval_agg(sn, sf, tn, tf) -> dict:
        c_s = np.sort(sf(calib_ll_spat, axis=1))
        p_s = get_percentile_score(sf(spat_ll, axis=1), c_s)
        if tn == "min":
            c_t = np.sort(tf(calib_ll_temp, axis=1))
            v_t = tf(temp_ll, axis=1)
        else:
            t_clean = np.where(np.isinf(temp_ll), np.nan, temp_ll)
            c_clean = np.where(np.isinf(calib_ll_temp), np.nan, calib_ll_temp)
            c_t = np.sort(tf(c_clean, axis=1))
            v_t = np.where(np.isnan(tf(t_clean, axis=1)), c_t[-1], tf(t_clean, axis=1))
        p_t = get_percentile_score(v_t, c_t)
        fin, geo = 0.5 * (p_s + p_t), np.sqrt(p_s * p_t)

        def auc_pair(arr, mf):
            return float(roc_auc_score(np.r_[np.ones(idx_msvd.sum()), np.zeros(mf.sum())], np.r_[arr[idx_msvd], arr[mf]]))

        return {
            "spat_agg": sn,
            "temp_agg": tn,
            "spat_auc_cgv": auc_pair(p_s, idx_fake),
            "spat_auc_sora": auc_pair(p_s, idx_sora),
            "spat_auc_veo3": auc_pair(p_s, idx_veo3),
            "temp_auc_cgv": auc_pair(p_t, idx_fake),
            "temp_auc_sora": auc_pair(p_t, idx_sora),
            "temp_auc_veo3": auc_pair(p_t, idx_veo3),
            "final_arith_auc_cgv": auc_pair(fin, idx_fake),
            "final_arith_auc_sora": auc_pair(fin, idx_sora),
            "final_arith_auc_veo3": auc_pair(fin, idx_veo3),
            "final_geo_auc_cgv": auc_pair(geo, idx_fake),
            "fnr_arith_at_10pct_fpr_pooled": fnr_at_fixed_real_fpr(fin[idx_msvd], fin[idx_fake], 0.10)["pct"],
            "fnr_geo_at_10pct_fpr_pooled": fnr_at_fixed_real_fpr(geo[idx_msvd], geo[idx_fake], 0.10)["pct"],
        }

    agg_specs = [
        ("max (STALL)", np.max, "min", np.min),
        ("q75", lambda a, axis: np.percentile(a, 75, axis=axis), "min", np.min),
        ("median", np.median, "min", np.min),
        ("mean", np.mean, "min", np.min),
        ("min", np.min, "min", np.min),
        ("max (STALL)", np.max, "2nd_min", lambda a, axis: np.sort(np.where(np.isnan(a), np.inf, a), axis=axis)[:, 1]),
        ("max (STALL)", np.max, "q25", lambda a, axis: np.nanpercentile(a, 25, axis=axis)),
        ("max (STALL)", np.max, "median", np.nanmedian),
        ("max (STALL)", np.max, "mean", np.nanmean),
        ("mean", np.mean, "mean", np.nanmean),
        ("median", np.median, "median", np.nanmedian),
    ]
    results["section3_aggregation_and_cherrypick"] = {
        "zero_diff_check": sec3_zero,
        "cherry_picking_stats": sec3_cherry,
        "exact_recalibrated_ablations": [eval_agg(*spec) for spec in agg_specs],
    }

    # Section 4: Spectral, Kinematic & Metadata Signatures
    def profile_group(sub_df: pd.DataFrame) -> dict:
        out_p = {"N": int(len(sub_df))}
        for col in ["final_score", "spat_pct", "temp_pct", "frame_spread", "med_step_norm", "step_norm_cv", "dir_coherence"]:
            out_p[f"med_{col}"] = float(sub_df[col].median())
            out_p[f"mean_{col}"] = float(sub_df[col].mean())
        for name, _, _ in S_BANDS + T_BANDS:
            out_p[f"mean_{name}"] = float(sub_df[name].mean())
            out_p[f"med_{name}"] = float(sub_df[name].median())
        return out_p

    sec4_profiles = {
        "MSVD_Real": profile_group(msvd_df),
        "Sora_Caught_lt00903": profile_group(sora_df[sora_df["final_score"] < 0.0903]),
        "Sora_Evader_ge00903": profile_group(sora_df[sora_df["final_score"] >= 0.0903]),
        "Sora_HighConf_ge0240": profile_group(sora_df[sora_df["final_score"] >= tau_msvd_med]),
        "VEO3_Caught_lt00903": profile_group(veo3_df[veo3_df["final_score"] < 0.0903]),
        "VEO3_Evader_ge00903": profile_group(veo3_df[veo3_df["final_score"] >= 0.0903]),
        "VEO3_HighConf_ge0240": profile_group(veo3_df[veo3_df["final_score"] >= tau_msvd_med]),
        "Frontier_TypeA_TempMasked": profile_group(fake_df[fake_df["archetype_00903"] == "A_TempMasked_SpatFake"]),
        "Frontier_TypeB_SpatMasked": profile_group(fake_df[fake_df["archetype_00903"] == "B_SpatMasked_TempFake"]),
        "Frontier_TypeC1_DualStrong": profile_group(fake_df[fake_df["archetype_00903"] == "C1_DualStrong"]),
    }

    sec4_catch = {}
    for label, ev_df in [
        ("Sora_Evader_ge00903", sora_df[sora_df["final_score"] >= 0.0903]),
        ("Sora_HighConf_ge0240", sora_df[sora_df["final_score"] >= tau_msvd_med]),
        ("VEO3_Evader_ge00903", veo3_df[veo3_df["final_score"] >= 0.0903]),
        ("VEO3_HighConf_ge0240", veo3_df[veo3_df["final_score"] >= tau_msvd_med]),
        ("Pooled_DualStrong_C1", fake_df[fake_df["archetype_00903"] == "C1_DualStrong"]),
    ]:
        block = {"n_evaders": int(len(ev_df))}
        for feat in ["s_pc_1_64", "t_pc_1_64", "frame_spread", "med_step_norm", "step_norm_cv", "dir_coherence", "s_pc_769_1024", "t_pc_769_1023"]:
            r_v, e_v = msvd_df[feat].values, ev_df[feat].values
            _, pval = stats.mannwhitneyu(r_v, e_v, alternative="two-sided")
            block[feat] = {
                "msvd_med": float(np.median(r_v)),
                "evader_med": float(np.median(e_v)),
                "mwu_p": float(pval),
                "cliffs_delta_real_minus_evader": cliffs_delta(r_v, e_v),
                "auc_higher_is_real": float(roc_auc_score(np.r_[np.ones(len(r_v)), np.zeros(len(e_v))], np.r_[r_v, e_v])),
            }
        sec4_catch[label] = block

    sora_copy = sora_df.copy()
    sora_copy["res_str"] = sora_copy["width"].astype(str) + "x" + sora_copy["height"].astype(str)
    sora_copy["dur_bin"] = np.where(sora_copy["duration_seconds"] <= 6.0, "5s", np.where(sora_copy["duration_seconds"] <= 12.0, "10s", ">12s"))
    kw_h, kw_p = stats.kruskal(*[g["final_score"].values for _, g in sora_copy.groupby("orientation")])

    sec4_meta = {
        "Sora_by_resolution": {
            res: {
                "n": int(len(grp)),
                "med_final": float(grp["final_score"].median()),
                "med_spat": float(grp["spat_pct"].median()),
                "med_temp": float(grp["temp_pct"].median()),
                "fnr_00903": fnr_block(grp["final_score"].values, 0.0903),
                "fnr_01638": fnr_block(grp["final_score"].values, tau_cgv_bal),
                "mean_s_pc769": float(grp["s_pc_769_1024"].mean()),
            }
            for res, grp in sora_copy.groupby("res_str")
            if len(grp) >= 15
        },
        "Sora_by_orientation": {
            ori: {
                "n": int(len(grp)),
                "med_final": float(grp["final_score"].median()),
                "med_spat": float(grp["spat_pct"].median()),
                "med_temp": float(grp["temp_pct"].median()),
                "fnr_00903": fnr_block(grp["final_score"].values, 0.0903),
                "fnr_01638": fnr_block(grp["final_score"].values, tau_cgv_bal),
            }
            for ori, grp in sora_copy.groupby("orientation")
        },
        "Sora_by_duration": {
            db: {
                "n": int(len(grp)),
                "med_final": float(grp["final_score"].median()),
                "fnr_00903": fnr_block(grp["final_score"].values, 0.0903),
                "fnr_01638": fnr_block(grp["final_score"].values, tau_cgv_bal),
            }
            for db, grp in sora_copy.groupby("dur_bin")
        },
        "Sora_orientation_kruskal": {"H": float(kw_h), "p": float(kw_p)},
        "VEO3_metadata_summary": {
            "resolution_counts": {
                str(k): int(v)
                for k, v in (veo3_df["width"].astype(str) + "x" + veo3_df["height"].astype(str)).value_counts().to_dict().items()
            },
            "duration_min_med_max": [
                float(veo3_df["duration_seconds"].min()),
                float(veo3_df["duration_seconds"].median()),
                float(veo3_df["duration_seconds"].max()),
            ],
            "fps_unique": sorted([float(x) for x in veo3_df["fps"].dropna().unique()]),
        },
        "within_model_spearman": {},
    }

    for mname, sdf in [("Sora", sora_df), ("VEO3", veo3_df), ("MSVD", msvd_df)]:
        sp_dict = {}
        for col in ["pixels", "duration_seconds", "frame_spread", "med_step_norm", "step_norm_cv", "dir_coherence", "spat_ll_max_minus_med", "s_pc_1_64", "s_pc_769_1024", "t_pc_769_1023"]:
            vals = sdf[col].values
            if np.std(vals) < 1e-12:
                sp_dict[col] = {"rho": None, "p": None}
            else:
                rho, pval = stats.spearmanr(vals, sdf["final_score"].values)
                sp_dict[col] = {"rho": float(rho), "p": float(pval)}
        sec4_meta["within_model_spearman"][mname] = sp_dict

    vf_ev = vf_fake[vf_fake["final_score"] >= 0.0903]
    vf_ev_hi = vf_fake[vf_fake["final_score"] >= tau_msvd_med]
    vf_caught = vf_fake[vf_fake["final_score"] < 0.0903]
    sec4_vf_centroid = {}
    for col in ["pc_1_64", "pc_65_512", "pc_513_1024"]:
        r_v, e_v = vf_real[col].values, vf_ev_hi[col].values
        _, pv = stats.mannwhitneyu(r_v, e_v, alternative="two-sided")
        sec4_vf_centroid[col] = {
            "vf_real_mean": float(np.mean(r_v)),
            "vf_caught_mean": float(np.mean(vf_caught[col].values)),
            "vf_evader_ge00903_mean": float(np.mean(vf_ev[col].values)),
            "vf_highconf_ge0240_mean": float(np.mean(e_v)),
            "highconf_vs_real_mwu_p": float(pv),
            "highconf_vs_real_cliffs_delta": cliffs_delta(r_v, e_v),
            "highconf_vs_real_auc": float(roc_auc_score(np.r_[np.ones(len(r_v)), np.zeros(len(e_v))], np.r_[r_v, e_v])),
        }

    results["section4_signatures_and_metadata"] = {
        "profiles": sec4_profiles,
        "residual_signals_catching_evaders": sec4_catch,
        "videofeedback_centroid_collapse": sec4_vf_centroid,
        "metadata_analysis": sec4_meta,
    }

    # Section 5: 1s vs. 2s Window Instability & White-Box Tail-Damping Bound
    c_s_1s = np.sort(np.max(calib_ll_spat[:, :8], axis=1))
    c_t_1s = np.sort(np.min(calib_ll_temp[:, :7], axis=1))

    def score_1s(start_f: int):
        ps = get_percentile_score(np.max(spat_ll[:, start_f : start_f + 8], axis=1), c_s_1s)
        t_sub = temp_ll[:, start_f : start_f + 7]
        pt = get_percentile_score(np.min(t_sub, axis=1), c_t_1s)
        all_static_1s = np.all(np.isinf(t_sub), axis=1)
        fin = np.where(all_static_1s, ps, 0.5 * (ps + pt))
        return ps, pt, fin

    s1_a, t1_a, fin1_a = score_1s(0)
    _, _, fin1_b = score_1s(8)
    fin1_best = np.maximum(fin1_a, fin1_b)
    tau10_1s = float(np.quantile(np.r_[fin1_a[idx_msvd], fin1_b[idx_msvd]], 0.10))
    tau10_2s = float(np.quantile(final_score[idx_msvd], 0.10))

    sec5_win = {}
    for mname, mask in [("MSVD", idx_msvd), ("Sora", idx_sora), ("VEO3", idx_veo3), ("Pooled_Sora_VEO3", idx_fake)]:
        caught_2s = final_score[mask] < tau10_2s
        ev_1a = fin1_a[mask] >= tau10_1s
        ev_1b = fin1_b[mask] >= tau10_1s
        ev_either = fin1_best[mask] >= tau10_1s
        sec5_win[mname] = {
            "n": int(mask.sum()),
            "tau10_1s_real": tau10_1s,
            "tau10_2s_real": tau10_2s,
            "med_2s": float(np.median(final_score[mask])),
            "med_1s_first": float(np.median(fin1_a[mask])),
            "med_1s_second": float(np.median(fin1_b[mask])),
            "med_temp_2s": float(np.median(temp_pct[mask])),
            "med_temp_1s_first": float(np.median(t1_a[mask])),
            "med_spat_2s": float(np.median(spat_pct[mask])),
            "med_spat_1s_first": float(np.median(s1_a[mask])),
            "fnr_2s_00903": fnr_block(final_score[mask], 0.0903),
            "fnr_1s_first_at_1s_fpr10": fnr_block(fin1_a[mask], tau10_1s),
            "fnr_1s_second_at_1s_fpr10": fnr_block(fin1_b[mask], tau10_1s),
            "fnr_best_of_two_1s_at_1s_fpr10": fnr_block(fin1_best[mask], tau10_1s),
            "pct_of_2s_caught_flipped_by_1s_choice": float(100.0 * (caught_2s & ev_either).sum() / max(1, caught_2s.sum())),
            "disagreement_between_two_1s_halves_pct": float(100.0 * np.mean(ev_1a != ev_1b)),
        }

    var_share_spat = {
        name: {
            "raw_variance_share_pct": float(100.0 * np.sum(lam_s_raw_sorted[a:b]) / np.sum(lam_s_raw_sorted)),
            "mean_eigenvalue": float(np.mean(lam_s_raw_sorted[a:b])),
            "whitening_weight_1_over_lambda_ratio": float(np.mean(inv_w_s_sorted[a:b]) / np.mean(inv_w_s_sorted[0:64])),
        }
        for name, a, b in S_BANDS
    }
    var_share_temp = {
        name: {
            "raw_variance_share_pct": float(100.0 * np.sum(lam_t_raw_sorted[a:b]) / np.sum(lam_t_raw_sorted)),
            "mean_eigenvalue": float(np.mean(lam_t_raw_sorted[a:b])),
            "whitening_weight_1_over_lambda_ratio": float(np.mean(inv_w_t_sorted[a:b]) / np.mean(inv_w_t_sorted[0:64])),
        }
        for name, a, b in T_BANDS
    }

    embs_fakes = embs_cgv[idx_fake]
    embs_fakes_centered = embs_fakes - mu_spat[None, None, :]
    orig_norms = np.linalg.norm(embs_fakes, axis=-1)

    sec5_perturb = []
    for tail_dims, alpha in [(0, 1.0), (128, 0.5), (256, 0.5), (256, 0.0), (512, 0.5), (512, 0.25), (512, 0.0)]:
        if tail_dims == 0:
            x_pert = embs_fakes
        else:
            V_tail = V_spat_sorted[:, 1024 - tail_dims :]
            x_pert = embs_fakes - (1.0 - alpha) * ((embs_fakes_centered @ V_tail) @ V_tail.T)
        rel_l2 = float(np.mean(np.linalg.norm(x_pert - embs_fakes, axis=-1) / orig_norms))
        cos_sim = float(np.mean(np.sum(x_pert * embs_fakes, axis=-1) / (np.linalg.norm(x_pert, axis=-1) * orig_norms)))
        sc_pert = detector._scores_from_embs(x_pert.astype(np.float32))
        p_fin, p_sp, p_tp = sc_pert["final_score"], sc_pert["spat_percentile"], sc_pert["temp_percentile"]
        sec5_perturb.append(
            {
                "tail_dims_damped": tail_dims,
                "pc_range": "None (Baseline)" if tail_dims == 0 else f"PC {1025-tail_dims}–1024",
                "alpha": alpha,
                "mean_rel_l2_distortion_pct": float(100.0 * rel_l2),
                "mean_cosine_sim": cos_sim,
                "med_spat_pct": float(np.median(p_sp)),
                "med_temp_pct": float(np.median(p_tp)),
                "med_final_score": float(np.median(p_fin)),
                "fnr_youden_00903_pct": float(100.0 * np.mean(p_fin >= 0.0903)),
                "fnr_cgv_01638_pct": float(100.0 * np.mean(p_fin >= tau_cgv_bal)),
                "fnr_ge_msvd_med_pct": float(100.0 * np.mean(p_fin >= tau_msvd_med)),
                "auc_vs_msvd": float(roc_auc_score(np.r_[np.ones(len(msvd_fin)), np.zeros(len(p_fin))], np.r_[msvd_fin, p_fin])),
                "spat_auc_vs_msvd": float(roc_auc_score(np.r_[np.ones(len(msvd_df)), np.zeros(len(p_sp))], np.r_[msvd_df["spat_pct"].values, p_sp])),
                "temp_auc_vs_msvd": float(roc_auc_score(np.r_[np.ones(len(msvd_df)), np.zeros(len(p_tp))], np.r_[msvd_df["temp_pct"].values, p_tp])),
            }
        )

    results["section5_window_and_spectral_bound"] = {
        "window_1s_vs_2s": sec5_win,
        "vatex_variance_share_spatial": var_share_spat,
        "vatex_variance_share_temporal": var_share_temp,
        "spectral_tail_damping_bound": sec5_perturb,
    }

    (args.out_dir / "branch2_full_statistics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    df.to_csv(args.out_dir / "branch2_comgenvid_detailed.csv", index=False)
    print(f"Saved Branch 2 outputs -> {args.out_dir}")


if __name__ == "__main__":
    main()
