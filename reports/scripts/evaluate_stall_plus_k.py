"""Comprehensive Training-Free Validation of STALL+K Variants Across All 34,004 Videos.

Compares head-to-head on ALL 34,004 videos (5,098 ComGenVid + 453 audited Branch 1
real clips + 28,453 blind VideoFeedback clips) plus white-box attacks and static-real
stress tests:
  1. Official_STALL                 : Exact unmodified STALL baseline.
  2. STALL_FrozenPatch_Only         : Patches only src/stall.py:285 (+inf frozen bug).
  3. ShrinkLog (gs, gt)             : Ridge spectral shrinkage + continuous log-energy
                                      + damped motion (exact negative-result ablation).
  4. ShrinkPct (2e-2, 1e-3)         : Pure ridge spectral shrinkage WITH real-percentile
                                      calibration (isolates shrinkage from log-energy).
  5. OneSided_STALL_Plus_K          : Hand-picked directional signs (+speed, -coherence,
                                      +step_cv) — helps modern smooth AI & optical real,
                                      but breaks on flickery 2023 generators & dips
                                      Stage Puppetry.
  6. TwoSided_STALL_Plus_K (STALL+K): True two-sided 4D real-only Gaussian Mahalanobis
                                      density (ZERO hand-picked signs) over
                                      [log1p(med_step), dir_coh, log1p(step_cv),
                                      log1p(spread)] + frozen-frame guard.

Also runs three critical scientific audits:
  - Per-generator VideoFeedback breakdown (ALL 10 models: AUC, FNR@10%, kinematic medians).
  - Reverse-blind calibration swap: calibrating 4D kinematics on 4,080 disjoint
    VideoFeedback real clips (DiDeMo+Panda70M) instead of MSVD (1,698), testing 100%
    blind on ComGenVid & Branch 1 (quantifying MSVD vs. larger multi-source real calib,
    since precomputed/stall_params_vatex_dino_v3.npz omits raw 33,976 VATEX embeddings).
  - Static-real / low-motion false-alarm risk audit: natural zero_frac counts across
    all 6,231 real clips, slowest-10% & slowest-5% real decile FPRs, and synthetic
    tripod / exact-freeze real-frame stress tests.

Usage (from repository root):
    python reports/scripts/evaluate_stall_plus_k.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

REPO = Path(__file__).resolve().parents[2]
CATS = [
    "Doi_Chung_UCF101",
    "Mua_Roi",
    "Quang_Hoc_Duoi_Nuoc",
    "Phan_Chieu_Mat_Nuoc",
    "Quang_Hoc_Noi_Soi",
]
CAT_LABELS = {
    "Doi_Chung_UCF101": "ucf101",
    "Mua_Roi": "puppetry",
    "Quang_Hoc_Duoi_Nuoc": "underwater",
    "Phan_Chieu_Mat_Nuoc": "water_refl",
    "Quang_Hoc_Noi_Soi": "endoscopy",
}
SHRINK_CONFIGS = [
    ("ShrinkLog_0_0", 0.0, 0.0),
    ("ShrinkLog_2e-2_1e-3", 2e-2, 1e-3),
    ("ShrinkLog_5e-2_2e-3", 5e-2, 2e-3),
]


def mm3(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Fast 2D BLAS SGEMM for [N, T, D] @ [D, K]."""
    s = A.shape
    return (A.reshape(-1, s[-1]) @ B).reshape(*s[:-1], B.shape[-1])


def load_pt_float32(path: Path) -> np.ndarray:
    with zipfile.ZipFile(path, "r") as z:
        data_name = next(n for n in z.namelist() if n.endswith("/data/0") or n == "data/0")
        raw = z.read(data_name)
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 1024)


class STALLPlusKBenchmark:
    """Computes official STALL, ShrinkLog/ShrinkPct, One-Sided, and Two-Sided STALL+K."""

    def __init__(self, params: dict, reg_eps: float = 1e-4, tau_motion: float = 1e-2) -> None:
        self.W_s = params["W_spat"].astype(np.float32)
        self.mu_s = params["mu_spat"].astype(np.float32)
        self.W_t = params["W_temp"].astype(np.float32)
        self.mu_t = params["mu_temp"].astype(np.float32)
        self.calib_s = np.sort(np.max(params["calib_ll_spat"], axis=1))
        self.calib_t = np.sort(np.min(params["calib_ll_temp"], axis=1))
        self.reg_eps = float(reg_eps)
        self.tau_motion = float(tau_motion)
        self.tau0 = float(tau_motion)

        # Effective whitening weights and ridge-subtracted eigenvalues in float64
        self.inv_w_s = np.sum(self.W_s.astype(np.float64) ** 2, axis=0)
        self.ord_s = np.argsort(self.inv_w_s)
        self.lam_s_reg = 1.0 / self.inv_w_s
        self.lam_s = np.maximum(self.lam_s_reg - 1e-5, 0.0)
        self.lam_s_desc = self.lam_s[self.ord_s]

        self.inv_w_t = np.sum(self.W_t.astype(np.float64) ** 2, axis=0)
        self.ord_t = np.argsort(self.inv_w_t)
        self.lam_t_reg = 1.0 / self.inv_w_t
        self.lam_t = np.maximum(self.lam_t_reg - 1e-5, 0.0)
        self.lam_t_desc = self.lam_t[self.ord_t]

        # Precompute ShrinkLog weight vectors aligned to raw W_s / W_t columns (top 1021 non-cliff PCs)
        self.shrink_ws = {}
        self.shrink_wt = {}
        for sname, gs, gt in SHRINK_CONFIGS:
            ws_raw = np.zeros(1024, dtype=np.float64)
            keep_s = self.ord_s[:1021]
            ws_raw[keep_s] = self.lam_s[keep_s] / np.maximum(self.lam_s[keep_s] + gs, 1e-12)
            ws_raw /= float(np.sum(ws_raw[keep_s]))
            self.shrink_ws[sname] = ws_raw.astype(np.float32)

            wt_raw = np.zeros(1023, dtype=np.float64)
            keep_t = self.ord_t[:1021]
            wt_raw[keep_t] = self.lam_t[keep_t] / np.maximum(self.lam_t[keep_t] + gt, 1e-12)
            wt_raw /= float(np.sum(wt_raw[keep_t]))
            self.shrink_wt[sname] = wt_raw.astype(np.float32)

    def extract_all_base(
        self,
        embs: np.ndarray,
        need_ll: bool = False,
        frame_idxs: np.ndarray | None = None,
        fps: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Single fast pass computing STALL branches, controlled ShrinkLog energies, and 4D kinematics."""
        # Spatial whitening (use np.matmul to match src/stall.py bit-for-bit)
        ys = np.matmul(embs - self.mu_s, self.W_s)
        ys2 = ys ** 2
        s_ll = -0.5 * (1024 * np.log(2.0 * np.pi) + ys2.sum(axis=-1))
        s_pct = np.searchsorted(self.calib_s, np.max(s_ll, axis=1), side="right") / len(self.calib_s)

        # Temporal differences (exact zero_mask for Official_STALL parity)
        diffs = embs[:, 1:, :] - embs[:, :-1, :]
        norms = np.linalg.norm(diffs, axis=-1)
        zero_mask_exact = norms == 0.0
        zero_frac = np.mean(zero_mask_exact, axis=1)
        safe_n = np.where(zero_mask_exact, 1.0, norms)
        u = (diffs / safe_n[..., None]).astype(np.float32)
        u[zero_mask_exact] = 0.0

        yt = np.matmul(u - self.mu_t, self.W_t)
        yt2 = yt ** 2
        t_ll = -0.5 * (1023 * np.log(2.0 * np.pi) + yt2.sum(axis=-1))
        t_ll_off = t_ll.copy()
        t_ll_off[zero_mask_exact] = np.inf
        t_pct_off = np.searchsorted(self.calib_t, np.min(t_ll_off, axis=1), side="right") / len(self.calib_t)

        # Exact timestamp-delta normalization for non-multiple-of-8 FPS rounding jitter
        norms64 = norms.astype(np.float64)
        if frame_idxs is not None and fps is not None:
            df_idxs = np.diff(np.asarray(frame_idxs, dtype=np.float64), axis=1)
            fps_arr = np.asarray(fps, dtype=np.float64)[:, None]
            dt_scale = (df_idxs * 8.0) / np.where(fps_arr > 0.0, fps_arr, np.nan)
            dt_scale = np.where(np.isfinite(dt_scale) & (dt_scale > 0.0), dt_scale, 1.0)
            norms_kin = norms64 / dt_scale
        else:
            norms_kin = norms64

        # Continuous active-transition weight (tau_0 = 1e-2) on cadence-normalized norms_kin
        all_static = np.all(zero_mask_exact, axis=1)
        w_act = np.where(
            all_static,
            0.0,
            np.mean((norms_kin ** 2) / (norms_kin ** 2 + self.tau0 ** 2), axis=1),
        )
        # Exact parity with src/stall.py:303-304 all_static spatial fallback
        stall_off = np.where(all_static, s_pct, 0.5 * (s_pct + t_pct_off)).astype(np.float64)
        stall_safe = ((1.0 - w_act) * s_pct + w_act * 0.5 * (s_pct + t_pct_off)).astype(np.float64)

        # Controlled spectral shrinkage: standard unit u + linear Mahalanobis -0.5*es / -0.5*et
        shrink_s_ll = {}
        shrink_t_ll = {}
        for sname, _, _ in SHRINK_CONFIGS:
            es = mm3(ys2, self.shrink_ws[sname][:, None])[..., 0]
            et = mm3(yt2, self.shrink_wt[sname][:, None])[..., 0]
            s_clip = -0.5 * np.min(es, axis=1)
            t_mat = -0.5 * et
            t_mat[zero_mask_exact] = np.inf
            t_clip = np.min(t_mat, axis=1)
            shrink_s_ll[sname] = s_clip.astype(np.float64)
            shrink_t_ll[sname] = t_clip.astype(np.float64)

        # Unconstrained & cut-tolerant 4D kinematics
        med_step = np.median(norms_kin, axis=1)
        q25_step = np.percentile(norms_kin, 25, axis=1)
        q75_step = np.percentile(norms_kin, 75, axis=1)
        step_iqr_ratio = (q75_step - q25_step) / np.maximum(med_step, 1e-6)

        dir_cos = np.sum(u[:, 1:, :] * u[:, :-1, :], axis=-1)
        valid_p = (~zero_mask_exact[:, 1:]) & (~zero_mask_exact[:, :-1])
        dir_coh = np.where(
            valid_p.sum(axis=1) > 0,
            np.sum(np.where(valid_p, dir_cos, 0.0), axis=1) / np.maximum(valid_p.sum(axis=1), 1),
            1.0,
        )
        n_frames = embs.shape[1]
        spread = (
            np.mean(np.linalg.norm(embs - embs.mean(axis=1, keepdims=True), axis=-1), axis=1)
            * np.sqrt(n_frames / max(n_frames - 1, 1))
        )
        kmat = np.column_stack(
            [
                np.log(np.maximum(med_step, 1e-6)),
                np.arctanh(np.clip(dir_coh, -0.999, 0.999)),
                np.log(np.maximum(step_iqr_ratio, 1e-6)),
                np.log(np.maximum(spread, 1e-6)),
            ]
        ).astype(np.float64)

        out = {
            "s_pct": s_pct.astype(np.float64),
            "t_pct_off": t_pct_off.astype(np.float64),
            "w_act": w_act.astype(np.float64),
            "stall_off": stall_off,
            "stall_safe": stall_safe,
            "zero_frac": zero_frac.astype(np.float64),
            "med_step": med_step.astype(np.float64),
            "dir_coh": dir_coh.astype(np.float64),
            "step_cv": step_iqr_ratio.astype(np.float64),
            "step_iqr_ratio": step_iqr_ratio.astype(np.float64),
            "spread": spread.astype(np.float64),
            "kmat": kmat,
        }
        for sname, _, _ in SHRINK_CONFIGS:
            out[f"{sname}_s"] = shrink_s_ll[sname]
            out[f"{sname}_t"] = shrink_t_ll[sname]
        if need_ll:
            out["s_ll"] = s_ll
            out["t_ll_off"] = t_ll_off
        return out

    def fit_two_sided_4d(self, kmat_real: np.ndarray) -> dict:
        kmat_real = np.asarray(kmat_real, dtype=np.float64)
        n_tr, p = kmat_real.shape
        if n_tr <= p:
            mu = np.mean(kmat_real, axis=0) if n_tr > 0 else np.zeros(p, dtype=np.float64)
            return {
                "mu": mu,
                "inv_cov": np.eye(p, dtype=np.float64),
                "n_tr": int(n_tr),
                "p": int(p),
                "cond": float("nan"),
            }
        mu = np.mean(kmat_real, axis=0)
        cov = np.cov(kmat_real, rowvar=False)
        cov = np.atleast_2d(cov)
        cov = 0.5 * (cov + cov.T) + self.reg_eps * np.eye(p, dtype=np.float64)
        eigvals = np.linalg.eigvalsh(cov)
        inv_cov = np.linalg.inv(cov)
        return {
            "mu": mu,
            "inv_cov": inv_cov,
            "n_tr": int(n_tr),
            "p": int(p),
            "cond": float(eigvals.max() / max(eigvals.min(), 1e-12)),
        }

    @staticmethod
    def score_two_sided_4d(fit: dict, kmat: np.ndarray, apply_oof_scale: bool = True) -> np.ndarray:
        """Exact parametric Hotelling F survival score (higher = more compatible with real)."""
        arr = np.asarray(kmat, dtype=np.float64)
        n_tr = int(fit["n_tr"])
        p = int(fit["p"])
        if n_tr <= p:
            return np.full(len(arr), 0.5, dtype=np.float64)
        diff = arr - fit["mu"]
        d2 = np.maximum(np.einsum("ij,jk,ik->i", diff, fit["inv_cov"], diff), 0.0)
        f_stat = ((n_tr * (n_tr - p)) / ((n_tr - 1.0) * (n_tr + 1.0) * p)) * d2
        return stats.f.sf(f_stat, p, n_tr - p).astype(np.float64)

    @staticmethod
    def fit_one_sided_3d(kmat_real: np.ndarray, weights=(0.45, 0.40, 0.15)) -> dict:
        """ORACLE-SIGN ABLATION: ComGenVid-informed hand-picked signs (+step, -dir_coh, +step_iqr_ratio)."""
        signs = np.array([+1.0, -1.0, +1.0], dtype=np.float64)
        wts = np.array(weights, dtype=np.float64)
        X = np.asarray(kmat_real, dtype=np.float64)[:, :3]
        meds = np.median(X, axis=0)
        iqrs = np.maximum(np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0), 1e-6)
        raw_tr = np.sum(wts[None, :] * np.clip(signs[None, :] * (X - meds[None, :]) / iqrs[None, :], -3.5, 3.5), axis=1)
        return {"meds": meds, "iqrs": iqrs, "signs": signs, "wts": wts, "calib_sorted": np.sort(raw_tr)}

    @staticmethod
    def score_one_sided_3d(fit: dict, kmat: np.ndarray) -> np.ndarray:
        X = np.asarray(kmat, dtype=np.float64)[:, :3]
        raw = np.sum(
            fit["wts"][None, :] * np.clip(fit["signs"][None, :] * (X - fit["meds"][None, :]) / fit["iqrs"][None, :], -3.5, 3.5),
            axis=1,
        )
        return np.searchsorted(fit["calib_sorted"], raw, side="right") / len(fit["calib_sorted"])

    @staticmethod
    def combine(
        s_pct: np.ndarray,
        t_pct_off: np.ndarray,
        k_pct: np.ndarray,
        w_act: np.ndarray,
        beta: float,
    ) -> np.ndarray:
        return (1.0 - w_act) * s_pct + w_act * ((1.0 - beta) * 0.5 * (s_pct + t_pct_off) + beta * k_pct)


def fit_kfold_kinematics(
    bench: STALLPlusKBenchmark,
    kmat_real: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> dict:
    """Fit 5-fold real-only kinematic models (grouped when source clusters are provided)."""
    n = len(kmat_real)
    if groups is not None and len(np.unique(groups)) >= n_splits:
        splitter = GroupKFold(n_splits=n_splits).split(np.arange(n), groups=groups)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n))
    oof_2d = np.zeros(n, dtype=np.float64)
    oof_1d = np.zeros(n, dtype=np.float64)
    fits_2d, fits_1d, splits = [], [], []
    for tr_i, va_i in splitter:
        f2 = bench.fit_two_sided_4d(kmat_real[tr_i])
        f1 = bench.fit_one_sided_3d(kmat_real[tr_i])
        oof_2d[va_i] = bench.score_two_sided_4d(f2, kmat_real[va_i])
        oof_1d[va_i] = bench.score_one_sided_3d(f1, kmat_real[va_i])
        fits_2d.append(f2)
        fits_1d.append(f1)
        splits.append((tr_i, va_i))
    return {"splits": splits, "fits_2d": fits_2d, "fits_1d": fits_1d, "oof_2d": oof_2d, "oof_1d": oof_1d}


def score_single_fold(fit: dict, kmat: np.ndarray, mode: str) -> np.ndarray:
    """Score clips through a single fold model (preserving real/AI variance symmetry)."""
    if mode == "two_sided":
        return STALLPlusKBenchmark.score_two_sided_4d(fit, kmat)
    return STALLPlusKBenchmark.score_one_sided_3d(fit, kmat)


def score_kfold_ensemble(fits: list[dict], kmat: np.ndarray, mode: str) -> np.ndarray:
    """Score clips by averaging outputs of the exact K fold models (only for fully blind domains)."""
    return np.mean([score_single_fold(f, kmat, mode) for f in fits], axis=0)


def fit_kfold_shrink_cdfs(s_real: np.ndarray, t_real: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build per-fold empirical CDFs for controlled spectral shrinkage."""
    cdfs = []
    for tr_i, _ in splits:
        cs = np.sort(s_real[tr_i])
        t_tr = t_real[tr_i]
        t_tr_fin = t_tr[np.isfinite(t_tr)]
        ct = np.sort(t_tr_fin if len(t_tr_fin) > 0 else t_tr)
        cdfs.append((cs, ct))
    return cdfs


def score_shrink_single(cs: np.ndarray, ct: np.ndarray, s_te: np.ndarray, t_te: np.ndarray, w_act_te: np.ndarray) -> np.ndarray:
    ps = np.searchsorted(cs, s_te, side="right") / len(cs)
    pt = np.searchsorted(ct, t_te, side="right") / len(ct)
    return (1.0 - w_act_te) * ps + w_act_te * 0.5 * (ps + pt)


def score_shrink_oof_and_ensemble(
    cdfs: list[tuple[np.ndarray, np.ndarray]],
    splits: list[tuple[np.ndarray, np.ndarray]],
    s_real: np.ndarray,
    t_real: np.ndarray,
    w_act_real: np.ndarray,
) -> np.ndarray:
    oof = np.zeros(len(s_real), dtype=np.float64)
    for (cs, ct), (_, va_i) in zip(cdfs, splits):
        oof[va_i] = score_shrink_single(cs, ct, s_real[va_i], t_real[va_i], w_act_real[va_i])
    return oof


def score_shrink_ensemble(
    cdfs: list[tuple[np.ndarray, np.ndarray]],
    s_te: np.ndarray,
    t_te: np.ndarray,
    w_act_te: np.ndarray,
) -> np.ndarray:
    return np.mean([score_shrink_single(cs, ct, s_te, t_te, w_act_te) for cs, ct in cdfs], axis=0)


def _cluster_index_groups(n: int, clusters: np.ndarray | None) -> list[np.ndarray] | None:
    if clusters is None:
        return None
    cl = np.asarray(clusters)
    if len(cl) != n:
        raise ValueError(f"Cluster length {len(cl)} != sample length {n}")
    uniq = {}
    for idx, cid in enumerate(cl):
        uniq.setdefault(cid, []).append(idx)
    return [np.asarray(idxs, dtype=np.int64) for idxs in uniq.values()]


def holm_bonferroni_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for a family of tests."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted


def _cluster_inverse(n: int, clusters: np.ndarray | None) -> tuple[np.ndarray, int]:
    if clusters is None:
        return np.arange(n, dtype=np.int64), n
    cl = np.asarray(clusters)
    if len(cl) != n:
        raise ValueError(f"Cluster length {len(cl)} != sample length {n}")
    _, inv = np.unique(cl, return_inverse=True)
    return inv.astype(np.int64), int(inv.max()) + 1 if n > 0 else 0


def paired_bootstrap_delta_auc(
    real_a,
    fake_a,
    real_b,
    fake_b,
    B: int = 1000,
    seed: int = 42,
    real_clusters: np.ndarray | None = None,
    fake_clusters: np.ndarray | None = None,
) -> dict:
    """Cluster-blocked paired bootstrap with Phipson-Smyth continuity-corrected p-value."""
    real_a = np.asarray(real_a, dtype=np.float64)
    fake_a = np.asarray(fake_a, dtype=np.float64)
    real_b = np.asarray(real_b, dtype=np.float64)
    fake_b = np.asarray(fake_b, dtype=np.float64)
    nr, nf = len(real_a), len(fake_a)
    y_obs = np.r_[np.ones(nr), np.zeros(nf)]
    sa_all = np.r_[real_a, fake_a]
    sb_all = np.r_[real_b, fake_b]
    auc_a = float(roc_auc_score(y_obs, sa_all))
    auc_b = float(roc_auc_score(y_obs, sb_all))

    r_inv, n_r_cl = _cluster_inverse(nr, real_clusters)
    f_inv, n_f_cl = _cluster_inverse(nf, fake_clusters)

    rng = np.random.default_rng(seed)
    deltas = np.empty(B, dtype=np.float64)
    for b in range(B):
        wr = np.bincount(rng.integers(0, n_r_cl, size=n_r_cl), minlength=n_r_cl)[r_inv]
        wf = np.bincount(rng.integers(0, n_f_cl, size=n_f_cl), minlength=n_f_cl)[f_inv]
        sw = np.r_[wr, wf]
        deltas[b] = roc_auc_score(y_obs, sb_all, sample_weight=sw) - roc_auc_score(
            y_obs, sa_all, sample_weight=sw
        )
    k_lo = int(np.sum(deltas <= 0.0))
    k_hi = int(np.sum(deltas >= 0.0))
    p_two = float(min(1.0, 2.0 * (min(k_lo, k_hi) + 1.0) / (B + 1.0)))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta": auc_b - auc_a,
        "delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "p_bootstrap": p_two,
        "n_real_clusters": int(n_r_cl),
        "n_fake_clusters": int(n_f_cl),
    }


def main() -> None:
    t0 = time.time()
    params = dict(np.load(REPO / "precomputed" / "stall_params_vatex_dino_v3.npz"))
    bench = STALLPlusKBenchmark(params)

    print("1/5 Extracting ComGenVid (5,098) + white-box attacks + static-real stress tests...", flush=True)
    cgv = np.load(REPO / "cache" / "embeddings" / "comgenvid" / "comgenvid_2s_exact.npz", allow_pickle=False)
    embs_cgv = cgv["embeddings"].astype(np.float32)
    models = cgv["source_model"]
    idx_m, idx_s, idx_v, idx_fk = models == "MSVD", models == "Sora", models == "VEO3", cgv["subset"] == "annotated"

    # Load exact 2_sec_idxs and fps for ComGenVid (delta-t cadence normalization)
    cgv_meta = {}
    with (REPO / "cache" / "embeddings" / "comgenvid" / "metadata.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cgv_meta[str(rec["file_name"])] = rec
    cgv_fidxs = np.array([cgv_meta[str(fn)]["2_sec_idxs"] for fn in cgv["file_name"]], dtype=np.float64)
    cgv_fps = np.array([float(cgv_meta[str(fn)]["fps"]) for fn in cgv["file_name"]], dtype=np.float64)

    D_cgv = bench.extract_all_base(embs_cgv, need_ll=True, frame_idxs=cgv_fidxs, fps=cgv_fps)

    # White-box attacks on 3,400 Sora+VEO3 clips (orthonormal V_tail using lam_s_reg)
    V_tail = (bench.W_s[:, bench.ord_s[768:]] * np.sqrt(bench.lam_s_reg[bench.ord_s[768:]]).astype(np.float32)[None, :]).astype(np.float32)
    fk_e = embs_cgv[idx_fk]
    fk_fidxs, fk_fps = cgv_fidxs[idx_fk], cgv_fps[idx_fk]
    embs_d50 = (fk_e - 0.5 * mm3(mm3(fk_e - bench.mu_s[None, None, :], V_tail), V_tail.T)).astype(np.float32)
    embs_d100 = (fk_e - 1.0 * mm3(mm3(fk_e - bench.mu_s[None, None, :], V_tail), V_tail.T)).astype(np.float32)
    embs_frz = np.repeat(fk_e[:, :1, :], 16, axis=1)
    # Partial-freeze stress test (15 identical frames + 1 active transition; all_static is False)
    embs_frz_1step = np.repeat(fk_e[:, :1, :], 16, axis=1)
    embs_frz_1step[:, -1, :] = fk_e[:, -1, :]
    D_d50 = bench.extract_all_base(embs_d50, frame_idxs=fk_fidxs, fps=fk_fps)
    D_d100 = bench.extract_all_base(embs_d100, frame_idxs=fk_fidxs, fps=fk_fps)
    D_frz = bench.extract_all_base(embs_frz, frame_idxs=fk_fidxs, fps=fk_fps)
    D_frz1 = bench.extract_all_base(embs_frz_1step, frame_idxs=fk_fidxs, fps=fk_fps)

    # Synthetic static-real stress tests on genuine MSVD real clips (1,698)
    real_e = embs_cgv[idx_m]
    m_fidxs, m_fps = cgv_fidxs[idx_m], cgv_fps[idx_m]
    embs_real_freeze = np.repeat(real_e[:, :1, :], 16, axis=1)
    embs_real_tripod15 = (real_e[:, :1, :] + 0.15 * (real_e - real_e[:, :1, :])).astype(np.float32)
    embs_real_tripod30 = (real_e[:, :1, :] + 0.30 * (real_e - real_e[:, :1, :])).astype(np.float32)
    D_rfrz = bench.extract_all_base(embs_real_freeze, frame_idxs=m_fidxs, fps=m_fps)
    D_rtrip15 = bench.extract_all_base(embs_real_tripod15, frame_idxs=m_fidxs, fps=m_fps)
    D_rtrip30 = bench.extract_all_base(embs_real_tripod30, frame_idxs=m_fidxs, fps=m_fps)

    print("2/5 Extracting Branch 1 audited real domains (453 clips)...", flush=True)
    BUNDLE = REPO / "cache" / "embeddings" / "spatial_failure_bundle"
    b1_cluster_lookup = {}
    with (REPO / "reports" / "data" / "branch1_all453_detailed.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            b1_cluster_lookup[str(row["id"])] = str(row["source_cluster"])
    D_b1 = {}
    b1_clusters = {}
    for c in CATS:
        b_npz = np.load(BUNDLE / c / "embeddings_2s.npz", allow_pickle=False)
        b_manifest = {str(r["id"]): r for r in json.loads((BUNDLE / c / "manifest.json").read_text(encoding="utf-8"))}
        b_fidxs = np.array([b_manifest[str(cid)]["2_sec_idxs"] for cid in b_npz["ids"]], dtype=np.float64)
        b_fps = np.array([float(b_manifest[str(cid)]["fps"]) for cid in b_npz["ids"]], dtype=np.float64)
        D_b1[c] = bench.extract_all_base(b_npz["embeddings"].astype(np.float32), frame_idxs=b_fidxs, fps=b_fps)
        b1_clusters[c] = np.array([b1_cluster_lookup.get(str(cid), f"{c}:{cid}") for cid in b_npz["ids"]])

    print("3/5 Extracting 1s vs. 2s half-window stability on ComGenVid...", flush=True)
    c_s_1s = np.sort(np.max(params["calib_ll_spat"][:, :8], axis=1))
    c_t_1s = np.sort(np.min(params["calib_ll_temp"][:, :7], axis=1))
    D_1a = bench.extract_all_base(embs_cgv[:, :8, :], frame_idxs=cgv_fidxs[:, :8], fps=cgv_fps)
    D_1b = bench.extract_all_base(embs_cgv[:, 8:, :], frame_idxs=cgv_fidxs[:, 8:], fps=cgv_fps)

    def st_1s(start_f: int, w_act_arr: np.ndarray):
        ps = np.searchsorted(c_s_1s, np.max(D_cgv["s_ll"][:, start_f : start_f + 8], axis=1), side="right") / len(c_s_1s)
        t_slice = D_cgv["t_ll_off"][:, start_f : start_f + 7]
        pt = np.searchsorted(c_t_1s, np.min(t_slice, axis=1), side="right") / len(c_t_1s)
        all_static_1s = np.all(np.isinf(t_slice), axis=1)
        off = np.where(all_static_1s, ps, 0.5 * (ps + pt))
        safe = (1.0 - w_act_arr) * ps + w_act_arr * 0.5 * (ps + pt)
        return ps, pt, off, safe

    ps1a, pt1a, st1a_off, st1a_safe = st_1s(0, D_1a["w_act"])
    ps1b, pt1b, st1b_off, st1b_safe = st_1s(8, D_1b["w_act"])

    print("4/5 Multi-threaded extraction of ALL 28,453 VideoFeedback clips (incl. ShrinkLog & kinematics)...", flush=True)
    vf_idx_lookup = {}
    with (REPO / "index_2s.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["subset"], row["source_model"], Path(row["video_path"]).name)
            vf_idx_lookup[key] = (json.loads(row["2_sec_idxs"]), float(row["fps"]))

    with (REPO / "scores_2s.csv").open(encoding="utf-8") as f:
        vf_rows = list(csv.DictReader(f))
    vf_root = REPO / "embeddings_2s"
    valid_vf = []
    for r in vf_rows:
        p = vf_root / r["subset"] / r["source_model"] / f"{Path(r['filename']).stem}_2s.pt"
        if p.exists():
            fidxs_v, fps_v = vf_idx_lookup[(r["subset"], r["source_model"], r["filename"])]
            valid_vf.append((r, p, fidxs_v, fps_v))

    vf_subsets = np.array([r["subset"] for r, _, _, _ in valid_vf])
    vf_models = np.array([r["source_model"] for r, _, _, _ in valid_vf])
    n_vf = len(valid_vf)

    D_vf = {
        "s_pct": np.empty(n_vf, dtype=np.float64),
        "t_pct_off": np.empty(n_vf, dtype=np.float64),
        "w_act": np.empty(n_vf, dtype=np.float64),
        "stall_off": np.empty(n_vf, dtype=np.float64),
        "stall_safe": np.empty(n_vf, dtype=np.float64),
        "zero_frac": np.empty(n_vf, dtype=np.float64),
        "med_step": np.empty(n_vf, dtype=np.float64),
        "dir_coh": np.empty(n_vf, dtype=np.float64),
        "step_cv": np.empty(n_vf, dtype=np.float64),
        "step_iqr_ratio": np.empty(n_vf, dtype=np.float64),
        "spread": np.empty(n_vf, dtype=np.float64),
        "kmat": np.empty((n_vf, 4), dtype=np.float64),
    }
    for sname, _, _ in SHRINK_CONFIGS:
        D_vf[f"{sname}_s"] = np.empty(n_vf, dtype=np.float64)
        D_vf[f"{sname}_t"] = np.empty(n_vf, dtype=np.float64)

    chunk = 1024
    with ThreadPoolExecutor(max_workers=8) as ex:
        for start in range(0, n_vf, chunk):
            end = min(start + chunk, n_vf)
            sl = valid_vf[start:end]
            eb = np.stack(list(ex.map(load_pt_float32, [p for _, p, _, _ in sl])), axis=0)
            fb = np.array([fi for _, _, fi, _ in sl], dtype=np.float64)
            fpb = np.array([fp for _, _, _, fp in sl], dtype=np.float64)
            db = bench.extract_all_base(eb, need_ll=False, frame_idxs=fb, fps=fpb)
            for key in D_vf:
                D_vf[key][start:end] = db[key]

    vf_is_real = vf_subsets == "real"
    vf_is_fake = vf_subsets == "annotated"
    print(f"    Extracted ALL 34,004 clips in {time.time() - t0:.1f}s!\n", flush=True)

    # ------------------------------------------------------------------
    # Fit Calibration A: MSVD Real (N=1,698), source-video GroupKFold & per-fold symmetric scoring
    # ------------------------------------------------------------------
    print("5/5 Running full comparisons, reverse-blind calibration swap, and static-real audits...", flush=True)
    msvd_idx = np.where(idx_m)[0]
    msvd_clusters = np.array([str(fn).rsplit("_", 2)[0] for fn in cgv["filename"][idx_m]])
    kf_msvd = fit_kfold_kinematics(bench, D_cgv["kmat"][idx_m], n_splits=5, seed=42, groups=msvd_clusters)
    splits_m = kf_msvd["splits"]
    fit2_msvd_cond = float(np.mean([f["cond"] for f in kf_msvd["fits_2d"]]))

    # Load VideoFeedback prompt groups for cluster-blocked bootstrap (fallback to filename if unavailable)
    vf_prompt_map = {}
    try:
        from huggingface_hub import hf_hub_download
        import pandas as pd

        p_tr = hf_hub_download("TIGER-Lab/VideoFeedback", filename="annotated/train-00000-of-00001.parquet", repo_type="dataset", local_files_only=True)
        p_te = hf_hub_download("TIGER-Lab/VideoFeedback", filename="annotated/test-00000-of-00001.parquet", repo_type="dataset", local_files_only=True)
        df_vp = pd.concat([pd.read_parquet(p_tr, columns=["id", "text prompt"]), pd.read_parquet(p_te, columns=["id", "text prompt"])], ignore_index=True)
        vf_prompt_map = dict(zip(df_vp["id"].astype(str), df_vp["text prompt"].fillna("").astype(str)))
    except Exception:
        vf_prompt_map = {}
    vf_fnames = np.array([r["filename"] for r, _, _, _ in valid_vf])
    vf_real_clusters = vf_fnames[vf_is_real]
    vf_fake_clusters = np.array([vf_prompt_map.get(Path(fn).stem, fn) for fn in vf_fnames[vf_is_fake]])
    opt_clusters = np.concatenate([b1_clusters[c] for c in ("Quang_Hoc_Duoi_Nuoc", "Phan_Chieu_Mat_Nuoc", "Quang_Hoc_Noi_Soi")])

    # Per-fold 1s half-window fits (grouped by MSVD YouTube video across 1a & 1b)
    fits_2d_1s, fits_1d_1s = [], []
    for tr_i, _ in splits_m:
        tr = msvd_idx[tr_i]
        kmat_1s_tr = np.vstack([D_1a["kmat"][tr], D_1b["kmat"][tr]])
        fits_2d_1s.append(bench.fit_two_sided_4d(kmat_1s_tr))
        fits_1d_1s.append(bench.fit_one_sided_3d(kmat_1s_tr))

    # Per-fold controlled ShrinkLog / ShrinkPct CDFs (2s and 1s separately)
    shrink_cdfs_2s = {}
    shrink_cdfs_1s = {}
    for sname, _, _ in SHRINK_CONFIGS:
        sk, tk = f"{sname}_s", f"{sname}_t"
        shrink_cdfs_2s[sname] = fit_kfold_shrink_cdfs(D_cgv[sk][idx_m], D_cgv[tk][idx_m], splits_m)
        cdfs1 = []
        for tr_i, _ in splits_m:
            tr = msvd_idx[tr_i]
            s1_tr = np.r_[D_1a[sk][tr], D_1b[sk][tr]]
            t1_tr = np.r_[D_1a[tk][tr], D_1b[tk][tr]]
            t1_fin = t1_tr[np.isfinite(t1_tr)]
            cdfs1.append((np.sort(s1_tr), np.sort(t1_fin if len(t1_fin) > 0 else t1_tr)))
        shrink_cdfs_1s[sname] = cdfs1

    def score_fold_bundle(mode: str, param, fi: int) -> dict:
        """Score ALL splits through the exact same single fold model fi (eliminating OOF-vs-ensemble asymmetry)."""
        _, va_i = splits_m[fi]
        va_m = msvd_idx[va_i]
        if mode == "official":
            return {
                "m": D_cgv["stall_off"][va_m], "s": D_cgv["stall_off"][idx_s], "v": D_cgv["stall_off"][idx_v],
                "b1": {c: D_b1[c]["stall_off"] for c in CATS},
                "d50": D_d50["stall_off"], "d100": D_d100["stall_off"],
                "frz": D_frz["stall_off"], "frz1": D_frz1["stall_off"],
                "vf": D_vf["stall_off"],
                "1a_m": st1a_off[va_m], "1b_m": st1b_off[va_m],
                "1a_fk": st1a_off[idx_fk], "1b_fk": st1b_off[idx_fk],
                "rfrz": D_rfrz["stall_off"][va_i], "rt15": D_rtrip15["stall_off"][va_i], "rt30": D_rtrip30["stall_off"][va_i],
            }
        if mode in ("shrink", "shrink_pct"):
            sname = str(param) if mode == "shrink" else "ShrinkLog_2e-2_1e-3"
            sk, tk = f"{sname}_s", f"{sname}_t"
            cs2, ct2 = shrink_cdfs_2s[sname][fi]
            cs1, ct1 = shrink_cdfs_1s[sname][fi]
            return {
                "m": score_shrink_single(cs2, ct2, D_cgv[sk][va_m], D_cgv[tk][va_m], D_cgv["w_act"][va_m]),
                "s": score_shrink_single(cs2, ct2, D_cgv[sk][idx_s], D_cgv[tk][idx_s], D_cgv["w_act"][idx_s]),
                "v": score_shrink_single(cs2, ct2, D_cgv[sk][idx_v], D_cgv[tk][idx_v], D_cgv["w_act"][idx_v]),
                "b1": {c: score_shrink_single(cs2, ct2, D_b1[c][sk], D_b1[c][tk], D_b1[c]["w_act"]) for c in CATS},
                "d50": score_shrink_single(cs2, ct2, D_d50[sk], D_d50[tk], D_d50["w_act"]),
                "d100": score_shrink_single(cs2, ct2, D_d100[sk], D_d100[tk], D_d100["w_act"]),
                "frz": score_shrink_single(cs2, ct2, D_frz[sk], D_frz[tk], D_frz["w_act"]),
                "frz1": score_shrink_single(cs2, ct2, D_frz1[sk], D_frz1[tk], D_frz1["w_act"]),
                "vf": score_shrink_single(cs2, ct2, D_vf[sk], D_vf[tk], D_vf["w_act"]),
                "1a_m": score_shrink_single(cs1, ct1, D_1a[sk][va_m], D_1a[tk][va_m], D_1a["w_act"][va_m]),
                "1b_m": score_shrink_single(cs1, ct1, D_1b[sk][va_m], D_1b[tk][va_m], D_1b["w_act"][va_m]),
                "1a_fk": score_shrink_single(cs1, ct1, D_1a[sk][idx_fk], D_1a[tk][idx_fk], D_1a["w_act"][idx_fk]),
                "1b_fk": score_shrink_single(cs1, ct1, D_1b[sk][idx_fk], D_1b[tk][idx_fk], D_1b["w_act"][idx_fk]),
                "rfrz": score_shrink_single(cs2, ct2, D_rfrz[sk][va_i], D_rfrz[tk][va_i], D_rfrz["w_act"][va_i]),
                "rt15": score_shrink_single(cs2, ct2, D_rtrip15[sk][va_i], D_rtrip15[tk][va_i], D_rtrip15["w_act"][va_i]),
                "rt30": score_shrink_single(cs2, ct2, D_rtrip30[sk][va_i], D_rtrip30[tk][va_i], D_rtrip30["w_act"][va_i]),
            }
        beta = float(param)
        f2 = kf_msvd["fits_2d"][fi] if mode == "two_sided" else kf_msvd["fits_1d"][fi]
        f1 = fits_2d_1s[fi] if mode == "two_sided" else fits_1d_1s[fi]
        return {
            "m": bench.combine(D_cgv["s_pct"][va_m], D_cgv["t_pct_off"][va_m], score_single_fold(f2, D_cgv["kmat"][va_m], mode), D_cgv["w_act"][va_m], beta),
            "s": bench.combine(D_cgv["s_pct"][idx_s], D_cgv["t_pct_off"][idx_s], score_single_fold(f2, D_cgv["kmat"][idx_s], mode), D_cgv["w_act"][idx_s], beta),
            "v": bench.combine(D_cgv["s_pct"][idx_v], D_cgv["t_pct_off"][idx_v], score_single_fold(f2, D_cgv["kmat"][idx_v], mode), D_cgv["w_act"][idx_v], beta),
            "b1": {c: bench.combine(D_b1[c]["s_pct"], D_b1[c]["t_pct_off"], score_single_fold(f2, D_b1[c]["kmat"], mode), D_b1[c]["w_act"], beta) for c in CATS},
            "d50": bench.combine(D_d50["s_pct"], D_d50["t_pct_off"], score_single_fold(f2, D_d50["kmat"], mode), D_d50["w_act"], beta),
            "d100": bench.combine(D_d100["s_pct"], D_d100["t_pct_off"], score_single_fold(f2, D_d100["kmat"], mode), D_d100["w_act"], beta),
            "frz": bench.combine(D_frz["s_pct"], D_frz["t_pct_off"], score_single_fold(f2, D_frz["kmat"], mode), D_frz["w_act"], beta),
            "frz1": bench.combine(D_frz1["s_pct"], D_frz1["t_pct_off"], score_single_fold(f2, D_frz1["kmat"], mode), D_frz1["w_act"], beta),
            "vf": bench.combine(D_vf["s_pct"], D_vf["t_pct_off"], score_single_fold(f2, D_vf["kmat"], mode), D_vf["w_act"], beta),
            "1a_m": bench.combine(ps1a[va_m], pt1a[va_m], score_single_fold(f1, D_1a["kmat"][va_m], mode), D_1a["w_act"][va_m], beta),
            "1b_m": bench.combine(ps1b[va_m], pt1b[va_m], score_single_fold(f1, D_1b["kmat"][va_m], mode), D_1b["w_act"][va_m], beta),
            "1a_fk": bench.combine(ps1a[idx_fk], pt1a[idx_fk], score_single_fold(f1, D_1a["kmat"][idx_fk], mode), D_1a["w_act"][idx_fk], beta),
            "1b_fk": bench.combine(ps1b[idx_fk], pt1b[idx_fk], score_single_fold(f1, D_1b["kmat"][idx_fk], mode), D_1b["w_act"][idx_fk], beta),
            "rfrz": bench.combine(D_rfrz["s_pct"][va_i], D_rfrz["t_pct_off"][va_i], score_single_fold(f2, D_rfrz["kmat"][va_i], mode), D_rfrz["w_act"][va_i], beta),
            "rt15": bench.combine(D_rtrip15["s_pct"][va_i], D_rtrip15["t_pct_off"][va_i], score_single_fold(f2, D_rtrip15["kmat"][va_i], mode), D_rtrip15["w_act"][va_i], beta),
            "rt30": bench.combine(D_rtrip30["s_pct"][va_i], D_rtrip30["t_pct_off"][va_i], score_single_fold(f2, D_rtrip30["kmat"][va_i], mode), D_rtrip30["w_act"][va_i], beta),
        }

    # Assemble all candidate models
    config_defs = [
        ("Official_STALL", "official", 0.0),
        ("STALL_FrozenPatch_Only", "two_sided", 0.0),
        ("ShrinkLog_0_0", "shrink", "ShrinkLog_0_0"),
        ("ShrinkLog_2e-2_1e-3", "shrink", "ShrinkLog_2e-2_1e-3"),
        ("ShrinkLog_5e-2_2e-3", "shrink", "ShrinkLog_5e-2_2e-3"),
        ("ShrinkPct_2e-2_1e-3", "shrink_pct", 0.0),
        ("OneSided_STALL_Plus_K_beta015", "one_sided", 0.15),
        ("OneSided_STALL_Plus_K_beta020", "one_sided", 0.20),
        ("OneSided_STALL_Plus_K_beta033", "one_sided", 0.33),
        ("OneSided_Kin_Only", "one_sided", 1.00),
        ("TwoSided_STALL_Plus_K_beta010", "two_sided", 0.10),
        ("TwoSided_STALL_Plus_K_beta015", "two_sided", 0.15),
        ("TwoSided_STALL_Plus_K_beta020", "two_sided", 0.20),
        ("TwoSided_STALL_Plus_K_beta025", "two_sided", 0.25),
        ("TwoSided_STALL_Plus_K_beta033", "two_sided", 0.33),
        ("TwoSided_Kin_4D_Only", "two_sided", 1.00),
    ]

    # Kinematic medians for ALL 7 real domains + Sora + VEO3 + ALL 10 VideoFeedback generators
    goldilocks = {}
    all_groups = [
        ("MSVD (Real)", D_cgv["med_step"][idx_m], D_cgv["dir_coh"][idx_m], D_cgv["step_cv"][idx_m], D_cgv["spread"][idx_m]),
        ("VideoFeedback Real (DiDeMo+P70M)", D_vf["med_step"][vf_is_real], D_vf["dir_coh"][vf_is_real], D_vf["step_cv"][vf_is_real], D_vf["spread"][vf_is_real]),
        ("UCF101 (Real Control)", D_b1["Doi_Chung_UCF101"]["med_step"], D_b1["Doi_Chung_UCF101"]["dir_coh"], D_b1["Doi_Chung_UCF101"]["step_cv"], D_b1["Doi_Chung_UCF101"]["spread"]),
        ("Stage Puppetry (Real)", D_b1["Mua_Roi"]["med_step"], D_b1["Mua_Roi"]["dir_coh"], D_b1["Mua_Roi"]["step_cv"], D_b1["Mua_Roi"]["spread"]),
        ("Underwater (Real Optical)", D_b1["Quang_Hoc_Duoi_Nuoc"]["med_step"], D_b1["Quang_Hoc_Duoi_Nuoc"]["dir_coh"], D_b1["Quang_Hoc_Duoi_Nuoc"]["step_cv"], D_b1["Quang_Hoc_Duoi_Nuoc"]["spread"]),
        ("Water Reflections (Real Optical)", D_b1["Phan_Chieu_Mat_Nuoc"]["med_step"], D_b1["Phan_Chieu_Mat_Nuoc"]["dir_coh"], D_b1["Phan_Chieu_Mat_Nuoc"]["step_cv"], D_b1["Phan_Chieu_Mat_Nuoc"]["spread"]),
        ("Clinical Endoscopy (Real Optical)", D_b1["Quang_Hoc_Noi_Soi"]["med_step"], D_b1["Quang_Hoc_Noi_Soi"]["dir_coh"], D_b1["Quang_Hoc_Noi_Soi"]["step_cv"], D_b1["Quang_Hoc_Noi_Soi"]["spread"]),
        ("Sora (Modern AI)", D_cgv["med_step"][idx_s], D_cgv["dir_coh"][idx_s], D_cgv["step_cv"][idx_s], D_cgv["spread"][idx_s]),
        ("VEO3 (Modern AI)", D_cgv["med_step"][idx_v], D_cgv["dir_coh"][idx_v], D_cgv["step_cv"][idx_v], D_cgv["spread"][idx_v]),
    ]
    for mname in sorted(set(vf_models[vf_is_fake])):
        mk = vf_models == mname
        all_groups.append((f"VF:{mname}", D_vf["med_step"][mk], D_vf["dir_coh"][mk], D_vf["step_cv"][mk], D_vf["spread"][mk]))
    for lbl, ms, dc, cv, sp in all_groups:
        goldilocks[lbl] = {
            "N": int(len(ms)),
            "med_step": float(np.median(ms)),
            "dir_coh": float(np.median(dc)),
            "step_cv": float(np.median(cv)),
            "spread": float(np.median(sp)),
        }

    # Natural zero_frac audit across all 6,231 real clips and 27,773 AI clips
    def zf_stats(arr: np.ndarray) -> dict:
        return {
            "N": int(len(arr)),
            "n_any_zero_step": int(np.sum(arr > 0)),
            "pct_any_zero_step": float(100.0 * np.mean(arr > 0)),
            "n_ge_25pct": int(np.sum(arr >= 0.25)),
            "n_ge_50pct_hard_reject": int(np.sum(arr >= 0.50)),
            "pct_ge_50pct_hard_reject": float(100.0 * np.mean(arr >= 0.50)),
        }

    all_b1_zf = np.concatenate([D_b1[c]["zero_frac"] for c in CATS])
    all_real_zf = np.concatenate([D_cgv["zero_frac"][idx_m], D_vf["zero_frac"][vf_is_real], all_b1_zf])
    all_ai_zf = np.concatenate([D_cgv["zero_frac"][idx_fk], D_vf["zero_frac"][vf_is_fake]])
    natural_zero_frac_audit = {
        "msvd_real": zf_stats(D_cgv["zero_frac"][idx_m]),
        "vf_real": zf_stats(D_vf["zero_frac"][vf_is_real]),
        "branch1_all_real": zf_stats(all_b1_zf),
        "all_6231_real": zf_stats(all_real_zf),
        "comgenvid_ai": zf_stats(D_cgv["zero_frac"][idx_fk]),
        "vf_ai": zf_stats(D_vf["zero_frac"][vf_is_fake]),
        "all_27773_ai": zf_stats(all_ai_zf),
    }

    # Slowest-10% and slowest-5% real masks for static-real / slow-camera FPR audit
    msvd_slow10 = D_cgv["med_step"][idx_m] <= np.quantile(D_cgv["med_step"][idx_m], 0.10)
    msvd_slow05 = D_cgv["med_step"][idx_m] <= np.quantile(D_cgv["med_step"][idx_m], 0.05)
    vf_real_ms = D_vf["med_step"][vf_is_real]
    vf_slow10 = vf_real_ms <= np.quantile(vf_real_ms, 0.10)
    vf_slow05 = vf_real_ms <= np.quantile(vf_real_ms, 0.05)

    out_summary = {
        "method": "STALL+K Comparative Benchmark (Official vs ShrinkLog vs ShrinkPct vs One-Sided [Oracle-Sign Ablation] vs True Two-Sided 4D Hotelling-F)",
        "oracle_sign_ablation_configs": [c for c, m, _ in config_defs if m == "one_sided"],
        "vatex_npz_keys": sorted(list(params.keys())),
        "kin_cov_condition_number_msvd": fit2_msvd_cond,
        "goldilocks_medians": goldilocks,
        "natural_zero_frac_audit": natural_zero_frac_audit,
        "configs": {},
        "static_real_risk": {},
        "videofeedback_per_model": {},
        "paired_bootstrap": {},
        "reverse_blind_calib_vf_real": {},
    }

    vf_fake_models_sorted = sorted(set(vf_models[vf_is_fake]))

    # Official STALL Section 3 operating-point MSVD FPRs (matched-FPR parity for Branch 1)
    raw_youden_cutoff = 0.0903
    raw_balanced_cutoff = 0.1637626559924652
    msvd_off_fpr_at_00903 = float(np.mean(D_cgv["stall_off"][idx_m] < raw_youden_cutoff))
    msvd_off_fpr_at_01638 = float(np.mean(D_cgv["stall_off"][idx_m] < raw_balanced_cutoff))

    def _mean_dicts(dicts: list[dict]) -> dict:
        out_d = {}
        for k in dicts[0]:
            v0 = dicts[0][k]
            if isinstance(v0, dict):
                out_d[k] = _mean_dicts([d[k] for d in dicts])
            else:
                out_d[k] = float(np.mean([d[k] for d in dicts]))
        return out_d

    cached_folds = {}
    for cname, mode, param in config_defs:
        fold_bundles = [score_fold_bundle(mode, param, fi) for fi in range(len(splits_m))]
        cached_folds[cname] = fold_bundles
        fold_recs = []
        fold_static = []
        for fi, fb in enumerate(fold_bundles):
            _, va_i = splits_m[fi]
            sc_m, sc_s, sc_v = fb["m"], fb["s"], fb["v"]
            sc_fk = np.r_[sc_s, sc_v]
            sc_b1 = fb["b1"]
            sc_opt = np.r_[sc_b1["Quang_Hoc_Duoi_Nuoc"], sc_b1["Phan_Chieu_Mat_Nuoc"], sc_b1["Quang_Hoc_Noi_Soi"]]
            sc_d50, sc_d100, sc_frz, sc_frz1 = fb["d50"], fb["d100"], fb["frz"], fb["frz1"]
            sc_vf = fb["vf"]
            sc_rfrz, sc_rt15, sc_rt30 = fb["rfrz"], fb["rt15"], fb["rt30"]

            # Strictly real-only operating thresholds computed within fold fi
            tau10 = float(np.quantile(sc_m, 0.10))
            tau05 = float(np.quantile(sc_m, 0.05))
            tau_m00903 = float(raw_youden_cutoff if mode == "official" else np.quantile(sc_m, msvd_off_fpr_at_00903))
            tau_m01638 = float(raw_balanced_cutoff if mode == "official" else np.quantile(sc_m, msvd_off_fpr_at_01638))
            tau10_vf = float(np.quantile(sc_vf[vf_is_real], 0.10))
            tau05_vf = float(np.quantile(sc_vf[vf_is_real], 0.05))
            tau10_1s = float(np.quantile(np.r_[fb["1a_m"], fb["1b_m"]], 0.10))
            disagree_1s = float(100.0 * np.mean((fb["1a_fk"] >= tau10_1s) != (fb["1b_fk"] >= tau10_1s)))

            b1_rec = {}
            for c in CATS:
                lbl = CAT_LABELS[c]
                b1_rec[f"auc_{lbl}"] = float(roc_auc_score(np.r_[np.ones(len(sc_b1[c])), np.zeros(len(sc_fk))], np.r_[sc_b1[c], sc_fk]))
                b1_rec[f"fpr_at_10pct_cutoff_{lbl}_pct"] = float(100.0 * np.mean(sc_b1[c] < tau10))
                b1_rec[f"fpr_at_5pct_cutoff_{lbl}_pct"] = float(100.0 * np.mean(sc_b1[c] < tau05))
                b1_rec[f"fpr_at_matched_00903_cutoff_{lbl}_pct"] = float(100.0 * np.mean(sc_b1[c] < tau_m00903))
                b1_rec[f"fpr_at_matched_01638_cutoff_{lbl}_pct"] = float(100.0 * np.mean(sc_b1[c] < tau_m01638))
                b1_rec[f"fpr_at_raw_00903_cutoff_{lbl}_pct"] = float(100.0 * np.mean(sc_b1[c] < raw_youden_cutoff))
            b1_rec["auc_pooled_optical"] = float(roc_auc_score(np.r_[np.ones(len(sc_opt)), np.zeros(len(sc_fk))], np.r_[sc_opt, sc_fk]))
            b1_rec["fpr_at_10pct_cutoff_pooled_optical_pct"] = float(100.0 * np.mean(sc_opt < tau10))
            b1_rec["fpr_at_5pct_cutoff_pooled_optical_pct"] = float(100.0 * np.mean(sc_opt < tau05))
            b1_rec["fpr_at_matched_00903_cutoff_pooled_optical_pct"] = float(100.0 * np.mean(sc_opt < tau_m00903))
            b1_rec["fpr_at_matched_01638_cutoff_pooled_optical_pct"] = float(100.0 * np.mean(sc_opt < tau_m01638))
            b1_rec["fpr_at_raw_00903_cutoff_pooled_optical_pct"] = float(100.0 * np.mean(sc_opt < raw_youden_cutoff))
            b1_rec["msvd_fpr_at_raw_00903_pct"] = float(100.0 * np.mean(sc_m < raw_youden_cutoff))

            vf_per_gen_aucs, vf_per_gen_fnr10, vf_per_gen_fnr05 = [], [], []
            for mname in vf_fake_models_sorted:
                mk = vf_models == mname
                vf_per_gen_aucs.append(float(roc_auc_score(np.r_[np.ones(vf_is_real.sum()), np.zeros(mk.sum())], np.r_[sc_vf[vf_is_real], sc_vf[mk]])))
                vf_per_gen_fnr10.append(float(100.0 * np.mean(sc_vf[mk] >= tau10_vf)))
                vf_per_gen_fnr05.append(float(100.0 * np.mean(sc_vf[mk] >= tau05_vf)))

            fold_recs.append({
                "thresholds": {
                    "msvd_fpr10": tau10,
                    "msvd_fpr05": tau05,
                    "msvd_fpr_matched_00903": tau_m00903,
                    "msvd_fpr_matched_01638": tau_m01638,
                    "msvd_fpr_at_official_00903_pct": float(100.0 * msvd_off_fpr_at_00903),
                    "msvd_fpr_at_official_01638_pct": float(100.0 * msvd_off_fpr_at_01638),
                    "msvd_1s_fpr10": tau10_1s,
                    "vf_fpr10": tau10_vf,
                    "vf_fpr05": tau05_vf,
                },
                "comgenvid": {
                    "auc_pooled": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_fk))], np.r_[sc_m, sc_fk])),
                    "auc_sora": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_s))], np.r_[sc_m, sc_s])),
                    "auc_veo3": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_v))], np.r_[sc_m, sc_v])),
                    "fnr_at_10pct_fpr_pooled_pct": float(100.0 * np.mean(sc_fk >= tau10)),
                    "fnr_at_10pct_fpr_sora_pct": float(100.0 * np.mean(sc_s >= tau10)),
                    "fnr_at_10pct_fpr_veo3_pct": float(100.0 * np.mean(sc_v >= tau10)),
                    "fnr_at_5pct_fpr_pooled_pct": float(100.0 * np.mean(sc_fk >= tau05)),
                    "fnr_at_5pct_fpr_sora_pct": float(100.0 * np.mean(sc_s >= tau05)),
                    "fnr_at_5pct_fpr_veo3_pct": float(100.0 * np.mean(sc_v >= tau05)),
                    "window_1s_disagree_pct": disagree_1s,
                },
                "branch1_real": b1_rec,
                "videofeedback_blind": {
                    "auc_pooled": float(roc_auc_score(np.r_[np.ones(vf_is_real.sum()), np.zeros(vf_is_fake.sum())], np.r_[sc_vf[vf_is_real], sc_vf[vf_is_fake]])),
                    "fnr_at_10pct_fpr_pct": float(100.0 * np.mean(sc_vf[vf_is_fake] >= tau10_vf)),
                    "fnr_at_5pct_fpr_pct": float(100.0 * np.mean(sc_vf[vf_is_fake] >= tau05_vf)),
                    "macro_auc": float(np.mean(vf_per_gen_aucs)),
                    "macro_fnr_at_10pct": float(np.mean(vf_per_gen_fnr10)),
                    "macro_fnr_at_5pct": float(np.mean(vf_per_gen_fnr05)),
                },
                "attacks": {
                    "damp50_auc": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_d50))], np.r_[sc_m, sc_d50])),
                    "damp50_fnr_at_10pct_pct": float(100.0 * np.mean(sc_d50 >= tau10)),
                    "damp50_fnr_at_5pct_pct": float(100.0 * np.mean(sc_d50 >= tau05)),
                    "damp100_auc": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_d100))], np.r_[sc_m, sc_d100])),
                    "frozen_auc": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_frz))], np.r_[sc_m, sc_frz])),
                    "frozen_vs_realfreeze_auc": float(roc_auc_score(np.r_[np.ones(len(sc_rfrz)), np.zeros(len(sc_frz))], np.r_[sc_rfrz, sc_frz])),
                    "frozen_fnr_at_10pct_pct": float(100.0 * np.mean(sc_frz >= tau10)),
                    "frozen_1step_auc": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_frz1))], np.r_[sc_m, sc_frz1])),
                    "frozen_1step_fnr_at_10pct_pct": float(100.0 * np.mean(sc_frz1 >= tau10)),
                },
            })

            s10_va = msvd_slow10[va_i]
            s05_va = msvd_slow05[va_i]
            fold_static.append({
                "msvd_slowest10pct_fpr_at_10pct_cutoff": float(100.0 * np.mean(sc_m[s10_va] < tau10)) if np.any(s10_va) else 0.0,
                "msvd_slowest05pct_fpr_at_10pct_cutoff": float(100.0 * np.mean(sc_m[s05_va] < tau10)) if np.any(s05_va) else 0.0,
                "msvd_slowest10pct_fpr_at_5pct_cutoff": float(100.0 * np.mean(sc_m[s10_va] < tau05)) if np.any(s10_va) else 0.0,
                "vf_real_slowest10pct_fpr_at_10pct_cutoff": float(100.0 * np.mean(sc_vf[vf_is_real][vf_slow10] < tau10_vf)),
                "vf_real_slowest05pct_fpr_at_10pct_cutoff": float(100.0 * np.mean(sc_vf[vf_is_real][vf_slow05] < tau10_vf)),
                "synthetic_real_exact_freeze_fpr_at_10pct": float(100.0 * np.mean(sc_rfrz < tau10)),
                "synthetic_real_tripod15_fpr_at_10pct": float(100.0 * np.mean(sc_rt15 < tau10)),
                "synthetic_real_tripod30_fpr_at_10pct": float(100.0 * np.mean(sc_rt30 < tau10)),
            })

        rec = _mean_dicts(fold_recs)
        b1_rec = rec["branch1_real"]
        out_summary["configs"][cname] = rec
        out_summary["static_real_risk"][cname] = _mean_dicts(fold_static)

        print(
            f"{cname:<29} | CGV={rec['comgenvid']['auc_pooled']:.4f} FNR@10={rec['comgenvid']['fnr_at_10pct_fpr_pooled_pct']:4.1f}% @5={rec['comgenvid']['fnr_at_5pct_fpr_pooled_pct']:4.1f}% | "
            f"VF={rec['videofeedback_blind']['auc_pooled']:.4f} (mac={rec['videofeedback_blind']['macro_auc']:.4f}, @10={rec['videofeedback_blind']['fnr_at_10pct_fpr_pct']:4.1f}%) | "
            f"Opt={b1_rec['auc_pooled_optical']:.3f}(E={b1_rec['auc_endoscopy']:.3f}) Pup={b1_rec['auc_puppetry']:.3f} | "
            f"D50={rec['attacks']['damp50_auc']:.3f} Frz={rec['attacks']['frozen_auc']:.3f} Frz1={rec['attacks']['frozen_1step_auc']:.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Per-generator VideoFeedback comparison (per-fold averaged across 5 folds)
    # ------------------------------------------------------------------
    vf_compare_keys = [
        "Official_STALL",
        "ShrinkLog_2e-2_1e-3",
        "OneSided_STALL_Plus_K_beta015",
        "OneSided_STALL_Plus_K_beta020",
        "OneSided_Kin_Only",
        "TwoSided_STALL_Plus_K_beta015",
        "TwoSided_STALL_Plus_K_beta020",
        "TwoSided_Kin_4D_Only",
    ]
    print("\n--- Per-Generator VideoFeedback Blind Breakdown (ALL 10 Models, N=24,373 AI vs 4,080 Real) ---", flush=True)
    for mname in vf_fake_models_sorted:
        mk = vf_models == mname
        entry = {
            "N": int(mk.sum()),
            "med_step": float(np.median(D_vf["med_step"][mk])),
            "dir_coh": float(np.median(D_vf["dir_coh"][mk])),
            "step_cv": float(np.median(D_vf["step_cv"][mk])),
            "spread": float(np.median(D_vf["spread"][mk])),
            "auc": {},
            "fnr_at_10pct": {},
            "fnr_at_5pct": {},
        }
        for ck in vf_compare_keys:
            aucs_f, f10_f, f05_f = [], [], []
            for fb in cached_folds[ck]:
                svf = fb["vf"]
                t10_vf = float(np.quantile(svf[vf_is_real], 0.10))
                t05_vf = float(np.quantile(svf[vf_is_real], 0.05))
                aucs_f.append(float(roc_auc_score(np.r_[np.ones(vf_is_real.sum()), np.zeros(mk.sum())], np.r_[svf[vf_is_real], svf[mk]])))
                f10_f.append(float(100.0 * np.mean(svf[mk] >= t10_vf)))
                f05_f.append(float(100.0 * np.mean(svf[mk] >= t05_vf)))
            entry["auc"][ck] = float(np.mean(aucs_f))
            entry["fnr_at_10pct"][ck] = float(np.mean(f10_f))
            entry["fnr_at_5pct"][ck] = float(np.mean(f05_f))
        entry["delta_onesided_015"] = entry["auc"]["OneSided_STALL_Plus_K_beta015"] - entry["auc"]["Official_STALL"]
        entry["delta_twosided_015"] = entry["auc"]["TwoSided_STALL_Plus_K_beta015"] - entry["auc"]["Official_STALL"]
        entry["delta_twosided_vs_onesided_015"] = entry["auc"]["TwoSided_STALL_Plus_K_beta015"] - entry["auc"]["OneSided_STALL_Plus_K_beta015"]
        out_summary["videofeedback_per_model"][mname] = entry
        print(
            f"  {mname:<17} (N={entry['N']:4d}, step={entry['med_step']:.2f}, coh={entry['dir_coh']:+.2f}): "
            f"Off={entry['auc']['Official_STALL']:.4f} | "
            f"1S(0.15)={entry['auc']['OneSided_STALL_Plus_K_beta015']:.4f} ({entry['delta_onesided_015']:+.4f}) [1S-only={entry['auc']['OneSided_Kin_Only']:.3f}] | "
            f"2S(0.15)={entry['auc']['TwoSided_STALL_Plus_K_beta015']:.4f} ({entry['delta_twosided_015']:+.4f}) [2S-only={entry['auc']['TwoSided_Kin_4D_Only']:.3f}]",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Cluster-Blocked Paired Bootstrap Tests (fold-0 single-fold symmetry + Holm-Bonferroni)
    # ------------------------------------------------------------------
    def _fold_averaged_bootstrap(folds_a, folds_b, r_key: str, f_key: str, B: int = 1000, seed: int = 42, real_clusters=None, fake_clusters=None, b1_cat: str | None = None, is_vf: bool = False) -> dict:
        """Cluster-blocked paired bootstrap averaged across single-fold matched models (zero OOF-vs-ensemble asymmetry)."""
        def _extract_rf(fb):
            if is_vf:
                return fb["vf"][vf_is_real], fb["vf"][vf_is_fake]
            if b1_cat == "pooled_optical":
                r_arr = np.r_[fb["b1"]["Quang_Hoc_Duoi_Nuoc"], fb["b1"]["Phan_Chieu_Mat_Nuoc"], fb["b1"]["Quang_Hoc_Noi_Soi"]]
            elif b1_cat is not None:
                r_arr = fb["b1"][b1_cat]
            else:
                r_arr = fb[r_key]
            f_arr = np.r_[fb["s"], fb["v"]] if f_key == "fk" else fb[f_key]
            return r_arr, f_arr

        # For MSVD validation splits, each fold holds a disjoint cluster subset; combine fold-matched single-fold AUCs
        if r_key == "m" and b1_cat is None and not is_vf:
            ra_folds, fa_folds, rb_folds, fb_folds, rc_folds = [], [], [], [], []
            for fi, (_, va_i) in enumerate(splits_m):
                ra_f, fa_f = _extract_rf(folds_a[fi])
                rb_f, fb_f = _extract_rf(folds_b[fi])
                ra_folds.append(ra_f); fa_folds.append(fa_f)
                rb_folds.append(rb_f); fb_folds.append(fb_f)
                rc_folds.append(msvd_clusters[va_i])
            auc_a = float(np.mean([roc_auc_score(np.r_[np.ones(len(r)), np.zeros(len(f))], np.r_[r, f]) for r, f in zip(ra_folds, fa_folds)]))
            auc_b = float(np.mean([roc_auc_score(np.r_[np.ones(len(r)), np.zeros(len(f))], np.r_[r, f]) for r, f in zip(rb_folds, fb_folds)]))
            r_groups_per_fold = [_cluster_index_groups(len(r), rc) for r, rc in zip(ra_folds, rc_folds)]
            nf = len(fa_folds[0])
            f_groups = _cluster_index_groups(nf, fake_clusters)
            rng = np.random.default_rng(seed)
            deltas = np.empty(B, dtype=np.float64)
            for b in range(B):
                if f_groups is not None:
                    fp = rng.integers(0, len(f_groups), size=len(f_groups))
                    ifk = np.concatenate([f_groups[i] for i in fp])
                else:
                    ifk = rng.integers(0, nf, size=nf)
                d_f = []
                for fi in range(len(splits_m)):
                    rg = r_groups_per_fold[fi]
                    rp = rng.integers(0, len(rg), size=len(rg))
                    ir = np.concatenate([rg[i] for i in rp])
                    yb = np.r_[np.ones(len(ir)), np.zeros(len(ifk))]
                    d_f.append(
                        roc_auc_score(yb, np.r_[rb_folds[fi][ir], fb_folds[fi][ifk]])
                        - roc_auc_score(yb, np.r_[ra_folds[fi][ir], fa_folds[fi][ifk]])
                    )
                deltas[b] = float(np.mean(d_f))
            k_lo = int(np.sum(deltas <= 0.0))
            k_hi = int(np.sum(deltas >= 0.0))
            p_two = float(min(1.0, 2.0 * (min(k_lo, k_hi) + 1.0) / (B + 1.0)))
            return {
                "auc_a": auc_a,
                "auc_b": auc_b,
                "delta": auc_b - auc_a,
                "delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
                "p_bootstrap": p_two,
            }

        # For blind domains (Branch 1, VideoFeedback), both real and fake traverse the same 5 folds symmetrically
        ra_list, fa_list, rb_list, fb_list = [], [], [], []
        for fi in range(len(splits_m)):
            ra_f, fa_f = _extract_rf(folds_a[fi])
            rb_f, fb_f = _extract_rf(folds_b[fi])
            ra_list.append(ra_f); fa_list.append(fa_f)
            rb_list.append(rb_f); fb_list.append(fb_f)
        return paired_bootstrap_delta_auc(
            np.mean(ra_list, axis=0),
            np.mean(fa_list, axis=0),
            np.mean(rb_list, axis=0),
            np.mean(fb_list, axis=0),
            B=B,
            seed=seed,
            real_clusters=real_clusters,
            fake_clusters=fake_clusters,
        )

    base_f = cached_folds["Official_STALL"]
    one15_f = cached_folds["OneSided_STALL_Plus_K_beta015"]
    two15_f = cached_folds["TwoSided_STALL_Plus_K_beta015"]
    out_summary["paired_bootstrap"] = {
        "twosided015_vs_official": {
            "comgenvid_pooled": _fold_averaged_bootstrap(base_f, two15_f, "m", "fk"),
            "comgenvid_sora": _fold_averaged_bootstrap(base_f, two15_f, "m", "s"),
            "comgenvid_veo3": _fold_averaged_bootstrap(base_f, two15_f, "m", "v"),
            "branch1_pooled_optical": _fold_averaged_bootstrap(base_f, two15_f, "b1", "fk", real_clusters=opt_clusters, b1_cat="pooled_optical"),
            "branch1_endoscopy": _fold_averaged_bootstrap(base_f, two15_f, "b1", "fk", real_clusters=b1_clusters["Quang_Hoc_Noi_Soi"], b1_cat="Quang_Hoc_Noi_Soi"),
            "branch1_puppetry": _fold_averaged_bootstrap(base_f, two15_f, "b1", "fk", real_clusters=b1_clusters["Mua_Roi"], b1_cat="Mua_Roi"),
            "attack_damp50": _fold_averaged_bootstrap(base_f, two15_f, "m", "d50"),
            "videofeedback_pooled": _fold_averaged_bootstrap(base_f, two15_f, "vf", "vf", B=2000, real_clusters=vf_real_clusters, fake_clusters=vf_fake_clusters, is_vf=True),
        },
        "onesided015_vs_official": {
            "comgenvid_pooled": _fold_averaged_bootstrap(base_f, one15_f, "m", "fk"),
            "comgenvid_sora": _fold_averaged_bootstrap(base_f, one15_f, "m", "s"),
            "comgenvid_veo3": _fold_averaged_bootstrap(base_f, one15_f, "m", "v"),
            "branch1_pooled_optical": _fold_averaged_bootstrap(base_f, one15_f, "b1", "fk", real_clusters=opt_clusters, b1_cat="pooled_optical"),
            "branch1_puppetry": _fold_averaged_bootstrap(base_f, one15_f, "b1", "fk", real_clusters=b1_clusters["Mua_Roi"], b1_cat="Mua_Roi"),
            "videofeedback_pooled": _fold_averaged_bootstrap(base_f, one15_f, "vf", "vf", B=2000, real_clusters=vf_real_clusters, fake_clusters=vf_fake_clusters, is_vf=True),
        },
        "twosided015_vs_onesided015": {
            "comgenvid_pooled": _fold_averaged_bootstrap(one15_f, two15_f, "m", "fk"),
            "comgenvid_sora": _fold_averaged_bootstrap(one15_f, two15_f, "m", "s"),
            "comgenvid_veo3": _fold_averaged_bootstrap(one15_f, two15_f, "m", "v"),
            "branch1_pooled_optical": _fold_averaged_bootstrap(one15_f, two15_f, "b1", "fk", real_clusters=opt_clusters, b1_cat="pooled_optical"),
            "branch1_puppetry": _fold_averaged_bootstrap(one15_f, two15_f, "b1", "fk", real_clusters=b1_clusters["Mua_Roi"], b1_cat="Mua_Roi"),
            "videofeedback_pooled": _fold_averaged_bootstrap(one15_f, two15_f, "vf", "vf", B=2000, real_clusters=vf_real_clusters, fake_clusters=vf_fake_clusters, is_vf=True),
        },
    }
    for fam_name, fam_dict in out_summary["paired_bootstrap"].items():
        adj = holm_bonferroni_adjust({k: v["p_bootstrap"] for k, v in fam_dict.items()})
        for k, v in fam_dict.items():
            v["p_holm"] = adj[k]

    # ------------------------------------------------------------------
    # Reverse-Blind Calibration Swap: Calibrate 4D kinematics on 4,080 DISJOINT
    # VideoFeedback real clips (DiDeMo+Panda70M) with per-fold symmetric scoring
    # ------------------------------------------------------------------
    kf_vf = fit_kfold_kinematics(bench, D_vf["kmat"][vf_is_real], n_splits=5, seed=42, groups=vf_real_clusters)
    vf_fits_2d = kf_vf["fits_2d"]
    vf_real_idx = np.where(vf_is_real)[0]

    out_summary["reverse_blind_calib_vf_real"]["kin_cov_condition_number_vf_real"] = float(np.mean([f["cond"] for f in vf_fits_2d]))
    for beta in [0.15, 0.20, 1.00]:
        rv_folds = []
        for fi, (_, va_i) in enumerate(kf_vf["splits"]):
            f_vf = vf_fits_2d[fi]
            k2_cgv = score_single_fold(f_vf, D_cgv["kmat"], "two_sided")
            k2_b1 = {c: score_single_fold(f_vf, D_b1[c]["kmat"], "two_sided") for c in CATS}
            k2_d50 = score_single_fold(f_vf, D_d50["kmat"], "two_sided")
            va_vf_r = vf_real_idx[va_i]
            k2_vfr = score_single_fold(f_vf, D_vf["kmat"][va_vf_r], "two_sided")
            k2_vff = score_single_fold(f_vf, D_vf["kmat"][vf_is_fake], "two_sided")

            sm = bench.combine(D_cgv["s_pct"][idx_m], D_cgv["t_pct_off"][idx_m], k2_cgv[idx_m], D_cgv["w_act"][idx_m], beta)
            ss = bench.combine(D_cgv["s_pct"][idx_s], D_cgv["t_pct_off"][idx_s], k2_cgv[idx_s], D_cgv["w_act"][idx_s], beta)
            sv = bench.combine(D_cgv["s_pct"][idx_v], D_cgv["t_pct_off"][idx_v], k2_cgv[idx_v], D_cgv["w_act"][idx_v], beta)
            sfk = np.r_[ss, sv]
            sb1 = {c: bench.combine(D_b1[c]["s_pct"], D_b1[c]["t_pct_off"], k2_b1[c], D_b1[c]["w_act"], beta) for c in CATS}
            sopt = np.r_[sb1["Quang_Hoc_Duoi_Nuoc"], sb1["Phan_Chieu_Mat_Nuoc"], sb1["Quang_Hoc_Noi_Soi"]]
            svfr = bench.combine(D_vf["s_pct"][va_vf_r], D_vf["t_pct_off"][va_vf_r], k2_vfr, D_vf["w_act"][va_vf_r], beta)
            svff = bench.combine(D_vf["s_pct"][vf_is_fake], D_vf["t_pct_off"][vf_is_fake], k2_vff, D_vf["w_act"][vf_is_fake], beta)
            sd50 = bench.combine(D_d50["s_pct"], D_d50["t_pct_off"], k2_d50, D_d50["w_act"], beta)
            tau10 = float(np.quantile(sm, 0.10))
            tau05 = float(np.quantile(sm, 0.05))
            tau10_vf = float(np.quantile(svfr, 0.10))
            rv_folds.append({
                "comgenvid_blind_auc": float(roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(sfk))], np.r_[sm, sfk])),
                "comgenvid_blind_sora_auc": float(roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(ss))], np.r_[sm, ss])),
                "comgenvid_blind_veo3_auc": float(roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(sv))], np.r_[sm, sv])),
                "comgenvid_blind_fnr10_pct": float(100.0 * np.mean(sfk >= tau10)),
                "comgenvid_blind_fnr10_sora_pct": float(100.0 * np.mean(ss >= tau10)),
                "comgenvid_blind_fnr10_veo3_pct": float(100.0 * np.mean(sv >= tau10)),
                "comgenvid_blind_fnr05_pct": float(100.0 * np.mean(sfk >= tau05)),
                "comgenvid_blind_fnr05_sora_pct": float(100.0 * np.mean(ss >= tau05)),
                "comgenvid_blind_fnr05_veo3_pct": float(100.0 * np.mean(sv >= tau05)),
                "branch1_blind_optical_auc": float(roc_auc_score(np.r_[np.ones(len(sopt)), np.zeros(len(sfk))], np.r_[sopt, sfk])),
                "branch1_blind_endoscopy_auc": float(roc_auc_score(np.r_[np.ones(len(sb1["Quang_Hoc_Noi_Soi"])), np.zeros(len(sfk))], np.r_[sb1["Quang_Hoc_Noi_Soi"], sfk])),
                "branch1_blind_endoscopy_fpr10_pct": float(100.0 * np.mean(sb1["Quang_Hoc_Noi_Soi"] < tau10)),
                "branch1_blind_puppetry_auc": float(roc_auc_score(np.r_[np.ones(len(sb1["Mua_Roi"])), np.zeros(len(sfk))], np.r_[sb1["Mua_Roi"], sfk])),
                "vf_oof_auc": float(roc_auc_score(np.r_[np.ones(len(svfr)), np.zeros(len(svff))], np.r_[svfr, svff])),
                "vf_oof_fnr10_pct": float(100.0 * np.mean(svff >= tau10_vf)),
                "damp50_blind_auc": float(roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(sd50))], np.r_[sm, sd50])),
            })
        out_summary["reverse_blind_calib_vf_real"][f"beta_{beta:.2f}"] = _mean_dicts(rv_folds)

    out_path = REPO / "reports" / "data" / "improvement_validation_results.json"
    out_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\nSaved comprehensive 34,004-video comparative benchmark -> {out_path}", flush=True)

    print("\n--- Static-Real / Low-Motion False-Alarm Risk Audit ---", flush=True)
    print(f"Natural zero_frac >= 0.50 (hard reject) in 6,231 real clips: {natural_zero_frac_audit['all_6231_real']['n_ge_50pct_hard_reject']} ({natural_zero_frac_audit['all_6231_real']['pct_ge_50pct_hard_reject']:.3f}%), any zero step: {natural_zero_frac_audit['all_6231_real']['n_any_zero_step']}")
    for ck in ["Official_STALL", "STALL_FrozenPatch_Only", "ShrinkLog_2e-2_1e-3", "OneSided_STALL_Plus_K_beta015", "TwoSided_STALL_Plus_K_beta015", "TwoSided_Kin_4D_Only"]:
        sr = out_summary["static_real_risk"][ck]
        print(
            f"  {ck:<30}: MSVD slow10%={sr['msvd_slowest10pct_fpr_at_10pct_cutoff']:4.1f}% slow5%={sr['msvd_slowest05pct_fpr_at_10pct_cutoff']:4.1f}% | "
            f"VF slow10%={sr['vf_real_slowest10pct_fpr_at_10pct_cutoff']:4.1f}% | "
            f"RealFreeze={sr['synthetic_real_exact_freeze_fpr_at_10pct']:5.1f}% Tripod15%={sr['synthetic_real_tripod15_fpr_at_10pct']:4.1f}% Tripod30%={sr['synthetic_real_tripod30_fpr_at_10pct']:4.1f}%",
            flush=True,
        )

    print("\n--- Reverse-Blind Calibration Swap (Calib = 4,080 DiDeMo+Panda70M Real -> 100% Blind on ComGenVid & Branch 1) ---", flush=True)
    for bk in ["beta_0.15", "beta_0.20", "beta_1.00"]:
        rv = out_summary["reverse_blind_calib_vf_real"][bk]
        print(
            f"  {bk}: CGV_blind={rv['comgenvid_blind_auc']:.4f} (VEO3={rv['comgenvid_blind_veo3_auc']:.4f}, FNR@10={rv['comgenvid_blind_fnr10_pct']:.1f}%, @5={rv['comgenvid_blind_fnr05_pct']:.1f}%) | "
            f"Opt_blind={rv['branch1_blind_optical_auc']:.3f} (E={rv['branch1_blind_endoscopy_auc']:.3f}, E_FPR@10={rv['branch1_blind_endoscopy_fpr10_pct']:.1f}%, Pup={rv['branch1_blind_puppetry_auc']:.3f}) | "
            f"VF_oof={rv['vf_oof_auc']:.4f} (FNR@10={rv['vf_oof_fnr10_pct']:.1f}%) | D50={rv['damp50_blind_auc']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
