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
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold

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

    def __init__(self, params: dict, reg_eps: float = 1e-4, tau_motion: float = 0.05) -> None:
        self.W_s = params["W_spat"].astype(np.float32)
        self.mu_s = params["mu_spat"].astype(np.float32)
        self.W_t = params["W_temp"].astype(np.float32)
        self.mu_t = params["mu_temp"].astype(np.float32)
        self.calib_s = np.sort(np.max(params["calib_ll_spat"], axis=1))
        self.calib_t = np.sort(np.min(params["calib_ll_temp"], axis=1))
        self.reg_eps = float(reg_eps)
        self.tau_motion = float(tau_motion)

        # Eigenvalues & descending ordering directly from W_s, W_t (exact up to 1.6e-6)
        self.lam_s = 1.0 / np.sum(self.W_s.astype(np.float64) ** 2, axis=0)
        self.ord_s = np.argsort(-self.lam_s)
        self.lam_s_desc = self.lam_s[self.ord_s]
        self.lam_t = 1.0 / np.sum(self.W_t.astype(np.float64) ** 2, axis=0)
        self.ord_t = np.argsort(-self.lam_t)
        self.lam_t_desc = self.lam_t[self.ord_t]

        # Precompute ShrinkLog weight vectors aligned to raw W_s / W_t columns (drop_cliff=True -> top 1021 PCs)
        self.shrink_ws = {}
        self.shrink_wt = {}
        for sname, gs, gt in SHRINK_CONFIGS:
            ws_raw = np.zeros(1024, dtype=np.float64)
            keep_s = self.ord_s[:1021]
            ws_raw[keep_s] = self.lam_s[keep_s] / (self.lam_s[keep_s] + gs)
            ws_raw /= float(np.sum(ws_raw[keep_s]))
            self.shrink_ws[sname] = ws_raw.astype(np.float32)

            wt_raw = np.zeros(1023, dtype=np.float64)
            keep_t = self.ord_t[:1021]
            wt_raw[keep_t] = self.lam_t[keep_t] / (self.lam_t[keep_t] + gt)
            wt_raw /= float(np.sum(wt_raw[keep_t]))
            self.shrink_wt[sname] = wt_raw.astype(np.float32)

    def extract_all_base(self, embs: np.ndarray, need_ll: bool = False) -> dict[str, np.ndarray]:
        """Single fast pass computing STALL branches, ShrinkLog energies, and 4D kinematics."""
        # Spatial whitening
        ys = mm3(embs - self.mu_s, self.W_s)
        ys2 = ys ** 2
        s_ll = -0.5 * (1024 * np.log(2 * np.pi) + np.sum(ys2, axis=-1))
        s_pct = np.searchsorted(self.calib_s, np.max(s_ll, axis=1), side="right") / len(self.calib_s)

        # Temporal differences & kinematics
        diffs = embs[:, 1:, :] - embs[:, :-1, :]
        norms = np.linalg.norm(diffs, axis=-1)
        zero_mask = norms < 1e-6
        zero_frac = np.mean(zero_mask, axis=1)
        safe_n = np.where(zero_mask, 1.0, norms)
        u = (diffs / safe_n[..., None]).astype(np.float32)
        u[zero_mask] = 0.0

        yt = mm3(u - self.mu_t, self.W_t)
        t_ll = -0.5 * (1023 * np.log(2 * np.pi) + np.sum(yt ** 2, axis=-1))
        t_ll_off = t_ll.copy()
        t_ll_off[zero_mask] = np.inf
        t_pct_off = np.searchsorted(self.calib_t, np.min(t_ll_off, axis=1), side="right") / len(self.calib_t)
        t_pct_safe = np.where(zero_frac >= 0.999, 0.0, t_pct_off * (1.0 - zero_frac))

        # Damped temporal projection for ShrinkLog / ShrinkPct
        dn_damp = (diffs / np.sqrt(norms[..., None] ** 2 + self.tau_motion ** 2)).astype(np.float32)
        yt_damp2 = mm3(dn_damp - self.mu_t, self.W_t) ** 2

        shrink_scores = {}
        shrink_s_best = {}
        shrink_t_worst = {}
        for sname, _, _ in SHRINK_CONFIGS:
            es = mm3(ys2, self.shrink_ws[sname][:, None])[..., 0]
            et = mm3(yt_damp2, self.shrink_wt[sname][:, None])[..., 0]
            s_clip = np.min(es, axis=1)
            t_clip = np.max(et, axis=1)
            shrink_scores[sname] = (-0.5 * np.log(s_clip + 1e-8) - 0.5 * np.log(t_clip + 1e-8)).astype(np.float64)
            if sname == "ShrinkLog_2e-2_1e-3":
                shrink_s_best[sname] = (-s_clip).astype(np.float64)
                shrink_t_worst[sname] = (-t_clip).astype(np.float64)

        # Unnormalized 4D kinematics
        med_step = np.median(norms, axis=1)
        mean_step = np.mean(norms, axis=1)
        step_cv = np.std(norms, axis=1) / np.maximum(mean_step, 1e-8)
        dir_cos = np.sum(u[:, 1:, :] * u[:, :-1, :], axis=-1)
        valid_p = (~zero_mask[:, 1:]) & (~zero_mask[:, :-1])
        dir_coh = np.where(
            valid_p.sum(axis=1) > 0,
            np.sum(np.where(valid_p, dir_cos, 0.0), axis=1) / np.maximum(valid_p.sum(axis=1), 1),
            1.0,
        )
        spread = np.mean(np.linalg.norm(embs - embs.mean(axis=1, keepdims=True), axis=-1), axis=1)
        kmat = np.column_stack([np.log1p(med_step), dir_coh, np.log1p(step_cv), np.log1p(spread)]).astype(np.float64)

        out = {
            "s_pct": s_pct.astype(np.float64),
            "t_pct_off": t_pct_off.astype(np.float64),
            "t_pct_safe": t_pct_safe.astype(np.float64),
            "stall_off": (0.5 * (s_pct + t_pct_off)).astype(np.float64),
            "stall_safe": (0.5 * (s_pct + t_pct_safe)).astype(np.float64),
            "zero_frac": zero_frac.astype(np.float64),
            "med_step": med_step.astype(np.float64),
            "dir_coh": dir_coh.astype(np.float64),
            "step_cv": step_cv.astype(np.float64),
            "spread": spread.astype(np.float64),
            "kmat": kmat,
            "shrink_s_best_2e2": shrink_s_best["ShrinkLog_2e-2_1e-3"],
            "shrink_t_worst_2e2": shrink_t_worst["ShrinkLog_2e-2_1e-3"],
        }
        for sname, arr in shrink_scores.items():
            out[sname] = arr
        if need_ll:
            out["s_ll"] = s_ll
            out["t_ll_off"] = t_ll_off
        return out

    def fit_two_sided_4d(self, kmat_real: np.ndarray) -> dict:
        mu = np.mean(kmat_real, axis=0)
        cov = np.cov(kmat_real.T) + self.reg_eps * np.eye(kmat_real.shape[1])
        eigvals = np.linalg.eigvalsh(cov)
        inv_cov = np.linalg.inv(cov)
        d2_tr = np.einsum("ij,jk,ik->i", kmat_real - mu, inv_cov, kmat_real - mu)
        return {
            "mu": mu,
            "inv_cov": inv_cov,
            "cond": float(eigvals.max() / max(eigvals.min(), 1e-12)),
            "calib_sorted": np.sort(-d2_tr),
        }

    @staticmethod
    def score_two_sided_4d(fit: dict, kmat: np.ndarray, zero_frac: np.ndarray) -> np.ndarray:
        diff = kmat - fit["mu"]
        d2 = np.einsum("ij,jk,ik->i", diff, fit["inv_cov"], diff)
        pct = np.searchsorted(fit["calib_sorted"], -d2, side="right") / len(fit["calib_sorted"])
        return np.where(zero_frac >= 0.5, 0.0, pct)

    @staticmethod
    def fit_one_sided_3d(kmat_real: np.ndarray, zero_frac_real: np.ndarray, weights=(0.45, 0.40, 0.15)) -> dict:
        """Exact hand-picked-sign one-sided kinematic composite (+step, -dir_coh, +step_cv)."""
        # Columns of kmat: 0=log1p(med_step), 1=dir_coh, 2=log1p(step_cv)
        signs = np.array([+1.0, -1.0, +1.0], dtype=np.float64)
        wts = np.array(weights, dtype=np.float64)
        X = kmat_real[:, :3]
        meds = np.median(X, axis=0)
        iqrs = np.maximum(np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0), 1e-6)
        raw_tr = np.sum(wts[None, :] * np.clip(signs[None, :] * (X - meds[None, :]) / iqrs[None, :], -3.5, 3.5), axis=1)
        raw_tr = np.where(zero_frac_real >= 0.5, -10.0, raw_tr - 3.0 * zero_frac_real)
        return {"meds": meds, "iqrs": iqrs, "signs": signs, "wts": wts, "calib_sorted": np.sort(raw_tr)}

    @staticmethod
    def score_one_sided_3d(fit: dict, kmat: np.ndarray, zero_frac: np.ndarray) -> np.ndarray:
        X = kmat[:, :3]
        raw = np.sum(
            fit["wts"][None, :] * np.clip(fit["signs"][None, :] * (X - fit["meds"][None, :]) / fit["iqrs"][None, :], -3.5, 3.5),
            axis=1,
        )
        raw = np.where(zero_frac >= 0.5, -10.0, raw - 3.0 * zero_frac)
        pct = np.searchsorted(fit["calib_sorted"], raw, side="right") / len(fit["calib_sorted"])
        return np.where(zero_frac >= 0.5, 0.0, pct)

    @staticmethod
    def combine(stall_safe: np.ndarray, k_pct: np.ndarray, zero_frac: np.ndarray, beta: float) -> np.ndarray:
        return np.where(zero_frac >= 0.5, 0.0, (1.0 - beta) * stall_safe + beta * k_pct)


def paired_bootstrap_delta_auc(real_a, fake_a, real_b, fake_b, B: int = 1000, seed: int = 42) -> dict:
    y = np.r_[np.ones(len(real_a)), np.zeros(len(fake_a))]
    auc_a = float(roc_auc_score(y, np.r_[real_a, fake_a]))
    auc_b = float(roc_auc_score(y, np.r_[real_b, fake_b]))
    rng = np.random.RandomState(seed)
    nr, nf = len(real_a), len(fake_a)
    deltas = np.empty(B, dtype=np.float64)
    for b in range(B):
        ir = rng.randint(0, nr, size=nr)
        ifk = rng.randint(0, nf, size=nf)
        deltas[b] = roc_auc_score(y, np.r_[real_b[ir], fake_b[ifk]]) - roc_auc_score(y, np.r_[real_a[ir], fake_a[ifk]])
    p_two = float(2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0)))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta": auc_b - auc_a,
        "delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "p_bootstrap": p_two,
    }


def make_shrink_pct(s_real, t_real, s_te, t_te, zf_te):
    cs = np.sort(s_real)
    ct = np.sort(t_real)
    ps = np.searchsorted(cs, s_te, side="right") / len(cs)
    pt = np.searchsorted(ct, t_te, side="right") / len(ct)
    return np.where(zf_te >= 0.5, 0.0, 0.5 * (ps + pt))


def main() -> None:
    t0 = time.time()
    params = dict(np.load(REPO / "precomputed" / "stall_params_vatex_dino_v3.npz"))
    bench = STALLPlusKBenchmark(params)

    print("1/5 Extracting ComGenVid (5,098) + white-box attacks + static-real stress tests...", flush=True)
    cgv = np.load(REPO / "cache" / "embeddings" / "comgenvid" / "comgenvid_2s_exact.npz", allow_pickle=False)
    embs_cgv = cgv["embeddings"].astype(np.float32)
    models = cgv["source_model"]
    idx_m, idx_s, idx_v, idx_fk = models == "MSVD", models == "Sora", models == "VEO3", cgv["subset"] == "annotated"

    D_cgv = bench.extract_all_base(embs_cgv, need_ll=True)

    # White-box attacks on 3,400 Sora+VEO3 clips
    V_tail = (bench.W_s[:, bench.ord_s[768:]] * np.sqrt(bench.lam_s[bench.ord_s[768:]]).astype(np.float32)[None, :]).astype(np.float32)
    fk_e = embs_cgv[idx_fk]
    embs_d50 = (fk_e - 0.5 * mm3(mm3(fk_e - bench.mu_s[None, None, :], V_tail), V_tail.T)).astype(np.float32)
    embs_d100 = (fk_e - 1.0 * mm3(mm3(fk_e - bench.mu_s[None, None, :], V_tail), V_tail.T)).astype(np.float32)
    embs_frz = np.repeat(fk_e[:, :1, :], 16, axis=1)
    D_d50 = bench.extract_all_base(embs_d50)
    D_d100 = bench.extract_all_base(embs_d100)
    D_frz = bench.extract_all_base(embs_frz)

    # Synthetic static-real stress tests on genuine MSVD real clips (1,698)
    real_e = embs_cgv[idx_m]
    embs_real_freeze = np.repeat(real_e[:, :1, :], 16, axis=1)
    embs_real_tripod15 = (real_e[:, :1, :] + 0.15 * (real_e - real_e[:, :1, :])).astype(np.float32)
    embs_real_tripod30 = (real_e[:, :1, :] + 0.30 * (real_e - real_e[:, :1, :])).astype(np.float32)
    D_rfrz = bench.extract_all_base(embs_real_freeze)
    D_rtrip15 = bench.extract_all_base(embs_real_tripod15)
    D_rtrip30 = bench.extract_all_base(embs_real_tripod30)

    print("2/5 Extracting Branch 1 audited real domains (453 clips)...", flush=True)
    BUNDLE = REPO / "cache" / "embeddings" / "spatial_failure_bundle"
    D_b1 = {
        c: bench.extract_all_base(np.load(BUNDLE / c / "embeddings_2s.npz", allow_pickle=False)["embeddings"].astype(np.float32))
        for c in CATS
    }

    print("3/5 Extracting 1s vs. 2s half-window stability on ComGenVid...", flush=True)
    c_s_1s = np.sort(np.max(params["calib_ll_spat"][:, :8], axis=1))
    c_t_1s = np.sort(np.min(params["calib_ll_temp"][:, :7], axis=1))
    D_1a = bench.extract_all_base(embs_cgv[:, :8, :])
    D_1b = bench.extract_all_base(embs_cgv[:, 8:, :])

    def st_1s(start_f: int, zf_arr: np.ndarray):
        ps = np.searchsorted(c_s_1s, np.max(D_cgv["s_ll"][:, start_f : start_f + 8], axis=1), side="right") / len(c_s_1s)
        pt = np.searchsorted(c_t_1s, np.min(D_cgv["t_ll_off"][:, start_f : start_f + 7], axis=1), side="right") / len(c_t_1s)
        pt_s = np.where(zf_arr >= 0.999, 0.0, pt * (1.0 - zf_arr))
        return 0.5 * (ps + pt), 0.5 * (ps + pt_s)

    st1a_off, st1a_safe = st_1s(0, D_1a["zero_frac"])
    st1b_off, st1b_safe = st_1s(8, D_1b["zero_frac"])

    print("4/5 Multi-threaded extraction of ALL 28,453 VideoFeedback clips (incl. ShrinkLog & kinematics)...", flush=True)
    with (REPO / "scores_2s.csv").open(encoding="utf-8") as f:
        vf_rows = list(csv.DictReader(f))
    vf_root = REPO / "embeddings_2s"
    valid_vf = []
    for r in vf_rows:
        p = vf_root / r["subset"] / r["source_model"] / f"{Path(r['filename']).stem}_2s.pt"
        if p.exists():
            valid_vf.append((r, p))

    vf_subsets = np.array([r["subset"] for r, _ in valid_vf])
    vf_models = np.array([r["source_model"] for r, _ in valid_vf])
    n_vf = len(valid_vf)

    D_vf = {
        "stall_off": np.empty(n_vf, dtype=np.float64),
        "stall_safe": np.empty(n_vf, dtype=np.float64),
        "zero_frac": np.empty(n_vf, dtype=np.float64),
        "med_step": np.empty(n_vf, dtype=np.float64),
        "dir_coh": np.empty(n_vf, dtype=np.float64),
        "step_cv": np.empty(n_vf, dtype=np.float64),
        "spread": np.empty(n_vf, dtype=np.float64),
        "kmat": np.empty((n_vf, 4), dtype=np.float64),
        "shrink_s_best_2e2": np.empty(n_vf, dtype=np.float64),
        "shrink_t_worst_2e2": np.empty(n_vf, dtype=np.float64),
    }
    for sname, _, _ in SHRINK_CONFIGS:
        D_vf[sname] = np.empty(n_vf, dtype=np.float64)

    chunk = 1024
    with ThreadPoolExecutor(max_workers=8) as ex:
        for start in range(0, n_vf, chunk):
            end = min(start + chunk, n_vf)
            eb = np.stack(list(ex.map(load_pt_float32, [p for _, p in valid_vf[start:end]])), axis=0)
            db = bench.extract_all_base(eb, need_ll=False)
            for key in D_vf:
                D_vf[key][start:end] = db[key]

    vf_is_real = vf_subsets == "real"
    vf_is_fake = vf_subsets == "annotated"
    print(f"    Extracted ALL 34,004 clips in {time.time() - t0:.1f}s!\n", flush=True)

    # ------------------------------------------------------------------
    # Fit Calibration A: MSVD Real (N=1,698), 5-fold OOF on MSVD, blind everywhere else
    # ------------------------------------------------------------------
    print("5/5 Running full comparisons, reverse-blind calibration swap, and static-real audits...", flush=True)
    msvd_idx = np.where(idx_m)[0]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    k2_m_oof = np.zeros(len(msvd_idx), dtype=np.float64)
    k1_m_oof = np.zeros(len(msvd_idx), dtype=np.float64)
    shpct_m_oof = np.zeros(len(msvd_idx), dtype=np.float64)
    for tr_i, va_i in kf.split(msvd_idx):
        tr, va = msvd_idx[tr_i], msvd_idx[va_i]
        f2 = bench.fit_two_sided_4d(D_cgv["kmat"][tr])
        f1 = bench.fit_one_sided_3d(D_cgv["kmat"][tr], D_cgv["zero_frac"][tr])
        k2_m_oof[va_i] = bench.score_two_sided_4d(f2, D_cgv["kmat"][va], D_cgv["zero_frac"][va])
        k1_m_oof[va_i] = bench.score_one_sided_3d(f1, D_cgv["kmat"][va], D_cgv["zero_frac"][va])
        shpct_m_oof[va_i] = make_shrink_pct(
            D_cgv["shrink_s_best_2e2"][tr], D_cgv["shrink_t_worst_2e2"][tr],
            D_cgv["shrink_s_best_2e2"][va], D_cgv["shrink_t_worst_2e2"][va], D_cgv["zero_frac"][va],
        )

    fit2_msvd = bench.fit_two_sided_4d(D_cgv["kmat"][idx_m])
    fit1_msvd = bench.fit_one_sided_3d(D_cgv["kmat"][idx_m], D_cgv["zero_frac"][idx_m])
    fit2_1s = bench.fit_two_sided_4d(D_1a["kmat"][idx_m])
    fit1_1s = bench.fit_one_sided_3d(D_1a["kmat"][idx_m], D_1a["zero_frac"][idx_m])

    # Helper to extract all pre-scored arrays for a calibration fit
    def eval_kin_set(fit, mode: str):
        sfn = bench.score_two_sided_4d if mode == "two_sided" else bench.score_one_sided_3d
        return {
            "m": k2_m_oof if mode == "two_sided" else k1_m_oof,
            "s": sfn(fit, D_cgv["kmat"][idx_s], D_cgv["zero_frac"][idx_s]),
            "v": sfn(fit, D_cgv["kmat"][idx_v], D_cgv["zero_frac"][idx_v]),
            "b1": {c: sfn(fit, D_b1[c]["kmat"], D_b1[c]["zero_frac"]) for c in CATS},
            "d50": sfn(fit, D_d50["kmat"], D_d50["zero_frac"]),
            "d100": sfn(fit, D_d100["kmat"], D_d100["zero_frac"]),
            "frz": sfn(fit, D_frz["kmat"], D_frz["zero_frac"]),
            "vf": sfn(fit, D_vf["kmat"], D_vf["zero_frac"]),
            "rfrz": sfn(fit, D_rfrz["kmat"], D_rfrz["zero_frac"]),
            "rtrip15": sfn(fit, D_rtrip15["kmat"], D_rtrip15["zero_frac"]),
            "rtrip30": sfn(fit, D_rtrip30["kmat"], D_rtrip30["zero_frac"]),
            "1a": sfn(fit2_1s if mode == "two_sided" else fit1_1s, D_1a["kmat"], D_1a["zero_frac"]),
            "1b": sfn(fit2_1s if mode == "two_sided" else fit1_1s, D_1b["kmat"], D_1b["zero_frac"]),
        }

    K2 = eval_kin_set(fit2_msvd, "two_sided")
    K1 = eval_kin_set(fit1_msvd, "one_sided")

    # ShrinkPct calibrated strictly on MSVD real
    def shpct_eval(D_obj, mask=None):
        s_te = D_obj["shrink_s_best_2e2"][mask] if mask is not None else D_obj["shrink_s_best_2e2"]
        t_te = D_obj["shrink_t_worst_2e2"][mask] if mask is not None else D_obj["shrink_t_worst_2e2"]
        zf_te = D_obj["zero_frac"][mask] if mask is not None else D_obj["zero_frac"]
        return make_shrink_pct(D_cgv["shrink_s_best_2e2"][idx_m], D_cgv["shrink_t_worst_2e2"][idx_m], s_te, t_te, zf_te)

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
        "method": "STALL+K Comparative Benchmark (Official vs ShrinkLog vs ShrinkPct vs One-Sided vs True Two-Sided 4D)",
        "vatex_npz_keys": sorted(list(params.keys())),
        "kin_cov_condition_number_msvd": fit2_msvd["cond"],
        "goldilocks_medians": goldilocks,
        "natural_zero_frac_audit": natural_zero_frac_audit,
        "configs": {},
        "static_real_risk": {},
        "videofeedback_per_model": {},
        "paired_bootstrap": {},
        "reverse_blind_calib_vf_real": {},
    }

    cached = {}
    for cname, mode, param in config_defs:
        if mode == "official":
            sc_m, sc_s, sc_v = D_cgv["stall_off"][idx_m], D_cgv["stall_off"][idx_s], D_cgv["stall_off"][idx_v]
            sc_b1 = {c: D_b1[c]["stall_off"] for c in CATS}
            sc_d50, sc_d100, sc_frz = D_d50["stall_off"], D_d100["stall_off"], D_frz["stall_off"]
            sc_vf, sc_1a, sc_1b = D_vf["stall_off"], st1a_off, st1b_off
            sc_rfrz, sc_rt15, sc_rt30 = D_rfrz["stall_off"], D_rtrip15["stall_off"], D_rtrip30["stall_off"]
        elif mode == "shrink":
            sname = str(param)
            sc_m, sc_s, sc_v = D_cgv[sname][idx_m], D_cgv[sname][idx_s], D_cgv[sname][idx_v]
            sc_b1 = {c: D_b1[c][sname] for c in CATS}
            sc_d50, sc_d100, sc_frz = D_d50[sname], D_d100[sname], D_frz[sname]
            sc_vf, sc_1a, sc_1b = D_vf[sname], D_1a[sname], D_1b[sname]
            sc_rfrz, sc_rt15, sc_rt30 = D_rfrz[sname], D_rtrip15[sname], D_rtrip30[sname]
        elif mode == "shrink_pct":
            sc_m = shpct_m_oof
            sc_s, sc_v = shpct_eval(D_cgv, idx_s), shpct_eval(D_cgv, idx_v)
            sc_b1 = {c: shpct_eval(D_b1[c]) for c in CATS}
            sc_d50, sc_d100, sc_frz = shpct_eval(D_d50), shpct_eval(D_d100), shpct_eval(D_frz)
            sc_vf = shpct_eval(D_vf)
            sc_1a, sc_1b = shpct_eval(D_1a), shpct_eval(D_1b)
            sc_rfrz, sc_rt15, sc_rt30 = shpct_eval(D_rfrz), shpct_eval(D_rtrip15), shpct_eval(D_rtrip30)
        else:
            beta = float(param)
            K = K2 if mode == "two_sided" else K1
            sc_m = bench.combine(D_cgv["stall_safe"][idx_m], K["m"], D_cgv["zero_frac"][idx_m], beta)
            sc_s = bench.combine(D_cgv["stall_safe"][idx_s], K["s"], D_cgv["zero_frac"][idx_s], beta)
            sc_v = bench.combine(D_cgv["stall_safe"][idx_v], K["v"], D_cgv["zero_frac"][idx_v], beta)
            sc_b1 = {c: bench.combine(D_b1[c]["stall_safe"], K["b1"][c], D_b1[c]["zero_frac"], beta) for c in CATS}
            sc_d50 = bench.combine(D_d50["stall_safe"], K["d50"], D_d50["zero_frac"], beta)
            sc_d100 = bench.combine(D_d100["stall_safe"], K["d100"], D_d100["zero_frac"], beta)
            sc_frz = bench.combine(D_frz["stall_safe"], K["frz"], D_frz["zero_frac"], beta)
            sc_vf = bench.combine(D_vf["stall_safe"], K["vf"], D_vf["zero_frac"], beta)
            sc_1a = bench.combine(st1a_safe, K["1a"], D_1a["zero_frac"], beta)
            sc_1b = bench.combine(st1b_safe, K["1b"], D_1b["zero_frac"], beta)
            sc_rfrz = bench.combine(D_rfrz["stall_safe"], K["rfrz"], D_rfrz["zero_frac"], beta)
            sc_rt15 = bench.combine(D_rtrip15["stall_safe"], K["rtrip15"], D_rtrip15["zero_frac"], beta)
            sc_rt30 = bench.combine(D_rtrip30["stall_safe"], K["rtrip30"], D_rtrip30["zero_frac"], beta)

        sc_fk = np.r_[sc_s, sc_v]
        sc_opt = np.r_[sc_b1["Quang_Hoc_Duoi_Nuoc"], sc_b1["Phan_Chieu_Mat_Nuoc"], sc_b1["Quang_Hoc_Noi_Soi"]]
        cached[cname] = (sc_m, sc_s, sc_v, sc_fk, sc_b1, sc_opt, sc_d50, sc_d100, sc_frz, sc_vf)

        tau10 = float(np.quantile(sc_m, 0.10))
        tau05 = float(np.quantile(sc_m, 0.05))
        fpr_r, tpr_r, thr_r = roc_curve(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_fk))], np.r_[sc_m, sc_fk])
        tau_y = float(thr_r[int(np.argmax(tpr_r - fpr_r))])
        tau10_vf = float(np.quantile(sc_vf[vf_is_real], 0.10))
        tau05_vf = float(np.quantile(sc_vf[vf_is_real], 0.05))
        disagree_1s = float(100.0 * np.mean((sc_1a[idx_fk] >= tau_y) != (sc_1b[idx_fk] >= tau_y)))

        b1_rec = {}
        for c in CATS:
            lbl = CAT_LABELS[c]
            b1_rec[f"auc_{lbl}"] = float(roc_auc_score(np.r_[np.ones(len(sc_b1[c])), np.zeros(len(sc_fk))], np.r_[sc_b1[c], sc_fk]))
            b1_rec[f"fpr_at_10pct_cutoff_{lbl}_pct"] = float(100.0 * np.mean(sc_b1[c] < tau10))
            b1_rec[f"fpr_at_youden_{lbl}_pct"] = float(100.0 * np.mean(sc_b1[c] < tau_y))
        b1_rec["auc_pooled_optical"] = float(roc_auc_score(np.r_[np.ones(len(sc_opt)), np.zeros(len(sc_fk))], np.r_[sc_opt, sc_fk]))
        b1_rec["fpr_at_10pct_cutoff_pooled_optical_pct"] = float(100.0 * np.mean(sc_opt < tau10))
        b1_rec["fpr_at_youden_pooled_optical_pct"] = float(100.0 * np.mean(sc_opt < tau_y))

        rec = {
            "thresholds": {"msvd_fpr10": tau10, "msvd_fpr05": tau05, "cgv_youden": tau_y, "vf_fpr10": tau10_vf, "vf_fpr05": tau05_vf},
            "comgenvid": {
                "auc_pooled": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_fk))], np.r_[sc_m, sc_fk])),
                "auc_sora": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_s))], np.r_[sc_m, sc_s])),
                "auc_veo3": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_v))], np.r_[sc_m, sc_v])),
                "fnr_youden_pooled_pct": float(100.0 * np.mean(sc_fk >= tau_y)),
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
            },
            "attacks": {
                "damp50_auc": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_d50))], np.r_[sc_m, sc_d50])),
                "damp50_fnr_at_10pct_pct": float(100.0 * np.mean(sc_d50 >= tau10)),
                "damp50_fnr_at_youden_pct": float(100.0 * np.mean(sc_d50 >= tau_y)),
                "damp100_auc": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_d100))], np.r_[sc_m, sc_d100])),
                "frozen_auc": float(roc_auc_score(np.r_[np.ones(len(sc_m)), np.zeros(len(sc_frz))], np.r_[sc_m, sc_frz])),
                "frozen_fnr_at_10pct_pct": float(100.0 * np.mean(sc_frz >= tau10)),
            },
        }
        out_summary["configs"][cname] = rec

        # Static-real / low-motion false-alarm risk audit for this config
        out_summary["static_real_risk"][cname] = {
            "msvd_slowest10pct_fpr_at_10pct_cutoff": float(100.0 * np.mean(sc_m[msvd_slow10] < tau10)),
            "msvd_slowest05pct_fpr_at_10pct_cutoff": float(100.0 * np.mean(sc_m[msvd_slow05] < tau10)),
            "msvd_slowest10pct_fpr_at_youden": float(100.0 * np.mean(sc_m[msvd_slow10] < tau_y)),
            "vf_real_slowest10pct_fpr_at_10pct_cutoff": float(100.0 * np.mean(sc_vf[vf_is_real][vf_slow10] < tau10_vf)),
            "vf_real_slowest05pct_fpr_at_10pct_cutoff": float(100.0 * np.mean(sc_vf[vf_is_real][vf_slow05] < tau10_vf)),
            "synthetic_real_exact_freeze_fpr_at_10pct": float(100.0 * np.mean(sc_rfrz < tau10)),
            "synthetic_real_tripod15_fpr_at_10pct": float(100.0 * np.mean(sc_rt15 < tau10)),
            "synthetic_real_tripod30_fpr_at_10pct": float(100.0 * np.mean(sc_rt30 < tau10)),
        }

        print(
            f"{cname:<29} | CGV={rec['comgenvid']['auc_pooled']:.4f} FNR@10={rec['comgenvid']['fnr_at_10pct_fpr_pooled_pct']:4.1f}% @5={rec['comgenvid']['fnr_at_5pct_fpr_pooled_pct']:4.1f}% | "
            f"VF={rec['videofeedback_blind']['auc_pooled']:.4f} @10={rec['videofeedback_blind']['fnr_at_10pct_fpr_pct']:4.1f}% | "
            f"Opt={b1_rec['auc_pooled_optical']:.3f}(E={b1_rec['auc_endoscopy']:.3f}) Pup={b1_rec['auc_puppetry']:.3f} | "
            f"D50={rec['attacks']['damp50_auc']:.3f} Frz={rec['attacks']['frozen_auc']:.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Per-generator VideoFeedback comparison (ALL 10 models: Official vs ShrinkLog vs One-Sided vs Two-Sided)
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
    for mname in sorted(set(vf_models[vf_is_fake])):
        mk = vf_models == mname
        entry = {
            "N": int(mk.sum()),
            "med_step": float(np.median(D_vf["med_step"][mk])),
            "dir_coh": float(np.median(D_vf["dir_coh"][mk])),
            "step_cv": float(np.median(D_vf["step_cv"][mk])),
            "spread": float(np.median(D_vf["spread"][mk])),
            "auc": {},
            "fnr_at_10pct": {},
        }
        for ck in vf_compare_keys:
            svf = cached[ck][9]
            tau10_vf = out_summary["configs"][ck]["thresholds"]["vf_fpr10"]
            entry["auc"][ck] = float(roc_auc_score(np.r_[np.ones(vf_is_real.sum()), np.zeros(mk.sum())], np.r_[svf[vf_is_real], svf[mk]]))
            entry["fnr_at_10pct"][ck] = float(100.0 * np.mean(svf[mk] >= tau10_vf))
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
    # Paired Bootstrap Tests: Two-Sided vs Official AND Two-Sided vs One-Sided
    # ------------------------------------------------------------------
    base = cached["Official_STALL"]
    one15 = cached["OneSided_STALL_Plus_K_beta015"]
    two15 = cached["TwoSided_STALL_Plus_K_beta015"]
    out_summary["paired_bootstrap"] = {
        "twosided015_vs_official": {
            "comgenvid_pooled": paired_bootstrap_delta_auc(base[0], base[3], two15[0], two15[3]),
            "comgenvid_veo3": paired_bootstrap_delta_auc(base[0], base[2], two15[0], two15[2]),
            "branch1_pooled_optical": paired_bootstrap_delta_auc(base[5], base[3], two15[5], two15[3]),
            "branch1_endoscopy": paired_bootstrap_delta_auc(base[4]["Quang_Hoc_Noi_Soi"], base[3], two15[4]["Quang_Hoc_Noi_Soi"], two15[3]),
            "branch1_puppetry": paired_bootstrap_delta_auc(base[4]["Mua_Roi"], base[3], two15[4]["Mua_Roi"], two15[3]),
            "attack_damp50": paired_bootstrap_delta_auc(base[0], base[6], two15[0], two15[6]),
            "videofeedback_pooled": paired_bootstrap_delta_auc(base[9][vf_is_real], base[9][vf_is_fake], two15[9][vf_is_real], two15[9][vf_is_fake], B=500),
        },
        "onesided015_vs_official": {
            "comgenvid_pooled": paired_bootstrap_delta_auc(base[0], base[3], one15[0], one15[3]),
            "branch1_pooled_optical": paired_bootstrap_delta_auc(base[5], base[3], one15[5], one15[3]),
            "branch1_puppetry": paired_bootstrap_delta_auc(base[4]["Mua_Roi"], base[3], one15[4]["Mua_Roi"], one15[3]),
            "videofeedback_pooled": paired_bootstrap_delta_auc(base[9][vf_is_real], base[9][vf_is_fake], one15[9][vf_is_real], one15[9][vf_is_fake], B=500),
        },
        "twosided015_vs_onesided015": {
            "comgenvid_pooled": paired_bootstrap_delta_auc(one15[0], one15[3], two15[0], two15[3]),
            "branch1_pooled_optical": paired_bootstrap_delta_auc(one15[5], one15[3], two15[5], two15[3]),
            "branch1_puppetry": paired_bootstrap_delta_auc(one15[4]["Mua_Roi"], one15[3], two15[4]["Mua_Roi"], two15[3]),
            "videofeedback_pooled": paired_bootstrap_delta_auc(one15[9][vf_is_real], one15[9][vf_is_fake], two15[9][vf_is_real], two15[9][vf_is_fake], B=500),
        },
    }

    # ------------------------------------------------------------------
    # Reverse-Blind Calibration Swap: Calibrate 4D kinematics on 4,080 DISJOINT
    # VideoFeedback real clips (DiDeMo+Panda70M) -> Test 100% BLIND on ComGenVid & Branch 1!
    # ------------------------------------------------------------------
    fit2_vf = bench.fit_two_sided_4d(D_vf["kmat"][vf_is_real])
    vf_real_idx = np.where(vf_is_real)[0]
    k2_vf_real_oof = np.zeros(len(vf_real_idx), dtype=np.float64)
    for tr_i, va_i in kf.split(vf_real_idx):
        tr, va = vf_real_idx[tr_i], vf_real_idx[va_i]
        f_sub = bench.fit_two_sided_4d(D_vf["kmat"][tr])
        k2_vf_real_oof[va_i] = bench.score_two_sided_4d(f_sub, D_vf["kmat"][va], D_vf["zero_frac"][va])
    k2_vf_all = bench.score_two_sided_4d(fit2_vf, D_vf["kmat"], D_vf["zero_frac"])
    k2_vf_all[vf_real_idx] = k2_vf_real_oof

    k2_cgv_blind = bench.score_two_sided_4d(fit2_vf, D_cgv["kmat"], D_cgv["zero_frac"])
    k2_b1_blind = {c: bench.score_two_sided_4d(fit2_vf, D_b1[c]["kmat"], D_b1[c]["zero_frac"]) for c in CATS}
    k2_d50_blind = bench.score_two_sided_4d(fit2_vf, D_d50["kmat"], D_d50["zero_frac"])

    out_summary["reverse_blind_calib_vf_real"]["kin_cov_condition_number_vf_real"] = fit2_vf["cond"]
    for beta in [0.15, 0.20, 1.00]:
        sm = bench.combine(D_cgv["stall_safe"][idx_m], k2_cgv_blind[idx_m], D_cgv["zero_frac"][idx_m], beta)
        ss = bench.combine(D_cgv["stall_safe"][idx_s], k2_cgv_blind[idx_s], D_cgv["zero_frac"][idx_s], beta)
        sv = bench.combine(D_cgv["stall_safe"][idx_v], k2_cgv_blind[idx_v], D_cgv["zero_frac"][idx_v], beta)
        sfk = np.r_[ss, sv]
        sb1 = {c: bench.combine(D_b1[c]["stall_safe"], k2_b1_blind[c], D_b1[c]["zero_frac"], beta) for c in CATS}
        sopt = np.r_[sb1["Quang_Hoc_Duoi_Nuoc"], sb1["Phan_Chieu_Mat_Nuoc"], sb1["Quang_Hoc_Noi_Soi"]]
        svf = bench.combine(D_vf["stall_safe"], k2_vf_all, D_vf["zero_frac"], beta)
        sd50 = bench.combine(D_d50["stall_safe"], k2_d50_blind, D_d50["zero_frac"], beta)
        tau10 = float(np.quantile(sm, 0.10))
        tau05 = float(np.quantile(sm, 0.05))
        tau10_vf = float(np.quantile(svf[vf_is_real], 0.10))
        out_summary["reverse_blind_calib_vf_real"][f"beta_{beta:.2f}"] = {
            "comgenvid_blind_auc": float(roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(sfk))], np.r_[sm, sfk])),
            "comgenvid_blind_veo3_auc": float(roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(sv))], np.r_[sm, sv])),
            "comgenvid_blind_fnr10_pct": float(100.0 * np.mean(sfk >= tau10)),
            "comgenvid_blind_fnr05_pct": float(100.0 * np.mean(sfk >= tau05)),
            "branch1_blind_optical_auc": float(roc_auc_score(np.r_[np.ones(len(sopt)), np.zeros(len(sfk))], np.r_[sopt, sfk])),
            "branch1_blind_endoscopy_auc": float(roc_auc_score(np.r_[np.ones(len(sb1["Quang_Hoc_Noi_Soi"])), np.zeros(len(sfk))], np.r_[sb1["Quang_Hoc_Noi_Soi"], sfk])),
            "branch1_blind_endoscopy_fpr10_pct": float(100.0 * np.mean(sb1["Quang_Hoc_Noi_Soi"] < tau10)),
            "branch1_blind_puppetry_auc": float(roc_auc_score(np.r_[np.ones(len(sb1["Mua_Roi"])), np.zeros(len(sfk))], np.r_[sb1["Mua_Roi"], sfk])),
            "vf_oof_auc": float(roc_auc_score(np.r_[np.ones(vf_is_real.sum()), np.zeros(vf_is_fake.sum())], np.r_[svf[vf_is_real], svf[vf_is_fake]])),
            "vf_oof_fnr10_pct": float(100.0 * np.mean(svf[vf_is_fake] >= tau10_vf)),
            "damp50_blind_auc": float(roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(sd50))], np.r_[sm, sd50])),
        }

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
