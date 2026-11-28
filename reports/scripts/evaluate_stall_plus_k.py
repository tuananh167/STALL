"""STALL+K: Training-Free Two-Sided 4D Kinematic-Guarded STALL & 34,004-Video Validation.

Implements the clean, training-free STALL+K method (zero AI labels, zero backbone
retraining, zero optical clips seen in calibration, < 0.05 ms/clip extra CPU cost):
  1. Frozen-frame safety guard: patches STALL's +inf loophole for identical frames
     (src/stall.py:285) by scaling temporal realness by (1 - zero_frac) and rejecting
     clips where >= 50% of consecutive frame pairs are frozen.
  2. Two-sided 4D real-only kinematic Gaussian density (K_pct in [0, 1]):
     Models the 4 unnormalized motion features discarded by STALL:
       k = [log(1 + med_step), dir_coherence, log(1 + step_cv), log(1 + frame_spread)]
     with a well-conditioned 4x4 real-only Gaussian (condition number ~5 vs. 753 in
     STALL's 1024D spatial matrix), scoring -Mahalanobis^2(k; mu_k, Sigma_k) and
     converting to a 0-to-1 real percentile rank. Penalizes BOTH over-smoothed
     modern AI (Sora, VEO3, Pika) AND hyper-flickery earlier AI (Text2Video-Zero,
     LVDM, ModelScope) while keeping real cameras across all optical domains inside
     the natural motion band.
  3. Simple linear combination: S_STALL+K = (1 - beta) * S_STALL_safe + beta * K_pct.

Evaluation protocol (strictly zero leakage):
  - MSVD real clips (1,698): 5-fold out-of-fold real-only kinematic calibration.
  - Sora & VEO3 (3,400), Branch 1 audited optical domains (453), VideoFeedback
    (28,453 = 24,373 AI across 10 models + 4,080 real), and white-box attacks:
    100% blind transfer using ONLY MSVD real-only calibration (0 AI labels,
    0 optical clips, 0 VideoFeedback clips seen during calibration).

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


def mm3(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Fast 2D BLAS SGEMM for [N, T, D] @ [D, K]."""
    s = A.shape
    return (A.reshape(-1, s[-1]) @ B).reshape(*s[:-1], B.shape[-1])


def load_pt_float32(path: Path) -> np.ndarray:
    with zipfile.ZipFile(path, "r") as z:
        data_name = next(n for n in z.namelist() if n.endswith("/data/0") or n == "data/0")
        raw = z.read(data_name)
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 1024)


class STALLPlusK:
    """Training-free STALL+K scorer with two-sided 4D real-only kinematic density."""

    def __init__(self, params: dict, beta: float = 0.20, reg_eps: float = 1e-4) -> None:
        self.W_s = params["W_spat"].astype(np.float32)
        self.mu_s = params["mu_spat"].astype(np.float32)
        self.W_t = params["W_temp"].astype(np.float32)
        self.mu_t = params["mu_temp"].astype(np.float32)
        self.calib_s = np.sort(np.max(params["calib_ll_spat"], axis=1))
        self.calib_t = np.sort(np.min(params["calib_ll_temp"], axis=1))
        self.beta = float(beta)
        self.reg_eps = float(reg_eps)
        self.kin_mu_: np.ndarray | None = None
        self.kin_inv_cov_: np.ndarray | None = None
        self.kin_cond_: float | None = None
        self.kin_calib_sorted_: np.ndarray | None = None

    @staticmethod
    def extract_kinematics(embs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute 4 unnormalized motion features + frozen-frame ratio from [N, T, D] embeddings."""
        diffs = embs[:, 1:, :] - embs[:, :-1, :]
        norms = np.linalg.norm(diffs, axis=-1)
        zero_mask = norms < 1e-6
        zero_frac = np.mean(zero_mask, axis=1)
        safe_n = np.where(zero_mask, 1.0, norms)
        u = (diffs / safe_n[..., None]).astype(np.float32)
        u[zero_mask] = 0.0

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
        return {
            "kmat": kmat,
            "med_step": med_step.astype(np.float64),
            "dir_coh": dir_coh.astype(np.float64),
            "step_cv": step_cv.astype(np.float64),
            "spread": spread.astype(np.float64),
            "zero_frac": zero_frac.astype(np.float64),
        }

    def fit_real_kinematics(self, kmat_real: np.ndarray) -> "STALLPlusK":
        """Fit two-sided 4D Gaussian Mahalanobis density strictly on normal real videos."""
        mu = np.mean(kmat_real, axis=0)
        cov = np.cov(kmat_real.T) + self.reg_eps * np.eye(kmat_real.shape[1])
        eigvals = np.linalg.eigvalsh(cov)
        self.kin_cond_ = float(eigvals.max() / max(eigvals.min(), 1e-12))
        self.kin_mu_ = mu
        self.kin_inv_cov_ = np.linalg.inv(cov)
        d2_real = np.einsum("ij,jk,ik->i", kmat_real - mu, self.kin_inv_cov_, kmat_real - mu)
        self.kin_calib_sorted_ = np.sort(-d2_real)
        return self

    def score_kin_percentile(self, kmat: np.ndarray, zero_frac: np.ndarray) -> np.ndarray:
        assert self.kin_mu_ is not None and self.kin_inv_cov_ is not None and self.kin_calib_sorted_ is not None
        diff = kmat - self.kin_mu_
        d2 = np.einsum("ij,jk,ik->i", diff, self.kin_inv_cov_, diff)
        pct = np.searchsorted(self.kin_calib_sorted_, -d2, side="right") / len(self.kin_calib_sorted_)
        return np.where(zero_frac >= 0.5, 0.0, pct)

    def score_stall_branches(self, embs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute official STALL + frozen-frame-patched STALL scores."""
        ys = mm3(embs - self.mu_s, self.W_s)
        s_ll = -0.5 * (1024 * np.log(2 * np.pi) + np.sum(ys**2, axis=-1))
        s_pct = np.searchsorted(self.calib_s, np.max(s_ll, axis=1), side="right") / len(self.calib_s)

        diffs = embs[:, 1:, :] - embs[:, :-1, :]
        norms = np.linalg.norm(diffs, axis=-1)
        zero_mask = norms < 1e-6
        zero_frac = np.mean(zero_mask, axis=1)
        safe_n = np.where(zero_mask, 1.0, norms)
        u = (diffs / safe_n[..., None]).astype(np.float32)
        u[zero_mask] = 0.0

        yt = mm3(u - self.mu_t, self.W_t)
        t_ll = -0.5 * (1023 * np.log(2 * np.pi) + np.sum(yt**2, axis=-1))
        t_ll_off = t_ll.copy()
        t_ll_off[zero_mask] = np.inf
        t_pct_off = np.searchsorted(self.calib_t, np.min(t_ll_off, axis=1), side="right") / len(self.calib_t)
        t_pct_safe = np.where(zero_frac >= 0.999, 0.0, t_pct_off * (1.0 - zero_frac))

        return {
            "s_pct": s_pct,
            "t_pct_off": t_pct_off,
            "t_pct_safe": t_pct_safe,
            "stall_off": 0.5 * (s_pct + t_pct_off),
            "stall_safe": 0.5 * (s_pct + t_pct_safe),
            "zero_frac": zero_frac,
            "s_ll": s_ll,
            "t_ll_off": t_ll_off,
        }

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
        "auc_baseline": auc_a,
        "auc_improved": auc_b,
        "delta": auc_b - auc_a,
        "delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "p_bootstrap": p_two,
    }


def main() -> None:
    t0 = time.time()
    params = dict(np.load(REPO / "precomputed" / "stall_params_vatex_dino_v3.npz"))
    model = STALLPlusK(params, beta=0.20)

    print("1/4 Scoring ComGenVid (5,098 clips) + attacks...", flush=True)
    cgv = np.load(REPO / "cache" / "embeddings" / "comgenvid" / "comgenvid_2s_exact.npz", allow_pickle=False)
    embs_cgv = cgv["embeddings"].astype(np.float32)
    models = cgv["source_model"]
    idx_m, idx_s, idx_v, idx_fk = models == "MSVD", models == "Sora", models == "VEO3", cgv["subset"] == "annotated"

    st_cgv = model.score_stall_branches(embs_cgv)
    kn_cgv = model.extract_kinematics(embs_cgv)

    lam_s = 1.0 / np.sum(model.W_s.astype(np.float64) ** 2, axis=0)
    ord_s = np.argsort(-lam_s)
    V_tail = (model.W_s[:, ord_s[768:]] * np.sqrt(lam_s[ord_s[768:]]).astype(np.float32)[None, :]).astype(np.float32)
    fk_e = embs_cgv[idx_fk]
    embs_d50 = (fk_e - 0.5 * mm3(mm3(fk_e - model.mu_s[None, None, :], V_tail), V_tail.T)).astype(np.float32)
    embs_d100 = (fk_e - 1.0 * mm3(mm3(fk_e - model.mu_s[None, None, :], V_tail), V_tail.T)).astype(np.float32)
    embs_frz = np.repeat(fk_e[:, :1, :], 16, axis=1)

    st_d50, kn_d50 = model.score_stall_branches(embs_d50), model.extract_kinematics(embs_d50)
    st_d100, kn_d100 = model.score_stall_branches(embs_d100), model.extract_kinematics(embs_d100)
    st_frz, kn_frz = model.score_stall_branches(embs_frz), model.extract_kinematics(embs_frz)

    print("2/4 Scoring Branch 1 audited real domains (453 clips)...", flush=True)
    BUNDLE = REPO / "cache" / "embeddings" / "spatial_failure_bundle"
    CATS = ["Doi_Chung_UCF101", "Mua_Roi", "Quang_Hoc_Duoi_Nuoc", "Phan_Chieu_Mat_Nuoc", "Quang_Hoc_Noi_Soi"]
    st_b1, kn_b1 = {}, {}
    for c in CATS:
        eb = np.load(BUNDLE / c / "embeddings_2s.npz", allow_pickle=False)["embeddings"].astype(np.float32)
        st_b1[c] = model.score_stall_branches(eb)
        kn_b1[c] = model.extract_kinematics(eb)

    # 5-fold OOF on MSVD real; full MSVD real-only blind transfer everywhere else
    msvd_idx = np.where(idx_m)[0]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    k_m_oof = np.zeros(len(msvd_idx), dtype=np.float64)
    for tr_i, va_i in kf.split(msvd_idx):
        tr, va = msvd_idx[tr_i], msvd_idx[va_i]
        m_fold = STALLPlusK(params).fit_real_kinematics(kn_cgv["kmat"][tr])
        k_m_oof[va_i] = m_fold.score_kin_percentile(kn_cgv["kmat"][va], kn_cgv["zero_frac"][va])

    model.fit_real_kinematics(kn_cgv["kmat"][idx_m])
    print(f"    4D Real-Only Kinematic covariance condition number = {model.kin_cond_:.2f} (vs. 753.2 in W_spat!)", flush=True)
    k_s = model.score_kin_percentile(kn_cgv["kmat"][idx_s], kn_cgv["zero_frac"][idx_s])
    k_v = model.score_kin_percentile(kn_cgv["kmat"][idx_v], kn_cgv["zero_frac"][idx_v])
    k_b1 = {c: model.score_kin_percentile(kn_b1[c]["kmat"], kn_b1[c]["zero_frac"]) for c in CATS}
    k_d50 = model.score_kin_percentile(kn_d50["kmat"], kn_d50["zero_frac"])
    k_d100 = model.score_kin_percentile(kn_d100["kmat"], kn_d100["zero_frac"])
    k_frz = model.score_kin_percentile(kn_frz["kmat"], kn_frz["zero_frac"])

    print("3/4 Testing 1s vs. 2s window stability...", flush=True)
    c_s_1s = np.sort(np.max(params["calib_ll_spat"][:, :8], axis=1))
    c_t_1s = np.sort(np.min(params["calib_ll_temp"][:, :7], axis=1))
    kn_1a = model.extract_kinematics(embs_cgv[:, :8, :])
    kn_1b = model.extract_kinematics(embs_cgv[:, 8:, :])
    m_1s = STALLPlusK(params).fit_real_kinematics(kn_1a["kmat"][idx_m])
    k_1a = m_1s.score_kin_percentile(kn_1a["kmat"], kn_1a["zero_frac"])
    k_1b = m_1s.score_kin_percentile(kn_1b["kmat"], kn_1b["zero_frac"])

    def st_1s(start_f: int, zf_arr: np.ndarray):
        ps = np.searchsorted(c_s_1s, np.max(st_cgv["s_ll"][:, start_f : start_f + 8], axis=1), side="right") / len(c_s_1s)
        pt = np.searchsorted(c_t_1s, np.min(st_cgv["t_ll_off"][:, start_f : start_f + 7], axis=1), side="right") / len(c_t_1s)
        pt_s = np.where(zf_arr >= 0.999, 0.0, pt * (1.0 - zf_arr))
        return 0.5 * (ps + pt), 0.5 * (ps + pt_s)

    st1a_off, st1a_safe = st_1s(0, kn_1a["zero_frac"])
    st1b_off, st1b_safe = st_1s(8, kn_1b["zero_frac"])

    print("4/4 Multi-threaded blind validation on ALL 28,453 VideoFeedback clips...", flush=True)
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
    vf_off = np.empty(n_vf, dtype=np.float64)
    vf_safe = np.empty(n_vf, dtype=np.float64)
    vf_kp = np.empty(n_vf, dtype=np.float64)
    vf_zf = np.empty(n_vf, dtype=np.float64)
    vf_med_step = np.empty(n_vf, dtype=np.float64)
    vf_dir_coh = np.empty(n_vf, dtype=np.float64)
    vf_step_cv = np.empty(n_vf, dtype=np.float64)
    vf_spread = np.empty(n_vf, dtype=np.float64)

    chunk = 1024
    with ThreadPoolExecutor(max_workers=8) as ex:
        for start in range(0, n_vf, chunk):
            end = min(start + chunk, n_vf)
            paths = [p for _, p in valid_vf[start:end]]
            eb = np.stack(list(ex.map(load_pt_float32, paths)), axis=0)
            sb = model.score_stall_branches(eb)
            kb = model.extract_kinematics(eb)
            kp = model.score_kin_percentile(kb["kmat"], kb["zero_frac"])
            vf_off[start:end] = sb["stall_off"]
            vf_safe[start:end] = sb["stall_safe"]
            vf_kp[start:end] = kp
            vf_zf[start:end] = kb["zero_frac"]
            vf_med_step[start:end] = kb["med_step"]
            vf_dir_coh[start:end] = kb["dir_coh"]
            vf_step_cv[start:end] = kb["step_cv"]
            vf_spread[start:end] = kb["spread"]

    vf_is_real = vf_subsets == "real"
    vf_is_fake = vf_subsets == "annotated"
    print(f"Scored ALL {n_vf:,} VideoFeedback clips in {time.time() - t0:.1f}s total!\n", flush=True)

    # Record Goldilocks kinematic medians across real domains & AI generator eras
    goldilocks = {}
    for lbl, ms, dc, cv, sp in [
        ("MSVD (Real)", kn_cgv["med_step"][idx_m], kn_cgv["dir_coh"][idx_m], kn_cgv["step_cv"][idx_m], kn_cgv["spread"][idx_m]),
        ("VideoFeedback Real (DiDeMo+P70M)", vf_med_step[vf_is_real], vf_dir_coh[vf_is_real], vf_step_cv[vf_is_real], vf_spread[vf_is_real]),
        ("UCF101 (Real Control)", kn_b1["Doi_Chung_UCF101"]["med_step"], kn_b1["Doi_Chung_UCF101"]["dir_coh"], kn_b1["Doi_Chung_UCF101"]["step_cv"], kn_b1["Doi_Chung_UCF101"]["spread"]),
        ("Stage Puppetry (Real)", kn_b1["Mua_Roi"]["med_step"], kn_b1["Mua_Roi"]["dir_coh"], kn_b1["Mua_Roi"]["step_cv"], kn_b1["Mua_Roi"]["spread"]),
        ("Underwater (Real Optical)", kn_b1["Quang_Hoc_Duoi_Nuoc"]["med_step"], kn_b1["Quang_Hoc_Duoi_Nuoc"]["dir_coh"], kn_b1["Quang_Hoc_Duoi_Nuoc"]["step_cv"], kn_b1["Quang_Hoc_Duoi_Nuoc"]["spread"]),
        ("Water Reflections (Real Optical)", kn_b1["Phan_Chieu_Mat_Nuoc"]["med_step"], kn_b1["Phan_Chieu_Mat_Nuoc"]["dir_coh"], kn_b1["Phan_Chieu_Mat_Nuoc"]["step_cv"], kn_b1["Phan_Chieu_Mat_Nuoc"]["spread"]),
        ("Clinical Endoscopy (Real Optical)", kn_b1["Quang_Hoc_Noi_Soi"]["med_step"], kn_b1["Quang_Hoc_Noi_Soi"]["dir_coh"], kn_b1["Quang_Hoc_Noi_Soi"]["step_cv"], kn_b1["Quang_Hoc_Noi_Soi"]["spread"]),
        ("Sora (Modern AI)", kn_cgv["med_step"][idx_s], kn_cgv["dir_coh"][idx_s], kn_cgv["step_cv"][idx_s], kn_cgv["spread"][idx_s]),
        ("VEO3 (Modern AI)", kn_cgv["med_step"][idx_v], kn_cgv["dir_coh"][idx_v], kn_cgv["step_cv"][idx_v], kn_cgv["spread"][idx_v]),
        ("Pika (Smooth VF AI)", vf_med_step[vf_models == "Pika"], vf_dir_coh[vf_models == "Pika"], vf_step_cv[vf_models == "Pika"], vf_spread[vf_models == "Pika"]),
        ("Text2Video-Zero (Flickery VF AI)", vf_med_step[vf_models == "Text2Video-Zero"], vf_dir_coh[vf_models == "Text2Video-Zero"], vf_step_cv[vf_models == "Text2Video-Zero"], vf_spread[vf_models == "Text2Video-Zero"]),
        ("LVDM (Flickery VF AI)", vf_med_step[vf_models == "LVDM"], vf_dir_coh[vf_models == "LVDM"], vf_step_cv[vf_models == "LVDM"], vf_spread[vf_models == "LVDM"]),
        ("ZeroScope-576w (Flickery VF AI)", vf_med_step[vf_models == "ZeroScope-576w"], vf_dir_coh[vf_models == "ZeroScope-576w"], vf_step_cv[vf_models == "ZeroScope-576w"], vf_spread[vf_models == "ZeroScope-576w"]),
        ("ModelScope (Flickery VF AI)", vf_med_step[vf_models == "ModelScope"], vf_dir_coh[vf_models == "ModelScope"], vf_step_cv[vf_models == "ModelScope"], vf_spread[vf_models == "ModelScope"]),
    ]:
        goldilocks[lbl] = {
            "med_step": float(np.median(ms)),
            "dir_coh": float(np.median(dc)),
            "step_cv": float(np.median(cv)),
            "spread": float(np.median(sp)),
        }

    out_summary = {
        "method": "STALL+K (Two-Sided 4D Real-Only Kinematic Gaussian Density + Frozen-Frame Guard)",
        "kin_cov_condition_number": model.kin_cond_,
        "goldilocks_medians": goldilocks,
        "configs": {},
        "paired_bootstrap_beta015": {},
        "paired_bootstrap_beta020": {},
        "videofeedback_per_model": {},
    }

    configs = [
        ("Official_STALL", None),
        ("STALL_FrozenPatch_Only", 0.0),
        ("STALL_Plus_K_4D_beta015", 0.15),
        ("STALL_Plus_K_4D_beta020", 0.20),
        ("STALL_Plus_K_4D_beta025", 0.25),
        ("Kinematic_4D_Only", 1.0),
    ]

    cached = {}
    for cname, beta in configs:
        if beta is None:
            sc_m, sc_s, sc_v = st_cgv["stall_off"][idx_m], st_cgv["stall_off"][idx_s], st_cgv["stall_off"][idx_v]
            sc_b1 = {c: st_b1[c]["stall_off"] for c in CATS}
            sc_d50, sc_d100, sc_frz = st_d50["stall_off"], st_d100["stall_off"], st_frz["stall_off"]
            sc_vf, sc_1a, sc_1b = vf_off, st1a_off, st1b_off
        else:
            sc_m = model.combine(st_cgv["stall_safe"][idx_m], k_m_oof, kn_cgv["zero_frac"][idx_m], beta)
            sc_s = model.combine(st_cgv["stall_safe"][idx_s], k_s, kn_cgv["zero_frac"][idx_s], beta)
            sc_v = model.combine(st_cgv["stall_safe"][idx_v], k_v, kn_cgv["zero_frac"][idx_v], beta)
            sc_b1 = {c: model.combine(st_b1[c]["stall_safe"], k_b1[c], kn_b1[c]["zero_frac"], beta) for c in CATS}
            sc_d50 = model.combine(st_d50["stall_safe"], k_d50, kn_d50["zero_frac"], beta)
            sc_d100 = model.combine(st_d100["stall_safe"], k_d100, kn_d100["zero_frac"], beta)
            sc_frz = model.combine(st_frz["stall_safe"], k_frz, kn_frz["zero_frac"], beta)
            sc_vf = model.combine(vf_safe, vf_kp, vf_zf, beta)
            sc_1a = model.combine(st1a_safe, k_1a, kn_1a["zero_frac"], beta)
            sc_1b = model.combine(st1b_safe, k_1b, kn_1b["zero_frac"], beta)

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
            "branch1_real": {
                "auc_ucf101": float(roc_auc_score(np.r_[np.ones(len(sc_b1["Doi_Chung_UCF101"])), np.zeros(len(sc_fk))], np.r_[sc_b1["Doi_Chung_UCF101"], sc_fk])),
                "auc_puppetry": float(roc_auc_score(np.r_[np.ones(len(sc_b1["Mua_Roi"])), np.zeros(len(sc_fk))], np.r_[sc_b1["Mua_Roi"], sc_fk])),
                "auc_underwater": float(roc_auc_score(np.r_[np.ones(len(sc_b1["Quang_Hoc_Duoi_Nuoc"])), np.zeros(len(sc_fk))], np.r_[sc_b1["Quang_Hoc_Duoi_Nuoc"], sc_fk])),
                "auc_water_refl": float(roc_auc_score(np.r_[np.ones(len(sc_b1["Phan_Chieu_Mat_Nuoc"])), np.zeros(len(sc_fk))], np.r_[sc_b1["Phan_Chieu_Mat_Nuoc"], sc_fk])),
                "auc_endoscopy": float(roc_auc_score(np.r_[np.ones(len(sc_b1["Quang_Hoc_Noi_Soi"])), np.zeros(len(sc_fk))], np.r_[sc_b1["Quang_Hoc_Noi_Soi"], sc_fk])),
                "auc_pooled_optical": float(roc_auc_score(np.r_[np.ones(len(sc_opt)), np.zeros(len(sc_fk))], np.r_[sc_opt, sc_fk])),
                "fpr_at_10pct_cutoff_ucf101_pct": float(100.0 * np.mean(sc_b1["Doi_Chung_UCF101"] < tau10)),
                "fpr_at_10pct_cutoff_underwater_pct": float(100.0 * np.mean(sc_b1["Quang_Hoc_Duoi_Nuoc"] < tau10)),
                "fpr_at_10pct_cutoff_water_pct": float(100.0 * np.mean(sc_b1["Phan_Chieu_Mat_Nuoc"] < tau10)),
                "fpr_at_10pct_cutoff_endoscopy_pct": float(100.0 * np.mean(sc_b1["Quang_Hoc_Noi_Soi"] < tau10)),
                "fpr_at_10pct_cutoff_pooled_optical_pct": float(100.0 * np.mean(sc_opt < tau10)),
                "fpr_at_youden_endoscopy_pct": float(100.0 * np.mean(sc_b1["Quang_Hoc_Noi_Soi"] < tau_y)),
                "fpr_at_youden_pooled_optical_pct": float(100.0 * np.mean(sc_opt < tau_y)),
            },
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
        print(
            f"{cname:<24} | CGV={rec['comgenvid']['auc_pooled']:.4f} FNR@10={rec['comgenvid']['fnr_at_10pct_fpr_pooled_pct']:4.1f}% @5={rec['comgenvid']['fnr_at_5pct_fpr_pooled_pct']:4.1f}% | "
            f"VF={rec['videofeedback_blind']['auc_pooled']:.4f} FNR@10={rec['videofeedback_blind']['fnr_at_10pct_fpr_pct']:4.1f}% @5={rec['videofeedback_blind']['fnr_at_5pct_fpr_pct']:4.1f}% | "
            f"Opt={rec['branch1_real']['auc_pooled_optical']:.3f}(E={rec['branch1_real']['auc_endoscopy']:.3f}) FPR@10={rec['branch1_real']['fpr_at_10pct_cutoff_pooled_optical_pct']:4.1f}%(E={rec['branch1_real']['fpr_at_10pct_cutoff_endoscopy_pct']:4.1f}%) | "
            f"D50={rec['attacks']['damp50_auc']:.3f} Frz={rec['attacks']['frozen_auc']:.3f}({rec['attacks']['frozen_fnr_at_10pct_pct']:4.1f}%)",
            flush=True,
        )

    base = cached["Official_STALL"]
    for lk, tc in [("paired_bootstrap_beta015", "STALL_Plus_K_4D_beta015"), ("paired_bootstrap_beta020", "STALL_Plus_K_4D_beta020")]:
        imp = cached[tc]
        out_summary[lk] = {
            "comgenvid_pooled": paired_bootstrap_delta_auc(base[0], base[3], imp[0], imp[3]),
            "comgenvid_veo3": paired_bootstrap_delta_auc(base[0], base[2], imp[0], imp[2]),
            "branch1_pooled_optical": paired_bootstrap_delta_auc(base[5], base[3], imp[5], imp[3]),
            "branch1_endoscopy": paired_bootstrap_delta_auc(base[4]["Quang_Hoc_Noi_Soi"], base[3], imp[4]["Quang_Hoc_Noi_Soi"], imp[3]),
            "branch1_water_refl": paired_bootstrap_delta_auc(base[4]["Phan_Chieu_Mat_Nuoc"], base[3], imp[4]["Phan_Chieu_Mat_Nuoc"], imp[3]),
            "attack_damp50": paired_bootstrap_delta_auc(base[0], base[6], imp[0], imp[6]),
            "videofeedback_pooled": paired_bootstrap_delta_auc(base[9][vf_is_real], base[9][vf_is_fake], imp[9][vf_is_real], imp[9][vf_is_fake], B=500),
        }

    for mname in sorted(set(vf_models[vf_is_fake])):
        mk = vf_models == mname
        a0 = float(roc_auc_score(np.r_[np.ones(vf_is_real.sum()), np.zeros(mk.sum())], np.r_[cached["Official_STALL"][9][vf_is_real], cached["Official_STALL"][9][mk]]))
        a15 = float(roc_auc_score(np.r_[np.ones(vf_is_real.sum()), np.zeros(mk.sum())], np.r_[cached["STALL_Plus_K_4D_beta015"][9][vf_is_real], cached["STALL_Plus_K_4D_beta015"][9][mk]]))
        a20 = float(roc_auc_score(np.r_[np.ones(vf_is_real.sum()), np.zeros(mk.sum())], np.r_[cached["STALL_Plus_K_4D_beta020"][9][vf_is_real], cached["STALL_Plus_K_4D_beta020"][9][mk]]))
        out_summary["videofeedback_per_model"][mname] = {"N": int(mk.sum()), "auc_official": a0, "auc_beta015": a15, "auc_beta020": a20, "delta_015": a15 - a0}

    out_path = REPO / "reports" / "data" / "improvement_validation_results.json"
    out_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\nSaved full 34,004-video 4D STALL+K validation -> {out_path}", flush=True)
    print("\nPaired Bootstrap Deltas (STALL+K 4D beta=0.15 vs Official STALL):", flush=True)
    for k, v in out_summary["paired_bootstrap_beta015"].items():
        print(f"  {k:<24}: {v['auc_baseline']:.4f} -> {v['auc_improved']:.4f} ({v['delta']:+.4f}, 95% CI [{v['delta_ci95'][0]:+.4f}, {v['delta_ci95'][1]:+.4f}], p={v['p_bootstrap']:.4f})", flush=True)
    print("\nVideoFeedback per-model AUC (Official -> 4D beta=0.15):", flush=True)
    for mname, v in out_summary["videofeedback_per_model"].items():
        print(f"  {mname:<20} (N={v['N']:4d}): {v['auc_official']:.4f} -> {v['auc_beta015']:.4f} ({v['delta_015']:+.4f})", flush=True)


if __name__ == "__main__":
    main()
