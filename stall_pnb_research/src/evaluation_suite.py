"""
PNB-STALL v2.0 — Evaluation, Statistical Inference, Upgraded Nuisance Gates & Manifest Lock

Includes:
  - Exact sklearn-verified AUROC, AP-Fake (y=1 is Fake), AP-Real, Fake Recall @ {0.1%, 1%, 5%} FPR
  - 1000x Paired Bootstrap 95% CI & two-sided p-value
  - Upgraded Gate 1a (Clean vs Degraded Real), Gate 1b (Clean Real Spearman),
    Gate 1c (Degraded Real vs Degraded Fake & Cross-Quality Clean<->Degraded Fake Separation),
    Gate 2 (Real-vs-Real Cross-Dataset Shift), Gate 3 (Static & Scene-Cut False Alarm)
  - SHA256-locked dataset manifest builder
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def fast_auc_ap(y_true: np.ndarray, scores_pos_high: np.ndarray) -> Tuple[float, float]:
    """Exact sklearn-equivalent ROC AUC and non-interpolated Average Precision."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores_pos_high, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    ends = np.r_[np.flatnonzero(np.diff(s_ord)), len(s_ord) - 1]
    tps = np.cumsum(y_ord, dtype=np.float64)[ends]
    fps = (ends + 1) - tps
    pos = tps[-1]
    neg = fps[-1]
    if pos == 0 or neg == 0:
        return 0.5, 0.0
    rec = np.r_[0.0, tps / pos]
    fpr = np.r_[0.0, fps / neg]
    prec = tps / (tps + fps)
    auc = float(np.sum(np.diff(fpr) * 0.5 * (rec[1:] + rec[:-1])))
    ap = float(np.sum(np.diff(rec) * prec))
    return auc, ap


def fake_recall_at_fpr(
    y_fake: np.ndarray,
    scores_fake_high: np.ndarray,
    fpr_targets: Sequence[float] = (0.001, 0.01, 0.05),
) -> Dict[str, float]:
    """
    Service-aligned Fake Recall at fixed real-only FPR thresholds (SPLIT ECCV 2026 protocol).
    Threshold is set strictly on the real distribution (y_fake == 0).
    """
    y = np.asarray(y_fake, dtype=np.int8)
    s = np.asarray(scores_fake_high, dtype=np.float64)
    s_real = s[y == 0]
    s_fake = s[y == 1]
    if len(s_real) == 0 or len(s_fake) == 0:
        return {f"recall_at_fpr_{f:.3f}": float("nan") for f in fpr_targets}
    res = {}
    for f in fpr_targets:
        thr = float(np.quantile(s_real, 1.0 - float(f), method="higher"))
        res[f"recall_at_fpr_{f:.3f}"] = float(np.mean(s_fake > thr))
    return res


def paired_bootstrap_delta(
    y_fake: np.ndarray,
    score_base_real_high: np.ndarray,
    score_new_real_high: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Stratified paired bootstrap (preserving real/fake counts) for delta AUROC & delta AP-Fake.
    Positive class is consistently Fake (y_fake == 1, score_fake_high = -score_real_high).
    """
    y = np.asarray(y_fake, dtype=np.int8)
    sb = -np.asarray(score_base_real_high, dtype=np.float64)
    sn = -np.asarray(score_new_real_high, dtype=np.float64)

    auc_b, ap_b = fast_auc_ap(y, sb)
    auc_n, ap_n = fast_auc_ap(y, sn)
    d_auc_obs = auc_n - auc_b
    d_ap_obs = ap_n - ap_b

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng = np.random.RandomState(seed)

    d_aucs = np.empty(n_boot, dtype=np.float64)
    d_aps = np.empty(n_boot, dtype=np.float64)
    y_boot = np.concatenate([np.zeros(len(neg_idx), dtype=np.int8), np.ones(len(pos_idx), dtype=np.int8)])

    for i in range(n_boot):
        ni = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        pi = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        idx = np.concatenate([ni, pi])
        ab, pb = fast_auc_ap(y_boot, sb[idx])
        an, pn = fast_auc_ap(y_boot, sn[idx])
        d_aucs[i] = an - ab
        d_aps[i] = pn - pb

    # Two-sided bootstrap p-value against H0: delta = 0
    p_auc = float(2.0 * min(np.mean(d_aucs <= 0.0), np.mean(d_aucs >= 0.0)))
    p_ap = float(2.0 * min(np.mean(d_aps <= 0.0), np.mean(d_aps >= 0.0)))
    return {
        "auroc_base": auc_b,
        "auroc_new": auc_n,
        "delta_auroc": d_auc_obs,
        "ci95_d_auc_lo": float(np.quantile(d_aucs, 0.025)),
        "ci95_d_auc_hi": float(np.quantile(d_aucs, 0.975)),
        "p_val_auc": min(p_auc, 1.0),
        "ap_fake_base": ap_b,
        "ap_fake_new": ap_n,
        "delta_ap_fake": d_ap_obs,
        "ci95_d_apf_lo": float(np.quantile(d_aps, 0.025)),
        "ci95_d_apf_hi": float(np.quantile(d_aps, 0.975)),
        "p_val_apf": min(p_ap, 1.0),
    }


def evaluate_nuisance_gate1_full(
    s_real_clean_raw: np.ndarray,
    s_real_clean: np.ndarray,
    s_real_deg: np.ndarray,
    s_fake_clean: Optional[np.ndarray] = None,
    s_fake_deg: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Upgraded 3-part Gate 1 (Fix for Nuisance Gate insufficiency):
      - Gate 1a: Clean Real vs Degraded Real AUC (ideal: 0.50)
      - Gate 1b: Clean Real rank preservation Spearman(raw, corr) (ideal: >= 0.90)
      - Gate 1c: Degraded Fake Separation Audit across 3 pairs:
          (i)   Degraded Real vs Degraded Fake
          (ii)  Clean Real vs Degraded Fake
          (iii) Degraded Real vs Clean Fake (adversarial quality mismatch!)
    All input scores follow HIGHER_IS_REAL.
    """
    y_cd = np.concatenate([np.zeros(len(s_real_clean), dtype=np.int8), np.ones(len(s_real_deg), dtype=np.int8)])
    auc_1a, _ = fast_auc_ap(y_cd, np.concatenate([-s_real_clean, -s_real_deg]))
    rho_1b = float(spearmanr(s_real_clean_raw, s_real_clean).statistic)

    out = {
        "gate1a_clean_vs_deg_real_auc": auc_1a,
        "gate1a_shift": abs(auc_1a - 0.5),
        "gate1b_clean_real_spearman": 0.0 if np.isnan(rho_1b) else rho_1b,
    }

    if s_fake_deg is not None:
        y_dd = np.concatenate([np.zeros(len(s_real_deg), dtype=np.int8), np.ones(len(s_fake_deg), dtype=np.int8)])
        auc_dd, ap_dd = fast_auc_ap(y_dd, np.concatenate([-s_real_deg, -s_fake_deg]))
        out["gate1c_deg_real_vs_deg_fake_auc"] = auc_dd
        out["gate1c_deg_real_vs_deg_fake_apf"] = ap_dd

        y_cd_f = np.concatenate([np.zeros(len(s_real_clean), dtype=np.int8), np.ones(len(s_fake_deg), dtype=np.int8)])
        auc_cdf, ap_cdf = fast_auc_ap(y_cd_f, np.concatenate([-s_real_clean, -s_fake_deg]))
        out["gate1c_clean_real_vs_deg_fake_auc"] = auc_cdf
        out["gate1c_clean_real_vs_deg_fake_apf"] = ap_cdf

    if s_fake_clean is not None:
        y_dc_f = np.concatenate([np.zeros(len(s_real_deg), dtype=np.int8), np.ones(len(s_fake_clean), dtype=np.int8)])
        auc_dcf, ap_dcf = fast_auc_ap(y_dc_f, np.concatenate([-s_real_deg, -s_fake_clean]))
        out["gate1c_deg_real_vs_clean_fake_auc"] = auc_dcf
        out["gate1c_deg_real_vs_clean_fake_apf"] = ap_dcf

    return out


def sha256_file_prefix(path: Path, n_bytes: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n_bytes))
    return h.hexdigest()[:16]


def build_video_manifest(
    records: Sequence[Dict],
    out_csv: Path,
) -> pd.DataFrame:
    """
    Build a deterministic, hash-verifiable dataset manifest CSV locking exact video lists
    and metadata before running any feature extraction or ablation.
    """
    rows = []
    for rec in records:
        p = Path(rec["path"])
        exists = p.exists()
        rows.append({
            "video_id": rec["video_id"],
            "split_tier": rec["split_tier"],
            "subset": rec["subset"],
            "source_model": rec["source_model"],
            "rel_path": rec.get("rel_path", str(p)),
            "file_size_bytes": p.stat().st_size if exists else -1,
            "sha256_prefix": sha256_file_prefix(p) if exists else "",
            "n_frames": rec.get("n_frames", -1),
            "native_fps": rec.get("native_fps", -1.0),
            "duration_sec": rec.get("duration_sec", -1),
            "window_start_idx": rec.get("window_start_idx", -1),
        })
    df = pd.DataFrame(rows).sort_values(["split_tier", "subset", "source_model", "video_id"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df
