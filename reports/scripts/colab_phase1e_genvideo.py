"""Phase 1 Experiment 1E (Google Colab Runner): Full GenVideo Benchmark Evaluation.

Designed to run end-to-end on a Google Colab GPU (T4 / L4 / A100) with automatic
Google Drive checkpointing so Colab disconnects never lose extraction progress.

Benchmark coverage (STALL CVPR 2026 Official GenVideo Suite):
  - 10 AI Generators from ModelScope `cccnju/Gen-Video` (`GenVideo-Val.zip`, ~13 GB):
      2-second (16 frames @ 8 FPS): Crafter, Gen2, Lavie, ModelScope, MorphStudio,
                                    Show_1, Sora, WildScrape
      1-second (8 frames @ 8 FPS):  HotShot, MoonValley
  - Real Reference (`MSR-VTT`, zero Kaggle credentials needed):
      Downloaded from HuggingFace mirror `AlexZigma/msr-vtt` (`data/test_videos.zip`,
      ~2,990 official test clips; sampled deterministically to N=2,500 with seed=42).

Evaluates:
  1. Official STALL (exact VATEX parameters, pure float32 DINOv3 ViT-L/16, no TF32)
  2. STALL + Continuous Frozen-Frame Guard (`STALL_FrozenPatch_Only`)
  3. Two-Sided STALL+K (beta=0.15) calibrated on disjoint real splits (MSVD & VF-Real
     parameters or 5-fold OOF on MSR-VTT) — reporting Pooled AUC, Equal-Weighted
     10-Generator Macro AUC, FNR@10% & FNR@5% real FPR, and per-generator breakdown!

Usage in Google Colab (after cloning repo + mounting Drive):
    python reports/scripts/colab_phase1e_genvideo.py \
        --work-dir /content/genvideo_work \
        --drive-out /content/drive/MyDrive/STALL_GenVideo \
        --max-real 2500
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import stats
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from stall import STALL  # noqa: E402

GENVIDEO_2S_MODELS = [
    "Crafter",
    "Gen2",
    "Lavie",
    "ModelScope",
    "MorphStudio",
    "Show_1",
    "Sora",
    "WildScrape",
]
GENVIDEO_1S_MODELS = ["HotShot", "MoonValley"]
ALL_GENVIDEO_MODELS = GENVIDEO_2S_MODELS + GENVIDEO_1S_MODELS


def sample_indices_8fps(video_path: Path, duration_sec: int, rng: np.random.RandomState) -> tuple[list[int] | None, float, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, 0.0, 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 0.0 or n_frames <= 0:
        return None, fps, n_frames

    target_n = int(duration_sec * 8)
    if fps >= 8.0:
        ratio = fps / 8.0
        max_k = int(np.floor((n_frames - 1) / ratio)) + 1
        all_8fps = [int(round(ratio * j)) for j in range(max_k)]
        all_8fps = [idx for idx in all_8fps if 0 <= idx < n_frames]
    else:
        all_8fps = list(range(n_frames))

    if len(all_8fps) < target_n:
        return None, fps, n_frames
    start_pos = int(rng.randint(0, len(all_8fps) - target_n + 1))
    return all_8fps[start_pos : start_pos + target_n], fps, n_frames


def decode_and_transform(video_path: Path, frame_idxs: list[int], transform) -> torch.Tensor | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    tensors = []
    # Sequential read up to max index is much faster & cleaner than repeated cap.set()
    needed = set(frame_idxs)
    max_idx = max(frame_idxs)
    frames_by_idx = {}
    cur = 0
    while cur <= max_idx:
        ret, fr = cap.read()
        if not ret:
            break
        if cur in needed:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            frames_by_idx[cur] = transform(Image.fromarray(rgb))
        cur += 1
    cap.release()
    if any(i not in frames_by_idx for i in frame_idxs):
        return None
    return torch.stack([frames_by_idx[i] for i in frame_idxs], dim=0)


def extract_folder_checkpointed(
    folder_name: str,
    video_paths: list[Path],
    duration_sec: int,
    detector: STALL | None,
    ckpt_dir: Path,
    get_detector=None,
    seed: int = 42,
    mini_batch: int = 16,
    gpu_batch_frames: int = 64,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Extract [N, T, 1024] float32 embeddings with atomic per-folder Drive checkpointing."""
    ckpt_path = ckpt_dir / f"genvideo_{duration_sec}s_{folder_name}.npz"
    if ckpt_path.exists():
        ck = np.load(ckpt_path, allow_pickle=False)
        print(f"  [RESUME] {ckpt_path.name}: shape={ck['embeddings'].shape}", flush=True)
        return (
            ck["embeddings"].astype(np.float32),
            [str(x) for x in ck["filenames"]],
            ck["frame_idxs"].astype(np.int32),
            ck["fps"].astype(np.float32),
        )

    if detector is None:
        if get_detector is None:
            raise RuntimeError(f"Checkpoint {ckpt_path.name} missing and no DINOv3 loader provided.")
        detector = get_detector()

    t0 = time.time()
    rng = np.random.RandomState(seed)
    plan = []
    for vp in sorted(video_paths):
        fidxs, fps, _ = sample_indices_8fps(vp, duration_sec, rng)
        if fidxs is not None:
            plan.append((vp, fidxs, fps))

    print(f"  [{folder_name:<12s} | {duration_sec}s] Eligible {len(plan)}/{len(video_paths)} clips...", flush=True)
    device = next(detector.model.parameters()).device
    target_t = duration_sec * 8

    embs_list, kept_names, kept_idxs, kept_fps = [], [], [], []
    for start in range(0, len(plan), mini_batch):
        chunk = plan[start : start + mini_batch]
        with ThreadPoolExecutor(max_workers=4) as ex:
            tens = list(ex.map(lambda it: decode_and_transform(it[0], it[1], detector.transform), chunk))

        valid_pairs = [(c, t) for c, t in zip(chunk, tens) if t is not None and len(t) == target_t]
        if not valid_pairs:
            continue

        flat = torch.cat([t for _, t in valid_pairs], dim=0)
        mb_out = []
        with torch.no_grad():
            for f0 in range(0, len(flat), gpu_batch_frames):
                x = flat[f0 : f0 + gpu_batch_frames].to(device=device, dtype=torch.float32)
                mb_out.append(detector.model(x).cpu().numpy().astype(np.float32))
                del x
        arr = np.concatenate(mb_out, axis=0).reshape(len(valid_pairs), target_t, 1024)
        embs_list.append(arr)
        for (vp, fidxs, fps), _ in valid_pairs:
            kept_names.append(vp.name)
            kept_idxs.append(fidxs)
            kept_fps.append(fps)
        del flat, tens, valid_pairs, mb_out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if (start + mini_batch) % 320 == 0 or (start + mini_batch) >= len(plan):
            n_done = sum(len(a) for a in embs_list)
            print(f"    [{folder_name:<12s} | {duration_sec}s] {n_done}/{len(plan)} done ({time.time() - t0:.1f}s)", flush=True)

    all_embs = np.concatenate(embs_list, axis=0) if embs_list else np.empty((0, target_t, 1024), dtype=np.float32)
    all_idxs = np.array(kept_idxs, dtype=np.int32) if kept_idxs else np.empty((0, target_t), dtype=np.int32)
    all_fps = np.array(kept_fps, dtype=np.float32)

    tmp_path = ckpt_dir / f"genvideo_{duration_sec}s_{folder_name}.tmp.npz"
    np.savez(
        tmp_path,
        embeddings=all_embs,
        filenames=np.array(kept_names),
        frame_idxs=all_idxs,
        fps=all_fps,
    )
    os.replace(tmp_path, ckpt_path)
    print(f"  [SAVED] {ckpt_path.name}: {all_embs.shape} ({time.time() - t0:.1f}s)", flush=True)
    return all_embs, kept_names, all_idxs, all_fps


def score_official_and_guard(
    embs: np.ndarray,
    params: dict,
    duration_sec: int,
    frame_idxs: np.ndarray | None = None,
    fps: np.ndarray | None = None,
    tau0: float = 1e-2,
) -> dict:
    """Score Official STALL + Continuous Frozen-Frame Guard + delta-t Cadence-Normalized 4D Kinematics."""
    if len(embs) == 0:
        empty1 = np.empty((0,), dtype=np.float64)
        return {
            "s_pct": empty1,
            "t_pct": empty1,
            "w_act": empty1,
            "official": empty1,
            "guard": empty1,
            "kmat": np.empty((0, 4), dtype=np.float64),
        }

    W_s = params["W_spat"].astype(np.float32)
    mu_s = params["mu_spat"].astype(np.float32)
    W_t = params["W_temp"].astype(np.float32)
    mu_t = params["mu_temp"].astype(np.float32)
    if duration_sec == 2:
        calib_s = np.sort(np.max(params["calib_ll_spat"], axis=1))
        calib_t = np.sort(np.min(params["calib_ll_temp"], axis=1))
    else:
        calib_s = np.sort(np.max(params["calib_ll_spat"][:, :8], axis=1))
        calib_t = np.sort(np.min(params["calib_ll_temp"][:, :7], axis=1))

    ys = np.matmul(embs - mu_s, W_s)
    s_ll = -0.5 * (1024 * np.log(2.0 * np.pi) + (ys ** 2).sum(axis=-1))
    s_pct = np.searchsorted(calib_s, np.max(s_ll, axis=1), side="right") / len(calib_s)

    diffs = embs[:, 1:, :] - embs[:, :-1, :]
    norms = np.linalg.norm(diffs, axis=-1)
    zero_mask = norms == 0.0
    safe_n = np.where(zero_mask, 1.0, norms)
    u = (diffs / safe_n[..., None]).astype(np.float32)
    u[zero_mask] = 0.0

    yt = np.matmul(u - mu_t, W_t)
    t_ll = -0.5 * (1023 * np.log(2.0 * np.pi) + (yt ** 2).sum(axis=-1))
    t_ll_off = t_ll.copy()
    t_ll_off[zero_mask] = np.inf
    t_pct = np.searchsorted(calib_t, np.min(t_ll_off, axis=1), side="right") / len(calib_t)

    norms64 = norms.astype(np.float64)
    all_static = np.all(zero_mask, axis=1)

    # Exact timestamp-delta (dt_scale) cadence normalization matching evaluate_stall_plus_k.py
    if frame_idxs is not None and fps is not None and len(frame_idxs) == len(embs):
        df_idxs = np.diff(np.asarray(frame_idxs, dtype=np.float64), axis=1)
        fps_arr = np.asarray(fps, dtype=np.float64)[:, None]
        dt_scale = (df_idxs * 8.0) / np.where(fps_arr > 0.0, fps_arr, np.nan)
        dt_scale = np.where(np.isfinite(dt_scale) & (dt_scale > 0.0), dt_scale, 1.0)
        norms_kin = norms64 / dt_scale
    else:
        norms_kin = norms64

    w_act = np.where(all_static, 0.0, np.mean((norms_kin ** 2) / (norms_kin ** 2 + tau0 ** 2), axis=1))
    off_score = np.where(all_static, s_pct, 0.5 * (s_pct + t_pct))
    guard_score = (1.0 - w_act) * s_pct + w_act * 0.5 * (s_pct + t_pct)

    # Unconstrained, cut-tolerant, cadence-normalized 4D kinematics
    med_step = np.median(norms_kin, axis=1)
    q25, q75 = np.percentile(norms_kin, 25, axis=1), np.percentile(norms_kin, 75, axis=1)
    iqr_ratio = (q75 - q25) / np.maximum(med_step, 1e-6)
    dir_cos = np.sum(u[:, 1:, :] * u[:, :-1, :], axis=-1)
    valid_p = (~zero_mask[:, 1:]) & (~zero_mask[:, :-1])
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
    kmat = np.column_stack([
        np.log(np.maximum(med_step, 1e-6)),
        np.arctanh(np.clip(dir_coh, -0.999, 0.999)),
        np.log(np.maximum(iqr_ratio, 1e-6)),
        np.log(np.maximum(spread, 1e-6)),
    ]).astype(np.float64)

    return {
        "s_pct": s_pct.astype(np.float64),
        "t_pct": t_pct.astype(np.float64),
        "w_act": w_act.astype(np.float64),
        "official": off_score.astype(np.float64),
        "guard": guard_score.astype(np.float64),
        "kmat": kmat,
    }


def _score_hotelling_f(mu: np.ndarray, inv_cov: np.ndarray, n_tr: int, kmat: np.ndarray) -> np.ndarray:
    """Exact parametric Hotelling F survival score (higher = more compatible with real)."""
    arr = np.asarray(kmat, dtype=np.float64)
    p = len(mu)
    if n_tr <= p:
        return np.full(len(arr), 0.5, dtype=np.float64)
    d = arr - mu
    d2 = np.maximum(np.einsum("ij,jk,ik->i", d, inv_cov, d), 0.0)
    f_stat = ((n_tr * (n_tr - p)) / ((n_tr - 1.0) * (n_tr + 1.0) * p)) * d2
    return stats.f.sf(f_stat, p, n_tr - p).astype(np.float64)


def score_pretrained_fits(fits_json: list[dict], kmat: np.ndarray) -> np.ndarray:
    """Score kmat through an ensemble of pre-fitted 5-fold 4D Gaussian models via Hotelling F."""
    if len(kmat) == 0:
        return np.empty((0,), dtype=np.float64)
    parts = []
    for f in fits_json:
        mu = np.asarray(f["mu"], dtype=np.float64)
        inv_cov = np.asarray(f["inv_cov"], dtype=np.float64)
        n_tr = int(f["n_tr"])
        parts.append(_score_hotelling_f(mu, inv_cov, n_tr, kmat))
    return np.mean(parts, axis=0)


def paired_bootstrap_delta_auc(
    real_a,
    fake_a,
    real_b,
    fake_b,
    B: int = 2000,
    seed: int = 42,
    real_clusters: np.ndarray | None = None,
    fake_clusters: np.ndarray | None = None,
) -> dict:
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

    def _inv(n, cl):
        if cl is None:
            return np.arange(n, dtype=np.int64), n
        _, inv = np.unique(np.asarray(cl), return_inverse=True)
        return inv.astype(np.int64), int(inv.max()) + 1 if n > 0 else 0

    r_inv, n_r_cl = _inv(nr, real_clusters)
    f_inv, n_f_cl = _inv(nf, fake_clusters)
    rng = np.random.default_rng(seed)
    deltas = np.empty(B, dtype=np.float64)
    for b in range(B):
        wr = np.bincount(rng.integers(0, n_r_cl, size=n_r_cl), minlength=n_r_cl)[r_inv]
        wf = np.bincount(rng.integers(0, n_f_cl, size=n_f_cl), minlength=n_f_cl)[f_inv]
        sw = np.r_[wr, wf]
        deltas[b] = roc_auc_score(y_obs, sb_all, sample_weight=sw) - roc_auc_score(y_obs, sa_all, sample_weight=sw)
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


def evaluate_suite(
    real_d: dict,
    fake_dict: dict[str, dict],
    blind_msvd_fits: list[dict] | None = None,
    blind_vf_fits: list[dict] | None = None,
    beta: float = 0.15,
) -> dict:
    # Fit 5-fold symmetric 4D Gaussian on MSR-VTT real with exact Hotelling F scoring
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    kr = real_d["kmat"]
    fits = []
    splits = []
    for tr_i, va_i in kf.split(np.arange(len(kr))):
        Xtr = kr[tr_i]
        n_tr, p = Xtr.shape
        if n_tr > p:
            mu = Xtr.mean(axis=0)
            cov = np.atleast_2d(np.cov(Xtr, rowvar=False))
            cov = 0.5 * (cov + cov.T) + 1e-4 * np.eye(p)
            inv_cov = np.linalg.inv(cov)
        else:
            mu = Xtr.mean(axis=0) if n_tr > 0 else np.zeros(p, dtype=np.float64)
            inv_cov = np.eye(p, dtype=np.float64)
        fits.append((mu, inv_cov, n_tr))
        splits.append((tr_i, va_i))

    def combine(d, k_pct):
        return (1.0 - d["w_act"]) * d["s_pct"] + d["w_act"] * ((1.0 - beta) * 0.5 * (d["s_pct"] + d["t_pct"]) + beta * k_pct)

    real_scores = {
        "Official_STALL": real_d["official"],
        "STALL_FrozenPatch_Only": real_d["guard"],
    }
    if blind_msvd_fits is not None:
        real_scores["TwoSided_STALL_Plus_K_beta015_Blind_MSVD"] = combine(real_d, score_pretrained_fits(blind_msvd_fits, kr))
    if blind_vf_fits is not None:
        real_scores["TwoSided_STALL_Plus_K_beta015_Blind_VFReal"] = combine(real_d, score_pretrained_fits(blind_vf_fits, kr))

    oof_mname = "TwoSided_STALL_Plus_K_beta015_MSRVTT_OOF"
    all_method_names = list(real_scores.keys()) + [oof_mname]

    # Per-fold evaluation for MSR-VTT OOF (zero single-fold real vs. 5-fold ensemble AI variance asymmetry)
    oof_real_folds = []
    for (mu, inv_cov, n_tr), (_, va_i) in zip(fits, splits):
        d_va = {k: v[va_i] for k, v in real_d.items()}
        oof_real_folds.append(combine(d_va, _score_hotelling_f(mu, inv_cov, n_tr, kr[va_i])))

    per_model = {}
    pooled_fakes = {m: [] for m in real_scores}
    pooled_fakes_oof = [[] for _ in fits]
    for gname, fd in fake_dict.items():
        if len(fd["official"]) == 0:
            continue
        f_scores = {
            "Official_STALL": fd["official"],
            "STALL_FrozenPatch_Only": fd["guard"],
        }
        if blind_msvd_fits is not None:
            f_scores["TwoSided_STALL_Plus_K_beta015_Blind_MSVD"] = combine(fd, score_pretrained_fits(blind_msvd_fits, fd["kmat"]))
        if blind_vf_fits is not None:
            f_scores["TwoSided_STALL_Plus_K_beta015_Blind_VFReal"] = combine(fd, score_pretrained_fits(blind_vf_fits, fd["kmat"]))

        entry = {"N_fake": int(len(fd["official"])), "N_real": int(len(real_d["official"])), "methods": {}}
        for mname, r_sc in real_scores.items():
            f_sc = f_scores[mname]
            pooled_fakes[mname].append(f_sc)
            tau10 = float(np.quantile(r_sc, 0.10))
            tau05 = float(np.quantile(r_sc, 0.05))
            auc = float(roc_auc_score(np.r_[np.ones(len(r_sc)), np.zeros(len(f_sc))], np.r_[r_sc, f_sc]))
            entry["methods"][mname] = {
                "auc": auc,
                "fnr_at_10pct_fpr_pct": float(100.0 * np.mean(f_sc >= tau10)),
                "fnr_at_5pct_fpr_pct": float(100.0 * np.mean(f_sc >= tau05)),
                "fnr_ge_00903_pct": float(100.0 * np.mean(f_sc >= 0.0903)),
            }

        # Fold-matched evaluation for MSR-VTT OOF
        aucs_f, f10_f, f05_f, f090_f = [], [], [], []
        for fi, (mu, inv_cov, n_tr) in enumerate(fits):
            r_sc = oof_real_folds[fi]
            f_sc = combine(fd, _score_hotelling_f(mu, inv_cov, n_tr, fd["kmat"]))
            pooled_fakes_oof[fi].append(f_sc)
            t10, t05 = float(np.quantile(r_sc, 0.10)), float(np.quantile(r_sc, 0.05))
            aucs_f.append(float(roc_auc_score(np.r_[np.ones(len(r_sc)), np.zeros(len(f_sc))], np.r_[r_sc, f_sc])))
            f10_f.append(float(100.0 * np.mean(f_sc >= t10)))
            f05_f.append(float(100.0 * np.mean(f_sc >= t05)))
            f090_f.append(float(100.0 * np.mean(f_sc >= 0.0903)))
        entry["methods"][oof_mname] = {
            "auc": float(np.mean(aucs_f)),
            "fnr_at_10pct_fpr_pct": float(np.mean(f10_f)),
            "fnr_at_5pct_fpr_pct": float(np.mean(f05_f)),
            "fnr_ge_00903_pct": float(np.mean(f090_f)),
        }
        per_model[gname] = entry

    summary = {}
    paired_vs_official = {}
    off_r = real_scores["Official_STALL"]
    off_f = np.concatenate(pooled_fakes["Official_STALL"]) if pooled_fakes["Official_STALL"] else np.empty((0,))
    for mname in all_method_names:
        if mname != oof_mname:
            r_sc = real_scores[mname]
            all_f = np.concatenate(pooled_fakes[mname]) if pooled_fakes[mname] else np.empty((0,))
            if len(all_f) == 0:
                continue
            tau10 = float(np.quantile(r_sc, 0.10))
            tau05 = float(np.quantile(r_sc, 0.05))
            summary[mname] = {
                "N_real": int(len(r_sc)),
                "N_fake_total": int(len(all_f)),
                "pooled_auc": float(roc_auc_score(np.r_[np.ones(len(r_sc)), np.zeros(len(all_f))], np.r_[r_sc, all_f])),
                "macro_auc": float(np.mean([per_model[g]["methods"][mname]["auc"] for g in per_model])),
                "pooled_fnr_at_10pct_fpr_pct": float(100.0 * np.mean(all_f >= tau10)),
                "macro_fnr_at_10pct_fpr_pct": float(np.mean([per_model[g]["methods"][mname]["fnr_at_10pct_fpr_pct"] for g in per_model])),
                "pooled_fnr_at_5pct_fpr_pct": float(100.0 * np.mean(all_f >= tau05)),
                "macro_fnr_at_5pct_fpr_pct": float(np.mean([per_model[g]["methods"][mname]["fnr_at_5pct_fpr_pct"] for g in per_model])),
            }
            if mname != "Official_STALL":
                paired_vs_official[mname] = paired_bootstrap_delta_auc(off_r, off_f, r_sc, all_f, B=2000, seed=42)
        else:
            if not pooled_fakes_oof[0]:
                continue
            p_aucs, p_f10, p_f05 = [], [], []
            oof_f_folds = [np.concatenate(pf) for pf in pooled_fakes_oof]
            for fi, r_sc in enumerate(oof_real_folds):
                all_f = oof_f_folds[fi]
                t10, t05 = float(np.quantile(r_sc, 0.10)), float(np.quantile(r_sc, 0.05))
                p_aucs.append(float(roc_auc_score(np.r_[np.ones(len(r_sc)), np.zeros(len(all_f))], np.r_[r_sc, all_f])))
                p_f10.append(float(100.0 * np.mean(all_f >= t10)))
                p_f05.append(float(100.0 * np.mean(all_f >= t05)))
            summary[mname] = {
                "N_real": int(len(real_d["official"])),
                "N_fake_total": int(len(oof_f_folds[0])),
                "pooled_auc": float(np.mean(p_aucs)),
                "macro_auc": float(np.mean([per_model[g]["methods"][mname]["auc"] for g in per_model])),
                "pooled_fnr_at_10pct_fpr_pct": float(np.mean(p_f10)),
                "macro_fnr_at_10pct_fpr_pct": float(np.mean([per_model[g]["methods"][mname]["fnr_at_10pct_fpr_pct"] for g in per_model])),
                "pooled_fnr_at_5pct_fpr_pct": float(np.mean(p_f05)),
                "macro_fnr_at_5pct_fpr_pct": float(np.mean([per_model[g]["methods"][mname]["fnr_at_5pct_fpr_pct"] for g in per_model])),
            }
            # Fold-matched paired bootstrap for MSR-VTT OOF vs Official
            rng = np.random.default_rng(42)
            B_oof = 2000
            nf_tot = len(off_f)
            deltas = np.empty(B_oof, dtype=np.float64)
            for b in range(B_oof):
                ifk = rng.integers(0, nf_tot, size=nf_tot)
                df_b = []
                for fi, (_, va_i) in enumerate(splits):
                    ir = rng.integers(0, len(va_i), size=len(va_i))
                    yb = np.r_[np.ones(len(ir)), np.zeros(len(ifk))]
                    df_b.append(
                        roc_auc_score(yb, np.r_[oof_real_folds[fi][ir], oof_f_folds[fi][ifk]])
                        - roc_auc_score(yb, np.r_[off_r[va_i][ir], off_f[ifk]])
                    )
                deltas[b] = float(np.mean(df_b))
            k_lo, k_hi = int(np.sum(deltas <= 0.0)), int(np.sum(deltas >= 0.0))
            auc_a_oof = float(np.mean([roc_auc_score(np.r_[np.ones(len(va_i)), np.zeros(nf_tot)], np.r_[off_r[va_i], off_f]) for _, va_i in splits]))
            paired_vs_official[mname] = {
                "auc_a": auc_a_oof,
                "auc_b": float(np.mean(p_aucs)),
                "delta": float(np.mean(p_aucs)) - auc_a_oof,
                "delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
                "p_bootstrap": float(min(1.0, 2.0 * (min(k_lo, k_hi) + 1.0) / (B_oof + 1.0))),
            }
    return {"summary": summary, "paired_bootstrap_vs_official": paired_vs_official, "per_model": per_model}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=Path("/content/genvideo_work"))
    parser.add_argument("--drive-out", type=Path, default=Path("/content/drive/MyDrive/STALL_GenVideo"))
    parser.add_argument("--max-real", type=int, default=2500)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.drive_out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.drive_out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    fake_root = args.work_dir / "fake"
    real_root = args.work_dir / "real_msrvtt"

    if not args.skip_download:
        # 1. Download GenVideo-Val.zip (~13 GB) from ModelScope
        if not fake_root.exists() or len(list(fake_root.iterdir())) < 8:
            print("Step 1/4: Downloading GenVideo-Val.zip from ModelScope (cccnju/Gen-Video)...", flush=True)
            subprocess.run(
                ["modelscope", "download", "--dataset", "cccnju/Gen-Video", "GenVideo-Val.zip", "--local_dir", str(args.work_dir)],
                check=True,
            )
            zpath = args.work_dir / "GenVideo-Val.zip"
            print("  Extracting GenVideo-Val.zip...", flush=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(args.work_dir / "tmp_genvideo")
            # Locate Fake/ dir inside extracted tree
            fake_src = next((args.work_dir / "tmp_genvideo").rglob("Fake"))
            fake_src.rename(fake_root)
            zpath.unlink(missing_ok=True)

        # 2. Download MSR-VTT test_videos.zip from HuggingFace AlexZigma/msr-vtt (no Kaggle key required!)
        if not real_root.exists() or len(list(real_root.rglob("*.mp4"))) < 1000:
            print("Step 2/4: Downloading MSR-VTT test videos from HF AlexZigma/msr-vtt...", flush=True)
            z_msrvtt = Path(
                hf_hub_download(
                    repo_id="AlexZigma/msr-vtt",
                    repo_type="dataset",
                    filename="data/test_videos.zip",
                    local_dir=str(args.work_dir),
                )
            )
            real_root.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z_msrvtt, "r") as zf:
                zf.extractall(real_root)
            z_msrvtt.unlink(missing_ok=True)

    # 3. Extract pure-float32 DINOv3 embeddings with lazy loading (skips DINOv3 entirely if all checkpoints exist)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    params = dict(np.load(REPO / "precomputed/stall_params_vatex_dino_v3.npz"))
    det_holder: list[STALL | None] = [None]

    def get_det() -> STALL:
        if det_holder[0] is None:
            print("Step 3/4: Loading pure-float32 DINOv3 ViT-L/16 on", device, "...", flush=True)
            det_holder[0] = STALL(device, params, load_dino=True)
        return det_holder[0]

    all_real_mp4s = sorted(real_root.rglob("*.mp4")) if real_root.exists() else []
    rng_sub = np.random.RandomState(42)
    if len(all_real_mp4s) > args.max_real:
        pick = np.sort(rng_sub.choice(len(all_real_mp4s), size=args.max_real, replace=False))
        real_mp4s = [all_real_mp4s[i] for i in pick]
    else:
        real_mp4s = all_real_mp4s
    print(f"Step 3/4: Loading/extracting checkpoints (local real mp4s={len(real_mp4s)})...", flush=True)

    real_2s_embs, _, real_2s_idxs, real_2s_fps = extract_folder_checkpointed("MSR-VTT", real_mp4s, 2, None, ckpt_dir, get_detector=get_det)
    real_1s_embs, _, real_1s_idxs, real_1s_fps = extract_folder_checkpointed("MSR-VTT", real_mp4s, 1, None, ckpt_dir, get_detector=get_det)

    fake_2s_scored = {}
    for gname in GENVIDEO_2S_MODELS:
        gdir = fake_root / gname
        vids = sorted(gdir.rglob("*.mp4")) if gdir.exists() else []
        embs, _, fidxs, fps = extract_folder_checkpointed(gname, vids, 2, None, ckpt_dir, get_detector=get_det)
        fake_2s_scored[gname] = score_official_and_guard(embs, params, duration_sec=2, frame_idxs=fidxs, fps=fps)

    fake_1s_scored = {}
    for gname in GENVIDEO_1S_MODELS:
        gdir = fake_root / gname
        vids = sorted(gdir.rglob("*.mp4")) if gdir.exists() else []
        embs, _, fidxs, fps = extract_folder_checkpointed(gname, vids, 1, None, ckpt_dir, get_detector=get_det)
        fake_1s_scored[gname] = score_official_and_guard(embs, params, duration_sec=1, frame_idxs=fidxs, fps=fps)

    print("Step 4/4: Evaluating Official STALL, FrozenPatch, Blind MSVD/VFReal STALL+K, and MSR-VTT OOF...", flush=True)
    real_2s_scored = score_official_and_guard(real_2s_embs, params, duration_sec=2, frame_idxs=real_2s_idxs, fps=real_2s_fps)
    real_1s_scored = score_official_and_guard(real_1s_embs, params, duration_sec=1, frame_idxs=real_1s_idxs, fps=real_1s_fps)

    pretrained_path = REPO / "reports/data/kin4d_pretrained_fits.json"
    pretrained = json.loads(pretrained_path.read_text(encoding="utf-8")) if pretrained_path.exists() else {}
    res_2s = evaluate_suite(
        real_2s_scored,
        fake_2s_scored,
        blind_msvd_fits=pretrained.get("msvd_2s"),
        blind_vf_fits=pretrained.get("vf_real_2s"),
        beta=0.15,
    )
    res_1s = evaluate_suite(
        real_1s_scored,
        fake_1s_scored,
        blind_msvd_fits=pretrained.get("msvd_1s"),
        blind_vf_fits=pretrained.get("vf_real_1s"),
        beta=0.15,
    )

    # Combined 10-generator macro AUC, FNR@10%, and FNR@5% (8 models @ 2s + 2 models @ 1s)
    combined_macro = {}
    for mname in res_2s["summary"]:
        per_2s = [(res_2s["per_model"][g]["N_fake"], res_2s["per_model"][g]["methods"][mname]) for g in res_2s["per_model"]]
        per_1s = [(res_1s["per_model"][g]["N_fake"], res_1s["per_model"][g]["methods"][mname]) for g in res_1s["per_model"]]
        per_all = per_2s + per_1s
        aucs10 = [m["auc"] for _, m in per_all]
        fnr10 = [m["fnr_at_10pct_fpr_pct"] for _, m in per_all]
        fnr05 = [m["fnr_at_5pct_fpr_pct"] for _, m in per_all]
        total_fake = sum(n for n, _ in per_all)
        pooled_fnr10 = sum(n * m["fnr_at_10pct_fpr_pct"] for n, m in per_all) / max(total_fake, 1)
        pooled_fnr05 = sum(n * m["fnr_at_5pct_fpr_pct"] for n, m in per_all) / max(total_fake, 1)
        combined_macro[mname] = {
            "macro_10gen_auc": float(np.mean(aucs10)),
            "macro_10gen_fnr_at_10pct_fpr_pct": float(np.mean(fnr10)),
            "macro_10gen_fnr_at_5pct_fpr_pct": float(np.mean(fnr05)),
            "pooled_10gen_fnr_at_10pct_fpr_pct": float(pooled_fnr10),
            "pooled_10gen_fnr_at_5pct_fpr_pct": float(pooled_fnr05),
        }

    payload = {
        "experiment": "Phase 1E: Official GenVideo Benchmark (10 AI Generators vs MSR-VTT Real)",
        "real_source": f"AlexZigma/msr-vtt (N={len(real_mp4s)} sampled from {len(all_real_mp4s)}, seed=42)",
        "combined_10gen_macro": combined_macro,
        "suite_2s_8generators": res_2s,
        "suite_1s_2generators": res_1s,
    }
    out_drive = args.drive_out / "phase1_genvideo_evaluation.json"
    out_drive.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_repo = REPO / "reports/data/phase1_genvideo_evaluation.json"
    out_repo.parent.mkdir(parents=True, exist_ok=True)
    out_repo.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== GENVIDEO 10-GENERATOR MACRO SUMMARY ===")
    for mname, v in combined_macro.items():
        print(f"  {mname:<42s} | Macro-10 AUC={v['macro_10gen_auc']:.4f} | Macro-10 FNR@10%={v['macro_10gen_fnr_at_10pct_fpr_pct']:.1f}%")
    print(f"\nSaved -> {out_drive} and {out_repo}", flush=True)


if __name__ == "__main__":
    main()
