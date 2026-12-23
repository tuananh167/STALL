"""Standalone TideNB scorer (NumPy-only, training-free, real-only reference).

Joint SC203 course framework integrating:
  - HardNB_0.99 (Kiet Nguyen; archived in kiet_stall_benchmark/simple_nb.py):
    frozen STALL VATEX PCA whitening + cumulative-variance/cliff band selection.
  - TIDE (counterfactual temporal decoder intervention; phase12_counterfactual_stall):
    120 frozen Wan2.1 joint-minus-framewise DINOv3 L24 difference directions
    projected into the exact same VATEX spatial whitening band.

Frozen definition (higher score = more FAKE; zero fake labels, zero inference-time VAE):
  - Input X: [T, 1024] or [N, T, 1024] DINOv3 ViT-L/16 layer-24 normalized CLS embeddings.
  - Band: HardNB_0.99 spatial nonzero band ([901, 1020] zero-based, k=120) and
          HardNB_0.99 temporal nonzero band ([948, 1020] zero-based, k_t=73).
  - Spatial vector v = (mean_t(X_t) - mu_spat) @ W_spat, restricted to spatial band.
  - Spatial energies (both operators trace 1):
        H(v) = mean(v^2) = ||v||^2 / k
        T(v) = mean((v @ D.T)^2) = (1 / N_bank) * sum_i (v . d_i)^2
        Q(v) = 0.5 * H(v) + 0.5 * T(v)
  - Temporal branch lt: exact original HardNB_0.99 temporal log-energy
    (max over valid consecutive steps with ||X_{t+1} - X_t||_2 > 1e-6 of
    mean_band(((de/||de|| - mu_temp) @ W_temp)^2); if no valid step, lt = 0.0).
  - Score: 0.5 * log(Q + 1e-8) + 0.5 * lt.

Usage on saved embeddings:
    python tide_nb.py --params tide_nb_params.npz --input some_embs.npz --key native__d3_l24
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

VERSION = "1.0.0"
EPS = 1e-8
DIFF_NORM_FLOOR = 1e-6
BANK_NORM_FLOOR = 1e-8
EMBED_DIM = 1024

EXPECTED_VATEX_SHA256 = "beede546ca4385242c2a26075b8087ab51bee709549fc4ddc79d0eef5acce240"
EXPECTED_BANK_SHA256 = "afa3263f09d9bf0b42ba4be983f8af243475d0d5d987d46ef2cc4ea9a37d2b0a"
EXPECTED_COMPACT_BANK_SHA256 = "408659cfb6222a2d88a5c8ff1ee14d1aedf04e3d93d6ddd38213a24774d7740a"
HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- Exact archived HardNB_0.99 spectrum helpers (simple_nb.py) ----

def eigvals_from_W(W: np.ndarray) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64)
    return 1.0 / (W ** 2).sum(0)


def k_cliff_tail(
    lam: np.ndarray,
    cliff_ratio: float = 2.0,
    rel_floor: float = 1e-5,
    tail_frac: float = 0.90,
    tail_cum: float = 0.995,
) -> int:
    """Tail-only cliff rule (identical to simple_nb.k_cliff_tail)."""
    D = len(lam)
    cum_full = np.cumsum(lam) / lam.sum()
    ratios = lam[:-1] / np.maximum(lam[1:], 1e-18)
    rel_next = lam[1:] / lam[0]
    in_tail = (np.arange(D - 1) >= max(2, int(np.floor(tail_frac * D)))) | (cum_full[:-1] >= tail_cum)
    cl = np.where(in_tail & ((ratios > cliff_ratio) | (rel_next < rel_floor)))[0]
    if not len(cl):
        return D
    c0 = int(cl[0])
    return c0 if lam[c0] / lam[0] < rel_floor else c0 + 1


def k_from_cumvar(lam: np.ndarray, c: float) -> int:
    """First PC index whose preceding cumulative explained variance is >= c."""
    before = np.concatenate([[0.0], np.cumsum(lam)[:-1]]) / lam.sum()
    return int(np.searchsorted(before, c, side="left"))


def hardnb_band_weights(lam: np.ndarray, cumvar: float = 0.99) -> Tuple[np.ndarray, int, int]:
    """Return (weights[D], k_lo, k_cliff) for HardNB_c (identical to simple_nb.build_banks)."""
    D = len(lam)
    k0 = k_from_cumvar(lam, cumvar)
    kc = k_cliff_tail(lam)
    w = np.zeros(D, dtype=np.float64)
    w[k0:kc] = 1.0 / max(kc - k0, 1)
    return w, k0, kc


# ---- Deterministic standalone parameter builder ----

def _normalize_bank(delta: np.ndarray, clip_ids: List[str], norm_floor: float = BANK_NORM_FLOOR) -> Tuple[np.ndarray, List[str], List[Dict[str, Any]]]:
    kept_vecs = []
    kept_ids = []
    rejected = []
    for cid, row in zip(clip_ids, delta):
        if not np.isfinite(row).all():
            rejected.append({"clip_id": cid, "reason": "nonfinite", "norm": None})
            continue
        nrm = float(np.linalg.norm(row))
        if nrm <= norm_floor:
            rejected.append({"clip_id": cid, "reason": "norm_le_floor", "norm": nrm})
            continue
        kept_vecs.append(row / nrm)
        kept_ids.append(cid)
    if not kept_vecs:
        raise ValueError("No usable bank directions remained after filtering.")
    return np.stack(kept_vecs, axis=0).astype(np.float64), kept_ids, rejected


def build_tide_nb_params(
    vatex_params_path: Path,
    decoder_bank_log_path: Path,
    out_npz_path: Path,
    verify_expected_hashes: bool = True,
) -> Dict[str, Any]:
    """Build standalone tide_nb_params.npz deterministically without mutating inputs."""
    vatex_sha = sha256_file(vatex_params_path)
    bank_sha = sha256_file(decoder_bank_log_path)
    compact = decoder_bank_log_path.suffix == ".npz"
    if verify_expected_hashes:
        if vatex_sha != EXPECTED_VATEX_SHA256:
            raise ValueError(f"VATEX SHA mismatch: got {vatex_sha}, expected {EXPECTED_VATEX_SHA256}")
        expected_bank_sha = EXPECTED_COMPACT_BANK_SHA256 if compact else EXPECTED_BANK_SHA256
        if bank_sha != expected_bank_sha:
            raise ValueError(f"Decoder bank SHA mismatch: got {bank_sha}, expected {expected_bank_sha}")

    with np.load(vatex_params_path, allow_pickle=False) as p:
        mu_s = np.asarray(p["mu_spat"], dtype=np.float64)
        W_s = np.asarray(p["W_spat"], dtype=np.float64)
        mu_t = np.asarray(p["mu_temp"], dtype=np.float64)
        W_t = np.asarray(p["W_temp"], dtype=np.float64)

    lam_s = eigvals_from_W(W_s)
    lam_t = eigvals_from_W(W_t)
    w_s, k_lo_s, k_cl_s = hardnb_band_weights(lam_s, cumvar=0.99)
    w_t, k_lo_t, k_cl_t = hardnb_band_weights(lam_t, cumvar=0.99)
    mask_s = w_s > 0.0
    mask_t = w_t > 0.0
    band_idx_s = np.flatnonzero(mask_s).astype(np.int64)
    band_idx_t = np.flatnonzero(mask_t).astype(np.int64)

    if compact:
        # Distributed bank contains only raw DINOv3 L24 intervention differences.
        with np.load(decoder_bank_log_path, allow_pickle=False) as z:
            clip_ids = z["clip_ids"].astype(str).tolist()
            raw_temp = z["temporal_delta"].astype(np.float64)
            raw_spat = z["spatial_delta"].astype(np.float64)
            source_log_sha = str(z["source_log_sha256"].item())
        if verify_expected_hashes and source_log_sha != EXPECTED_BANK_SHA256:
            raise ValueError("Compact bank source-log SHA mismatch")
        if len(clip_ids) != 120 or clip_ids != sorted(set(clip_ids)):
            raise ValueError("Expected 120 unique, sorted source IDs")
        if raw_temp.shape != (120, EMBED_DIM) or raw_spat.shape != raw_temp.shape:
            raise ValueError("Invalid compact reference-bank shape")
    else:
        # Parse unique DECODER_RESULT rows deterministically (sorted by clip_id)
        rows_by_id: Dict[str, Dict[str, np.ndarray]] = {}
        with decoder_bank_log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.startswith("DECODER_RESULT "):
                    continue
                rec = json.loads(line[len("DECODER_RESULT "):])
                cid = str(rec["clip_id"])
                if cid in rows_by_id:
                    raise ValueError(f"Duplicate clip_id in decoder_bank.log: {cid}")
                with np.load(io.BytesIO(base64.b64decode(rec["payload"])), allow_pickle=False) as z:
                    rows_by_id[cid] = {
                        "video": np.asarray(z["dino_l24_video"], dtype=np.float64),
                        "frame": np.asarray(z["dino_l24_frame"], dtype=np.float64),
                        "orig": np.asarray(z["dino_l24_orig"], dtype=np.float64),
                    }

        clip_ids = sorted(rows_by_id.keys())
        if len(clip_ids) != 120:
            raise ValueError(f"Expected 120 unique DECODER_RESULT rows, found {len(clip_ids)}")

        raw_temp = np.stack([rows_by_id[c]["video"] - rows_by_id[c]["frame"] for c in clip_ids], axis=0)
        raw_spat = np.stack([rows_by_id[c]["frame"] - rows_by_id[c]["orig"] for c in clip_ids], axis=0)

        source_log_sha = bank_sha

    # Transform by frozen VATEX W_spat (mean cancellation: (a-mu)W - (b-mu)W = (a-b)W)
    white_temp = raw_temp @ W_s
    white_spat = raw_spat @ W_s

    D_temp_band, ids_tb, rej_tb = _normalize_bank(white_temp[:, band_idx_s], clip_ids)
    D_spat_band, ids_sb, rej_sb = _normalize_bank(white_spat[:, band_idx_s], clip_ids)
    D_temp_full, ids_tf, rej_tf = _normalize_bank(white_temp, clip_ids)

    if ids_tb != clip_ids or ids_sb != clip_ids or ids_tf != clip_ids:
        raise ValueError(
            f"Unexpected rejected directions: temp_band={len(rej_tb)}, spat_band={len(rej_sb)}, temp_full={len(rej_tf)}"
        )

    meta = {
        "name": "TideNB",
        "version": VERSION,
        "attribution": {
            "normal_bundle_branch": "HardNB_0.99 (Kiet Nguyen, simple_nb.py)",
            "decoder_intervention_bank": "TIDE counterfactual Wan2.1 VAE bank (phase12_counterfactual_stall/decoder_bank.log)",
            "whitening_reference": "STALL official VATEX DINOv3 L24 parameters (stall_params_vatex_dino_v3.npz)",
        },
        "backbone": "facebook/dinov3-vitl16-pretrain-lvd1689m layer-24 normalized CLS",
        "score_direction": "higher = more fake",
        "epsilon": EPS,
        "diff_norm_floor": DIFF_NORM_FLOOR,
        "bank_norm_floor": BANK_NORM_FLOOR,
        "vatex_params_sha256": vatex_sha,
        "decoder_bank_sha256": source_log_sha,
        "spatial_band_inclusive_zero_based": [int(band_idx_s[0]), int(band_idx_s[-1])],
        "spatial_band_dim": int(len(band_idx_s)),
        "temporal_band_inclusive_zero_based": [int(band_idx_t[0]), int(band_idx_t[-1])],
        "temporal_band_dim": int(len(band_idx_t)),
        "n_bank_sources": int(len(clip_ids)),
        "rejected": {
            "temporal_band": rej_tb,
            "spatial_band": rej_sb,
            "temporal_full": rej_tf,
        },
        "bank_sort": "lexicographical by clip_id",
        "dtype": "float64",
    }

    if compact:
        meta["compact_bank_sha256"] = bank_sha

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz_path,
        mu_spat=mu_s,
        W_spat=W_s,
        mu_temp=mu_t,
        W_temp=W_t,
        band_idx_spat=band_idx_s,
        band_idx_temp=band_idx_t,
        w_spat_band=w_s[band_idx_s],
        w_temp_band=w_t[band_idx_t],
        D_temporal_band=D_temp_band,
        D_spatial_band=D_spat_band,
        D_temporal_full=D_temp_full,
        bank_clip_ids=np.asarray(clip_ids),
        meta_json=np.asarray(json.dumps(meta, indent=2)),
    )
    meta["export_params_path"] = str(out_npz_path)
    meta["export_params_bytes"] = int(out_npz_path.stat().st_size)
    meta["export_params_sha256"] = sha256_file(out_npz_path)
    return meta


# ---- Standalone NumPy scorer ----

class TideNB:
    """Training-free TideNB scorer loaded purely from tide_nb_params.npz."""

    def __init__(self, params_path: Path | str, eps: float = EPS):
        self.params_path = Path(params_path)
        self.eps = float(eps)
        with np.load(self.params_path, allow_pickle=False) as z:
            self.mu_s = np.asarray(z["mu_spat"], dtype=np.float64)
            self.W_s = np.asarray(z["W_spat"], dtype=np.float64)
            self.mu_t = np.asarray(z["mu_temp"], dtype=np.float64)
            self.W_t = np.asarray(z["W_temp"], dtype=np.float64)
            self.band_idx_s = np.asarray(z["band_idx_spat"], dtype=np.int64)
            self.band_idx_t = np.asarray(z["band_idx_temp"], dtype=np.int64)
            self.D_temp_band = np.asarray(z["D_temporal_band"], dtype=np.float64)
            self.D_spat_band = np.asarray(z["D_spatial_band"], dtype=np.float64)
            self.D_temp_full = np.asarray(z["D_temporal_full"], dtype=np.float64)
            self.bank_clip_ids = [str(x) for x in z["bank_clip_ids"].tolist()]
            self.meta = json.loads(str(z["meta_json"].item()))

        self.k_s = int(len(self.band_idx_s))
        self.k_t = int(len(self.band_idx_t))
        self.d_full = int(self.W_s.shape[1])

    def spatial_operator(self, bank: Optional[np.ndarray] = None, alpha: float = 0.5) -> np.ndarray:
        """Explicit trace-1 spatial quadratic operator M = (1-alpha)*I/k + alpha*(D^T D)/N."""
        D = self.D_temp_band if bank is None else np.asarray(bank, dtype=np.float64)
        k = D.shape[1]
        P_H = np.eye(k, dtype=np.float64) / k
        P_T = (D.T @ D) / float(len(D))
        return (1.0 - alpha) * P_H + alpha * P_T

    def _validate_clip(self, x: np.ndarray) -> Tuple[bool, str]:
        if x.ndim != 2:
            return False, f"expected 2D (T, {EMBED_DIM}), got shape {x.shape}"
        if x.shape[1] != EMBED_DIM:
            return False, f"expected feature dim {EMBED_DIM}, got {x.shape[1]}"
        if x.shape[0] < 2:
            return False, f"expected T >= 2 frames, got T={x.shape[0]}"
        if not np.isfinite(x).all():
            return False, "nonfinite values in clip embedding"
        return True, "ok"

    def score_batch(
        self,
        X: np.ndarray,
        chunk: int = 256,
        alpha: float = 0.5,
        custom_bank: Optional[np.ndarray] = None,
        include_controls: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Score a batch X of shape [N, T, 1024] with chunking and explicit invalid tracking.

        Note: alpha=0.0 is provided solely to verify exact reference parity with HardNB_0.99.
        The frozen TideNB estimator uses alpha=0.5 (equal trace-1 weighting).
        """
        X_arr = np.asarray(X)
        if X_arr.ndim != 3 or X_arr.shape[2] != EMBED_DIM:
            raise ValueError(f"Expected X shape [N, T, {EMBED_DIM}], got {X_arr.shape}")
        if X_arr.shape[1] < 2:
            raise ValueError(f"Expected T >= 2 frames, got T={X_arr.shape[1]}")

        N = X_arr.shape[0]
        nan_vec = lambda: np.full(N, np.nan, dtype=np.float64)
        out: Dict[str, np.ndarray] = {
            "is_valid": np.zeros(N, dtype=bool),
            "n_valid_steps": np.zeros(N, dtype=np.int64),
            "all_zero_motion": np.zeros(N, dtype=bool),
            "mean_step_norm": nan_vec(),
            "H": nan_vec(),
            "T": nan_vec(),
            "Q": nan_vec(),
            "spat_H": nan_vec(),
            "spat_T": nan_vec(),
            "spat_Q": nan_vec(),
            "temp_log": nan_vec(),
            "alignment_TH": nan_vec(),
            "HardNB_0.99": nan_vec(),
            "TideNB": nan_vec(),
        }
        if include_controls:
            out.update({
                "H_full": nan_vec(),
                "T_full": nan_vec(),
                "Q_full": nan_vec(),
                "spat_H_full": nan_vec(),
                "spat_T_full": nan_vec(),
                "spat_Q_full": nan_vec(),
                "TideNB_fullspace": nan_vec(),
                "T_spatctrl": nan_vec(),
                "Q_spatctrl": nan_vec(),
                "spat_T_spatctrl": nan_vec(),
                "spat_Q_spatctrl": nan_vec(),
                "TideNB_spatctrl": nan_vec(),
            })

        D_use = self.D_temp_band if custom_bank is None else np.asarray(custom_bank, dtype=np.float64)
        if D_use.ndim != 2 or D_use.shape[1] != self.k_s:
            raise ValueError(f"custom_bank must have shape [M, {self.k_s}], got {D_use.shape}")
        if not np.isfinite(D_use).all():
            raise ValueError("custom_bank contains nonfinite entries")

        W_s_band = self.W_s[:, self.band_idx_s]
        W_t_band = self.W_t[:, self.band_idx_t]
        eps = self.eps

        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            E = np.asarray(X_arr[start:end], dtype=np.float64)
            valid = np.isfinite(E).all(axis=(1, 2))
            out["is_valid"][start:end] = valid
            if not np.any(valid):
                continue

            Ev = E[valid]
            idx = np.flatnonzero(valid) + start

            # Spatial mean embedding -> exact VATEX spatial whitening
            xbar = Ev.mean(axis=1)  # [B, 1024]
            ybar_full = (xbar - self.mu_s) @ self.W_s  # [B, 1024]
            v = ybar_full[:, self.band_idx_s]  # [B, k_s]

            H = np.mean(v ** 2, axis=1)
            T = np.mean((v @ D_use.T) ** 2, axis=1)
            Q = (1.0 - alpha) * H + alpha * T

            # Exact original HardNB_0.99 temporal branch
            de = Ev[:, 1:, :] - Ev[:, :-1, :]  # [B, T-1, 1024]
            dn = np.linalg.norm(de, axis=-1)   # [B, T-1]
            zm = dn <= DIFF_NORM_FLOOR
            n_val_steps = (~zm).sum(axis=1)
            all_zm = n_val_steps == 0
            de_norm = de / np.where(zm, 1.0, dn)[..., None]
            Zt_band = (de_norm - self.mu_t) @ W_t_band  # [B, T-1, k_t]
            et_steps = np.mean(Zt_band ** 2, axis=-1)   # [B, T-1]
            et_max = np.where(zm, -np.inf, et_steps).max(axis=1)
            lt = np.where(np.isfinite(et_max), np.log(np.maximum(et_max, eps)), 0.0)

            spat_H = np.log(H + eps)
            spat_T = np.log(T + eps)
            spat_Q = np.log(Q + eps)
            align = np.where(H > 1e-12, T / np.where(H > 1e-12, H, 1.0), np.nan)

            out["n_valid_steps"][idx] = n_val_steps
            out["all_zero_motion"][idx] = all_zm
            out["mean_step_norm"][idx] = np.mean(dn, axis=1)
            out["H"][idx] = H
            out["T"][idx] = T
            out["Q"][idx] = Q
            out["spat_H"][idx] = spat_H
            out["spat_T"][idx] = spat_T
            out["spat_Q"][idx] = spat_Q
            out["temp_log"][idx] = lt
            out["alignment_TH"][idx] = align
            out["HardNB_0.99"][idx] = 0.5 * spat_H + 0.5 * lt
            out["TideNB"][idx] = 0.5 * spat_Q + 0.5 * lt

            if include_controls:
                H_full = np.mean(ybar_full ** 2, axis=1)
                T_full = np.mean((ybar_full @ self.D_temp_full.T) ** 2, axis=1)
                Q_full = 0.5 * H_full + 0.5 * T_full
                out["H_full"][idx] = H_full
                out["T_full"][idx] = T_full
                out["Q_full"][idx] = Q_full
                out["spat_H_full"][idx] = np.log(H_full + eps)
                out["spat_T_full"][idx] = np.log(T_full + eps)
                out["spat_Q_full"][idx] = np.log(Q_full + eps)
                out["TideNB_fullspace"][idx] = 0.5 * np.log(Q_full + eps) + 0.5 * lt

                T_sc = np.mean((v @ self.D_spat_band.T) ** 2, axis=1)
                Q_sc = 0.5 * H + 0.5 * T_sc
                out["T_spatctrl"][idx] = T_sc
                out["Q_spatctrl"][idx] = Q_sc
                out["spat_T_spatctrl"][idx] = np.log(T_sc + eps)
                out["spat_Q_spatctrl"][idx] = np.log(Q_sc + eps)
                out["TideNB_spatctrl"][idx] = 0.5 * np.log(Q_sc + eps) + 0.5 * lt

        return out

    def score_clip(
        self,
        x: np.ndarray,
        alpha: float = 0.5,
        include_controls: bool = True,
    ) -> Dict[str, Any]:
        """Score a single clip embedding x of shape [T, 1024]."""
        arr = np.asarray(x)
        ok, reason = self._validate_clip(arr)
        if not ok:
            res: Dict[str, Any] = {
                "is_valid": False,
                "reason": reason,
                "n_valid_steps": 0,
                "all_zero_motion": False,
                "H": np.nan,
                "T": np.nan,
                "Q": np.nan,
                "spat_H": np.nan,
                "spat_T": np.nan,
                "spat_Q": np.nan,
                "temp_log": np.nan,
                "alignment_TH": np.nan,
                "HardNB_0.99": np.nan,
                "TideNB": np.nan,
            }
            return res
        b = self.score_batch(arr[None, :, :], chunk=1, alpha=alpha, include_controls=include_controls)
        out: Dict[str, Any] = {"reason": "ok"}
        for k, v in b.items():
            val = v[0]
            out[k] = bool(val) if isinstance(val, (bool, np.bool_)) else (int(val) if np.issubdtype(v.dtype, np.integer) else float(val))
        return out

    def score_with_bank(self, X: np.ndarray, bank: np.ndarray, chunk: int = 256) -> np.ndarray:
        """Fast helper for rotated-bank controls: returns TideNB scores only."""
        return self.score_batch(X, chunk=chunk, alpha=0.5, custom_bank=bank, include_controls=False)["TideNB"]


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Build or run standalone TideNB scorer on saved DINOv3 L24 embeddings.")
    ap.add_argument("--build", action="store_true", help="Build TideNB parameters from frozen VATEX and a decoder-delta bank")
    ap.add_argument("--vatex", type=Path, default=HERE.parent / "precomputed/stall_params_vatex_dino_v3.npz")
    ap.add_argument("--bank", type=Path, default=HERE / "decoder_deltas_l24.npz")
    ap.add_argument("--params", type=Path, default=HERE / "tide_nb_params.npz")
    ap.add_argument("--input", type=Path, default=None, help="NPZ containing [N,T,1024] DINOv3 L24 CLS embeddings")
    ap.add_argument("--key", type=str, default="native__d3_l24", help="Array key in --input NPZ")
    ap.add_argument("--limit", type=int, default=5, help="Number of clips to print in CLI example")
    args = ap.parse_args()

    if args.build:
        meta = build_tide_nb_params(args.vatex, args.bank, args.params)
        print(json.dumps(meta, indent=2))
        return

    if args.input is None:
        ap.error("Provide --build or --input <embeddings.npz> --key <array_key>")

    model = TideNB(args.params)
    with np.load(args.input, allow_pickle=False) as z:
        X = z[args.key]
        ids = z["clip_ids"].astype(str) if "clip_ids" in z.files else np.array([str(i) for i in range(len(X))])
    res = model.score_batch(X[: args.limit])
    for i in range(min(args.limit, len(X))):
        print(
            f"{ids[i]} | HardNB={res['HardNB_0.99'][i]:+.5f} | TideNB={res['TideNB'][i]:+.5f} | "
            f"H={res['H'][i]:.4f} T={res['T'][i]:.4f} T/H={res['alignment_TH'][i]:.4f} lt={res['temp_log'][i]:+.4f}"
        )


if __name__ == "__main__":
    _cli()
