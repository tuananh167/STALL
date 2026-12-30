"""Standalone NumPy-only TideNB18 (DINOv3 ViT-L/16 layer-18) scorer.

Combines HardNB_0.99 normal-bundle energy with 120 frozen Wan2.1 VAE
temporal-vs-framewise shift directions in the DINOv3 L18 feature space.

Two scoring modes (higher score = stronger AI-generated video evidence):
  1. Full per-frame mode (`score_batch` / `score_clip`, input [N, T, 1024] or [T, 1024]):
     - Spatial energy:  H = mean(v^2),  T = mean((v @ D^T)^2),  Q = (1-alpha)*H + alpha*T
     - Temporal energy: lt = max_t log(mean_band(((de/||de|| - mu_t) @ W_t)^2))  (0.0 if frozen)
     - Final score:     0.5 * log(Q + 1e-8) + 0.5 * lt
     - Fitted on 500 genuine GenBuster 16-frame clips (8,000 frames).
  2. Spatial-only K400 mode (`score_pooled`, input [N, 1024]):
     - Uses 877 genuine Kinetics-400 clips (disjoint from all evaluation benchmarks).
     - Final score:     log((1-alpha)*H + alpha*T + 1e-8)

Requires only NumPy and `tide_nb18_params.npz`. No fake labels, no inference-time VAE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Union

import numpy as np

VERSION = "1.0.0"
EMBED_DIM = 1024
EPS = 1e-8
DIFF_NORM_FLOOR = 1e-6
DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent / "tide_nb18_params.npz"

REQUIRED_KEYS = (
    "mu_spat",
    "W_spat_band",
    "band_idx_spat",
    "D_temp_band",
    "mu_temp",
    "W_temp_band",
    "band_idx_temp",
    "mu_spat_k400",
    "W_spat_k400_band",
    "band_idx_spat_k400",
    "D_temp_k400_band",
)


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TideNB18:
    """Standalone NumPy-only TideNB18 scorer loaded from `tide_nb18_params.npz`."""

    def __init__(self, params_path: Union[str, Path] = DEFAULT_PARAMS_PATH, eps: float = EPS) -> None:
        self.params_path = Path(params_path)
        self.eps = float(eps)
        with np.load(self.params_path, allow_pickle=False) as z:
            missing = [k for k in REQUIRED_KEYS if k not in z.files]
            if missing:
                raise KeyError(f"{self.params_path}: missing keys {missing}")
            self.mu_s = np.asarray(z["mu_spat"], dtype=np.float64)
            self.W_s_band = np.asarray(z["W_spat_band"], dtype=np.float64)
            self.D_band = np.asarray(z["D_temp_band"], dtype=np.float64)
            self.mu_t = np.asarray(z["mu_temp"], dtype=np.float64)
            self.W_t_band = np.asarray(z["W_temp_band"], dtype=np.float64)

            self.mu_k400 = np.asarray(z["mu_spat_k400"], dtype=np.float64)
            self.W_k400_band = np.asarray(z["W_spat_k400_band"], dtype=np.float64)
            self.D_k400_band = np.asarray(z["D_temp_k400_band"], dtype=np.float64)
            self.meta = json.loads(str(z["meta_json"].item())) if "meta_json" in z.files else {}

    def score_batch(
        self,
        X: np.ndarray,
        chunk: int = 256,
        alpha: float = 0.5,
    ) -> Dict[str, np.ndarray]:
        """Score per-frame L18 embeddings [N, T, 1024] with full Spatial + Temporal TideNB18."""
        X_arr = np.asarray(X)
        if X_arr.ndim != 3 or X_arr.shape[2] != EMBED_DIM:
            raise ValueError(f"Expected X shape [N, T, {EMBED_DIM}], got {X_arr.shape}")
        if X_arr.shape[0] == 0 or X_arr.shape[1] < 2:
            raise ValueError(f"Expected N >= 1 and T >= 2 frames, got shape {X_arr.shape}")

        N = X_arr.shape[0]
        nan_vec = lambda: np.full(N, np.nan, dtype=np.float64)
        out: Dict[str, np.ndarray] = {
            "is_valid": np.zeros(N, dtype=bool),
            "all_zero_motion": np.zeros(N, dtype=bool),
            "H": nan_vec(),
            "T": nan_vec(),
            "Q": nan_vec(),
            "temp_log": nan_vec(),
            "HardNB18": nan_vec(),
            "TideNB18": nan_vec(),
        }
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

            # Spatial branch: clip mean -> whitened HardNB band
            xbar = Ev.mean(axis=1)
            v = (xbar - self.mu_s) @ self.W_s_band
            H = np.mean(v ** 2, axis=1)
            T_en = np.mean((v @ self.D_band.T) ** 2, axis=1)
            Q = (1.0 - alpha) * H + alpha * T_en

            # Temporal branch: max over valid normalized adjacent steps
            de = Ev[:, 1:, :] - Ev[:, :-1, :]
            dn = np.linalg.norm(de, axis=-1)
            zm = dn <= DIFF_NORM_FLOOR
            safe_dn = np.where(zm, 1.0, dn)
            Z = (de / safe_dn[..., None] - self.mu_t) @ self.W_t_band
            et_step = np.mean(Z ** 2, axis=-1)
            et_step = np.where(zm, -np.inf, et_step)
            et_max = np.max(et_step, axis=1)
            all_zero = ~np.isfinite(et_max)
            lt = np.where(all_zero, 0.0, np.log(np.maximum(et_max, eps)))

            out["all_zero_motion"][idx] = all_zero
            out["H"][idx] = H
            out["T"][idx] = T_en
            out["Q"][idx] = Q
            out["temp_log"][idx] = lt
            out["HardNB18"][idx] = 0.5 * np.log(H + eps) + 0.5 * lt
            out["TideNB18"][idx] = 0.5 * np.log(Q + eps) + 0.5 * lt
        return out

    def score_clip(self, X_clip: np.ndarray, alpha: float = 0.5) -> float:
        """Score a single clip [T, 1024] with full Spatial + Temporal TideNB18."""
        arr = np.asarray(X_clip)
        if arr.ndim != 2 or arr.shape[1] != EMBED_DIM or arr.shape[0] < 2:
            raise ValueError(f"Expected [T, {EMBED_DIM}] with T >= 2, got shape {arr.shape}")
        res = self.score_batch(arr[None, :, :], alpha=alpha)
        if not res["is_valid"][0]:
            raise ValueError("Clip contains non-finite values")
        return float(res["TideNB18"][0])

    def score_pooled(self, X_pooled: np.ndarray, alpha: float = 0.5) -> Dict[str, np.ndarray]:
        """Score clip-pooled L18 embeddings [N, 1024] using the K400 spatial branch."""
        arr = np.asarray(X_pooled, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != EMBED_DIM or arr.shape[0] == 0:
            raise ValueError(f"Expected [N, {EMBED_DIM}] with N >= 1, got shape {arr.shape}")
        valid = np.isfinite(arr).all(axis=1)
        N = arr.shape[0]
        nan_vec = lambda: np.full(N, np.nan, dtype=np.float64)
        out: Dict[str, np.ndarray] = {
            "is_valid": valid,
            "H": nan_vec(),
            "T": nan_vec(),
            "Q": nan_vec(),
            "HardNB18_spat": nan_vec(),
            "TideNB18_spat": nan_vec(),
        }
        if np.any(valid):
            v = (arr[valid] - self.mu_k400) @ self.W_k400_band
            H = np.mean(v ** 2, axis=1)
            T_en = np.mean((v @ self.D_k400_band.T) ** 2, axis=1)
            Q = (1.0 - alpha) * H + alpha * T_en
            out["H"][valid] = H
            out["T"][valid] = T_en
            out["Q"][valid] = Q
            out["HardNB18_spat"][valid] = np.log(H + self.eps)
            out["TideNB18_spat"][valid] = np.log(Q + self.eps)
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score DINOv3 L18 embeddings with TideNB18.")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_PATH, help="Path to tide_nb18_params.npz")
    parser.add_argument("--input", type=Path, required=True, help="Input .npz file")
    parser.add_argument("--key", type=str, required=True, help="Array key in input .npz")
    parser.add_argument("--mode", choices=("auto", "frames", "pooled"), default="auto")
    parser.add_argument("--limit", type=int, default=None, help="Optional max clips to score")
    parser.add_argument("--out-npy", type=Path, default=None, help="Optional .npy output path")
    args = parser.parse_args()

    model = TideNB18(args.params)
    with np.load(args.input, allow_pickle=False) as z:
        if args.key not in z.files:
            raise KeyError(f"Key {args.key!r} not in {args.input}; available: {z.files}")
        arr = z[args.key]
        if args.limit is not None:
            arr = arr[: args.limit]

    mode = args.mode
    if mode == "auto":
        mode = "frames" if arr.ndim == 3 else "pooled"

    if mode == "frames":
        res = model.score_batch(arr)
        scores = res["TideNB18"]
    else:
        res = model.score_pooled(arr)
        scores = res["TideNB18_spat"]

    valid = res["is_valid"]
    fin = scores[valid]
    summary = {
        "mode": mode,
        "input": str(args.input),
        "key": args.key,
        "input_shape": list(arr.shape),
        "n_total": int(len(scores)),
        "n_valid": int(valid.sum()),
        "min": float(fin.min()) if len(fin) else None,
        "median": float(np.median(fin)) if len(fin) else None,
        "mean": float(fin.mean()) if len(fin) else None,
        "max": float(fin.max()) if len(fin) else None,
    }
    if args.out_npy is not None:
        args.out_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_npy, scores)
        summary["out_npy"] = str(args.out_npy)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
