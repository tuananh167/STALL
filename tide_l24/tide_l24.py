"""Standalone NumPy-only TIDE-L24 (DINOv3 L24-only) scorer.

Computes the standardized log mean-squared projection energy of pooled
DINOv3 ViT-L/16 layer-24 embeddings against 120 frozen genuine-reference
Wan2.1 VAE temporal-vs-framewise shift directions.

- Higher score indicates stronger AI-generated video evidence.
- Requires only NumPy and the bundled `tide_l24_params.npz` archive.
- No Video VAE is needed at inference time.
- Note: This is the single-backbone DINOv3-L24 variant of TIDE-Core
  (full TIDE-Core fuses DINOv3 L18 + CLIP L12 + SigLIP 2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Union

import numpy as np

EMBED_DIM = 1024
LOG_FLOOR = 1e-12
REQUIRED_KEYS = ("subspace", "offset", "energy_mean", "energy_std")
DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent / "tide_l24_params.npz"
EXPECTED_PARAMS_SHA256 = "e8f886a01747ccdd64d4417512e5956f3096da4013d889708910f89eb1acbb10"


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TIDEL24:
    """Standalone NumPy scorer for DINOv3-L24 temporal intervention energy."""

    def __init__(self, params_path: Union[str, Path] = DEFAULT_PARAMS_PATH) -> None:
        self.params_path = Path(params_path)
        with np.load(self.params_path, allow_pickle=False) as z:
            missing = [k for k in REQUIRED_KEYS if k not in z.files]
            if missing:
                raise KeyError(f"{self.params_path}: missing keys {missing}")
            self.subspace = np.asarray(z["subspace"], dtype=np.float64)
            self.offset = np.asarray(z["offset"], dtype=np.float64)
            self.energy_mean = float(z["energy_mean"])
            self.energy_std = float(z["energy_std"])

        if self.subspace.ndim != 2 or self.subspace.shape[0] != EMBED_DIM:
            raise ValueError(f"Invalid subspace shape: {self.subspace.shape}")
        if self.offset.shape != (self.subspace.shape[1],):
            raise ValueError(f"Invalid offset shape: {self.offset.shape}")
        if not (
            np.isfinite(self.subspace).all()
            and np.isfinite(self.offset).all()
            and np.isfinite(self.energy_mean)
            and np.isfinite(self.energy_std)
            and self.energy_std > 0.0
        ):
            raise ValueError(
                f"Invalid parameter values: mean={self.energy_mean}, std={self.energy_std}"
            )

    def score_pooled(self, x: np.ndarray) -> np.ndarray:
        """Score pooled [N, 1024] DINOv3-L24 embeddings."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != EMBED_DIM:
            raise ValueError(f"Expected [N, {EMBED_DIM}], got shape {arr.shape}")
        if arr.shape[0] == 0:
            raise ValueError("Expected non-empty batch (N >= 1)")
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite values in input embeddings")
        proj = arr @ self.subspace - self.offset
        raw_energy = np.mean(proj ** 2, axis=1)
        log_e = np.log(np.maximum(raw_energy, LOG_FLOOR))
        return (log_e - self.energy_mean) / self.energy_std

    def score_frames(self, x_frames: np.ndarray) -> np.ndarray:
        """Score [N, T, 1024] per-frame DINOv3-L24 embeddings via temporal mean pooling."""
        arr = np.asarray(x_frames, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[2] != EMBED_DIM:
            raise ValueError(f"Expected [N, T, {EMBED_DIM}], got shape {arr.shape}")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"Expected non-empty batch and frames, got shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite values in input embeddings")
        return self.score_pooled(arr.mean(axis=1))

    def score_clip(self, x_clip: np.ndarray) -> float:
        """Score a single clip with per-frame embeddings [T, 1024] and return a scalar float."""
        arr = np.asarray(x_clip, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != EMBED_DIM:
            raise ValueError(f"Expected [T, {EMBED_DIM}], got shape {arr.shape}")
        if arr.shape[0] == 0:
            raise ValueError("Expected T >= 1 frames")
        return float(self.score_frames(arr[None, :, :])[0])

    def score(self, x: np.ndarray) -> np.ndarray:
        """Convenience dispatcher for [1024], [N, 1024], or [N, T, 1024] inputs.

        Note: 2D arrays [N, 1024] are treated as N pooled clips.
        Use `score_clip(x)` to score a single unpooled clip of shape [T, 1024].
        """
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            return self.score_pooled(arr[None, :])
        if arr.ndim == 2:
            return self.score_pooled(arr)
        if arr.ndim == 3:
            return self.score_frames(arr)
        raise ValueError(f"Expected 1D [1024], 2D [N, 1024], or 3D [N, T, 1024], got shape {arr.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score DINOv3 L24 embeddings with TIDE-L24.")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_PATH, help="Path to tide_l24_params.npz")
    parser.add_argument("--input", type=Path, required=True, help="Input .npz file containing DINOv3 L24 embeddings")
    parser.add_argument("--key", type=str, required=True, help="Array key inside the input .npz file")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of clips to score")
    parser.add_argument("--out-npy", type=Path, default=None, help="Optional path to save output scores as .npy")
    args = parser.parse_args()

    scorer = TIDEL24(args.params)
    with np.load(args.input, allow_pickle=False) as z:
        if args.key not in z.files:
            raise KeyError(f"Key {args.key!r} not found in {args.input}; available: {z.files}")
        arr = z[args.key]
        if args.limit is not None:
            arr = arr[: args.limit]
    scores = scorer.score(arr)

    summary = {
        "input": str(args.input),
        "key": args.key,
        "input_shape": list(arr.shape),
        "n_scored": int(scores.shape[0]),
        "all_finite": bool(np.isfinite(scores).all()),
        "min": float(scores.min()),
        "median": float(np.median(scores)),
        "mean": float(scores.mean()),
        "max": float(scores.max()),
    }
    if args.out_npy is not None:
        args.out_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_npy, scores)
        summary["out_npy"] = str(args.out_npy)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
