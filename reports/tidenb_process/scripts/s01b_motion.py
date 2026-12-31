"""Step 1b: simple per-clip motion descriptors in DINOv3 space (used to describe failure cases).

  step     mean_t ||x_{t+1} - x_t||                 how much the content changes every 1/8 s
  accel    mean_t ||x_{t+2} - 2 x_{t+1} + x_t||       second-order change (jerkiness)
  smooth   accel / step                             < 1: smooth, steady motion; ~ sqrt(2) or more: jittery
  coher    mean_t cos(dx_t, dx_{t+1})               direction consistency of consecutive steps
  drift    ||x_T - x_1||                            total change over the window
  static   fraction of steps with ||dx|| <= 1e-6     repeated (frozen) frames
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, DIFF_FLOOR, compression_groups, groups  # noqa: E402


def motion(X: np.ndarray, chunk: int = 256) -> dict:
    out = {k: [] for k in ("step", "accel", "smooth", "coher", "drift", "static")}
    for i in range(0, len(X), chunk):
        E = np.asarray(X[i:i + chunk], np.float64)
        d1 = E[:, 1:] - E[:, :-1]
        d2 = d1[:, 1:] - d1[:, :-1]
        n1 = np.linalg.norm(d1, axis=-1)
        n2 = np.linalg.norm(d2, axis=-1)
        u = d1 / np.maximum(n1, DIFF_FLOOR)[..., None]
        cos = (u[:, 1:] * u[:, :-1]).sum(-1)
        step = n1.mean(1)
        out["step"].append(step)
        out["accel"].append(n2.mean(1))
        out["smooth"].append(n2.mean(1) / np.maximum(step, 1e-9))
        out["coher"].append(cos.mean(1))
        out["drift"].append(np.linalg.norm(E[:, -1] - E[:, 0], axis=-1))
        out["static"].append((n1 <= DIFF_FLOOR).mean(1))
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


def main():
    res = {}
    for gen in (groups(), compression_groups()):
        for bench, win, src, is_real, X, stems in gen:
            M = motion(X)
            for k, v in M.items():
                res[f"{bench}|{win}|{src}|{k}"] = v
            print(bench, win, src, X.shape, {k: round(float(np.median(v)), 3) for k, v in M.items()}, flush=True)
    np.savez_compressed(CACHE / "motion.npz", **res)


if __name__ == "__main__":
    main()
