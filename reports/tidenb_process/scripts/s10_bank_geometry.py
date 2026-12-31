"""Geometry of the TIDE bank in the two branches (numbers quoted in section 2.3 of the report).

For the spatial bank D (TideNB, 120 x 120) and the temporal bank E (idea 1, 120 x 73):
  - the operator B = D^T D / M has trace 1; report its largest eigenvalue and how many
    eigen-directions hold half of the trace;
  - mean |cos| between two different bank directions;
  - share of the whitened TIDE difference energy that falls inside the HardNB band,
    against the share of axes the band covers.

Run:  python -X utf8 scripts/s10_bank_geometry.py   (log: cache/s10.log)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import BAND_S, BAND_T, D_TB, DELTA_T, E_TB, W_S, W_T  # noqa: E402


def operator_stats(D: np.ndarray) -> tuple[float, float, int]:
    B = D.T @ D / len(D)
    lam = np.sort(np.linalg.eigvalsh(B))[::-1]
    k_half = int(np.searchsorted(np.cumsum(lam), 0.5 * lam.sum()) + 1)
    return float(np.trace(B)), float(lam[0]), k_half


def mean_abs_cos(D: np.ndarray) -> float:
    C = np.abs(D @ D.T)
    off = ~np.eye(len(D), dtype=bool)
    return float(C[off].mean())


def band_share(delta: np.ndarray, W: np.ndarray, band: np.ndarray) -> tuple[float, float, float]:
    Y2 = (delta @ W) ** 2
    per_clip = (Y2[:, band].sum(1) / Y2.sum(1)).mean()      # mean over the 120 differences
    pooled = Y2[:, band].sum() / Y2.sum()                   # all differences pooled
    return float(per_clip), float(pooled), len(band) / W.shape[1]


for name, D, W, band in (("spatial", D_TB, W_S, BAND_S), ("temporal", E_TB, W_T, BAND_T)):
    tr, top, k_half = operator_stats(D)
    per_clip, pooled, axes = band_share(DELTA_T, W, band)
    print(f"{name:8s} bank {D.shape[0]} x {D.shape[1]}: trace {tr:.3f}, top eigenvalue {top:.3f}, "
          f"{k_half} of {D.shape[1]} eigen-directions hold half the trace, mean |cos| {mean_abs_cos(D):.3f}")
    print(f"{'':8s} TIDE difference energy inside the band: {100 * per_clip:.1f}% (mean per difference), "
          f"{100 * pooled:.1f}% (pooled); the band is {100 * axes:.1f}% of the axes")
