"""Check that our TideNB scores match the official TideNB code of branch codex/tidenb.

Our scores (figdata/scores.npz) are computed from cached features stored in float32 (s01_features.py),
the official code scores the raw embeddings directly. We compare them on three benchmarks
(ComGenVID, the first GenVideo file, DeepAction) and print the largest absolute difference.

Run:  python -X utf8 scripts/s09_parity.py   (log: cache/s09.log)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, KR, TIDE_DIR, _npz_groups  # noqa: E402

sys.path.insert(0, str(TIDE_DIR))
from tide_nb import TideNB  # noqa: E402  (official implementation, branch codex/tidenb, commit 6b778cd5)

ROOT = Path(__file__).resolve().parent.parent
scores = np.load(ROOT / "figdata" / "scores.npz", allow_pickle=False)
model = TideNB(TIDE_DIR / "tide_nb_params.npz")


def selected_groups():
    z = np.load(DATA / "stall_pnb_research" / "cache_local" / "cgv_2s.npz")
    src = z["src"].astype(str)
    for s in ("MSVD", "Sora", "VEO3"):
        m = src == s
        yield "CGV", "2s", s, z["X"][m]
    first_gv = sorted((KR / "genvideo").glob("*.npz"))[0]
    win = "1s" if first_gv.stem.endswith("_1s") else "2s"
    for bench, w, s, _real, X, _stems in _npz_groups(first_gv, "GV", win):
        yield bench, w, s, X
    for bench, w, s, _real, X, _stems in _npz_groups(KR / "k6" / "k6_emb_DEEPACTION_2s.npz", "DA", "2s"):
        yield bench, w, s, X


t0 = time.time()
worst = {"TideNB": 0.0, "HardNB": 0.0}
n_clips = 0
for bench, win, src, X in selected_groups():
    X = np.asarray(X, np.float64)
    off = model.score_batch(X, alpha=0.5, include_controls=False)
    off_h = model.score_batch(X, alpha=0.0, include_controls=False)
    ours_t = scores[f"{bench}|{win}|{src}|TideNB"]
    ours_h = scores[f"{bench}|{win}|{src}|HardNB"]
    d_t = float(np.nanmax(np.abs(off["TideNB"] - ours_t)))
    d_h = float(np.nanmax(np.abs(off_h["TideNB"] - ours_h)))
    worst["TideNB"] = max(worst["TideNB"], d_t)
    worst["HardNB"] = max(worst["HardNB"], d_h)
    n_clips += len(X)
    print(f"{bench:4s} {win} {src:28s} n={len(X):5d}  max|official TideNB - ours| = {d_t:.2e}"
          f"   max|official alpha=0 - our HardNB| = {d_h:.2e}")

print(f"\n{n_clips} clips: largest difference TideNB {worst['TideNB']:.2e}, HardNB {worst['HardNB']:.2e}"
      f"  ({time.time() - t0:.0f} s)")
