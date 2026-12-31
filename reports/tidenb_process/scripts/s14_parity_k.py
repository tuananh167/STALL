"""Check that the standalone package tidenb_k/ gives the TideNB-K scores used in the report.

The report's scores (figdata/scores.npz, written by s02_eval.py) mix float32 cached features
(s01_features.py) with the float64 energies of s12_inherit.py; the package scores the raw
embeddings directly. We compare them on the clips that s09_parity.py uses (ComGenVID, the first
GenVideo file, DeepAction) and print the largest absolute difference. The package's HardNB and
TideNB outputs are compared too, and its spatial bank with TideNB's D_temporal_full.

Run:  python -X utf8 scripts/s14_parity_k.py   (log: cache/s14.log)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FIGDATA, KR, TIDE_DIR, TIDENB_K_DIR, _npz_groups  # noqa: E402

sys.path.insert(0, str(TIDENB_K_DIR))
from tide_nb_k import TideNBK  # noqa: E402  (package of this branch)

scores = np.load(FIGDATA / "scores.npz", allow_pickle=False)
model = TideNBK()
with np.load(TIDE_DIR / "tide_nb_params.npz", allow_pickle=False) as z:
    gap = float(np.abs(model.D - z["D_temporal_full"]).max())
print(f"spatial bank unit(delta W_spat) vs TideNB D_temporal_full: max |diff| = {gap:.2e}")
print(f"bank shapes: spatial {model.D.shape}, temporal {model.E.shape}\n")


def selected_groups():
    z = np.load(DATA / "stall_pnb_research" / "cache_local" / "cgv_2s.npz")
    src = z["src"].astype(str)
    for s in ("MSVD", "Sora", "VEO3"):
        yield "CGV", "2s", s, z["X"][src == s]
    first_gv = sorted((KR / "genvideo").glob("*.npz"))[0]
    win = "1s" if first_gv.stem.endswith("_1s") else "2s"
    for bench, w, s, _real, X, _stems in _npz_groups(first_gv, "GV", win):
        yield bench, w, s, X
    for bench, w, s, _real, X, _stems in _npz_groups(KR / "k6" / "k6_emb_DEEPACTION_2s.npz", "DA", "2s"):
        yield bench, w, s, X


t0 = time.time()
worst = {m: 0.0 for m in ("TideNB-K", "TideNB", "HardNB")}
n_clips = 0
for bench, win, src, X in selected_groups():
    res = model.score_batch(np.asarray(X, np.float64))
    assert res["is_valid"].all()
    line = f"{bench:4s} {win} {src:28s} n={len(X):5d}"
    for m in worst:
        d = float(np.max(np.abs(res[m] - scores[f"{bench}|{win}|{src}|{m}"])))
        worst[m] = max(worst[m], d)
        line += f"   {m} {d:.2e}"
    print(line, flush=True)
    n_clips += len(X)

print(f"\n{n_clips} clips: largest |package - report| TideNB-K {worst['TideNB-K']:.2e}, "
      f"TideNB {worst['TideNB']:.2e}, HardNB {worst['HardNB']:.2e}  ({time.time() - t0:.0f} s)")
