"""
Pack the local REAL reference embeddings (MSVD from ComGenVID, DiDeMo + Panda70M from VideoFeedback, 2 s)
into one float16 npz to upload as a Kaggle dataset, so Gate-2 (real-vs-real) on Kaggle can compare
new real sources against the same references used locally.

    python stall_pnb_research/scripts/export_reference_reals.py --out ref_reals_2s.npz
On Kaggle:
    python run_simple_nb_eval.py --npz REF=/kaggle/input/<ref>/ref_reals_2s.npz --pt-root KONVID=/kaggle/working/emb_konvid ...
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from run_simple_nb_eval import REPO, load_dir  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

cgv = np.load(REPO / "stall_pnb_research" / "cache_local" / "cgv_2s.npz")
parts = [("MSVD", cgv["X"][cgv["src"] == "MSVD"])]
for s in ["DiDeMo", "Panda70M"]:
    parts.append((s, load_dir(REPO / "embeddings_2s" / "real" / s)))
X = np.concatenate([p[1] for p in parts]).astype(np.float16)
src = np.concatenate([[p[0]] * len(p[1]) for p in parts])
np.savez_compressed(a.out, X=X, src=src, is_real=np.ones(len(src), bool))
print(a.out, X.shape, {p[0]: len(p[1]) for p in parts})
