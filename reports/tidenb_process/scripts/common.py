"""Shared paths, data loaders and metrics for the TideNB process report.

All scores follow one convention: higher = more likely generated.
Only numpy is needed. VideoFeedback .pt tensors are read without torch.
"""
from __future__ import annotations

import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # reports/tidenb_process
REPO = ROOT.parents[1]                  # STALL repository root
CACHE = ROOT / "cache"
FIGDATA = ROOT / "figdata"
PARAMS = REPO / "precomputed" / "stall_params_vatex_dino_v3.npz"
# Embeddings are not in git: set STALL_DATA_ROOT to the working copy that holds embeddings_2s/,
# embeddings_1s/ and stall_pnb_research/{kaggle_results,cache_local}/ (default: this repository).
DATA = Path(os.environ.get("STALL_DATA_ROOT", REPO))
KR = DATA / "stall_pnb_research" / "kaggle_results"
# TideNB files from branch codex/tidenb (commit 6b778cd5); they are in this branch under tidenb/.
TIDE_DIR = Path(os.environ.get("TIDENB_DIR", REPO / "tidenb"))
# TideNB-K package of this branch (tidenb_k/).
TIDENB_K_DIR = Path(os.environ.get("TIDENB_K_DIR", REPO / "tidenb_k"))
# TIDE-L24 files from branch TideCoreDinoL24 (commit 2c3d2a3a); get them with
#   git archive 2c3d2a3a tide_l24 | tar -x      (run in the repository root)
TIDEL24_DIR = Path(os.environ.get("TIDEL24_DIR", REPO / "tide_l24"))

EPS = 1e-8
DIFF_FLOOR = 1e-6

# benchmark -> display name, and the order used in every table
BENCH = {
    "VF": "VideoFeedback", "GV": "GenVideo", "CGV": "ComGenVID",
    "AEGIS": "AEGIS", "GBPP": "GenBuster-Bench++", "GBMINI": "GenBuster-200K", "DA": "DeepAction",
}
STALL_BENCH = ("VF", "GV", "CGV")
HELDOUT_BENCH = ("AEGIS", "GBPP", "GBMINI", "DA")


# ----------------------------------------------------------------------------- loading

def load_pt(path: str) -> np.ndarray:
    """Plain float32 tensor written by torch.save (zip layout); read the raw storage."""
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith("data/0")][0]
        return np.frombuffer(z.read(name), dtype=np.float32).reshape(-1, 1024).copy()


def load_pt_dir(d: Path, workers: int = 16):
    files = sorted(f for f in os.listdir(d) if f.endswith(".pt"))
    with ThreadPoolExecutor(workers) as ex:
        arrs = list(ex.map(lambda f: load_pt(str(d / f)), files))
    T = min(a.shape[0] for a in arrs)
    return np.stack([a[:T] for a in arrs]), np.array([f[:-3] for f in files])


def groups():
    """Yield (bench, window, source, is_real, X[N,T,1024], stems) for the 35 generators and their reals.

    bench + window define the real pool: each generator is compared with the reals of the same
    benchmark and the same window length, as in the HardNB paper.
    """
    # VideoFeedback (embeddings in the repository, .pt per clip)
    for win, root in (("2s", DATA / "embeddings_2s"), ("1s", DATA / "embeddings_1s")):
        for top in ("real", "annotated"):
            for src in sorted(p for p in (root / top).iterdir() if p.is_dir()):
                X, stems = load_pt_dir(src)
                yield "VF", win, src.name, top == "real", X, stems
    # ComGenVID
    z = np.load(DATA / "stall_pnb_research" / "cache_local" / "cgv_2s.npz")
    src = z["src"].astype(str)
    for s in ("MSVD", "Sora", "VEO3"):
        m = src == s
        yield "CGV", "2s", s, s == "MSVD", z["X"][m], np.array([f"{s}_{i}" for i in np.flatnonzero(m)])
    # GenVideo (per-generator npz)
    for f in sorted((KR / "genvideo").glob("*.npz")):
        win = "1s" if f.stem.endswith("_1s") else "2s"
        yield from _npz_groups(f, "GV", win)
    # held-out benchmarks (K6 run, 2 s, fp32 extraction stored in fp16)
    for name, bench in (("AEGIS", "AEGIS"), ("GBPP", "GBPP"), ("GBMINI", "GBMINI"), ("DEEPACTION", "DA")):
        yield from _npz_groups(KR / "k6" / f"k6_emb_{name}_2s.npz", bench, "2s")


def _npz_groups(path: Path, bench: str, win: str, tag: str = ""):
    z = np.load(path, allow_pickle=False)
    src = z["src"].astype(str)
    real = z["is_real"].astype(bool)
    stems = z["stem"].astype(str) if "stem" in z.files else np.array([str(i) for i in range(len(src))])
    for s in sorted(set(src)):
        m = src == s
        yield bench + tag, win, s, bool(real[m][0]), z["X"][m], stems[m]


def compression_groups():
    """AEGIS re-encoded with H.264 CRF 23 / 28 / 35 (same 436 videos)."""
    for crf in (23, 28, 35):
        yield from _npz_groups(KR / "k6" / f"k6_emb_AEGIScrf{crf}_2s.npz", "AEGIS", "2s", tag=f"crf{crf}")


# ----------------------------------------------------------------------------- metrics

def rank_avg(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based); tied values share the mean rank (vectorised)."""
    _, inv, counts = np.unique(np.asarray(x), return_inverse=True, return_counts=True)
    avg = np.cumsum(counts) - (counts - 1) / 2.0
    return avg[inv.ravel()]


def auroc(fake: np.ndarray, real: np.ndarray) -> float:
    """Probability that a random generated clip scores above a random real clip (ties count 1/2)."""
    fake = np.asarray(fake, np.float64)
    real = np.asarray(real, np.float64)
    r = rank_avg(np.concatenate([fake, real]))
    n1, n0 = len(fake), len(real)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def recall_at_fpr(fake, real, fpr=0.01) -> float:
    thr = np.quantile(np.asarray(real, np.float64), 1 - fpr)
    return float((np.asarray(fake) > thr).mean())
