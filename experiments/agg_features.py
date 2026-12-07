"""Per-step features of the baseline window, for the aggregation experiments.

STALL turns each window into 16 spatial step scores and 15 temporal step
scores, then keeps only max / min. agg_eval.py tries other ways to summarise
those steps (Group A) and other step scores (Group B). This script computes,
once, everything both groups need for the baseline window of every video:

    spat_ll  [w]     spatial log-likelihood per frame (as STALL)
    temp_ll  [w-1]   temporal log-likelihood per transition (as STALL;
                     +inf for zero differences, which STALL skips)
    logmag   [w-1]   log ||e_{t+1} - e_t|| of the RAW difference (the
                     magnitude that STALL's L2 normalisation throws away);
                     nan for zero differences
    cos      [w-2]   cosine between consecutive normalised differences
                     (is the motion direction consistent?); nan if undefined
    res_ll   [w-2]   log-likelihood of the AR(1) residual of the whitened
                     direction vectors, (z_{t+1} - rho*z_t)/sqrt(1-rho^2);
                     +inf if undefined

rho (per dimension), and the mean / sd used to standardise z, are fitted on
the calibration half of the VideoFeedback REAL videos only (no fake labels).
The other half of the VideoFeedback real videos is kept for evaluation.

Datasets and windows (the same windows the baseline scores):
    videofeedback  compact caches, one 2 s and one 1 s window per clip
                   (branch codex/videofeedback-embeddings)
    comgenvid      embeddings.parquet + HF metadata, seed-42 2 s window
    genvideo       full-video caches (branch genvideo-embeddings), seed-42
                   1 s and 2 s windows rebuilt from the frame count

Usage (from the repo root):
    python experiments/agg_features.py
Output: cache/embeddings/agg_features.pkl
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from stall import log_likelihood  # noqa: E402

CACHE_VERSION = 1
VF_ONE_SEC = {"Hotshot-XL"}
GV_ONE_SEC = {"HotShot", "MoonValley"}


# ─────────────────────────────────────────────────────────────────────────────
# Step features
# ─────────────────────────────────────────────────────────────────────────────

class Params:
    def __init__(self, npz):
        d = np.load(npz)
        self.mu_spat, self.W_spat = d["mu_spat"].astype(np.float64), d["W_spat"].astype(np.float64)
        self.mu_temp, self.W_temp = d["mu_temp"].astype(np.float64), d["W_temp"].astype(np.float64)
        self.ar = None  # (m, s, rho), set after fitting on VideoFeedback real calibration half


def whitened_dirs(e: np.ndarray, P: Params):
    """Normalised consecutive differences, whitened as STALL does. Returns
    (wv [w-1, D'], mag [w-1], u [w-1, D])."""
    d = np.diff(e, axis=0)
    mag = np.linalg.norm(d, axis=1)
    u = d / np.where(mag == 0, 1.0, mag)[:, None]
    wv = (u - P.mu_temp) @ P.W_temp
    return wv, mag, u


def step_features(e: np.ndarray, P: Params) -> dict:
    e = e.astype(np.float64)
    spat = log_likelihood(((e - P.mu_spat) @ P.W_spat)[None])[0]
    wv, mag, u = whitened_dirs(e, P)
    zero = mag == 0
    temp = log_likelihood(wv[None])[0]
    temp[zero] = np.inf
    with np.errstate(divide="ignore"):
        logmag = np.where(zero, np.nan, np.log(mag))
    cos = (u[:-1] * u[1:]).sum(1)
    bad = zero[:-1] | zero[1:]
    cos[bad] = np.nan
    m, s, rho = P.ar
    z = (wv - m) / s
    r = (z[1:] - rho * z[:-1]) / np.sqrt(1 - rho ** 2)
    res = log_likelihood(r[None])[0]
    res[bad] = np.inf
    f32 = lambda x: x.astype(np.float32)  # noqa: E731
    return {"spat_ll": spat, "temp_ll": temp, "logmag": f32(logmag), "cos": f32(cos), "res_ll": res}


def fit_ar(windows: list[np.ndarray], P: Params) -> None:
    """Per-dimension mean, sd and lag-1 correlation of the whitened directions."""
    sx = sxx = sxy = None
    n = n_pairs = 0
    for e in windows:
        wv, mag, _ = whitened_dirs(e.astype(np.float64), P)
        ok = mag > 0
        x = wv[ok]
        if sx is None:
            sx, sxx, sxy = np.zeros(x.shape[1]), np.zeros(x.shape[1]), np.zeros(x.shape[1])
        sx += x.sum(0)
        sxx += (x ** 2).sum(0)
        n += len(x)
        pair = ok[:-1] & ok[1:]
        sxy += (wv[:-1][pair] * wv[1:][pair]).sum(0)
        n_pairs += int(pair.sum())
    m = sx / n
    var = sxx / n - m ** 2
    s = np.sqrt(var)
    rho = (sxy / n_pairs - m ** 2) / var
    rho = np.clip(rho, -0.95, 0.95)
    P.ar = (m, s, rho)
    print(f"  AR(1) fit on {len(windows)} windows, {n_pairs} pairs: rho mean {rho.mean():+.3f}, "
          f"median {np.median(rho):+.3f}, range [{rho.min():+.3f}, {rho.max():+.3f}]", flush=True)


def is_calib(source: str, video_id: str, frac: float = 0.5) -> bool:
    """Deterministic split of real videos (same split for their 1 s and 2 s windows)."""
    h = int(hashlib.md5(f"{source}/{video_id}".encode()).hexdigest()[:8], 16)
    return (h / 0xFFFFFFFF) < frac


def load_pt(path):
    import torch
    x = torch.load(path, map_location="cpu", weights_only=True)
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


# ─────────────────────────────────────────────────────────────────────────────
# Datasets
# ─────────────────────────────────────────────────────────────────────────────

def vf_files(root: Path) -> list[tuple]:
    """(protocol, subset, source, video_id, path) for every VideoFeedback window
    that the baseline scores: real videos in both protocols, Hotshot-XL in 1 s,
    the other generators in 2 s."""
    out = []
    for proto, w in (("2s", 16), ("1s", 8)):
        for p in sorted((root / f"embeddings_{proto}").glob("*/*/*.pt")):
            subset, source = p.parent.parent.name, p.parent.name
            if subset != "real":
                if (source in VF_ONE_SEC) != (w == 8):
                    continue
            out.append((w, subset, source, p.stem.rsplit("_", 1)[0], p))
    return out


def build_vf(root: Path, P: Params) -> list[dict]:
    files = vf_files(root)
    print(f"VideoFeedback: {len(files)} windows", flush=True)
    calib2 = [f for f in files if f[1] == "real" and f[0] == 16 and is_calib(f[2], f[3])]
    fit_ar([load_pt(f[4]) for f in calib2], P)
    recs, t0 = [], time.time()
    for i, (w, subset, source, vid, path) in enumerate(files):
        e = load_pt(path)
        if e.shape[0] != w:
            continue
        r = {"dataset": "videofeedback", "w": w, "subset": subset, "source_model": source,
             "filename": vid, "calib": subset == "real" and is_calib(source, vid)}
        r.update(step_features(e, P))
        recs.append(r)
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1} ({time.time() - t0:.0f}s)", flush=True)
    return recs


def build_gv(emb_dir: Path, P: Params) -> list[dict]:
    from genvideo_window_eval import baseline_starts
    files = sorted(emb_dir.glob("*/*/*.pt"))
    print(f"GenVideo: {len(files)} videos", flush=True)
    recs, n_bad, t0 = [], 0, time.time()
    for i, f in enumerate(files):
        subset, source = f.parent.parent.name, f.parent.name
        try:
            e8 = load_pt(f).astype(np.float32)
        except Exception:
            n_bad += 1
            continue
        if e8.ndim != 2:
            n_bad += 1
            continue
        starts = baseline_starts(len(e8))
        for w in (16, 8):
            if starts[w] is None:
                continue
            if subset != "real" and (source in GV_ONE_SEC) != (w == 8):
                continue
            b = starts[w]
            r = {"dataset": "genvideo", "w": w, "subset": subset, "source_model": source,
                 "filename": f.stem, "calib": False}
            r.update(step_features(e8[b:b + w], P))
            recs.append(r)
        if (i + 1) % 3000 == 0:
            print(f"  {i + 1} ({time.time() - t0:.0f}s)", flush=True)
    print(f"  {len(recs)} windows; {n_bad} unreadable files", flush=True)
    return recs


def build_cgv(args, P: Params) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from sliding_cut_eval import load_hf_metadata, embeddings_at_8fps, baseline_start, WINDOW

    meta = load_hf_metadata(args.hf_dataset, "train")
    path = hf_hub_download(repo_id=args.hf_dataset, filename="embeddings.parquet", repo_type="dataset")
    pf = pq.ParquetFile(path, buffer_size=64 << 20, pre_buffer=False)
    recs, t0, n = [], time.time(), 0
    print(f"ComGenVid: {len(meta)} metadata rows", flush=True)
    for batch in pf.iter_batches(batch_size=32, columns=["file_name", "dino_embedding"]):
        bdf = batch.to_pandas()
        for fn, emb in zip(bdf["file_name"], bdf["dino_embedding"]):
            m = meta.get(fn)
            if m is None:
                continue
            n += 1
            e8 = embeddings_at_8fps(np.stack(emb).astype(np.float32), m["downsampled_8fps"])
            if e8 is None or len(e8) < WINDOW:
                continue
            b = baseline_start(m["downsampled_8fps"], m["two_sec_idxs"])
            if b is None:
                continue
            r = {"dataset": "comgenvid", "w": 16, "subset": m["subset"], "source_model": m["source_model"],
                 "filename": m["filename"], "calib": False}
            r.update(step_features(e8[b:b + WINDOW], P))
            recs.append(r)
        if n % 1000 < 32:
            print(f"  {n} videos ({time.time() - t0:.0f}s)", flush=True)
    print(f"  {len(recs)} windows", flush=True)
    return recs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--params", default=str(REPO_ROOT / "precomputed" / "stall_params_vatex_dino_v3.npz"))
    p.add_argument("--vf-root", default="D:/cache/stall_vf_wt")
    p.add_argument("--gv-dir", default="D:/cache/stall_genvideo_wt/cache/embeddings/genvideo")
    p.add_argument("--hf-dataset", default="OmerXYZ/comgenvid")
    p.add_argument("--out", default=str(REPO_ROOT / "cache" / "embeddings" / "agg_features.pkl"))
    p.add_argument("--datasets", nargs="+", default=["videofeedback", "comgenvid", "genvideo"])
    args = p.parse_args(argv)

    P = Params(args.params)
    out = {"version": CACHE_VERSION}
    out["videofeedback"] = build_vf(Path(args.vf_root), P)   # also fits the AR(1) parameters
    out["ar_params"] = P.ar
    if "comgenvid" in args.datasets:
        out["comgenvid"] = build_cgv(args, P)
    if "genvideo" in args.datasets:
        out["genvideo"] = build_gv(Path(args.gv_dir), P)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
