"""Sliding-window + scene-cut-removal scoring for STALL on ComGenVid.

Baseline STALL scores ONE 2 s window (16 frames at 8 FPS) per video, placed at
a random start (seed 42). This script instead:

  1. scores EVERY 2 s window, moving the window by --strides frames each time
     (4 frames = 0.5 s, 8 frames = 1 s);
  2. optionally drops windows that contain a detected scene cut;
  3. combines the remaining window scores into one video score
     (mean / median / 20% trimmed mean).

Each window is scored exactly like the baseline (spatial max, temporal min,
percentiles against the VATEX calibration, average of the two), so the existing
calibration file stays valid.

Scene cuts are found from the stored DINOv3 embeddings: the cosine similarity
between consecutive 8 FPS frames is compared with the video's own median. A
transition is a cut when it drops far below that median (robust z-score above
--cut-k) AND by more than --cut-min-drop in absolute terms.

Before the scores, the script prints an Observation check: do the real videos
that baseline STALL calls AI contain more cuts than the ones it gets right?
If not, the cut-removal idea has no support.

Usage (from the repo root, same environment as src/eval.py):
    python experiments/sliding_cut_eval.py
    python experiments/sliding_cut_eval.py --strides 4 8 --cut-k 6 --cut-min-drop 0.2
    python experiments/sliding_cut_eval.py --limit 300          # quick smoke test

The first run downloads embeddings.parquet (same file as eval.py) and caches
per-frame log-likelihoods and similarities in cache/embeddings/. Later runs
read that cache and only redo the cheap window scoring.

Outputs (default results/sliding_cut/):
    summary.md              all tables below
    per_video_scores.csv    one row per video, one column per variant
    cut_observation.csv     cut statistics by group, for each --cut-k-list value
    duration_breakdown.csv  mean score change vs baseline by video length

Caveats (also written into summary.md):
  * Thresholds marked "post hoc" are chosen on the same data they are scored on.
  * --cut-k / --cut-min-drop and the best variant are picked on ComGenVid; any
    claim of improvement needs a check on another benchmark.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from stall import STALL, get_percentile_score  # noqa: E402
from metrics import ScoreDirection, build_results_table  # noqa: E402

WINDOW = 16                       # 2 s at 8 FPS
TAU_STAR = 0.1637626559924652     # post-hoc accuracy-max threshold for the baseline
REF_BASELINE = {                  # README / Phase A reproduction
    "avg_auc": 0.852,
    "avg_ap": 0.858,
    "n_videos": 5098,
    "correct_at_tau": 4083,
}
SUBSET_TO_FOLDER = {"real": "real", "annotated": "fake"}
DURATION_BUCKETS = [(0, 6, "<6s"), (6, 10, "6-10s"), (10, np.inf, ">=10s")]
CACHE_VERSION = 1


# ─────────────────────────────────────────────────────────────────────────────
# Loading: HF metadata + embeddings → per-video frame-level arrays
# ─────────────────────────────────────────────────────────────────────────────

def load_hf_metadata(repo_id: str, split: str) -> dict[str, dict]:
    """Return {parquet key: metadata row} for every video in the HF dataset."""
    import datasets as hf_datasets

    ds = hf_datasets.load_dataset(repo_id, split=split, streaming=True)
    if "video" in ds.features:
        ds = ds.cast_column("video", hf_datasets.Video(decode=False))
    meta = {}
    for s in ds:
        folder = SUBSET_TO_FOLDER.get(s["subset"], "fake")
        key = f"videos/{folder}/{s['source_model']}/{s['filename']}"
        meta[key] = {
            "filename": s["filename"],
            "subset": s["subset"],
            "source_model": s["source_model"],
            "duration": float(s.get("duration_seconds") or np.nan),
            "downsampled_8fps": list(s["downsampled_8fps"]),
            "two_sec_idxs": None if s.get("2_sec_idxs") is None else list(s["2_sec_idxs"]),
        }
    return meta


def embeddings_at_8fps(emb: np.ndarray, ds_idxs: list[int]) -> np.ndarray | None:
    """Pick the 8 FPS frames out of a stored embedding array.

    eval.py indexes the stored array with native frame indices, so the array
    normally has one row per native frame. If it was stored at 8 FPS already,
    use it as is.
    """
    ds_idxs = np.asarray(ds_idxs, dtype=int)
    if emb.shape[0] > ds_idxs.max():
        return emb[ds_idxs]
    if emb.shape[0] == len(ds_idxs):
        return emb
    return None


def frame_level_record(model: STALL, e8: np.ndarray) -> dict:
    """Per-frame spatial LL, per-transition temporal LL and cosine similarity."""
    embs = e8[np.newaxis].astype(np.float32)
    spat = model.spatial_log_likelihood(embs)[0]          # [T]
    temp = model.temporal_log_likelihood(embs)[0]         # [T-1], +inf for zero diffs
    a, b = e8[:-1].astype(np.float64), e8[1:].astype(np.float64)
    denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    sim = (a * b).sum(axis=1) / denom                     # [T-1]
    return {"spat_ll": spat, "temp_ll": temp, "sim": sim}


def baseline_start(ds_idxs: list[int], two_sec_idxs: list[int] | None) -> int | None:
    """Position (in 8 FPS frames) where the baseline 2 s window starts."""
    if two_sec_idxs is None:
        return None
    try:
        p = ds_idxs.index(two_sec_idxs[0])
    except ValueError:
        return None
    if ds_idxs[p : p + WINDOW] != list(two_sec_idxs):
        warnings.warn("2_sec_idxs is not a contiguous run of downsampled_8fps; skipping video.")
        return None
    return p


def build_records(args, model: STALL) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    print("Loading dataset metadata…", flush=True)
    meta = load_hf_metadata(args.hf_dataset, args.split)
    print(f"  {len(meta)} metadata rows", flush=True)

    print("Downloading / locating embeddings.parquet…", flush=True)
    parquet_path = hf_hub_download(repo_id=args.hf_dataset, filename="embeddings.parquet",
                                   repo_type="dataset")
    # The file is ONE row group (~7 GB compressed, ~9 GB decoded). By default
    # pyarrow loads the whole column chunk into RAM. buffer_size together with
    # pre_buffer=False streams it page by page (tested: 52 MB peak instead of
    # 650 MB on a 492 MB single-row-group file).
    pf = pq.ParquetFile(parquet_path, buffer_size=args.read_buffer_mb << 20, pre_buffer=False)

    # The parquet stores the groups in blocks (all MSVD, then Sora, then Veo 3),
    # so --limit takes the first limit/n_groups videos of EACH group instead of
    # the first N rows, which would all be real.
    groups = sorted({(m["subset"], m["source_model"]) for m in meta.values()})
    per_group = -(-args.limit // len(groups)) if args.limit else None
    taken = {g: 0 for g in groups}

    records, n_short, n_bad, n_seen = [], 0, 0, 0
    t0 = time.time()
    for batch in pf.iter_batches(batch_size=32, columns=["file_name", "dino_embedding"]):
        bdf = batch.to_pandas()
        for _, row in bdf.iterrows():
            m = meta.get(row["file_name"])
            if m is None:
                continue
            g = (m["subset"], m["source_model"])
            if per_group is not None:
                if taken[g] >= per_group:
                    continue
                taken[g] += 1
            n_seen += 1
            emb = np.stack(row["dino_embedding"]).astype(np.float32)
            e8 = embeddings_at_8fps(emb, m["downsampled_8fps"])
            if e8 is None:
                n_bad += 1
                continue
            if len(e8) < WINDOW:
                n_short += 1
                continue
            start = baseline_start(m["downsampled_8fps"], m["two_sec_idxs"])
            if start is None:
                n_bad += 1
                continue
            rec = {k: m[k] for k in ("filename", "subset", "source_model", "duration")}
            rec["base_start"] = start
            rec.update(frame_level_record(model, e8))
            records.append(rec)
        if n_seen and n_seen % 500 < 32:
            print(f"  processed {n_seen} videos ({time.time() - t0:.0f}s)", flush=True)
        if per_group is not None and all(v >= per_group for v in taken.values()):
            break
    print(f"Built {len(records)} records. Skipped: {n_short} shorter than 2 s, "
          f"{n_bad} with index problems.", flush=True)
    return records


def load_or_build_records(args, model: STALL) -> list[dict]:
    cache_path = Path(args.cache)
    if args.limit:
        cache_path = cache_path.with_name(cache_path.stem + f"_limit{args.limit}" + cache_path.suffix)
    key = {"version": CACHE_VERSION, "dataset": args.hf_dataset, "split": args.split,
           "params": str(Path(args.params).resolve()), "limit": args.limit}
    if cache_path.exists() and not args.rebuild_cache:
        with open(cache_path, "rb") as f:
            blob = pickle.load(f)
        if blob.get("key") == key:
            print(f"Using cache {cache_path} ({len(blob['records'])} videos)", flush=True)
            return blob["records"]
        print("Cache was built with different settings; rebuilding.", flush=True)
    records = build_records(args, model)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"key": key, "records": records}, f)
    print(f"Saved cache → {cache_path}", flush=True)
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Window scoring, cut detection, variants
# ─────────────────────────────────────────────────────────────────────────────

def window_scores(rec: dict, model: STALL) -> np.ndarray:
    """STALL final score of every 2 s window; index = start frame (8 FPS)."""
    spat_w = sliding_window_view(rec["spat_ll"], WINDOW).max(axis=-1)
    temp_w = sliding_window_view(rec["temp_ll"], WINDOW - 1).min(axis=-1)
    sp = get_percentile_score(spat_w, model.calib_spat_sorted)
    tp = get_percentile_score(temp_w, model.calib_temp_sorted)
    return 0.5 * (sp + tp)


def detect_cuts(sim: np.ndarray, k: float, min_drop: float) -> np.ndarray:
    """Indices t of transitions (frame t → t+1) that look like scene cuts."""
    med = np.median(sim)
    mad = np.median(np.abs(sim - med))
    drop = med - sim
    z = drop / (1.4826 * mad + 1e-6)
    return np.flatnonzero((z > k) & (drop > min_drop))


def cut_free_mask(n_starts: int, cuts: np.ndarray) -> np.ndarray:
    """True for window starts whose 15 transitions contain no cut."""
    ok = np.ones(n_starts, dtype=bool)
    for t in cuts:
        ok[max(0, t - WINDOW + 2) : min(n_starts, t + 1)] = False
    return ok


def grid_starts(n_starts: int, stride: int) -> np.ndarray:
    """Starts 0, stride, 2*stride, …; the last window is always added so the
    end of the video is covered even when the length is not a multiple."""
    s = list(range(0, n_starts, stride))
    if s[-1] != n_starts - 1:
        s.append(n_starts - 1)
    return np.array(s)


def trim_mean20(x: np.ndarray) -> float:
    from scipy.stats import trim_mean
    return float(trim_mean(x, 0.2))


AGGS = {"mean": np.mean, "median": np.median, "trim20": trim_mean20}


def score_video(rec: dict, model: STALL, strides: list[int], k: float, min_drop: float) -> dict:
    ws = window_scores(rec, model)
    n = len(ws)
    cuts = detect_cuts(rec["sim"], k, min_drop)
    free = cut_free_mask(n, cuts)
    b = rec["base_start"]

    out = {
        "n_frames_8fps": len(rec["spat_ll"]),
        "n_windows_all": n,
        "n_cuts": len(cuts),
        "cut_times_s": json.dumps([round((t + 1) / 8.0, 3) for t in cuts]),
        "cut_in_base_window": bool(not free[b]),
        "baseline": float(ws[b]),
    }

    k3 = np.array(sorted({0, (n - 1) // 2, n - 1}))
    out["kiet3_mean"] = float(np.mean(ws[k3]))
    out["kiet3_median"] = float(np.median(ws[k3]))

    for stride in strides:
        g = grid_starts(n, stride)
        g_free = g[free[g]]
        if len(g_free) > 0:
            chosen, fb = g_free, "none"
        elif free.any():
            chosen, fb = np.flatnonzero(free), "any_cut_free"
        else:
            chosen, fb = None, "baseline"
        for name, fn in AGGS.items():
            out[f"slide{stride}_{name}"] = float(fn(ws[g]))
            out[f"slide{stride}_{name}_cut"] = float(ws[b]) if chosen is None else float(fn(ws[chosen]))
        out[f"slide{stride}_n_windows"] = len(g)
        out[f"slide{stride}_n_windows_cut_free"] = int(len(g_free))
        out[f"slide{stride}_cut_fallback"] = fb
    return out


def variant_names(strides: list[int]) -> list[str]:
    names = ["baseline", "kiet3_mean", "kiet3_median"]
    for s in strides:
        names += [f"slide{s}_{a}" for a in AGGS]
        names += [f"slide{s}_{a}_cut" for a in AGGS]
    return names


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def fast_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUROC with ties counted as 1/2 (Mann–Whitney), positives = real."""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_accuracy(scores: np.ndarray, is_real: np.ndarray) -> tuple[int, float]:
    """Post-hoc accuracy-max threshold; a video is called real if score >= tau."""
    r = np.sort(scores[is_real])
    f = np.sort(scores[~is_real])
    cands = np.append(np.unique(scores), np.inf)
    correct = (len(r) - np.searchsorted(r, cands, side="left")) + np.searchsorted(f, cands, side="left")
    i = int(np.argmax(correct))
    return int(correct[i]), float(cands[i])


def correct_at(scores: np.ndarray, is_real: np.ndarray, tau: float) -> np.ndarray:
    pred_real = scores >= tau
    return pred_real == is_real


def mcnemar_p(base_ok: np.ndarray, var_ok: np.ndarray) -> float:
    from scipy.stats import binomtest
    b = int((base_ok & ~var_ok).sum())
    c = int((~base_ok & var_ok).sum())
    if b + c == 0:
        return 1.0
    return float(binomtest(c, b + c, 0.5).pvalue)


def bootstrap_delta_auc(df: pd.DataFrame, variants: list[str], gens: list[str],
                        n_boot: int, seed: int) -> dict:
    """Paired, stratified bootstrap of AUROC(variant) − AUROC(baseline).

    Uses all real videos vs all videos of each generator (not the balanced
    subsample of metrics.build_results_table), so absolute AUROCs can differ
    from the main table in the third decimal; the deltas are what matter.
    """
    rng = np.random.default_rng(seed)
    real = df[df.subset == "real"]
    fakes = {g: df[df.source_model == g] for g in gens}
    R = {v: real[v].to_numpy() for v in variants}
    F = {g: {v: fakes[g][v].to_numpy() for v in variants} for g in gens}
    nr = len(real)
    deltas = {v: {g: [] for g in gens + ["Average"]} for v in variants if v != "baseline"}
    for _ in range(n_boot):
        ri = rng.integers(0, nr, nr)
        fis = {g: rng.integers(0, len(fakes[g]), len(fakes[g])) for g in gens}
        base = {g: fast_auc(R["baseline"][ri], F[g]["baseline"][fis[g]]) for g in gens}
        for v in deltas:
            ds = [fast_auc(R[v][ri], F[g][v][fis[g]]) - base[g] for g in gens]
            for g, d in zip(gens, ds):
                deltas[v][g].append(d)
            deltas[v]["Average"].append(float(np.mean(ds)))
    out = {}
    for v, per in deltas.items():
        out[v] = {g: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) for g, x in per.items()}
    return out


def results_table(df: pd.DataFrame, variants: list[str], strides: list[int],
                  n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    gens = sorted(df.loc[df.subset == "annotated", "source_model"].unique())
    directions = {v: ScoreDirection.HIGHER_IS_REAL for v in variants}
    rt = build_results_table(df[["subset", "source_model"] + variants], directions,
                             skip_global_compare=True, verbose=False)
    rt = rt.set_index("Generative Model")

    is_real = (df.subset == "real").to_numpy()
    base_acc, base_tau = best_accuracy(df["baseline"].to_numpy(), is_real)
    base_ok = correct_at(df["baseline"].to_numpy(), is_real, base_tau)

    ci = bootstrap_delta_auc(df, variants, gens, n_boot, seed) if n_boot > 0 else {}

    rows = []
    for v in variants:
        s = df[v].to_numpy()
        acc, tau = best_accuracy(s, is_real)
        ok = correct_at(s, is_real, tau)
        row = {"variant": v}
        for g in gens:
            row[f"{g} AUC"] = rt.loc[g, f"{v} AUC"]
            row[f"{g} AP"] = rt.loc[g, f"{v} AP"]
        row["Avg AUC"] = rt.loc["Average", f"{v} AUC"]
        row["Avg AP"] = rt.loc["Average", f"{v} AP"]
        row["dAvgAUC"] = row["Avg AUC"] - rt.loc["Average", "baseline AUC"]
        if v in ci:
            lo, hi = ci[v]["Average"]
            row["dAvgAUC 95% CI"] = f"[{lo:+.4f}, {hi:+.4f}]"
        else:
            row["dAvgAUC 95% CI"] = ""
        row["acc post hoc"] = acc / len(s)
        row["n correct post hoc"] = acc
        row["tau post hoc"] = tau
        row["McNemar p vs baseline"] = np.nan if v == "baseline" else mcnemar_p(base_ok, ok)
        rows.append(row)
    main = pd.DataFrame(rows)

    ci_rows = []
    for v, per in ci.items():
        for g, (lo, hi) in per.items():
            ci_rows.append({"variant": v, "generator": g, "dAUC CI low": lo, "dAUC CI high": hi})
    return main, pd.DataFrame(ci_rows)


# ─────────────────────────────────────────────────────────────────────────────
# Observation: are cuts more common in real videos that STALL gets wrong?
# ─────────────────────────────────────────────────────────────────────────────

def cut_observation(records: list[dict], df: pd.DataFrame, k_list: list[float],
                    min_drop: float) -> pd.DataFrame:
    base = df["baseline"].to_numpy()
    rows = []
    for k in k_list:
        any_cut, in_win, n_cuts = [], [], []
        for rec in records:
            cuts = detect_cuts(rec["sim"], k, min_drop)
            n = len(rec["spat_ll"]) - WINDOW + 1
            free = cut_free_mask(n, cuts)
            any_cut.append(len(cuts) > 0)
            in_win.append(not free[rec["base_start"]])
            n_cuts.append(len(cuts))
        any_cut, in_win, n_cuts = map(np.asarray, (any_cut, in_win, n_cuts))

        groups = {
            "real called AI (baseline, tau*)": (df.subset == "real").to_numpy() & (base < TAU_STAR),
            "real called real (baseline, tau*)": (df.subset == "real").to_numpy() & (base >= TAU_STAR),
        }
        for g in sorted(df.loc[df.subset == "annotated", "source_model"].unique()):
            groups[f"AI: {g}"] = (df.source_model == g).to_numpy()
        for name, m in groups.items():
            rows.append({
                "cut_k": k, "group": name, "n": int(m.sum()),
                "% with any cut": 100 * any_cut[m].mean() if m.any() else np.nan,
                "% cut inside baseline window": 100 * in_win[m].mean() if m.any() else np.nan,
                "mean cuts per video": n_cuts[m].mean() if m.any() else np.nan,
            })
        # Direct test: among real videos, error rate with vs without a cut in the scored window.
        real = (df.subset == "real").to_numpy()
        wrong = real & (base < TAU_STAR)
        for label, m in (("real, cut inside baseline window", real & in_win),
                         ("real, no cut inside baseline window", real & ~in_win)):
            rows.append({
                "cut_k": k, "group": label, "n": int(m.sum()),
                "% called AI (baseline, tau*)": 100 * wrong[m].sum() / m.sum() if m.any() else np.nan,
            })
    return pd.DataFrame(rows)


def similarity_overview(records: list[dict], df: pd.DataFrame) -> pd.DataFrame:
    """Distribution of consecutive-frame cosine similarity, to help pick cut settings."""
    rows = []
    for name, mask in [("real", (df.subset == "real").to_numpy())] + [
        (f"AI: {g}", (df.source_model == g).to_numpy())
        for g in sorted(df.loc[df.subset == "annotated", "source_model"].unique())
    ]:
        idx = np.flatnonzero(mask)
        all_sims = np.concatenate([records[i]["sim"] for i in idx])
        min_sims = np.array([records[i]["sim"].min() for i in idx])
        rows.append({
            "group": name,
            "all transitions p1": np.percentile(all_sims, 1),
            "all transitions p50": np.percentile(all_sims, 50),
            "per-video min p5": np.percentile(min_sims, 5),
            "per-video min p25": np.percentile(min_sims, 25),
            "per-video min p50": np.percentile(min_sims, 50),
        })
    return pd.DataFrame(rows)


def duration_breakdown(df: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    rows = []
    classes = [("real", df.subset == "real")] + [
        (f"AI: {g}", df.source_model == g)
        for g in sorted(df.loc[df.subset == "annotated", "source_model"].unique())
    ]
    for v in variants:
        if v == "baseline":
            continue
        delta = df[v] - df["baseline"]
        for lo, hi, label in DURATION_BUCKETS:
            in_b = (df.duration >= lo) & (df.duration < hi)
            for cname, cm in classes:
                m = in_b & cm
                rows.append({
                    "variant": v, "duration": label, "class": cname, "n": int(m.sum()),
                    "mean baseline": df.loc[m, "baseline"].mean() if m.any() else np.nan,
                    "mean variant": df.loc[m, v].mean() if m.any() else np.nan,
                    "mean change": delta[m].mean() if m.any() else np.nan,
                })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────

def md(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def write_report(args, out_dir: Path, df: pd.DataFrame, main: pd.DataFrame, ci_df: pd.DataFrame,
                 obs: pd.DataFrame, sims: pd.DataFrame, dur: pd.DataFrame) -> str:
    base = main.set_index("variant").loc["baseline"]
    is_real = (df.subset == "real").to_numpy()
    n_ok_tau = int(correct_at(df["baseline"].to_numpy(), is_real, TAU_STAR).sum())
    full_run = not args.limit

    lines = ["# Sliding windows + scene-cut removal on ComGenVid", ""]
    lines += ["## Settings", "",
              f"- videos scored: {len(df)} ({int(is_real.sum())} real, {int((~is_real).sum())} AI)",
              f"- window: {WINDOW} frames (2 s at 8 FPS); strides: {args.strides} frames",
              f"- cut rule: robust z > {args.cut_k} and drop below the video median > {args.cut_min_drop}",
              f"- bootstrap: {args.n_boot} resamples, seed {args.seed}", ""]

    lines += ["## Baseline check (should match the README / Phase A numbers)", ""]
    if full_run:
        lines += [f"- average AUROC {base['Avg AUC']:.3f} (reference {REF_BASELINE['avg_auc']:.3f}), "
                  f"average AP {base['Avg AP']:.3f} (reference {REF_BASELINE['avg_ap']:.3f})",
                  f"- videos {len(df)} (reference {REF_BASELINE['n_videos']})",
                  f"- correct at tau* = {TAU_STAR}: {n_ok_tau} (reference {REF_BASELINE['correct_at_tau']})"]
        ok = (abs(base["Avg AUC"] - REF_BASELINE["avg_auc"]) < 0.001 and len(df) == REF_BASELINE["n_videos"]
              and n_ok_tau == REF_BASELINE["correct_at_tau"])
        lines += ["", "**MATCH**" if ok else "**MISMATCH: check the data before trusting the tables below.**"]
    else:
        lines += [f"- skipped: --limit {args.limit} run, reference numbers only apply to the full set"]
    lines += [""]

    lines += ["## Observation check: scene cuts in real videos", "",
              "Groups use the baseline score and the post-hoc threshold tau*. If the 'called AI' group "
              "does not have clearly more cuts than the 'called real' group, cut removal has no support.", "",
              md(obs, ".2f"), "",
              "Consecutive-frame cosine similarity (use this to judge the cut settings):", "",
              md(sims, ".3f"), ""]

    lines += ["## Scores", "",
              "AUC/AP use metrics.build_results_table (same protocol as the README). "
              "'post hoc' columns pick the accuracy-max threshold on this same data for every variant, "
              "baseline included, so they compare like with like but overstate real-world accuracy. "
              "The CI is a paired bootstrap of the average-AUROC change vs baseline.", "",
              md(main), ""]
    if not ci_df.empty:
        lines += ["Per-generator AUROC change vs baseline, 95% bootstrap CI:", "", md(ci_df), ""]

    fb_cols = [c for c in df.columns if c.endswith("_cut_fallback")]
    if fb_cols:
        lines += ["Fallbacks for cut variants (videos where every grid window had a cut):", ""]
        for c in fb_cols:
            lines += [f"- {c}: " + ", ".join(f"{k}={v}" for k, v in df[c].value_counts().items())]
        lines += [""]

    top = main[main.variant != "baseline"].sort_values("Avg AUC", ascending=False).head(3).variant.tolist()
    lines += ["## Score change by video length (top 3 variants by average AUROC)", "",
              "If the gain comes mostly from short real videos, it may reflect clip length rather than "
              "better detection.", "",
              md(dur[dur.variant.isin(top) & (dur.n > 0)]), ""]

    lines += ["## Caveats", "",
              "- tau* and every 'post hoc' threshold are chosen on the same data they are scored on.",
              "- Cut settings and the best variant are chosen on ComGenVid; confirm on another benchmark "
              "before claiming an improvement.",
              "- MSVD real clips and the AI clips have different lengths, so sliding windows cover "
              "different fractions of real and AI videos; see the length table."]
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run(records: list[dict], model: STALL, args) -> dict:
    variants = variant_names(args.strides)
    rows = []
    for rec in records:
        r = {k: rec[k] for k in ("filename", "subset", "source_model", "duration")}
        r.update(score_video(rec, model, args.strides, args.cut_k, args.cut_min_drop))
        rows.append(r)
    df = pd.DataFrame(rows)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_video_scores.csv", index=False)

    main, ci_df = results_table(df, variants, args.strides, args.n_boot, args.seed)
    obs = cut_observation(records, df, args.cut_k_list, args.cut_min_drop)
    sims = similarity_overview(records, df)
    dur = duration_breakdown(df, variants)
    obs.to_csv(out_dir / "cut_observation.csv", index=False)
    dur.to_csv(out_dir / "duration_breakdown.csv", index=False)

    text = write_report(args, out_dir, df, main, ci_df, obs, sims, dur)
    print("\n" + text)
    print(f"Wrote results to {out_dir}")
    return {"df": df, "main": main, "obs": obs, "dur": dur}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hf-dataset", default="OmerXYZ/comgenvid")
    p.add_argument("--split", default="train")
    p.add_argument("--params", default=str(REPO_ROOT / "precomputed" / "stall_params_vatex_dino_v3.npz"))
    p.add_argument("--strides", type=int, nargs="+", default=[4, 8],
                   help="Window steps in 8 FPS frames (4 = 0.5 s, 8 = 1 s). Default: 4 8")
    p.add_argument("--cut-k", type=float, default=6.0,
                   help="Robust z-score a similarity drop must exceed to count as a cut. Default: 6")
    p.add_argument("--cut-min-drop", type=float, default=0.2,
                   help="Minimum drop below the video's median cosine similarity. Default: 0.2")
    p.add_argument("--cut-k-list", type=float, nargs="+", default=[4.0, 6.0, 8.0],
                   help="Cut-k values to report in the Observation check. Default: 4 6 8")
    p.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples (0 to skip).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None,
                   help="Smoke test: about N videos, split evenly across real / Sora / Veo 3.")
    p.add_argument("--cache", default=str(REPO_ROOT / "cache" / "embeddings" / "sliding_cut_ll.pkl"))
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--read-buffer-mb", type=int, default=64,
                   help="Read buffer for embeddings.parquet in MB (keeps RAM low). Default: 64")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "sliding_cut"))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    model = STALL(device="cpu", data_dict=np.load(args.params), load_dino=False)
    assert model.spat_agg == "max" and model.temp_agg == "min"
    records = load_or_build_records(args, model)
    run(records, model, args)


if __name__ == "__main__":
    main()
