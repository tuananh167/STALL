"""Frozen label-free direction under the README protocol.

The earlier screening runs evaluated half-B
real videos only, AUROC only, 2 s generators only, one seed. This script
uses the protocol of the README / eval.py instead:

    * every real video is evaluated (no half split);
    * per generator, the real side is the balanced subsample of
      metrics._sample_balanced_real (equal quota per real source), the AI side
      is trimmed to the same size, seed = the run seed;
    * AP and AUROC, averaged over ALL sources of the benchmark, including the
      1 s generators (Hotshot-XL in VideoFeedback, HotShot and MoonValley in
      GenVideo), which are compared against 1 s windows of the real videos;
    * several seeds. The seed sets the scored window (compute_windows:
      RandomState(seed), 1 s window drawn first, then 2 s), the balanced real
      subsample, and the self-training folds. ComGenVid's metadata windows
      are not compute_windows(seed=42) draws (same-length videos get
      different starts), so for ComGenVid seed 42 is the metadata window and
      seeds 0-3 are compute_windows draws. VideoFeedback caches hold one
      fixed window per clip, so for VF only the subsample changes.

Methods (nothing is tuned here; settings were fixed by the screening runs):

    baseline        STALL: max spatial / min temporal log-likelihood, each a
                    percentile against VATEX (16-frame calibration, as eval.py
                    does for 1 s windows too), averaged.
    dir <R>         frozen direction found WITHOUT labels on the pool of
                    benchmark R (all real + all 2 s AI videos), then applied
                    to every video of the tested benchmark. R = tested
                    benchmark is in-pool (transductive) and marked so.
    dir LOBO        the same, pool = the two other benchmarks together.

Usage (from the repo root; one heavy stage at a time):
    python experiments/full_protocol_eval.py features --dataset videofeedback
    python experiments/full_protocol_eval.py features --dataset comgenvid
    python experiments/full_protocol_eval.py features --dataset genvideo
    python experiments/full_protocol_eval.py eval
Caches: cache/embeddings/fullproto_<dataset>.{pkl,npy}
Output: results/full_protocol/
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from agg_features import GV_ONE_SEC, VF_ONE_SEC, load_pt, vf_files  # noqa: E402
from metrics import _sample_balanced_real  # noqa: E402

SEEDS = (42, 0, 1, 2, 3)
LOG2PI = np.log(2 * np.pi)
CACHE = REPO_ROOT / "cache" / "embeddings"
OUT = REPO_ROOT / "results" / "full_protocol"
DATASETS = ["videofeedback", "comgenvid", "genvideo"]
SHORT = {"videofeedback": "VF", "comgenvid": "CGV", "genvideo": "GV"}
REF = {"videofeedback": (0.849, 0.835), "comgenvid": (0.858, 0.852), "genvideo": (0.786, 0.788)}
N_BOOT = 500


# ─────────────────────────────────────────────────────────────────────────────
# Features
# ─────────────────────────────────────────────────────────────────────────────

class Params:
    def __init__(self, npz):
        d = np.load(npz)
        self.mu_s, self.W_s = d["mu_spat"].astype(np.float32), d["W_spat"].astype(np.float32)
        self.mu_t, self.W_t = d["mu_temp"].astype(np.float32), d["W_temp"].astype(np.float32)
        self.cal_s = np.sort(d["calib_ll_spat"].max(1))
        self.cal_t = np.sort(d["calib_ll_temp"].min(1))


def frame_quantities(e8: np.ndarray, P: Params) -> dict:
    """Per-frame / per-transition quantities of a whole video (8 FPS)."""
    us = (e8 - P.mu_s) @ P.W_s
    us2 = us.astype(np.float64) ** 2
    d = np.diff(e8, axis=0)
    mag = np.linalg.norm(d, axis=1)
    zero = mag == 0
    ut = ((d / np.where(zero, 1.0, mag)[:, None]) - P.mu_t) @ P.W_t
    ut2 = ut.astype(np.float64) ** 2
    return {"us": us,
            "s_ll": -0.5 * (us.shape[1] * LOG2PI + us2.sum(1)),
            "t_ll": -0.5 * (ut.shape[1] * LOG2PI + ut2.sum(1)),
            "zero": zero}


def window_features(q: dict, b: int, w: int) -> tuple[dict, np.ndarray]:
    fs, ft = slice(b, b + w), slice(b, b + w - 1)
    ok = ~q["zero"][ft]
    t_ll = q["t_ll"][ft][ok]
    return ({"S_all": float(q["s_ll"][fs].max()),
             "T_all": float(t_ll.min()) if len(t_ll) else np.inf},
            q["us"][fs].mean(0).astype(np.float32))


def window_starts(n: int, seed: int) -> dict[int, int | None]:
    """video_index.compute_windows: one RNG, 1 s drawn first, then 2 s."""
    rng = np.random.RandomState(seed)
    out = {}
    for w in (8, 16):
        out[w] = None if n < w else int(rng.randint(0, n - w + 1))
    return out


class Sink:
    def __init__(self):
        self.rows, self.vecs = [], []

    def add(self, row: dict, feats: dict, vec: np.ndarray):
        self.rows.append({**row, **feats})
        self.vecs.append(vec)

    def save(self, name: str):
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(CACHE / f"fullproto_{name}.npy", np.stack(self.vecs).astype(np.float32))
        pd.DataFrame(self.rows).to_pickle(CACHE / f"fullproto_{name}.pkl")
        print(f"{name}: {len(self.rows)} windows saved", flush=True)


def needed(subset: str, source: str, one_sec: set) -> tuple[int, ...]:
    if subset == "real":
        return (16, 8)
    return (8,) if source in one_sec else (16,)


def build_vf(root: Path, P: Params) -> None:
    sink, t0 = Sink(), time.time()
    files = vf_files(root)
    for i, (w, subset, source, vid, path) in enumerate(files):
        e = load_pt(path).astype(np.float32)
        if e.shape[0] != w:
            continue
        f, v = window_features(frame_quantities(e, P), 0, w)
        sink.add({"seed": -1, "w": w, "subset": subset, "source_model": source, "filename": vid}, f, v)
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    sink.save("videofeedback")


def add_seeded(sink: Sink, q: dict, n: int, row: dict, ws: tuple[int, ...],
               override: dict | None = None) -> None:
    for s in SEEDS:
        st = window_starts(n, s)
        if override and s in override:
            st = {**st, **override[s]}
        for w in ws:
            if st[w] is None:
                continue
            f, v = window_features(q, st[w], w)
            sink.add({**row, "seed": s, "w": w, "start": st[w]}, f, v)


def build_gv(emb_dir: Path, P: Params) -> None:
    sink, t0, bad = Sink(), time.time(), 0
    files = sorted(emb_dir.glob("*/*/*.pt"))
    for i, p in enumerate(files):
        subset, source = p.parent.parent.name, p.parent.name
        try:
            e8 = load_pt(p).astype(np.float32)
        except Exception:
            bad += 1
            continue
        if e8.ndim != 2 or len(e8) < 8:
            bad += e8.ndim != 2
            continue
        add_seeded(sink, frame_quantities(e8, P), len(e8),
                   {"subset": subset, "source_model": source, "filename": p.stem, "n8": len(e8)},
                   needed(subset, source, GV_ONE_SEC))
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"  unreadable: {bad}", flush=True)
    sink.save("genvideo")


def build_cgv(repo_id: str, P: Params) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from sliding_cut_eval import baseline_start, embeddings_at_8fps, load_hf_metadata

    meta = load_hf_metadata(repo_id, "train")
    print(f"ComGenVid: {len(meta)} metadata rows", flush=True)
    path = hf_hub_download(repo_id=repo_id, filename="embeddings.parquet", repo_type="dataset")
    pf = pq.ParquetFile(path, buffer_size=64 << 20, pre_buffer=False)
    sink, t0, n, mism = Sink(), time.time(), 0, 0
    for batch in pf.iter_batches(batch_size=32, columns=["file_name", "dino_embedding"]):
        bdf = batch.to_pandas()
        for fn, emb in zip(bdf["file_name"], bdf["dino_embedding"]):
            m = meta.get(fn)
            if m is None:
                continue
            n += 1
            e8 = embeddings_at_8fps(np.stack(emb).astype(np.float32), m["downsampled_8fps"])
            if e8 is None or len(e8) < 16:
                continue
            b42 = baseline_start(m["downsampled_8fps"], m["two_sec_idxs"])
            if b42 is not None and b42 != window_starts(len(e8), 42)[16]:
                mism += 1
            # The HF metadata windows are not compute_windows(seed=42) draws, so seed 42
            # uses the metadata window (the README baseline); other seeds use compute_windows.
            add_seeded(sink, frame_quantities(e8, P), len(e8),
                       {"subset": m["subset"], "source_model": m["source_model"],
                        "filename": m["filename"], "n8": len(e8)}, (16,),
                       override={42: {16: b42}})
        if n % 1000 < 32:
            print(f"  {n} videos ({time.time() - t0:.0f}s)", flush=True)
    print(f"  compute_windows(seed=42) differs from the metadata 2_sec_idxs for {mism} videos "
          "(metadata window used for seed 42)", flush=True)
    sink.save("comgenvid")


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def pct(x, sorted_cal):
    return np.searchsorted(sorted_cal, x, side="right") / len(sorted_cal)


def fast_auc(pos, neg):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ap(pos, neg):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def self_train_md(X, seed, q, iters, rng):
    """Cross-fitted mean-difference self-training (as probe_followup2); last projection."""
    from scipy.stats import rankdata
    n = len(X)
    fold = rng.permutation(n) % 2
    s = seed.copy()
    proj = np.zeros(n)
    for _ in range(iters):
        for k in (0, 1):
            tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
            order = tr[np.argsort(s[tr], kind="stable")]
            m = max(int(q * len(tr)), 5)
            w = X[order[-m:]].mean(0) - X[order[:m]].mean(0)
            pte = X[te] @ w
            proj[te] = (pte - pte.mean()) / (pte.std() + 1e-12)
        s = rankdata(proj) / n
    return proj


def frozen_direction(X, seed_score, rng):
    """Label-free direction of a pool; returns (mu, sd, w)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    proj = self_train_md(Z, seed_score, 0.2, 3, rng)
    order = np.argsort(proj, kind="stable")
    m = int(0.2 * len(Z))
    return mu, sd, Z[order[-m:]].mean(0) - Z[order[:m]].mean(0)


def load_ds(name):
    df = pd.read_pickle(CACHE / f"fullproto_{name}.pkl")
    X = np.load(CACHE / f"fullproto_{name}.npy", mmap_mode="r")
    return df, X


def view(df, seed):
    """Rows of one seed (VF windows are fixed and serve every seed)."""
    return np.where((df["seed"] == seed) | (df["seed"] == -1))[0]


def comparisons(meta: pd.DataFrame, seed: int) -> dict:
    """README pairwise protocol: {(w, generator): (real row ids, fake row ids)}."""
    out = {}
    for w in (16, 8):
        m = meta[meta["w"] == w]
        real = m[m["subset"] == "real"].reset_index()
        fakes = m[m["subset"] != "real"]
        for g, grp in fakes.groupby("source_model"):
            sr = _sample_balanced_real(real, len(grp), seed)
            out[(w, g)] = (sr["index"].to_numpy(), grp.index.to_numpy()[:len(sr)])
    return out


def score_seed(data: dict, P: Params, seed: int) -> dict:
    """{dataset: (meta of this seed, {variant: score array})}."""
    rng = np.random.RandomState(seed)
    sub = {}
    for n in DATASETS:
        df, X = data[n]
        idx = view(df, seed)
        sub[n] = (df.iloc[idx].reset_index(drop=True), np.asarray(X[idx], dtype=np.float32))
    base = {n: 0.5 * (pct(m["S_all"].to_numpy(), P.cal_s) + pct(m["T_all"].to_numpy(), P.cal_t))
            for n, (m, _) in sub.items()}

    # frozen directions: one per reference benchmark, plus leave-one-benchmark-out
    def pool(names):
        ids = {n: np.where((sub[n][0]["w"] == 16).to_numpy())[0] for n in names}
        X = np.concatenate([sub[n][1][ids[n]] for n in names])
        s = np.concatenate([base[n][ids[n]] for n in names])
        return frozen_direction(X.astype(np.float64), s, rng)
    dirs = {n: pool([n]) for n in DATASETS}
    for n in DATASETS:
        dirs[("lobo", n)] = pool([m for m in DATASETS if m != n])

    out = {}
    for n in DATASETS:
        m, X = sub[n]
        sc = {"baseline": base[n]}
        Xd = X.astype(np.float64)
        for r in DATASETS:
            mu, sd, w = dirs[r]
            tag = f"dir {SHORT[r]}" + (" (in-pool)" if r == n else "")
            sc[tag] = ((Xd - mu) / sd) @ w
        mu, sd, w = dirs[("lobo", n)]
        sc["dir LOBO"] = ((Xd - mu) / sd) @ w
        out[n] = (m, sc)
    return out


def metrics_seed(scored: dict, seed: int) -> pd.DataFrame:
    rows = []
    for n, (m, sc) in scored.items():
        for (w, g), (ri, fi) in comparisons(m, seed).items():
            for v, s in sc.items():
                rows.append({"seed": seed, "dataset": SHORT[n], "w": w, "generator": g,
                             "n_real": len(ri), "n_fake": len(fi), "variant": v,
                             "AUC": fast_auc(s[ri], s[fi]), "AP": ap(s[ri], s[fi])})
    return pd.DataFrame(rows)


def bootstrap(scored: dict, seed: int, variants: list[str], ref: str, rng) -> pd.DataFrame:
    """Paired bootstrap 95% CI of the source-averaged AUROC change vs `ref`."""
    rows = []
    for n, (m, sc) in scored.items():
        comps = list(comparisons(m, seed).values())
        vs = [v for v in sc if v in variants or (variants == "all" and v != ref)]
        deltas = {v: [] for v in vs}
        for _ in range(N_BOOT):
            draws = [(rng.choice(ri, len(ri)), rng.choice(fi, len(fi))) for ri, fi in comps]
            b = np.mean([fast_auc(sc[ref][r], sc[ref][f]) for r, f in draws])
            for v in vs:
                deltas[v].append(np.mean([fast_auc(sc[v][r], sc[v][f]) for r, f in draws]) - b)
        for v in vs:
            lo, hi = np.percentile(deltas[v], [2.5, 97.5])
            rows.append({"dataset": SHORT[n], "variant": v, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def md(df, fmt=".3f"):
    return df.to_markdown(floatfmt=fmt).replace(" nan ", " –   ")


def run_eval(args) -> None:
    P = Params(args.params)
    data = {n: load_ds(n) for n in DATASETS}
    OUT.mkdir(parents=True, exist_ok=True)
    allm, boots = [], None
    for s in SEEDS:
        t0 = time.time()
        scored = score_seed(data, P, s)
        allm.append(metrics_seed(scored, s))
        if s == 42:
            rng = np.random.RandomState(0)
            boots = bootstrap(scored, s, "all", "baseline", rng)
        print(f"seed {s} done ({time.time() - t0:.0f}s)", flush=True)
    pg = pd.concat(allm, ignore_index=True)
    pg.to_csv(OUT / "per_generator.csv", index=False)

    avg = pg.groupby(["seed", "dataset", "variant"])[["AUC", "AP"]].mean().reset_index()
    order = list(dict.fromkeys(pg["variant"]))
    L = ["# Frozen label-free direction under the README protocol", ""]
    L += ["Protocol: all real videos; per source, balanced real subsample "
          "(`metrics._sample_balanced_real`) vs that source's AI videos; AP and AUROC averaged over every "
          f"source including the 1 s generators; seeds {', '.join(map(str, SEEDS))} (window, subsample, "
          "self-training folds). VideoFeedback windows are fixed in the compact caches, so for VF only the "
          "subsample and the folds change with the seed. "
          "`dir X (in-pool)` is transductive (the pool contains the tested videos).", ""]

    # 1. baseline check
    b42 = avg[(avg.seed == 42) & (avg.variant == "baseline")].set_index("dataset")
    chk = pd.DataFrame({n: {"AP": b42.loc[SHORT[n], "AP"], "AUC": b42.loc[SHORT[n], "AUC"],
                            "ref AP": REF[n][0], "ref AUC": REF[n][1],
                            # ±0.001: the references are rounded to 3 decimals, and GenVideo's
                            # AP is 0.7855 (0.785 in genvideo_window_eval, 0.786 in the report)
                            "check": "MATCH" if (abs(b42.loc[SHORT[n], "AP"] - REF[n][0]) <= 1e-3 and
                                                 abs(b42.loc[SHORT[n], "AUC"] - REF[n][1]) <= 1e-3)
                            else "MISMATCH"} for n in DATASETS}).T
    nsrc = pg[(pg.seed == 42) & (pg.variant == "baseline")].groupby("dataset").size()
    L += ["## 1. Baseline check (seed 42)", "", md(chk), "",
          "Sources per benchmark: " + ", ".join(f"{k} {v}" for k, v in nsrc.items()) + ".", ""]

    # 2. seed 42 table with CIs
    t42 = avg[avg.seed == 42].pivot(index="variant", columns="dataset", values=["AUC", "AP"]).loc[order]
    t42.columns = [f"{d} {k}" for k, d in t42.columns]
    t42 = t42[[f"{d} {k}" for d in ("VF", "CGV", "GV") for k in ("AUC", "AP")]]
    L += ["## 2. Seed 42 (the README seed)", "", md(t42), ""]
    bt = boots.copy()
    bt["ci"] = [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(bt.lo, bt.hi)]
    base = avg[(avg.seed == 42) & (avg.variant == "baseline")].set_index("dataset")["AUC"]
    a42 = avg[avg.seed == 42].set_index(["variant", "dataset"])["AUC"]
    bt["change"] = [f"{a42[(v, d)] - base[d]:+.3f} {c}" for v, d, c in zip(bt.variant, bt.dataset, bt.ci)]
    ct = bt.pivot(index="variant", columns="dataset", values="change").loc[[v for v in order if v != "baseline"]]
    L += ["AUROC change vs the baseline, paired bootstrap 95% CI (500 draws, real and AI videos of each "
          "comparison resampled):", "", md(ct[["VF", "CGV", "GV"]]), ""]

    # 3. across seeds
    ms = avg.groupby(["variant", "dataset"]).agg(AUC_mean=("AUC", "mean"), AUC_sd=("AUC", "std"),
                                                  AP_mean=("AP", "mean"), AP_sd=("AP", "std")).reset_index()
    ms["AUC"] = [f"{a:.3f} ± {s:.3f}" for a, s in zip(ms.AUC_mean, ms.AUC_sd)]
    ms["AP"] = [f"{a:.3f} ± {s:.3f}" for a, s in zip(ms.AP_mean, ms.AP_sd)]
    t = ms.pivot(index="variant", columns="dataset", values=["AUC", "AP"]).loc[order]
    t.columns = [f"{d} {k}" for k, d in t.columns]
    t = t[[f"{d} {k}" for d in ("VF", "CGV", "GV") for k in ("AUC", "AP")]]
    L += [f"## 3. Mean ± sd over {len(SEEDS)} seeds", "", md(t), ""]
    dl = avg.merge(avg[avg.variant == "baseline"][["seed", "dataset", "AUC", "AP"]],
                   on=["seed", "dataset"], suffixes=("", "_b"))
    dl["dAUC"], dl["dAP"] = dl.AUC - dl.AUC_b, dl.AP - dl.AP_b
    dd = dl.groupby(["variant", "dataset"]).agg(mn=("dAUC", "min"), mx=("dAUC", "max"),
                                                 apmn=("dAP", "min")).reset_index()
    dd["AUROC change, min / max over seeds"] = [f"{a:+.3f} / {b:+.3f}" for a, b in zip(dd.mn, dd.mx)]
    t = dd.pivot(index="variant", columns="dataset",
                 values="AUROC change, min / max over seeds").loc[[v for v in order if v != "baseline"]]
    L += ["AUROC change vs the baseline of the same seed, smallest / largest over seeds:", "",
          md(t[["VF", "CGV", "GV"]]), ""]

    # 4. per generator, mean over seeds
    pm = pg.groupby(["dataset", "w", "generator", "variant"])["AUC"].mean().unstack("variant")
    keep = ["baseline", "dir LOBO"] + \
           [v for v in order if v.startswith("dir ") and "in-pool" not in v and v != "dir LOBO"]
    pm = pm[keep].reset_index()
    L += ["## 4. Per source, AUROC, mean over seeds", "",
          "`w` = 16 for 2 s windows, 8 for the 1 s generators.", "", md(pm.set_index(["dataset", "w", "generator"])), ""]
    one = pm[pm.w == 8]
    L += ["1 s generators only (mean over seeds):", "", md(one.set_index(["dataset", "generator"]).drop(columns="w")), ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["features", "eval"])
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--params", default=str(REPO_ROOT / "precomputed" / "stall_params_vatex_dino_v3.npz"))
    p.add_argument("--vf-root", default="D:/cache/stall_vf_wt")
    p.add_argument("--gv-dir", default="D:/cache/stall_genvideo_wt/cache/embeddings/genvideo")
    p.add_argument("--hf-dataset", default="OmerXYZ/comgenvid")
    args = p.parse_args(argv)
    if args.stage == "eval":
        run_eval(args)
        return
    P = Params(args.params)
    if args.dataset == "videofeedback":
        build_vf(Path(args.vf_root), P)
    elif args.dataset == "genvideo":
        build_gv(Path(args.gv_dir), P)
    elif args.dataset == "comgenvid":
        build_cgv(args.hf_dataset, P)
    else:
        raise SystemExit("--dataset is required for the features stage")


if __name__ == "__main__":
    main()
