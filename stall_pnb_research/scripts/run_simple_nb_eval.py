"""
Evaluate simplified Normal-Bundle scores (src/simple_nb.py) against STALL B0 and Step-1 w^N.

Same script for the local cached benchmarks and for new datasets on Kaggle, so numbers are comparable.

Local (ComGenVID 2s + VideoFeedback 2s/1s caches already in this repo):
    python stall_pnb_research/scripts/run_simple_nb_eval.py --preset local

New dataset on Kaggle — give embeddings, not videos (extract with the repo's STALL pipeline first:
src/video_index.py -> src/dataset_utils.py prefill_emb_cache, DINOv3 ViT-L/16 L24 CLS, 8 fps, 2 s window):
    # (a) folder of per-video .pt tensors [T,1024]:  <root>/real/<source>/*.pt  and  <root>/<anything-else>/<generator>/*.pt
    python run_simple_nb_eval.py --pt-root /kaggle/working/emb_2s --dataset GenVideo --out /kaggle/working/simple_nb_GenVideo
    # (b) one npz with X [N,T,1024] float32, src [N] (source/generator name), is_real [N] bool
    python run_simple_nb_eval.py --npz /kaggle/working/genvideo_2s.npz --dataset GenVideo --out ...

Outputs (in --out):
    per_generator.csv   dataset, generator, n_real, n_fake, method, auroc, ap_fake, r_at_1fpr, r_at_5fpr
    macro.csv           macro over generators per dataset and over all generators
    bootstrap.csv       macro dAUROC (method - reference) with 95% CI, paired clip-level bootstrap (1000x)
    real_shift.csv      |AUROC - 0.5| between every pair of real sources with the same clip length (Gate 2)
    run_info.json       k_lo / k_cliff actually used, counts, params hash
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "src"))
from simple_nb import SimpleNB, ap_fake, auroc, paired_bootstrap_delta, recall_at_fpr  # noqa: E402

REPO = HERE.parents[2]
MAIN = ["B0", "Step1_wN", "Uniform_log", "HardNB_0.99", "HardNBall_0.99", "SPE_0.99", "SPErel_0.99"]
BOOT = [("HardNB_0.99", "Step1_wN"), ("SPE_0.99", "Step1_wN"), ("SPErel_0.99", "Step1_wN"),
        ("HardNBall_0.99", "Step1_wN"), ("Uniform_log", "Step1_wN"),
        ("Step1_wN", "B0"), ("SPE_0.99", "B0"), ("HardNB_0.99", "B0")]


# ----------------------------------------------------------------------------- loading

def load_pt(path: str) -> np.ndarray:
    """Plain float32 tensor saved with torch.save; read without torch when possible."""
    try:
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if n.endswith("data/0")][0]
            return np.frombuffer(z.read(name), dtype=np.float32).reshape(-1, 1024).copy()
    except Exception:
        import torch  # fallback for other serialisations
        return torch.load(path, map_location="cpu").float().numpy().reshape(-1, 1024)


def load_dir(d: Path, workers=16) -> np.ndarray:
    files = sorted(str(d / f) for f in os.listdir(d) if f.endswith(".pt"))
    with ThreadPoolExecutor(workers) as ex:
        arrs = list(ex.map(load_pt, files))
    T = min(a.shape[0] for a in arrs)
    return np.stack([a[:T] for a in arrs])


def groups_from_pt_root(root: Path, dataset: str):
    """Yield (dataset, source, is_real, X)."""
    for top in sorted(p for p in root.iterdir() if p.is_dir()):
        is_real = top.name.lower() == "real"
        for src in sorted(p for p in top.iterdir() if p.is_dir()):
            X = load_dir(src)
            print(f"  {dataset}/{top.name}/{src.name}: {X.shape}", flush=True)
            yield dataset, src.name, is_real, X


def groups_from_npz(path: Path, dataset: str):
    d = np.load(path, allow_pickle=True)
    X, src, real = d["X"], d["src"].astype(str), d["is_real"].astype(bool)
    for s in sorted(set(src)):
        m = src == s
        yield dataset, s, bool(real[m][0]), X[m]


def groups_local():
    cgv = np.load(REPO / "stall_pnb_research" / "cache_local" / "cgv_2s.npz")
    for s in ["MSVD", "Sora", "VEO3"]:
        yield "CGV", s, s == "MSVD", cgv["X"][cgv["src"] == s]
    for dur, ds in (("2s", "VF2s"), ("1s", "VF1s")):
        root = REPO / f"embeddings_{dur}"
        yield from groups_from_pt_root(root, ds)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["local"], default=None)
    ap.add_argument("--pt-root", action="append", default=[],
                    help="NAME=PATH (repeatable). PATH/real/<src>/*.pt are real; every other top folder is fake.")
    ap.add_argument("--npz", action="append", default=[], help="NAME=PATH (repeatable), keys X, src, is_real")
    ap.add_argument("--dataset", default="NEW", help="name used when NAME= is omitted")
    ap.add_argument("--params", type=Path, default=REPO / "precomputed" / "stall_params_vatex_dino_v3.npz")
    ap.add_argument("--out", type=Path, default=REPO / "stall_pnb_research" / "results" / "simple_nb")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    params = dict(np.load(a.params))
    model = SimpleNB(params)
    print("k info:", model.info, flush=True)

    def split(spec):
        name, _, path = spec.rpartition("=")
        return (name or a.dataset), Path(path)

    def chain():
        if a.preset == "local":
            yield from groups_local()
        for spec in a.pt_root:
            yield from groups_from_pt_root(*reversed(split(spec)))
        for spec in a.npz:
            yield from groups_from_npz(*reversed(split(spec)))

    if not (a.preset or a.pt_root or a.npz):
        raise SystemExit("give --preset local and/or --pt-root NAME=PATH and/or --npz NAME=PATH")
    it = chain()

    # score every group once; keep only per-clip scores
    G = {}  # (dataset, source) -> dict(is_real, T, n, S)
    for ds, src, is_real, X in it:
        en = model.energies(X)
        G[(ds, src)] = dict(is_real=is_real, T=int(X.shape[1]), n=len(X), S=model.scores(en))
        del X, en

    methods = list(next(iter(G.values()))["S"].keys())
    rows, per_ds = [], {}
    pairs = []  # (ds, gen, fake_scores_dict, real_scores_dict)
    for ds in sorted({k[0] for k in G}):
        reals = [v for k, v in G.items() if k[0] == ds and v["is_real"]]
        if not reals:
            print(f"!! {ds}: no real source, skipped"); continue
        Rpool = {m: np.concatenate([r["S"][m] for r in reals]) for m in methods}
        for (d2, gen), v in sorted(G.items()):
            if d2 != ds or v["is_real"]:
                continue
            pairs.append((ds, gen, v["S"], Rpool))
            for m in methods:
                f, r = v["S"][m], Rpool[m]
                rows.append(dict(dataset=ds, generator=gen, n_real=len(r), n_fake=len(f), method=m,
                                 auroc=auroc(f, r), ap_fake=ap_fake(f, r),
                                 r_at_1fpr=recall_at_fpr(f, r, 0.01), r_at_5fpr=recall_at_fpr(f, r, 0.05)))

    def write(name, rr):
        if not rr:
            print(f"  ({name}: nothing to write)")
            return
        with open(a.out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0].keys())); w.writeheader(); w.writerows(rr)

    write("per_generator.csv", rows)

    # macro
    macro = []
    for scope in sorted({r["dataset"] for r in rows}) + ["ALL"]:
        for m in methods:
            sel = [r for r in rows if r["method"] == m and (scope == "ALL" or r["dataset"] == scope)]
            if not sel:
                continue
            macro.append(dict(scope=scope, method=m, n_gen=len(sel),
                              **{k: float(np.mean([r[k] for r in sel])) for k in ("auroc", "ap_fake", "r_at_1fpr", "r_at_5fpr")}))
    write("macro.csv", macro)

    # bootstrap (macro over all generators of this run)
    boot = []
    for m, ref in BOOT:
        if not pairs or m not in methods or ref not in methods:
            continue
        mean, lo, hi, p = paired_bootstrap_delta([p[2][m] for p in pairs], [p[3][m] for p in pairs],
                                                 [p[2][ref] for p in pairs], [p[3][ref] for p in pairs], n_boot=a.n_boot)
        wins = sum(auroc(p[2][m], p[3][m]) > auroc(p[2][ref], p[3][ref]) for p in pairs)
        boot.append(dict(method=m, reference=ref, n_gen=len(pairs), d_macro_auroc=mean, ci_lo=lo, ci_hi=hi,
                         p_two_sided=p, wins=wins))
        print(f"  {m:>16s} vs {ref:<9s}: {mean:+.4f} [{lo:+.4f},{hi:+.4f}] wins {wins}/{len(pairs)}", flush=True)
    write("bootstrap.csv", boot)

    # Gate 2: real-vs-real
    shift = []
    real_keys = [k for k, v in G.items() if v["is_real"]]
    for i in range(len(real_keys)):
        for j in range(i + 1, len(real_keys)):
            A, B = G[real_keys[i]], G[real_keys[j]]
            if A["T"] != B["T"] or real_keys[i][1] == real_keys[j][1]:
                continue
            row = dict(a=f"{real_keys[i][0]}/{real_keys[i][1]}", b=f"{real_keys[j][0]}/{real_keys[j][1]}", T=A["T"])
            for m in MAIN:
                row[m] = abs(auroc(A["S"][m], B["S"][m]) - 0.5)
            shift.append(row)
    if shift:
        write("real_shift.csv", shift)

    info = dict(model.info, groups={f"{k[0]}/{k[1]}": dict(n=v["n"], T=v["T"], is_real=v["is_real"]) for k, v in G.items()},
                params_sha256=hashlib.sha256(Path(a.params).read_bytes()).hexdigest())
    (a.out / "run_info.json").write_text(json.dumps(info, indent=2))
    print("written to", a.out)


if __name__ == "__main__":
    main()
