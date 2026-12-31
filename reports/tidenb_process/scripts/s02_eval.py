"""Step 2: score every clip with every detector, then per-generator and macro AUROC, R@1%FPR,
paired bootstrap of the main differences, and the real-vs-real shift check.

Outputs (figdata/):
  scores.npz            per-clip scores per group (for the failure analysis)
  per_generator.csv     bench, win, generator, n_real, n_fake, method, auroc, r1
  macro.csv             macro AUROC / R@1% per benchmark, STALL benchmarks, held-out, all 35
  bootstrap.csv         macro dAUROC with 95% interval (500 paired clip-level resamples)
  real_shift.csv        |AUROC - 0.5| for every pair of 2 s real sources
"""
from __future__ import annotations

import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH, FIGDATA, HELDOUT_BENCH, STALL_BENCH, auroc, recall_at_fpr  # noqa: E402
from methods import index, load_group, random_banks, score_all  # noqa: E402

MAIN = ["STALL", "HardNB", "TideNB", "TideNB_spatctrl", "TideNB_fullspace",
        "HardNB+TIDEtemp", "TideNB_full", "TideNB_full_spatctrl",
        "Idea1", "Idea2", "TideNB-K", "HardNB+TIDEfull_temp", "TideNB-K_spatctrl", "TIDE-L24",
        "Kalpha0.0", "Kalpha0.25", "Kalpha0.75", "Kalpha1.0",
        "HardNB_spat", "TideNB_spat", "TIDE_spat_only", "HardNB_temp", "TIDE_temp_only",
        "K_spat", "K_temp", "TIDEfull_spat_only", "TIDEfull_temp_only", "Q_temp"]
PAIRS = [("HardNB", "STALL"), ("TideNB", "HardNB"), ("TideNB", "STALL"),
         ("HardNB+TIDEtemp", "HardNB"), ("TideNB_full", "HardNB"),
         ("TideNB_spat", "HardNB_spat"), ("TideNB_full_spatctrl", "TideNB_full"),
         ("Idea1", "TideNB"), ("Idea2", "TideNB"), ("TideNB-K", "TideNB"), ("TideNB-K", "Idea1"),
         ("TideNB-K", "Idea2"), ("TideNB-K", "HardNB"), ("TideNB-K", "STALL"), ("TideNB-K_spatctrl", "TideNB-K"),
         ("K_spat", "TideNB_spat"), ("K_temp", "HardNB_temp")]
N_RAND = 5


def main(n_boot: int = 500):
    FIGDATA.mkdir(exist_ok=True)
    idx = index()
    rb = random_banks(N_RAND)
    S = {}        # (bench, win, src) -> dict(method -> scores)
    meta = {}
    for e in idx:
        key = (e["bench"], e["win"], e["src"])
        g = load_group(e["file"])
        sc = score_all(g, rb, key=key)
        S[key] = {k: v for k, v in sc.items() if not k.startswith("_")}
        meta[key] = dict(is_real=e["is_real"], n=e["n"])
    methods = list(next(iter(S.values())).keys())
    np.savez_compressed(FIGDATA / "scores.npz", **{f"{b}|{w}|{s}|{m}": v for (b, w, s), d in S.items() for m, v in d.items()})

    # pools: reals of the same benchmark and window
    pools = defaultdict(list)
    gens = []
    for key, mt in meta.items():
        (pools[key[:2]].append(key) if mt["is_real"] else gens.append(key))
    real_pool = {pk: {m: np.concatenate([S[k][m] for k in ks]) for m in methods} for pk, ks in pools.items()}

    rows = []
    for key in sorted(gens):
        pk = key[:2]
        for m in methods:
            f, r = S[key][m], real_pool[pk][m]
            rows.append(dict(bench=key[0], win=key[1], generator=key[2], n_real=len(r), n_fake=len(f),
                             method=m, auroc=auroc(f, r), r1=recall_at_fpr(f, r, 0.01)))
    with open(FIGDATA / "per_generator.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # macro
    def sel(bset):
        return [k for k in gens if k[0] in bset]
    groups_macro = {b: sel({b}) for b in sorted({k[0] for k in gens})}
    groups_macro["STALL_bench"] = sel(set(STALL_BENCH))
    groups_macro["heldout"] = sel(set(HELDOUT_BENCH))
    groups_macro["all35"] = sel(set(STALL_BENCH) | set(HELDOUT_BENCH))
    lut = {(r["bench"], r["win"], r["generator"], r["method"]): r for r in rows}
    mrows = []
    for gname, ks in groups_macro.items():
        for m in methods:
            a = [lut[(k[0], k[1], k[2], m)]["auroc"] for k in ks]
            r1 = [lut[(k[0], k[1], k[2], m)]["r1"] for k in ks]
            mrows.append(dict(group=gname, n_gen=len(ks), method=m, auroc=float(np.mean(a)), r1=float(np.mean(r1))))
    with open(FIGDATA / "macro.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mrows[0].keys()))
        w.writeheader(); w.writerows(mrows)
    show = ([m for m in MAIN] + [f"rand{j}_TideNB" for j in range(N_RAND)] + [f"rand{j}_TideNB_full" for j in range(N_RAND)]
            + [f"rand{j}_TideNB-K" for j in range(N_RAND)])
    print(f"{'method':24s}" + "".join(f"{g:>12s}" for g in groups_macro))
    for m in show:
        line = f"{m:24s}"
        for gname in groups_macro:
            v = [r for r in mrows if r["group"] == gname and r["method"] == m][0]["auroc"]
            line += f"{v:12.4f}"
        print(line)

    # paired clip-level bootstrap of macro AUROC differences; the generators of a benchmark share
    # the resampled reals (as in the HardNB paper)
    rng = np.random.default_rng(0)
    brows = []
    for gname in ("all35", "STALL_bench", "heldout"):
        ks = groups_macro[gname]
        D = {p: np.zeros(n_boot) for p in PAIRS}
        for b in range(n_boot):
            ridx = {pk: rng.integers(0, len(real_pool[pk]["HardNB"]), len(real_pool[pk]["HardNB"])) for pk in {k[:2] for k in ks}}
            acc = {p: [] for p in PAIRS}
            for k in ks:
                fi = rng.integers(0, meta[k]["n"], meta[k]["n"])
                ri = ridx[k[:2]]
                cache = {}
                for p in PAIRS:
                    for m in p:
                        if m not in cache:
                            cache[m] = auroc(S[k][m][fi], real_pool[k[:2]][m][ri])
                    acc[p].append(cache[p[0]] - cache[p[1]])
            for p in PAIRS:
                D[p][b] = np.mean(acc[p])
        for p in PAIRS:
            est = np.mean([lut[(k[0], k[1], k[2], p[0])]["auroc"] - lut[(k[0], k[1], k[2], p[1])]["auroc"] for k in ks])
            lo, hi = np.percentile(D[p], [2.5, 97.5])
            brows.append(dict(group=gname, method=p[0], ref=p[1], delta=float(est), lo=float(lo), hi=float(hi),
                              p_le0=float((D[p] <= 0).mean())))
            print(f"boot {gname:12s} {p[0]:22s} - {p[1]:14s} {est:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    with open(FIGDATA / "bootstrap.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(brows[0].keys()))
        w.writeheader(); w.writerows(brows)

    # real-vs-real shift: every pair of 2 s real sources (lower = fewer false alarms from source change)
    reals2 = [k for k, mt in meta.items() if mt["is_real"] and k[1] == "2s" and not k[0].startswith("AEGIScrf")]
    srows = []
    SHIFT = ("STALL", "HardNB", "TideNB", "Idea1", "Idea2", "TideNB-K")
    for a, b in itertools.combinations(sorted(reals2), 2):
        for m in SHIFT:
            srows.append(dict(a=f"{a[0]}/{a[2]}", b=f"{b[0]}/{b[2]}", method=m, dev=abs(auroc(S[a][m], S[b][m]) - 0.5)))
    with open(FIGDATA / "real_shift.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(srows[0].keys()))
        w.writeheader(); w.writerows(srows)
    for m in SHIFT:
        d = [r["dev"] for r in srows if r["method"] == m]
        print(f"real shift {m:18s} mean|AUC-0.5| over {len(d)} pairs = {np.mean(d):.4f}")


if __name__ == "__main__":
    main()
