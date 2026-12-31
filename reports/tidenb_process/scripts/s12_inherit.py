"""Step 12: a TideNB that takes the ideas of HardNB and of TIDE-L24 (branch TideCoreDinoL24), in VATEX.

What each method brings. Everything is computed in the VATEX coordinates of STALL, as in TideNB.
  HardNB    two branches (clip mean, frame steps); energy on the minor band (H, H_t); max over steps;
            0.5 log + 0.5 log fusion.
  TIDE-L24  energy of the clip along the 120 Wan2.1 VAE shift directions of real Kinetics-400 clips,
            measured in the whole whitened space, not in a band.
  TideNB    mixes the two energies with equal weight (alpha = 0.5); both energies have trace 1.
TideNB uses the TIDE energy only in the spatial branch, and cuts it to the HardNB band.

Model TideNB-K (K = ke thua, "inherits"):
  S = 0.5 log(0.5 H + 0.5 T_full) + 0.5 log max_t (0.5 H_t + 0.5 T_t,full)
  T_full   = mean_i (ybar . d_i)^2 ,  d_i = unit(delta_i W_spat)   (1024 axes)
  T_t,full = mean_i (z_t  . e_i)^2 ,  e_i = unit(delta_i W_temp)   (1023 axes)
Idea 1 (from HardNB): the TIDE energy also in the temporal branch, cut to the HardNB bands as TideNB does.
Idea 2 (from TIDE-L24): the TIDE energy measured in the whole whitened space, spatial branch only.
TideNB-K = Idea 1 + Idea 2: both branches, whole space.
No constant is chosen here: alpha = 0.5 is TideNB's, the bands are HardNB's, the bank is TIDE's.

Decision rule: TideNB-K replaces TideNB if its macro AUROC over the 35 generators is higher than TideNB's
(the 95% paired bootstrap interval of the difference is reported with it).
Reference rows (not candidates): HardNB, TideNB, Idea 1, Idea 2, TIDE-L24 as released (Kinetics-400 whitening).
The energy file also holds the control energies used in step 2 of the report for TideNB-K: the spatial
bank delta^S (framewise - original) and five random banks, all in the whole whitened space.

Usage: python -X utf8 s12_inherit.py [--split all | dev | test]   (dev = 3 STALL benchmarks, test = 4 new)
Outputs: cache/s12_energies.npz (per clip, computed once), figdata/inherit_<split>.csv,
         figdata/inherit_boot_<split>.csv, figdata/inherit_scores.npz
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CACHE, DIFF_FLOOR, EPS, FIGDATA, HELDOUT_BENCH, PARAMS, STALL_BENCH, TIDEL24_DIR,  # noqa: E402
                    auroc, compression_groups, groups, recall_at_fpr)
from methods import (BAND_S, BAND_T, D_TB, D_TF, DELTA_S, DELTA_T, E_TB, W_S, W_T, bank_energy,  # noqa: E402
                     random_banks_full, temporal_max, unit_rows)

sys.path.insert(0, str(TIDEL24_DIR))
from tide_l24 import TIDEL24  # noqa: E402

P = np.load(PARAMS)
MU_S, MU_T = P["mu_spat"].astype(np.float64), P["mu_temp"].astype(np.float64)
E_TF = unit_rows(DELTA_T @ W_T)                      # [120, 1023] full-space temporal bank
D_SF = unit_rows(DELTA_S @ W_S)                      # control bank delta^S, whole space
E_SF = unit_rows(DELTA_S @ W_T)
RAND_FULL = random_banks_full()                      # five random banks, whole space
ENERGY_FILE = CACHE / "s12_energies.npz"
SHOW = ("HardNB", "TideNB", "TIDE-L24", "Idea1", "Idea2", "TideNB-K")
PAIRS = [("TideNB-K", "TideNB"), ("Idea1", "TideNB"), ("Idea2", "TideNB"), ("TideNB-K", "Idea1"),
         ("TideNB-K", "HardNB")]
EKEYS = ("H", "T_band", "T_full", "Ht", "Tt_band", "Tt_full", "zm", "L24", "T_full_ctrl", "Tt_full_ctrl") + tuple(
    f"{b}_rand{j}" for j in range(len(RAND_FULL)) for b in ("T_full", "Tt_full"))


def energies(X: np.ndarray, chunk: int = 64) -> dict:
    acc = {k: [] for k in EKEYS}
    l24 = TIDEL24(TIDEL24_DIR / "tide_l24_params.npz")
    for i in range(0, len(X), chunk):
        E = np.asarray(X[i:i + chunk], np.float64)
        ybar = ((E - MU_S) @ W_S).mean(1)
        de = E[:, 1:] - E[:, :-1]
        dn = np.linalg.norm(de, axis=-1)
        zm = dn <= DIFF_FLOOR
        Z = (de / np.where(zm, 1.0, dn)[..., None] - MU_T) @ W_T          # [B, T-1, 1023]
        Zb = Z[..., BAND_T]
        acc["H"].append(np.mean(ybar[:, BAND_S] ** 2, 1))
        acc["T_band"].append(bank_energy(ybar[:, BAND_S], D_TB))
        acc["T_full"].append(bank_energy(ybar, D_TF))
        acc["Ht"].append(np.mean(Zb ** 2, -1))
        acc["Tt_band"].append(bank_energy(Zb, E_TB))
        acc["Tt_full"].append(bank_energy(Z, E_TF))
        acc["zm"].append(zm)
        acc["L24"].append(l24.score_pooled(E.mean(1)))
        acc["T_full_ctrl"].append(bank_energy(ybar, D_SF))
        acc["Tt_full_ctrl"].append(bank_energy(Z, E_SF))
        for j, (Rs, Rt) in enumerate(RAND_FULL):
            acc[f"T_full_rand{j}"].append(bank_energy(ybar, Rs))
            acc[f"Tt_full_rand{j}"].append(bank_energy(Z, Rt))
    return {k: np.concatenate(v) for k, v in acc.items()}


def compute_energies():
    out, meta = {}, []
    for bench, win, src, is_real, X, _ in itertools.chain(groups(), compression_groups()):
        e = energies(X)
        for k, v in e.items():
            out[f"{bench}|{win}|{src}|{k}"] = v
        meta.append((bench, win, src, is_real, len(X)))
        print(f"  {bench:6s} {win} {src:24s} n={len(X)}", flush=True)
    np.savez_compressed(ENERGY_FILE, **out, _meta=np.array([f"{b}|{w}|{s}|{int(r)}|{n}" for b, w, s, r, n in meta]))


def scores(e: dict) -> dict:
    zm = e["zm"]
    H, Tb, Tf = e["H"], e["T_band"], e["T_full"]
    Ht, Ttb, Ttf = e["Ht"], e["Tt_band"], e["Tt_full"]
    lt_H = temporal_max(Ht, zm)
    S = {
        "HardNB": 0.5 * np.log(H + EPS) + 0.5 * lt_H,
        "TideNB": 0.5 * np.log(0.5 * H + 0.5 * Tb + EPS) + 0.5 * lt_H,
        "TIDE-L24": e["L24"],
        "Idea1": 0.5 * np.log(0.5 * H + 0.5 * Tb + EPS) + 0.5 * temporal_max(0.5 * Ht + 0.5 * Ttb, zm),
        "Idea2": 0.5 * np.log(0.5 * H + 0.5 * Tf + EPS) + 0.5 * lt_H,
        "TideNB-K": 0.5 * np.log(0.5 * H + 0.5 * Tf + EPS) + 0.5 * temporal_max(0.5 * Ht + 0.5 * Ttf, zm),
    }
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("all", "dev", "test"), default="all")
    ap.add_argument("--n-boot", type=int, default=500)
    args = ap.parse_args()
    if not ENERGY_FILE.exists():
        print("computing energies from the raw embeddings (once)")
        compute_energies()
    Z = np.load(ENERGY_FILE)
    meta = [m.split("|") for m in Z["_meta"]]
    S, info = {}, {}
    for b, w, s, r, n in meta:
        e = {k: Z[f"{b}|{w}|{s}|{k}"] for k in EKEYS}
        S[(b, w, s)] = scores(e)
        info[(b, w, s)] = dict(is_real=r == "1", n=int(n))
    np.savez_compressed(FIGDATA / "inherit_scores.npz",
                        **{f"{b}|{w}|{s}|{m}": v for (b, w, s), d in S.items() for m, v in d.items()})

    # check against the scores of step 2 (same formulas for HardNB, TideNB and Idea 1)
    old = np.load(FIGDATA / "scores.npz")
    dmax = max(float(np.max(np.abs(S[k][m] - old[f"{k[0]}|{k[1]}|{k[2]}|{o}"])))
               for k in S for m, o in (("HardNB", "HardNB"), ("TideNB", "TideNB"), ("Idea1", "Idea1")))
    print(f"largest difference with step 2 scores (HardNB, TideNB, Idea1): {dmax:.2e}")

    benches = {"dev": STALL_BENCH, "test": HELDOUT_BENCH, "all": STALL_BENCH + HELDOUT_BENCH}[args.split]
    pools = defaultdict(list)
    gens = []
    for k, i in info.items():
        if k[0] not in benches:
            continue
        (pools[k[:2]].append(k) if i["is_real"] else gens.append(k))
    gens.sort()
    methods = list(next(iter(S.values())).keys())
    real = {pk: {m: np.concatenate([S[k][m] for k in ks]) for m in methods} for pk, ks in pools.items()}

    rows = []
    for k in gens:
        for m in methods:
            f, r = S[k][m], real[k[:2]][m]
            rows.append(dict(bench=k[0], win=k[1], generator=k[2], method=m, auroc=auroc(f, r), r1=recall_at_fpr(f, r)))
    with open(FIGDATA / f"inherit_{args.split}.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    lut = {(r["bench"], r["win"], r["generator"], r["method"]): r for r in rows}

    print(f"\nsplit = {args.split}: {len(gens)} generators from {', '.join(benches)}")
    print(f"{'method':10s}" + "".join(f"{b:>9s}" for b in benches) + f"{'macro':>9s}{'R@1%':>8s}{'wins/TideNB':>13s}")
    macro = {}
    for m in SHOW:
        line = f"{m:10s}"
        for b in benches:
            line += f"{np.mean([lut[(*k, m)]['auroc'] for k in gens if k[0] == b]):9.4f}"
        macro[m] = float(np.mean([lut[(*k, m)]["auroc"] for k in gens]))
        r1 = float(np.mean([lut[(*k, m)]["r1"] for k in gens]))
        wins = sum(lut[(*k, m)]["auroc"] > lut[(*k, "TideNB")]["auroc"] for k in gens)
        print(line + f"{macro[m]:9.4f}{100 * r1:8.1f}{wins:>9d}/{len(gens)}")

    rng = np.random.default_rng(0)
    D = {p: np.zeros(args.n_boot) for p in PAIRS}
    for bi in range(args.n_boot):
        ridx = {pk: rng.integers(0, len(real[pk]["TideNB"]), len(real[pk]["TideNB"])) for pk in pools}
        acc = {p: [] for p in PAIRS}
        for k in gens:
            fi = rng.integers(0, info[k]["n"], info[k]["n"])
            ri = ridx[k[:2]]
            a = {m: auroc(S[k][m][fi], real[k[:2]][m][ri]) for m in {x for p in PAIRS for x in p}}
            for p in PAIRS:
                acc[p].append(a[p[0]] - a[p[1]])
        for p in PAIRS:
            D[p][bi] = np.mean(acc[p])
    brows = []
    print()
    for p in PAIRS:
        lo, hi = np.percentile(D[p], [2.5, 97.5])
        est = macro[p[0]] - macro[p[1]]
        brows.append(dict(method=p[0], ref=p[1], delta=est, lo=float(lo), hi=float(hi)))
        print(f"boot {args.split}: {p[0]:7s} - {p[1]:7s} {est:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    with open(FIGDATA / f"inherit_boot_{args.split}.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(brows[0].keys()))
        wr.writeheader(); wr.writerows(brows)

    if args.split == "all":
        b = [r for r in brows if r["method"] == "TideNB-K" and r["ref"] == "TideNB"][0]
        chosen = "TideNB-K" if macro["TideNB-K"] > macro["TideNB"] else "TideNB"
        print(f"decision: macro TideNB-K {macro['TideNB-K']:.4f} vs TideNB {macro['TideNB']:.4f} "
              f"(interval [{b['lo']:+.4f}, {b['hi']:+.4f}]) -> keep {chosen}")
        (FIGDATA / "inherit_decision.txt").write_text(chosen + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
