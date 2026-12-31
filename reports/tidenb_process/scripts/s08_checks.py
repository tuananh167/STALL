"""Small checks quoted in the report (prediction P1, motion reference with TideNB, weakest generators).

Reads figdata/per_generator.csv, figdata/failure_per_generator.csv, figdata/scores.npz, cache/motion.npz.
Prints the numbers; writes figdata/motion_groups_tidenb.dat and figdata/deepaction_pairs2.dat for the plots.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = defaultdict(dict)
for r in csv.DictReader(open(ROOT / "figdata" / "per_generator.csv", encoding="utf-8")):
    A[(r["bench"], r["win"], r["generator"])][r["method"]] = float(r["auroc"])
keys = sorted(k for k in A if "crf" not in k[0])   # the 35 generators (compressed AEGIS copies left out)
assert len(keys) == 35

# P1: is the gain of Idea 1 over TideNB larger where the temporal branch of HardNB is weaker?
gap = np.array([A[k]["HardNB_spat"] - A[k]["HardNB_temp"] for k in keys])
g1 = np.array([A[k]["Idea1"] - A[k]["TideNB"] for k in keys])
rk = lambda x: np.argsort(np.argsort(x))
print(f"P1: Spearman(gap H_s-H_t, Idea1-TideNB) = {np.corrcoef(rk(gap), rk(g1))[0, 1]:+.3f} ; mean gain {g1.mean():+.4f}")
for name in ("WildScrape", "Sora", "kling", "MoonValley"):
    for k in keys:
        if k[2] == name and k[0] in ("GV", "AEGIS"):
            print(f"   {k[0]}/{name:10s} H_s-H_t {A[k]['HardNB_spat'] - A[k]['HardNB_temp']:+.3f}  Idea1-TideNB {A[k]['Idea1'] - A[k]['TideNB']:+.4f}"
                  f"  TideNB-K-TideNB {A[k]['TideNB-K'] - A[k]['TideNB']:+.4f}")
top = np.argsort(-gap)[:8]
print("   8 largest gaps: mean Idea1-TideNB", f"{g1[top].mean():+.4f}", "vs other 27", f"{np.delete(g1, top).mean():+.4f}")

# weakest generators and their values for the main methods
print("\nweakest by TideNB:")
for k in sorted(keys, key=lambda k: A[k]["TideNB"])[:10]:
    print(f"   {k[0]:6s} {k[2]:22s}", " ".join(f"{A[k][m]:.3f}" for m in ("STALL", "HardNB", "TideNB", "Idea1", "Idea2", "TideNB-K")))
for name in ("MoonValley",):
    for k in keys:
        if k[2] == name:
            print(f"   {k[0]:6s} {k[2]:22s}", " ".join(f"{A[k][m]:.3f}" for m in ("STALL", "HardNB", "TideNB", "Idea1", "Idea2", "TideNB-K")))

# motion of real / found / missed generated clips with TideNB as the reference detector
S = np.load(ROOT / "figdata" / "scores.npz")
M = np.load(ROOT / "cache" / "motion.npz")
REAL = {"VF": ["DiDeMo", "Panda70M"], "GV": ["MSR-VTT"], "CGV": ["MSVD"], "AEGIS": ["dvf", "youtube"],
        "GBPP": ["GenBusterPP_Real"], "GBMINI": ["GenBuster_Real"], "DA": ["Pexels"]}
GROUP = {"VF": "STALL", "GV": "STALL", "CGV": "STALL"}
res = defaultdict(lambda: defaultdict(list))
amot = []
for (b, w, g) in keys:
    rs = np.concatenate([S[f"{b}|{w}|{r}|TideNB"] for r in REAL[b]])
    fs = S[f"{b}|{w}|{g}|TideNB"]
    mr = np.concatenate([M[f"{b}|{w}|{r}|step"] for r in REAL[b]])
    mg = M[f"{b}|{w}|{g}|step"]
    missed = fs < np.median(rs)
    grp = GROUP.get(b, "heldout")
    for d in ("step", "drift"):
        mr_d = np.concatenate([M[f"{b}|{w}|{r}|{d}"] for r in REAL[b]])
        mg_d = M[f"{b}|{w}|{g}|{d}"]
        res[grp][d + "real"].append(np.median(mr_d)); res[grp][d + "found"].append(np.median(mg_d[~missed]))
        if missed.any():
            res[grp][d + "missed"].append(np.median(mg_d[missed]))
    amot.append((A[(b, w, g)]["TideNB"], (mr[:, None] > mg[None, :]).mean() + 0.5 * (mr[:, None] == mg[None, :]).mean()))
print("\nmotion step with TideNB as reference (missed = below the real median):")
lines = ["x group stat real found missed"]
x = 0
for d in ("step", "drift"):
    for grp in ("STALL", "heldout"):
        vals = [np.median(res[grp][d + c]) for c in ("real", "found", "missed")]
        print(f"   {d:5s} {grp:8s} real {vals[0]:.3f}  found {vals[1]:.3f}  missed {vals[2]:.3f}")
        lines.append(f"{x} {grp} {d} " + " ".join(f"{v:.3f}" for v in vals)); x += 1
(ROOT / "figdata" / "motion_groups_tidenb.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
am = np.array(amot)
print(f"   motion-only AUROC (low step = generated): mean {am[:, 1].mean():.3f} over {len(am)} generators;"
      f" corr with TideNB AUROC {np.corrcoef(am[:, 0], am[:, 1])[0, 1]:+.3f}")

# DeepAction prompt-matched pairs: paired win rates split by motion, for HardNB, TideNB and TideNB-K
short = {"BDAnimateDiffLightning": "AnimateDiff-L", "CogVideoX5B": "CogVideoX-5B", "RunwayML": "RunwayML",
         "Veo": "Veo", "VideoPoet": "VideoPoet"}
out = ["x gen moves_more hard_less hard_more tide_less tide_more full_less full_more hard_all tide_all full_all"]
for x, r in enumerate(csv.DictReader(open(ROOT / "figdata" / "deepaction_pairs.csv", encoding="utf-8"))):
    f = lambda k: float(r[k])
    out.append(f"{x} {short[r['gen']]} {f('share_gen_moves_more'):.3f} {f('pair_less_HardNB'):.3f} {f('pair_more_HardNB'):.3f} "
               f"{f('pair_less_TideNB'):.3f} {f('pair_more_TideNB'):.3f} {f('pair_less_TideNB-K'):.3f} {f('pair_more_TideNB-K'):.3f} "
               f"{f('pair_HardNB'):.3f} {f('pair_TideNB'):.3f} {f('pair_TideNB-K'):.3f}")
(ROOT / "figdata" / "deepaction_pairs2.dat").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\nDeepAction pairs (HardNB / TideNB / TideNB-K: all, less, more)")
print("\n".join(out))

# Spearman(score, step) inside each real source, with short labels for the plot
lab = {("AEGIS", "dvf"): "AEGIS-dvf", ("AEGIS", "youtube"): "AEGIS-YT", ("CGV", "MSVD"): "MSVD", ("DA", "Pexels"): "DA-Pexels",
       ("GBMINI", "GenBuster_Real"): "GBmini", ("GBPP", "GenBusterPP_Real"): "GB++", ("GV", "MSR-VTT"): "MSR-VTT",
       ("VF", "DiDeMo"): "DiDeMo", ("VF", "Panda70M"): "Panda70M"}
out = ["x src n STALL HardNB TideNB Idea1 Full"]
for x, r in enumerate(csv.DictReader(open(ROOT / "figdata" / "motion_corr.csv", encoding="utf-8"))):
    out.append(f"{x} {lab[(r['bench'], r['src'])]} {r['n']} " + " ".join(f"{float(r[m]):.3f}" for m in ("STALL", "HardNB", "TideNB", "Idea1", "TideNB-K")))
(ROOT / "figdata" / "motion_corr.dat").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\nSpearman(score, step) inside real sources")
print("\n".join(out))
