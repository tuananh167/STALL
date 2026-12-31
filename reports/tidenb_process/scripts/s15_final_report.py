"""Numbers and plot data for the report in its final layout:
step 1 rebuilds STALL (DINOv3; ResNet-18 and MobileNetV3 from the Kaggle notebook in kaggle_backbones/),
step 2 looks at the failure cases of STALL, steps 3 and 4 state and test HardNB, TIDE-L24 and their merge TideNB.

Reads figdata/{per_generator.csv, macro.csv, deepaction_pairs.csv, demo_clips.csv, motion_corr.csv, real_shift.csv,
failure_per_generator.csv}, figdata/scores.npz, cache/{s12_energies.npz, motion.npz}, the feature cache and
kaggle_backbones/*.csv.  Writes figdata/final_*.dat|csv, report/tex/tab_pergen.tex, report/tex/tab_backbones.tex
and prints every number the report quotes.

Score keys used in the scripts and their names in the report
  STALL, HardNB, TIDE-L24                     as in the report
  TideNB-K                                    TideNB, the merge of HardNB and TIDE-L24
  Idea2                                       HardNB + TIDE energy in the spatial branch only (part of the merge)
  HardNB+TIDEfull_temp                        HardNB + TIDE energy in the temporal branch only (part of the merge)
  Idea1                                       TideNB with the TIDE directions cut to the HardNB bands (control)
  TideNB-K_spatctrl                           TideNB with the control bank delta^S (control)
  rand{j}_TideNB-K                            TideNB with 120 random unit directions, 5 draws (control)
  HardNB_spat, K_spat, TIDEfull_spat_only     spatial branch alone: H, (H + T~)/2, T~
  HardNB_temp, K_temp, TIDEfull_temp_only     temporal branch alone: H_t, (H_t + T~_t)/2, T~_t
  Kalpha{a}                                   TideNB formula with mixing weight a (alpha = 0.5 is TideNB-K)

Run:  python -X utf8 scripts/s15_final_report.py > cache/s15.log   (needs TIDENB_DIR, see README)
"""
from __future__ import annotations

import csv
import itertools
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, FIGDATA, HELDOUT_BENCH, ROOT, STALL_BENCH, auroc  # noqa: E402
from methods import BAND_S, BAND_T, CAL_S, CAL_T, DELTA_T, W_S, W_T, index, unit_rows  # noqa: E402

N_BOOT = 500
KB = ROOT / "kaggle_backbones"
BENCHES = ("VF", "GV", "CGV", "AEGIS", "GBPP", "GBMINI", "DA")
NICE = {"VF": "VideoFeedback", "GV": "GenVideo", "CGV": "ComGenVID", "AEGIS": "AEGIS", "GBPP": "GenBuster++",
        "GBMINI": "GenBuster-200K", "DA": "DeepAction"}
GROUPS = ("STALL_bench", "heldout", "all35")
MAIN = ["STALL", "HardNB", "TIDE-L24", "TideNB-K"]
PARTS = ["Idea2", "HardNB+TIDEfull_temp"]
CONTROLS = ["Idea1", "TideNB-K_spatctrl"] + [f"rand{j}_TideNB-K" for j in range(5)]
SINGLE = ["HardNB_spat", "K_spat", "TIDEfull_spat_only", "TIDE_spat_only",
          "HardNB_temp", "K_temp", "TIDEfull_temp_only", "TIDE_temp_only"]
REAL = {"VF": ["DiDeMo", "Panda70M"], "GV": ["MSR-VTT"], "CGV": ["MSVD"], "AEGIS": ["dvf", "youtube"],
        "GBPP": ["GenBusterPP_Real"], "GBMINI": ["GenBuster_Real"], "DA": ["Pexels"]}
PREFIX = {"VF": "VF", "GV": "GV", "CGV": "CGV", "AEGIS": "AEGIS", "GBPP": "GB++", "GBMINI": "GBm", "DA": "DA"}
SHORT = {"GenBusterPP_Mix": "Mix", "Show_1": "Show-1", "BDAnimateDiffLightning": "AnimDiff-L"}


def col(m: str) -> str:
    return m.replace("+", "p").replace("-", "")


def lab(k) -> str:
    g = k[2].replace(" ", "_")
    return f"{PREFIX[k[0]]}:{SHORT.get(g, g)}"


def spear(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def gmean(x) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(x, np.float64)))))


def smooth(x, w=25):
    k = np.ones(w) / w
    return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def f3(x: float) -> str:
    return f"{x:.3f}"


def bold_row(vals) -> list[str]:
    best = max(f3(v) for v in vals)
    return [("\\textbf{" + f3(v) + "}") if f3(v) == best else f3(v) for v in vals]


# ----------------------------------------------------------------------------------------- inputs
A, R1 = defaultdict(dict), defaultdict(dict)
for r in csv.DictReader(open(FIGDATA / "per_generator.csv", encoding="utf-8")):
    k = (r["bench"], r["win"], r["generator"])
    A[k][r["method"]] = float(r["auroc"])
    R1[k][r["method"]] = float(r["r1"])
M = {(r["group"], r["method"]): (float(r["auroc"]), float(r["r1"]))
     for r in csv.DictReader(open(FIGDATA / "macro.csv", encoding="utf-8"))}
gens = sorted(k for k in A if not k[0].startswith("AEGIScrf"))
assert len(gens) == 35
GI = {k: i for i, k in enumerate(gens)}
in_group = {"all35": np.ones(35, bool),
            "STALL_bench": np.array([k[0] in STALL_BENCH for k in gens]),
            "heldout": np.array([k[0] in HELDOUT_BENCH for k in gens])}
SC = np.load(FIGDATA / "scores.npz")
MO = np.load(CACHE / "motion.npz")
EN = np.load(CACHE / "s12_energies.npz")
IDX = index()
FILE = {(e["bench"], e["win"], e["src"]): e["file"] for e in IDX}
POOL = defaultdict(list)                         # reals of the same benchmark and window, index order (as s02)
for e in IDX:
    if e["is_real"]:
        POOL[(e["bench"], e["win"])].append(e["src"])


def sc(key, m):
    return SC[f"{key[0]}|{key[1]}|{key[2]}|{m}"].astype(np.float64)


def real_sc(bw, m):
    return np.concatenate([SC[f"{bw[0]}|{bw[1]}|{s}|{m}"] for s in POOL[bw]]).astype(np.float64)


def en(key, name):
    return EN[f"{key[0]}|{key[1]}|{key[2]}|{name}"].astype(np.float64)


def section(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


# ----------------------------------------------------------------------------------------- 1. macro tables
section("1. macro AUROC / R@1% per benchmark and group")
SHOWM = MAIN + PARTS + CONTROLS + ["Kalpha0.0", "Kalpha0.25", "Kalpha0.75", "Kalpha1.0"] + SINGLE
print(f"{'method':24s}" + "".join(f"{b:>8s}" for b in BENCHES) + "".join(f"{g:>12s}" for g in GROUPS) + "   R@1%:" + "".join(f"{g:>12s}" for g in GROUPS))
for m in SHOWM:
    print(f"{m:24s}" + "".join(f"{M[(b, m)][0]:8.3f}" for b in BENCHES) + "".join(f"{M[(g, m)][0]:12.4f}" for g in GROUPS)
          + "       " + "".join(f"{100 * M[(g, m)][1]:12.1f}" for g in GROUPS))
for m in ["rand{}_TideNB-K"]:
    v = [M[("all35", m.format(j))][0] for j in range(5)]
    print("random banks, TideNB formula, all35: %.3f .. %.3f" % (min(v), max(v)))
    for g in ("STALL_bench", "heldout", "AEGIS"):
        v = [M[(g, m.format(j))][0] for j in range(5)]
        print(f"   {g}: {min(v):.3f} .. {max(v):.3f}")

# ----------------------------------------------------------------------------------------- 2. win counts
section("2. per-generator wins (35 generators)")


def wins(a, b):
    d = np.array([A[k][a] - A[k][b] for k in gens])
    lo, hi = gens[int(np.argmin(d))], gens[int(np.argmax(d))]
    print(f"{a:22s} vs {b:22s}: wins {int((d > 0).sum()):2d}/35  mean {d.mean():+.4f}  min {d.min():+.4f} "
          f"({lo[0]}/{lo[2]})  max {d.max():+.4f} ({hi[0]}/{hi[2]})")
    return d


for a, b in (("HardNB", "STALL"), ("TIDE-L24", "STALL"), ("TIDE-L24", "HardNB"), ("TideNB-K", "HardNB"),
             ("TideNB-K", "TIDE-L24"), ("TideNB-K", "STALL"), ("Idea2", "HardNB"), ("HardNB+TIDEfull_temp", "HardNB"),
             ("TideNB-K", "Idea2"), ("TideNB-K", "HardNB+TIDEfull_temp"), ("HardNB+TIDEfull_temp", "Idea2"),
             ("TideNB-K", "Idea1"), ("TideNB-K", "TideNB-K_spatctrl")):
    wins(a, b)
d = np.array([A[k]["HardNB"] - A[k]["STALL"] for k in gens])
print("HardNB below STALL at:", [(k[0], k[2], round(A[k]["STALL"], 3), round(A[k]["HardNB"], 3)) for k, x in zip(gens, d) if x < 0])
d = np.array([A[k]["TIDE-L24"] - A[k]["HardNB"] for k in gens])
print("TIDE-L24 above HardNB at:", [(k[0], k[2], round(A[k]["HardNB"], 3), round(A[k]["TIDE-L24"], 3)) for k, x in zip(gens, d) if x > 0])
d = np.array([A[k]["TIDE-L24"] - A[k]["STALL"] for k in gens])
print("TIDE-L24 below STALL at:", [(k[0], k[2], round(A[k]["STALL"], 3), round(A[k]["TIDE-L24"], 3)) for k, x in zip(gens, d) if x < 0])
print("TideNB below TIDE-L24 at:", [(k[0], k[2], round(A[k]["TIDE-L24"], 4), round(A[k]["TideNB-K"], 4)) for k in gens if A[k]["TideNB-K"] < A[k]["TIDE-L24"]])
print("TideNB below HardNB+TIDE temporal at:", [(k[0], k[2], round(A[k]["HardNB+TIDEfull_temp"], 4), round(A[k]["TideNB-K"], 4)) for k in gens if A[k]["TideNB-K"] < A[k]["HardNB+TIDEfull_temp"]])
for m in MAIN + PARTS:
    print(f"AUROC < 0.5 with {m:22s}:", [(k[0], k[2], round(A[k][m], 3)) for k in gens if A[k][m] < 0.5])
# prediction check: is the gain of the TIDE energy in the temporal branch larger where HardNB's temporal branch is weak?
gap = np.array([A[k]["HardNB_spat"] - A[k]["HardNB_temp"] for k in gens])
for a, b in (("HardNB+TIDEfull_temp", "HardNB"), ("TideNB-K", "HardNB"), ("K_temp", "HardNB_temp")):
    gain = np.array([A[k][a] - A[k][b] for k in gens])
    top = np.argsort(-gap)[:8]
    rest = np.setdiff1d(np.arange(35), top)
    print(f"gap H - H_t vs gain {a} - {b}: Spearman {spear(gap, gain):+.3f}; 8 weakest temporal branches gain {gain[top].mean():.4f}, "
          f"other 27 {gain[rest].mean():.4f}")
print("  8 weakest temporal branches:", [(gens[i][0], gens[i][2], round(gap[i], 3)) for i in np.argsort(-gap)[:8]])
for k in gens:
    if (k[0], k[2]) in (("GV", "MoonValley"), ("GV", "WildScrape"), ("GV", "Sora"), ("AEGIS", "kling")):
        print(f"  {k[0]} {k[2]:12s} H {A[k]['HardNB_spat']:.3f}  H_t {A[k]['HardNB_temp']:.3f}  (H_t+T~_t)/2 {A[k]['K_temp']:.3f}  "
              f"T~_t {A[k]['TIDEfull_temp_only']:.3f} | HardNB {A[k]['HardNB']:.3f}  +TIDE temporal {A[k]['HardNB+TIDEfull_temp']:.3f}  TideNB {A[k]['TideNB-K']:.3f}")
for b in BENCHES:
    print(f"  {NICE[b]:15s} TIDE-L24 - HardNB = {M[(b, 'TIDE-L24')][0] - M[(b, 'HardNB')][0]:+.3f}")
print("Pika R@1%:", {m: round(100 * R1[("VF", "2s", "Pika")][m], 1) for m in MAIN})

# ----------------------------------------------------------------------------------------- 3. STALL branches, weak generators
section("3. STALL by branch and the hardest generators for STALL")
STB = defaultdict(dict)
for key in sorted(FILE):
    if key[0].startswith("AEGIScrf"):
        continue
    with np.load(CACHE / "feat" / FILE[key]) as z:
        ps = np.searchsorted(CAL_S, z["lls_max"], side="right") / len(CAL_S)
        pt = np.searchsorted(CAL_T, z["llt_min"], side="right") / len(CAL_T)
    STB[key]["STALL_spat"], STB[key]["STALL_temp"], STB[key]["STALL"] = -ps, -pt, -(0.5 * (ps + pt))
for k in gens:
    bw = k[:2]
    for m in ("STALL_spat", "STALL_temp", "STALL"):
        rs = np.concatenate([STB[(bw[0], bw[1], s)][m] for s in POOL[bw]])
        A[k]["_" + m] = auroc(STB[k][m], rs)
print("check: STALL rebuilt from the feature cache = s02 STALL, max |diff| %.2e" % max(abs(A[k]["_STALL"] - A[k]["STALL"]) for k in gens))
for g in GROUPS:
    sel = [k for k, f in zip(gens, in_group[g]) if f]
    print(f"  {g:12s} STALL {np.mean([A[k]['STALL'] for k in sel]):.3f}  spatial only {np.mean([A[k]['_STALL_spat'] for k in sel]):.3f}"
          f"  temporal only {np.mean([A[k]['_STALL_temp'] for k in sel]):.3f}")
WEAKCOLS = ["STALL", "_STALL_spat", "_STALL_temp", "HardNB", "TIDE-L24", "TideNB-K", "HardNB_spat", "TIDEfull_spat_only", "HardNB_temp", "TIDEfull_temp_only"]
print(f"{'generator':28s}" + "".join(f"{c[:11]:>12s}" for c in WEAKCOLS))
for k in sorted(gens, key=lambda k: A[k]["STALL"])[:12] + [k for k in gens if k[2] == "MoonValley"]:
    print(f"{k[0] + ' ' + k[2] + (' (1 s)' if k[1] == '1s' else ''):28s}" + "".join(f"{A[k][c]:12.3f}" for c in WEAKCOLS))
print(f"{'mean 35':28s}" + "".join(f"{np.mean([A[k][c] for k in gens]):12.3f}" for c in WEAKCOLS))

# ----------------------------------------------------------------------------------------- 4. energy ratios fake / real
section("4. fake/real energy ratios: all axes, HardNB band, TIDE directions (whole space)")
FR = {r["bench"] + "|" + r["gen"]: r for r in csv.DictReader(open(FIGDATA / "failure_per_generator.csv", encoding="utf-8"))}
rows_ratio = []
_pool_feat = {}


def pool_feat(bw):
    """mean over the real clips of a pool: energy of ybar on all axes and on the first 150; temporal z^2 sums"""
    if bw not in _pool_feat:
        e_all, e_dom, z2r, nzr = [], [], 0.0, 0
        for s in POOL[bw]:
            with np.load(CACHE / "feat" / FILE[(bw[0], bw[1], s)]) as z:
                y = z["ybar"].astype(np.float64)
                e_all.append((y ** 2).mean(1)); e_dom.append((y[:, :150] ** 2).mean(1))
                z2r = z2r + z["z2sum"]; nzr += int(z["nz"])
        _pool_feat[bw] = (np.concatenate(e_all).mean(), np.concatenate(e_dom).mean(), z2r, nzr)
    return _pool_feat[bw]


for k in gens:
    bw = k[:2]
    R = [(bw[0], bw[1], s) for s in POOL[bw]]
    out = {}
    for name in ("H", "T_full"):
        out[name] = en(k, name).mean() / np.concatenate([en(r, name) for r in R]).mean()
    for name in ("Ht", "Tt_full"):
        g_ = en(k, name)[~EN[f"{k[0]}|{k[1]}|{k[2]}|zm"]]
        r_ = np.concatenate([en(r, name)[~EN[f"{r[0]}|{r[1]}|{r[2]}|zm"]] for r in R])
        out[name] = g_.mean() / r_.mean()
    with np.load(CACHE / "feat" / FILE[k]) as z:
        yg, z2g, nzg = z["ybar"].astype(np.float64), z["z2sum"], int(z["nz"])
    e_all_r, e_dom_r, z2r, nzr = pool_feat(bw)
    out["all_s"] = (yg ** 2).mean(1).mean() / e_all_r
    out["dom_s"] = (yg[:, :150] ** 2).mean(1).mean() / e_dom_r
    out["all_t"] = (z2g.sum() / nzg) / (z2r.sum() / nzr)
    old = FR.get(k[0] + "|" + k[2])
    if old is not None and k[1] == old["win"]:
        out["chk"] = max(abs(out["H"] / float(old["rH"]) - 1), abs(out["Ht"] / float(old["rHt"]) - 1))
    rows_ratio.append((k, out))
print("check vs s03 (rH, rHt): max relative diff %.2e" % max(o.get("chk", 0.0) for _, o in rows_ratio))
for nm, key in (("spatial, all 1024 axes", "all_s"), ("spatial, first 150 axes", "dom_s"), ("spatial, HardNB band (H)", "H"),
                ("spatial, TIDE directions (T~)", "T_full"), ("temporal, all 1023 axes", "all_t"),
                ("temporal, HardNB band (H_t)", "Ht"), ("temporal, TIDE directions (T~_t)", "Tt_full")):
    v = [o[key] for _, o in rows_ratio]
    print(f"  {nm:34s} geo-mean over 35 gens {gmean(v):6.3f}   min {min(v):.3f}  max {max(v):.3f}")
print("  T~ > H at %d/35 generators; T~_t > H_t at %d/35; H > all-axes at %d/35"
      % (sum(o["T_full"] > o["H"] for _, o in rows_ratio), sum(o["Tt_full"] > o["Ht"] for _, o in rows_ratio),
         sum(o["H"] > o["all_s"] for _, o in rows_ratio)))
for k, o in rows_ratio:
    if k[0] == "DA" and k[2] in ("CogVideoX5B", "Veo"):
        print(f"  {k[2]:12s} all {o['all_s']:.2f}  band H {o['H']:.2f}  TIDE {o['T_full']:.2f} | temporal all {o['all_t']:.2f}  band {o['Ht']:.2f}  TIDE {o['Tt_full']:.2f}")
with open(FIGDATA / "final_ratio_scatter.dat", "w") as fh:
    fh.write("bench gen lrall lrH lrT lrallt lrHt lrTt held\n")
    for k, o in rows_ratio:
        fh.write(f"{k[0]} {k[2].replace(' ', '_')} " + " ".join(f"{np.log10(o[c]):.4f}" for c in ("all_s", "H", "T_full", "all_t", "Ht", "Tt_full"))
                 + f" {int(k[0] in HELDOUT_BENCH)}\n")
# slope-chart data: one column per generator, rows = all axes / HardNB band / TIDE directions (ratios, not logs)
cog = [i for i, (k, _) in enumerate(rows_ratio) if k[:3] == ("DA", "2s", "CogVideoX5B")][0]
veo = [i for i, (k, _) in enumerate(rows_ratio) if k[:3] == ("DA", "2s", "Veo")][0]
for branch, cols in (("spatial", ("all_s", "H", "T_full")), ("temporal", ("all_t", "Ht", "Tt_full"))):
    with open(FIGDATA / f"final_ratio_slope_{branch}.dat", "w") as fh:
        fh.write("x med cog veo " + " ".join(f"g{i}" for i in range(len(rows_ratio))) + "\n")
        for x, c in enumerate(cols):
            v = [o[c] for _, o in rows_ratio]
            fh.write(f"{x} {gmean(v):.4f} {v[cog]:.4f} {v[veo]:.4f} " + " ".join(f"{t:.4f}" for t in v) + "\n")
print(f"  slope files: CogVideoX-5B is column g{cog}, Veo is g{veo}; 'med' is the geometric mean over the 35 generators")

# ----------------------------------------------------------------------------------------- 5. TIDE directions over the axes
section("5. where the TIDE directions put their weight (VATEX whitening)")
prof = {}
for name, W, band in (("spatial", W_S, BAND_S), ("temporal", W_T, BAND_T)):
    Y = unit_rows(DELTA_T @ W)                       # [120, d], the whole-space bank
    p = (Y ** 2).mean(0)                             # weight of every axis, sums to 1
    B = Y.T @ Y / len(Y)
    lam = np.sort(np.linalg.eigvalsh(B))[::-1]
    k_half = int(np.searchsorted(np.cumsum(lam), 0.5 * lam.sum()) + 1)
    C = np.abs(Y @ Y.T)[~np.eye(len(Y), dtype=bool)]
    last = p[band[-1] + 1:].sum()
    print(f"  {name:8s} bank {Y.shape}: band holds {100 * p[band].sum():.1f}% of the weight on {100 * len(band) / W.shape[1]:.1f}% of the axes; "
          f"axes before the band {100 * p[:band[0]].sum():.1f}%, after it {100 * last:.1f}%; first 150 axes {100 * p[:150].sum():.1f}%, "
          f"axes 151..{band[0]} {100 * p[150:band[0]].sum():.1f}%")
    print(f"  {'':8s} trace {np.trace(B):.3f}, top eigenvalue {lam[0]:.3f}, {k_half} eigen-directions hold half the trace, mean |cos| {C.mean():.3f}")
    prof[name] = smooth(p * W.shape[1])
with open(FIGDATA / "final_tide_profile.dat", "w") as fh:
    fh.write("k spat temp\n")
    for i in range(W_S.shape[1]):
        t = prof["temporal"][i] if i < W_T.shape[1] else float("nan")
        fh.write(f"{i + 1} {prof['spatial'][i]:.5f} {t:.5f}\n")

# ----------------------------------------------------------------------------------------- 6. motion, STALL as the reference
section("6. motion of real / caught / missed generated clips (missed = STALL score below the real median)")
GROUPM = {"VF": "STALL", "GV": "STALL", "CGV": "STALL"}


def motion_groups(method):
    res = defaultdict(lambda: defaultdict(list))
    amot = []
    for (b, w, g) in gens:
        rs = np.concatenate([SC[f"{b}|{w}|{r}|{method}"] for r in REAL[b]])
        fs = SC[f"{b}|{w}|{g}|{method}"]
        missed = fs < np.median(rs)
        grp = GROUPM.get(b, "heldout")
        for dname in ("step", "drift", "smooth", "coher", "static"):
            mr = np.concatenate([MO[f"{b}|{w}|{r}|{dname}"] for r in REAL[b]])
            mg = MO[f"{b}|{w}|{g}|{dname}"]
            res[grp][dname + "real"].append(np.median(mr)); res[grp][dname + "found"].append(np.median(mg[~missed]))
            if missed.any():
                res[grp][dname + "missed"].append(np.median(mg[missed]))
        mr = np.concatenate([MO[f"{b}|{w}|{r}|step"] for r in REAL[b]])
        mg = MO[f"{b}|{w}|{g}|step"]
        amot.append((A[(b, w, g)][method], (mr[:, None] > mg[None, :]).mean() + 0.5 * (mr[:, None] == mg[None, :]).mean()))
    return res, np.array(amot)


for method in ("STALL", "TideNB-K"):
    res, am = motion_groups(method)
    print(f"  reference {method}")
    lines, x = ["x group stat real found missed"], 0
    for dname in ("step", "drift"):
        for grp in ("STALL", "heldout"):
            vals = [np.median(res[grp][dname + c]) for c in ("real", "found", "missed")]
            print(f"     {dname:5s} {grp:8s} real {vals[0]:.3f}  caught {vals[1]:.3f}  missed {vals[2]:.3f}")
            lines.append(f"{x} {grp} {dname} " + " ".join(f"{v:.3f}" for v in vals)); x += 1
    for dname in ("smooth", "coher", "static"):
        for grp in ("STALL", "heldout"):
            vals = [np.median(res[grp][dname + c]) for c in ("real", "found", "missed")]
            print(f"     {dname:6s} {grp:8s} real {vals[0]:.3f}  caught {vals[1]:.3f}  missed {vals[2]:.3f}")
    print(f"     motion-only AUROC (low step = generated): mean {am[:, 1].mean():.3f}; corr with {method} AUROC over generators {np.corrcoef(am[:, 0], am[:, 1])[0, 1]:+.3f}")
    if method == "STALL":
        (FIGDATA / "final_motion_groups_stall.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")

_st = [k for k in MO.files if k.endswith("|static") and not k.startswith("AEGIScrf")]
print(f"  clip-runs with at least one frozen step: {sum(int((MO[k] > 0).sum()) for k in _st)} of "
      f"{sum(len(MO[k]) for k in _st)}; largest frozen fraction {max(float(MO[k].max()) for k in _st):.2f}")

# Spearman(score, step) inside every 2 s real source, same sources and order as s04
section("7. Spearman(score, mean step) inside the real sources")
reals = defaultdict(list)
for kk in SC.files:
    b, w, s, m = kk.split("|")
    if m == "HardNB" and not b.startswith("AEGIScrf"):
        reals[(b, w)].append(s)
gen_set = set(gens)
real_src = {bw: [s for s in v if (bw[0], bw[1], s) not in gen_set] for bw, v in reals.items()}
LABS = {("AEGIS", "dvf"): "AEGIS-dvf", ("AEGIS", "youtube"): "AEGIS-YT", ("CGV", "MSVD"): "MSVD", ("DA", "Pexels"): "DA-Pexels",
        ("GBMINI", "GenBuster_Real"): "GBmini", ("GBPP", "GenBusterPP_Real"): "GB++", ("GV", "MSR-VTT"): "MSR-VTT",
        ("VF", "DiDeMo"): "DiDeMo", ("VF", "Panda70M"): "Panda70M"}
old_corr = {(r["bench"], r["src"]): r for r in csv.DictReader(open(FIGDATA / "motion_corr.csv", encoding="utf-8"))}
crow = []
for bw, rs in sorted(real_src.items()):
    if bw[1] != "2s":
        continue
    for s in rs:
        st = MO[f"{bw[0]}|{bw[1]}|{s}|step"]
        crow.append(dict(bench=bw[0], src=s, n=len(st), **{m: spear(SC[f"{bw[0]}|{bw[1]}|{s}|{m}"], st) for m in MAIN}))
print("check vs motion_corr.csv: max |diff| %.2e" % max(abs(r[m] - float(old_corr[(r["bench"], r["src"])][m])) for r in crow for m in ("STALL", "HardNB", "TideNB-K")))
for m in MAIN:
    v = [r[m] for r in crow]
    print(f"  {m:9s} mean {np.mean(v):+.3f}  range {min(v):+.3f} .. {max(v):+.3f}  ({len(v)} sources)")
with open(FIGDATA / "final_motion_corr.dat", "w") as fh:
    fh.write("x src n " + " ".join(col(m) for m in MAIN) + "\n")
    for x, r in enumerate(crow):
        fh.write(f"{x} {LABS[(r['bench'], r['src'])]} {r['n']} " + " ".join(f"{r[m]:.3f}" for m in MAIN) + "\n")

# ----------------------------------------------------------------------------------------- 8. real-vs-real shift
section("8. real-vs-real shift: mean |AUROC - 0.5| over the pairs of 2 s real sources")
reals2 = sorted(k for k in FILE if k[1] == "2s" and not k[0].startswith("AEGIScrf") and any(e["is_real"] and (e["bench"], e["win"], e["src"]) == k for e in IDX))
old_shift = defaultdict(list)
for r in csv.DictReader(open(FIGDATA / "real_shift.csv", encoding="utf-8")):
    old_shift[r["method"]].append(float(r["dev"]))
pairs_dev = defaultdict(list)
for a, b in itertools.combinations(reals2, 2):
    for m in MAIN + PARTS + ["Idea1"]:
        pairs_dev[m].append((abs(auroc(sc(a, m), sc(b, m)) - 0.5), f"{a[0]}/{a[2]}", f"{b[0]}/{b[2]}"))
for m in MAIN + PARTS + ["Idea1"]:
    d = [x[0] for x in pairs_dev[m]]
    chk = f"   (s02: {np.mean(old_shift[m]):.4f})" if m in old_shift else ""
    print(f"  {m:22s} {np.mean(d):.4f} over {len(d)} pairs{chk}")
for m in ("STALL", "TideNB-K"):
    top = sorted(pairs_dev[m], reverse=True)[:3]
    print(f"  largest for {m}:", [(round(x[0], 3), x[1], x[2]) for x in top])
SHIFT_MAIN = {m: float(np.mean([x[0] for x in pairs_dev[m]])) for m in MAIN}

# ----------------------------------------------------------------------------------------- 9. DeepAction pairs
section("9. DeepAction, same-prompt pairs")
SHORTDA = {"BDAnimateDiffLightning": "AnimateDiff-L", "CogVideoX5B": "CogVideoX-5B", "RunwayML": "RunwayML", "Veo": "Veo", "VideoPoet": "VideoPoet"}
DAP = list(csv.DictReader(open(FIGDATA / "deepaction_pairs.csv", encoding="utf-8")))
out = ["x gen moves_more " + " ".join(f"{t}_{s}" for t in ("stall", "hard", "l24", "tnb") for s in ("less", "more", "all"))]
for x, r in enumerate(DAP):
    cells = []
    for m in MAIN:
        cells += [r[f"pair_less_{m}"], r[f"pair_more_{m}"], r[f"pair_{m}"]]
    out.append(f"{x} {SHORTDA[r['gen']]} {float(r['share_gen_moves_more']):.3f} " + " ".join(f"{float(c):.3f}" for c in cells))
    print(f"  {r['gen']:24s} moves more {float(r['share_gen_moves_more']):.3f}  step ratio {float(r['median_step_ratio']):.2f} | "
          + "  ".join(f"{m}: all {float(r['pair_' + m]):.3f} less {float(r['pair_less_' + m]):.3f} more {float(r['pair_more_' + m]):.3f} rho {float(r['rho_' + m]):+.2f}" for m in MAIN))
(FIGDATA / "final_deepaction_pairs.dat").write_text("\n".join(out) + "\n", encoding="utf-8")
# the eight DeepAction clips that were watched (figdata/deepaction_picks.csv, s11) and their real clips of the same prompt:
# score percentile among the 100 real Pexels clips (ties count half; the real clip itself is left out, as in s11)
with np.load(CACHE / "feat" / FILE[("DA", "2s", "Pexels")]) as z:
    pex = [str(s) for s in z["stems"]]
pex_pos = {s.split("__")[1]: i for i, s in enumerate(pex)}
pick_rows = []
for r in csv.DictReader(open(FIGDATA / "deepaction_picks.csv", encoding="utf-8")):
    with np.load(CACHE / "feat" / FILE[("DA", "2s", r["gen"])]) as z:
        st = [str(s) for s in z["stems"]]
    model, prompt, variant = r["file"].removesuffix(".mp4").split("/")
    i = [n for n, s in enumerate(st) if s.split("__")[1] == prompt and s.split("__")[2].removesuffix("_2s") == variant][0]
    j = pex_pos[prompt]
    row = dict(gen=r["gen"], kind=r["kind"], file=r["file"], real_file=r["real_file"])
    for m in MAIN:
        rs = SC[f"DA|2s|Pexels|{m}"].astype(np.float64)
        v = float(SC[f"DA|2s|{r['gen']}|{m}"][i])
        row[f"pct_{m}"] = float(np.mean(rs < v) + 0.5 * np.mean(rs == v))
        rr = np.delete(rs, j)
        row[f"real_pct_{m}"] = float(np.mean(rr < rs[j]) + 0.5 * np.mean(rr == rs[j]))
        if f"pct_{m}" in r:
            assert abs(row[f"pct_{m}"] - float(r[f"pct_{m}"])) < 6e-3, (r["file"], m)
    assert abs(row["real_pct_TideNB-K"] - float(r["real_pct_TideNB-K"])) < 6e-3
    pick_rows.append(row)
    print(f"  {r['gen']:12s} {r['kind']:7s} {r['file']:22s} " + " ".join(f"{m} {row['pct_' + m]:.2f}" for m in MAIN)
          + "  | real " + " ".join(f"{m} {row['real_pct_' + m]:.2f}" for m in MAIN))
with open(FIGDATA / "final_deepaction_picks.csv", "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(pick_rows[0].keys()))
    wr.writeheader(); wr.writerows(pick_rows)
for m in MAIN:
    miss = [row[f"pct_{m}"] for row in pick_rows if row["kind"] == "missed"]
    print(f"  {m:9s} six missed clips: highest percentile {max(miss):.3f}")

# ----------------------------------------------------------------------------------------- 10. demo clips
section("10. sample clips on disk: score percentile among the reals of the same benchmark")
REAL_DEMO = {"GV": ["MSR-VTT"], "VF": ["DiDeMo", "Panda70M"]}
for r in csv.DictReader(open(FIGDATA / "demo_clips.csv", encoding="utf-8")):
    with np.load(CACHE / "feat" / FILE[(r["bench"], r["win"], r["src"])]) as z:
        i = int(np.where(z["stems"] == r["stem"])[0][0])
    pct = {}
    for m in MAIN:
        v = SC[f"{r['bench']}|{r['win']}|{r['src']}|{m}"][i]
        rs = np.concatenate([SC[f"{r['bench']}|{r['win']}|{s}|{m}"] for s in REAL_DEMO[r["bench"]]])
        pct[m] = float((rs < v).mean())
        if f"pct_{m}" in r:
            assert abs(pct[m] - float(r[f"pct_{m}"])) < 1e-12
    print(f"  {r['bench']}/{r['src']}/{r['id']:8s} " + "  ".join(f"{m} {pct[m]:.2f}" for m in MAIN) + f"  | motion pct {float(r['step_pct_real']):.2f}")

# ----------------------------------------------------------------------------------------- 11. per generator plot + appendix table
section("11. per-generator data (sorted by STALL) and appendix table")
order = sorted(gens, key=lambda k: A[k]["STALL"])
with open(FIGDATA / "final_pergen_auc.dat", "w") as fh:
    fh.write("i bench gen lab " + " ".join(col(m) for m in MAIN) + "\n")
    for i, k in enumerate(order):
        fh.write(f"{i} {k[0]} {k[2].replace(' ', '_')} {lab(k)} " + " ".join(f"{A[k][m]:.4f}" for m in MAIN) + "\n")
rows = ["% rows of the appendix table: STALL HardNB TIDE-L24 TideNB (written by scripts/s15_final_report.py)"]
for k in sorted(gens, key=lambda k: (list(NICE).index(k[0]), k[2].lower())):
    rows.append(f"{NICE[k[0]]} & {k[2].replace('_', ' ')}{' (1 s)' if k[1] == '1s' else ''} & " + " & ".join(bold_row([A[k][m] for m in MAIN])) + " \\\\")
(ROOT / "report" / "tex" / "tab_pergen.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"  wrote {len(rows) - 1} rows")

# ----------------------------------------------------------------------------------------- 12. other backbones (Kaggle notebook)
section("12. STALL with other backbones (kaggle_backbones/, rebuilt calibration)")
SPLIT = {"CGV": ("CGV", "2s"), "VF2s": ("VF", "2s"), "VF1s": ("VF", "1s"), "GV2s": ("GV", "2s"), "GV1s": ("GV", "1s"),
         "AEGIS": ("AEGIS", "2s"), "GBPP": ("GBPP", "2s"), "GBMINI": ("GBMINI", "2s"), "DEEPACTION": ("DA", "2s")}
BB = {}
for r in csv.DictReader(open(KB / "per_generator.csv", encoding="utf-8")):
    b, w = SPLIT[r["split"]]
    BB[(b, w, r["generator"])] = {m: float(r[f"auroc_{m}"]) for m in ("STALL_B0", "resnet18", "mobilenetv3")}
assert set(BB) == set(gens), (set(BB) ^ set(gens))
print("check: notebook DINOv3 column = our STALL, max |diff| %.2e" % max(abs(BB[k]["STALL_B0"] - A[k]["STALL"]) for k in gens))
for b in BENCHES:
    sel = [k for k in gens if k[0] == b]
    print(f"  {NICE[b]:15s} ({len(sel):2d})" + "".join(f"  {m} {np.mean([BB[k][m] for k in sel]):.3f}" for m in ("STALL_B0", "resnet18", "mobilenetv3")))
for g in GROUPS:
    sel = [k for k, f in zip(gens, in_group[g]) if f]
    print(f"  {g:15s} ({len(sel):2d})" + "".join(f"  {m} {np.mean([BB[k][m] for k in sel]):.3f}" for m in ("STALL_B0", "resnet18", "mobilenetv3")))
gv2 = [k for k in gens if k[0] == "GV" and k[1] == "2s"]
print(f"  GenVideo 2 s ({len(gv2)} gens):" + "".join(f"  {m} {np.mean([BB[k][m] for k in gv2]):.4f}" for m in ("STALL_B0", "resnet18", "mobilenetv3")))
for m in ("resnet18", "mobilenetv3"):
    d = np.array([BB[k][m] - BB[k]["STALL_B0"] for k in gens])
    print(f"  {m} above DINOv3 at {int((d > 0).sum())}/35:", [(k[0], k[2], round(BB[k][m], 3), round(BB[k]['STALL_B0'], 3)) for k, x in zip(gens, d) if x > 0])
for r in csv.DictReader(open(KB / "paper_table2_reference.csv", encoding="utf-8")):
    print("  table 2:", r)
rows = ["% rows of the appendix table: STALL with DINOv3, ResNet-18, MobileNetV3 (written by scripts/s15_final_report.py)"]
for k in sorted(gens, key=lambda k: (list(NICE).index(k[0]), k[2].lower())):
    rows.append(f"{NICE[k[0]]} & {k[2].replace('_', ' ')}{' (1 s)' if k[1] == '1s' else ''} & "
                + " & ".join(bold_row([BB[k][m] for m in ("STALL_B0", "resnet18", "mobilenetv3")])) + " \\\\")
(ROOT / "report" / "tex" / "tab_backbones.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ----------------------------------------------------------------------------------------- 13. compression, alpha, motion terciles
section("13. AEGIS re-compressed, alpha sweep, motion terciles")
CRFG = ("AEGIS", "AEGIScrf23", "AEGIScrf28", "AEGIScrf35")
for m in MAIN + PARTS + ["Idea1", "TideNB-K_spatctrl", "HardNB_spat", "K_spat", "HardNB_temp", "K_temp", "Q_temp"]:
    print(f"  {m:22s}" + "".join(f"  {g} {M[(g, m)][0]:.4f}" for g in CRFG))
for a, m in ((0.0, "Kalpha0.0"), (0.25, "Kalpha0.25"), (0.5, "TideNB-K"), (0.75, "Kalpha0.75"), (1.0, "Kalpha1.0")):
    print(f"  alpha {a:4.2f}: AUROC " + " / ".join(f"{M[(g, m)][0]:.4f}" for g in GROUPS) + "   R@1% " + " / ".join(f"{100 * M[(g, m)][1]:.1f}" for g in GROUPS))
ST = list(csv.DictReader(open(FIGDATA / "motion_strata.csv", encoding="utf-8")))
for m in MAIN:
    v = [np.mean([float(r["auroc"]) for r in ST if r["method"] == m and int(r["tercile"]) == t]) for t in range(3)]
    print(f"  terciles {m:9s} low {v[0]:.4f}  mid {v[1]:.4f}  high {v[2]:.4f}   drop low-high {v[0] - v[2]:+.4f}")

# ----------------------------------------------------------------------------------------- 14. paired bootstrap
section(f"14. paired clip-level bootstrap, {N_BOOT} resamples (pools and generators in sorted order)")
BM = ["STALL", "HardNB", "TIDE-L24", "TideNB-K", "Idea2", "HardNB+TIDEfull_temp", "Idea1", "TideNB-K_spatctrl",
      "HardNB_spat", "K_spat", "HardNB_temp", "K_temp"]
PAIRS = [("HardNB", "STALL"), ("TIDE-L24", "STALL"), ("TIDE-L24", "HardNB"), ("TideNB-K", "HardNB"), ("TideNB-K", "TIDE-L24"),
         ("TideNB-K", "STALL"), ("Idea2", "HardNB"), ("HardNB+TIDEfull_temp", "HardNB"), ("TideNB-K", "Idea2"),
         ("TideNB-K", "HardNB+TIDEfull_temp"), ("Idea1", "TideNB-K"), ("TideNB-K_spatctrl", "TideNB-K"),
         ("K_spat", "HardNB_spat"), ("K_temp", "HardNB_temp")]
pools = sorted({k[:2] for k in gens})
RP = {bw: np.stack([real_sc(bw, m) for m in BM], 1) for bw in pools}
FP = [np.stack([sc(k, m) for m in BM], 1) for k in gens]
point = np.array([[auroc(FP[i][:, j], RP[k[:2]][:, j]) for j in range(len(BM))] for i, k in enumerate(gens)])
print("check: point AUROC = per_generator.csv, max |diff| %.2e" % max(abs(point[i, j] - A[k][m]) for i, k in enumerate(gens) for j, m in enumerate(BM)))
rng = np.random.default_rng(0)
BOOT = np.zeros((N_BOOT, len(gens), len(BM)))
t0 = time.time()
for b in range(N_BOOT):
    ridx = {bw: rng.integers(0, len(RP[bw]), len(RP[bw])) for bw in pools}
    for i, k in enumerate(gens):
        fi = rng.integers(0, len(FP[i]), len(FP[i]))
        R_, F_ = RP[k[:2]][ridx[k[:2]]], FP[i][fi]
        for j in range(len(BM)):
            BOOT[b, i, j] = auroc(F_[:, j], R_[:, j])
    if (b + 1) % 100 == 0:
        print(f"   {b + 1} resamples, {time.time() - t0:.0f} s", flush=True)
J = {m: j for j, m in enumerate(BM)}
brows = []
for g in GROUPS:
    sel = in_group[g]
    for a, c in PAIRS:
        est = float((point[sel, J[a]] - point[sel, J[c]]).mean())
        dist = (BOOT[:, sel, J[a]] - BOOT[:, sel, J[c]]).mean(1)
        lo, hi = np.percentile(dist, [2.5, 97.5])
        w = int((point[sel, J[a]] > point[sel, J[c]]).sum())
        brows.append(dict(group=g, method=a, ref=c, delta=est, lo=float(lo), hi=float(hi), wins=w, n=int(sel.sum())))
        print(f"  {g:12s} {a:22s} - {c:22s} {est:+.4f} [{lo:+.4f}, {hi:+.4f}]  wins {w}/{int(sel.sum())}")
with open(FIGDATA / "final_bootstrap.csv", "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(brows[0].keys()))
    wr.writeheader(); wr.writerows(brows)
print(f"\nreal shift used in the figure: " + "  ".join(f"{m} {v:.4f}" for m, v in SHIFT_MAIN.items()))
