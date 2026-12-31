"""Step 4: tables and plot data for the report (pgfplots .dat files) from the outputs of s02 and s03.

  figdata/pergen_auc.dat      per generator, sorted by HardNB: STALL HardNB TideNB TIDEL24 Idea1 Idea2 TideNBK
  figdata/alpha.dat           TideNB-K family: macro AUROC vs alpha (0, .25, .5, .75, 1); alpha = 0.5 is kept by rule
  figdata/crf.dat             AEGIS native, CRF 23 / 28 / 35 macro AUROC per method
  figdata/ratio_scatter.dat   rH, rT, rHt, rTt per generator (log10)
  figdata/motion_strata.csv   AUROC inside motion terciles (thresholds from the reals only)
  figdata/motion_corr.csv     Spearman(score, step) inside every real source
  figdata/tables.tex          LaTeX rows used in the report
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, FIGDATA, HELDOUT_BENCH, ROOT, STALL_BENCH, auroc  # noqa: E402

PG = list(csv.DictReader(open(FIGDATA / "per_generator.csv", encoding="utf-8")))
MC = list(csv.DictReader(open(FIGDATA / "macro.csv", encoding="utf-8")))
BT = list(csv.DictReader(open(FIGDATA / "bootstrap.csv", encoding="utf-8")))
SC = np.load(FIGDATA / "scores.npz")
MO = np.load(CACHE / "motion.npz")

A = defaultdict(dict)
R1 = defaultdict(dict)
for r in PG:
    k = (r["bench"], r["win"], r["generator"])
    A[k][r["method"]] = float(r["auroc"])
    R1[k][r["method"]] = float(r["r1"])
M = {(r["group"], r["method"]): (float(r["auroc"]), float(r["r1"])) for r in MC}
gens = sorted([k for k in A if not k[0].startswith("AEGIScrf")])
NICE = {"VF": "VideoFeedback", "GV": "GenVideo", "CGV": "ComGenVID", "AEGIS": "AEGIS", "GBPP": "GenBuster++",
        "GBMINI": "GenBuster-200K", "DA": "DeepAction"}
SHOW = ["STALL", "HardNB", "TideNB", "TIDE-L24", "Idea1", "Idea2", "TideNB-K"]


def col(m):
    """pgfplots column name"""
    return m.replace("+", "p").replace("-", "")

# ---------------------------------------------------------------- per generator (sorted by HardNB)
order = sorted(gens, key=lambda k: A[k]["HardNB"])
PREFIX = {"VF": "VF", "GV": "GV", "CGV": "CGV", "AEGIS": "AEGIS", "GBPP": "GB++", "GBMINI": "GBm", "DA": "DA"}
SHORT = {"GenBusterPP_Mix": "Mix", "Show_1": "Show-1", "BDAnimateDiffLightning": "AnimDiff-L"}


def lab(k):
    """axis label of a generator: benchmark prefix and short name, no spaces"""
    g = k[2].replace(" ", "_")
    return f"{PREFIX[k[0]]}:{SHORT.get(g, g)}"


with open(FIGDATA / "pergen_auc.dat", "w") as fh:
    fh.write("i bench gen lab " + " ".join(col(m) for m in SHOW) + "\n")
    for i, k in enumerate(order):
        fh.write(f"{i} {k[0]} {k[2].replace(' ', '_')} {lab(k)} " + " ".join(f"{A[k][m]:.4f}" for m in SHOW) + "\n")

# ---------------------------------------------------------------- alpha sweep
amap = {0.0: "Kalpha0.0", 0.25: "Kalpha0.25", 0.5: "TideNB-K", 0.75: "Kalpha0.75", 1.0: "Kalpha1.0"}
with open(FIGDATA / "alpha.dat", "w") as fh:
    fh.write("alpha stall heldout all35 stall_r1 heldout_r1 all35_r1\n")
    for a, m in amap.items():
        fh.write(f"{a} " + " ".join(f"{M[(g, m)][0]:.4f}" for g in ("STALL_bench", "heldout", "all35")) + " "
                 + " ".join(f"{M[(g, m)][1]:.4f}" for g in ("STALL_bench", "heldout", "all35")) + "\n")
print("alpha sweep (macro AUROC: STALL bench / held-out / all 35)")
for a, m in amap.items():
    print(f"  alpha={a:4.2f}  " + "  ".join(f"{M[(g, m)][0]:.4f}" for g in ("STALL_bench", "heldout", "all35")))

# ---------------------------------------------------------------- compression
with open(FIGDATA / "crf.dat", "w") as fh:
    fh.write("crf " + " ".join(col(m) for m in SHOW) + "\n")
    for x, g in ((0, "AEGIS"), (23, "AEGIScrf23"), (28, "AEGIScrf28"), (35, "AEGIScrf35")):
        fh.write(f"{x} " + " ".join(f"{M[(g, m)][0]:.4f}" for m in SHOW) + "\n")
print("\ncompression (AEGIS macro AUROC)")
for g in ("AEGIS", "AEGIScrf23", "AEGIScrf28", "AEGIScrf35"):
    print(f"  {g:11s} " + "  ".join(f"{m}={M[(g, m)][0]:.3f}" for m in SHOW))

# ---------------------------------------------------------------- ratio scatter
FR = list(csv.DictReader(open(FIGDATA / "failure_per_generator.csv", encoding="utf-8")))
with open(FIGDATA / "ratio_scatter.dat", "w") as fh:
    fh.write("bench gen lrH lrT lrHt lrTt held\n")
    for r in FR:
        fh.write(f"{r['bench']} {r['gen'].replace(' ', '_')} " + " ".join(f"{np.log10(float(r[c])):.4f}" for c in ("rH", "rT", "rHt", "rTt"))
                 + f" {int(r['bench'] in HELDOUT_BENCH)}\n")

# ---------------------------------------------------------------- motion strata (thresholds from reals only)
reals = defaultdict(list)
for k in SC.files:
    b, w, s, m = k.split("|")
    if m == "HardNB" and not b.startswith("AEGIScrf"):
        reals[(b, w)].append(s)
gen_set = {(k[0], k[1], k[2]) for k in gens}
real_src = {bw: [s for s in v if (bw[0], bw[1], s) not in gen_set] for bw, v in reals.items()}
strata_rows = []
TER = ("thấp", "vừa", "cao")
for k in gens:
    bw = k[:2]
    rs = real_src[bw]
    step_r = np.concatenate([MO[f"{bw[0]}|{bw[1]}|{s}|step"] for s in rs])
    step_g = MO[f"{k[0]}|{k[1]}|{k[2]}|step"]
    q1, q2 = np.quantile(step_r, [1 / 3, 2 / 3])
    br = np.digitize(step_r, [q1, q2])
    bg = np.digitize(step_g, [q1, q2])
    for m in SHOW:
        sr = np.concatenate([SC[f"{bw[0]}|{bw[1]}|{s}|{m}"] for s in rs])
        sg = SC[f"{k[0]}|{k[1]}|{k[2]}|{m}"]
        for t in range(3):
            if (bg == t).sum() >= 10:
                strata_rows.append(dict(bench=k[0], gen=k[2], method=m, tercile=t, n_fake=int((bg == t).sum()),
                                        auroc=auroc(sg[bg == t], sr[br == t])))
            # share of fakes per tercile (only once)
        if m == "HardNB":
            strata_rows.append(dict(bench=k[0], gen=k[2], method="_share", tercile=-1, n_fake=len(step_g),
                                    auroc=float(np.mean(bg == 0))))
with open(FIGDATA / "motion_strata.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(strata_rows[0].keys()))
    w.writeheader(); w.writerows(strata_rows)
print("\nAUROC inside motion terciles of the reals (macro over generators with >=10 fakes in the tercile)")
for m in SHOW:
    line = f"  {m:9s}"
    for t in range(3):
        v = [r["auroc"] for r in strata_rows if r["method"] == m and r["tercile"] == t]
        line += f"  {TER[t]}: {np.mean(v):.3f} (n={len(v)})"
    print(line)
share = [r["auroc"] for r in strata_rows if r["method"] == "_share"]
print("  share of generated clips in the low-motion tercile of the reals: median %.2f (1/3 = no shift)" % np.median(share))
with open(FIGDATA / "motion_tercile.dat", "w") as fh:
    fh.write("t " + " ".join(col(m) for m in SHOW) + "\n")
    for t in range(3):
        fh.write(f"{t} " + " ".join(f"{np.mean([r['auroc'] for r in strata_rows if r['method'] == m and r['tercile'] == t]):.4f}" for m in SHOW) + "\n")

# Spearman(score, step) inside every 2 s real source
def spear(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


crow = []
for bw, rs in sorted(real_src.items()):
    if bw[1] != "2s":
        continue
    for s in rs:
        st = MO[f"{bw[0]}|{bw[1]}|{s}|step"]
        crow.append(dict(bench=bw[0], src=s, n=len(st), **{m: spear(SC[f"{bw[0]}|{bw[1]}|{s}|{m}"], st)
                                                           for m in ("STALL", "HardNB", "TideNB", "Idea1", "TideNB-K")}))
with open(FIGDATA / "motion_corr.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(crow[0].keys()))
    w.writeheader(); w.writerows(crow)
print("\nSpearman(score, mean step) inside real sources (2 s)")
for r in crow:
    print(f"  {r['bench']:7s}{r['src']:20s} n={r['n']:5d}  " + "  ".join(f"{m}={r[m]:+.2f}" for m in ("STALL", "HardNB", "TideNB", "Idea1", "TideNB-K")))
print("  mean: " + "  ".join(f"{m}={np.mean([r[m] for r in crow]):+.3f}" for m in ("STALL", "HardNB", "TideNB", "Idea1", "TideNB-K")))

# ---------------------------------------------------------------- LaTeX rows
def f3(x):
    return f"{x:.3f}"


lines = []
lines.append("% per-benchmark macro AUROC")
for b in ("VF", "GV", "CGV", "AEGIS", "GBPP", "GBMINI", "DA"):
    n = len([k for k in gens if k[0] == b])
    best = max(M[(b, m)][0] for m in SHOW)
    cells = []
    for m in SHOW:
        v = M[(b, m)][0]
        cells.append(("\\textbf{" + f3(v) + "}") if f3(v) == f3(best) else f3(v))
    lines.append(f"{NICE[b]} & {n} & " + " & ".join(cells) + " \\\\")
for g, lab in (("STALL_bench", "3 bộ của STALL"), ("heldout", "4 bộ mới"), ("all35", "Cả 35 generator")):
    n = len([k for k in gens if (k[0] in STALL_BENCH if g == "STALL_bench" else k[0] in HELDOUT_BENCH if g == "heldout" else True)])
    best = max(M[(g, m)][0] for m in SHOW)
    cells = [("\\textbf{" + f3(M[(g, m)][0]) + "}") if f3(M[(g, m)][0]) == f3(best) else f3(M[(g, m)][0]) for m in SHOW]
    lines.append(f"{lab} & {n} & " + " & ".join(cells) + " \\\\")
lines.append("% R@1% FPR")
for g in ("STALL_bench", "heldout", "all35"):
    lines.append(g + " & " + " & ".join(f"{100 * M[(g, m)][1]:.1f}" for m in SHOW) + " \\\\")
lines.append("% per generator rows")
rows = ["% rows of the appendix table: STALL HardNB TideNB TIDE-L24 Idea1 Idea2 TideNB-K (written by scripts/s04_figdata.py)"]
for k in sorted(gens, key=lambda k: (list(NICE).index(k[0]), k[2].lower())):
    best = max(A[k][m] for m in SHOW)
    cells = [("\\textbf{" + f3(A[k][m]) + "}") if f3(A[k][m]) == f3(best) else f3(A[k][m]) for m in SHOW]
    rows.append(f"{NICE[k[0]]} & {k[2].replace('_', ' ')}{' (1 s)' if k[1] == '1s' else ''} & " + " & ".join(cells) + " \\\\")
lines += rows[1:]
(FIGDATA / "tables.tex").write_text("\n".join(lines), encoding="utf-8")
# report/tex/tab_pergen.tex (the appendix table of the report) is written by scripts/s15_final_report.py

# win counts
print()
for a, b in (("TideNB", "HardNB"), ("Idea1", "TideNB"), ("Idea2", "TideNB"), ("TideNB-K", "TideNB"), ("TideNB-K", "Idea1"), ("TideNB-K", "Idea2"), ("TideNB-K", "HardNB")):
    d = np.array([A[k][a] - A[k][b] for k in gens])
    lo = gens[int(np.argmin(d))]
    print(f"{a:8s} vs {b:7s}: wins {int((d > 0).sum())}/35, mean {d.mean():+.4f}, worst {d.min():+.4f} ({lo[0]}/{lo[2]}), best {d.max():+.4f}")
for m in SHOW:
    print(f"R@1% all35 {m:8s} {100 * M[('all35', m)][1]:.1f}   AUROC<0.5: {[k[2] for k in gens if A[k][m] < 0.5]}")
print()
for r in BT:
    print(f"boot {r['group']:12s} {r['method']:18s} - {r['ref']:12s} {float(r['delta']):+.4f} [{float(r['lo']):+.4f}, {float(r['hi']):+.4f}]  P(<=0)={float(r['p_le0']):.3f}")
