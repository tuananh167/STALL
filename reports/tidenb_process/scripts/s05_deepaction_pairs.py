"""Step 5: content-matched view of DeepAction.

DeepAction clip names are <model>__<prompt id>__<variant>. The real Pexels clip and the generated clips of a
prompt id share the same action prompt, so comparing a generated clip with the real clip of its own prompt
keeps the content fixed. For every generator:
  paired win rate  = P(score of the generated clip > score of the real clip of the same prompt)
  motion           = share of pairs in which the generated clip moves more (mean step) than its real clip
  content effect   = Spearman correlation, across prompts, between the real clip's and the generated clip's score
Output: figdata/deepaction_pairs.csv and a printed table.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, FIGDATA, auroc  # noqa: E402
from methods import index, load_group  # noqa: E402

SC = np.load(FIGDATA / "scores.npz")
MO = np.load(CACHE / "motion.npz")
METHODS = ("STALL", "HardNB", "TIDE-L24", "TideNB", "Idea1", "Idea2", "TideNB-K")
groups = {e["src"]: e for e in index() if e["bench"] == "DA"}


def stems(src):
    return [str(s) for s in load_group(groups[src]["file"])["stems"]]


def prompt_of(stem):
    return stem.split("__")[1]


real_st = stems("Pexels")
real_pos = defaultdict(list)
for i, s in enumerate(real_st):
    real_pos[prompt_of(s)].append(i)
real_sc = {m: SC[f"DA|2s|Pexels|{m}"] for m in METHODS}
real_step = MO["DA|2s|Pexels|step"]


def spear(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


rows = []
for src in sorted(groups):
    if src == "Pexels":
        continue
    st = stems(src)
    gi, ri = [], []
    for i, s in enumerate(st):
        for j in real_pos.get(prompt_of(s), []):
            gi.append(i); ri.append(j)
    gi, ri = np.array(gi), np.array(ri)
    g_step = MO[f"DA|2s|{src}|step"]
    row = dict(gen=src, n_clips=len(st), n_pairs=len(gi), n_prompts=len({prompt_of(s) for s in st}),
               share_gen_moves_more=float(np.mean(g_step[gi] > real_step[ri])),
               median_step_ratio=float(np.median(g_step[gi] / real_step[ri])))
    for m in METHODS:
        gs = SC[f"DA|2s|{src}|{m}"]
        row[f"pair_{m}"] = float(np.mean(gs[gi] > real_sc[m][ri]) + 0.5 * np.mean(gs[gi] == real_sc[m][ri]))
        row[f"auc_{m}"] = auroc(gs, real_sc[m])
        row[f"rho_{m}"] = spear(gs[gi], real_sc[m][ri])
        # paired win rate restricted to pairs where the generated clip moves less / more than its real clip
        less = g_step[gi] <= real_step[ri]
        row[f"pair_less_{m}"] = float(np.mean(gs[gi][less] > real_sc[m][ri][less])) if less.any() else np.nan
        row[f"pair_more_{m}"] = float(np.mean(gs[gi][~less] > real_sc[m][ri][~less])) if (~less).any() else np.nan
    rows.append(row)

with open(FIGDATA / "deepaction_pairs.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

print(f"{'generator':24s}{'pairs':>6s}{'moves+':>7s}{'stepR':>6s} | " + " ".join(f"{m:>8s}" for m in METHODS) + " | rho(HardNB, TideNB-K)")
for r in rows:
    print(f"{r['gen']:24s}{r['n_pairs']:6d}{r['share_gen_moves_more']:7.2f}{r['median_step_ratio']:6.2f} | "
          + " ".join(f"{r['pair_' + m]:8.3f}" for m in METHODS) + f" | {r['rho_HardNB']:+.2f} {r['rho_TideNB-K']:+.2f}")
print("\nunpaired AUROC for reference")
for r in rows:
    print(f"{r['gen']:24s}" + " ".join(f"{r['auc_' + m]:8.3f}" for m in METHODS))
print("\npaired win rate when the generated clip moves less | more than its real clip (HardNB, TideNB-K)")
for r in rows:
    print(f"{r['gen']:24s} HardNB {r['pair_less_HardNB']:.3f} | {r['pair_more_HardNB']:.3f}    TideNB-K {r['pair_less_TideNB-K']:.3f} | {r['pair_more_TideNB-K']:.3f}")
