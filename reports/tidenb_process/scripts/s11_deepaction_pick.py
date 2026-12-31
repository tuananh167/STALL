"""Step 11: the DeepAction clips we looked at by eye.
The 8 generated clips in WATCHED (with the real Pexels clip of the same prompt, 15 videos in all) were picked
and downloaded before TideNB-K existed: for CogVideoX5B and Veo, the three clips with the lowest score and the one
with the highest score of an earlier variant (TIDE bank cut to the bands in both branches, alpha = 1, not kept in
the report), among prompts that have a real Pexels clip. This script reports them with the final methods.
It also prints, for reference only, the clips that the same rule picks with TideNB-K (not downloaded, not watched).
For each watched clip, print
  - the percentile of its score among the real Pexels clips, for STALL, HardNB, TideNB and TideNB-K,
  - the percentile of its mean frame step (motion) among the real clips,
  - the real clip of the same prompt, with the same two percentiles,
  - the file path inside the Hugging Face dataset faridlab/deepaction_v1 and the prompt text.
Prompt texts are copied from captions.csv of that dataset
(https://huggingface.co/datasets/faridlab/deepaction_v1/blob/main/captions.csv).
Output: figdata/deepaction_picks.csv and a printed table (cache/s11.log).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, FIGDATA  # noqa: E402
from methods import index, load_group  # noqa: E402

SC = np.load(FIGDATA / "scores.npz")
MO = np.load(CACHE / "motion.npz")
METHODS = {"STALL": "STALL", "HardNB": "HardNB", "TideNB": "TideNB", "TideNB-K": "TideNB-K"}
WATCHED = {"CogVideoX5B": (["40/e", "86/b", "44/c"], ["12/e"]), "Veo": (["58/a", "86/a", "85/a"], ["14/a"])}
PROMPTS = {
    "12": "A person reading a book in a cozy chair.",
    "14": "A person meditating in a quiet room.",
    "40": "A person doing sit-ups.",
    "44": "A person playing catch in the backyard.",
    "58": "A person building a model.",
    "85": "A person playing a sport in the backyard.",
    "86": "A person performing a simple magic trick.",
}

groups = {e["src"]: e for e in index() if e["bench"] == "DA"}


def stems(src):
    return [str(s) for s in load_group(groups[src]["file"])["stems"]]


def hf_path(stem):
    model, prompt, variant = stem.split("__")
    return f"{model}/{prompt}/{variant.removesuffix('_2s')}.mp4"


def pct(ref, x):
    """Share of reference values below x (ties count half)."""
    return float(np.mean(ref < x) + 0.5 * np.mean(ref == x))


real_st = stems("Pexels")
real_pos = {s.split("__")[1]: i for i, s in enumerate(real_st)}
real_sc = {m: SC[f"DA|2s|Pexels|{k}"] for m, k in METHODS.items()}
real_step = MO["DA|2s|Pexels|step"]

rows = []
for gen in ("CogVideoX5B", "Veo"):
    st = stems(gen)
    sc = {m: SC[f"DA|2s|{gen}|{k}"] for m, k in METHODS.items()}
    step = MO[f"DA|2s|{gen}|step"]
    # reference only: the same rule with TideNB-K (rank by the raw score; many missed clips tie at percentile 0)
    order = [i for i in np.argsort(sc["TideNB-K"], kind="stable") if st[i].split("__")[1] in real_pos]
    print(f"{gen}: rule applied to TideNB-K would pick missed {[hf_path(st[i]) for i in order[:3]]}, "
          f"caught {hf_path(st[order[-1]])} (not watched)")
    pos = {"/".join(hf_path(x).split("/")[1:]).removesuffix(".mp4"): i for i, x in enumerate(st)}
    missed, caught = WATCHED[gen]
    for kind, ids in (("missed", [pos[c] for c in missed]), ("caught", [pos[c] for c in caught])):
        for i in ids:
            prompt = st[i].split("__")[1]
            j = real_pos[prompt]
            row = dict(gen=gen, kind=kind, file=hf_path(st[i]), prompt_id=prompt, prompt=PROMPTS.get(prompt, "?"),
                       real_file=hf_path(real_st[j]))
            for m in METHODS:
                row[f"pct_{m}"] = round(pct(real_sc[m], sc[m][i]), 3)
            row["pct_motion"] = round(pct(real_step, step[i]), 3)
            row["real_pct_TideNB-K"] = round(pct(np.delete(real_sc["TideNB-K"], j), real_sc["TideNB-K"][j]), 3)
            row["real_pct_motion"] = round(pct(np.delete(real_step, j), real_step[j]), 3)
            rows.append(row)

with open(FIGDATA / "deepaction_picks.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("score percentiles among the 100 real Pexels clips (0 = below every real clip, 1 = above every real clip)")
print(f"{'gen':12s}{'kind':8s}{'file':24s} STALL HardNB TideNB  K    motion | real file          K    motion | prompt")
for r in rows:
    print(f"{r['gen']:12s}{r['kind']:8s}{r['file']:24s} {r['pct_STALL']:5.2f} {r['pct_HardNB']:6.2f} {r['pct_TideNB']:6.2f} "
          f"{r['pct_TideNB-K']:5.2f} {r['pct_motion']:6.2f} | {r['real_file']:18s} {r['real_pct_TideNB-K']:4.2f} "
          f"{r['real_pct_motion']:6.2f} | {r['prompt']}")
