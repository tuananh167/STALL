"""Step 6: small plot tables for the report (motion groups, DeepAction pairs) and a check of the bank construction."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGDATA, HELDOUT_BENCH, STALL_BENCH  # noqa: E402
from methods import BAND_S, D_TB, DELTA_T, W_S, unit_rows  # noqa: E402

# the TideNB bank is the raw L24 difference whitened with W_spat, cut to the band and normalised
rebuilt = unit_rows((DELTA_T @ W_S)[:, BAND_S])
print("max |D_TB - rebuilt| =", float(np.abs(D_TB - rebuilt).max()))

FR = list(csv.DictReader(open(FIGDATA / "failure_per_generator.csv", encoding="utf-8")))
with open(FIGDATA / "motion_groups.dat", "w") as fh:
    fh.write("x group stat real found missed\n")
    x = 0
    for stat in ("step", "drift"):
        for gname, bset in (("STALL", STALL_BENCH), ("heldout", HELDOUT_BENCH)):
            rr = [r for r in FR if r["bench"] in bset]
            vals = [np.nanmedian([float(r[f"{stat}_{c}"]) for r in rr]) for c in ("real", "found", "missed")]
            fh.write(f"{x} {gname} {stat} " + " ".join(f"{v:.3f}" for v in vals) + "\n")
            print(stat, gname, ["%.3f" % v for v in vals])
            x += 1

DP = list(csv.DictReader(open(FIGDATA / "deepaction_pairs.csv", encoding="utf-8")))
short = {"BDAnimateDiffLightning": "AnimateDiff-L", "CogVideoX5B": "CogVideoX-5B", "RunwayML": "RunwayML", "Veo": "Veo",
         "VideoPoet": "VideoPoet"}
with open(FIGDATA / "deepaction_pairs.dat", "w") as fh:
    fh.write("x gen moves_more hard_less hard_more full_less full_more hard_all full_all\n")
    for i, r in enumerate(DP):
        fh.write(f"{i} {short[r['gen']]} {float(r['share_gen_moves_more']):.3f} {float(r['pair_less_HardNB']):.3f} "
                 f"{float(r['pair_more_HardNB']):.3f} {float(r['pair_less_TideNB-K']):.3f} {float(r['pair_more_TideNB-K']):.3f} "
                 f"{float(r['pair_HardNB']):.3f} {float(r['pair_TideNB-K']):.3f}\n")
print(open(FIGDATA / "ratio_columns.txt").read())
