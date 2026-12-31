"""Step 3: failure-case analysis.

(a) per-axis deviation ratio r_k (spatial clip mean; temporal steps) for every generator
(b) band energy ratios: H (all band axes) vs T (TIDE bank) in both branches
(c) ratio along each eigen-direction of the bank operator P = D^T D / M, against its eigenvalue
(d) dilution: separation of the bank part vs the orthogonal remainder of the band energy
(e) motion descriptors of real clips, detected generated clips and missed generated clips

Outputs: figdata/ratio_*.dat, figdata/bankdir_*.dat, figdata/failure_*.csv, printed summaries.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, FIGDATA, HELDOUT_BENCH, STALL_BENCH, auroc  # noqa: E402
from methods import BAND_S, BAND_T, D_TB, E_TB, index, load_group  # noqa: E402

idx = [e for e in index() if not e["bench"].startswith("AEGIScrf")]
G = {(e["bench"], e["win"], e["src"]): load_group(e["file"]) for e in idx}
real_keys = defaultdict(list)
gen_keys = []
for e in idx:
    k = (e["bench"], e["win"], e["src"])
    (real_keys[k[:2]].append(k) if e["is_real"] else gen_keys.append(k))
gen_keys.sort()
SC = np.load(FIGDATA / "scores.npz")
MO = np.load(CACHE / "motion.npz")


def cat(keys, f):
    return np.concatenate([f(G[k]) for k in keys])


def valid_steps(g, A):
    """A [N,T-1,...] -> rows of valid steps only"""
    return A[~g["zm"]]


# eigen-directions of the two bank operators (spatial band, temporal band)
def eig_desc(D):
    w, U = np.linalg.eigh(D.T @ D / len(D))
    o = np.argsort(w)[::-1]
    return w[o], U[:, o]


lamS, US = eig_desc(D_TB)
lamT, UT = eig_desc(E_TB)


def smooth(x, w=25):
    k = np.ones(w) / w
    return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


rows = []
spat_logr, temp_logr = {}, {}
dirS, dirT = {}, {}
for k in gen_keys:
    R = real_keys[k[:2]]
    g = G[k]
    yb_r = cat(R, lambda x: x["ybar"].astype(np.float64))
    yb_g = g["ybar"].astype(np.float64)
    # (a) per-axis ratios
    rk = (yb_g ** 2).mean(0) / (yb_r ** 2).mean(0)
    spat_logr[k] = np.log(rk)
    z2r = sum(G[j]["z2sum"] for j in R) / sum(int(G[j]["nz"]) for j in R)
    z2g = g["z2sum"] / int(g["nz"])
    temp_logr[k] = np.log(z2g / z2r)
    # (b) band and bank energy ratios
    vr, vg = yb_r[:, BAND_S], yb_g[:, BAND_S]
    Hr, Hg = (vr ** 2).mean(1), (vg ** 2).mean(1)
    Tr, Tg = ((vr @ D_TB.T) ** 2).mean(1), ((vg @ D_TB.T) ** 2).mean(1)
    zr = np.concatenate([valid_steps(G[j], G[j]["Zb"].astype(np.float64)) for j in R])
    zg = valid_steps(g, g["Zb"].astype(np.float64))
    Htr, Htg = (zr ** 2).mean(1), (zg ** 2).mean(1)
    Ttr, Ttg = ((zr @ E_TB.T) ** 2).mean(1), ((zg @ E_TB.T) ** 2).mean(1)
    # (c) ratio along every bank eigen-direction
    dirS[k] = np.log(((vg @ US) ** 2).mean(0) / ((vr @ US) ** 2).mean(0))
    dirT[k] = np.log(((zg @ UT) ** 2).mean(0) / ((zr @ UT) ** 2).mean(0))
    row = dict(bench=k[0], win=k[1], gen=k[2],
               rH=Hg.mean() / Hr.mean(), rT=Tg.mean() / Tr.mean(),
               rHt=Htg.mean() / Htr.mean(), rTt=Ttg.mean() / Ttr.mean(),
               # minor-band geometric-mean ratio as in the HardNB paper
               r_minor=float(np.exp(np.log(rk[901:1021]).mean())), r_dom=float(np.exp(np.log(rk[:150]).mean())),
               r_mid=float(np.exp(np.log(rk[150:901]).mean())))
    for m in ("STALL", "HardNB", "TideNB", "TideNB_full", "HardNB_spat", "TideNB_spat", "TIDE_spat_only",
              "HardNB_temp", "TIDE_temp_only"):
        f = SC[f"{k[0]}|{k[1]}|{k[2]}|{m}"]
        r = np.concatenate([SC[f"{j[0]}|{j[1]}|{j[2]}|{m}"] for j in R])
        row[f"auc_{m}"] = auroc(f, r)
    # (e) motion: real vs detected vs missed generated clips (TideNB_full; missed = below the real median)
    fs = SC[f"{k[0]}|{k[1]}|{k[2]}|TideNB_full"]
    rs = np.concatenate([SC[f"{j[0]}|{j[1]}|{j[2]}|TideNB_full"] for j in R])
    missed = fs < np.median(rs)
    row["frac_missed"] = float(missed.mean())
    for d in ("step", "smooth", "coher", "drift", "static"):
        mg = MO[f"{k[0]}|{k[1]}|{k[2]}|{d}"]
        mr = np.concatenate([MO[f"{j[0]}|{j[1]}|{j[2]}|{d}"] for j in R])
        row[f"{d}_real"] = float(np.median(mr))
        row[f"{d}_gen"] = float(np.median(mg))
        row[f"{d}_missed"] = float(np.median(mg[missed])) if missed.any() else np.nan
        row[f"{d}_found"] = float(np.median(mg[~missed])) if (~missed).any() else np.nan
        row[f"auc_motion_{d}"] = auroc(mg, mr)       # how well the descriptor alone separates
    rows.append(row)

with open(FIGDATA / "failure_per_generator.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

# ----------------------------------------------------------------------------- printed summaries
print(f"{'gen':28s}{'rH':>6s}{'rT':>6s}{'rHt':>6s}{'rTt':>6s}{'rMin':>6s}{'rDom':>6s} | {'H_s':>6s}{'T_s':>6s}{'H_t':>6s}{'T_t':>6s} | "
      f"{'step_r':>7s}{'step_g':>7s}{'smo_r':>6s}{'smo_g':>6s}{'coh_r':>6s}{'coh_g':>6s}{'miss':>5s}")
for r in sorted(rows, key=lambda r: r["auc_TideNB_full"]):
    print(f"{r['bench'][:6]+'/'+r['gen'][:20]:28s}{r['rH']:6.2f}{r['rT']:6.2f}{r['rHt']:6.2f}{r['rTt']:6.2f}{r['r_minor']:6.2f}{r['r_dom']:6.2f} | "
          f"{r['auc_HardNB_spat']:6.3f}{r['auc_TIDE_spat_only']:6.3f}{r['auc_HardNB_temp']:6.3f}{r['auc_TIDE_temp_only']:6.3f} | "
          f"{r['step_real']:7.2f}{r['step_gen']:7.2f}{r['smooth_real']:6.2f}{r['smooth_gen']:6.2f}{r['coher_real']:6.2f}{r['coher_gen']:6.2f}{r['frac_missed']:5.2f}")

A = np.array([[r["rH"], r["rT"], r["rHt"], r["rTt"]] for r in rows])
print("\nshare of generators with rT > rH (spatial): %d/%d ; rTt > rHt (temporal): %d/%d" %
      ((A[:, 1] > A[:, 0]).sum(), len(A), (A[:, 3] > A[:, 2]).sum(), len(A)))
print("geo-mean ratios over 35 gens: rH %.3f rT %.3f | rHt %.3f rTt %.3f" % tuple(np.exp(np.log(A).mean(0))))

# (c) bank eigen-direction ratio vs eigenvalue (median over generators)
mS = np.median(np.stack([dirS[k] for k in gen_keys]), 0)
mT = np.median(np.stack([dirT[k] for k in gen_keys]), 0)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


print("spatial bank: corr(rank of eigenvalue, median log-ratio) Spearman = %.3f ; top-10 dirs ratio %.2f vs last-60 %.2f"
      % (spearman(lamS, mS), np.exp(mS[:10].mean()), np.exp(mS[60:].mean())))
print("temporal bank: Spearman = %.3f ; top-10 dirs ratio %.2f vs last-30 %.2f"
      % (spearman(lamT, mT), np.exp(mT[:10].mean()), np.exp(mT[43:].mean())))
per_gen_rho_S = [spearman(lamS, dirS[k]) for k in gen_keys]
per_gen_rho_T = [spearman(lamT, dirT[k]) for k in gen_keys]
print("per-generator Spearman > 0: spatial %d/35, temporal %d/35" % (sum(x > 0 for x in per_gen_rho_S), sum(x > 0 for x in per_gen_rho_T)))

with open(FIGDATA / "bankdir_spatial.dat", "w") as fh:
    fh.write("j lam medlogr q25 q75\n")
    Q = np.stack([dirS[k] for k in gen_keys])
    for j in range(len(lamS)):
        fh.write(f"{j} {lamS[j]:.6f} {mS[j]:.5f} {np.percentile(Q[:, j], 25):.5f} {np.percentile(Q[:, j], 75):.5f}\n")
with open(FIGDATA / "bankdir_temporal.dat", "w") as fh:
    fh.write("j lam medlogr q25 q75\n")
    Q = np.stack([dirT[k] for k in gen_keys])
    for j in range(len(lamT)):
        fh.write(f"{j} {lamT[j]:.6f} {mT[j]:.5f} {np.percentile(Q[:, j], 25):.5f} {np.percentile(Q[:, j], 75):.5f}\n")

# (a) smoothed per-axis curves for the figure (one column per generator + median)
for name, dct, D in (("spatial", spat_logr, 1024), ("temporal", temp_logr, 1023)):
    M = np.stack([smooth(dct[k]) for k in gen_keys])
    with open(FIGDATA / f"ratio_{name}.dat", "w") as fh:
        fh.write("k med " + " ".join(f"g{i}" for i in range(len(gen_keys))) + "\n")
        for a in range(0, M.shape[1], 3):
            fh.write(f"{a} {np.median(M[:, a]):.4f} " + " ".join(f"{M[i, a]:.4f}" for i in range(len(gen_keys))) + "\n")
with open(FIGDATA / "ratio_columns.txt", "w") as fh:
    for i, k in enumerate(gen_keys):
        fh.write(f"g{i} {k[0]} {k[2]}\n")

# (d) dilution inside the spatial band: bank subspace (top eigen-directions holding half of the bank
# trace) vs its orthogonal remainder. Separation = (mean_gen - mean_real) / sd_real of the energy.
cum = np.cumsum(lamS) / lamS.sum()
r_half = int(np.searchsorted(cum, 0.5) + 1)
cumT = np.cumsum(lamT) / lamT.sum()
rt_half = int(np.searchsorted(cumT, 0.5) + 1)
print(f"\nspatial bank: {r_half} of 120 eigen-directions hold half of the bank trace; temporal: {rt_half} of 73")
sep = defaultdict(list)
for k in gen_keys:
    R = real_keys[k[:2]]
    vr = cat(R, lambda x: x["ybar"].astype(np.float64)[:, BAND_S]) @ US
    vg = G[k]["ybar"].astype(np.float64)[:, BAND_S] @ US
    for name, sl in (("bank_top", slice(0, r_half)), ("rest", slice(r_half, 120)), ("all_band", slice(0, 120))):
        er, eg = (vr[:, sl] ** 2).mean(1), (vg[:, sl] ** 2).mean(1)
        sep[name].append(((eg.mean() - er.mean()) / er.std(), auroc(np.log(eg), np.log(er))))
    er = ((vr ** 2) * lamS).sum(1)
    eg = ((vg ** 2) * lamS).sum(1)
    sep["T (bank weights)"].append(((eg.mean() - er.mean()) / er.std(), auroc(np.log(eg), np.log(er))))
for name, v in sep.items():
    v = np.array(v)
    print(f"  spatial {name:18s} separation {v[:, 0].mean():6.3f}   AUROC {v[:, 1].mean():.4f}")
# correlation of squared coordinates among real clips (noise that does not average out)
k0 = [k for k in real_keys if k[0] in ("CGV",)][0]
vr = cat(real_keys[k0], lambda x: x["ybar"].astype(np.float64)[:, BAND_S]) @ US
C = np.corrcoef((vr ** 2).T)
iu_top = np.triu_indices(r_half, 1)
rest = vr[:, r_half:] ** 2
Cr = np.corrcoef(rest.T)
print("  ComGenVID reals: mean corr of y^2, bank-top block %.3f, rest block %.3f" % (C[:r_half, :r_half][iu_top].mean(),
                                                                                     Cr[np.triu_indices(Cr.shape[0], 1)].mean()))

# (e) pooled motion summary: reals vs found vs missed, per benchmark group
print("\nmotion descriptors (median over generators of per-generator medians)")
for gname, bset in (("STALL bench", STALL_BENCH), ("held-out", HELDOUT_BENCH), ("all", STALL_BENCH + HELDOUT_BENCH)):
    rr = [r for r in rows if r["bench"] in bset]
    line = f"  {gname:12s}"
    for d in ("step", "smooth", "coher", "drift", "static"):
        line += f" {d}: real {np.median([r[d + '_real'] for r in rr]):.3f} found {np.nanmedian([r[d + '_found'] for r in rr]):.3f} missed {np.nanmedian([r[d + '_missed'] for r in rr]):.3f} |"
    print(line)
