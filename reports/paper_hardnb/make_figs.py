"""Figures for the HardNB paper, in the visual style of the STALL paper (sans-serif labels, pastel branch panels:
orange = spatial, blue = temporal; blue = real, red = generated).
Inputs: ../weekly_2026-12-12/{ratio_35gen.npz, hardnb_vs_b0_per_generator.csv, middle_axes_check.csv},
        figs/teaser_cgv.npz (per-clip band energies on ComGenVID), figs/frames/*.png (frames of the demo videos).
Run:  python make_figs.py   ->  figs/fig*.pdf / .png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "stall_pnb_research" / "src"))
from simple_nb import auroc  # noqa: E402
W = HERE.parent / "weekly_2026-12-12"
OUT = HERE / "figs"; OUT.mkdir(exist_ok=True)
FR = OUT / "frames"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                     "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.linewidth": .6, "xtick.color": "#444444", "ytick.color": "#444444",
                     "mathtext.fontset": "dejavusans"})

SP_FILL, SP_EDGE, SP_DARK = "#FCEFDF", "#E8A86B", "#D9822B"
TE_FILL, TE_EDGE, TE_DARK = "#E6F3F8", "#8DBFD3", "#4D93B0"
DARK, GREY = "#3C4043", "#9AA0A6"
REAL, FAKE = "#5B9BD5", "#E15A6B"
DOM, MID, MIN = "#B8C4CE", "#DDE2E6", "#7BC47F"
NEW = "#C0392B"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=220); plt.close(fig)


# ------------------------------------------------------------------ data
d = np.load(W / "ratio_35gen.npz")
kc, k_lo = 1021, 901
keys = [k.split("|") for k in d["keys"]]
R = d["R"][:, :kc]
stall_b = np.array([k[0] in ("CGV", "VF2s", "VF1s", "GV2s", "GV1s") for k in keys])
fail = np.array([k[1] in ("CogVideoX5B", "Veo") for k in keys])
med = lambda sel: np.exp(np.median(np.log(R[sel]), 0))


def sm(x, w=25):
    c = np.ones(w)
    return np.convolve(x, c, "same") / np.convolve(np.ones_like(x), c, "same")


def bands(ax, top, fs=5.8, labels=True):
    for (a, b, c, t) in ((0, 150, DOM, "dominant"), (150, 901, MID, "intermediate"), (901, kc, MIN, "minor")):
        ax.axvspan(a, b, color=c, alpha=.45, lw=0, zorder=0)
        if labels:
            ax.text((a + b) / 2, top, t, ha="center", va="top", fontsize=fs, color=DARK, fontweight="bold")


gen = pd.read_csv(W / "hardnb_vs_b0_per_generator.csv")
gen = gen[gen.group.isin(["cũ", "mới"])].copy()

# ================================================================== Fig. 1  teaser
t = np.load(OUT / "teaser_cgv.npz", allow_pickle=True)
dom, mi, src = t["dom"], t["mi"], t["src"]
real = src == "MSVD"
fig = plt.figure(figsize=(7.0, 2.45))
ax0 = fig.add_axes([0, 0, 1, 1]); ax0.axis("off"); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1)

strips = [("A. Real video (MSVD)", ["msvd_10282_1", "msvd_10282_2", "msvd_9671_2"], REAL),
          ("B. Generated (Sora)", ["sora_11452_1", "sora_11450_1", "sora_10967_1"], FAKE),
          ("C. Generated (Veo 3)", ["veo3b_12553_1", "veo3b_12775_1", "veo3b_12485_2"], FAKE)]
for i, (ttl, fs_, col) in enumerate(strips):
    y0 = 0.68 - i * 0.325
    ax0.add_patch(FancyBboxPatch((0.008, y0 - 0.005), 0.335, 0.295, boxstyle="round,pad=0,rounding_size=0.012",
                                 fc="white", ec=col, lw=1.3, transform=ax0.transAxes))
    ax0.text(0.02, y0 + 0.255, ttl, fontsize=7.2, fontweight="bold", color=DARK, va="center")
    for j, f in enumerate(fs_):
        im = mpimg.imread(FR / f"{f}.png")
        a = fig.add_axes([0.017 + j * 0.108, y0 + 0.012, 0.104, 0.205]); a.imshow(im, aspect="auto"); a.axis("off")
# scatter
ax = fig.add_axes([0.43, 0.17, 0.33, 0.74])
rng = np.random.default_rng(0)
idx_f = rng.permutation(np.where(~real)[0])
ax.scatter(dom[idx_f], mi[idx_f], s=3, color=FAKE, alpha=.45, lw=0, label="generated (Sora, Veo 3)", rasterized=True)
ax.scatter(dom[real], mi[real], s=3, color=REAL, alpha=.55, lw=0, label="real (MSVD)", rasterized=True)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("deviation on dominant axes (0–149)")
ax.set_ylabel("deviation on minor axes (901–1020)")
ax.legend(loc="upper left", frameon=True, framealpha=.9, edgecolor="#cccccc", markerscale=3, fontsize=6.3)
ax.set_xlim(0.12, 6); ax.set_ylim(0.25, 20)
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter  # noqa: E402
for A_, tk in ((ax.xaxis, [0.2, 0.5, 1, 2, 5]), (ax.yaxis, [0.5, 1, 2, 5, 10])):
    A_.set_major_locator(FixedLocator(tk)); A_.set_minor_formatter(NullFormatter())
    A_.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
# marginal AUC annotations (right panel)
axr = fig.add_axes([0.83, 0.17, 0.16, 0.74])
auc_dom = np.mean([auroc(dom[src == s], dom[real]) for s in ("Sora", "VEO3")])
auc_min = np.mean([auroc(mi[src == s], mi[real]) for s in ("Sora", "VEO3")])
vals = [auc_dom, auc_min]
axr.barh([1, 0], vals, color=[GREY, "#2E7D32"], height=.55)
axr.axvline(.5, color="#777777", lw=.6, ls="--")
axr.set_yticks([1, 0]); axr.set_yticklabels(["dominant\naxes", "minor\naxes"], fontsize=6.8)
axr.set_xlim(.3, 1.0); axr.set_xlabel("AUC (ComGenVID)")
for yv, v in zip([1, 0], vals):
    axr.text(v + .015, yv, f"{v:.2f}", va="center", fontsize=6.8, fontweight="bold", color=DARK)
axr.text(.49, 1.42, "chance", fontsize=5.8, color="#777777", ha="right")
save(fig, "fig1_teaser")
print("teaser AUC dom/min", round(auc_dom, 3), round(auc_min, 3))

# ================================================================== Fig. 2  overview (STALL-style pipeline)
fig = plt.figure(figsize=(7.0, 2.05))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 140); ax.set_ylim(0, 41); ax.axis("off")


def arrow(x0, y0, x1, y1, c="#8A8F94", lw=1.1, cs="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=lw, color=c,
                                 connectionstyle=cs, shrinkA=0, shrinkB=0))


def label(x, y, txt, fs=6.2, w="bold", c=DARK, **k):
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, fontweight=w, color=c, **k)


def star(x, y):
    ax.text(x, y, "★", ha="center", va="center", fontsize=7.5, color=NEW)


for i in range(4):
    im = mpimg.imread(FR / f"gen2_1822_{i + 1}.png")
    x0, y0 = 1.5 + i * 1.7, 24 - i * 3.3
    ax.imshow(im, extent=(x0, x0 + 11, y0, y0 + 6.6), zorder=2 + i, aspect="auto")
    ax.add_patch(Rectangle((x0, y0), 11, 6.6, fill=False, lw=.6, ec="white", zorder=2 + i))
label(9.0, 36.0, "Video frames", fs=6.8)
arrow(18.6, 21, 21.5, 21)
ax.add_patch(Polygon([(21.8, 13), (21.8, 29), (29.5, 25), (29.5, 17)], closed=True, fc="#D5D8DC", ec="none"))
label(25.6, 21, "Image\nencoder", fs=6.3)
label(25.6, 10.8, "DINOv3", fs=5.6, w="normal", c="#5F6368")
arrow(30, 21, 33, 21)
for yy in (28, 25, 22, 16):
    ax.add_patch(FancyBboxPatch((33.5, yy), 6.5, 1.9, boxstyle="round,pad=0,rounding_size=0.5", fc="#4A4F55", ec="none"))
    for q in range(3):
        ax.add_patch(Circle((35 + q * 1.6, yy + .95), .3, color="#9AA0A6"))
label(36.75, 19.7, "⋮", fs=8, w="normal")
label(36.75, 33.6, "Frame\nembeddings", fs=6.3)

ax.add_patch(FancyBboxPatch((44, 22.2), 60.5, 17.6, boxstyle="round,pad=0,rounding_size=2", fc=SP_FILL, ec=SP_EDGE, lw=.8))
ax.add_patch(FancyBboxPatch((44, 1.0), 60.5, 19.6, boxstyle="round,pad=0,rounding_size=2", fc=TE_FILL, ec=TE_EDGE, lw=.8))
label(49.6, 24.3, "Spatial", fs=6.8)
label(50.2, 2.8, "Temporal", fs=6.8)
arrow(40.5, 25, 45.5, 31, cs="arc3,rad=-0.15"); arrow(40.5, 18, 45.5, 11.5, cs="arc3,rad=0.15")


def slab(x, y, c):
    ax.add_patch(Polygon([(x, y), (x + 1.6, y + 1.3), (x + 1.6, y + 10.3), (x, y + 9)], fc=c, ec="none"))
    ax.add_patch(Polygon([(x + 1.6, y + 1.3), (x + 2.6, y + 1.3), (x + 2.6, y + 10.3), (x + 1.6, y + 10.3)], fc=c, ec="none", alpha=.6))


def spectrum(x, y, c, w=10, h=8):
    for kk in np.linspace(0, 1, 26):
        v = np.exp(-3.2 * kk) * h
        col, al = (MIN, 1) if kk >= .8 else (c, .45)
        ax.add_patch(Rectangle((x + kk * w, y), w / 30, max(v, .35), fc=col, ec="none", alpha=al))
    ax.add_patch(Rectangle((x + .78 * w, y - .5), .26 * w, h * .45, fill=False, ec=NEW, lw=.7, ls=(0, (2, 1))))


# spatial: clip mean -> whitening -> minor band -> energy
for q in range(4):
    ax.add_patch(Rectangle((47.0 + q * 1.25, 28.4), .9, 4.6, fc=SP_DARK, ec="none", alpha=.35 + .15 * q))
arrow(52.2, 30.7, 53.9, 30.7, c=SP_DARK, lw=.8)
ax.add_patch(Rectangle((54.2, 28.4), 1.1, 4.6, fc=SP_DARK, ec="none"))
label(50.8, 37.0, "Clip mean", fs=5.6); star(56.6, 37.0)
arrow(56.2, 30.7, 59.6, 30.7)
slab(60.2, 25.9, SP_DARK); label(62.0, 37.0, "Whitening", fs=5.6)
arrow(64.2, 30.7, 67.4, 30.7)
spectrum(67.8, 26.6, SP_DARK); label(73.6, 37.0, "Minor-axis\nband", fs=5.6); star(79.8, 38.1)
arrow(79.2, 30.7, 82.6, 30.7)
ax.add_patch(Polygon([(82.9, 26.8), (82.9, 34.6), (90.0, 30.7)], fc=SP_DARK, ec="none", alpha=.85))
label(85.5, 30.7, "Σ", fs=7.5, c="white")
label(86.4, 37.0, "Mean\nenergy", fs=5.6)
arrow(90.4, 30.7, 93.6, 30.7)
label(98.6, 30.7, r"$E_{\mathrm{spat}}$", fs=8, w="normal")

# temporal
for (xx, yy) in ((46.7, 13.4), (48.8, 14.1), (47.1, 11.0), (49.2, 11.6), (47.4, 8.6), (49.5, 9.2)):
    ax.add_patch(FancyBboxPatch((xx, yy), 1.6, .9, boxstyle="round,pad=0,rounding_size=.3", fc=TE_DARK, ec="none", alpha=.7))
label(49.2, 17.6, "Frame\ndifferences", fs=5.3)
arrow(52.0, 11.5, 53.8, 11.5)
ax.add_patch(Circle((57.8, 11.5), 3.8, fc="#D6EAF2", ec=TE_EDGE, lw=.6))
for a in np.linspace(0, np.pi, 6, endpoint=False):
    ax.plot([57.8 - 3.8 * np.cos(a), 57.8 + 3.8 * np.cos(a)], [11.5 - 3.8 * np.sin(a), 11.5 + 3.8 * np.sin(a)], color="white", lw=.5)
label(58.0, 17.6, "Unit\nnorm", fs=5.3)
arrow(61.8, 11.5, 64.0, 11.5)
slab(64.4, 6.8, TE_DARK); label(66.2, 17.6, "Whitening", fs=5.6)
arrow(68.3, 11.5, 70.6, 11.5)
spectrum(71.0, 7.4, TE_DARK); label(76.4, 17.6, "Minor-axis\nband", fs=5.6); star(82.6, 18.7)
arrow(82.3, 11.5, 82.9 + 0.0, 11.5)
ax.add_patch(Polygon([(82.9, 7.6), (82.9, 15.4), (90.0, 11.5)], fc=TE_DARK, ec="none", alpha=.85))
label(85.4, 11.5, "max", fs=5.3, c="white")
label(87.4, 17.6, "Max over\nsteps", fs=5.6)
arrow(90.4, 11.5, 93.6, 11.5)
label(98.6, 11.5, r"$E_{\mathrm{temp}}$", fs=8, w="normal")

# log fusion
arrow(104.8, 30.7, 113.5, 24.2, cs="arc3,rad=-0.2"); arrow(104.8, 11.5, 113.5, 17.8, cs="arc3,rad=0.2")
ax.add_patch(FancyBboxPatch((113.8, 15.3), 11.4, 11.4, boxstyle="round,pad=0,rounding_size=1", fc="#ECEFF1", ec="#5F6368", lw=.8))
label(119.5, 22.8, "log", fs=9)
label(119.5, 18.2, r"$\frac{1}{2}\log E_{s}+\frac{1}{2}\log E_{t}$", fs=5.0, w="normal")
label(118.6, 30.2, "Log fusion", fs=6.0); star(124.3, 30.2)
arrow(125.6, 21, 128.6, 21)
cx, cy, rr = 134.2, 19.5, 4.6
for i in range(24):
    a0 = 180 - i * 7.5
    ax.add_patch(Wedge((cx, cy), rr, a0 - 7.5, a0, width=1.1, fc=plt.cm.RdYlGn_r(i / 23), ec="none", alpha=.85))
ax.plot([cx, cx + 3.3 * np.cos(np.radians(40))], [cy, cy + 3.3 * np.sin(np.radians(40))], color=DARK, lw=1.0)
ax.add_patch(Circle((cx, cy), .45, color=DARK))
label(cx - 3.6, cy - 2.2, "REAL", fs=4.6, c="#2E8B57"); label(cx + 3.6, cy - 2.2, "FAKE", fs=4.6, c=NEW)
ax.text(110.5, 6.0, "★", fontsize=7.5, color=NEW, va="center")
ax.text(112.8, 6.0, "changed in HardNB;\nother blocks as in STALL", fontsize=5.5, color=DARK, va="center")
save(fig, "fig2_overview")

# ================================================================== Fig. 3  per-axis ratio and optimal weight
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.0), gridspec_kw={"width_ratios": [1, 1, 1.05]})
for ax, sel, ttl in ((axs[0], stall_b, "(a) STALL benchmarks, 23 generators"), (axs[1], ~stall_b, "(b) Held-out benchmarks, 12 generators")):
    bands(ax, 2.5)
    for r in R[sel & ~fail]:
        ax.plot(sm(np.log(r)), color="#9AA5B1", lw=.45, alpha=.8)
    for n, r in enumerate(R[sel & fail]):
        ax.plot(sm(np.log(r)), color=FAKE, lw=.9, label="CogVideoX5B, Veo\n(DeepAction)" if n == 0 else None)
    ax.plot(sm(np.log(med(sel))), color=DARK, lw=1.5, label="median")
    ax.axhline(0, color="#777777", lw=.6, ls="--")
    ax.set_title(ttl, loc="left", fontweight="bold", fontsize=6.8)
    ax.set_xlabel("principal axis $k$"); ax.set_ylim(-1.0, 2.55); ax.set_xlim(0, kc)
axs[0].set_ylabel(r"$\log r_k$")
axs[0].legend(loc="center left", frameon=False, bbox_to_anchor=(0.0, .70), fontsize=5.8)
axs[1].legend(loc="center left", frameon=False, bbox_to_anchor=(0.0, .68), fontsize=5.8)
ax = axs[2]
bands(ax, 1.02)
w = sm(1 - 1 / med(stall_b | ~stall_b))
ax.plot(w, color=DARK, lw=1.5, label=r"optimal $w_k = 1 - 1/r_k$")
band = np.zeros(kc); band[k_lo:] = w[k_lo:].mean()
ax.plot(band, color="#2E7D32", lw=1.5, ls="--", label="HardNB weights")
ax.axhline(0, color="#777777", lw=.6)
ax.set_ylim(-.6, 1.05); ax.set_xlim(0, kc); ax.set_yticks([-.5, 0, .5])
ax.set_title("(c) Optimal weight vs. HardNB", loc="left", fontweight="bold", fontsize=6.8)
ax.set_xlabel("principal axis $k$"); ax.set_ylabel("weight")
ax.legend(loc="center left", frameon=False, bbox_to_anchor=(0, .62), fontsize=5.8)
fig.tight_layout(pad=.35, w_pad=.8)
save(fig, "fig3_ratio")

# ================================================================== Fig. 4  correlated noise
tt = pd.read_csv(W / "middle_axes_check.csv")
order = ["dau 0-149", "giua 150-900", "duoi 901-1020", "giua+duoi", "ca 0-1020"]
lab = ["dom.", "int.", "minor", "int.+\nminor", "all"]
m = tt.groupby("band")[["z_ideal", "z_real", "auroc"]].mean().loc[order]
fig, axs = plt.subplots(1, 2, figsize=(3.35, 1.8), gridspec_kw={"width_ratios": [1.35, 1]})
x = np.arange(len(order))
hl = ["#90A4AE", "#90A4AE", "#2E7D32", "#90A4AE", "#90A4AE"]
ax = axs[0]
ax.bar(x - .2, m.z_ideal, .4, color="#DDE2E6", label="independent axes (model)")
ax.bar(x + .2, m.z_real, .4, color=hl, label="measured")
ax.axhline(0, color="#555555", lw=.5); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=5.6)
ax.set_ylabel("separation"); ax.set_ylim(-2.5, 17.5)
ax.legend(frameon=False, fontsize=5.3, loc="upper left")
ax.set_title("(a) Separation", loc="left", fontweight="bold", fontsize=6.8)
ax = axs[1]
ax.bar(x, m.auroc, .62, color=hl)
ax.set_ylim(.25, .95); ax.axhline(.5, color="#555555", lw=.5, ls="--")
ax.set_xticks(x); ax.set_xticklabels([l.replace("\n", "") for l in lab], fontsize=5.6, rotation=50, ha="right", rotation_mode="anchor"); ax.set_ylabel("AUC")
ax.set_title("(b) Detection", loc="left", fontweight="bold", fontsize=6.8)
fig.tight_layout(pad=.25, w_pad=.6)
save(fig, "fig4_noise")

# ================================================================== Fig. 5  per-generator AUC
NAME = {"CGV": "ComGenVID", "VF2s": "VideoFeedback", "VF1s": "VideoFeedback", "GV2s": "GenVideo", "GV1s": "GenVideo",
        "AEGIS": "AEGIS", "GBPP": "GenBuster++", "GBMINI": "GenBuster-200K", "DEEPACTION": "DeepAction"}
gen["bench"] = gen.set.map(NAME)
gen["held"] = gen.group == "mới"
g = gen.sort_values(["held", "auc_b0"]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(3.35, 1.6))
x = np.arange(len(g)) + g.held.values * 1.2
for xi, r in zip(x, g.itertuples()):
    sig = r.ci_lo > 0
    ax.plot([xi, xi], [r.auc_b0, r.auc_hn], color=FAKE if sig else GREY, lw=1.0, alpha=.8, zorder=1)
ax.scatter(x, g.auc_b0, s=9, color=GREY, label="STALL", zorder=3, lw=0)
ax.scatter(x, g.auc_hn, s=9, color=FAKE, label="HardNB", zorder=3, lw=0)
ax.axhline(.5, color="#777777", lw=.6, ls="--")
sep = (x[~g.held.values].max() + x[g.held.values].min()) / 2
ax.axvline(sep, color="#bbbbbb", lw=.6)
ax.text(x[~g.held.values].mean(), 1.005, "STALL benchmarks (23)", ha="center", fontsize=6, color=DARK)
ax.text(x[g.held.values].mean(), 1.005, "held-out (12)", ha="center", fontsize=6, color=DARK)
ax.set_xticks([]); ax.set_ylabel("AUC"); ax.set_ylim(.38, 1.03)
ax.set_xlabel("generators, sorted by STALL AUC within each group")
ax.legend(loc="lower right", frameon=False, fontsize=6)
fig.tight_layout(pad=.25)
save(fig, "fig5_pergen")
print("ok")
