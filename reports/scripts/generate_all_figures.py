"""Regenerate all 9 plain-English diagnostic figures for STALL_Findings_Report.md.

Reads exclusively from reports/data/ (no GPU or external downloads required) and
writes compact, PDF-friendly 180-DPI PNG figures into reports/figures/.

Usage (from repository root):
    python reports/scripts/generate_all_figures.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

REPO = Path(__file__).resolve().parents[2]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.facecolor": "white",
        }
    )


PALETTE = {
    "Doi_Chung_UCF101": "#1b9e77",
    "Mua_Roi": "#66a61e",
    "Ref_ComGenVid_MSVD": "#377eb8",
    "MSVD": "#377eb8",
    "Quang_Hoc_Duoi_Nuoc": "#ff7f00",
    "Phan_Chieu_Mat_Nuoc": "#e7298a",
    "Quang_Hoc_Noi_Soi": "#d92121",
    "Sora": "#6a3d9a",
    "VEO3": "#333333",
}

LABELS = {
    "Doi_Chung_UCF101": "UCF101 (Everyday Control)",
    "Mua_Roi": "Stage Puppetry (Boundary)",
    "Ref_ComGenVid_MSVD": "MSVD (Standard Real Ref)",
    "MSVD": "MSVD (Standard Real Ref)",
    "Quang_Hoc_Duoi_Nuoc": "Underwater (WebUOT)",
    "Phan_Chieu_Mat_Nuoc": "Water Reflections",
    "Quang_Hoc_Noi_Soi": "Clinical Endoscopy",
    "Sora": "Sora AI (ComGenVid)",
    "VEO3": "VEO3 AI (ComGenVid)",
}


def make_fig0_overview(df_b1: pd.DataFrame, df_b2: pd.DataFrame, out_dir: Path) -> None:
    """Figure 1 (file: unified_fig0_dual_failure_overview.png)."""
    g_ucf = df_b1[df_b1["group"] == "Doi_Chung_UCF101"]
    g_puppet = df_b1[df_b1["group"] == "Mua_Roi"]
    g_uw = df_b1[df_b1["group"] == "Quang_Hoc_Duoi_Nuoc"]
    g_water = df_b1[df_b1["group"] == "Phan_Chieu_Mat_Nuoc"]
    g_endo = df_b1[df_b1["group"] == "Quang_Hoc_Noi_Soi"]

    g_msvd = df_b2[df_b2["source_model"] == "MSVD"]
    g_fakes = df_b2[df_b2["subset"] == "annotated"]
    g_ev_all = g_fakes[g_fakes["final_score"] >= 0.0903]
    g_ev_hi = g_fakes[g_fakes["final_score"] >= 0.24035348481280905]
    g_typeA = g_fakes[g_fakes["archetype_00903"] == "A_TempMasked_SpatFake"]
    g_caught_s = df_b2[(df_b2["source_model"] == "Sora") & (df_b2["final_score"] < 0.0903)]
    g_caught_v = df_b2[(df_b2["source_model"] == "VEO3") & (df_b2["final_score"] < 0.0903)]
    g_hi_s = df_b2[(df_b2["source_model"] == "Sora") & (df_b2["final_score"] >= 0.24035348481280905)]
    g_hi_v = df_b2[(df_b2["source_model"] == "VEO3") & (df_b2["final_score"] >= 0.24035348481280905)]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.75), dpi=180, gridspec_kw={"width_ratios": [1.08, 1.05]}
    )

    rows_a = [
        ("UCF101 — Everyday Control\n(N=119)", g_ucf["final_score"].values, "#1b9e77", False),
        ("Sora+VEO3 — Top Missed AI\n(≥0.24, N=218) [Branch 2]", g_ev_hi["final_score"].values, "#6a3d9a", True),
        ("Stage Puppetry — Boundary\n(N=39)", g_puppet["final_score"].values, "#66a61e", False),
        ("MSVD — Standard Real\n(N=1,698)", g_msvd["final_score"].values, "#377eb8", False),
        ("Sora+VEO3 — Missed AI\n(≥0.09, N=787) [Branch 2]", g_ev_all["final_score"].values, "#984ea3", True),
        ("Underwater — Real Optical\n(N=128) [Branch 1]", g_uw["final_score"].values, "#ff7f00", False),
        ("Water Reflections — Real\n(N=45) [Branch 1]", g_water["final_score"].values, "#e7298a", False),
        ("Sora+VEO3 — All Frontier AI\n(N=3,400)", g_fakes["final_score"].values, "#555555", True),
        ("Clinical Endoscopy — Real\n(N=122) [Branch 1]", g_endo["final_score"].values, "#d92121", False),
    ]

    for i, (lbl, vals, col, is_ai) in enumerate(rows_a):
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax1.hlines(i, q10, q90, color=col, lw=1.5, alpha=0.65)
        ax1.barh(
            i,
            q75 - q25,
            left=q25,
            height=0.52,
            color=col,
            alpha=0.82 if not is_ai else 0.72,
            edgecolor="#222222" if is_ai else col,
            linewidth=0.85,
            hatch="///" if is_ai else None,
        )
        ax1.plot(q50, i, "o", color="white", markeredgecolor="#111111", markersize=5.2, markeredgewidth=1.2, zorder=5)
        ax1.text(
            min(q90 + 0.015, 0.78),
            i,
            f"med={q50:.3f}",
            va="center",
            fontsize=7.6,
            fontweight="bold" if i in [1, 4, 6, 8] else "normal",
            color="#222222",
        )

    ax1.axvline(0.0380, color="#b2182b", linestyle=":", lw=1.2, label="10% false-alarm cutoff (0.038)")
    ax1.axvline(0.0903, color="#111111", linestyle="--", lw=1.35, label="Standard cutoff (0.090)")
    ax1.axvline(0.2404, color="#377eb8", linestyle="-.", lw=1.1, label="MSVD real median (0.240)")

    ax1.set_yticks(np.arange(len(rows_a)))
    yt = ax1.set_yticklabels([r[0] for r in rows_a], fontsize=7.6)
    for i, r in enumerate(rows_a):
        if r[3]:
            yt[i].set_color("#4b2870")
            yt[i].set_fontweight("bold")
        elif i in [5, 6, 8]:
            yt[i].set_color("#990000")
            yt[i].set_fontweight("bold")
    ax1.invert_yaxis()
    ax1.set_xlim(-0.01, 0.93)
    ax1.set_xlabel("STALL Score (box = middle 50%, dot = median, line = 10th–90th pct)")
    ax1.set_title("(a) Score Overlap: Real Optical Clips Drop Into AI Range (hatched = AI)")
    ax1.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.95)

    # Panel (b): Tail-Deviation Phase Space
    pts = [
        ("UCF101 (Real)", g_ucf, "#1b9e77", "o", 80, (0.58, 1.54), "left"),
        ("MSVD (Real)", g_msvd, "#377eb8", "o", 90, (1.08, 1.72), "center"),
        ("Puppetry (Real)", g_puppet, "#66a61e", "o", 75, (1.56, 1.52), "left"),
        ("Top Missed Sora\n(AI ≥0.24)", g_hi_s, "#6a3d9a", "^", 90, (0.56, 1.00), "left"),
        ("Top Missed VEO3\n(AI ≥0.24)", g_hi_v, "#984ea3", "^", 90, (1.33, 0.96), "left"),
        ("Type A AI:\nMotion-Masked (B2)", g_typeA, "#cc4c02", "^", 95, (1.92, 1.72), "center"),
        ("Underwater\n(Real - B1)", g_uw, "#ff7f00", "s", 95, (2.98, 1.57), "left"),
        ("Water Reflections\n(Real - B1)", g_water, "#e7298a", "s", 100, (1.36, 2.17), "center"),
        ("Caught Sora\n(AI <0.09)", g_caught_s, "#444444", "X", 90, (2.25, 2.53), "center"),
        ("Endoscopy\n(Real - B1)", g_endo, "#d92121", "s", 110, (2.94, 1.91), "center"),
        ("Caught VEO3\n(AI <0.09)", g_caught_v, "#111111", "X", 90, (3.44, 2.50), "center"),
    ]

    ax2.add_patch(Ellipse((1.15, 1.28), width=0.66, height=0.42, facecolor="#1b9e77", alpha=0.10, edgecolor="#1b9e77", lw=1.0, ls="--"))
    ax2.text(
        1.14, 1.90, "Zone 1: Normal Real Core\n(Real ≈ Top Missed AI)",
        ha="center", fontsize=7.3, color="#0d6b4e", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#eefaf4", ec="#1b9e77", lw=0.75),
    )

    ax2.add_patch(Ellipse((2.38, 1.37), width=0.76, height=0.40, facecolor="#ff7f00", alpha=0.10, edgecolor="#ff7f00", lw=1.0, ls="--"))
    ax2.text(
        2.80, 1.00, "Zone 2: Single-Signal Overlap\n(Underwater Real ≈ Type A AI)",
        ha="center", fontsize=7.3, color="#a84e00", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#fff6ec", ec="#ff7f00", lw=0.75),
    )

    ax2.add_patch(Ellipse((2.68, 2.25), width=1.42, height=0.52, facecolor="#d92121", alpha=0.08, edgecolor="#d92121", lw=1.0, ls="--"))
    ax2.text(
        2.88, 2.76, "Zone 3: Dual Outlier Overlap\n(Endoscopy & Water ≈ Caught AI)",
        ha="center", fontsize=7.3, color="#990000", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#fff0f0", ec="#d92121", lw=0.75),
    )

    for lbl, sdf, col, mk, sz, (tx, ty), ha in pts:
        sx, sy = sdf["s_pc_769_1024"].values, sdf["t_pc_769_1023"].values
        mx, my = float(np.median(sx)), float(np.median(sy))
        x25, x75 = np.percentile(sx, [25, 75])
        y25, y75 = np.percentile(sy, [25, 75])
        ax2.plot([x25, x75], [my, my], color=col, lw=1.0, alpha=0.38, zorder=2)
        ax2.plot([mx, mx], [y25, y75], color=col, lw=1.0, alpha=0.38, zorder=2)
        ax2.scatter([mx], [my], s=sz, color=col, marker=mk, edgecolors="white", linewidths=0.8, zorder=4)
        ax2.annotate(
            lbl, xy=(mx, my), xytext=(tx, ty), ha=ha, va="center",
            fontsize=7.0, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.75, shrinkA=2, shrinkB=4),
            zorder=5,
        )

    ax2.axhline(1.0, color="gray", linestyle=":", lw=0.9, alpha=0.55)
    ax2.axvline(1.0, color="gray", linestyle=":", lw=0.9, alpha=0.55)
    ax2.set_xlabel("Finest Frame-Detail Deviation — PC 769–1024 (1.0 = normal)")
    ax2.set_ylabel("Finest Motion-Detail Deviation — PC 769–1023")
    ax2.set_title("(b) Three Overlap Zones in the Smallest 25% Visual Details")
    ax2.set_xlim(0.50, 3.92)
    ax2.set_ylim(0.84, 2.92)

    leg_elems = [
        Line2D([0], [0], marker="o", color="w", label="Normal Real Video", markerfacecolor="#377eb8", markersize=6.5),
        Line2D([0], [0], marker="s", color="w", label="Real Optical (Branch 1 False Alarm)", markerfacecolor="#d92121", markersize=6.5),
        Line2D([0], [0], marker="^", color="w", label="Missed AI (Branch 2 Slipped Past)", markerfacecolor="#6a3d9a", markersize=6.5),
        Line2D([0], [0], marker="X", color="w", label="Caught AI Video", markerfacecolor="#222222", markersize=6.5),
    ]
    ax2.legend(handles=leg_elems, loc="upper left", fontsize=7.1, frameon=True, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(out_dir / "unified_fig0_dual_failure_overview.png", dpi=180, bbox_inches="tight")
    plt.close()


def make_b1_figures(b1: dict, df_453: pd.DataFrame, df_cgv: pd.DataFrame, out_dir: Path) -> None:
    """Figures 3–6 (files: branch1_fig1..4.png)."""
    fakes_fin = df_cgv.loc[df_cgv["subset"] == "annotated", "final_score"].values
    fakes_s = df_cgv.loc[df_cgv["subset"] == "annotated", "spat_pct"].values
    fakes_t = df_cgv.loc[df_cgv["subset"] == "annotated", "temp_pct"].values

    bar_keys = [
        "Doi_Chung_UCF101",
        "Mua_Roi",
        "Ref_ComGenVid_MSVD",
        "Quang_Hoc_Duoi_Nuoc",
        "Phan_Chieu_Mat_Nuoc",
        "Quang_Hoc_Noi_Soi",
    ]

    # Fig 3: ROC Curves + Real False Alarm Bars
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.5), dpi=180)
    roc_order = [
        ("Doi_Chung_UCF101", df_453.loc[df_453["group"] == "Doi_Chung_UCF101", "final_score"].values),
        ("Mua_Roi", df_453.loc[df_453["group"] == "Mua_Roi", "final_score"].values),
        ("Ref_ComGenVid_MSVD", df_cgv.loc[df_cgv["source_model"] == "MSVD", "final_score"].values),
        ("Quang_Hoc_Duoi_Nuoc", df_453.loc[df_453["group"] == "Quang_Hoc_Duoi_Nuoc", "final_score"].values),
        ("Phan_Chieu_Mat_Nuoc", df_453.loc[df_453["group"] == "Phan_Chieu_Mat_Nuoc", "final_score"].values),
        ("Quang_Hoc_Noi_Soi", df_453.loc[df_453["group"] == "Quang_Hoc_Noi_Soi", "final_score"].values),
    ]
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Coin Flip (AUC = 0.500)")
    for key, sc_r in roc_order:
        fpr, tpr, _ = roc_curve(np.r_[np.ones(len(sc_r)), np.zeros(len(fakes_fin))], np.r_[sc_r, fakes_fin])
        info = b1["section1_core"][key]["auc_vs_pooled"]
        ax1.plot(
            fpr,
            tpr,
            lw=2.0,
            linestyle="--" if key == "Ref_ComGenVid_MSVD" else "-",
            color=PALETTE[key],
            label=f"{LABELS[key]}: {info['auc']:.3f} [{info['auc_ci95'][0]:.2f}, {info['auc_ci95'][1]:.2f}]",
        )
    ax1.set_xlabel("AI Clips Passing as Real (Miss Rate)")
    ax1.set_ylabel("Real Clips Correctly Kept as Real")
    ax1.set_title("(a) Detection Curves vs. 3,400 Sora & VEO3 AI Clips")
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)

    y_pos = np.arange(len(bar_keys))
    h = 0.36
    fpr_y = [b1["section1_core"][k]["fpr_youden"]["pct"] for k in bar_keys]
    ey_lo = [fpr_y[i] - b1["section1_core"][k]["fpr_youden"]["ci95"][0] for i, k in enumerate(bar_keys)]
    ey_hi = [b1["section1_core"][k]["fpr_youden"]["ci95"][1] - fpr_y[i] for i, k in enumerate(bar_keys)]
    fpr_c = [b1["section1_core"][k]["fpr_cgv"]["pct"] for k in bar_keys]
    ec_lo = [fpr_c[i] - b1["section1_core"][k]["fpr_cgv"]["ci95"][0] for i, k in enumerate(bar_keys)]
    ec_hi = [b1["section1_core"][k]["fpr_cgv"]["ci95"][1] - fpr_c[i] for i, k in enumerate(bar_keys)]

    ax2.barh(y_pos - h / 2, fpr_y, height=h, color="#2b5c8f", alpha=0.9, label="Standard cutoff (< 0.090)", xerr=[ey_lo, ey_hi], capsize=2.8, error_kw={"lw": 1.0})
    ax2.barh(y_pos + h / 2, fpr_c, height=h, color="#d95f02", alpha=0.88, label="Balanced cutoff (< 0.164)", xerr=[ec_lo, ec_hi], capsize=2.8, error_kw={"lw": 1.0})
    for i in range(len(bar_keys)):
        ax2.text(min(fpr_y[i] + ey_hi[i] + 1.5, 102), y_pos[i] - h / 2, f"{fpr_y[i]:.1f}%", va="center", fontsize=8.0, color="#1f4166", fontweight="bold")
        ax2.text(min(fpr_c[i] + ec_hi[i] + 1.5, 102), y_pos[i] + h / 2, f"{fpr_c[i]:.1f}%", va="center", fontsize=8.0, color="#9a4000", fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{LABELS[k]}\n(N={b1['section1_core'][k]['N']})" for k in bar_keys], fontsize=8.1)
    ax2.invert_yaxis()
    ax2.set_xlabel("Real Videos Wrongly Flagged as AI (%) [95% CI]")
    ax2.set_title("(b) Real-Video False Alarm Rates Across 5 Domains")
    ax2.set_xlim(0, 116)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(out_dir / "branch1_fig1_roc_and_fpr.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Fig 4: Frame vs. Motion Scatter + Split AUC Bars
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.55), dpi=180)
    rng = np.random.RandomState(42)
    fk_idx = rng.choice(len(fakes_s), size=900, replace=False)
    ax1.scatter(fakes_s[fk_idx], fakes_t[fk_idx], s=9, c="#bbbbbb", alpha=0.35, label="Sora & VEO3 AI (900 sample)", zorder=1)
    for key in ["Doi_Chung_UCF101", "Mua_Roi", "Quang_Hoc_Duoi_Nuoc", "Phan_Chieu_Mat_Nuoc", "Quang_Hoc_Noi_Soi"]:
        sub = df_453[df_453["group"] == key]
        ax1.scatter(sub["spat_pct"], sub["temp_pct"], s=21, alpha=0.78, color=PALETTE[key], edgecolors="white", linewidths=0.3, label=LABELS[key], zorder=3)
    xs = np.linspace(0, 1, 200)
    ax1.plot(xs, np.clip(2 * 0.0903 - xs, 0, 1), "k--", lw=1.25, label="Standard cutoff (0.090)")
    ax1.plot(xs, np.clip(2 * 0.1638 - xs, 0, 1), "k:", lw=1.25, label="Balanced cutoff (0.164)")
    ax1.set_xlabel("Single-Frame Realness Score (Spatial)")
    ax1.set_ylabel("Frame-to-Frame Motion Score (Temporal)")
    ax1.set_title("(a) Frame Score vs. Motion Score (453 Real Clips vs. AI)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.93)

    x = np.arange(len(bar_keys))
    w = 0.25
    auc_f = [b1["section1_core"][k]["auc_vs_pooled"]["auc"] for k in bar_keys]
    auc_s = [b1["section1_core"][k]["spat_auc_vs_pooled"]["auc"] for k in bar_keys]
    auc_t = [b1["section1_core"][k]["temp_auc_vs_pooled"]["auc"] for k in bar_keys]
    ax2.bar(x - w, auc_f, width=w, color="#2b5c8f", label="Combined STALL Score")
    ax2.bar(x, auc_s, width=w, color="#e7298a", label="Frame Score Only (Spatial)")
    ax2.bar(x + w, auc_t, width=w, color="#1b9e77", label="Motion Score Only (Temporal)")
    ax2.axhline(0.5, color="red", linestyle="--", lw=1.05, alpha=0.75, label="Coin Flip (0.50)")
    for i in range(len(bar_keys)):
        ax2.text(x[i] - w, auc_f[i] + 0.015, f"{auc_f[i]:.2f}", ha="center", fontsize=7.3, fontweight="bold")
        ax2.text(x[i], auc_s[i] + 0.015, f"{auc_s[i]:.2f}", ha="center", fontsize=7.3, color="#a80054")
        ax2.text(x[i] + w, auc_t[i] + 0.015, f"{auc_t[i]:.2f}", ha="center", fontsize=7.3, color="#0d6b4e")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["UCF101\n(Control)", "Stage\nPuppetry", "MSVD\n(Ref)", "Under-\nwater", "Water\nReflect.", "Clinical\nEndoscopy"], fontsize=8.1)
    ax2.set_ylabel("Separation Score — ROC AUC (vs. 3,400 AI)")
    ax2.set_ylim(0, 1.08)
    ax2.set_title("(b) Separation Split by Single-Frame vs. Motion Branch")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "branch1_fig2_spatial_temporal_scatter.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Fig 5: 6-Band PCA Profiles (Spatial & Temporal)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.5), dpi=180)
    s_cols = ["s_pc_1_64", "s_pc_65_128", "s_pc_129_256", "s_pc_257_512", "s_pc_513_768", "s_pc_769_1024"]
    t_cols = ["t_pc_1_64", "t_pc_65_128", "t_pc_129_256", "t_pc_257_512", "t_pc_513_768", "t_pc_769_1023"]
    band_labels = ["PC 1–64\n(Broad)", "PC\n65–128", "PC\n129–256", "PC\n257–512", "PC\n513–768", "PC 769–1024\n(Finest Tail)"]
    bx = np.arange(6)
    plot_groups = [
        ("Doi_Chung_UCF101", "-", "o", 2.0),
        ("Mua_Roi", "-", "s", 1.9),
        ("MSVD", "--", "^", 1.7),
        ("Quang_Hoc_Duoi_Nuoc", "-", "D", 2.2),
        ("Phan_Chieu_Mat_Nuoc", "-", "v", 2.2),
        ("Quang_Hoc_Noi_Soi", "-", "P", 2.4),
        ("Sora", ":", "x", 2.0),
        ("VEO3", ":", "+", 2.0),
    ]
    for g, ls, mk, lw in plot_groups:
        ax1.plot(bx, [b1["section2_eigenbands"][g]["spatial_6band"][c] for c in s_cols], linestyle=ls, marker=mk, lw=lw, ms=5.0, color=PALETTE[g], label=LABELS[g])
        ax2.plot(bx, [b1["section2_eigenbands"][g]["temporal_6band"][c] for c in t_cols], linestyle=ls, marker=mk, lw=lw, ms=5.0, color=PALETTE[g], label=LABELS[g])
    ax1.axhline(1.0, color="gray", linestyle="-.", lw=0.95, alpha=0.7)
    ax1.text(3.35, 0.78, "Normal Real Baseline = 1.0", fontsize=7.6, color="gray")
    ax1.set_xticks(bx)
    ax1.set_xticklabels(band_labels, fontsize=8.0)
    ax1.set_ylabel("Average Deviation From Normal Real (1.0 = Typical)")
    ax1.set_title("(a) Frame-Detail Deviation Across 6 Feature Bands (Spatial)")
    ax1.set_ylim(0.2, 3.38)
    ax1.legend(loc="upper left", fontsize=7.2, ncol=2, frameon=True, framealpha=0.93)

    ax2.axhline(1.0, color="gray", linestyle="-.", lw=0.95, alpha=0.7)
    ax2.text(0.05, 1.05, "Normal Real Baseline = 1.0", fontsize=7.6, color="gray")
    ax2.set_xticks(bx)
    ax2.set_xticklabels([b.replace("1024", "1023") for b in band_labels], fontsize=8.0)
    ax2.set_ylabel("Average Deviation From Normal Real (1.0 = Typical)")
    ax2.set_title("(b) Motion-Detail Deviation Across 6 Feature Bands (Temporal)")
    ax2.set_ylim(0.2, 2.68)
    ax2.legend(loc="upper left", fontsize=7.2, ncol=2, frameon=True, framealpha=0.93)
    plt.tight_layout()
    plt.savefig(out_dir / "branch1_fig3_6band_pca_profiles.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Fig 6: Confound Controls + Tail Dominance Scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.45), dpi=180)
    c_cats = ["Doi_Chung_UCF101", "Mua_Roi", "Quang_Hoc_Duoi_Nuoc", "Phan_Chieu_Mat_Nuoc", "Quang_Hoc_Noi_Soi"]
    cx = np.arange(len(c_cats))
    w = 0.26
    all_fpr = [b1["section1_core"][c]["fpr_youden"]["pct"] for c in c_cats]
    lit_fpr = [b1["section3_confounds"]["brightness_matched"].get(c, {}).get("fpr_youden", np.nan) for c in c_cats]
    hd_fpr = [b1["section3_confounds"]["resolution_matched_hd"].get(c, {}).get("fpr_youden", np.nan) for c in c_cats]

    ax1.bar(cx - w, all_fpr, width=w, color="#2b5c8f", label="All Clips")
    ax1.bar(cx, lit_fpr, width=w, color="#f2a900", label="Well-Lit Only (Brightness ≥ 90)")
    ax1.bar(cx + w, [0 if np.isnan(v) else v for v in hd_fpr], width=w, color="#b2182b", label="HD Only (≥ 720p)")
    for i, v in enumerate(hd_fpr):
        if np.isnan(v):
            ax1.text(cx[i] + w, 3.0, "N/A", ha="center", fontsize=6.9, color="#666666")
        else:
            ax1.text(cx[i] + w, v + 1.8, f"{v:.0f}%", ha="center", fontsize=6.9, color="#8a1120", fontweight="bold")
    for i in range(len(c_cats)):
        ax1.text(cx[i] - w, all_fpr[i] + 1.8, f"{all_fpr[i]:.0f}%", ha="center", fontsize=6.9, color="#1f4166", fontweight="bold")
        ax1.text(cx[i], lit_fpr[i] + 1.8, f"{lit_fpr[i]:.0f}%", ha="center", fontsize=6.9, color="#9e6d00", fontweight="bold")

    ax1.set_xticks(cx)
    ax1.set_xticklabels(["UCF101\n(Control)", "Stage\nPuppetry", "Under-\nwater", "Water\nReflect.", "Clinical\nEndoscopy"], fontsize=8.1)
    ax1.set_ylabel("Real Videos Flagged as AI at < 0.090 (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Ruling Out Lighting and Video Resolution as Causes")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)

    for key in c_cats:
        sub = df_453[df_453["group"] == key]
        ax2.scatter(sub["s_pc_769_1024"], sub["spat_pct"], s=21, alpha=0.80, color=PALETTE[key], edgecolors="white", linewidths=0.3, label=LABELS[key])
    rho_s = b1["section2_spearman"]["spat_tail_vs_spat_pct"]["rho"]
    ax2.text(
        0.97, 0.93,
        f"Rank correlation ρ = {rho_s:.4f}\np = 2.66 × 10⁻²⁹⁴\n(N = 453 audited real clips)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.4, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    ax2.axhline(0.05, color="red", linestyle="--", lw=1.0, alpha=0.65)
    ax2.set_xlabel("Finest Frame-Detail Tail Deviation — PC 769–1024")
    ax2.set_ylabel("STALL Single-Frame Score (Spatial)")
    ax2.set_title("(b) Finest Tail Alone Predicts STALL's Score Almost Exactly")
    ax2.set_xlim(0.3, min(6.2, df_453["s_pc_769_1024"].quantile(0.99) + 0.3))
    ax2.set_ylim(-0.03, 1.03)
    ax2.legend(loc="center right", fontsize=7.4, frameon=True, framealpha=0.93)
    plt.tight_layout()
    plt.savefig(out_dir / "branch1_fig4_confound_controls.png", dpi=180, bbox_inches="tight")
    plt.close()


def make_b2_figures(b2: dict, df: pd.DataFrame, out_dir: Path) -> None:
    """Figures 2, 7, 8, 9 (files: branch2_fig1..4.png)."""
    msvd = df[df["source_model"] == "MSVD"]
    sora = df[df["source_model"] == "Sora"]
    veo3 = df[df["source_model"] == "VEO3"]
    fakes = df[df["subset"] == "annotated"]

    # Fig 7 (branch2_fig1): 12-Generator Miss Rates + Tradeoff Curve
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.0), dpi=180, gridspec_kw={"width_ratios": [1.16, 1.0]}
    )
    gen_rows = []
    for name in ["Sora", "VEO3"]:
        g = b2["section1_fnr_overview"]["comgenvid"][name]
        gen_rows.append(
            {
                "label": f"{name} (CGV, N={g['N']:,})",
                "is_frontier": True,
                "fnr_y": g["fnr_youden_00903"]["pct"],
                "fnr_y_ci": g["fnr_youden_00903"]["ci95"],
                "fnr_10": g["fnr_at_msvd_fpr10"]["pct"],
                "fnr_10_ci": g["fnr_at_msvd_fpr10"]["ci95"],
            }
        )
    for name, g in b2["section1_fnr_overview"]["videofeedback"].items():
        if name == "Pooled_VideoFeedback":
            continue
        gen_rows.append(
            {
                "label": f"{name} (VF, N={g['N']:,})",
                "is_frontier": False,
                "fnr_y": g["fnr_youden_00903"]["pct"],
                "fnr_y_ci": g["fnr_youden_00903"]["ci95"],
                "fnr_10": g["fnr_at_vf_fpr10"]["pct"],
                "fnr_10_ci": g["fnr_at_vf_fpr10"]["ci95"],
            }
        )
    gen_rows.sort(key=lambda r: r["fnr_10"], reverse=True)
    y_pos = np.arange(len(gen_rows))
    h = 0.37

    v10 = [r["fnr_10"] for r in gen_rows]
    e10_lo = [v10[i] - gen_rows[i]["fnr_10_ci"][0] for i in range(len(gen_rows))]
    e10_hi = [gen_rows[i]["fnr_10_ci"][1] - v10[i] for i in range(len(gen_rows))]
    vy = [r["fnr_y"] for r in gen_rows]
    ey_lo = [vy[i] - gen_rows[i]["fnr_y_ci"][0] for i in range(len(gen_rows))]
    ey_hi = [gen_rows[i]["fnr_y_ci"][1] - vy[i] for i in range(len(gen_rows))]

    c10 = ["#d92121" if r["is_frontier"] else "#e68a00" for r in gen_rows]
    cy = ["#6a3d9a" if r["is_frontier"] else "#2b5c8f" for r in gen_rows]
    ax1.barh(y_pos - h / 2, v10, height=h, color=c10, alpha=0.88, xerr=[e10_lo, e10_hi], capsize=2.0, error_kw={"lw": 0.85}, label="Miss rate at 10% real false alarms (red = Sora/VEO3)")
    ax1.barh(y_pos + h / 2, vy, height=h, color=cy, alpha=0.88, xerr=[ey_lo, ey_hi], capsize=2.0, error_kw={"lw": 0.85}, label="Miss rate at standard cutoff ≥0.090 (purple = Sora/VEO3)")

    for i in range(len(gen_rows)):
        fw = "bold" if gen_rows[i]["is_frontier"] else "normal"
        ax1.text(v10[i] + e10_hi[i] + 1.0, y_pos[i] - h / 2, f"{v10[i]:.1f}%", va="center", fontsize=7.3, fontweight=fw, color="#8a1120" if gen_rows[i]["is_frontier"] else "#8c5200")
        ax1.text(vy[i] + ey_hi[i] + 1.0, y_pos[i] + h / 2, f"{vy[i]:.1f}%", va="center", fontsize=7.3, fontweight=fw, color="#4b2870" if gen_rows[i]["is_frontier"] else "#1f4166")

    ax1.set_yticks(y_pos)
    yt = ax1.set_yticklabels([r["label"] for r in gen_rows], fontsize=7.9)
    for idx, r in enumerate(gen_rows):
        if r["is_frontier"]:
            yt[idx].set_fontweight("bold")
            yt[idx].set_color("#8a1120")
    ax1.invert_yaxis()
    ax1.set_xlabel("AI Videos Missed as Real (%) [95% CI]")
    ax1.set_title("(a) AI Miss Rates Across 12 Generators (27,773 AI Clips)")
    ax1.set_xlim(0, 82)
    ax1.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.95)

    def fnr_vs_fpr(real_s: np.ndarray, fake_s: np.ndarray):
        fprs = np.linspace(0.01, 0.50, 200)
        taus = np.quantile(real_s, fprs)
        return fprs * 100.0, np.array([100.0 * np.mean(fake_s >= t) for t in taus])

    x_s, y_s = fnr_vs_fpr(msvd["final_score"].values, sora["final_score"].values)
    x_v, y_v = fnr_vs_fpr(msvd["final_score"].values, veo3["final_score"].values)
    x_p, y_p = fnr_vs_fpr(msvd["final_score"].values, fakes["final_score"].values)
    x_g, y_g = fnr_vs_fpr(np.sqrt(msvd["spat_pct"].values * msvd["temp_pct"].values), np.sqrt(fakes["spat_pct"].values * fakes["temp_pct"].values))
    x_m, y_m = fnr_vs_fpr(np.minimum(msvd["spat_pct"].values, msvd["temp_pct"].values), np.minimum(fakes["spat_pct"].values, fakes["temp_pct"].values))

    ax2.plot(x_s, y_s, color="#6a3d9a", lw=2.1, label="Sora — STALL Average")
    ax2.plot(x_v, y_v, color="#1b9e77", lw=2.1, label="VEO3 — STALL Average")
    ax2.plot(x_p, y_p, color="#222222", lw=2.1, label="Pooled Sora+VEO3 — STALL Average")
    ax2.plot(x_g, y_g, color="#ff7f00", lw=1.8, linestyle="--", label="Pooled — Geometric Mean √(S·T)")
    ax2.plot(x_m, y_m, color="#d92121", lw=1.8, linestyle=":", label="Pooled — Stricter Min(S, T)")
    for xv in [5.0, 10.0, 21.3]:
        ax2.axvline(xv, color="gray", linestyle="--", lw=0.85, alpha=0.65)
    ax2.scatter([5.0, 10.0, 21.26], [62.41, 45.24, 23.15], color="#222222", s=35, zorder=5)
    ax2.annotate(
        "5% false alarms → 62.4% AI missed\n(Stricter Min jumps to 81.2%!)",
        xy=(5.0, 62.41), xytext=(12.2, 62.5),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.95), fontsize=7.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff8e7", ec="#d9a036"),
    )
    ax2.annotate("10% false alarms → 45.2% AI missed", xy=(10.0, 45.24), xytext=(18.5, 47.0), arrowprops=dict(arrowstyle="->", color="#444444", lw=0.95), fontsize=7.5, fontweight="bold")
    ax2.annotate("Standard cutoff (21.3% false alarms)\n→ 23.1% AI missed", xy=(21.26, 23.15), xytext=(25.5, 31), arrowprops=dict(arrowstyle="->", color="#444444", lw=0.95), fontsize=7.4)
    ax2.set_xlabel("Allowed False Alarms on Normal Real Videos (%)")
    ax2.set_ylabel("AI Videos Missed as Real (%)")
    ax2.set_title("(b) Tradeoff Curve: Stricter Combining Backfires at Low False Alarms")
    ax2.set_xlim(0, 46)
    ax2.set_ylim(0, 96)
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(out_dir / "branch2_fig1_fnr_and_12generators.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Fig 8 (branch2_fig2): Evasion Archetypes Scatter + Breakdown Bars
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 4.6), dpi=180, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    arch_colors = {
        "Caught": "#c8c8c8",
        "A_TempMasked_SpatFake": "#e7298a",
        "B_SpatMasked_TempFake": "#ff7f00",
        "C2_DualModerate": "#377eb8",
        "C1_DualStrong": "#1b9e77",
    }
    arch_labels = {
        "Caught": "Caught as AI (<0.090, n=2,613)",
        "A_TempMasked_SpatFake": "Type A: Motion hides fake frames (S<5%, n=305)",
        "B_SpatMasked_TempFake": "Type B: Frame hides odd motion (T<5%, n=17)",
        "C2_DualModerate": "Type C2: Moderate pass on both (n=308)",
        "C1_DualStrong": "Type C1: Strong pass on both (S,T≥15%, n=157)",
    }
    xs_a = np.linspace(0, 0.05, 50)
    ax1.fill_between(xs_a, np.maximum(2 * 0.0903 - xs_a, 0.05), 1.0, color="#e7298a", alpha=0.09, zorder=0)
    ax1.axvline(0.05, color="#e7298a", linestyle=":", lw=0.95, alpha=0.6)
    ax1.axhline(0.05, color="#ff7f00", linestyle=":", lw=0.95, alpha=0.6)
    for akey in ["Caught", "C2_DualModerate", "C1_DualStrong", "A_TempMasked_SpatFake", "B_SpatMasked_TempFake"]:
        sub = fakes[fakes["archetype_00903"] == akey]
        ax1.scatter(
            sub["spat_pct"], sub["temp_pct"],
            s=8 if akey == "Caught" else 18,
            alpha=0.35 if akey == "Caught" else 0.78,
            color=arch_colors[akey],
            edgecolors="none" if akey == "Caught" else "white",
            linewidths=0.25, label=arch_labels[akey],
            zorder=2 if akey == "Caught" else 3,
        )
    xs = np.linspace(0, 1, 200)
    ax1.plot(xs, np.clip(2 * 0.0903 - xs, 0, 1), "k--", lw=1.3, label="Standard cutoff (0.090)")
    ax1.plot(xs, np.clip(2 * 0.2404 - xs, 0, 1), color="#444444", linestyle="-.", lw=1.1, label="MSVD real median (0.240)")
    ax1.text(0.015, 0.72, "Type A Zone\n(47.6% of missed\nVEO3 clips!)", fontsize=7.6, color="#a80054", fontweight="bold", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e7298a", alpha=0.92))
    ax1.set_xlabel("Single-Frame Realness Score (Spatial)")
    ax1.set_ylabel("Frame-to-Frame Motion Score (Temporal)")
    ax1.set_title("(a) How 3,400 Sora & VEO3 Clips Pass or Fail STALL")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.95)

    groups_b = [
        ("VEO3\n(349/1,700 missed)", b2["section2_evasion_anatomy"]["archetypes"]["VEO3"]["at_youden_00903"]),
        ("Sora\n(438/1,700 missed)", b2["section2_evasion_anatomy"]["archetypes"]["Sora"]["at_youden_00903"]),
        ("Frontier Pooled\n(787/3,400 missed)", b2["section2_evasion_anatomy"]["archetypes"]["Pooled_Sora_VEO3"]["at_youden_00903"]),
        ("VideoFeedback\n(4,070/24,373 missed)", b2["section2_evasion_anatomy"]["archetypes"]["VideoFeedback_All"]["at_youden_00903"]),
    ]
    yb = np.arange(len(groups_b))
    pA = np.array([g[1]["type_A_temporal_masked_spatial"]["pct_of_evaders"] for g in groups_b])
    pB = np.array([g[1]["type_B_spatial_masked_temporal"]["pct_of_evaders"] for g in groups_b])
    pC2 = np.array([g[1]["type_C2_dual_moderate"]["pct_of_evaders"] for g in groups_b])
    pC1 = np.array([g[1]["type_C1_dual_strong_ge015"]["pct_of_evaders"] for g in groups_b])
    bh = 0.54
    ax2.barh(yb, pA, height=bh, color="#e7298a", label="Type A: Motion hides fake frames (S<5%)")
    ax2.barh(yb, pB, left=pA, height=bh, color="#ff7f00", label="Type B: Frame hides odd motion (T<5%)")
    ax2.barh(yb, pC2, left=pA + pB, height=bh, color="#377eb8", label="Type C2: Moderate pass on both")
    ax2.barh(yb, pC1, left=pA + pB + pC2, height=bh, color="#1b9e77", label="Type C1: Strong pass on both (S,T≥15%)")
    for i in range(len(groups_b)):
        ax2.text(pA[i] / 2, yb[i], f"{pA[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.1, fontweight="bold")
        if pB[i] >= 6.0:
            ax2.text(pA[i] + pB[i] / 2, yb[i], f"{pB[i]:.1f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        else:
            ax2.text(pA[i] + pB[i] / 2, yb[i] - 0.35, f"B:{pB[i]:.1f}%", ha="center", va="center", color="#b85a00", fontsize=7.0, fontweight="bold")
        ax2.text(pA[i] + pB[i] + pC2[i] / 2, yb[i], f"{pC2[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.1, fontweight="bold")
        ax2.text(pA[i] + pB[i] + pC2[i] + pC1[i] / 2, yb[i], f"{pC1[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.1, fontweight="bold")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([g[0] for g in groups_b], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_ylim(3.55, -0.68)
    ax2.set_xlabel("Share of Missed AI Clips at Standard Cutoff ≥0.090 (%)")
    ax2.set_title("(b) Breakdown of Missed AI: Frontier vs. VideoFeedback")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=7.2, frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "branch2_fig2_evasion_archetypes_and_fusion.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Fig 9 (branch2_fig3): Full-Spectrum Mimicry + Discarded Motion Clues
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.55), dpi=180)
    s_cols = ["mean_s_pc_1_64", "mean_s_pc_65_128", "mean_s_pc_129_256", "mean_s_pc_257_512", "mean_s_pc_513_768", "mean_s_pc_769_1024"]
    band_labels = ["PC 1–64\n(Broad)", "PC\n65–128", "PC\n129–256", "PC\n257–512", "PC\n513–768", "PC 769–1024\n(Finest Tail)"]
    bx = np.arange(6)
    profs = b2["section4_signatures_and_metadata"]["profiles"]
    series = [
        ("MSVD_Real", "MSVD Real (Standard, N=1,698)", "#2b5c8f", "--", "o", 2.2),
        ("Sora_Caught_lt00903", "Caught Sora (<0.09, N=1,262)", "#6a3d9a", ":", "x", 2.0),
        ("VEO3_Caught_lt00903", "Caught VEO3 (<0.09, N=1,351)", "#d92121", ":", "+", 2.0),
        ("Frontier_TypeA_TempMasked", "Type A: Motion-Masked AI (N=305)", "#e7298a", "-.", "v", 2.0),
        ("Sora_HighConf_ge0240", "Top Missed Sora (≥0.24, N=124)", "#1b9e77", "-", "s", 2.2),
        ("VEO3_HighConf_ge0240", "Top Missed VEO3 (≥0.24, N=94)", "#ff7f00", "-", "D", 2.2),
    ]
    for key, lbl, col, ls, mk, lw in series:
        ax1.plot(bx, [profs[key][c] for c in s_cols], color=col, linestyle=ls, marker=mk, lw=lw, ms=5.0, label=lbl)
    ax1.axhline(1.0, color="gray", linestyle="-.", lw=0.95, alpha=0.65)
    ax1.text(3.35, 0.80, "Normal Real Baseline = 1.0", fontsize=7.6, color="gray")
    ax1.set_xticks(bx)
    ax1.set_xticklabels(band_labels, fontsize=8.0)
    ax1.set_ylabel("Average Frame Deviation (1.0 = Typical Real)")
    ax1.set_title("(a) Top Missed AI Clips Match Real Video Across All 6 Bands")
    ax1.set_ylim(0.3, 3.68)
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.95)

    res_sig = b2["section4_signatures_and_metadata"]["residual_signals_catching_evaders"]
    feat_specs = [
        ("med_step_norm", "Motion Speed\n(erased by\nL2 scaling)", False),
        ("dir_coherence", "Path Smoothness\n(missed by\n2-frame steps)", True),
        ("frame_spread", "Scene Variety\n(skipped by\nbest-frame max)", False),
        ("step_norm_cv", "Pacing Rhythm\n(AI motion\ntoo uniform)", False),
    ]
    fx = np.arange(len(feat_specs))
    w = 0.25
    auc_veo_ev, auc_veo_hi, auc_sora_ev = [], [], []
    for fkey, _, flip in feat_specs:
        a_ve = res_sig["VEO3_Evader_ge00903"][fkey]["auc_higher_is_real"]
        a_vh = res_sig["VEO3_HighConf_ge0240"][fkey]["auc_higher_is_real"]
        a_se = res_sig["Sora_Evader_ge00903"][fkey]["auc_higher_is_real"]
        if flip:
            a_ve, a_vh, a_se = 1.0 - a_ve, 1.0 - a_vh, 1.0 - a_se
        auc_veo_ev.append(a_ve)
        auc_veo_hi.append(a_vh)
        auc_sora_ev.append(a_se)

    ax2.bar(fx - w, auc_veo_ev, width=w, color="#d92121", alpha=0.88, label="Missed VEO3 (≥0.09, n=349)")
    ax2.bar(fx, auc_veo_hi, width=w, color="#ff7f00", alpha=0.88, label="Top Missed VEO3 (≥0.24, n=94)")
    ax2.bar(fx + w, auc_sora_ev, width=w, color="#6a3d9a", alpha=0.88, label="Missed Sora (≥0.09, n=438)")
    ax2.axhline(0.50, color="black", linestyle="--", lw=1.05, alpha=0.7, label="Coin Flip (AUC = 0.50)")
    for i in range(len(feat_specs)):
        ax2.text(fx[i] - w, auc_veo_ev[i] + 0.011, f"{auc_veo_ev[i]:.3f}", ha="center", fontsize=7.3, fontweight="bold", color="#8a1120")
        ax2.text(fx[i], auc_veo_hi[i] + 0.011, f"{auc_veo_hi[i]:.3f}", ha="center", fontsize=7.3, fontweight="bold", color="#9a4000")
        ax2.text(fx[i] + w, auc_sora_ev[i] + 0.011, f"{auc_sora_ev[i]:.3f}", ha="center", fontsize=7.3, fontweight="bold", color="#4b2870")
    ax2.set_xticks(fx)
    ax2.set_xticklabels([s[1] for s in feat_specs], fontsize=7.8)
    ax2.set_ylabel("Remaining Separation Score (ROC AUC vs. MSVD)")
    ax2.set_ylim(0.42, 0.78)
    ax2.set_title("(b) Motion Clues Discarded by STALL Still Flag Missed AI")
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(out_dir / "branch2_fig3_spectral_and_kinematic_signatures.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Fig 2 (branch2_fig4): Core Imbalance (3.1% vs 499x) + Tail-Damping Stress Test
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=180)
    vshare = b2["section5_window_and_spectral_bound"]["vatex_variance_share_spatial"]
    band_keys = ["s_pc_1_64", "s_pc_65_128", "s_pc_129_256", "s_pc_257_512", "s_pc_513_768", "s_pc_769_1024"]
    raw_var = [vshare[k]["raw_variance_share_pct"] for k in band_keys]
    amp = [vshare[k]["whitening_weight_1_over_lambda_ratio"] for k in band_keys]
    bx = np.arange(6)
    ax1.bar(bx - 0.18, raw_var, width=0.36, color="#2b5c8f", alpha=0.88, label="Share of Normal Real-Video Variation (%)")
    ax1.set_ylabel("Share of Normal Real-Video Variation (%)", color="#1f4166")
    ax1.tick_params(axis="y", labelcolor="#1f4166")
    ax1.set_ylim(0, 50)
    ax1.set_xticks(bx)
    ax1.set_xticklabels(band_labels, fontsize=8.0)
    for i, v in enumerate(raw_var):
        ax1.text(bx[i] - 0.18, v + 1.0, f"{v:.1f}%", ha="center", fontsize=7.5, fontweight="bold", color="#1f4166")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)
    ax1_r.plot(bx + 0.18, amp, color="#d92121", marker="o", lw=2.2, ms=6.0, label="Weight Boost Applied by STALL (log scale)")
    ax1_r.set_yscale("log")
    ax1_r.set_ylabel("Relative Weight Boost vs. PC 1–64 (×)", color="#a80000")
    ax1_r.tick_params(axis="y", labelcolor="#a80000")
    ax1_r.set_ylim(0.7, 1500)
    for i, a in enumerate(amp):
        ax1_r.text(bx[i] + 0.18, a * (1.34 if i < 5 else 1.28), f"{a:.1f}×", ha="center", fontsize=7.6, fontweight="bold", color="#a80000")

    ax1.set_title(f"(a) Core Imbalance: {raw_var[-1]:.1f}% of Real Variation Gets {amp[-1]:.0f}× Weight")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", fontsize=7.3, frameon=True, framealpha=0.95)

    pert = b2["section5_window_and_spectral_bound"]["spectral_tail_damping_bound"][:6]
    p_labels = [
        "Original\n(No Change)",
        "Halve Last 128\n(99.6% match)",
        "Halve Last 256\n(99.0% match)",
        "Zero Last 256\n(95.7% match)",
        "Halve Last 512\n(97.1% match)",
        "Quarter Last 512\n(92.9% match)",
    ]
    px = np.arange(len(pert))
    fnr09 = [p["fnr_youden_00903_pct"] for p in pert]
    fnr16 = [p["fnr_cgv_01638_pct"] for p in pert]
    aucs = [p["auc_vs_msvd"] * 100.0 for p in pert]
    ax2.plot(px, fnr09, color="#d92121", marker="o", lw=2.2, ms=6.0, label="AI Miss Rate @ Standard ≥0.090 (%)")
    ax2.plot(px, fnr16, color="#ff7f00", marker="s", lw=2.0, ms=5.5, linestyle="--", label="AI Miss Rate @ Balanced ≥0.164 (%)")
    ax2.plot(px, aucs, color="#2b5c8f", marker="D", lw=2.2, ms=5.5, label="Separation Score ROC AUC (× 100)")
    ax2.axhline(50.0, color="gray", linestyle=":", lw=1.0, alpha=0.8, label="Coin Flip (AUC = 50%)")
    for i in range(len(pert)):
        if i == 2:
            ax2.text(px[i] + 0.16, fnr09[i] - 5.2, f"{fnr09[i]:.1f}%", ha="left", fontsize=7.6, fontweight="bold", color="#a80000")
        else:
            ax2.text(px[i], fnr09[i] + 3.2, f"{fnr09[i]:.1f}%", ha="center", fontsize=7.5, fontweight="bold", color="#a80000")
        ax2.text(px[i], aucs[i] - 6.2 if i < 5 else aucs[i] + 3.8, f"{aucs[i]/100:.2f}", ha="center", fontsize=7.5, fontweight="bold", color="#1f4166")
    ax2.annotate(
        "Halving the last 256 details\n(99.0% match): 77.4% missed,\nAUC drops to 0.55!",
        xy=(2, 77.44), xytext=(-0.22, 95.0),
        arrowprops=dict(arrowstyle="->", color="#a80000", lw=1.05),
        fontsize=7.3, fontweight="bold", color="#8a1120",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff0f0", ec="#d92121"),
    )
    ax2.set_xticks(px)
    ax2.set_xticklabels(p_labels, fontsize=7.2)
    ax2.set_ylabel("AI Miss Rate (%) / Separation Score (× 100)")
    ax2.set_ylim(-2, 116)
    ax2.set_title("(b) Stress Test: Softening the Finest Tail Breaks STALL (3,400 AI)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=7.2, frameon=True, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(out_dir / "branch2_fig4_spectral_duality_and_perturbation.png", dpi=180, bbox_inches="tight")
    plt.close()


def make_fig10_improvement(imp: dict, out_dir: Path) -> None:
    """Figure 10 (file: improvement_fig10_stall_plus_k.png):
    (a) Real-Camera Motion 'Goldilocks' Band vs. Modern Smooth AI & Earlier Flickery AI
    (b) Head-to-head ROC AUC comparison: Official STALL vs. ShrinkLog vs. One-Sided vs. True Two-Sided STALL+K
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 4.75), dpi=180, gridspec_kw={"width_ratios": [1.02, 1.12]}
    )

    gm = imp["goldilocks_medians"]
    # Panel (a): Goldilocks zone in (med_step, dir_coh) space
    ax1.add_patch(
        Ellipse(
            (3.62, -0.288),
            width=1.32,
            height=0.115,
            facecolor="#1b9e77",
            alpha=0.12,
            edgecolor="#1b9e77",
            lw=1.2,
            ls="--",
            zorder=1,
        )
    )
    ax1.text(
        4.65,
        -0.175,
        "Real-Camera 'Goldilocks' Zone\n(Normal & Optical Real Cameras)",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#0d6b4e",
        bbox=dict(boxstyle="round,pad=0.22", fc="#eefaf4", ec="#1b9e77", lw=0.8),
    )

    pts = [
        ("MSVD (Real)", "MSVD (Real)", "#2b5c8f", "o", (4.55, -0.258), "left"),
        ("VideoFeedback Real (DiDeMo+P70M)", "VF Real", "#377eb8", "o", (4.42, -0.283), "left"),
        ("UCF101 (Real Control)", "UCF101", "#1b9e77", "o", (4.10, -0.320), "left"),
        ("Stage Puppetry (Real)", "Puppetry", "#66a61e", "o", (2.68, -0.312), "right"),
        ("Underwater (Real Optical)", "Underwater\n(Real)", "#ff7f00", "s", (4.88, -0.228), "left"),
        ("Water Reflections (Real Optical)", "Water Refl.\n(Real)", "#e7298a", "s", (2.58, -0.360), "right"),
        ("Clinical Endoscopy (Real Optical)", "Endoscopy\n(Real)", "#d92121", "s", (2.82, -0.262), "right"),
        ("Sora (Modern AI)", "Sora (AI)", "#6a3d9a", "^", (2.40, -0.234), "right"),
        ("VEO3 (Modern AI)", "VEO3 (AI)", "#984ea3", "^", (2.55, -0.197), "left"),
        ("VF:Pika", "Pika (AI)", "#8856a7", "^", (2.35, -0.172), "left"),
        ("VF:Text2Video-Zero", "Text2Video-0\n(AI)", "#b2182b", "v", (5.55, -0.432), "center"),
        ("VF:LVDM", "LVDM (AI)", "#cc4c02", "v", (5.52, -0.352), "left"),
        ("VF:ZeroScope-576w", "ZeroScope\n(AI)", "#d95f02", "v", (5.42, -0.304), "left"),
        ("VF:ModelScope", "ModelScope\n(AI)", "#e68a00", "v", (4.35, -0.388), "center"),
    ]
    for k, lbl, col, mk, (tx, ty), ha in pts:
        x, y = gm[k]["med_step"], gm[k]["dir_coh"]
        ax1.scatter([x], [y], s=76, color=col, marker=mk, edgecolors="white", linewidths=0.8, zorder=4)
        ax1.annotate(
            lbl,
            xy=(x, y),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.75, shrinkA=1.5, shrinkB=4),
            zorder=5,
        )

    ax1.text(
        2.32,
        -0.136,
        "Over-Smoothed Modern AI",
        ha="center",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color="#542788",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f5effa", ec="#807dba", lw=0.75),
    )
    ax1.text(
        6.22,
        -0.388,
        "Over-Flickery\n2023 AI",
        ha="right",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color="#993404",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff4e6", ec="#d95f02", lw=0.75),
    )

    ax1.set_xlabel("Median Frame-to-Frame Motion Speed (Raw DINOv3 Distance)")
    ax1.set_ylabel("Multi-Frame Path Smoothness (Consecutive Step Cosine)")
    ax1.set_title("(a) Real Cameras Sit in a Middle Band Missed by Both AI Eras")
    ax1.set_xlim(1.42, 6.38)
    ax1.set_ylim(-0.455, -0.125)

    leg1 = [
        Line2D([0], [0], marker="o", color="w", label="Normal Real", markerfacecolor="#2b5c8f", markersize=6.2),
        Line2D([0], [0], marker="s", color="w", label="Optical Real (B1)", markerfacecolor="#d92121", markersize=6.2),
        Line2D([0], [0], marker="^", color="w", label="Smooth Modern AI", markerfacecolor="#6a3d9a", markersize=6.2),
        Line2D([0], [0], marker="v", color="w", label="Flickery Earlier AI", markerfacecolor="#cc4c02", markersize=6.2),
    ]
    ax1.legend(handles=leg1, loc="lower left", fontsize=6.9, frameon=True, framealpha=0.95)

    # Panel (b): 4-Way Comparison across 6 Regimes (Official vs ShrinkLog vs One-Sided vs True Two-Sided)
    c0 = imp["configs"]["Official_STALL"]
    csh = imp["configs"]["ShrinkLog_2e-2_1e-3"]
    c1s = imp["configs"]["OneSided_STALL_Plus_K_beta015"]
    c2s = imp["configs"]["TwoSided_STALL_Plus_K_beta015"]

    regimes = [
        ("ComGenVid Dev\n(5,098 clips)", c0["comgenvid"]["auc_pooled"], csh["comgenvid"]["auc_pooled"], c1s["comgenvid"]["auc_pooled"], c2s["comgenvid"]["auc_pooled"]),
        ("VideoFeedback Blind\n(28,453 clips)", c0["videofeedback_blind"]["auc_pooled"], csh["videofeedback_blind"]["auc_pooled"], c1s["videofeedback_blind"]["auc_pooled"], c2s["videofeedback_blind"]["auc_pooled"]),
        ("Stage Puppetry\n(39 clips, B1)", c0["branch1_real"]["auc_puppetry"], csh["branch1_real"]["auc_puppetry"], c1s["branch1_real"]["auc_puppetry"], c2s["branch1_real"]["auc_puppetry"]),
        ("Pooled Optical Real\n(295 clips, B1)", c0["branch1_real"]["auc_pooled_optical"], csh["branch1_real"]["auc_pooled_optical"], c1s["branch1_real"]["auc_pooled_optical"], c2s["branch1_real"]["auc_pooled_optical"]),
        ("50% Tail-Damp Attack\n(cos = 0.990)", c0["attacks"]["damp50_auc"], csh["attacks"]["damp50_auc"], c1s["attacks"]["damp50_auc"], c2s["attacks"]["damp50_auc"]),
        ("Frozen-Frame Attack\n(16× identical)", c0["attacks"]["frozen_auc"], csh["attacks"]["frozen_auc"], c1s["attacks"]["frozen_auc"], c2s["attacks"]["frozen_auc"]),
    ]

    y = np.arange(len(regimes))
    h = 0.19
    v0 = [r[1] for r in regimes]
    vsh = [r[2] for r in regimes]
    v1s = [r[3] for r in regimes]
    v2s = [r[4] for r in regimes]

    ax2.barh(y - 1.5 * h, v0, height=h, color="#7f8c9b", alpha=0.90, label="Official STALL (Baseline)")
    ax2.barh(y - 0.5 * h, vsh, height=h, color="#d95f02", alpha=0.88, label="ShrinkLog (Negative Ablation)")
    ax2.barh(y + 0.5 * h, v1s, height=h, color="#8856a7", alpha=0.88, label="One-Sided STALL+K (β=0.15)")
    ax2.barh(y + 1.5 * h, v2s, height=h, color="#1b9e77", alpha=0.94, label="Two-Sided STALL+K (β=0.15)")
    ax2.axvline(0.50, color="#d92121", linestyle="--", lw=0.95, alpha=0.65)

    for i in range(len(regimes)):
        d2 = v2s[i] - v0[i]
        ax2.text(v2s[i] + 0.015, y[i] + 1.5 * h, f"{v2s[i]:.3f} ({d2:+.3f})", va="center", fontsize=7.0, fontweight="bold", color="#0d6b4e")
        # Call out key One-Sided / ShrinkLog differences dynamically
        if i == 1:
            ax2.text(v1s[i] + 0.015, y[i] + 0.5 * h, f"{v1s[i]:.3f} ({v1s[i] - v0[i]:+.3f})", va="center", fontsize=6.7, fontweight="bold", color="#6a3d9a")
        elif i == 2:
            ax2.text(v1s[i] + 0.015, y[i] + 0.5 * h, f"{v1s[i]:.3f} ({v1s[i] - v0[i]:+.3f})", va="center", fontsize=6.7, color="#6a3d9a")
        elif i == 5:
            ax2.text(vsh[i] + 0.015, y[i] - 0.5 * h, f"{vsh[i]:.3f}", va="center", fontsize=6.5, fontweight="bold", color="#b84700")

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in regimes], fontsize=7.7)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.24)
    ax2.set_xlabel("Separation Score (ROC AUC — higher is better)")
    ax2.set_title("(b) Four-Way Method Comparison Across 34,004 Videos & Attacks")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.0, frameon=True, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(out_dir / "improvement_fig10_stall_plus_k.png", dpi=180, bbox_inches="tight")
    plt.close()


def make_fig11_tradeoffs(imp: dict, out_dir: Path) -> None:
    """Figure 11 (file: improvement_fig11_vf_and_static_risk.png):
    (a) Per-generator Blind VideoFeedback AUC Change: One-Sided vs. True Two-Sided STALL+K (beta=0.15)
    (b) Quantified Static-Real & Slow-Camera False-Alarm Risk Audit
    """
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 4.75), dpi=180, gridspec_kw={"width_ratios": [1.14, 1.0]}
    )

    vf = imp["videofeedback_per_model"]
    # Sort by Two-Sided delta descending so gains and regressions separate clearly
    items = sorted(vf.items(), key=lambda kv: kv[1]["delta_twosided_015"], reverse=True)
    names = [f"{m}\n(step {v['med_step']:.2f})" for m, v in items]
    d1s = [v["delta_onesided_015"] for _, v in items]
    d2s = [v["delta_twosided_015"] for _, v in items]

    y = np.arange(len(items))
    h = 0.36
    ax1.barh(y - h / 2, d1s, height=h, color="#8856a7", alpha=0.85, label="One-Sided STALL+K (β=0.15, hand-picked signs)")
    ax1.barh(y + h / 2, d2s, height=h, color="#1b9e77", alpha=0.92, label="True Two-Sided STALL+K (β=0.15, zero signs)")
    ax1.axvline(0.0, color="#222222", lw=1.0)

    for i in range(len(items)):
        # Label 1S
        if d1s[i] >= 0:
            ax1.text(d1s[i] + 0.005, y[i] - h / 2, f"{d1s[i]:+.3f}", va="center", ha="left", fontsize=6.6, color="#542788")
        else:
            ax1.text(d1s[i] - 0.005, y[i] - h / 2, f"{d1s[i]:+.3f}", va="center", ha="right", fontsize=6.6, color="#542788")
        # Label 2S
        if d2s[i] >= 0:
            ax1.text(d2s[i] + 0.005, y[i] + h / 2, f"{d2s[i]:+.3f}", va="center", ha="left", fontsize=6.8, fontweight="bold", color="#0d6b4e")
        else:
            ax1.text(d2s[i] - 0.005, y[i] + h / 2, f"{d2s[i]:+.3f}", va="center", ha="right", fontsize=6.8, fontweight="bold", color="#a80000")

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=7.3)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.265, 0.135)
    ax1.set_xlabel("Change in Blind VideoFeedback ROC AUC vs. Official STALL (Δ AUC)")
    ax1.set_title("(a) Blind VideoFeedback Per-Generator Audit (24,373 AI Clips)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, fontsize=7.0, frameon=True, framealpha=0.95)

    # Panel (b): Static-Real & Low-Motion False-Alarm Risk Audit
    sr = imp["static_real_risk"]
    cats_sr = [
        ("Slowest 10%\nMSVD Real", "msvd_slowest10pct_fpr_at_10pct_cutoff"),
        ("Slowest 5%\nMSVD Real", "msvd_slowest05pct_fpr_at_10pct_cutoff"),
        ("Slowest 10%\nVF Real", "vf_real_slowest10pct_fpr_at_10pct_cutoff"),
        ("Tripod Real\n(30% Speed)", "synthetic_real_tripod30_fpr_at_10pct"),
        ("Tripod Real\n(15% Speed)", "synthetic_real_tripod15_fpr_at_10pct"),
        ("Exact-Freeze\nReal Frame", "synthetic_real_exact_freeze_fpr_at_10pct"),
    ]
    x = np.arange(len(cats_sr))
    w = 0.25
    v_off = [sr["Official_STALL"][k] for _, k in cats_sr]
    v_1s = [sr["OneSided_STALL_Plus_K_beta015"][k] for _, k in cats_sr]
    v_2s = [sr["TwoSided_STALL_Plus_K_beta015"][k] for _, k in cats_sr]

    ax2.bar(x - w, v_off, width=w, color="#7f8c9b", alpha=0.90, label="Official STALL")
    ax2.bar(x, v_1s, width=w, color="#8856a7", alpha=0.88, label="One-Sided STALL+K (β=0.15)")
    ax2.bar(x + w, v_2s, width=w, color="#d92121", alpha=0.88, label="Two-Sided STALL+K (β=0.15)")
    ax2.axhline(10.0, color="#2b5c8f", linestyle="--", lw=1.0, alpha=0.75, label="Target Overall Real FPR (10%)")

    for i in range(len(cats_sr)):
        ax2.text(x[i] - w, v_off[i] + 1.5, f"{v_off[i]:.0f}%", ha="center", fontsize=6.6, color="#444444")
        if i == len(cats_sr) - 1:
            ax2.text(x[i] - 0.03, v_1s[i] + 1.5, f"{v_1s[i]:.0f}%", ha="right", fontsize=6.5, color="#542788")
            ax2.text(x[i] + w + 0.03, v_2s[i] + 1.5, f"{v_2s[i]:.0f}%", ha="left", fontsize=6.7, fontweight="bold", color="#a80000")
        else:
            ax2.text(x[i], v_1s[i] + 1.5, f"{v_1s[i]:.0f}%", ha="center", fontsize=6.6, color="#542788")
            ax2.text(x[i] + w, v_2s[i] + 1.5, f"{v_2s[i]:.0f}%", ha="center", fontsize=6.8, fontweight="bold", color="#a80000")

    ax2.set_xticks(x)
    ax2.set_xticklabels([c[0] for c in cats_sr], fontsize=7.3)
    ax2.set_ylabel("Genuine Real Clips Flagged as AI (% @ 10% Cutoff)")
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) Honest Tradeoff: Static & Slow-Camera Real False Alarms")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=6.9, frameon=True, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(out_dir / "improvement_fig11_vf_and_static_risk.png", dpi=180, bbox_inches="tight")
    plt.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate all 11 plain-English diagnostic figures.")
    p.add_argument("--data-dir", type=Path, default=REPO / "reports" / "data")
    p.add_argument("--out-dir", type=Path, default=REPO / "reports" / "figures")
    p.add_argument("--copy-to", type=Path, default=None, help="Optional extra directory to mirror generated PNGs.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    b1 = json.loads((args.data_dir / "branch1_full_statistics.json").read_text(encoding="utf-8"))
    b2 = json.loads((args.data_dir / "branch2_full_statistics.json").read_text(encoding="utf-8"))
    df_b1 = pd.read_csv(args.data_dir / "branch1_all453_detailed.csv")
    df_b2 = pd.read_csv(args.data_dir / "branch2_comgenvid_detailed.csv")

    make_fig0_overview(df_b1, df_b2, args.out_dir)
    make_b1_figures(b1, df_b1, df_b2, args.out_dir)
    make_b2_figures(b2, df_b2, args.out_dir)
    imp_path = args.data_dir / "improvement_validation_results.json"
    if imp_path.exists():
        imp = json.loads(imp_path.read_text(encoding="utf-8"))
        make_fig10_improvement(imp, args.out_dir)
        make_fig11_tradeoffs(imp, args.out_dir)

    pngs = sorted(args.out_dir.glob("*.png"))
    if args.copy_to is not None:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for p in pngs:
            shutil.copy2(p, args.copy_to / p.name)
    print(f"Generated {len(pngs)} plain-English figures in {args.out_dir}")


if __name__ == "__main__":
    main()
