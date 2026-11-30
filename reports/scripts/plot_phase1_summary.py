import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "reports" / "data"
FIG_DIR = ROOT / "reports" / "figures"

with open(DATA_DIR / "phase1_pixel_robustness.json", "r", encoding="utf-8") as f:
    pix = json.load(f)
with open(DATA_DIR / "phase1_genvideo_evaluation.json", "r", encoding="utf-8") as f:
    gv = json.load(f)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=200)

# --- Panel A: Phase 1D Pixel-Space Robustness (9 conditions + White-Box Damp50 reference) ---
cond_order = [
    ("clean_orig", "Clean\nOrig"),
    ("h264_crf18", "H.264\nCRF18"),
    ("h264_crf23", "H.264\nCRF23"),
    ("h264_crf28", "H.264\nCRF28"),
    ("h264_crf35", "H.264\nCRF35"),
    ("blur_sigma08", "Blur\nσ=0.8"),
    ("blur_sigma15", "Blur\nσ=1.5"),
    ("downscale_05x", "Down-\nscale 0.5x"),
    ("fps_reencode30", "30 FPS\nRe-enc"),
]
x = np.arange(len(cond_order))
sym_auc = [pix["conditions"][k]["symmetric_auc_total"] for k, _ in cond_order]
sym_lo = [pix["conditions"][k]["symmetric_auc_total"] - pix["conditions"][k]["symmetric_auc_ci95"][0] for k, _ in cond_order]
sym_hi = [pix["conditions"][k]["symmetric_auc_ci95"][1] - pix["conditions"][k]["symmetric_auc_total"] for k, _ in cond_order]

asym_auc = [pix["conditions"][k]["asymmetric_ai_only_auc_total"] for k, _ in cond_order]
asym_lo = [pix["conditions"][k]["asymmetric_ai_only_auc_total"] - pix["conditions"][k]["asymmetric_ai_only_auc_ci95"][0] for k, _ in cond_order]
asym_hi = [pix["conditions"][k]["asymmetric_ai_only_auc_ci95"][1] - pix["conditions"][k]["asymmetric_ai_only_auc_total"] for k, _ in cond_order]
fnr10 = [pix["conditions"][k]["ai_fnr_at_global_10pct_pct"] for k, _ in cond_order]

w = 0.36
ax1.bar(x - w/2, sym_auc, width=w, color="#2563eb", alpha=0.88, label="Symmetric AUC (Both Perturbed)")
ax1.errorbar(x - w/2, sym_auc, yerr=[sym_lo, sym_hi], fmt="none", ecolor="#1e3a8a", elinewidth=1.0, capsize=2.5)
ax1.bar(x + w/2, asym_auc, width=w, color="#f97316", alpha=0.88, label="Asymmetric AUC (AI-Only Perturbed)")
ax1.errorbar(x + w/2, asym_auc, yerr=[asym_lo, asym_hi], fmt="none", ecolor="#9a3412", elinewidth=1.0, capsize=2.5)

ax1.axhline(0.8658, color="#475569", linestyle=":", linewidth=1.0, label="Clean Orig Baseline (0.866)")
ax1.axhline(0.5545, color="#dc2626", linestyle="--", linewidth=1.3, label="Sec 5.2 White-Box Embed Damp50 (0.555)")

# Annotate significant symmetric delta on downscale_05x and +10pp FNR@10% on CRF35
ax1.annotate("p=0.025*", xy=(7 - w/2, 0.8456 + 0.056), xytext=(7 - w/2, 0.948),
             ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e3a8a",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#93c5fd", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=0.8))
ax1.annotate("FNR@10%: 41%→51%\n(Asym p=0.116)", xy=(4 + w/2, 0.8502 + 0.056), xytext=(4.15, 0.938),
             ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#9a3412",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#fdba74", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#9a3412", lw=0.8))

ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl in cond_order])
ax1.set_ylim(0.50, 1.02)
ax1.set_ylabel("ROC AUC (ComGenVid Stratified N = 150)")
ax1.set_title("(a) Phase 1D: Passive Pixel-Space Stress Test\nvs. White-Box Embedding Upper Bound", pad=8)
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=True, framealpha=0.95)
ax1.grid(axis="y", alpha=0.25)

# --- Panel B: Phase 1E Official GenVideo 10-Generator ΔAUC vs Official STALL ---
gen_list = []
for suite_key, tag in [("suite_2s_8generators", "2s"), ("suite_1s_2generators", "1s")]:
    for gname, gdata in gv[suite_key]["per_model"].items():
        m = gdata["methods"]
        off = m["Official_STALL"]["auc"]
        gen_list.append({
            "name": f"{gname} ({tag})",
            "off": off,
            "d_frz": m["STALL_FrozenPatch_Only"]["auc"] - off,
            "d_msvd": m["TwoSided_STALL_Plus_K_beta015_Blind_MSVD"]["auc"] - off,
            "d_vf": m["TwoSided_STALL_Plus_K_beta015_Blind_VFReal"]["auc"] - off,
            "d_oof": m["TwoSided_STALL_Plus_K_beta015_MSRVTT_OOF"]["auc"] - off,
        })

# Sort by Blind MSVD delta descending
gen_list.sort(key=lambda r: r["d_msvd"])
y = np.arange(len(gen_list))
h = 0.25

ax2.axvline(0.0, color="#111827", linewidth=1.0)
ax2.barh(y + h, [r["d_msvd"] for r in gen_list], height=h, color="#dc2626", alpha=0.85,
         label="STALL+K β=0.15 Blind MSVD (Macro Δ=−0.046)")
ax2.barh(y, [r["d_vf"] for r in gen_list], height=h, color="#ea580c", alpha=0.80,
         label="STALL+K β=0.15 Blind VF-Real (Macro Δ=−0.053)")
ax2.barh(y - h, [r["d_oof"] for r in gen_list], height=h, color="#7c3aed", alpha=0.82,
         label="STALL+K β=0.15 MSR-VTT OOF (Macro Δ=−0.037)")

# Overlay FrozenPatch markers near 0
ax2.scatter([r["d_frz"] for r in gen_list], y, color="#16a34a", marker="D", s=26, zorder=5,
            label="FrozenPatch Only (Macro Δ=−0.0004, p>0.15)")

ax2.set_yticks(y)
ax2.set_yticklabels([f"{r['name']} [{r['off']:.2f}]" for r in gen_list])
ax2.set_xlim(-0.105, 0.045)
ax2.set_xlabel("ΔROC AUC vs. Official STALL (MSR-VTT N=2,500 vs. 7,017 AI)")
ax2.set_title("(b) Phase 1E: Official GenVideo Benchmark (10 Generators)\nTwo-Sided STALL+K Regresses Even Under In-Corpus OOF", pad=8)
ax2.legend(loc="lower center", bbox_to_anchor=(0.48, -0.32), ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)
ax2.grid(axis="x", alpha=0.25)

plt.tight_layout(w_pad=2.4)
fig.subplots_adjust(bottom=0.25)
out_path = FIG_DIR / "phase1_pixel_and_genvideo.png"
fig.savefig(out_path, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_path}")
