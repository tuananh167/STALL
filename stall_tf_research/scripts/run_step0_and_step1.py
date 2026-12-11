"""
Step 0 (Official STALL B0) vs Step 1 (Non-Degenerate Normal-Bundle Spectral Band-Pass)
======================================================================================
Clean, atomic verification on 100% of 23 generators (57,317+ videos: CGV 2g + VF 11g + GV 10g).
100% Frozen DINOv3 ViT-L/16, 100% Official VATEX whitening (mu_spat, W_spat, mu_temp, W_temp).

Computes:
  1. Per-PC-Band Diagnostic Table of STALL Step 0 (proving Head PC sign-inversion & tail cliff).
  2. Exact Step 0 (`B0_stall` — bit-exact match to official `src/stall.py`).
  3. Step 1a (`Step1a_pure_bandpass`): SINGLE atomic change — ONLY replace uniform sum(u^2)
     with spectral normal-bundle weighted sum(w_N * u^2) inside STALL's EXACT max_t / min_t!
  4. Step 1b (`Step1b_bandpass_clipmean`): Spectral normal-bundle w_N + clip-mean persistent bias
     u_bar (replacing per-frame max_t) + continuous log-energy fusion (zero quantile clipping).
  5. Full 23-generator table + 1,000x Paired Bootstrap 95% CI & p-value (Step 1 vs Step 0)
     + Recall @ 1%/5% FPR + Gate 2 (MSVD vs MSR-VTT Shift) + Gate 3 (Static & Scene-Cut).
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch

BASE = Path(r"C:\Users\Anh Kiet\.gemini\antigravity\scratch\STALL")
TF_ROOT = BASE / "stall_tf_research"
sys.path.insert(0, str(TF_ROOT / "src"))
sys.path.insert(0, str(BASE / "stall_pnb_research" / "src"))

from tf_stall import decompose_stall_whitening
from evaluation_suite import fast_auc_ap, fake_recall_at_fpr, paired_bootstrap_delta

PARAMS_PATH = BASE / "precomputed" / "stall_params_vatex_dino_v3.npz"
CGV_CACHE = BASE / "stall_pnb_research" / "cache_local" / "cgv_2s.npz"
GV_CSV = Path(r"C:\Users\Anh Kiet\Documents\Codex\2026-11-11\https-www-kaggle-com-code-akitt123\outputs\genvideo_fixed_threshold_scores.csv")
GV_CACHE = Path(r"C:\Users\Anh Kiet\Documents\Codex\2026-11-11\https-www-kaggle-com-code-akitt123\work\stall-genvideo-files\STALL\cache\embeddings\genvideo")

RES_DIR = TF_ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def random_window_start(n_frames: int, duration: int):
    rng = np.random.RandomState(42)
    for seconds in (1, 2, 3, 4):
        n = 8 * seconds
        if n_frames >= n:
            start = int(rng.randint(0, n_frames - n + 1))
            if seconds == duration:
                return start
    return None


def load_vf(dur: int):
    df = pd.read_csv(BASE / f"scores_{dur}s.csv")
    root = BASE / f"embeddings_{dur}s"
    T = 8 * dur
    def ld(a):
        fp = root / a[0] / a[1] / f"{a[2][:-4]}_{dur}s.pt"
        try:
            x = torch.load(fp, map_location="cpu").numpy().astype(np.float32)
            return (x, a[0], a[1]) if x.shape == (T, 1024) else None
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=12) as ex:
        r = [x for x in ex.map(ld, zip(df["subset"], df["source_model"], df["filename"])) if x is not None]
    return np.stack([x[0] for x in r]), np.array([x[1] for x in r]), np.array([x[2] for x in r])


def load_gv(dur: int):
    df = pd.read_csv(GV_CSV)
    v = df[df["stall_paper_protocol_score"].notna()]
    T = 8 * dur
    recs = []
    for _, row in v.iterrows():
        if row["subset"] != "real" and int(row["stall_paper_duration_seconds"]) != dur:
            continue
        fp = GV_CACHE / row["subset"] / row["source_model"] / f"{row['filename']}.pt"
        if not fp.exists():
            fp = GV_CACHE / row["subset"] / row["source_model"] / row["filename"]
        recs.append((str(fp), row["subset"], row["source_model"]))
    def ld(a):
        try:
            t = torch.load(a[0], map_location="cpu").numpy().astype(np.float32)
            s = random_window_start(t.shape[0], dur)
            if s is None or t[s:s+T].shape != (T, 1024):
                return None
            return (t[s:s+T], a[1], a[2])
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=12) as ex:
        r = [x for x in ex.map(ld, recs) if x is not None]
    return np.stack([x[0] for x in r]), np.array([x[1] for x in r]), np.array([x[2] for x in r])


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = dict(np.load(PARAMS_PATH))
    spat = decompose_stall_whitening(d["mu_spat"], d["W_spat"])
    temp = decompose_stall_whitening(d["mu_temp"], d["W_temp"])
    b0_s_cal = np.sort(np.max(d["calib_ll_spat"], axis=1))
    b0_t_cal = np.sort(np.min(d["calib_ll_temp"], axis=1))

    mu_s, W_s, wN_s = [torch.from_numpy(x).to(device) for x in (spat.mu, spat.W, spat.w_N)]
    mu_t, W_t, wN_t = [torch.from_numpy(x).to(device) for x in (temp.mu, temp.W, temp.w_N)]

    print(f"VATEX Eigen-Spectrum Summary:")
    print(f"  Spatial (D={len(spat.lam)}): lam_0={spat.lam[0]:.4f}, lam_127={spat.lam[127]:.5f}, "
          f"lam_899={spat.lam[899]:.6f}, lam_1019={spat.lam[1019]:.6f}, lam_1020={spat.lam[1020]:.6f}, "
          f"lam_1021={spat.lam[1021]:.6f}, lam_1023={spat.lam[1023]:.6f} | k_head={spat.k_head}, k_cliff={spat.k_cliff}")
    print(f"  Temporal (D={len(temp.lam)}): lam_0={temp.lam[0]:.5f}, lam_899={temp.lam[899]:.6f}, "
          f"lam_1019={temp.lam[1019]:.6f}, lam_1020={temp.lam[1020]:.6f}, lam_1022={temp.lam[1022]:.6f} "
          f"| k_head={temp.k_head}, k_cliff={temp.k_cliff}", flush=True)

    # Load all 5 splits
    z_cgv = np.load(CGV_CACHE, allow_pickle=True)
    X_cgv, src_cgv = z_cgv["X"], z_cgv["src"]
    X_vf2, sub_vf2, mod_vf2 = load_vf(2)
    X_vf1, sub_vf1, mod_vf1 = load_vf(1)
    X_gv2, sub_gv2, mod_gv2 = load_gv(2)
    X_gv1, sub_gv1, mod_gv1 = load_gv(1)
    print(f"Loaded all 5 splits in {time.time()-t0:.1f}s", flush=True)

    # ── PART 1: Per-PC-Band Diagnostic of STALL Step 0 (using per-frame max_t / min_t exactly like STALL!) ──
    bands = [
        ("PC 0..127 (Top Head)", 0, 128),
        ("PC 128..528 (Mid-Head)", 128, 529),
        ("PC 529..898 (Mid-Tail)", 529, 899),
        ("PC 899..1019 (Clean Normal Bundle)", 899, 1020),
        ("PC 1020..end (Eigenvalue Cliff)", 1020, 1024),
        ("All PCs 0..end (STALL Isotropic)", 0, 1024),
    ]

    @torch.no_grad()
    def compute_band_scores(X_np, chunk=1024):
        out = {f"spat_{b[0]}": [] for b in bands}
        out.update({f"temp_{b[0]}": [] for b in bands})
        for i in range(0, len(X_np), chunk):
            E = torch.from_numpy(X_np[i:i+chunk]).to(device)
            U = torch.matmul(E - mu_s, W_s)
            de = E[:, 1:] - E[:, :-1]
            dn = torch.linalg.norm(de, dim=-1)
            zm = dn <= 1e-6
            Z = torch.matmul(de / torch.where(zm, torch.ones_like(dn), dn).unsqueeze(-1) - mu_t, W_t)
            pos_inf = torch.tensor(float("inf"), device=device, dtype=torch.float32)
            for name, lo, hi in bands:
                hi_s = min(hi, U.shape[-1])
                hi_t = min(hi, Z.shape[-1])
                ll_s = -0.5 * (U[:, :, lo:hi_s].pow(2).sum(dim=-1))          # HIGHER = REAL
                ll_t = -0.5 * (Z[:, :, lo:hi_t].pow(2).sum(dim=-1))
                ll_t = torch.where(zm, pos_inf, ll_t)
                out[f"spat_{name}"].append(ll_s.max(dim=1).values.cpu().numpy())
                out[f"temp_{name}"].append(ll_t.min(dim=1).values.cpu().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}

    bc_cgv = compute_band_scores(X_cgv)
    bc_vf2 = compute_band_scores(X_vf2)
    bc_gv2 = compute_band_scores(X_gv2)

    def macro_auc_2s(scores, is_r, mods):
        ri = np.where(is_r)[0]
        rng = np.random.RandomState(42)
        aucs = []
        for g in sorted(set(mods[~is_r])):
            gi = np.where((~is_r) & (mods == g))[0]
            n = min(len(ri), len(gi))
            idx = np.concatenate([rng.choice(ri, n, replace=False) if len(ri)>n else ri,
                                  rng.choice(gi, n, replace=False) if len(gi)>n else gi])
            y = np.concatenate([np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)])
            aucs.append(fast_auc_ap(y, -scores[idx])[0])
        return float(np.mean(aucs))

    print("\n=== DIAGNOSTIC: PER-PC-BAND AUROC INSIDE STALL STEP 0 (HIGHER = MORE REAL; <0.50 = SIGN-INVERTED!) ===")
    diag_rows = []
    for branch_lbl, pref in [("Spatial (max_t)", "spat_"), ("Temporal (min_t)", "temp_")]:
        print(f"\n  [{branch_lbl}]")
        for name, lo, hi in bands:
            k = pref + name
            ac = macro_auc_2s(bc_cgv[k], src_cgv == "MSVD", src_cgv)
            av = macro_auc_2s(bc_vf2[k], sub_vf2 == "real", mod_vf2)
            ag = macro_auc_2s(bc_gv2[k], sub_gv2 == "real", mod_gv2)
            avg = (2 * ac + 10 * av + 8 * ag) / 20.0
            print(f"    {name:36s} | CGV={ac:.4f} | VF-2s={av:.4f} | GV-2s={ag:.4f} | 20g-Avg={avg:.4f}")
            diag_rows.append(dict(branch=branch_lbl, band=name, lo=lo, hi=hi, cgv=ac, vf2=av, gv2=ag, avg20=avg))
    pd.DataFrame(diag_rows).to_csv(RES_DIR / "step0_pc_band_diagnosis.csv", index=False)

    # ── PART 2: Score Step 0 (B0), Step 1a (pure w_N inside max_t/min_t), Step 1b (w_N + clip-mean u_bar) ──
    @torch.no_grad()
    def score_step0_step1(X_np, cal_s1a_s=None, cal_s1a_t=None, chunk=1024):
        eps = 1e-8
        out = {}
        for i in range(0, len(X_np), chunk):
            E = torch.from_numpy(X_np[i:i+chunk]).to(device)
            B, T, D = E.shape
            U = torch.matmul(E - mu_s, W_s)
            de = E[:, 1:] - E[:, :-1]
            dn = torch.linalg.norm(de, dim=-1)
            zm = dn <= 1e-6
            Z = torch.matmul(de / torch.where(zm, torch.ones_like(dn), dn).unsqueeze(-1) - mu_t, W_t)

            # Step 0: Official STALL B0 (exact)
            D_s, D_t = U.shape[-1], Z.shape[-1]
            ll_s = -0.5 * (D_s * np.log(2.0 * np.pi) + (U.double() ** 2).sum(-1))
            ll_t = -0.5 * (D_t * np.log(2.0 * np.pi) + (Z.double() ** 2).sum(-1))
            ll_t = torch.where(zm, torch.tensor(float("inf"), device=device, dtype=torch.float64), ll_t)
            sp_agg = ll_s.max(dim=1).values.cpu().numpy()
            tp_agg = ll_t.min(dim=1).values.cpu().numpy()
            p_s = np.searchsorted(b0_s_cal, sp_agg, side="right") / len(b0_s_cal)
            p_t = np.searchsorted(b0_t_cal, tp_agg, side="right") / len(b0_t_cal)
            b0 = 0.5 * (p_s + p_t)

            # Step 1a: PURE atomic swap of sum(u^2) -> sum(w_N * u^2) inside STALL's EXACT max_t / min_t!
            e_s_frame = (U.pow(2) * wN_s).sum(-1)                    # [B, T]
            e_t_step = (Z.pow(2) * wN_t).sum(-1)                     # [B, T-1]
            # max_t(-e_s_frame) = -min_t(e_s_frame); min_t(-e_t_step) = -max_t(e_t_step)
            s1a_spat_raw = (-torch.log(e_s_frame.min(dim=1).values + eps)).cpu().numpy()
            neg_inf = torch.tensor(-float("inf"), device=device, dtype=e_t_step.dtype)
            et_max = torch.where(zm, neg_inf, e_t_step).max(dim=1).values
            s1a_temp_raw = torch.where(
                torch.isfinite(et_max),
                -torch.log(torch.clamp(et_max, min=eps)),
                torch.zeros_like(et_max),
            ).cpu().numpy()

            # Step 1b: Full Step 1 = Spectral Normal-Bundle w_N + Clip-Mean Persistent Bias u_bar (log-energy sum!)
            u_bar = U.mean(dim=1)
            e_s_bar = (u_bar.pow(2) * wN_s).sum(-1)
            s1b_spat_raw = (-torch.log(e_s_bar + eps)).cpu().numpy()
            s1b_temp_raw = s1a_temp_raw

            bd = {
                "Step0_B0": b0.astype(np.float64),
                "Step0_spat": p_s.astype(np.float64),
                "Step0_temp": p_t.astype(np.float64),
                "s1a_spat": s1a_spat_raw.astype(np.float64),
                "s1a_temp": s1a_temp_raw.astype(np.float64),
                "Step1a_log": (0.5 * s1a_spat_raw + 0.5 * s1a_temp_raw).astype(np.float64),
                "s1b_spat": s1b_spat_raw.astype(np.float64),
                "Step1_full": (0.5 * s1b_spat_raw + 0.5 * s1b_temp_raw).astype(np.float64),
            }
            if cal_s1a_s is not None and cal_s1a_t is not None:
                ps1 = np.searchsorted(cal_s1a_s, s1a_spat_raw, side="right") / len(cal_s1a_s)
                pt1 = np.searchsorted(cal_s1a_t, s1a_temp_raw, side="right") / len(cal_s1a_t)
                bd["Step1a_pct"] = (0.5 * (ps1 + pt1)).astype(np.float64)
            for k, v in bd.items():
                out.setdefault(k, []).append(v)
        return {k: np.concatenate(v) for k, v in out.items()}

    # LORO real calibration solely for Step1a_pct percentile reference (Step1a_log & Step1_full need ZERO extra real data!)
    cal_p2 = score_step0_step1(X_vf2[sub_vf2 == "real"])
    cal_p1 = score_step0_step1(X_vf1[sub_vf1 == "real"])
    cal_m2 = score_step0_step1(X_gv2[sub_gv2 == "real"])
    cal_m1 = score_step0_step1(X_gv1[sub_gv1 == "real"])

    r_cgv = score_step0_step1(X_cgv, np.sort(cal_p2["s1a_spat"]), np.sort(cal_p2["s1a_temp"]))
    r_vf2 = score_step0_step1(X_vf2, np.sort(cal_m2["s1a_spat"]), np.sort(cal_m2["s1a_temp"]))
    r_vf1 = score_step0_step1(X_vf1, np.sort(cal_m1["s1a_spat"]), np.sort(cal_m1["s1a_temp"]))
    r_gv2 = score_step0_step1(X_gv2, np.sort(cal_p2["s1a_spat"]), np.sort(cal_p2["s1a_temp"]))
    r_gv1 = score_step0_step1(X_gv1, np.sort(cal_p1["s1a_spat"]), np.sort(cal_p1["s1a_temp"]))

    methods = ["Step0_B0", "Step1a_pct", "Step1a_log", "Step1_full"]

    def eval_split(bname, res, is_real, mods, dur):
        ri = np.where(is_real)[0]
        rng = np.random.RandomState(42)
        rows = []
        for g in sorted(set(mods[~is_real])):
            gi = np.where((~is_real) & (mods == g))[0]
            n = min(len(ri), len(gi))
            idx = np.concatenate([
                rng.choice(ri, n, replace=False) if len(ri) > n else ri,
                rng.choice(gi, n, replace=False) if len(gi) > n else gi,
            ])
            y_fake = np.concatenate([np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)])
            s_b0 = res["Step0_B0"][idx]
            for m in methods:
                s_m = res[m][idx]
                auc, apf = fast_auc_ap(y_fake, -s_m)
                _, apr = fast_auc_ap(1 - y_fake, s_m)
                rec = fake_recall_at_fpr(y_fake, -s_m, (0.01, 0.05))
                if m == "Step0_B0":
                    boot = dict(delta_auroc=0.0, ci95_d_auc_lo=0.0, ci95_d_auc_hi=0.0, p_val_auc=1.0,
                                delta_ap_fake=0.0, ci95_d_apf_lo=0.0, ci95_d_apf_hi=0.0, p_val_apf=1.0)
                else:
                    boot = paired_bootstrap_delta(y_fake, s_b0, s_m, n_boot=1000, seed=42)
                rows.append({
                    "benchmark": bname, "dur": dur, "generator": g, "method": m, "n_pair": n,
                    "auroc": auc, "ap_fake": apf, "ap_real": apr,
                    "r1": rec["recall_at_fpr_0.010"], "r5": rec["recall_at_fpr_0.050"],
                    "d_auc": boot["delta_auroc"], "ci_lo": boot["ci95_d_auc_lo"], "ci_hi": boot["ci95_d_auc_hi"],
                    "p_auc": boot["p_val_auc"], "d_apf": boot["delta_ap_fake"], "p_apf": boot["p_val_apf"],
                })
        return rows

    rows = []
    rows += eval_split("CGV", r_cgv, src_cgv == "MSVD", src_cgv, 2)
    rows += eval_split("VF", r_vf2, sub_vf2 == "real", mod_vf2, 2)
    rows += eval_split("VF", r_vf1, sub_vf1 == "real", mod_vf1, 1)
    rows += eval_split("GV", r_gv2, sub_gv2 == "real", mod_gv2, 2)
    rows += eval_split("GV", r_gv1, sub_gv1 == "real", mod_gv1, 1)
    df = pd.DataFrame(rows)
    df = df[~((df["benchmark"] == "GV") & (df["dur"] == 1) & (~df["generator"].isin(["HotShot", "MoonValley"])))].reset_index(drop=True)
    df.to_csv(RES_DIR / "step0_vs_step1_per_generator.csv", index=False)

    # Gate 2 & Gate 3
    m_msvd, m_msrvtt = (src_cgv == "MSVD"), (sub_gv2 == "real")
    X_msvd = X_cgv[m_msvd]
    diffs_m = np.linalg.norm(X_msvd[:, 1:] - X_msvd[:, :-1], axis=-1).mean(axis=1)
    is_static = (diffs_m <= np.quantile(diffs_m, 0.10)).astype(np.int8)
    X_spliced = np.concatenate([X_msvd[:, :8, :], np.roll(X_msvd, 1, axis=0)[:, 8:, :]], axis=1)
    r_sp = score_step0_step1(X_spliced, np.sort(cal_p2["s1a_spat"]), np.sort(cal_p2["s1a_temp"]))
    y_cut = np.concatenate([np.zeros(len(X_msvd), dtype=np.int8), np.ones(len(X_spliced), dtype=np.int8)])

    print("\n=== STEP 0 vs STEP 1 SUMMARY (EXACT 23 GENERATORS, 100% OFFICIAL VATEX WHITENING ONLY) ===")
    print(f"{'Method':14s} | {'CGV (2g)':15s} | {'VF (11g)':15s} | {'GV (10g)':15s} | {'23g GRAND':15s} | {'R@1%FPR':8s} | {'R@5%FPR':8s} | {'Gate2':6s} | {'StaticFA':8s} | {'CutFA':6s} | {'Wins':5s}")
    print("-" * 136)
    b0_ref = df[df["method"] == "Step0_B0"].set_index(["benchmark", "generator"])[["auroc", "ap_fake"]]
    for m in methods:
        sub = df[df["method"] == m]
        c, v, g = sub[sub["benchmark"]=="CGV"], sub[sub["benchmark"]=="VF"], sub[sub["benchmark"]=="GV"]
        mm = sub.set_index(["benchmark", "generator"])[["auroc", "ap_fake"]]
        wa, wp = int((mm["auroc"] > b0_ref["auroc"]).sum()), int((mm["ap_fake"] > b0_ref["ap_fake"]).sum())
        s1, s2 = r_cgv[m][m_msvd], r_gv2[m][m_msrvtt]
        g2 = abs(fast_auc_ap(np.concatenate([np.zeros(len(s1)), np.ones(len(s2))]), np.concatenate([s1, s2]))[0] - 0.5)
        st_fa = fast_auc_ap(is_static, -r_cgv[m][m_msvd])[0]
        cut_fa = fast_auc_ap(y_cut, np.concatenate([-r_cgv[m][m_msvd], -r_sp[m]]))[0]
        print(
            f"{m:14s} | {c['auroc'].mean():.4f}/{c['ap_fake'].mean():.4f} | "
            f"{v['auroc'].mean():.4f}/{v['ap_fake'].mean():.4f} | "
            f"{g['auroc'].mean():.4f}/{g['ap_fake'].mean():.4f} | "
            f"{sub['auroc'].mean():.4f}/{sub['ap_fake'].mean():.4f} | "
            f"{sub['r1'].mean()*100:6.2f}%  | {sub['r5'].mean()*100:6.2f}%  | {g2:.4f} | {st_fa:.4f}   | {cut_fa:.4f} | {wa:2d}/{wp:2d}"
        )

    print("\n=== ALL 23 GENERATORS: STEP 0 (STALL B0) vs STEP 1 (NORMAL-BUNDLE BAND-PASS) ===")
    b0_d = df[df["method"] == "Step0_B0"].set_index(["benchmark", "generator"])
    s1a_d = df[df["method"] == "Step1a_log"].set_index(["benchmark", "generator"])
    s1_d = df[df["method"] == "Step1_full"].set_index(["benchmark", "generator"])
    print(f"{'Bench-Generator':22s} | {'Step0 AUC/AP':13s} | {'Step1a AUC/AP':13s} | {'Step1 AUC/AP':13s} | {'dAUC [95% CI]':25s} | {'p':6s}")
    print("-" * 105)
    for idx in b0_d.index:
        b, a, s = b0_d.loc[idx], s1a_d.loc[idx], s1_d.loc[idx]
        lbl = f"{idx[0]}-{idx[1]}"
        print(
            f"{lbl:22s} | {b['auroc']:.4f}/{b['ap_fake']:.4f} | {a['auroc']:.4f}/{a['ap_fake']:.4f} | "
            f"{s['auroc']:.4f}/{s['ap_fake']:.4f} | {s['d_auc']:+.4f} [{s['ci_lo']:+.4f},{s['ci_hi']:+.4f}] | {s['p_auc']:.3f}"
        )
    print(f"\nCompleted Step 0 vs Step 1 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
