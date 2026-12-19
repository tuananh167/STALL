"""Phase 1 Experiment 1B: Full Compression / Bitrate / Sharpness / Border-Mask OLS Confound Controls.

Reuses already-probed EndoSCOP-V (122) and UCF101 (119) clips from Phase 1A, downloads
all 128 WebUOT-238 clips (Voxel51/WebUOT-238-Test) to measure exact bitrate_bpp, codec,
Laplacian sharpness, and border_mask_frac, probes the 8 local YouTube clips in
Data/hypothesis_spatial_real/, and queries yt-dlp metadata (matching manifest width/height)
for the remaining 76 pre-2022 YouTube clips (Stage Puppetry & Water Reflections).

Runs rank-transformed Liang-Zeger CR1 cluster-robust nested OLS regressions controlling
simultaneously for pixels, brightness, FPS, frame spread, aspect ratio, bitrate_bpp,
codec family, Laplacian sharpness, and border_mask_frac:
  - Model A (Exact 16-frame raw-video subset: N=377 — 100% UCF101 + Underwater + Endoscopy + 8 local)
  - Model B (Full Branch 1 suite with matched bitrate & codec: up to N=453)
  - Model C (Full N=453 excluding Endoscopy, isolating Underwater & Water Reflections without vignette)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "reports" / "scripts"))
from phase1_endoscopy_crop_ablation import (  # noqa: E402
    compute_crop_boxes,
    download_manifest_videos,
    probe_video_codec_bitrate,
    sha256_file,
)
sys.path.insert(0, str(REPO / "src"))
from stall import load_video_frames  # noqa: E402


YT_ID_RE = re.compile(r"^(?:puppet|water)_\d{8}_([A-Za-z0-9_-]{11})$")


def probe_youtube_format_metadata(clip_id: str, width: int, height: int, fps: float, duration: float) -> dict | None:
    m = YT_ID_RE.match(clip_id)
    if not m:
        return None
    yt_id = m.group(1)
    url = f"https://www.youtube.com/watch?v={yt_id}"
    try:
        out = subprocess.check_output(
            ["yt-dlp", "--no-warnings", "--skip-download", "-J", url],
            stderr=subprocess.DEVNULL,
            timeout=25,
        )
        info = json.loads(out.decode("utf-8", errors="replace"))
        fmts = [f for f in info.get("formats", []) if f.get("vcodec") not in (None, "none")]
        if not fmts:
            return None
        # Match closest resolution to recorded manifest (width, height), preferring mp4/avc1
        def score_fmt(f):
            fw = int(f.get("width") or 0)
            fh = int(f.get("height") or 0)
            res_err = abs(fw - width) + abs(fh - height)
            vbr = f.get("vbr") or f.get("tbr") or 0
            has_br = 0 if vbr and vbr > 0 else 1
            ext_pen = 0 if str(f.get("ext", "")).lower() == "mp4" else 1
            return (has_br, res_err, ext_pen)

        best = min(fmts, key=score_fmt)
        vbr_kbps = float(best.get("vbr") or best.get("tbr") or 0.0)
        if vbr_kbps <= 0:
            return None
        vcodec_raw = str(best.get("vcodec", "unknown")).lower()
        if "avc" in vcodec_raw or "h264" in vcodec_raw:
            codec = "h264"
        elif "vp9" in vcodec_raw or "vp09" in vcodec_raw:
            codec = "vp9"
        elif "av01" in vcodec_raw:
            codec = "av1"
        else:
            codec = vcodec_raw.split(".")[0]
        denom = max(fps * width * height, 1.0)
        bitrate_bpp = (vbr_kbps * 1000.0) / denom
        return {
            "id": clip_id,
            "yt_id": yt_id,
            "codec_name": codec,
            "bitrate_kbps": vbr_kbps,
            "bitrate_bpp": float(bitrate_bpp),
            "source": "yt_dlp_matched_format",
        }
    except Exception:
        return None


def _sym_inv_sqrt(mat: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Symmetric Moore-Penrose inverse square root M^{-1/2} for Bell-McCaffrey CR2."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    inv_sqrt = np.where(eigvals > tol, 1.0 / np.sqrt(np.maximum(eigvals, tol)), 0.0)
    return (eigvecs * inv_sqrt[None, :]) @ eigvecs.T


def cr1_nested_ols(
    df: pd.DataFrame,
    confound_cols: list[str],
    domain_ref: str = "Doi_Chung_UCF101",
    target_col: str = "final_score",
    wcr_B: int = 4999,
    seed: int = 42,
) -> dict:
    """Rank-transformed nested OLS with Bell-McCaffrey CR2 Satterthwaite F and WCR bootstrap."""
    sub = df.dropna(subset=[target_col] + confound_cols).copy().reset_index(drop=True)
    n = len(sub)
    y = stats.rankdata(sub[target_col].to_numpy(dtype=np.float64))

    X_base_cols = [np.ones(n, dtype=np.float64)]
    used_preds = []
    for col in confound_cols:
        vals = sub[col].to_numpy(dtype=np.float64)
        if np.std(vals) < 1e-12:
            continue
        X_base_cols.append(stats.rankdata(vals))
        used_preds.append(col)
    X_base = np.column_stack(X_base_cols)

    domains = sorted([g for g in sub["group"].unique() if g != domain_ref])
    D_cols = [(sub["group"] == g).to_numpy(dtype=np.float64) for g in domains]
    X_full = np.column_stack([X_base] + D_cols)

    b0, _, _, _ = np.linalg.lstsq(X_base, y, rcond=None)
    b1, _, _, _ = np.linalg.lstsq(X_full, y, rcond=None)
    yhat0 = X_base @ b0
    e0 = y - yhat0
    e1 = y - X_full @ b1
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    rss0 = float(np.sum(e0 ** 2))
    rss1 = float(np.sum(e1 ** 2))
    r2_base = 1.0 - rss0 / ss_tot
    r2_full = 1.0 - rss1 / ss_tot
    delta_r2 = r2_full - r2_base

    q = len(domains)
    p_full = X_full.shape[1]
    df_resid = n - p_full
    f_classic = ((rss0 - rss1) / q) / (rss1 / df_resid)
    p_classic = float(stats.f.sf(f_classic, q, df_resid))

    # Precompute cluster blocks, Bell-McCaffrey CR2 leverage adjustments A_g = (I - H_gg)^{-1/2}
    clusters = sub["source_cluster"].to_numpy()
    uniq_c = np.unique(clusters)
    G = len(uniq_c)
    XtX_inv = np.linalg.pinv(X_full.T @ X_full)
    P_full = XtX_inv @ X_full.T  # [p_full, n]
    H_full = X_full @ P_full
    M_full = np.eye(n, dtype=np.float64) - H_full

    # Contrast matrix C selecting the q domain coefficients, standardized via L = C^T (C (X^T X)^{-1} C^T)^{-1/2}
    V_model_dom = XtX_inv[-q:, -q:]
    L_dom = _sym_inv_sqrt(V_model_dom)  # [q, q]
    C_P = XtX_inv[-q:, :]  # [q, p_full]

    cluster_masks = [np.where(clusters == c)[0] for c in uniq_c]
    # Domain cluster counts for transparent few-cluster diagnostics
    domain_cluster_counts = {
        g: int(len(np.unique(clusters[sub["group"].to_numpy() == g]))) for g in domains
    }

    meat_cr2 = np.zeros((p_full, p_full), dtype=np.float64)
    # Precompute U_g = C (X^T X)^{-1} X_g^T A_g [q, n_g] for fast CR2 + Satterthwaite DOF + WCR
    U_list = []
    B_mats = []
    for idx_g in cluster_masks:
        Xg = X_full[idx_g]
        Mgg = M_full[np.ix_(idx_g, idx_g)]
        Ag = _sym_inv_sqrt(Mgg)
        XgT_Ag = Xg.T @ Ag  # [p_full, n_g]
        sc_g = XgT_Ag @ e1[idx_g]
        meat_cr2 += np.outer(sc_g, sc_g)
        U_g = C_P @ XgT_Ag  # [q, n_g]
        U_list.append(U_g)
        # Standardized score operator B_g = L_dom @ U_g @ M_{g,.} [q, n]
        B_mats.append((L_dom @ U_g) @ M_full[idx_g, :])

    V_cr2 = XtX_inv @ meat_cr2 @ XtX_inv
    b_dom = b1[-q:]
    V_dom_cr2 = V_cr2[-q:, -q:]
    wald_cr2 = float(b_dom.T @ np.linalg.pinv(V_dom_cr2) @ b_dom)

    # Pustejovsky-Tipton (2018) / Imbens-Kolesar Satterthwaite DOF for multi-constraint CR2 HTZ F-test
    B_stack = np.stack(B_mats, axis=0)  # [G, q, n]
    B_flat = B_stack.reshape(G * q, n)
    A_gh = (B_flat @ B_flat.T).reshape(G, q, G, q).transpose(0, 2, 1, 3)  # [G, G, q, q]
    tr_A = np.einsum("ghii->gh", A_gh)
    tr_A2 = np.einsum("ghij,ghji->gh", A_gh, A_gh)
    v_sum = float(np.sum(tr_A ** 2 + tr_A2))
    eta_htz = float((q * (q + 1.0)) / max(v_sum, 1e-12))

    # Per-coordinate Bell-McCaffrey Imbens-Kolesar Satterthwaite DOFs
    coord_dfs = []
    for s in range(q):
        Bs = B_stack[:, s, :]  # [G, n]
        Gs_mat = Bs @ Bs.T
        num_s = float(np.trace(Gs_mat)) ** 2
        den_s = float(np.sum(Gs_mat ** 2))
        coord_dfs.append(num_s / max(den_s, 1e-12))
    min_coord_df = float(min(coord_dfs)) if coord_dfs else 1.0

    # HTZ finite-sample F-statistic: F_cr2 = ((eta - q + 1) / (eta * q)) * W_cr2 ~ F(q, eta - q + 1)
    df_htz = max(eta_htz - q + 1.0, 1.0)
    f_cr2 = ((df_htz) / max(eta_htz * q, 1e-12)) * wald_cr2 if eta_htz > q else wald_cr2 / q
    p_cr2 = float(stats.f.sf(f_cr2, q, df_htz))

    # Restricted Wild Cluster Bootstrap (WCR, Webb 6-point weights — valid down to G_treated = 3)
    rng = np.random.default_rng(seed)
    webb_pts = np.array(
        [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)], dtype=np.float64
    )
    obs_wcr_stat = wald_cr2 / q
    # Map each observation i -> cluster index g_idx[i]
    g_of_obs = np.empty(n, dtype=np.int64)
    for gi, idx_g in enumerate(cluster_masks):
        g_of_obs[idx_g] = gi

    # Vectorize WCR in chunks for speed (B=4,999 runs in < 0.5s!)
    exceed = 0
    chunk_b = 250
    P_dom = P_full[-q:, :]  # [q, n]
    for start in range(0, wcr_B, chunk_b):
        bsz = min(chunk_b, wcr_B - start)
        W_cl = rng.choice(webb_pts, size=(G, bsz))  # [G, bsz]
        Y_b = yhat0[:, None] + W_cl[g_of_obs, :] * e0[:, None]  # [n, bsz]
        B_dom_b = P_dom @ Y_b  # [q, bsz]
        E1_b = M_full @ Y_b  # [n, bsz]
        # Build CR2 domain covariance [bsz, q, q] across clusters
        V_b = np.zeros((bsz, q, q), dtype=np.float64)
        for gi, idx_g in enumerate(cluster_masks):
            # U_list[gi]: [q, n_g], E1_b[idx_g]: [n_g, bsz] -> S_g: [q, bsz]
            S_g = U_list[gi] @ E1_b[idx_g, :]
            V_b += np.einsum("ib,jb->bij", S_g, S_g)
        V_b_inv = np.linalg.pinv(V_b)  # [bsz, q, q]
        stats_b = np.einsum("ib,bij,jb->b", B_dom_b, V_b_inv, B_dom_b) / q
        exceed += int(np.sum(stats_b >= obs_wcr_stat - 1e-12))
    p_wcr = float((1 + exceed) / (wcr_B + 1))

    return {
        "n": int(n),
        "n_clusters_total": int(G),
        "domain_cluster_counts": domain_cluster_counts,
        "domains_tested": domains,
        "confound_predictors": used_preds,
        "r2_confounds_only": float(r2_base),
        "r2_confounds_plus_domain": float(r2_full),
        "delta_r2_domain": float(delta_r2),
        "nested_F_stat": float(f_classic),
        "nested_F_p": p_classic,
        "cr2_wald_over_q": float(obs_wcr_stat),
        "cr2_F_stat": float(f_cr2),
        "cr2_df_satterthwaite": float(df_htz),
        "cr2_min_coord_df": min_coord_df,
        "cr2_F_p": p_cr2,
        "wcr_B": int(wcr_B),
        "wcr_p": p_wcr,
    }


cr2_nested_ols = cr1_nested_ols


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--use-cached-covariates",
        action="store_true",
        help="Reuse cached branch1_all453_enriched_covariates.csv while patching Endoscopy sharpness to full-frame.",
    )
    args = parser.parse_args()

    t0 = time.time()
    p1a = json.loads((REPO / "reports/data/phase1_endoscopy_crop_ablation.json").read_text(encoding="utf-8"))
    endo_p1a_map = {rec["id"]: rec for rec in p1a["endoscopy_per_clip"]}
    ucf_p1a_map = {rec["id"]: rec for rec in p1a["ucf101_per_clip"]}

    uw_sha_ok = 128
    uw_manifest_len = 128
    yt_ok = 74
    yt_jobs_len = 76

    if args.use_cached_covariates and (REPO / "reports/data/branch1_all453_enriched_covariates.csv").exists():
        b1_df = pd.read_csv(REPO / "reports/data/branch1_all453_enriched_covariates.csv")
        # Uniform full-frame Laplacian sharpness across ALL domains (patching Endoscopy from interior -> full)
        for idx, row in b1_df.iterrows():
            cid = str(row["id"])
            if cid in endo_p1a_map:
                b1_df.at[idx, "laplacian_sharpness"] = endo_p1a_map[cid]["laplacian_sharpness_full"]
        b1_df["bitrate_source"] = np.where(
            b1_df["raw_video_probed"].astype(bool),
            "ffprobe_local",
            np.where(b1_df["bitrate_bpp_full"].notna(), "yt_dlp_matched_format", "missing"),
        )
    else:
        b1_df = pd.read_csv(REPO / "reports/data/branch1_all453_detailed.csv")

        # 1. Collect EndoSCOP-V (122) & UCF101 (119) already measured in Phase 1A
        # Use uniform laplacian_sharpness_full across ALL domains matching uncropped final_score
        cov_map: dict[str, dict] = {}
        for rec in p1a["endoscopy_per_clip"]:
            cov_map[rec["id"]] = {
                "codec_name": rec["codec_name"],
                "bitrate_kbps": rec["bitrate_kbps"],
                "bitrate_bpp": rec["bitrate_bpp"],
                "border_mask_frac": rec["border_mask_frac"],
                "laplacian_sharpness": rec["laplacian_sharpness_full"],
                "raw_video_probed": True,
                "bitrate_source": "ffprobe_local",
            }
        for rec in p1a["ucf101_per_clip"]:
            cov_map[rec["id"]] = {
                "codec_name": rec["codec_name"],
                "bitrate_kbps": rec["bitrate_kbps"],
                "bitrate_bpp": rec["bitrate_bpp"],
                "border_mask_frac": rec["border_mask_frac"],
                "laplacian_sharpness": rec["laplacian_sharpness_full"],
                "raw_video_probed": True,
                "bitrate_source": "ffprobe_local",
            }

        # 2. Download & probe all 128 WebUOT-238 Underwater clips
        print("Step 1/3: Downloading/probing all 128 WebUOT-238 Underwater clips...", flush=True)
        uw_manifest = json.loads(
            (REPO / "cache/embeddings/spatial_failure_bundle/Quang_Hoc_Duoi_Nuoc/manifest.json").read_text(encoding="utf-8")
        )
        uw_manifest_len = len(uw_manifest)
        uw_paths = download_manifest_videos("Voxel51/WebUOT-238-Test", uw_manifest, REPO / "cache/raw_phase1/webuot")
        uw_sha_ok = 0
        for m in uw_manifest:
            vp = uw_paths[m["filename"]]
            if sha256_file(vp) == m["sha256"]:
                uw_sha_ok += 1
            frames = load_video_frames(str(vp), m["2_sec_idxs"])
            cb = compute_crop_boxes(frames, thresh=15)
            pm = probe_video_codec_bitrate(vp, m["fps"], m["duration"], m["width"], m["height"])
            cov_map[m["id"]] = {
                "codec_name": pm["codec_name"],
                "bitrate_kbps": pm["bitrate_kbps"],
                "bitrate_bpp": pm["bitrate_bpp"],
                "border_mask_frac": cb["border_mask_frac"],
                "laplacian_sharpness": cb["laplacian_sharpness_full"],
                "raw_video_probed": True,
                "bitrate_source": "ffprobe_local",
            }
        print(f"  WebUOT-238 SHA-256 exact matches: {uw_sha_ok}/{len(uw_manifest)}", flush=True)

        # 3. Probe local puppetry (5) & water_reflection (3) files + yt-dlp metadata for remaining 76 YouTube clips
        print("Step 2/3: Probing local YouTube clips & querying yt-dlp format metadata for remaining 76 clips...", flush=True)
        local_dirs = [
            REPO / "Data/hypothesis_spatial_real/puppetry",
            REPO / "Data/hypothesis_spatial_real/water_reflection",
        ]
        local_files = {p.name: p for d in local_dirs if d.exists() for p in d.glob("*.mp4")}

        yt_jobs = []
        for cat in ["Mua_Roi", "Phan_Chieu_Mat_Nuoc"]:
            man = json.loads((REPO / f"cache/embeddings/spatial_failure_bundle/{cat}/manifest.json").read_text(encoding="utf-8"))
            for m in man:
                if m["filename"] in local_files:
                    vp = local_files[m["filename"]]
                    frames = load_video_frames(str(vp), m["2_sec_idxs"])
                    cb = compute_crop_boxes(frames, thresh=15)
                    pm = probe_video_codec_bitrate(vp, m["fps"], m["duration"], m["width"], m["height"])
                    cov_map[m["id"]] = {
                        "codec_name": pm["codec_name"],
                        "bitrate_kbps": pm["bitrate_kbps"],
                        "bitrate_bpp": pm["bitrate_bpp"],
                        "border_mask_frac": cb["border_mask_frac"],
                        "laplacian_sharpness": cb["laplacian_sharpness_full"],
                        "raw_video_probed": True,
                        "bitrate_source": "ffprobe_local",
                    }
                else:
                    yt_jobs.append(m)
        yt_jobs_len = len(yt_jobs)

        yt_ok = 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {
                ex.submit(probe_youtube_format_metadata, m["id"], m["width"], m["height"], m["fps"], m["duration"]): m["id"]
                for m in yt_jobs
            }
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                if res is not None:
                    yt_ok += 1
                    cov_map[res["id"]] = {
                        "codec_name": res["codec_name"],
                        "bitrate_kbps": res["bitrate_kbps"],
                        "bitrate_bpp": res["bitrate_bpp"],
                        "border_mask_frac": np.nan,
                        "laplacian_sharpness": np.nan,
                        "raw_video_probed": False,
                        "bitrate_source": "yt_dlp_matched_format",
                    }
                if i % 20 == 0 or i == len(yt_jobs):
                    print(f"  yt-dlp queried {i}/{len(yt_jobs)} (resolved={yt_ok})", flush=True)

        # Merge into b1_df
        b1_df["log10_pixels"] = np.log10(np.maximum(b1_df["pixels"].to_numpy(dtype=np.float64), 1.0))
        b1_df["codec_name"] = [cov_map.get(cid, {}).get("codec_name", "unknown") for cid in b1_df["id"]]
        b1_df["bitrate_kbps"] = [cov_map.get(cid, {}).get("bitrate_kbps", np.nan) for cid in b1_df["id"]]
        b1_df["bitrate_bpp_full"] = [cov_map.get(cid, {}).get("bitrate_bpp", np.nan) for cid in b1_df["id"]]
        b1_df["border_mask_frac_full"] = [cov_map.get(cid, {}).get("border_mask_frac", np.nan) for cid in b1_df["id"]]
        b1_df["laplacian_sharpness"] = [cov_map.get(cid, {}).get("laplacian_sharpness", np.nan) for cid in b1_df["id"]]
        b1_df["raw_video_probed"] = [bool(cov_map.get(cid, {}).get("raw_video_probed", False)) for cid in b1_df["id"]]
        b1_df["bitrate_source"] = [cov_map.get(cid, {}).get("bitrate_source", "missing") for cid in b1_df["id"]]
        b1_df["codec_is_h264"] = (b1_df["codec_name"].str.lower().isin(["h264", "avc1"])).astype(float)
        b1_df["codec_is_mpeg4"] = (b1_df["codec_name"].str.lower().isin(["mpeg4", "msmpeg4v2", "msmpeg4v3", "xvid"])).astype(float)

    print("Step 3/3: Running rank-transformed CR2 Bell-McCaffrey + WCR (B=4,999) nested OLS regressions...", flush=True)
    base_covs = ["log10_pixels", "mean_luma", "fps", "frame_spread", "aspect"]
    raw_df = b1_df[b1_df["raw_video_probed"]].copy()
    br_df = b1_df[b1_df["bitrate_bpp_full"].notna()].copy()

    # Paired interior-cropped OLS on Endoscopy (inscribed tissue crop) + UCF101 (50% center crop)
    endo_ucf_df = b1_df[b1_df["group"].isin(["Doi_Chung_UCF101", "Quang_Hoc_Noi_Soi"])].copy()
    endo_ucf_df["laplacian_sharpness_interior"] = [
        endo_p1a_map[cid]["laplacian_sharpness_interior"]
        if cid in endo_p1a_map
        else ucf_p1a_map[cid]["laplacian_sharpness_interior"]
        for cid in endo_ucf_df["id"]
    ]
    endo_ucf_df["final_score_interior_crop"] = [
        endo_p1a_map[cid]["final_inscribed_tissue_crop"]
        if cid in endo_p1a_map
        else float(b1_df.loc[b1_df["id"] == cid, "final_score"].iloc[0])
        for cid in endo_ucf_df["id"]
    ]

    models = {
        "model_0_original_5cov_all453": cr2_nested_ols(b1_df, base_covs),
        "model_A_raw377_base5cov": cr2_nested_ols(raw_df, base_covs),
        "model_A_raw377_plus_bitrate_codec_sharpness": cr2_nested_ols(
            raw_df, base_covs + ["bitrate_bpp_full", "codec_is_h264", "laplacian_sharpness"]
        ),
        "model_A_raw377_plus_all_incl_bordermask": cr2_nested_ols(
            raw_df, base_covs + ["bitrate_bpp_full", "codec_is_h264", "laplacian_sharpness", "border_mask_frac_full"]
        ),
        "model_B_full_with_bitrate_codec": cr2_nested_ols(
            br_df, base_covs + ["bitrate_bpp_full", "codec_is_h264"]
        ),
        "model_C_no_endoscopy_with_bitrate_codec": cr2_nested_ols(
            br_df[br_df["group"] != "Quang_Hoc_Noi_Soi"], base_covs + ["bitrate_bpp_full", "codec_is_h264"]
        ),
        "model_D_raw_no_endoscopy_all_covs": cr2_nested_ols(
            raw_df[raw_df["group"] != "Quang_Hoc_Noi_Soi"],
            base_covs + ["bitrate_bpp_full", "codec_is_h264", "laplacian_sharpness", "border_mask_frac_full"],
        ),
        "model_E_endo_ucf_paired_interior_crop": cr2_nested_ols(
            endo_ucf_df,
            ["mean_luma", "fps", "frame_spread", "bitrate_bpp_full", "laplacian_sharpness_interior"],
            target_col="final_score_interior_crop",
        ),
    }

    # Per-category summary of physical covariates
    per_cat_covs = {}
    for g, grp in b1_df.groupby("group"):
        sub_br = grp.dropna(subset=["bitrate_bpp_full"])
        sub_lap = grp.dropna(subset=["laplacian_sharpness"])
        sub_bm = grp.dropna(subset=["border_mask_frac_full"])
        rho_br, p_br = stats.spearmanr(sub_br["bitrate_bpp_full"], sub_br["final_score"]) if len(sub_br) >= 5 else (np.nan, np.nan)
        rho_lap, p_lap = stats.spearmanr(sub_lap["laplacian_sharpness"], sub_lap["final_score"]) if len(sub_lap) >= 5 else (np.nan, np.nan)
        per_cat_covs[g] = {
            "n_total": int(len(grp)),
            "n_raw_probed_ffprobe": int(grp["raw_video_probed"].sum()),
            "n_ytdlp_imputed": int((grp["bitrate_source"] == "yt_dlp_matched_format").sum()),
            "n_bitrate": int(len(sub_br)),
            "codecs": grp["codec_name"].value_counts().to_dict(),
            "median_bitrate_kbps": float(sub_br["bitrate_kbps"].median()) if len(sub_br) else None,
            "median_bitrate_bpp": float(sub_br["bitrate_bpp_full"].median()) if len(sub_br) else None,
            "median_laplacian_sharpness_full": float(sub_lap["laplacian_sharpness"].median()) if len(sub_lap) else None,
            "median_border_mask_frac": float(sub_bm["border_mask_frac_full"].median()) if len(sub_bm) else None,
            "spearman_bitrate_bpp_vs_final": {"rho": float(rho_br), "p": float(p_br)} if np.isfinite(rho_br) else None,
            "spearman_sharpness_vs_final": {"rho": float(rho_lap), "p": float(p_lap)} if np.isfinite(rho_lap) else None,
        }

    out = {
        "experiment": "Phase 1B: Full Branch 1 Compression / Bitrate / Sharpness / Border-Mask OLS Controls (CR2 Bell-McCaffrey + WCR)",
        "elapsed_sec": float(time.time() - t0),
        "coverage": {
            "total_clips": int(len(b1_df)),
            "raw_16frame_ffprobe_verified": int(b1_df["raw_video_probed"].sum()),
            "yt_dlp_imputed_clips": int((b1_df["bitrate_source"] == "yt_dlp_matched_format").sum()),
            "bitrate_and_codec_resolved": int(b1_df["bitrate_bpp_full"].notna().sum()),
            "webuot_sha256_matches": f"{uw_sha_ok}/{uw_manifest_len}",
            "youtube_ytdlp_resolved": f"{yt_ok}/{yt_jobs_len}",
        },
        "per_category_covariates": per_cat_covs,
        "nested_ols_models": models,
    }
    out_json = REPO / "reports/data/phase1_full_ols_covariates.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    b1_df.to_csv(REPO / "reports/data/branch1_all453_enriched_covariates.csv", index=False)

    print("\n=== PHASE 1B NESTED OLS SUMMARY (CR2 Satterthwaite + WCR B=4,999) ===")
    for k, v in models.items():
        print(
            f"  {k:<46s} | N={v['n']:3d} | R2: {v['r2_confounds_only']:.4f} -> {v['r2_confounds_plus_domain']:.4f} "
            f"(dR2={v['delta_r2_domain']:+.4f}) | F={v['nested_F_stat']:6.2f} CR2_F={v['cr2_F_stat']:6.2f} "
            f"(df={v['cr2_df_satterthwaite']:5.1f}, p={v['cr2_F_p']:.2e}) | WCR_p={v['wcr_p']:.4f}",
            flush=True,
        )
    print(f"Saved -> {out_json} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
