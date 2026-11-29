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


def cr1_nested_ols(df: pd.DataFrame, confound_cols: list[str], domain_ref: str = "Doi_Chung_UCF101") -> dict:
    """Rank-transformed nested OLS with Liang-Zeger CR1 cluster-robust Wald F test."""
    sub = df.dropna(subset=["final_score"] + confound_cols).copy().reset_index(drop=True)
    n = len(sub)
    y = stats.rankdata(sub["final_score"].to_numpy(dtype=np.float64))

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
    e0 = y - X_base @ b0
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

    # CR1 cluster-robust covariance (per source_cluster)
    clusters = sub["source_cluster"].to_numpy()
    uniq_c = np.unique(clusters)
    G = len(uniq_c)
    XtX_inv = np.linalg.pinv(X_full.T @ X_full)
    meat = np.zeros((p_full, p_full), dtype=np.float64)
    for c in uniq_c:
        mask = clusters == c
        score_c = X_full[mask].T @ e1[mask]
        meat += np.outer(score_c, score_c)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - p_full, 1))
    V_cr1 = scale * (XtX_inv @ meat @ XtX_inv)

    b_dom = b1[-q:]
    V_dom = V_cr1[-q:, -q:]
    wald = float(b_dom.T @ np.linalg.pinv(V_dom) @ b_dom)
    f_cr1 = wald / q
    p_cr1 = float(stats.f.sf(f_cr1, q, max(G - 1, 1)))

    return {
        "n": int(n),
        "domains_tested": domains,
        "confound_predictors": used_preds,
        "r2_confounds_only": float(r2_base),
        "r2_confounds_plus_domain": float(r2_full),
        "delta_r2_domain": float(delta_r2),
        "nested_F_stat": float(f_classic),
        "nested_F_p": p_classic,
        "cr1_F_stat": float(f_cr1),
        "cr1_F_p": p_cr1,
    }


def main() -> None:
    t0 = time.time()
    b1_df = pd.read_csv(REPO / "reports/data/branch1_all453_detailed.csv")
    p1a = json.loads((REPO / "reports/data/phase1_endoscopy_crop_ablation.json").read_text(encoding="utf-8"))

    # 1. Collect EndoSCOP-V (122) & UCF101 (119) already measured in Phase 1A
    cov_map: dict[str, dict] = {}
    for rec in p1a["endoscopy_per_clip"]:
        cov_map[rec["id"]] = {
            "codec_name": rec["codec_name"],
            "bitrate_kbps": rec["bitrate_kbps"],
            "bitrate_bpp": rec["bitrate_bpp"],
            "border_mask_frac": rec["border_mask_frac"],
            "laplacian_sharpness": rec["laplacian_sharpness_interior"],
            "raw_video_probed": True,
        }
    for rec in p1a["ucf101_per_clip"]:
        cov_map[rec["id"]] = {
            "codec_name": rec["codec_name"],
            "bitrate_kbps": rec["bitrate_kbps"],
            "bitrate_bpp": rec["bitrate_bpp"],
            "border_mask_frac": rec["border_mask_frac"],
            "laplacian_sharpness": rec["laplacian_sharpness_full"],
            "raw_video_probed": True,
        }

    # 2. Download & probe all 128 WebUOT-238 Underwater clips
    print("Step 1/3: Downloading/probing all 128 WebUOT-238 Underwater clips...", flush=True)
    uw_manifest = json.loads(
        (REPO / "cache/embeddings/spatial_failure_bundle/Quang_Hoc_Duoi_Nuoc/manifest.json").read_text(encoding="utf-8")
    )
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
                }
            else:
                yt_jobs.append(m)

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
    b1_df["codec_is_h264"] = (b1_df["codec_name"].str.lower().isin(["h264", "avc1"])).astype(float)
    b1_df["codec_is_mpeg4"] = (b1_df["codec_name"].str.lower().isin(["mpeg4", "msmpeg4v2", "msmpeg4v3", "xvid"])).astype(float)

    print("Step 3/3: Running rank-transformed CR1 cluster-robust nested OLS regressions...", flush=True)
    base_covs = ["log10_pixels", "mean_luma", "fps", "frame_spread", "aspect"]
    raw_df = b1_df[b1_df["raw_video_probed"]].copy()
    br_df = b1_df[b1_df["bitrate_bpp_full"].notna()].copy()

    models = {
        "model_0_original_5cov_all453": cr1_nested_ols(b1_df, base_covs),
        "model_A_raw377_base5cov": cr1_nested_ols(raw_df, base_covs),
        "model_A_raw377_plus_bitrate_codec_sharpness": cr1_nested_ols(
            raw_df, base_covs + ["bitrate_bpp_full", "codec_is_h264", "laplacian_sharpness"]
        ),
        "model_A_raw377_plus_all_incl_bordermask": cr1_nested_ols(
            raw_df, base_covs + ["bitrate_bpp_full", "codec_is_h264", "laplacian_sharpness", "border_mask_frac_full"]
        ),
        "model_B_full_with_bitrate_codec": cr1_nested_ols(
            br_df, base_covs + ["bitrate_bpp_full", "codec_is_h264"]
        ),
        "model_C_no_endoscopy_with_bitrate_codec": cr1_nested_ols(
            br_df[br_df["group"] != "Quang_Hoc_Noi_Soi"], base_covs + ["bitrate_bpp_full", "codec_is_h264"]
        ),
        "model_D_raw_no_endoscopy_all_covs": cr1_nested_ols(
            raw_df[raw_df["group"] != "Quang_Hoc_Noi_Soi"],
            base_covs + ["bitrate_bpp_full", "codec_is_h264", "laplacian_sharpness", "border_mask_frac_full"],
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
            "n_raw_probed": int(grp["raw_video_probed"].sum()),
            "n_bitrate": int(len(sub_br)),
            "codecs": grp["codec_name"].value_counts().to_dict(),
            "median_bitrate_kbps": float(sub_br["bitrate_kbps"].median()) if len(sub_br) else None,
            "median_bitrate_bpp": float(sub_br["bitrate_bpp_full"].median()) if len(sub_br) else None,
            "median_laplacian_sharpness": float(sub_lap["laplacian_sharpness"].median()) if len(sub_lap) else None,
            "median_border_mask_frac": float(sub_bm["border_mask_frac_full"].median()) if len(sub_bm) else None,
            "spearman_bitrate_bpp_vs_final": {"rho": float(rho_br), "p": float(p_br)} if np.isfinite(rho_br) else None,
            "spearman_sharpness_vs_final": {"rho": float(rho_lap), "p": float(p_lap)} if np.isfinite(rho_lap) else None,
        }

    out = {
        "experiment": "Phase 1B: Full Branch 1 Compression / Bitrate / Sharpness / Border-Mask OLS Controls",
        "elapsed_sec": float(time.time() - t0),
        "coverage": {
            "total_clips": int(len(b1_df)),
            "raw_16frame_probed": int(b1_df["raw_video_probed"].sum()),
            "bitrate_and_codec_resolved": int(b1_df["bitrate_bpp_full"].notna().sum()),
            "webuot_sha256_matches": f"{uw_sha_ok}/{len(uw_manifest)}",
            "youtube_ytdlp_resolved": f"{yt_ok}/{len(yt_jobs)}",
        },
        "per_category_covariates": per_cat_covs,
        "nested_ols_models": models,
    }
    out_json = REPO / "reports/data/phase1_full_ols_covariates.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    b1_df.to_csv(REPO / "reports/data/branch1_all453_enriched_covariates.csv", index=False)

    print("\n=== PHASE 1B NESTED OLS SUMMARY ===")
    for k, v in models.items():
        print(
            f"  {k:<46s} | N={v['n']:3d} | R2: {v['r2_confounds_only']:.4f} -> {v['r2_confounds_plus_domain']:.4f} "
            f"(dR2={v['delta_r2_domain']:+.4f}) | F={v['nested_F_stat']:6.2f} CR1_F={v['cr1_F_stat']:6.2f} p={v['cr1_F_p']:.2e}",
            flush=True,
        )
    print(f"Saved -> {out_json} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
