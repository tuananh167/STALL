"""Phase 1 Experiment 1A: Endoscopy Interior Center-Crop & Border-Mask Ablation.

Downloads the exact 122 audited EndoSCOP-V clips (Abhi25t/EndoSCOP-V) and 119 UCF101
everyday control clips (bitmind/UCF101-Videos) matching the SHA-256 hashes and exact
2_sec_idxs in cache/embeddings/spatial_failure_bundle/, extracts pure-float32 DINOv3
ViT-L/16 embeddings across four controlled framing conditions:
  1. uncropped_official     : Exact STALL Resize((224,224)) (verifies bit-exact parity).
  2. square_center_crop     : Aspect-preserving min(H,W) square crop -> Resize((224,224)).
  3. inscribed_tissue_crop  : Largest zero-border square inscribed in the active tissue
                              viewport via Euclidean distance transform (0.95 * R / sqrt(2)).
  4. fixed_50pct_center_crop: Deterministic 50% * min(H,W) center square crop.

Also measures per-clip border_mask_frac, bitrate_bpp, codec, and Laplacian sharpness,
runs identical crop controls on UCF101 (N=119), evaluates against all 3,400 Sora+VEO3
ComGenVid clips, and saves a visual verification contact sheet.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from scipy import stats
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from stall import STALL, load_video_frames  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_video_codec_bitrate(path: Path, fps: float, duration: float, width: int, height: int) -> dict:
    size_bytes = path.stat().st_size
    codec = "unknown"
    bitrate_kbps = (size_bytes * 8.0) / max(duration * 1000.0, 1e-6)
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,bit_rate",
                "-show_entries",
                "format=bit_rate",
                "-of",
                "json",
                str(path),
            ],
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        meta = json.loads(out.decode("utf-8", errors="replace"))
        streams = meta.get("streams", [])
        if streams:
            codec = str(streams[0].get("codec_name", "unknown"))
            br = streams[0].get("bit_rate") or meta.get("format", {}).get("bit_rate")
            if br is not None and str(br).isdigit() and int(br) > 0:
                bitrate_kbps = int(br) / 1000.0
    except Exception:
        pass
    denom = max(duration * fps * width * height, 1.0)
    bitrate_bpp = (size_bytes * 8.0) / denom
    return {
        "file_size_bytes": int(size_bytes),
        "codec_name": codec,
        "bitrate_kbps": float(bitrate_kbps),
        "bitrate_bpp": float(bitrate_bpp),
    }


def boundary_dark_mask(gray: np.ndarray, thresh: int = 15) -> np.ndarray:
    """Return boolean mask of dark (< thresh) pixels connected to the image boundary."""
    dark = (gray < thresh).astype(np.uint8)
    n_labels, labels = cv2.connectedComponents(dark, connectivity=4)
    if n_labels <= 1:
        return np.zeros_like(gray, dtype=bool)
    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)
    if not border_labels:
        return np.zeros_like(gray, dtype=bool)
    return np.isin(labels, list(border_labels))


def compute_crop_boxes(frames_bgr: np.ndarray, thresh: int = 15) -> dict:
    """Compute border mask statistics and crop coordinates (y0, y1, x0, x1) for a clip."""
    t_len, h, w, _ = frames_bgr.shape
    grays = np.stack([cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2GRAY) for i in range(t_len)], axis=0)
    max_gray = np.max(grays, axis=0)

    bmask_max = boundary_dark_mask(max_gray, thresh=thresh)
    bmask_per_frame = np.array([np.mean(boundary_dark_mask(grays[i], thresh=thresh)) for i in range(t_len)])
    border_frac_mean = float(np.mean(bmask_per_frame))
    border_frac_union = float(np.mean(bmask_max))

    # 1. Square center crop: min(H, W)
    s_sq = min(h, w)
    sq_y0 = (h - s_sq) // 2
    sq_x0 = (w - s_sq) // 2
    box_square = (sq_y0, sq_y0 + s_sq, sq_x0, sq_x0 + s_sq)

    # 2. Inscribed interior tissue square via Euclidean distance transform on active viewport
    active = (~bmask_max).astype(np.uint8)
    # Pad with 0 on image boundary so distanceTransform also respects frame edges
    active_pad = np.pad(active, 1, mode="constant", constant_values=0)
    dist = cv2.distanceTransform(active_pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
    cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    radius = float(dist[cy, cx])
    half_side = max(32, int(math.floor(0.95 * radius / math.sqrt(2.0))))
    in_y0 = max(0, int(cy) - half_side)
    in_y1 = min(h, int(cy) + half_side)
    in_x0 = max(0, int(cx) - half_side)
    in_x1 = min(w, int(cx) + half_side)
    # Make strictly square
    side = min(in_y1 - in_y0, in_x1 - in_x0)
    in_y1 = in_y0 + side
    in_x1 = in_x0 + side
    box_inscribed = (in_y0, in_y1, in_x0, in_x1)

    # 3. Deterministic fixed 50% center square
    s50 = max(32, int(round(0.50 * min(h, w))))
    f50_y0 = (h - s50) // 2
    f50_x0 = (w - s50) // 2
    box_fixed50 = (f50_y0, f50_y0 + s50, f50_x0, f50_x0 + s50)

    # Post-crop dark border check & Laplacian sharpness
    post_inscribed_dark = float(
        np.mean([np.mean(boundary_dark_mask(grays[i, in_y0:in_y1, in_x0:in_x1], thresh=thresh)) for i in range(t_len)])
    )
    post_fixed50_dark = float(
        np.mean([np.mean(boundary_dark_mask(grays[i, f50_y0:f50_y0 + s50, f50_x0:f50_x0 + s50], thresh=thresh)) for i in range(t_len)])
    )
    lap_full = float(np.median([cv2.Laplacian(grays[i], cv2.CV_64F).var() for i in range(t_len)]))
    lap_inscribed = float(np.median([cv2.Laplacian(grays[i, in_y0:in_y1, in_x0:in_x1], cv2.CV_64F).var() for i in range(t_len)]))

    return {
        "border_mask_frac": border_frac_mean,
        "border_mask_frac_maxframe": border_frac_union,
        "inscribed_center_xy": [int(cx), int(cy)],
        "inscribed_radius_px": radius,
        "inscribed_side_px": int(side),
        "inscribed_area_frac": float((side * side) / (h * w)),
        "post_inscribed_border_frac": post_inscribed_dark,
        "post_fixed50_border_frac": post_fixed50_dark,
        "laplacian_sharpness_full": lap_full,
        "laplacian_sharpness_interior": lap_inscribed,
        "box_square": box_square,
        "box_inscribed": box_inscribed,
        "box_fixed50": box_fixed50,
    }


def download_manifest_videos(repo_id: str, manifest: list[dict], out_dir: Path, max_workers: int = 6) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {m["filename"] for m in manifest}
    api = HfApi()
    repo_files = api.list_repo_files(repo_id, repo_type="dataset")
    fn_to_rpath = {}
    for rf in repo_files:
        name = Path(rf.replace("\\", "/")).name
        if name in wanted:
            fn_to_rpath[name] = rf
    missing = wanted - set(fn_to_rpath.keys())
    if missing:
        raise RuntimeError(f"Missing {len(missing)} files in {repo_id}: {sorted(missing)[:5]}")

    def _fetch(fn: str) -> tuple[str, Path]:
        rpath = fn_to_rpath[fn]
        local_p = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=rpath,
                local_dir=str(out_dir),
            )
        )
        return fn, local_p

    results = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch, m["filename"]) for m in manifest]
        for i, fut in enumerate(as_completed(futs), 1):
            fn, p = fut.result()
            results[fn] = p
            if i % 30 == 0 or i == len(manifest):
                print(f"  [{repo_id}] Downloaded/cached {i}/{len(manifest)} ({time.time() - t0:.1f}s)", flush=True)
    return results


def embed_cropped_clips(
    detector: STALL,
    clip_frames_list: list[np.ndarray],
    batch_size: int = 32,
) -> np.ndarray:
    """Pure float32 DINOv3 ViT-L/16 embedding extraction matching src/stall.py bit-for-bit."""
    device = next(detector.model.parameters()).device
    flat_frames = [fr for vid in clip_frames_list for fr in vid]
    flat_embs = []
    with torch.no_grad():
        for start in range(0, len(flat_frames), batch_size):
            batch = flat_frames[start : start + batch_size]
            tensors = [
                detector.transform(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                for fr in batch
            ]
            x = torch.stack(tensors).to(device=device, dtype=torch.float32)
            flat_embs.append(detector.model(x).cpu().numpy().astype(np.float32))
    all_e = np.concatenate(flat_embs, axis=0)
    return all_e.reshape(len(clip_frames_list), 16, 1024)


def bootstrap_auc_ci(pos: np.ndarray, neg: np.ndarray, B: int = 2000, seed: int = 42) -> tuple[float, list[float]]:
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    auc = float(roc_auc_score(y, np.r_[pos, neg]))
    rng = np.random.RandomState(seed)
    vals = np.empty(B, dtype=np.float64)
    np_, nn_ = len(pos), len(neg)
    for b in range(B):
        ip = rng.randint(0, np_, size=np_)
        in_ = rng.randint(0, nn_, size=nn_)
        vals[b] = roc_auc_score(y, np.r_[pos[ip], neg[in_]])
    return auc, [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def compute_6band_energies(embs: np.ndarray, params: dict) -> dict:
    W_s = params["W_spat"].astype(np.float32)
    mu_s = params["mu_spat"].astype(np.float32)
    W_t = params["W_temp"].astype(np.float32)
    mu_t = params["mu_temp"].astype(np.float32)

    ord_s = np.argsort(np.sum(W_s.astype(np.float64) ** 2, axis=0))
    ord_t = np.argsort(np.sum(W_t.astype(np.float64) ** 2, axis=0))

    ys = np.matmul(embs - mu_s, W_s)
    ys2 = ys ** 2
    s_ll = -0.5 * (1024 * np.log(2.0 * np.pi) + ys2.sum(axis=-1))
    best_idx = np.argmax(s_ll, axis=1)
    best_ys2 = ys2[np.arange(len(embs)), best_idx][:, ord_s]

    diffs = embs[:, 1:, :] - embs[:, :-1, :]
    norms = np.linalg.norm(diffs, axis=-1, keepdims=True)
    safe_n = np.where(norms == 0, 1.0, norms)
    u = (diffs / safe_n).astype(np.float32)
    yt = np.matmul(u - mu_t, W_t)
    yt2 = yt ** 2
    t_ll = -0.5 * (1023 * np.log(2.0 * np.pi) + yt2.sum(axis=-1))
    t_ll[norms[..., 0] == 0] = np.inf
    worst_idx = np.argmin(t_ll, axis=1)
    worst_yt2 = yt2[np.arange(len(embs)), worst_idx][:, ord_t]

    sbands = [(0, 64), (64, 128), (128, 256), (256, 512), (512, 768), (768, 1024)]
    tbands = [(0, 64), (64, 128), (128, 256), (256, 512), (512, 768), (768, 1023)]
    return {
        "spatial": {f"pc_{a+1}_{b}": float(np.mean(best_ys2[:, a:b])) for a, b in sbands},
        "temporal": {f"pc_{a+1}_{b}": float(np.mean(worst_yt2[:, a:b])) for a, b in tbands},
    }


def evaluate_condition(
    embs: np.ndarray,
    detector: STALL,
    params: dict,
    fk_final: np.ndarray,
    fk_spat: np.ndarray,
    fk_temp: np.ndarray,
    thresholds: dict,
) -> tuple[dict, dict]:
    res = detector._scores_from_embs(embs)
    fin = res["final_score"].astype(np.float64)
    sp = res["spat_percentile"].astype(np.float64)
    tp = res["temp_percentile"].astype(np.float64)

    auc_tot, ci_tot = bootstrap_auc_ci(fin, fk_final)
    auc_sp, ci_sp = bootstrap_auc_ci(sp, fk_spat)
    auc_tp, ci_tp = bootstrap_auc_ci(tp, fk_temp)

    summary = {
        "N": int(len(fin)),
        "median_final": float(np.median(fin)),
        "iqr_final": [float(np.percentile(fin, 25)), float(np.percentile(fin, 75))],
        "median_spat": float(np.median(sp)),
        "median_temp": float(np.median(tp)),
        "fpr_lt_00903_pct": float(100.0 * np.mean(fin < 0.0903)),
        "fpr_lt_01638_pct": float(100.0 * np.mean(fin < 0.1637626559924652)),
        "fpr_at_10pct_msvd_pct": float(100.0 * np.mean(fin < thresholds["msvd_fpr10"])),
        "fpr_at_5pct_msvd_pct": float(100.0 * np.mean(fin < thresholds["msvd_fpr05"])),
        "pct_spat_lt_005": float(100.0 * np.mean(sp < 0.05)),
        "pct_temp_lt_005": float(100.0 * np.mean(tp < 0.05)),
        "auc_total": auc_tot,
        "auc_total_ci95": ci_tot,
        "auc_spatial": auc_sp,
        "auc_spatial_ci95": ci_sp,
        "auc_temporal": auc_tp,
        "auc_temporal_ci95": ci_tp,
        "pca_6band": compute_6band_energies(embs, params),
    }
    return summary, {"final": fin, "spat": sp, "temp": tp}


def make_verification_figure(
    sample_records: list[dict],
    out_path: Path,
) -> None:
    n_rows = len(sample_records)
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.5, 2.35 * n_rows), dpi=160)
    if n_rows == 1:
        axes = axes[None, :]
    col_titles = [
        "Original Full Frame\n(Green=Inscribed, Cyan=50%)",
        "Inscribed Tissue Crop\n(0% Lens Border)",
        "Fixed 50% Center Crop\n(Strict Interior Square)",
    ]
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=9.5, fontweight="bold", pad=8)

    for i, rec in enumerate(sample_records):
        fr = rec["mid_frame_bgr"].copy()
        y0, y1, x0, x1 = rec["box_inscribed"]
        f0, f1, g0, g1 = rec["box_fixed50"]

        vis = fr.copy()
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 4)
        cv2.rectangle(vis, (g0, f0), (g1, f1), (255, 255, 0), 3)

        crop_in = fr[y0:y1, x0:x1]
        crop_50 = fr[f0:f1, g0:g1]

        axes[i, 0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        axes[i, 0].set_xlabel(
            f"{rec['id']} | mask={rec['border_mask_frac']*100:.1f}% | Orig={rec['score_orig']:.3f}",
            fontsize=8.5,
        )
        axes[i, 1].imshow(cv2.cvtColor(crop_in, cv2.COLOR_BGR2RGB))
        axes[i, 1].set_xlabel(
            f"post-mask={rec['post_inscribed_border_frac']*100:.2f}% | Inscribed={rec['score_inscribed']:.3f}",
            fontsize=8.5,
        )
        axes[i, 2].imshow(cv2.cvtColor(crop_50, cv2.COLOR_BGR2RGB))
        axes[i, 2].set_xlabel(
            f"post-mask={rec['post_fixed50_border_frac']*100:.2f}% | Fixed50%={rec['score_fixed50']:.3f}",
            fontsize=8.5,
        )
        for j in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    fig.suptitle(
        "Phase 1 Endoscopy Framing Ablation: Visual Verification of Inscribed Zero-Border Tissue Crops",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Endoscopy Interior Center-Crop Ablation on device={device}", flush=True)

    params = dict(np.load(REPO / "precomputed" / "stall_params_vatex_dino_v3.npz"))
    detector = STALL(device, params, load_dino=True)

    # Load ComGenVid Sora+VEO3 and MSVD reference thresholds
    cgv = np.load(REPO / "cache" / "embeddings" / "comgenvid" / "comgenvid_2s_exact.npz", allow_pickle=False)
    cgv_embs = cgv["embeddings"].astype(np.float32)
    cgv_models = cgv["source_model"]
    idx_m = cgv_models == "MSVD"
    idx_fk = cgv["subset"] == "annotated"
    cgv_m_scores = detector._scores_from_embs(cgv_embs[idx_m])
    cgv_fk_scores = detector._scores_from_embs(cgv_embs[idx_fk])
    thresholds = {
        "msvd_fpr10": float(np.quantile(cgv_m_scores["final_score"], 0.10)),
        "msvd_fpr05": float(np.quantile(cgv_m_scores["final_score"], 0.05)),
    }
    fk_final = cgv_fk_scores["final_score"].astype(np.float64)
    fk_spat = cgv_fk_scores["spat_percentile"].astype(np.float64)
    fk_temp = cgv_fk_scores["temp_percentile"].astype(np.float64)

    # 1. Download EndoSCOP-V (122 clips) & UCF101 (119 clips)
    endo_manifest = json.loads(
        (REPO / "cache/embeddings/spatial_failure_bundle/Quang_Hoc_Noi_Soi/manifest.json").read_text(encoding="utf-8")
    )
    ucf_manifest = json.loads(
        (REPO / "cache/embeddings/spatial_failure_bundle/Doi_Chung_UCF101/manifest.json").read_text(encoding="utf-8")
    )
    endo_ref_embs = np.load(
        REPO / "cache/embeddings/spatial_failure_bundle/Quang_Hoc_Noi_Soi/embeddings_2s.npz", allow_pickle=False
    )["embeddings"].astype(np.float32)
    ucf_ref_embs = np.load(
        REPO / "cache/embeddings/spatial_failure_bundle/Doi_Chung_UCF101/embeddings_2s.npz", allow_pickle=False
    )["embeddings"].astype(np.float32)

    print("Step 1/4: Downloading/caching 122 EndoSCOP-V & 119 UCF101 source videos...", flush=True)
    endo_paths = download_manifest_videos("Abhi25t/EndoSCOP-V", endo_manifest, REPO / "cache/raw_phase1/endoscop_v")
    ucf_paths = download_manifest_videos("bitmind/UCF101-Videos", ucf_manifest, REPO / "cache/raw_phase1/ucf101")

    # 2. Load exact 2_sec_idxs frames, verify SHA-256, compute border masks & crop boxes
    print("Step 2/4: Decoding exact 16 frames, verifying SHA-256, and detecting endoscopic viewports...", flush=True)
    endo_frames_orig, endo_frames_sq, endo_frames_ins, endo_frames_f50 = [], [], [], []
    endo_clip_meta = []
    sha_matches_endo = 0
    vis_cache = []

    for i, m in enumerate(endo_manifest):
        vp = endo_paths[m["filename"]]
        if sha256_file(vp) == m["sha256"]:
            sha_matches_endo += 1
        frames = load_video_frames(str(vp), m["2_sec_idxs"])
        assert len(frames) == 16, f"Expected 16 frames for {m['id']}, got {len(frames)}"

        cb = compute_crop_boxes(frames, thresh=15)
        pm = probe_video_codec_bitrate(vp, m["fps"], m["duration"], m["width"], m["height"])
        y0, y1, x0, x1 = cb["box_square"]
        iy0, iy1, ix0, ix1 = cb["box_inscribed"]
        fy0, fy1, fx0, fx1 = cb["box_fixed50"]

        endo_frames_orig.append(frames)
        endo_frames_sq.append(frames[:, y0:y1, x0:x1, :])
        endo_frames_ins.append(frames[:, iy0:iy1, ix0:ix1, :])
        endo_frames_f50.append(frames[:, fy0:fy1, fx0:fx1, :])

        meta_rec = {
            "id": m["id"],
            "filename": m["filename"],
            "width": m["width"],
            "height": m["height"],
            "fps": m["fps"],
            "duration": m["duration"],
            **pm,
            **{k: v for k, v in cb.items() if not k.startswith("box_")},
        }
        endo_clip_meta.append(meta_rec)
        if i in [0, 15, 30, 45, 60, 75, 95, 115]:
            vis_cache.append({"idx": i, "id": m["id"], "mid_frame_bgr": frames[8], **cb})

    print(f"  EndoSCOP-V SHA-256 exact matches: {sha_matches_endo}/{len(endo_manifest)}", flush=True)

    ucf_frames_orig, ucf_frames_sq, ucf_frames_f50 = [], [], []
    ucf_clip_meta = []
    sha_matches_ucf = 0
    for m in ucf_manifest:
        vp = ucf_paths[m["filename"]]
        if sha256_file(vp) == m["sha256"]:
            sha_matches_ucf += 1
        frames = load_video_frames(str(vp), m["2_sec_idxs"])
        assert len(frames) == 16, f"Expected 16 frames for {m['id']}, got {len(frames)}"
        cb = compute_crop_boxes(frames, thresh=15)
        pm = probe_video_codec_bitrate(vp, m["fps"], m["duration"], m["width"], m["height"])
        y0, y1, x0, x1 = cb["box_square"]
        fy0, fy1, fx0, fx1 = cb["box_fixed50"]
        ucf_frames_orig.append(frames)
        ucf_frames_sq.append(frames[:, y0:y1, x0:x1, :])
        ucf_frames_f50.append(frames[:, fy0:fy1, fx0:fx1, :])
        ucf_clip_meta.append({
            "id": m["id"],
            "filename": m["filename"],
            **pm,
            "border_mask_frac": cb["border_mask_frac"],
            "laplacian_sharpness_full": cb["laplacian_sharpness_full"],
            "laplacian_sharpness_interior": cb["laplacian_sharpness_interior"],
        })
    print(f"  UCF101 SHA-256 exact matches: {sha_matches_ucf}/{len(ucf_manifest)}", flush=True)

    # 3. Extract pure-float32 DINOv3 embeddings on GPU
    print("Step 3/4: Extracting pure-float32 DINOv3 ViT-L/16 embeddings across all crop conditions...", flush=True)
    e_endo_orig = embed_cropped_clips(detector, endo_frames_orig, batch_size=32)
    e_endo_sq = embed_cropped_clips(detector, endo_frames_sq, batch_size=32)
    e_endo_ins = embed_cropped_clips(detector, endo_frames_ins, batch_size=32)
    e_endo_f50 = embed_cropped_clips(detector, endo_frames_f50, batch_size=32)

    e_ucf_orig = embed_cropped_clips(detector, ucf_frames_orig, batch_size=32)
    e_ucf_sq = embed_cropped_clips(detector, ucf_frames_sq, batch_size=32)
    e_ucf_f50 = embed_cropped_clips(detector, ucf_frames_f50, batch_size=32)

    parity_endo_max = float(np.max(np.abs(e_endo_orig - endo_ref_embs)))
    parity_ucf_max = float(np.max(np.abs(e_ucf_orig - ucf_ref_embs)))
    print(f"  Uncropped parity max abs diff: EndoSCOP-V={parity_endo_max:.3e}, UCF101={parity_ucf_max:.3e}", flush=True)

    # Save embeddings cache
    emb_cache_path = REPO / "cache/embeddings/phase1_endoscopy_crops.npz"
    np.savez(
        emb_cache_path,
        endo_ids=np.array([m["id"] for m in endo_manifest]),
        endo_orig=e_endo_orig,
        endo_square=e_endo_sq,
        endo_inscribed=e_endo_ins,
        endo_fixed50=e_endo_f50,
        ucf_ids=np.array([m["id"] for m in ucf_manifest]),
        ucf_orig=e_ucf_orig,
        ucf_square=e_ucf_sq,
        ucf_fixed50=e_ucf_f50,
    )

    # 4. Evaluate all conditions & paired statistical tests
    print("Step 4/4: Scoring all framing conditions & generating visual verification sheet...", flush=True)
    endo_conds = {
        "uncropped_official": e_endo_orig,
        "square_center_crop": e_endo_sq,
        "inscribed_tissue_crop": e_endo_ins,
        "fixed_50pct_center_crop": e_endo_f50,
    }
    ucf_conds = {
        "uncropped_official": e_ucf_orig,
        "square_center_crop": e_ucf_sq,
        "fixed_50pct_center_crop": e_ucf_f50,
    }

    endo_results, endo_raw = {}, {}
    for name, emb in endo_conds.items():
        endo_results[name], endo_raw[name] = evaluate_condition(emb, detector, params, fk_final, fk_spat, fk_temp, thresholds)
        r = endo_results[name]
        print(
            f"  [EndoSCOP-V | {name:<23}] med={r['median_final']:.4f} (S={r['median_spat']:.4f}/T={r['median_temp']:.4f}) | "
            f"FPR<0.090={r['fpr_lt_00903_pct']:5.1f}% FPR@10%={r['fpr_at_10pct_msvd_pct']:5.1f}% | "
            f"AUC={r['auc_total']:.4f} (S={r['auc_spatial']:.4f}/T={r['auc_temporal']:.4f}) | "
            f"PC769={r['pca_6band']['spatial']['pc_769_1024']:.3f}",
            flush=True,
        )

    ucf_results, ucf_raw = {}, {}
    for name, emb in ucf_conds.items():
        ucf_results[name], ucf_raw[name] = evaluate_condition(emb, detector, params, fk_final, fk_spat, fk_temp, thresholds)
        r = ucf_results[name]
        print(
            f"  [UCF101 Ctrl | {name:<23}] med={r['median_final']:.4f} (S={r['median_spat']:.4f}/T={r['median_temp']:.4f}) | "
            f"FPR<0.090={r['fpr_lt_00903_pct']:5.1f}% FPR@10%={r['fpr_at_10pct_msvd_pct']:5.1f}% | "
            f"AUC={r['auc_total']:.4f} (S={r['auc_spatial']:.4f}/T={r['auc_temporal']:.4f}) | "
            f"PC769={r['pca_6band']['spatial']['pc_769_1024']:.3f}",
            flush=True,
        )

    # Paired Wilcoxon tests on Endoscopy & UCF101
    def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
        stat, pval = stats.wilcoxon(b - a)
        return {
            "median_delta": float(np.median(b - a)),
            "mean_delta": float(np.mean(b - a)),
            "pct_improved": float(100.0 * np.mean(b > a)),
            "wilcoxon_stat": float(stat),
            "wilcoxon_p": float(pval),
        }

    paired_tests = {
        "endo_inscribed_vs_orig": paired_wilcoxon(endo_raw["uncropped_official"]["final"], endo_raw["inscribed_tissue_crop"]["final"]),
        "endo_fixed50_vs_orig": paired_wilcoxon(endo_raw["uncropped_official"]["final"], endo_raw["fixed_50pct_center_crop"]["final"]),
        "endo_square_vs_orig": paired_wilcoxon(endo_raw["uncropped_official"]["final"], endo_raw["square_center_crop"]["final"]),
        "ucf_fixed50_vs_orig": paired_wilcoxon(ucf_raw["uncropped_official"]["final"], ucf_raw["fixed_50pct_center_crop"]["final"]),
        "ucf_square_vs_orig": paired_wilcoxon(ucf_raw["uncropped_official"]["final"], ucf_raw["square_center_crop"]["final"]),
    }

    # Attach per-clip scores to metadata
    for i, rec in enumerate(endo_clip_meta):
        for cname in endo_conds:
            rec[f"final_{cname}"] = float(endo_raw[cname]["final"][i])
            rec[f"spat_{cname}"] = float(endo_raw[cname]["spat"][i])
            rec[f"temp_{cname}"] = float(endo_raw[cname]["temp"][i])

    for vc in vis_cache:
        idx = vc["idx"]
        vc["score_orig"] = float(endo_raw["uncropped_official"]["final"][idx])
        vc["score_inscribed"] = float(endo_raw["inscribed_tissue_crop"]["final"][idx])
        vc["score_fixed50"] = float(endo_raw["fixed_50pct_center_crop"]["final"][idx])

    fig_path = REPO / "reports/figures/phase1_endoscopy_crop_verification.png"
    make_verification_figure(vis_cache, fig_path)

    border_stats = {
        "endo_border_mask_frac_median": float(np.median([r["border_mask_frac"] for r in endo_clip_meta])),
        "endo_border_mask_frac_iqr": [
            float(np.percentile([r["border_mask_frac"] for r in endo_clip_meta], 25)),
            float(np.percentile([r["border_mask_frac"] for r in endo_clip_meta], 75)),
        ],
        "endo_post_inscribed_border_frac_max": float(np.max([r["post_inscribed_border_frac"] for r in endo_clip_meta])),
        "endo_post_inscribed_border_frac_mean": float(np.mean([r["post_inscribed_border_frac"] for r in endo_clip_meta])),
        "endo_post_fixed50_border_frac_max": float(np.max([r["post_fixed50_border_frac"] for r in endo_clip_meta])),
        "endo_inscribed_area_frac_median": float(np.median([r["inscribed_area_frac"] for r in endo_clip_meta])),
        "ucf_border_mask_frac_median": float(np.median([r["border_mask_frac"] for r in ucf_clip_meta])),
    }

    # Correlation between border_mask_frac and STALL score within Endoscopy
    rho_bm, p_bm = stats.spearmanr(
        [r["border_mask_frac"] for r in endo_clip_meta],
        endo_raw["uncropped_official"]["final"],
    )
    rho_br, p_br = stats.spearmanr(
        [r["bitrate_bpp"] for r in endo_clip_meta],
        endo_raw["uncropped_official"]["final"],
    )
    rho_lap, p_lap = stats.spearmanr(
        [r["laplacian_sharpness_interior"] for r in endo_clip_meta],
        endo_raw["uncropped_official"]["final"],
    )

    out_payload = {
        "experiment": "Phase 1A: Endoscopy Interior Center-Crop & Border-Mask Ablation",
        "elapsed_sec": float(time.time() - t_start),
        "parity": {
            "endo_sha256_matches": f"{sha_matches_endo}/{len(endo_manifest)}",
            "ucf_sha256_matches": f"{sha_matches_ucf}/{len(ucf_manifest)}",
            "endo_uncropped_max_abs_emb_diff": parity_endo_max,
            "ucf_uncropped_max_abs_emb_diff": parity_ucf_max,
        },
        "thresholds": thresholds,
        "border_mask_summary": border_stats,
        "within_endoscopy_correlations": {
            "border_mask_frac_vs_orig_final": {"rho": float(rho_bm), "p": float(p_bm)},
            "bitrate_bpp_vs_orig_final": {"rho": float(rho_br), "p": float(p_br)},
            "laplacian_sharpness_vs_orig_final": {"rho": float(rho_lap), "p": float(p_lap)},
        },
        "endoscopy_conditions": endo_results,
        "ucf101_control_conditions": ucf_results,
        "paired_wilcoxon_tests": paired_tests,
        "endoscopy_per_clip": endo_clip_meta,
        "ucf101_per_clip": ucf_clip_meta,
    }
    out_json = REPO / "reports/data/phase1_endoscopy_crop_ablation.json"
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 1A results -> {out_json} and figure -> {fig_path} ({time.time() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
