"""Phase 1 Experiment 1D: Low-RAM Streaming Pixel-Space Robustness & Realizability Stress Test.

Tests whether Section 5.2's white-box embedding-space tail fragility is realizable via
real pixel-space perturbations on a stratified 150-clip ComGenVid sample
(50 MSVD Real + 50 Sora + 50 VEO3, seed=42) downloaded from OmerXYZ/comgenvid:
  1. clean_orig     : Unperturbed source video (verifies exact parity vs comgenvid_2s_exact.npz).
  2. h264_crf18     : High-quality H.264 re-encoding (libx264 CRF 18, -fps_mode passthrough).
  3. h264_crf23     : Standard H.264 re-encoding (CRF 23, -fps_mode passthrough).
  4. h264_crf28     : Moderate web/messaging H.264 compression (CRF 28, -fps_mode passthrough).
  5. h264_crf35     : Heavy H.264 compression (CRF 35, -fps_mode passthrough).
  6. blur_sigma08   : Subtle Gaussian blur (sigma = 0.8 px).
  7. blur_sigma15   : Noticeable Gaussian blur (sigma = 1.5 px).
  8. downscale_05x  : 0.5x bicubic downscale + upsample.
  9. fps_reencode30 : Trimmed [t_start-0.5s, t_start+3.0s] 30 FPS re-encode -> 8 FPS re-sample.

Engineering safeguards:
  - Streams ONE condition at a time in 10-clip mini-batches, resizing decoded frames
    immediately to [3, 224, 224] float32 tensors so peak RAM stays < 500 MB.
  - Parallelizes ffmpeg transcoding (4 workers, timeout=180s) and uses -fps_mode passthrough.
  - Saves atomic per-condition .npz checkpoints (cache/embeddings/phase1_pixel_cond_<name>.npz)
    so interrupted runs resume cleanly from the last completed condition.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from stall import STALL, load_video_frames  # noqa: E402

CONDITIONS = [
    "clean_orig",
    "h264_crf18",
    "h264_crf23",
    "h264_crf28",
    "h264_crf35",
    "blur_sigma08",
    "blur_sigma15",
    "downscale_05x",
    "fps_reencode30",
]
MINI_BATCH_CLIPS = 10
FFMPEG_WORKERS = 4
FFMPEG_TIMEOUT = 180


def fetch_videos(rel_paths: list[str], out_dir: Path, max_workers: int = 6) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}

    def _dl(rp: str) -> tuple[str, Path]:
        p = Path(
            hf_hub_download(
                repo_id="OmerXYZ/comgenvid",
                repo_type="dataset",
                filename=rp,
                local_dir=str(out_dir),
            )
        )
        return rp, p

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_dl, rp) for rp in rel_paths]
        for i, fut in enumerate(as_completed(futs), 1):
            rp, p = fut.result()
            res[rp] = p
            if i % 50 == 0 or i == len(rel_paths):
                print(f"  Cached {i}/{len(rel_paths)} ComGenVid clips ({time.time() - t0:.1f}s)", flush=True)
    return res


def transcode_h264(src: Path, dst: Path, crf: int) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dst),
        ],
        check=True,
        timeout=FFMPEG_TIMEOUT,
    )


def transcode_fps30_trimmed(src: Path, dst: Path, t_trim_start: float, trim_dur: float = 3.5) -> None:
    # Fast coarse seek before -i + frame-accurate seek after -i to avoid decoding full 30s clips
    t_pre = max(0.0, t_trim_start - 1.5)
    t_post = max(0.0, t_trim_start - t_pre)
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if t_pre > 0.0:
        cmd += ["-ss", f"{t_pre:.4f}"]
    cmd += ["-i", str(src)]
    if t_post > 0.0:
        cmd += ["-ss", f"{t_post:.4f}"]
    cmd += [
        "-t",
        f"{trim_dur:.4f}",
        "-vf",
        "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(dst),
    ]
    subprocess.run(cmd, check=True, timeout=FFMPEG_TIMEOUT)


def apply_frame_op_single(fr: np.ndarray, op: str) -> np.ndarray:
    if op == "blur_sigma08":
        return cv2.GaussianBlur(fr, (0, 0), sigmaX=0.8, sigmaY=0.8)
    if op == "blur_sigma15":
        return cv2.GaussianBlur(fr, (0, 0), sigmaX=1.5, sigmaY=1.5)
    if op == "downscale_05x":
        h, w = fr.shape[:2]
        small = cv2.resize(fr, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_CUBIC)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return fr


def frames_to_tensor_224(frames: np.ndarray, transform, op: str = "clean_orig") -> torch.Tensor:
    """Apply optional frame op and immediately transform to [16, 3, 224, 224] float32."""
    tensors = []
    for fr in frames:
        if op in ("blur_sigma08", "blur_sigma15", "downscale_05x"):
            fr = apply_frame_op_single(fr, op)
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        tensors.append(transform(Image.fromarray(rgb)))
    return torch.stack(tensors, dim=0)


def prepare_clip_tensor(
    clip_idx: int,
    cond_name: str,
    src_path: Path,
    meta: dict,
    transform,
    tmp_root: Path,
) -> tuple[int, torch.Tensor]:
    """Decode (and transcode if needed) a single clip and return its [16, 3, 224, 224] tensor."""
    fidxs = meta["2_sec_idxs"]
    if cond_name in ("clean_orig", "blur_sigma08", "blur_sigma15", "downscale_05x"):
        frs = load_video_frames(str(src_path), fidxs)
        assert len(frs) == 16, f"Expected 16 frames for {src_path.name}, got {len(frs)}"
        ten = frames_to_tensor_224(frs, transform, op=cond_name)
        del frs
        return clip_idx, ten

    if cond_name.startswith("h264_crf"):
        crf = int(cond_name.split("crf")[1])
        dst = tmp_root / f"c{clip_idx}_crf{crf}.mp4"
        try:
            transcode_h264(src_path, dst, crf)
            frs = load_video_frames(str(dst), fidxs)
            if len(frs) < 16:
                all_f = load_video_frames(str(dst))
                idx_clamped = [min(int(x), len(all_f) - 1) for x in fidxs]
                frs = all_f[idx_clamped]
                del all_f
            assert len(frs) == 16, f"Expected 16 frames after H.264 for {src_path.name}, got {len(frs)}"
            ten = frames_to_tensor_224(frs, transform, op="clean_orig")
            del frs
            return clip_idx, ten
        finally:
            dst.unlink(missing_ok=True)

    if cond_name == "fps_reencode30":
        orig_fps = float(meta["fps"])
        dur = float(meta.get("duration_seconds") or 0.0)
        t_start_sec = float(fidxs[0]) / max(orig_fps, 1.0)
        t_trim_start = max(0.0, t_start_sec - 0.5)
        if dur > 0.0 and t_trim_start > max(0.0, dur - 2.5):
            t_trim_start = max(0.0, dur - 2.5)
        dst30 = tmp_root / f"c{clip_idx}_fps30.mp4"
        try:
            transcode_fps30_trimmed(src_path, dst30, t_trim_start, trim_dur=3.5)
            all30 = load_video_frames(str(dst30))
            assert len(all30) > 0, f"Empty 30fps decode for {src_path.name}"
            t_offset = max(0.0, t_start_sec - t_trim_start)
            start30 = int(round(t_offset * 30.0))
            idxs30 = [min(len(all30) - 1, start30 + int(round((30.0 / 8.0) * j))) for j in range(16)]
            frs = all30[idxs30]
            del all30
            ten = frames_to_tensor_224(frs, transform, op="clean_orig")
            del frs
            return clip_idx, ten
        finally:
            dst30.unlink(missing_ok=True)

    raise ValueError(f"Unknown condition: {cond_name}")


def run_condition_streaming(
    cond_name: str,
    detector: STALL,
    sel_files: list[str],
    vp_map: dict[str, Path],
    meta_map: dict[str, dict],
    sample_indices: np.ndarray,
    sel_models: np.ndarray,
    ckpt_dir: Path,
    gpu_batch_frames: int = 32,
) -> np.ndarray:
    """Compute (or resume from checkpoint) [N, 16, 1024] float32 embeddings for one condition."""
    ckpt_path = ckpt_dir / f"phase1_pixel_cond_{cond_name}.npz"
    n_clips = len(sel_files)
    if ckpt_path.exists():
        try:
            ck = np.load(ckpt_path, allow_pickle=False)
            if (
                ck["embeddings"].shape == (n_clips, 16, 1024)
                and np.array_equal(ck["sample_indices"], sample_indices)
            ):
                print(f"  [RESUME] Loaded cached checkpoint -> {ckpt_path.name}", flush=True)
                return ck["embeddings"].astype(np.float32)
        except Exception as e:
            print(f"  [WARN] Corrupt checkpoint {ckpt_path.name} ({e}); recomputing...", flush=True)

    t0 = time.time()
    device = next(detector.model.parameters()).device
    out_embs = np.empty((n_clips, 16, 1024), dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_root = Path(tmpd)
        for start in range(0, n_clips, MINI_BATCH_CLIPS):
            end = min(n_clips, start + MINI_BATCH_CLIPS)
            batch_indices = list(range(start, end))
            tensors_by_idx: dict[int, torch.Tensor] = {}

            with ThreadPoolExecutor(max_workers=FFMPEG_WORKERS) as ex:
                futs = [
                    ex.submit(
                        prepare_clip_tensor,
                        ci,
                        cond_name,
                        vp_map[sel_files[ci]],
                        meta_map[sel_files[ci]],
                        detector.transform,
                        tmp_root,
                    )
                    for ci in batch_indices
                ]
                for fut in as_completed(futs):
                    ci, ten = fut.result()
                    tensors_by_idx[ci] = ten

            # Stack mini-batch [B, 16, 3, 224, 224] -> [B*16, 3, 224, 224] (~96 MB for B=10)
            flat_t = torch.cat([tensors_by_idx[ci] for ci in batch_indices], dim=0)
            del tensors_by_idx

            mb_embs = []
            with torch.no_grad():
                for f0 in range(0, len(flat_t), gpu_batch_frames):
                    x = flat_t[f0 : f0 + gpu_batch_frames].to(device=device, dtype=torch.float32)
                    mb_embs.append(detector.model(x).cpu().numpy().astype(np.float32))
                    del x
            out_embs[start:end] = np.concatenate(mb_embs, axis=0).reshape(end - start, 16, 1024)
            del flat_t, mb_embs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if end % 50 == 0 or end == n_clips:
                print(f"  [{cond_name:<15s}] {end:3d}/{n_clips} clips embedded ({time.time() - t0:.1f}s)", flush=True)

    # Atomic checkpoint save
    tmp_ckpt = ckpt_dir / f"phase1_pixel_cond_{cond_name}.tmp.npz"
    np.savez(
        tmp_ckpt,
        condition=np.array(cond_name),
        sample_indices=sample_indices,
        models=sel_models,
        embeddings=out_embs,
    )
    os.replace(tmp_ckpt, ckpt_path)
    print(f"  [SAVED] Checkpoint -> {ckpt_path.name} ({time.time() - t0:.1f}s)", flush=True)
    return out_embs


def tail_energy_mean(embs: np.ndarray, params: dict) -> float:
    W_s = params["W_spat"].astype(np.float32)
    mu_s = params["mu_spat"].astype(np.float32)
    ord_s = np.argsort(np.sum(W_s.astype(np.float64) ** 2, axis=0))
    ys = np.matmul(embs - mu_s, W_s)
    ys2 = ys ** 2
    s_ll = -0.5 * (1024 * np.log(2.0 * np.pi) + ys2.sum(axis=-1))
    best_idx = np.argmax(s_ll, axis=1)
    best_ys2 = ys2[np.arange(len(embs)), best_idx][:, ord_s]
    return float(np.mean(best_ys2[:, 768:]))


def mean_cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1, 1024).astype(np.float64)
    bf = b.reshape(-1, 1024).astype(np.float64)
    num = np.sum(af * bf, axis=1)
    den = np.maximum(np.linalg.norm(af, axis=1) * np.linalg.norm(bf, axis=1), 1e-12)
    return float(np.mean(num / den))


def main() -> None:
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Refactored Phase 1D Pixel-Space Stress Test (9 conditions, streaming) on device={device}", flush=True)

    params = dict(np.load(REPO / "precomputed/stall_params_vatex_dino_v3.npz"))
    det = STALL(device, params, load_dino=True)

    # Load full ComGenVid metadata & exact embeddings for global thresholds + stratified sample
    cgv = np.load(REPO / "cache/embeddings/comgenvid/comgenvid_2s_exact.npz", allow_pickle=False)
    cgv_embs = cgv["embeddings"].astype(np.float32)
    cgv_models = cgv["source_model"]
    cgv_files = cgv["file_name"]

    full_msvd_sc = det._scores_from_embs(cgv_embs[cgv_models == "MSVD"])["final_score"]
    tau10_global = float(np.quantile(full_msvd_sc, 0.10))
    tau05_global = float(np.quantile(full_msvd_sc, 0.05))
    tau_youden = 0.0903

    meta_map = {}
    with (REPO / "cache/embeddings/comgenvid/metadata.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            meta_map[str(rec["file_name"])] = rec

    rng = np.random.RandomState(42)
    sample_indices = []
    for mname, n_pick in [("MSVD", 50), ("Sora", 50), ("VEO3", 50)]:
        cand = np.where(cgv_models == mname)[0]
        picked = np.sort(rng.choice(cand, size=n_pick, replace=False))
        sample_indices.extend(picked.tolist())
    sample_indices = np.array(sample_indices, dtype=int)

    sel_files = [str(cgv_files[i]) for i in sample_indices]
    sel_models = cgv_models[sample_indices]
    sel_ref_embs = cgv_embs[sample_indices].copy()
    del cgv, cgv_embs
    gc.collect()

    is_real = sel_models == "MSVD"
    is_ai = ~is_real
    is_sora = sel_models == "Sora"
    is_veo3 = sel_models == "VEO3"

    print("Step 1/2: Verifying 150 cached ComGenVid clips...", flush=True)
    raw_dir = REPO / "cache/raw_phase1/comgenvid_pixel_stress"
    vp_map = fetch_videos(sel_files, raw_dir, max_workers=6)

    print("Step 2/2: Streaming 9 pixel-space conditions with per-condition checkpoints...", flush=True)
    ckpt_dir = REPO / "cache/embeddings"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cond_embs: dict[str, np.ndarray] = {}
    for cname in CONDITIONS:
        cond_embs[cname] = run_condition_streaming(
            cname,
            det,
            sel_files,
            vp_map,
            meta_map,
            sample_indices,
            sel_models,
            ckpt_dir,
            gpu_batch_frames=32,
        )

    parity_max_diff = float(np.max(np.abs(cond_embs["clean_orig"] - sel_ref_embs)))
    print(f"\nClean unperturbed parity max abs emb diff vs comgenvid_2s_exact.npz: {parity_max_diff:.3e}", flush=True)

    np.savez(
        ckpt_dir / "phase1_pixel_stress_embs.npz",
        sample_indices=sample_indices,
        models=sel_models,
        **{f"embs_{k}": v for k, v in cond_embs.items()},
    )

    clean_sc = det._scores_from_embs(cond_embs["clean_orig"])
    clean_real_fin = clean_sc["final_score"][is_real]
    clean_real_sp = clean_sc["spat_percentile"][is_real]
    clean_real_tp = clean_sc["temp_percentile"][is_real]

    results = {}
    print("\n=== PHASE 1D PIXEL-SPACE ROBUSTNESS SUMMARY (50 MSVD Real vs 50 Sora + 50 VEO3) ===")
    for cname in CONDITIONS:
        emb = cond_embs[cname]
        sc = det._scores_from_embs(emb)
        rf, rs, rt = sc["final_score"][is_real], sc["spat_percentile"][is_real], sc["temp_percentile"][is_real]
        af, asp, atp = sc["final_score"][is_ai], sc["spat_percentile"][is_ai], sc["temp_percentile"][is_ai]

        sym_auc = float(roc_auc_score(np.r_[np.ones(len(rf)), np.zeros(len(af))], np.r_[rf, af]))
        sym_s_auc = float(roc_auc_score(np.r_[np.ones(len(rs)), np.zeros(len(asp))], np.r_[rs, asp]))
        sym_t_auc = float(roc_auc_score(np.r_[np.ones(len(rt)), np.zeros(len(atp))], np.r_[rt, atp]))

        asym_auc = float(roc_auc_score(np.r_[np.ones(len(clean_real_fin)), np.zeros(len(af))], np.r_[clean_real_fin, af]))
        asym_s_auc = float(roc_auc_score(np.r_[np.ones(len(clean_real_sp)), np.zeros(len(asp))], np.r_[clean_real_sp, asp]))
        asym_t_auc = float(roc_auc_score(np.r_[np.ones(len(clean_real_tp)), np.zeros(len(atp))], np.r_[clean_real_tp, atp]))

        rec = {
            "cosine_sim_real_vs_clean": mean_cosine_sim(cond_embs["clean_orig"][is_real], emb[is_real]),
            "cosine_sim_ai_vs_clean": mean_cosine_sim(cond_embs["clean_orig"][is_ai], emb[is_ai]),
            "pc769_real": tail_energy_mean(emb[is_real], params),
            "pc769_ai": tail_energy_mean(emb[is_ai], params),
            "real_median_score": float(np.median(rf)),
            "ai_median_score": float(np.median(af)),
            "real_fpr_at_global_00903_pct": float(100.0 * np.mean(rf < tau_youden)),
            "real_fpr_at_global_10pct_pct": float(100.0 * np.mean(rf < tau10_global)),
            "ai_fnr_at_global_00903_pct": float(100.0 * np.mean(af >= tau_youden)),
            "ai_fnr_at_global_10pct_pct": float(100.0 * np.mean(af >= tau10_global)),
            "ai_fnr_at_global_5pct_pct": float(100.0 * np.mean(af >= tau05_global)),
            "ai_sora_fnr_at_global_10pct_pct": float(100.0 * np.mean(sc["final_score"][is_sora] >= tau10_global)),
            "ai_veo3_fnr_at_global_10pct_pct": float(100.0 * np.mean(sc["final_score"][is_veo3] >= tau10_global)),
            "symmetric_auc_total": sym_auc,
            "symmetric_auc_spatial": sym_s_auc,
            "symmetric_auc_temporal": sym_t_auc,
            "asymmetric_ai_only_auc_total": asym_auc,
            "asymmetric_ai_only_auc_spatial": asym_s_auc,
            "asymmetric_ai_only_auc_temporal": asym_t_auc,
        }
        results[cname] = rec
        print(
            f"  {cname:<15s} | cos(AI)={rec['cosine_sim_ai_vs_clean']:.4f} PC769(R/AI)={rec['pc769_real']:.2f}/{rec['pc769_ai']:.2f} | "
            f"RealFPR@10%={rec['real_fpr_at_global_10pct_pct']:4.1f}% (<0.090={rec['real_fpr_at_global_00903_pct']:4.1f}%) | "
            f"AIFNR@10%={rec['ai_fnr_at_global_10pct_pct']:4.1f}% (>=0.090={rec['ai_fnr_at_global_00903_pct']:4.1f}%) | "
            f"SymAUC={sym_auc:.4f} | AsymAIOnlyAUC={asym_auc:.4f}",
            flush=True,
        )

    payload = {
        "experiment": "Phase 1D: Pixel-Space Robustness & Realizability Stress Test (ComGenVid Stratified N=150, 9 Conditions)",
        "elapsed_sec": float(time.time() - t0),
        "sample_counts": {"MSVD": 50, "Sora": 50, "VEO3": 50, "seed": 42},
        "global_thresholds_msvd1698": {"youden": tau_youden, "fpr10": tau10_global, "fpr05": tau05_global},
        "clean_parity_max_abs_emb_diff": parity_max_diff,
        "conditions": results,
    }
    out_json = REPO / "reports/data/phase1_pixel_robustness.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 1D results -> {out_json} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
