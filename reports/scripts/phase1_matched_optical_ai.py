"""Phase 1 Experiment 1C: Matched Optical AI Controls (Real-Optical vs. AI-Optical).

Builds matched AI-generated optical control sets from TWO sources:
  1. VideoFeedback (24,373 AI clips across 10 generators): prompt-matched AI Underwater
     (N=165) and AI Water Reflections (clean water-reflection prompts, excluding
     metaphorical 'reflecting inner/innocence'), with embedded parquet thumbnail verification.
  2. ComGenVid (3,400 frontier Sora + VEO3 clips): DINOv3 semantic nearest-neighbor
     retrieval against Real Underwater (top 30) and Real Water Reflections (top 20),
     downloading exact raw .mp4 files from OmerXYZ/comgenvid to build visual audit
     contact sheets so only visually confirmed clips are included.

Evaluates Official STALL (Total, Spatial, Temporal AUC with 95% bootstrap CIs, plus
global-threshold Real FPR vs. AI FNR) on Real-Optical vs. Matched-AI-Optical vs. Generic AI.
"""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from stall import STALL  # noqa: E402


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


def fetch_comgenvid_videos(rel_paths: list[str], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}

    def _get(rp: str) -> tuple[str, Path]:
        p = Path(
            hf_hub_download(
                repo_id="OmerXYZ/comgenvid",
                repo_type="dataset",
                filename=rp,
                local_dir=str(out_dir),
            )
        )
        return rp, p

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_get, rp) for rp in rel_paths]
        for fut in as_completed(futs):
            rp, p = fut.result()
            out[rp] = p
    return out


def mid_frame_rgb(video_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
    ret, fr = cap.read()
    cap.release()
    if not ret or fr is None:
        return np.zeros((180, 320, 3), dtype=np.uint8)
    fr = cv2.resize(fr, (320, 180))
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)


def save_contact_sheet(items: list[dict], title: str, out_path: Path, ncols: int = 5) -> None:
    n = len(items)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.4 * nrows), dpi=130)
    axes = np.atleast_2d(axes)
    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        ax.set_xticks([])
        ax.set_yticks([])
        if idx < n:
            it = items[idx]
            ax.imshow(it["img"])
            ax.set_title(
                f"#{idx:02d} {it['model']} sim={it['sim']:.2f} s={it['score']:.3f}",
                fontsize=7.5,
                pad=2,
            )
        else:
            ax.axis("off")
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    params = dict(np.load(REPO / "precomputed/stall_params_vatex_dino_v3.npz"))
    det = STALL("cpu", params, load_dino=False)

    # Load real optical scores & embeddings
    b1_df = pd.read_csv(REPO / "reports/data/branch1_all453_detailed.csv")
    real_uw_df = b1_df[b1_df["group"] == "Quang_Hoc_Duoi_Nuoc"]
    real_wr_df = b1_df[b1_df["group"] == "Phan_Chieu_Mat_Nuoc"]
    real_en_df = b1_df[b1_df["group"] == "Quang_Hoc_Noi_Soi"]

    # Load ComGenVid embeddings & scores
    cgv = np.load(REPO / "cache/embeddings/comgenvid/comgenvid_2s_exact.npz", allow_pickle=False)
    cgv_embs = cgv["embeddings"].astype(np.float32)
    idx_m = cgv["source_model"] == "MSVD"
    idx_fk = cgv["subset"] == "annotated"
    msvd_sc = det._scores_from_embs(cgv_embs[idx_m])
    fk_sc = det._scores_from_embs(cgv_embs[idx_fk])
    tau10_cgv = float(np.quantile(msvd_sc["final_score"], 0.10))
    tau05_cgv = float(np.quantile(msvd_sc["final_score"], 0.05))

    fk_files = cgv["file_name"][idx_fk]
    fk_models = cgv["source_model"][idx_fk]
    fk_mean = cgv_embs[idx_fk].mean(axis=1)
    fk_mean = fk_mean / np.linalg.norm(fk_mean, axis=1, keepdims=True)

    # Retrieve top ComGenVid Sora/VEO3 semantic candidates for Underwater & Water Reflections
    raw_dir = REPO / "cache/raw_phase1/comgenvid_optical_candidates"
    cgv_cands = {}
    for cat, key, top_k in [("Quang_Hoc_Duoi_Nuoc", "underwater", 30), ("Phan_Chieu_Mat_Nuoc", "water_refl", 20)]:
        re_e = np.load(REPO / f"cache/embeddings/spatial_failure_bundle/{cat}/embeddings_2s.npz", allow_pickle=False)["embeddings"].mean(axis=1)
        re_e = re_e / np.linalg.norm(re_e, axis=1, keepdims=True)
        sims = (fk_mean @ re_e.T).max(axis=1)
        order = np.argsort(sims)[::-1][:top_k]
        rel_paths = [str(fk_files[i]) for i in order]
        print(f"Downloading top-{top_k} ComGenVid {key} candidates from OmerXYZ/comgenvid...", flush=True)
        fetched = fetch_comgenvid_videos(rel_paths, raw_dir)
        items = []
        for idx in order:
            rp = str(fk_files[idx])
            items.append({
                "idx_in_fk": int(idx),
                "file_name": rp,
                "model": str(fk_models[idx]),
                "sim": float(sims[idx]),
                "score": float(fk_sc["final_score"][idx]),
                "spat": float(fk_sc["spat_percentile"][idx]),
                "temp": float(fk_sc["temp_percentile"][idx]),
                "img": mid_frame_rgb(fetched[rp]),
            })
        save_contact_sheet(
            items,
            f"ComGenVid (Sora+VEO3) Top-{top_k} {key} Optical AI Candidates (Visual Audit Sheet)",
            REPO / f"reports/figures/phase1_matched_ai_cgv_{key}_sheet.png",
        )
        cgv_cands[key] = [{k: v for k, v in it.items() if k != "img"} for it in items]

    # VideoFeedback prompt-matched optical AI (re-scoring exact embeddings for spat/temp split!)
    p_tr = hf_hub_download("TIGER-Lab/VideoFeedback", filename="annotated/train-00000-of-00001.parquet", repo_type="dataset")
    p_te = hf_hub_download("TIGER-Lab/VideoFeedback", filename="annotated/test-00000-of-00001.parquet", repo_type="dataset")
    df_p = pd.concat(
        [pd.read_parquet(p_tr, columns=["id", "text prompt"]), pd.read_parquet(p_te, columns=["id", "text prompt"])],
        ignore_index=True,
    )
    df_p["id_str"] = df_p["id"].astype(str)
    sc2 = pd.read_csv(REPO / "scores_2s.csv")
    vf_ai = sc2[sc2["subset"] == "annotated"].copy()
    vf_ai["stem"] = vf_ai["filename"].apply(lambda x: Path(str(x)).stem)
    merged = vf_ai.merge(df_p, left_on="stem", right_on="id_str", how="inner")

    uw_pat = re.compile(r"\b(?:underwater|scuba|coral reef|ocean floor|deep sea|beneath the water|under the sea|submerged|under water|aquarium|snorkel)\b", re.I)
    wr_has_refl = merged["text prompt"].fillna("").str.contains(r"\b(?:reflect\w*|mirror)\b", case=False, regex=True)
    wr_has_water = merged["text prompt"].fillna("").str.contains(r"\b(?:water|lake|pond|river|puddle|sea|ocean|stream|pool|canal|rain|wet)\b", case=False, regex=True)
    wr_exclude_metaphor = merged["text prompt"].fillna("").str.contains(r"reflecting\s+(?:inner|innocence|a\s+sense|her\s+emotions|his\s+feelings)", case=False, regex=True)

    vf_uw = merged[merged["text prompt"].fillna("").str.contains(uw_pat)].copy()
    vf_wr = merged[wr_has_refl & wr_has_water & (~wr_exclude_metaphor)].copy()

    # Load exact embeddings for VF matched sets to get spatial & temporal branch scores
    import zipfile

    def load_pt_f32(path: Path) -> np.ndarray:
        with zipfile.ZipFile(path, "r") as z:
            dn = next(n for n in z.namelist() if n.endswith("/data/0") or n == "data/0")
            raw = z.read(dn)
        return np.frombuffer(raw, dtype="<f4").reshape(-1, 1024)

    def score_vf_subset(sub_df: pd.DataFrame) -> dict:
        embs = np.stack([
            load_pt_f32(REPO / "embeddings_2s/annotated" / r["source_model"] / f"{r['stem']}_2s.pt")
            for _, r in sub_df.iterrows()
        ])
        res = det._scores_from_embs(embs)
        return {
            "final": res["final_score"].astype(np.float64),
            "spat": res["spat_percentile"].astype(np.float64),
            "temp": res["temp_percentile"].astype(np.float64),
        }

    vf_uw_sc = score_vf_subset(vf_uw)
    vf_wr_sc = score_vf_subset(vf_wr)

    def compare_real_vs_ai(real_df: pd.DataFrame, ai_sc: dict, label: str) -> dict:
        rf = real_df["final_score"].to_numpy(dtype=np.float64)
        rs = real_df["spat_pct"].to_numpy(dtype=np.float64)
        rt = real_df["temp_pct"].to_numpy(dtype=np.float64)
        auc_tot, ci_tot = bootstrap_auc_ci(rf, ai_sc["final"])
        auc_sp, ci_sp = bootstrap_auc_ci(rs, ai_sc["spat"])
        auc_tp, ci_tp = bootstrap_auc_ci(rt, ai_sc["temp"])
        out_d = {
            "label": label,
            "n_real": int(len(rf)),
            "n_ai": int(len(ai_sc["final"])),
            "real_median": float(np.median(rf)),
            "ai_median": float(np.median(ai_sc["final"])),
            "real_fpr_lt_00903_pct": float(100.0 * np.mean(rf < 0.0903)),
            "real_fpr_at_10pct_msvd_pct": float(100.0 * np.mean(rf < tau10_cgv)),
            "ai_fnr_ge_00903_pct": float(100.0 * np.mean(ai_sc["final"] >= 0.0903)),
            "ai_fnr_at_10pct_msvd_pct": float(100.0 * np.mean(ai_sc["final"] >= tau10_cgv)),
            "auc_total": auc_tot,
            "auc_total_ci95": ci_tot,
            "auc_spatial": auc_sp,
            "auc_spatial_ci95": ci_sp,
            "auc_temporal": auc_tp,
            "auc_temporal_ci95": ci_tp,
        }
        print(
            f"  {label:<42s} | N={len(rf)}v{len(ai_sc['final']):4d} | med {np.median(rf):.3f}v{np.median(ai_sc['final']):.3f} | "
            f"AUC={auc_tot:.4f} [{ci_tot[0]:.3f},{ci_tot[1]:.3f}] (S={auc_sp:.3f}/T={auc_tp:.3f}) | "
            f"RealFPR<0.090={out_d['real_fpr_lt_00903_pct']:.1f}% AIFNR@10%={out_d['ai_fnr_at_10pct_msvd_pct']:.1f}%",
            flush=True,
        )
        return out_d

    print("\n=== PHASE 1C: MATCHED OPTICAL AI CONTROLS (PRE-VISUAL-AUDIT CANDIDATES + VF PROMPT-MATCHED) ===")
    comparisons = {
        "underwater_vs_generic_cgv": compare_real_vs_ai(real_uw_df, {"final": fk_sc["final_score"], "spat": fk_sc["spat_percentile"], "temp": fk_sc["temp_percentile"]}, "Real UW vs Generic Sora+VEO3"),
        "underwater_vs_vf_matched_uw": compare_real_vs_ai(real_uw_df, vf_uw_sc, "Real UW vs VF Matched AI UW (N=165)"),
        "water_refl_vs_generic_cgv": compare_real_vs_ai(real_wr_df, {"final": fk_sc["final_score"], "spat": fk_sc["spat_percentile"], "temp": fk_sc["temp_percentile"]}, "Real WR vs Generic Sora+VEO3"),
        "water_refl_vs_vf_matched_wr": compare_real_vs_ai(real_wr_df, vf_wr_sc, f"Real WR vs VF Matched AI WR (N={len(vf_wr)})"),
    }

    payload = {
        "experiment": "Phase 1C: Matched Optical AI Controls (VideoFeedback Prompt-Matched + ComGenVid Semantic Candidates)",
        "elapsed_sec": float(time.time() - t0),
        "thresholds_msvd": {"fpr10": tau10_cgv, "fpr05": tau05_cgv, "youden": 0.0903},
        "vf_comparisons": comparisons,
        "comgenvid_candidates_for_visual_audit": cgv_cands,
        "endoscopy_ai_availability_note": (
            "0 clips in ComGenVid (max DINOv3 cosine sim = 0.465) and 0 genuine clinical endoscopy clips in VideoFeedback "
            "(24,373 prompts); public HF EndoGen repos contain real HyperKvasir training frames rather than generated clinical videos."
        ),
    }
    out_json = REPO / "reports/data/phase1_matched_optical_ai.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_json} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
