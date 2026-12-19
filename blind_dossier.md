# Blind Technical Dossier

### 1. Core Idea, Formal Hypotheses & Scope

The manuscript audits the training-free AI video detector STALL (DINOv3 ViT-L/16 frame embeddings whitened on 33,976 VATEX real videos; spatial max-frame and temporal min-transition percentiles averaged as `0.5*(S_pct + T_pct)`) and evaluates zero-AI-label modifications.

**Formal Hypotheses & Claims:**
1. **Branch 1 (Real-to-AI false alarms):** Single-domain VATEX whitening amplifies the bottom 256 spatial PCA components (`3.13%` raw variance, `498.8x` effective weight), causing non-everyday real optics (Underwater, Water Reflections, Clinical Endoscopy) to suffer high false-positive rates (FPR) independent of resolution, luma, bitrate, codec, sharpness, single-step glitches, or endoscopic circular framing.
2. **Branch 2 (AI-to-Real misses):** At 5%–10% real FPR, AI clips evade STALL at 45%–65% FNR across ComGenVid, VideoFeedback, and GenVideo; arithmetic averaging permits motion-masked evasion while stricter AND rules worsen low-FPR FNR; white-box tail damping degrades AUC in embedding space but passive pixel perturbations do not replicate that drop.
3. **Modifications tested:** (a) continuous frozen-frame guard (`w_act`), (b) negative ablations (spectral shrinkage, 4D kinematic `STALL+K`), (c) pure-VATEX winsorized probit fusion (`STALL-Probit`), and (d) cosine-gated mean-shift-only optical banks (`Optical-MoG`).

**Domain Constraints:** Frozen DINOv3 ViT-L/16, zero AI training labels, real-only thresholds, precomputed VATEX whitening parameters without raw VATEX frame embeddings.

### 2. Repo Index & Execution Skeleton

### Directory Map
- `src/stall.py` (410 L): DINOv3 ViT-L/16 extraction, whitening log-likelihood, percentile scoring (`STALL`).
- `src/whitening_transform.py` (137 L): `float64` symmetrized covariance eigendecomposition + `1e-5` ridge whitening.
- `src/create_params.py` (256 L): Fits VATEX whitening parameters and calibration matrices (`stall_params_vatex_dino_v3.npz`).
- `src/eval.py` (377 L), `src/metrics.py` (353 L), `src/dataset_utils.py` (428 L), `src/video_index.py` (339 L), `src/organize_videofeedback.py` (121 L): Dataset indexing, evaluation runner, ROC/FNR metric aggregation.
- `reports/scripts/analyze_branch1_stats.py` (581 L): Branch 1 optical statistics, 6-band PCA, rank-OLS, Mann-Whitney U, Wilson CIs.
- `reports/scripts/analyze_branch2_stats.py` (944 L): Branch 2 evasion archetypes, fusion rules, VATEX pooling recalibration, white-box tail damping.
- `reports/scripts/evaluate_stall_plus_k.py` (983 L): Phase 1 benchmark for `FrozenPatch`, `ShrinkLog`/`ShrinkPct`, One/Two-Sided `STALL+K`, reverse-blind swap, static/tripod tests.
- `reports/scripts/phase1_endoscopy_crop_ablation.py` (657 L): Phase 1A interior center-crop ablation on EndoSCOP-V (122) & UCF101 (119).
- `reports/scripts/phase1_full_ols_covariates.py` (354 L): Phase 1B bitrate, codec, Laplacian sharpness, border-mask OLS controls (N=451/377).
- `reports/scripts/phase1_matched_optical_ai.py` (273 L): Phase 1C matched optical AI retrieval and scoring (VideoFeedback + audited ComGenVid).
- `reports/scripts/phase1_pixel_robustness.py` (483 L): Phase 1D 9-condition pixel-space perturbation suite (H.264 CRF 18–35, blur, 0.5x scale, 30 FPS).
- `reports/scripts/colab_phase1e_genvideo.py` (573 L): Phase 1E 10-generator GenVideo + MSR-VTT (N=9,517) runner with `dt_scale` and blind fits.
- `reports/scripts/phase2_prototype_screening.py` (697 L), `phase2_deep_diagnostics.py` (706 L): Phase 2 screening (M1–M5, 2A–2C).
- `reports/scripts/phase2_probit_and_mog_eval.py` (601 L), `phase2_final_ablation_and_tests.py` (450 L): Phase 2 `STALL-Probit` & `Optical-MoG` ablations, Global Pooling baseline, forced-gate/LODO stress tests, 100 randomized trials.
- `reports/scripts/colab_phase2_genvideo_probit.py` (173 L): Holdout script for `STALL-Probit` on saved GenVideo `.npz` checkpoints (not yet executed).
- `reports/scripts/generate_all_figures.py` (1,020 L), `plot_phase1_summary.py` (122 L): Plot generation.
- `STALL_Findings_Report.md`, `B1_Report.md`, `B2_Report.md`: Unified manuscript and Branch 1 / Branch 2 appendices.

### Pipeline Call Flow
```text
MP4 Video [T_raw, H, W, 3 uint8]
  -> load_video_frames(frame_indices @ 8 FPS: 16 frames for 2s / 8 for 1s)
  -> DINOv3 ViT-L/16 (float32, 224x224, ImageNet norm) -> embs [N, T, 1024 float32]
  -> Core Engine:
       (Base)   STALL._scores_from_embs: (embs - mu_s) @ W_s [N,T,1024], (u - mu_t) @ W_t [N,T-1,1023]
                -> max_t spat_ll, min_t temp_ll -> VATEX percentile [0,1] -> 0.5*(s_pct + t_pct)
       (Ph 1)   STALLPlusKBenchmark: w_act guard + 5-fold OOF dt-normalized 4D kinematic Gaussian K_pct
       (Ph 2A)  probit_fuse: (1 - w_act)*z_s + w_act*((1-w_t)*z_s + w_t*z_t), z = Phi^-1(clip(p, eps, 1-eps))
       (Ph 2B)  apply_mog: raw DINOv3 unit-mean cosine gate (theta = q_everyday) -> local mean-shift (mu_loc_s, mu_loc_t)
  -> Metric Eval: ROC AUC, real-only quantile FNR@10%/5%, matched-FPR, paired bootstrap delta-AUC (B=1000..2000)
```

### Non-Core Module Signatures
- `load_dinov3_model(device: str, repo_dir: str|None, weights: str|None) -> (nn.Module, Compose)`: Loads frozen ViT-L/16 in eval mode.
- `load_video_frames(video_path: str, frame_indices: list[int]|None) -> ndarray[T,H,W,3]`: OpenCV BGR frame reader.
- `create_params.py::main() -> None`: Fits `WhiteningTransform` on real reference embeddings and writes `W_spat, mu_spat, W_temp, mu_temp, calib_ll_spat, calib_ll_temp` `.npz`.
- `metrics.py::predictor_scalar2metrics(predictor_scalar, labels, threshold=None) -> dict`: Computes ROC AUC, AP, accuracy, FPR/FNR.
- `phase1_endoscopy_crop_ablation.py`: Computes Euclidean distance-transform inscribed square (`0.95*R/sqrt(2)`), fixed 50% crop, and SHA-256 parity checks.
- `phase1_full_ols_covariates.py`: Computes `ffprobe`/`yt-dlp` bitrate & codec, 16-frame Laplacian variance, boundary dark mask (`gray < 15`), and rank-transformed nested OLS with Liang-Zeger CR1 cluster-adjusted F-tests.
- `phase1_pixel_robustness.py`: Streams 9 `ffmpeg`/OpenCV transforms (`-fps_mode passthrough`) into 10-clip DINOv3 mini-batches with per-condition `.npz` checkpoints.

### 3. Core Algorithm Implementation (Verbatim Excerpts ONLY)

#### `src/whitening_transform.py:28-98`
```python
  28:     def fit(self, X):
  29:         if self.fitted:
  30:             raise ValueError("Instance is already fitted.")
  31:         if not isinstance(X, torch.Tensor):
  32:             raise TypeError("`X` must be a torch.Tensor")
  33: 
  34:         N, D = X.shape
  35:         orig_dtype = X.dtype
  36:         X64 = X.to(torch.float64)
  37:         mean64 = X64.mean(dim=0)
  38:         X_c = X64 - mean64
  39: 
  40:         if N > 1:
  41:             cov = (X_c.T @ X_c) / (N - 1)
  42:         else:
  43:             cov = torch.zeros((D, D), dtype=torch.float64, device=X.device)
  44:         cov = 0.5 * (cov + cov.T)
  45: 
  46:         eigenvalues_complex, eigenvectors_complex = torch.linalg.eigh(cov)
  47: 
  48:         eigenvalues = eigenvalues_complex.real
  49:         eigenvectors = eigenvectors_complex.real
  50:         idx = torch.argsort(eigenvalues, descending=True)
  51:         eigenvalues = eigenvalues[idx]
  52:         eigenvectors = eigenvectors[:, idx]
  53: 
  54:         max_rank = max(min(N - 1, D), 0)
  55:         self.truncated_ = max_rank < D
  56:         eigenvalues = eigenvalues[:max_rank]
  57:         eigenvectors = eigenvectors[:, :max_rank]
  58: 
  59:         if self.n_components is not None:
  60:             r = min(self.n_components, max_rank)
  61:             eigenvalues = eigenvalues[:r]
  62:             eigenvectors = eigenvectors[:, :r]
  63:         else:
  64:             r = max_rank
  65: 
  66:         # Filter out invalid / numerical-noise eigenvalues using relative tolerance
  67:         if eigenvalues.numel() == 0 or eigenvalues[0] <= 0:
  68:             raise ValueError("All eigenvalues are too small or non-positive.")
  69: 
  70:         valid_mask = eigenvalues > (1e-6 * eigenvalues[0])
  71:         if not torch.any(valid_mask):
  72:             raise ValueError("All eigenvalues are too small or non-positive.")
  73: 
  74:         # Keep only stable eigenvectors/values
  75:         eigenvalues = eigenvalues[valid_mask]
  76:         eigenvectors = eigenvectors[:, valid_mask]
  77:         self.used_components_ = int(eigenvalues.shape[0])
  78: 
  79:         diag_mat = torch.diag(1.0 / torch.sqrt(eigenvalues + 1e-5))
  80:         whitening_matrix = eigenvectors @ diag_mat
  81: 
  82:         self.mean_ = mean64.to(orig_dtype)
  83:         self.eigenvalues_ = eigenvalues.to(orig_dtype)
  84:         self.eigenvectors_ = eigenvectors.to(orig_dtype)
  85:         self.whitening_matrix_ = whitening_matrix.to(orig_dtype)
  86: 
  87:     def transform_numpy(self, X):
  88:         if not isinstance(X, torch.Tensor):
  89:             X = torch.tensor(X, dtype=torch.float32,device=self.mean_.device)
  90:         return self.transform(X).numpy()
  91: 
  92:     def transform(self, X):
  93:         if not self.fitted:
  94:             raise ValueError("Call fit first")
  95:         device = self.mean_.device
  96:         X = X.to(device)
  97:         X_centered = X - self.mean_
  98:         return X_centered @ self.whitening_matrix_
```

#### `src/stall.py:94-131`
```python
  94: def log_likelihood(array):
  95:     """Gaussian log-likelihood under N(0,I). Input shape: [N, T, D]. Returns [N, T]."""
  96:     D = array.shape[-1]
  97:     return -0.5 * (D * np.log(2.0 * np.pi) + (array ** 2).sum(axis=-1))
  98: 
  99: 
 100: def whitening_transform(emb, mu, W):
 101:     """Apply pre-fitted whitening: (emb - mu) @ W."""
 102:     return np.matmul(emb - mu, W)
 103: 
 104: 
 105: def raw_emb_to_log_likelihoods(raw_emb, mu, W, preprocess_fn=None):
 106:     if preprocess_fn is not None:
 107:         raw_emb = preprocess_fn(raw_emb)
 108:     return log_likelihood(whitening_transform(raw_emb, mu, W))
 109: 
 110: 
 111: def diff_vec(arr):
 112:     """Consecutive frame differences. [N, T, D] → [N, T-1, D]."""
 113:     return arr[:, 1:, :] - arr[:, :-1, :]
 114: 
 115: 
 116: def l2_normalize(arr):
 117:     arr = arr.astype(np.float32)
 118:     norm = np.linalg.norm(arr, axis=-1, keepdims=True)
 119:     norm = np.where(norm == 0, 1.0, norm)
 120:     return arr / norm
 121: 
 122: 
 123: def diff_normalized_embeddings(arr):
 124:     """L2-normalized consecutive frame embedding differences. [N,T,D] → [N,T-1,D]."""
 125:     return l2_normalize(diff_vec(arr))
 126: 
 127: 
 128: def get_percentile_score(inf_scores, sorted_calib_scores):
 129:     """Fraction of calibration scores <= each inference score. Both 1-D arrays."""
 130:     positions = np.searchsorted(sorted_calib_scores, inf_scores, side="right")
 131:     return positions / len(sorted_calib_scores)
```

#### `src/stall.py:270-315`
```python
 270:     def spatial_log_likelihood(self, embs):
 271:         """Spatial LL: whitened raw embeddings → N(0,I). Shape [N, T]."""
 272:         return raw_emb_to_log_likelihoods(embs, mu=self.mu_spat, W=self.w_spat)
 273: 
 274:     def temporal_log_likelihood(self, embs):
 275:         """Temporal LL: whitened L2-normalized frame diffs → N(0,I). Shape [N, T-1]."""
 276:         zero_mask = (np.linalg.norm(diff_vec(embs), axis=-1) == 0)  # [N, T-1]
 277:         ll = raw_emb_to_log_likelihoods(
 278:             embs, mu=self.mu_temp, W=self.w_temp, preprocess_fn=diff_normalized_embeddings
 279:         )
 280:         # Identical consecutive frames produce a zero diff with no temporal information.
 281:         # Setting their LL to +inf excludes them from the min aggregation -- they never
 282:         # win. NOTE: if you change temp_agg from "min" to "mean" or "max", revisit
 283:         # this -- +inf would corrupt those aggregations and you would need a different
 284:         # strategy.
 285:         ll[zero_mask] = np.inf
 286:         return ll
 287: 
 288:     # ── Shared scoring logic ──────────────────────────────────────────────────
 289: 
 290:     def _scores_from_embs(self, embs):
 291:         """Compute all STALL scores from a [1, T, D] embedding array.
 292: 
 293:         Returns the same dict structure as inference().
 294:         """
 295:         spat_ll = self.spatial_log_likelihood(embs)
 296:         temp_ll = self.temporal_log_likelihood(embs)
 297: 
 298:         spat_agg = AGG_STR2FN[self.spat_agg](spat_ll, axis=1)
 299:         temp_agg = AGG_STR2FN[self.temp_agg](temp_ll, axis=1)
 300: 
 301:         spat_pct = get_percentile_score(spat_agg, self.calib_spat_sorted)
 302:         temp_pct = get_percentile_score(temp_agg, self.calib_temp_sorted)
 303:         all_static = np.all(np.isinf(temp_ll), axis=1)
 304:         final_score = np.where(all_static, spat_pct, 0.5 * (spat_pct + temp_pct))
 305: 
 306:         return {
 307:             "embs": embs,
 308:             "spat_ll": spat_ll,
 309:             "temp_ll": temp_ll,
 310:             "spat_ll_agg": spat_agg,
 311:             "temp_ll_agg": temp_agg,
 312:             "spat_percentile": spat_pct,
 313:             "temp_percentile": temp_pct,
 314:             "final_score": final_score,
 315:         }
```

#### `reports/scripts/evaluate_stall_plus_k.py:126-288`
```python
 126:     def extract_all_base(
 127:         self,
 128:         embs: np.ndarray,
 129:         need_ll: bool = False,
 130:         frame_idxs: np.ndarray | None = None,
 131:         fps: np.ndarray | None = None,
 132:     ) -> dict[str, np.ndarray]:
 133:         """Single fast pass computing STALL branches, controlled ShrinkLog energies, and 4D kinematics."""
 134:         # Spatial whitening (use np.matmul to match src/stall.py bit-for-bit)
 135:         ys = np.matmul(embs - self.mu_s, self.W_s)
 136:         ys2 = ys ** 2
 137:         s_ll = -0.5 * (1024 * np.log(2.0 * np.pi) + ys2.sum(axis=-1))
 138:         s_pct = np.searchsorted(self.calib_s, np.max(s_ll, axis=1), side="right") / len(self.calib_s)
 139: 
 140:         # Temporal differences (exact zero_mask for Official_STALL parity)
 141:         diffs = embs[:, 1:, :] - embs[:, :-1, :]
 142:         norms = np.linalg.norm(diffs, axis=-1)
 143:         zero_mask_exact = norms == 0.0
 144:         zero_frac = np.mean(zero_mask_exact, axis=1)
 145:         safe_n = np.where(zero_mask_exact, 1.0, norms)
 146:         u = (diffs / safe_n[..., None]).astype(np.float32)
 147:         u[zero_mask_exact] = 0.0
 148: 
 149:         yt = np.matmul(u - self.mu_t, self.W_t)
 150:         yt2 = yt ** 2
 151:         t_ll = -0.5 * (1023 * np.log(2.0 * np.pi) + yt2.sum(axis=-1))
 152:         t_ll_off = t_ll.copy()
 153:         t_ll_off[zero_mask_exact] = np.inf
 154:         t_pct_off = np.searchsorted(self.calib_t, np.min(t_ll_off, axis=1), side="right") / len(self.calib_t)
 155: 
 156:         # Continuous active-transition weight (tau_0 = 1e-2)
 157:         norms64 = norms.astype(np.float64)
 158:         w_act = np.mean((norms64 ** 2) / (norms64 ** 2 + self.tau0 ** 2), axis=1)
 159:         stall_off = (0.5 * (s_pct + t_pct_off)).astype(np.float64)
 160:         stall_safe = ((1.0 - w_act) * s_pct + w_act * 0.5 * (s_pct + t_pct_off)).astype(np.float64)
 161: 
 162:         # Controlled spectral shrinkage: standard unit u + linear Mahalanobis -0.5*es / -0.5*et
 163:         shrink_s_ll = {}
 164:         shrink_t_ll = {}
 165:         for sname, _, _ in SHRINK_CONFIGS:
 166:             es = mm3(ys2, self.shrink_ws[sname][:, None])[..., 0]
 167:             et = mm3(yt2, self.shrink_wt[sname][:, None])[..., 0]
 168:             s_clip = -0.5 * np.min(es, axis=1)
 169:             t_mat = -0.5 * et
 170:             t_mat[zero_mask_exact] = np.inf
 171:             t_clip = np.min(t_mat, axis=1)
 172:             shrink_s_ll[sname] = s_clip.astype(np.float64)
 173:             shrink_t_ll[sname] = t_clip.astype(np.float64)
 174: 
 175:         # Exact timestamp-delta normalization for non-multiple-of-8 FPS rounding jitter
 176:         if frame_idxs is not None and fps is not None:
 177:             df_idxs = np.diff(np.asarray(frame_idxs, dtype=np.float64), axis=1)
 178:             fps_arr = np.asarray(fps, dtype=np.float64)[:, None]
 179:             dt_scale = (df_idxs * 8.0) / np.where(fps_arr > 0.0, fps_arr, np.nan)
 180:             dt_scale = np.where(np.isfinite(dt_scale) & (dt_scale > 0.0), dt_scale, 1.0)
 181:             norms_kin = norms64 / dt_scale
 182:         else:
 183:             norms_kin = norms64
 184: 
 185:         # Unconstrained & cut-tolerant 4D kinematics
 186:         med_step = np.median(norms_kin, axis=1)
 187:         q25_step = np.percentile(norms_kin, 25, axis=1)
 188:         q75_step = np.percentile(norms_kin, 75, axis=1)
 189:         step_iqr_ratio = (q75_step - q25_step) / np.maximum(med_step, 1e-6)
 190: 
 191:         dir_cos = np.sum(u[:, 1:, :] * u[:, :-1, :], axis=-1)
 192:         valid_p = (~zero_mask_exact[:, 1:]) & (~zero_mask_exact[:, :-1])
 193:         dir_coh = np.where(
 194:             valid_p.sum(axis=1) > 0,
 195:             np.sum(np.where(valid_p, dir_cos, 0.0), axis=1) / np.maximum(valid_p.sum(axis=1), 1),
 196:             1.0,
 197:         )
 198:         spread = np.mean(np.linalg.norm(embs - embs.mean(axis=1, keepdims=True), axis=-1), axis=1)
 199:         kmat = np.column_stack(
 200:             [
 201:                 np.log(np.maximum(med_step, 1e-6)),
 202:                 np.arctanh(np.clip(dir_coh, -0.999, 0.999)),
 203:                 np.log(np.maximum(step_iqr_ratio, 1e-6)),
 204:                 np.log(np.maximum(spread, 1e-6)),
 205:             ]
 206:         ).astype(np.float64)
 207: 
 208:         out = {
 209:             "s_pct": s_pct.astype(np.float64),
 210:             "t_pct_off": t_pct_off.astype(np.float64),
 211:             "w_act": w_act.astype(np.float64),
 212:             "stall_off": stall_off,
 213:             "stall_safe": stall_safe,
 214:             "zero_frac": zero_frac.astype(np.float64),
 215:             "med_step": med_step.astype(np.float64),
 216:             "dir_coh": dir_coh.astype(np.float64),
 217:             "step_cv": step_iqr_ratio.astype(np.float64),
 218:             "step_iqr_ratio": step_iqr_ratio.astype(np.float64),
 219:             "spread": spread.astype(np.float64),
 220:             "kmat": kmat,
 221:         }
 222:         for sname, _, _ in SHRINK_CONFIGS:
 223:             out[f"{sname}_s"] = shrink_s_ll[sname]
 224:             out[f"{sname}_t"] = shrink_t_ll[sname]
 225:         if need_ll:
 226:             out["s_ll"] = s_ll
 227:             out["t_ll_off"] = t_ll_off
 228:         return out
 229: 
 230:     def fit_two_sided_4d(self, kmat_real: np.ndarray) -> dict:
 231:         kmat_real = np.asarray(kmat_real, dtype=np.float64)
 232:         n_tr, p = kmat_real.shape
 233:         mu = np.mean(kmat_real, axis=0)
 234:         cov = np.cov(kmat_real.T)
 235:         cov = 0.5 * (cov + cov.T) + self.reg_eps * np.eye(p, dtype=np.float64)
 236:         eigvals = np.linalg.eigvalsh(cov)
 237:         inv_cov = np.linalg.inv(cov)
 238:         diff = kmat_real - mu
 239:         d2_tr = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
 240:         oof_scale = (n_tr * (n_tr - p - 1.0)) / ((n_tr - 1.0) * (n_tr + 1.0)) if n_tr > p + 1 else 1.0
 241:         return {
 242:             "mu": mu,
 243:             "inv_cov": inv_cov,
 244:             "n_tr": int(n_tr),
 245:             "p": int(p),
 246:             "oof_scale": float(oof_scale),
 247:             "cond": float(eigvals.max() / max(eigvals.min(), 1e-12)),
 248:             "calib_sorted": np.sort(-d2_tr),
 249:         }
 250: 
 251:     @staticmethod
 252:     def score_two_sided_4d(fit: dict, kmat: np.ndarray, apply_oof_scale: bool = True) -> np.ndarray:
 253:         diff = np.asarray(kmat, dtype=np.float64) - fit["mu"]
 254:         d2 = np.einsum("ij,jk,ik->i", diff, fit["inv_cov"], diff)
 255:         if apply_oof_scale:
 256:             d2 = d2 * fit["oof_scale"]
 257:         return np.searchsorted(fit["calib_sorted"], -d2, side="right") / len(fit["calib_sorted"])
 258: 
 259:     @staticmethod
 260:     def fit_one_sided_3d(kmat_real: np.ndarray, weights=(0.45, 0.40, 0.15)) -> dict:
 261:         """Exact hand-picked-sign one-sided kinematic composite (+step, -dir_coh, +step_iqr_ratio)."""
 262:         signs = np.array([+1.0, -1.0, +1.0], dtype=np.float64)
 263:         wts = np.array(weights, dtype=np.float64)
 264:         X = np.asarray(kmat_real, dtype=np.float64)[:, :3]
 265:         meds = np.median(X, axis=0)
 266:         iqrs = np.maximum(np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0), 1e-6)
 267:         raw_tr = np.sum(wts[None, :] * np.clip(signs[None, :] * (X - meds[None, :]) / iqrs[None, :], -3.5, 3.5), axis=1)
 268:         return {"meds": meds, "iqrs": iqrs, "signs": signs, "wts": wts, "calib_sorted": np.sort(raw_tr)}
 269: 
 270:     @staticmethod
 271:     def score_one_sided_3d(fit: dict, kmat: np.ndarray) -> np.ndarray:
 272:         X = np.asarray(kmat, dtype=np.float64)[:, :3]
 273:         raw = np.sum(
 274:             fit["wts"][None, :] * np.clip(fit["signs"][None, :] * (X - fit["meds"][None, :]) / fit["iqrs"][None, :], -3.5, 3.5),
 275:             axis=1,
 276:         )
 277:         return np.searchsorted(fit["calib_sorted"], raw, side="right") / len(fit["calib_sorted"])
 278: 
 279:     @staticmethod
 280:     def combine(
 281:         s_pct: np.ndarray,
 282:         t_pct_off: np.ndarray,
 283:         k_pct: np.ndarray,
 284:         w_act: np.ndarray,
 285:         beta: float,
 286:     ) -> np.ndarray:
 287:         return (1.0 - w_act) * s_pct + w_act * ((1.0 - beta) * 0.5 * (s_pct + t_pct_off) + beta * k_pct)
 288: 
```

#### `reports/scripts/evaluate_stall_plus_k.py:358-376`
```python
 358: def paired_bootstrap_delta_auc(real_a, fake_a, real_b, fake_b, B: int = 1000, seed: int = 42) -> dict:
 359:     y = np.r_[np.ones(len(real_a)), np.zeros(len(fake_a))]
 360:     auc_a = float(roc_auc_score(y, np.r_[real_a, fake_a]))
 361:     auc_b = float(roc_auc_score(y, np.r_[real_b, fake_b]))
 362:     rng = np.random.RandomState(seed)
 363:     nr, nf = len(real_a), len(fake_a)
 364:     deltas = np.empty(B, dtype=np.float64)
 365:     for b in range(B):
 366:         ir = rng.randint(0, nr, size=nr)
 367:         ifk = rng.randint(0, nf, size=nf)
 368:         deltas[b] = roc_auc_score(y, np.r_[real_b[ir], fake_b[ifk]]) - roc_auc_score(y, np.r_[real_a[ir], fake_a[ifk]])
 369:     p_two = float(min(1.0, 2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))))
 370:     return {
 371:         "auc_a": auc_a,
 372:         "auc_b": auc_b,
 373:         "delta": auc_b - auc_a,
 374:         "delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
 375:         "p_bootstrap": p_two,
 376:     }
```

#### `reports/scripts/phase2_probit_and_mog_eval.py:78-123`
```python
  78: def eval_bin(r: np.ndarray, f: np.ndarray) -> dict:
  79:     y = np.r_[np.ones(len(r)), np.zeros(len(f))]
  80:     s = np.r_[r, f]
  81:     auc = float(roc_auc_score(y, s))
  82:     t10 = float(np.quantile(r, 0.10))
  83:     t05 = float(np.quantile(r, 0.05))
  84:     t213 = float(np.quantile(r, 0.21319199057714958))  # exact MSVD FPR at Official <0.0903
  85:     return {
  86:         "auc": auc,
  87:         "fnr10": float(np.mean(f >= t10) * 100.0),
  88:         "fnr05": float(np.mean(f >= t05) * 100.0),
  89:         "t10": t10,
  90:         "t05": t05,
  91:         "t213": t213,
  92:     }
  93: 
  94: 
  95: def paired_bootstrap_delta_auc(real_a, fake_a, real_b, fake_b, B: int = 2000, seed: int = 42) -> dict:
  96:     rng = np.random.default_rng(seed)
  97:     nr, nf = len(real_a), len(fake_a)
  98:     y = np.r_[np.ones(nr), np.zeros(nf)]
  99:     auc_a = float(roc_auc_score(y, np.r_[real_a, fake_a]))
 100:     auc_b = float(roc_auc_score(y, np.r_[real_b, fake_b]))
 101:     deltas = np.empty(B, dtype=np.float64)
 102:     for b in range(B):
 103:         ir = rng.integers(0, nr, size=nr)
 104:         ifk = rng.integers(0, nf, size=nf)
 105:         da = roc_auc_score(y, np.r_[real_a[ir], fake_a[ifk]])
 106:         db = roc_auc_score(y, np.r_[real_b[ir], fake_b[ifk]])
 107:         deltas[b] = db - da
 108:     p_lo = float(np.mean(deltas <= 0.0))
 109:     p_hi = float(np.mean(deltas >= 0.0))
 110:     p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
 111:     return {
 112:         "auc_a": auc_a,
 113:         "auc_b": auc_b,
 114:         "delta": auc_b - auc_a,
 115:         "ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
 116:         "p_bootstrap": p_two,
 117:     }
 118: 
 119: 
 120: def probit_fuse(s_pct: np.ndarray, t_pct: np.ndarray, w_act: np.ndarray, eps: float = 0.01, w_t: float = 0.50) -> np.ndarray:
 121:     zs = ndtri(np.clip(s_pct, eps, 1.0 - eps))
 122:     zt = ndtri(np.clip(t_pct, eps, 1.0 - eps))
 123:     return (1.0 - w_act) * zs + w_act * ((1.0 - w_t) * zs + w_t * zt)
```

#### `reports/scripts/phase2_probit_and_mog_eval.py:394-497`
```python
 394:     def fit_opt_bank(embs_tr: np.ndarray, everyday_eu: np.ndarray, q_gate: float = 0.995, scale_var: bool = False):
 395:         # 1) Raw DINOv3 cosine prototype + strict everyday-calibrated gate threshold
 396:         e_m = embs_tr.mean(axis=1)
 397:         e_u = e_m / np.maximum(np.linalg.norm(e_m, axis=1, keepdims=True), 1e-6)
 398:         proto = e_u.mean(axis=0)
 399:         proto = (proto / np.maximum(np.linalg.norm(proto), 1e-6)).astype(np.float32)
 400:         ev_sims = everyday_eu @ proto
 401:         # Gate threshold set strictly on everyday real clips (zero AI labels!)
 402:         theta = float(np.quantile(ev_sims, q_gate))
 403:         tr_sims = e_u @ proto
 404:         tr_sim_med = float(np.median(tr_sims))
 405: 
 406:         # 2) Local whitened mean shift (and optional shrunk variance) in VATEX W_s / W_t space
 407:         ys_tr = mm3(embs_tr - mu_s, W_s)  # [N, 16, 1024]
 408:         yf = ys_tr.reshape(-1, 1024).astype(np.float64)
 409:         nf_s = len(yf)
 410:         sh_s = nf_s / (nf_s + 20.0)
 411:         mu_loc_s = (sh_s * yf.mean(axis=0)).astype(np.float32)
 412:         if scale_var:
 413:             var_s = np.maximum(sh_s * np.var(yf, axis=0) + (1.0 - sh_s) * 1.0, 0.25)
 414:             inv_var_s = (1.0 / var_s).astype(np.float32)
 415:         else:
 416:             inv_var_s = np.ones(1024, dtype=np.float32)  # Preserve VATEX 33,976-clip unit covariance!
 417: 
 418:         d1_tr = embs_tr[:, 1:, :] - embs_tr[:, :-1, :]
 419:         u1_tr, _, z1_tr = unit_norm(d1_tr)
 420:         yt_tr = mm3(u1_tr - mu_t, W_t)
 421:         ytf = yt_tr[~z1_tr].astype(np.float64)
 422:         nf_t = len(ytf)
 423:         sh_t = nf_t / (nf_t + 20.0)
 424:         mu_loc_t = (sh_t * ytf.mean(axis=0)).astype(np.float32)
 425:         if scale_var:
 426:             var_t = np.maximum(sh_t * np.var(ytf, axis=0) + (1.0 - sh_t) * 1.0, 0.25)
 427:             inv_var_t = (1.0 / var_t).astype(np.float32)
 428:         else:
 429:             inv_var_t = np.ones(1023, dtype=np.float32)
 430: 
 431:         # Calibrate local spatial & temporal LL on training clips (using exact LOO-inflated scale (N+1)/(N-1)!)
 432:         N_tr = len(embs_tr)
 433:         oof_inflate = (N_tr + 1.0) / max(N_tr - 1.0, 1.0)
 434:         s_e_tr = np.sum(((ys_tr - mu_loc_s) ** 2) * inv_var_s, axis=-1) * oof_inflate
 435:         t_e_tr = np.where(z1_tr, -np.inf, np.sum(((yt_tr - mu_loc_t) ** 2) * inv_var_t, axis=-1) * oof_inflate)
 436:         cal_s_loc = np.sort(-np.min(s_e_tr, axis=1))
 437:         cal_t_loc = np.sort(-np.max(t_e_tr, axis=1))
 438:         return {
 439:             "proto": proto, "theta": theta, "tr_sim_med": tr_sim_med,
 440:             "mu_loc_s": mu_loc_s, "inv_var_s": inv_var_s,
 441:             "mu_loc_t": mu_loc_t, "inv_var_t": inv_var_t,
 442:             "cal_s": cal_s_loc, "cal_t": cal_t_loc,
 443:         }
 444: 
 445:     def score_opt_bank(bank: dict, embs_te: np.ndarray, e_mean_u_te: np.ndarray, tau_g: float = 0.03):
 446:         sims = e_mean_u_te @ bank["proto"]
 447:         # Smooth sigmoid gate centered at theta + 0.02 margin
 448:         z_g = np.clip((sims - (bank["theta"] + 0.02)) / tau_g, -40.0, 40.0)
 449:         gate = 1.0 / (1.0 + np.exp(-z_g))
 450: 
 451:         ys = mm3(embs_te - mu_s, W_s)
 452:         s_e = np.sum(((ys - bank["mu_loc_s"]) ** 2) * bank["inv_var_s"], axis=-1)
 453:         sp = pct_score(bank["cal_s"], -np.min(s_e, axis=1))
 454: 
 455:         d1 = embs_te[:, 1:, :] - embs_te[:, :-1, :]
 456:         u1, n1, z1 = unit_norm(d1)
 457:         yt = mm3(u1 - mu_t, W_t)
 458:         t_e = np.where(z1, -np.inf, np.sum(((yt - bank["mu_loc_t"]) ** 2) * bank["inv_var_t"], axis=-1))
 459:         tp = pct_score(bank["cal_t"], -np.max(t_e, axis=1))
 460:         w = np.mean((n1 ** 2) / (n1 ** 2 + 1e-4), axis=1)
 461:         sc = probit_fuse(sp, tp, w, eps=BASE_EPS, w_t=BASE_WT)
 462:         return gate.astype(np.float64), sc.astype(np.float64), sp.astype(np.float64), tp.astype(np.float64)
 463: 
 464:     part2_results = {}
 465:     for var_label, scale_var, q_gate in [
 466:         ("OpticalMoG_MeanOnly_q995", False, 0.995),
 467:         ("OpticalMoG_MeanOnly_q999", False, 0.999),
 468:         ("OpticalMoG_MeanVar_q995", True, 0.995),
 469:     ]:
 470:         # Calibrate gate thresholds STRICTLY on VF-Real (everyday real, disjoint from ComGenVid!)
 471:         ev_eu = B_vf["e_mean_u"][vf_is_real]
 472:         banks = {c: [fit_opt_bank(embs_b1[c][tr_i], ev_eu, q_gate=q_gate, scale_var=scale_var) for tr_i, _ in opt_splits[c]] for c in OPTICAL_CATS}
 473: 
 474:         def apply_mog(embs_te, B_te, own_cat: str | None = None):
 475:             s0 = base_probit_comp(B_te)
 476:             N = len(embs_te)
 477:             g_list, sc_list = [], []
 478:             for c in OPTICAL_CATS:
 479:                 if own_cat == c:
 480:                     g_arr = np.empty(N, dtype=np.float64)
 481:                     sc_arr = np.empty(N, dtype=np.float64)
 482:                     for fi, (_, va_i) in enumerate(opt_splits[c]):
 483:                         gf, scf, _, _ = score_opt_bank(banks[c][fi], embs_te[va_i], B_te["e_mean_u"][va_i])
 484:                         g_arr[va_i], sc_arr[va_i] = gf, scf
 485:                 else:
 486:                     gp, scp = [], []
 487:                     for bk in banks[c]:
 488:                         gf, scf, _, _ = score_opt_bank(bk, embs_te, B_te["e_mean_u"])
 489:                         gp.append(gf)
 490:                         scp.append(scf)
 491:                     g_arr, sc_arr = np.mean(gp, axis=0), np.mean(scp, axis=0)
 492:                 g_list.append(g_arr)
 493:                 sc_list.append(sc_arr)
 494:             G = np.column_stack(g_list)  # [N, 3]
 495:             SC = np.column_stack(sc_list)  # [N, 3]
 496:             # Route strictly to highest-gate optical domain if active, else stay in Component 0 (VATEX)
 497:             top_d = np.argmax(G, axis=1)
```

#### `reports/scripts/phase2_final_ablation_and_tests.py:372-415`
```python
 372:         print(f"    Unseen LODO Endo:     AUC={endo_lodo_auc:.3f} | gate={g_endo_lodo.mean()*100:.1f}% (confirms opt-in bank needed)")
 373:         print(f"    Adversarial Forced-Gate Endo: Raw AI forced g=1 AUC={forced_auc_raw:.3f} | Optics-Shifted AI (gate={g_fk_shifted.mean()*100:.1f}%) AUC={shifted_auc:.3f}")
 374: 
 375:         mog_audit[tag] = {
 376:             "clean_cgv": rc_m,
 377:             "vf_matched_uw_base_auc": vf_uw_base, "vf_matched_uw_mog_auc": vf_uw_mog, "vf_uw_ai_gate_pct": float(g_vf_uw.mean() * 100.0),
 378:             "vf_matched_wr_base_auc": vf_wr_base, "vf_matched_wr_mog_auc": vf_wr_mog, "vf_wr_ai_gate_pct": float(g_vf_wr.mean() * 100.0),
 379:             "cgv_audited_uw_mog_auc": cgv_uw_mog, "cgv_audited_wr_mog_auc": cgv_wr_mog,
 380:             "phase1a_inscribed_endo_auc": endo_crop_auc, "phase1a_inscribed_endo_fpr10": endo_crop_fpr10, "phase1a_endo_gate_pct": float(g_endo_crop.mean() * 100.0),
 381:             "lodo_unseen_endo_auc": endo_lodo_auc, "lodo_unseen_endo_gate_pct": float(g_endo_lodo.mean() * 100.0),
 382:             "adv_forced_gate_endo_raw_ai_auc": forced_auc_raw,
 383:             "adv_optics_shifted_ai_endo_auc": shifted_auc,
 384:             "adv_optics_shifted_ai_gate_pct": float(g_fk_shifted.mean() * 100.0),
 385:         }
 386: 
 387:     # =========================================================================
 388:     # 4/5 DETERMINISTIC EDGE-CASE & 100 SEEDED RANDOMIZED INVARIANT TESTS
 389:     # =========================================================================
 390:     print("\n4/5 Running Deterministic Edge Cases + 100 Seeded Randomized Trials (seed=20261202)...", flush=True)
 391:     # Deterministic edge cases on probit_fuse
 392:     # (a) Boundary percentiles 0.0 and 1.0 -> finite, bounded by +-ndtri(1-eps)
 393:     bound = float(ndtri(1.0 - 0.015))
 394:     z_ext = probit_fuse(np.array([0.0, 1.0, 0.5, 0.0]), np.array([0.0, 1.0, 0.5, 1.0]), np.array([1.0, 1.0, 1.0, 0.0]), eps=0.015, w_t=0.50)
 395:     assert np.all(np.isfinite(z_ext))
 396:     assert abs(z_ext[0] - (-bound)) < 1e-9
 397:     assert abs(z_ext[1] - bound) < 1e-9
 398:     assert abs(z_ext[2] - 0.0) < 1e-9
 399:     # Frozen clip (w_act=0) ignores t_pct=1.0 and falls back strictly to z_s = -bound!
 400:     assert abs(z_ext[3] - (-bound)) < 1e-9
 401: 
 402:     # (b) Exact monotonicity in s_pct and t_pct
 403:     grid = np.linspace(0.0, 1.0, 500)
 404:     z_mono_s = probit_fuse(grid, np.full_like(grid, 0.5), np.ones_like(grid), eps=0.015, w_t=0.50)
 405:     assert np.all(np.diff(z_mono_s) >= -1e-12)
 406: 
 407:     # (c) 100 seeded randomized trials verifying probit_fuse & Optical-MoG invariants
 408:     SEED = 20261202
 409:     rng = np.random.default_rng(SEED)
 410:     for trial in range(100):
 411:         n = int(rng.integers(20, 80))
 412:         sp = rng.uniform(0.0, 1.0, size=n)
 413:         tp = rng.uniform(0.0, 1.0, size=n)
 414:         wa = rng.uniform(0.0, 1.0, size=n)
 415:         eps = float(rng.choice([0.005, 0.01, 0.015, 0.02]))
```

### 4. Experimental Setup & Raw Results

### Hardware, Software & Extraction Protocol
- Local host: Windows, NVIDIA RTX 4060 Laptop GPU (8 GB VRAM), 15.71 GB RAM, `torch 2.14.1+cu126`, Python `.venv`, `ffmpeg 9.0.2`, `ffprobe`, `yt-dlp`, frozen DINOv3 ViT-L/16 (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`, pure `float32`, no autocast/TF32, 8 FPS, 16 frames for 2s / 8 frames for 1s, seed 42).
- Phase 1E (GenVideo): Executed on Google Colab GPU via `reports/scripts/colab_phase1e_genvideo.py` using pretrained 5-fold fits from `reports/data/kin4d_pretrained_fits.json`.
- Reference parameters: `precomputed/stall_params_vatex_dino_v3.npz` (`mu_spat (1024,) f32`, `W_spat (1024,1024) f32`, `calib_ll_spat (33976,16) f64`, `mu_temp (1024,) f32`, `W_temp (1024,1023) f32`, `calib_ll_temp (33976,15) f64`). Raw VATEX frame embeddings are absent.
- Total evaluated test videos: **43,521** = 453 audited Branch 1 real (119 UCF101, 39 pre-2022 Stage Puppetry, 128 WebUOT-238 Underwater, 45 pre-2022 Water Reflections, 122 EndoSCOP-V Clinical Endoscopy; 22 of 475 screened clips excluded in `excluded_clips.json`) + 5,098 ComGenVid (1,698 MSVD real, 1,700 Sora, 1,700 VEO3) + 28,453 VideoFeedback (4,080 DiDeMo+Panda70M real, 24,373 AI across 10 generators) + 9,517 Official GenVideo (2,500 MSR-VTT real sampled from 2,990 with seed=42, 5,691 2s AI across 8 generators, 1,326 1s AI across 2 generators). Fixed ComGenVid MSVD thresholds: Youden `< 0.0903` (`21.32%` MSVD FPR), balanced `< 0.1638` (`35.51%` MSVD FPR), 10% FPR `< 0.03800`, 5% FPR `< 0.01974`.

### 4.1 Branch 1 Raw Results (`branch1_full_statistics.json`)
| Domain | N | Median [IQR] | FPR <0.0903 | FPR <0.1638 | AUC Total (Spat / Temp) | Spatial PC 769-1024 | Temporal PC 769-1023 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Doi_Chung_UCF101 | 119 | 0.4024 [0.2159-0.5844] | 4.20% | 19.33% | 0.9386 (0.9370 / 0.9059) | 1.039 | 1.328 |
| Mua_Roi | 39 | 0.3002 [0.1362-0.4337] | 17.95% | 28.21% | 0.9002 (0.9077 / 0.8717) | 1.322 | 1.337 |
| Ref_ComGenVid_MSVD | 1698 | 0.2404 [0.1088-0.4399] | 21.26% | 35.51% | 0.8525 (0.8397 / 0.8202) | 1.408 | 1.440 |
| Quang_Hoc_Duoi_Nuoc | 128 | 0.0980 [0.0575-0.1613] | 47.66% | 75.78% | 0.7456 (0.4359 / 0.7822) | 2.571 | 1.430 |
| Phan_Chieu_Mat_Nuoc | 45 | 0.0399 [0.0212-0.0816] | 84.44% | 93.33% | 0.5385 (0.6488 / 0.4355) | 2.389 | 2.163 |
| Quang_Hoc_Noi_Soi | 122 | 0.0138 [0.0090-0.0202] | 100.00% | 100.00% | 0.3059 (0.3279 / 0.3648) | 2.925 | 2.349 |
| Pooled_3_Optical | 295 | 0.0341 [0.0141-0.0904] | 74.92% | 88.47% | 0.5322 (0.4237 / 0.5567) | — | — |
- Within-real Spearman `PC 769-1024` vs spatial score (N=453): `rho=-0.9744`, `p=2.66e-294`; temporal: `rho=-0.9443`, `p=9.60e-220`.
- Pooled Optical single-band Spatial AUC vs Sora+VEO3: PC1-64=0.4473, PC65-128=0.4023, PC129-256=0.2561, PC257-512=0.3820, PC513-768=0.4043, PC769-1024=0.5045.

### 4.2 Branch 2 Raw Results (`branch2_full_statistics.json`)
| Generator | N | FNR >=0.0903 | FNR@10% FPR | FNR@5% FPR | AUC Total (Spat / Temp) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sora (CGV) | 1700 | 25.76% | 48.88% | 65.35% | 0.8402 (0.8163 / 0.8156) |
| VEO3 (CGV) | 1700 | 20.53% | 41.59% | 59.47% | 0.8647 (0.8631 / 0.8248) |
| Pooled_Sora_VEO3 (CGV) | 3400 | 23.15% | 45.24% | 62.41% | 0.8525 (0.8397 / 0.8202) |
| AnimateDiff (VF) | 992 | 16.83% | 48.59% | 65.12% | 0.8460 (0.8280 / 0.8182) |
| Fast-SVD (VF) | 959 | 10.53% | 34.31% | 54.54% | 0.8841 (0.8584 / 0.8653) |
| LVDM (VF) | 2973 | 8.68% | 46.62% | 68.18% | 0.8749 (0.8220 / 0.8668) |
| LaVie-base (VF) | 2789 | 20.37% | 54.57% | 69.59% | 0.8235 (0.7726 / 0.8222) |
| ModelScope (VF) | 3772 | 20.81% | 56.04% | 72.03% | 0.8219 (0.7402 / 0.8439) |
| Pika (VF) | 1906 | 26.81% | 58.71% | 71.56% | 0.7977 (0.7859 / 0.7692) |
| SoRA-Clip (VF) | 898 | 20.60% | 48.55% | 60.58% | 0.8313 (0.8048 / 0.8183) |
| Text2Video-Zero (VF) | 4519 | 18.88% | 47.95% | 62.62% | 0.8363 (0.7552 / 0.8602) |
| VideoCrafter2 (VF) | 3543 | 3.64% | 20.55% | 34.72% | 0.9373 (0.8817 / 0.9345) |
| ZeroScope-576w (VF) | 2022 | 25.37% | 67.66% | 81.85% | 0.7872 (0.6787 / 0.8391) |
| Pooled_VideoFeedback (VF) | 24373 | 16.70% | 47.80% | 63.50% | 0.8470 (0.7863 / 0.8530) |
- White-box fake-only embedding damping (`PC 769-1024`, N=3,400 Sora+VEO3 vs 1,698 MSVD): alpha=1.00 AUC=0.8525 (FNR@0.090=23.1%); alpha=0.50 cos=0.9896 AUC=0.5545 (Spat 0.693 / Temp 0.441, FNR@0.090=77.4%); alpha=0.00 cos=0.9566 AUC=0.4006 (FNR@0.090=95.8%).
- Score-combining ablation (ComGenVid AUC / FNR@5% Sora / VEO3 / VF AUC / Optical AUC): Arith `0.8525 / 65.4% / 59.5% / 0.8470 / 0.5322`; Geo/Fisher `0.8528 / 77.1% / 68.4% / 0.8369 / 0.4892`; Harmonic `0.8485 / 83.9% / 76.3% / 0.8251 / 0.4518`; Min `0.8448 / 85.2% / 77.2% / 0.8166 / 0.4425`.

### 4.3 Phase 1A–1D Diagnostic Controls Raw Results
**Phase 1A (`phase1_endoscopy_crop_ablation.json`; parity: 122/122 EndoSCOP-V, 119/119 UCF101 SHA-256, max abs diff=0.0):**
| Group & Condition | N | Median | FPR <0.0903 | FPR@10% MSVD | AUC Total (Spat / Temp) | Spat PC 769-1024 | Wilcoxon p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Endo uncropped_official | 122 | 0.0138 | 100.00% | 91.80% | 0.3059 (0.3279 / 0.3648) | 2.925 | — |
| Endo square_center_crop | 122 | 0.0157 | 98.36% | 90.98% | 0.3336 (0.3550 / 0.3836) | 2.825 | 7.84e-04 |
| Endo inscribed_tissue_crop | 122 | 0.0198 | 94.26% | 77.05% | 0.4016 (0.4816 / 0.3624) | 2.460 | 2.82e-12 |
| Endo fixed_50pct_center_crop | 122 | 0.0223 | 92.62% | 69.67% | 0.4477 (0.5406 / 0.3779) | 2.383 | 3.02e-14 |
| UCF101 uncropped_official | 119 | 0.4024 | 4.20% | 0.84% | 0.9386 (0.9370 / 0.9059) | 1.039 | — |
| UCF101 square_center_crop | 119 | 0.3568 | 9.24% | 0.00% | 0.9294 (0.9316 / 0.8966) | 1.075 | 6.38e-02 |
| UCF101 fixed_50pct_center_crop | 119 | 0.2585 | 15.13% | 2.52% | 0.8921 (0.9081 / 0.8504) | 1.311 | 4.25e-13 |

**Phase 1B (`phase1_full_ols_covariates.json`; coverage: 451/453 bitrate+codec, 377/453 raw-frame [5/39 Puppetry, 3/45 WR]):**
| Rank-OLS Model | N | R2 Confounds -> +Domain | Delta R2 | Nested F (p) | CR1 F (p) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| model_0_original_5cov_all453 | 453 | 0.5470 -> 0.7464 | +0.1993 | 87.04 (1.61e-54) | 72.86 (1.30e-47) |
| model_A_raw377_base5cov | 377 | 0.6185 -> 0.7765 | +0.1580 | 64.86 (1.88e-41) | 73.56 (5.34e-46) |
| model_A_raw377_plus_bitrate_codec_sharpness | 377 | 0.6689 -> 0.7806 | +0.1117 | 46.33 (1.85e-31) | 73.87 (3.78e-46) |
| model_A_raw377_plus_all_incl_bordermask | 377 | 0.6700 -> 0.7830 | +0.1130 | 47.25 (5.79e-32) | 54.88 (2.01e-36) |
| model_B_full_with_bitrate_codec | 451 | 0.5642 -> 0.7528 | +0.1885 | 83.69 (9.02e-53) | 101.97 (9.70e-62) |
| model_C_no_endoscopy_with_bitrate_codec | 329 | 0.3870 -> 0.5405 | +0.1535 | 35.41 (9.00e-20) | 81.92 (1.41e-39) |
| model_D_raw_no_endoscopy_all_covs | 255 | 0.4933 -> 0.5262 | +0.0329 | 5.61 (9.88e-04) | 44.32 (4.55e-23) |

**Phase 1C (`phase1_matched_optical_ai.json`; 0 clinical endoscopy AI clips in ComGenVid/VideoFeedback, max DINOv3 cos=0.465):**
| Comparison | N_real / N_ai | Real / AI Med | Real FPR <0.0903 / @10% | AI FNR@10% | AUC [95% CI] | Spat / Temp AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Real UW vs Generic Sora+VEO3 | 128 / 3400 | 0.098 / 0.032 | 47.7% / 14.8% | 45.2% | 0.7456 [0.713,0.778] | 0.436 / 0.782 |
| Real UW vs VF Matched AI UW (N=165) | 128 / 165 | 0.098 / 0.022 | 47.7% / 14.8% | 32.7% | 0.8526 [0.807,0.893] | 0.445 / 0.895 |
| Real WR vs Generic Sora+VEO3 | 45 / 3400 | 0.040 / 0.032 | 84.4% / 46.7% | 45.2% | 0.5385 [0.465,0.605] | 0.649 / 0.435 |
| Real WR vs VF Matched AI WR (N=32) | 45 / 32 | 0.040 / 0.019 | 84.4% / 46.7% | 28.1% | 0.6597 [0.533,0.781] | 0.697 / 0.578 |
| underwater_vs_cgv_audited_uw {'VEO3': 19, 'Sora': 3} | 128 / 22 | 0.098 / 0.052 | 47.7% / 14.8% | 54.5% | 0.7145 [0.589,0.827] | 0.608 / 0.702 |
| water_refl_vs_cgv_audited_wr {'Sora': 9, 'VEO3': 4} | 45 / 13 | 0.040 / 0.006 | 84.4% / 46.7% | 15.4% | 0.7983 [0.631,0.937] | 0.810 / 0.709 |

**Phase 1D (`phase1_pixel_robustness.json`; N=150 stratified 50 MSVD / 50 Sora / 50 VEO3, seed=42, B=2,000; clean parity median cos=1.000000, single MSVD decoder outlier max_abs_diff=0.1020 on `videos/real/MSVD/q3I3R_gqy8M_73_79.mp4`):**
| Condition | AI Cos | PC769 (R/AI) | Real FPR@10% | AI FNR@10% (S/V) | Sym AUC (delta, p) | Asym AI-Only AUC (delta, p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| clean_orig | 1.0000 | 1.40/3.12 | 4.0% | 41.0% (48/34) | 0.8658 (+0.0000, p=1.000) | 0.8658 (+0.0000, p=1.000) |
| h264_crf18 | 0.9985 | 1.38/3.11 | 4.0% | 40.0% (46/34) | 0.8716 (+0.0058, p=0.363) | 0.8654 (-0.0004, p=0.921) |
| h264_crf23 | 0.9959 | 1.37/3.08 | 4.0% | 41.0% (46/36) | 0.8816 (+0.0158, p=0.041) | 0.8708 (+0.0050, p=0.278) |
| h264_crf28 | 0.9888 | 1.34/3.04 | 4.0% | 43.0% (54/32) | 0.8802 (+0.0144, p=0.124) | 0.8586 (-0.0072, p=0.336) |
| h264_crf35 | 0.9615 | 1.27/2.92 | 4.0% | 51.0% (60/42) | 0.8874 (+0.0216, p=0.089) | 0.8502 (-0.0156, p=0.116) |
| blur_sigma08 | 0.9989 | 1.41/3.11 | 6.0% | 39.0% (44/34) | 0.8638 (-0.0020, p=0.663) | 0.8684 (+0.0026, p=0.359) |
| blur_sigma15 | 0.9922 | 1.43/3.10 | 8.0% | 37.0% (46/28) | 0.8626 (-0.0032, p=0.671) | 0.8712 (+0.0054, p=0.387) |
| downscale_05x | 0.9985 | 1.51/3.10 | 4.0% | 43.0% (50/36) | 0.8456 (-0.0202, p=0.025) | 0.8636 (-0.0022, p=0.529) |
| fps_reencode30 | 0.9964 | 1.39/3.11 | 6.0% | 40.0% (50/30) | 0.8761 (+0.0103, p=0.182) | 0.8644 (-0.0014, p=0.763) |

### 4.4 Phase 1 Modifications (`improvement_validation_results.json`) & Phase 1E Official GenVideo (`phase1_genvideo_evaluation.json`)
| Method (MSVD 5-Fold Calib, 0 AI Labels) | CGV Pool (Sora/VEO3) FNR10/05 | VF Pool/Mac (MF10) | Optical/Endo (End FPR10) | Damp50 / Frz / vRF |
| :--- | :---: | :---: | :---: | :---: |
| Official_STALL | 0.8525 (0.8402/0.8647) 45.2%/62.4% | 0.8470/0.8440 (48.4%) | 0.5322/0.3059 (91.8%) | 0.555 / 0.182 / 0.814 |
| STALL_FrozenPatch_Only | 0.8525 (0.8403/0.8647) 45.2%/62.4% | 0.8471/0.8441 (48.3%) | 0.5321/0.3058 (91.8%) | 0.555 / 0.946 / 0.814 |
| ShrinkLog_2e-2_1e-3 | 0.8337 (0.8197/0.8476) 54.9%/76.3% | 0.7956/0.7953 (64.0%) | 0.4772/0.3038 (85.2%) | 0.680 / 0.883 / 0.802 |
| OneSided_STALL_Plus_K_beta015 | 0.8710 (0.8480/0.8941) 36.4%/50.8% | 0.7603/0.7853 (63.0%) | 0.6693/0.5712 (53.3%) | 0.624 / 0.976 / 0.814 |
| TwoSided_STALL_Plus_K_beta015 | 0.8558 (0.8320/0.8796) 43.0%/55.1% | 0.8268/0.8222 (58.5%) | 0.6101/0.5058 (51.6%) | 0.603 / 0.979 / 0.814 |
- Paired bootstrap (`TwoSided beta=0.15` vs Official): CGV `delta=+0.0033, p=0.280`; Sora `delta=-0.0083, p=0.012`; VEO3 `delta=+0.0149, p=0.000`; VF `delta=-0.0202, p=0.000` (regresses on 8/10 VF generators).
- Reverse-blind VF-Real calib (`N=4,080`, `beta=0.15`): CGV AUC=0.8494 (Sora=0.8265, VEO3=0.8723), VF OOF=0.8298, Optical=0.5918.

**Phase 1E Official GenVideo (N=9,517: 2,500 MSR-VTT real vs 5,691 2s AI [8 gens] + 1,326 1s AI [2 gens]):**
| Method | 10-Gen Macro AUC (FNR@10%) | 2s Pool/Mac AUC (delta, p) | 1s Pool/Mac AUC (delta, p) |
| :--- | :---: | :---: | :---: |
| Official_STALL | 0.7941 (55.0%) | 0.8213/0.8020 (baseline) | 0.7637/0.7626 (baseline) |
| STALL_FrozenPatch_Only | 0.7938 (55.1%) | 0.8209/0.8016 (-0.0004, p=0.156) | 0.7635/0.7624 (-0.0003, p=0.161) |
| TwoSided_STALL_Plus_K_beta015_Blind_MSVD | 0.7480 (71.0%) | 0.7745/0.7516 (-0.0468, p=0.000) | 0.7310/0.7333 (-0.0327, p=0.000) |
| TwoSided_STALL_Plus_K_beta015_Blind_VFReal | 0.7412 (71.5%) | 0.7678/0.7441 (-0.0535, p=0.000) | 0.7273/0.7293 (-0.0365, p=0.000) |
| TwoSided_STALL_Plus_K_beta015_MSRVTT_OOF | 0.7573 (69.0%) | 0.7831/0.7629 (-0.0381, p=0.000) | 0.7344/0.7347 (-0.0293, p=0.000) |

### 4.5 Phase 2 Raw Results (`phase2_probit_and_mog_results.json`, `phase2_mog_stress_and_tests.json`, `phase2_deep_diagnostics.json`)
**Part 1 — Pure-VATEX `STALL-Probit` (33,976 VATEX clips, 0 extra data, B=2,000 paired bootstrap for key configs):**
| Config | CGV AUC (Sora/VEO3) | FNR10/05 | p_CGV / p_Sora | VF Pool/Mac (MF10, Wins, p_VF) | 1s Disag | CRF35 Asym | Slow10/Trip15 | Local GV 3-gen |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official_STALL | 0.8525 (0.8402/0.8647) | 45.2%/62.4% | 1.000/1.000 | 0.8470/0.8440 (48.4%, 0/10, p=1.000) | 15.9% | 0.8502 | 16.5%/11.0% | 0.8343 |
| FrozenPatch_Only | 0.8525 (0.8403/0.8647) | 45.2%/62.4% | 0.108/0.240 | 0.8471/0.8441 (48.3%, 3/10, p=0.000) | 15.8% | 0.8514 | 16.5%/11.0% | 0.8343 |
| STALL_Probit_e005_wT50 | 0.8581 (0.8436/0.8725) | 47.4%/63.7% | 0.000/0.000 | 0.8470/0.8453 (49.5%, 6/10, p=0.988) | 15.4% | 0.8602 | 15.3%/11.4% | 0.8349 |
| STALL_Probit_e010_wT50 | 0.8600 (0.8462/0.8738) | 46.1%/61.3% | 0.000/0.000 | 0.8501/0.8478 (48.1%, 9/10, p=0.000) | 15.7% | 0.8604 | 16.5%/11.1% | 0.8377 |
| STALL_Probit_e015_wT50 | 0.8603 (0.8470/0.8736) | 45.3%/59.9% | 0.000/0.000 | 0.8500/0.8474 (46.9%, 10/10, p=0.000) | 15.8% | 0.8606 | 17.1%/11.2% | 0.8374 |
| STALL_Probit_e020_wT50 | 0.8588 (0.8460/0.8716) | 44.2%/59.4% | 0.000/0.000 | 0.8488/0.8460 (46.2%, 7/10, p=0.000) | 16.2% | 0.8602 | 17.6%/11.3% | 0.8362 |
| STALL_Probit_e010_wT55 | 0.8583 (0.8455/0.8712) | 45.3%/59.9% | 0.000/0.000 | 0.8528/0.8498 (46.6%, 10/10, p=0.000) | 16.4% | 0.8602 | 16.5%/11.1% | 0.8402 |
| STALL_Probit_e010_wT60 | 0.8561 (0.8442/0.8680) | 44.6%/58.9% | 0.000/0.000 | 0.8550/0.8512 (45.4%, 10/10, p=0.000) | 16.7% | 0.8544 | 17.1%/11.1% | 0.8423 |

**Part 2 — Semantic-Gated Optical-MoG (5-fold OOF on Branch 1 optical, VF-Real cosine gate, base=STALL-Probit):**
| Variant | Clean CGV AUC (FNR10) | Gate Leak (MSVD/CGV-AI/VF-R/VF-AI) | Pool Opt AUC (FPR10 / Match<0.090) | Endo AUC (FPR10) | UW AUC (FPR10) | WR AUC (FPR10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OpticalMoG_MeanOnly_q995 | 0.8566 (46.8%) | 2.29%/2.19%/2.50%/2.28% | 0.886 (7.8%/21.4%) | 0.979 (0.0%) | 0.819 (10.9%) | 0.825 (20.0%) |
| OpticalMoG_MeanOnly_q999 | 0.8594 (46.3%) | 0.15%/0.31%/0.38%/0.32% | 0.840 (10.8%/32.5%) | 0.981 (0.0%) | 0.747 (14.8%) | 0.721 (28.9%) |
| OpticalMoG_MeanVar_q995 | 0.8567 (46.4%) | 2.29%/2.19%/2.50%/2.28% | 0.887 (7.8%/20.7%) | 0.982 (0.0%) | 0.819 (10.9%) | 0.826 (20.0%) |

**Part 3 — Optical-MoG Stress Tests & Global Pooling Baseline (`phase2_mog_stress_and_tests.json`):**
- `single_gauss_vfreal_only`: CGV AUC=0.8266 (FNR10=48.4%), Fold0 Optical AUC=0.465 (FPR10=53.3%), Endoscopy AUC=0.189, VF-UW Matched AUC=0.817.
- `global_pool_vfreal_plus_1x_opt`: CGV AUC=0.8266 (FNR10=47.6%), Fold0 Optical AUC=0.854 (FPR10=11.7%), Endoscopy AUC=0.995, VF-UW Matched AUC=0.842.
- `global_pool_vfreal_plus_5x_opt`: CGV AUC=0.8229 (FNR10=50.1%), Fold0 Optical AUC=0.914 (FPR10=5.0%), Endoscopy AUC=1.000, VF-UW Matched AUC=0.896.
- `OpticalMoG_MeanOnly_q995` (base e=0.015, wT=0.50): Clean CGV AUC=0.8569 (FNR10=45.4%, FNR05=61.1%); VF Matched UW(165) 0.838->0.813 (AI gate=18.4%); VF Matched WR(32) 0.664->0.864 (AI gate=4.5%); CGV Audited UW(22)=0.646, WR(13)=0.838; Phase 1A Cropped Endo AUC=0.883 (FPR10=4.9%, gate=99.8%); LODO Unseen Endo AUC=0.272 (gate=0.0%); Adversarial Forced-Gate Endo: Raw AI g=1 AUC=0.814, Optics-Shifted AI (gate=100.0%) AUC=0.811.
- `OpticalMoG_MeanOnly_q999` (base e=0.015, wT=0.50): Clean CGV AUC=0.8598 (FNR10=45.6%, FNR05=60.1%); VF Matched UW(165) 0.838->0.840 (AI gate=1.8%); VF Matched WR(32) 0.664->0.790 (AI gate=1.9%); CGV Audited UW(22)=0.694, WR(13)=0.856; Phase 1A Cropped Endo AUC=0.891 (FPR10=4.9%, gate=99.3%); LODO Unseen Endo AUC=0.284 (gate=0.0%); Adversarial Forced-Gate Endo: Raw AI g=1 AUC=0.813, Optics-Shifted AI (gate=100.0%) AUC=0.810.
- Negative Phase 2 ablations (`phase2_prototype_screening.json`, `phase2_deep_diagnostics.json`): Coarse-Drop `M1_Drop64_ST` (CGV 0.8522, VF 0.8374, 0/10 wins); Dedicated cross-corpus lag-2/lag-4/accel whitening (`2B`: standalone CGV 0.7831/0.7746/0.7988, VF 0.7434/0.7088/0.7509; blended 0/10 VF wins); Scale-invariant diffusion `M4_ScaleInvDiff_Only` (CGV 0.5881, VF 0.5814, Tripod15 10.0%); Clip-centered `M5_ClipCentered_Alone` (CGV 0.7714, VF 0.7402, Optical 0.449); Soft pooling `Top2/Bot2` (CGV 0.8491, VF 0.8420, 0/10 wins).
- Invariant test suite (`phase2_final_ablation_and_tests.py`): Deterministic boundary/frozen/monotonicity checks + 100/100 seeded randomized trials (`seed=20261202`) passed.

### 5. Explicit Limitations & Unverified Elements

- **Official GenVideo holdout for Phase 2 `STALL-Probit`:** `reports/scripts/colab_phase2_genvideo_probit.py` is written for the 10-generator GenVideo checkpoints (N=9,517), but has not been executed yet; only a local 3-generator subset (`Crafter`, `Gen2`, `Lavie` vs. VF-Real) was scored locally. `[UNVERIFIED]`
- **Raw 33,976-clip VATEX frame embeddings:** Absent from `precomputed/stall_params_vatex_dino_v3.npz`; all cross-corpus whitening or MoG calibrations use MSVD (1,698) or DiDeMo+Panda70M (4,080) instead of raw VATEX frames. `[UNVERIFIED]`
- **Synthetic clinical endoscopy AI:** Zero genuine AI-generated clinical endoscopy videos exist in ComGenVid (3,400) or VideoFeedback (24,373); the Endoscopy `Optical-MoG` adversarial test uses embedding-shifted Sora/VEO3 clips rather than true synthetic endoscopic video generators. `[UNVERIFIED]`
- **Active pixel-space adversarial optimization:** Phase 1D tests passive transforms (H.264 CRF 18–35, Gaussian blur, 0.5x downscale, 30 FPS) on N=150 (2.0 pp/real-clip granularity); differentiable pixel-space PGD through DINOv3 is untested. `[UNVERIFIED]`
- **Small audited ComGenVid matched optical AI sets & retrieval bias:** Visually audited ComGenVid optical AI subsets contain N=22 Underwater (19 VEO3, 3 Sora) and N=13 Water Reflections (9 Sora, 4 VEO3) retrieved via DINOv3 cosine similarity, yielding wide bootstrap CIs; `OpticalMoG_MeanOnly_q995` dips on Audited ComGenVid UW (`0.701 -> 0.646`) while `q999` trades lower Underwater recall (`gate=11.8%`, `FPR@10%=14.8%`) for lower AI leakage.
- **Incomplete raw-frame cache in Phase 1B:** Bitrate and codec cover 451/453 clips (99.6%), but Laplacian sharpness covers only 377/453 locally cached raw videos (dropping 34/39 Stage Puppetry and 42/45 Water Reflections). Automated `boundary_dark_mask (gray < 15)` conflates dark backgrounds (Water Reflections 39.4%, Puppetry 27.3%) with lens bezels (Endoscopy 7.0%).
- **Opt-in boundary of `Optical-MoG`:** Leave-one-domain-out testing confirms `Optical-MoG` does not generalize zero-shot to unseen camera optics (`LODO Endoscopy AUC=0.284`, `gate=0.0%`); each specialized optical modality requires an unlabeled real reference bank (~30–100 clips) and an everyday real set to calibrate `theta`.
- **Single-clip decoder discrepancy & small Stage Puppetry N:** Phase 1D clean parity shows one Windows-vs-Linux H.264 decoder difference (`max_abs_diff=0.1020`, `cos=0.999555`) on `videos/real/MSVD/q3I3R_gqy8M_73_79.mp4`. Stage Puppetry (N=39) is underpowered relative to UCF101 (17.9% vs. 4.2% FPR, Fisher p=0.0102).
- **External supervised video detector baselines & CVPR 2026 paper claims:** Comparisons against external supervised detectors and STALL's published paper tables are not executed in the local workspace. `[UNVERIFIED]`
- **Phase 2 integration into `src/stall.py` and manuscript `.md`/`.pdf`:** Phase 2 `STALL-Probit` and `Optical-MoG` exist in `reports/scripts/` and `reports/data/` JSONs, not yet merged into `src/stall.py` or the three markdown reports. `[UNVERIFIED]`
