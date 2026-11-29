### 1. Core Idea, Formal Hypotheses & Scope (Max 200 words)

The manuscript examines dual-direction failure modes of the training-free video detector STALL (CVPR 2026), which maps 16-frame (2-second, 8 FPS) DINOv3 ViT-L/16 embeddings $x_t \in \mathbb{R}^{1024}$ to spatial log-likelihoods via frozen VATEX whitening $W_{\text{spat}} \in \mathbb{R}^{1024\times 1024}$ and temporal log-likelihoods via $W_{\text{temp}} \in \mathbb{R}^{1024\times 1023}$ on unit-normalized differences $u_t = (x_{t+1}-x_t)/\|x_{t+1}-x_t\|_2$, combining max-frame and min-transition VATEX percentiles as $0.5(S+T)$.

**Assumptions & Constraints:** Unmodified float32 DINOv3 ViT-L/16 features, frozen VATEX calibration (`N=33,976`), zero AI training labels for calibration, 2-second 16-frame clips.

**Formal Claims Tested:**
1. **Branch 1 (Real -> AI):** Non-VATEX optics (underwater, water reflections, endoscopy) yield elevated false-positive rates independent of resolution, luminance, or isolated transitions, whereas semantic novelty under ordinary optics (stage puppetry) does not; scores are driven by the smallest 256 VATEX eigenvalues (`PC 769-1024`, 3.13% variance, 498.8x weight).
2. **Branch 2 (AI -> Real):** At 5%-10% real FPR, 12 AI generators incur high false-negative rates; AND-style fusion worsens low-FPR misses; damping `PC 769-1024` degrades ROC AUC; discarded unnormalized motion statistics retain separability.
3. **Modification (`STALL+K`):** A frozen-frame guard plus a two-sided 4D real-only kinematic Gaussian density shifts optical, frontier, and attack metrics without reducing blind VideoFeedback ROC AUC.

### 2. Repo Index & Execution Skeleton (Token-Saving Map)

```text
.
├── STALL_Findings_Report.md          # Unified manuscript (Branches 1 & 2, STALL+K comparative audit)
├── B1_Report.md                      # Branch 1 appendix (Real -> AI optical false-positive study)
├── B2_Report.md                      # Branch 2 appendix (AI -> Real evasion & spectral fragility study)
├── precomputed/
│   └── stall_params_vatex_dino_v3.npz # Frozen VATEX params: mu_spat, W_spat, calib_ll_spat, mu_temp, W_temp, calib_ll_temp
├── src/
│   ├── stall.py                      # Baseline STALL detector, DINOv3 loader, math & scoring primitives
│   ├── whitening_transform.py        # Eigen-decomposition PCA whitening fitter
│   ├── create_params.py              # Parameter generation CLI (boilerplate)
│   ├── dataset_utils.py              # Dataset I/O utilities (boilerplate)
│   ├── eval.py                       # Baseline evaluation CLI (boilerplate)
│   ├── metrics.py                    # Baseline metric wrappers (boilerplate)
│   ├── organize_videofeedback.py     # VideoFeedback directory organizer (boilerplate)
│   └── video_index.py                # Frame-index sampling utility (boilerplate)
├── reports/
│   ├── README.md                     # Artifact manifest & reproduction commands
│   ├── data/
│   │   ├── branch1_full_statistics.json        # Raw Branch 1 audit JSON
│   │   ├── branch1_all453_detailed.csv         # Per-clip scores/bands for 453 real clips
│   │   ├── branch2_full_statistics.json        # Raw Branch 2 audit JSON
│   │   ├── branch2_comgenvid_detailed.csv      # Per-clip scores/kinematics for 5,098 ComGenVid clips
│   │   └── improvement_validation_results.json # Raw 34,004-video STALL+K comparative JSON
│   ├── figures/                      # 11 static PNG plots (unified_fig0, branch1_fig1..4, branch2_fig1..4, improvement_fig10..11)
│   └── scripts/
│       ├── analyze_branch1_stats.py  # Computes Branch 1 statistics, confounds, 6-band PCA profiles
│       ├── analyze_branch2_stats.py  # Computes Branch 2 12-generator FNR, fusion/pooling ablations, tail damping
│       ├── evaluate_stall_plus_k.py  # Benchmarks Official STALL, ShrinkLog, ShrinkPct, One-Sided, Two-Sided STALL+K
│       └── generate_all_figures.py   # Static matplotlib figure generator (boilerplate)
├── scores_2s.csv                     # VideoFeedback 2s metadata & reference scores (28,453 clips)
├── embeddings_2s/                    # 28,453 pre-extracted float32 .pt tensors [16, 1024]
└── cache/embeddings/                 # Cached .npz float32 tensors: comgenvid_2s_exact.npz [5098,16,1024], spatial_failure_bundle [453,16,1024]
```

**High-Level Pipeline Call Flow:**
`Input Video/Embeddings [N, 16, 1024, float32] -> (Optional: src/stall.py DINOv3 ViT-L/16 extraction) -> Core Algorithm (STALL / ShrinkLog / ShrinkPct / One-Sided / Two-Sided STALL+K via frozen VATEX W_spat, W_temp + 4D real-only kinematic fit) -> Metric Eval (ROC AUC, Wilson CI, stratified/paired bootstrap, fixed-FPR FNR, Mann-Whitney U, Cliff's delta, nested OLS F-test) -> JSON/CSV logs`

**Non-Core Function Signatures & Invariants:**
- `src/stall.py`:
  - `create_dinov3_transform(resize_size: int = 224) -> Compose` — BGR-to-RGB tensor, `(224, 224)` antialias resize, ImageNet normalization.
  - `load_dinov3_model(device: str, repo_dir: str = None, weights: str = None) -> (nn.Module, Compose)` — loads `dinov3_vitl16` in `.eval()` mode.
  - `load_video_frames(video_path: str, frame_indices: list[int] | None = None) -> np.ndarray [T, H, W, 3]` — BGR uint8 frames via OpenCV.
  - `STALL._embed_flat_frames(flat_frames: list, batch_size: int) -> np.ndarray [total_frames, 1024]` and `frames_to_embeddings(video_arrays, batch_size=32) -> np.ndarray [N, T, 1024]`.
  - `STALL.inference(video_path, frame_indices=None) -> dict` and `batch_inference(video_paths, frame_indices_list=None, batch_size=32) -> list[dict]`.
- `reports/scripts/analyze_branch1_stats.py`:
  - `extract_detailed_metrics(embs, params, pc_s, pc_t, calib_s_sorted, calib_t_sorted) -> pd.DataFrame` — per-clip STALL scores, 6-band PCA energies, 2nd-min temporal score.
  - `r2_ols(X: np.ndarray, y: np.ndarray) -> float` — OLS $R^2$ for nested F-test.
- `reports/scripts/analyze_branch2_stats.py`:
  - `load_pt_float32(path: Path) -> np.ndarray [T, 1024]` — direct float32 buffer read from `.pt` zip archive.
  - `score_videofeedback_2s(emb_root, scores_csv, params, order_s) -> pd.DataFrame` — batched scoring over 28,453 VideoFeedback clips.
  - `apply_fusions(sp, tp, s_ll, t_ll) -> dict`, `eval_agg(sn, sf, tn, tf) -> dict`, `score_1s(start_f: int) -> np.ndarray`.
- `reports/scripts/evaluate_stall_plus_k.py`:
  - `mm3(A: np.ndarray [N,T,D], B: np.ndarray [D,K]) -> np.ndarray [N,T,K]` — 2D BLAS SGEMM reshape helper.
  - `load_pt_float32(path: Path) -> np.ndarray [T, 1024]`, `zf_stats(arr: np.ndarray) -> dict`.
- `reports/scripts/generate_all_figures.py`:
  - `make_fig0_overview`, `make_b1_figures`, `make_b2_figures`, `make_fig10_improvement`, `make_fig11_tradeoffs` — plot-only consumers of `reports/data/*`.

### 3. Core Algorithm Implementation (Verbatim Excerpts ONLY)

#### `src/whitening_transform.py:28-90`
```python
  28:     def fit(self, X):
  29:         if self.fitted:
  30:             raise ValueError("Instance is already fitted.")
  31:         if not isinstance(X, torch.Tensor):
  32:             raise TypeError("`X` must be a torch.Tensor")
  33: 
  34:         N, D = X.shape
  35:         self.mean_ = X.mean(dim=0)
  36:         X.sub_(self.mean_) # in-place to save memory (X can be large) [We will add back the mean later]
  37: 
  38:         cov = torch.cov(X.T)
  39:         eigenvalues_complex, eigenvectors_complex = torch.linalg.eigh(cov)
  40: 
  41:         eigenvalues = eigenvalues_complex.real
  42:         eigenvectors = eigenvectors_complex.real
  43:         idx = torch.argsort(eigenvalues, descending=True)
  44:         eigenvalues = eigenvalues[idx]
  45:         eigenvectors = eigenvectors[:, idx]
  46: 
  47:         max_rank = min(N - 1, D)
  48:         self.truncated_ = max_rank < D
  49:         eigenvalues = eigenvalues[:max_rank]
  50:         eigenvectors = eigenvectors[:, :max_rank]
  51: 
  52:         if self.n_components is not None:
  53:             r = min(self.n_components, max_rank)
  54:             eigenvalues = eigenvalues[:r]
  55:             eigenvectors = eigenvectors[:, :r]
  56:         else:
  57:             r = max_rank
  58: 
  59:         self.used_components_ = r
  60: 
  61:         # Filter out invalid (non-positive) eigenvalues before whitening
  62:         # --------------------------------------------------------------
  63:         # In theory, covariance matrices are positive semi-definite, so all eigenvalues λ ≥ 0.
  64:         # However, in practice you can get small *negative* eigenvalues due to:
  65:         #   • floating-point rounding errors (especially in float32 / float16),
  66:         #   • tiny asymmetry in C = XᵀX / (N−1) if it isn’t perfectly symmetrized,
  67:         #   • accumulated precision loss when using mixed-precision or AMP (automatic mixed precision),
  68:         #   • or extremely small numerical noise in ill-conditioned data.
  69:         #
  70:         # If we try to take 1/√λ for λ ≤ 0, we’ll get NaN or Inf values in the whitening matrix.
  71:         # To prevent this, we mask out all eigenvalues that are zero or negative before inversion.
  72:         # Most of the time this won’t happen, but it’s a safeguard for rare edge cases.
  73: 
  74:         valid_mask = eigenvalues > 0
  75:         if not torch.any(valid_mask):
  76:             raise ValueError("All eigenvalues are too small or non-positive.")
  77: 
  78:         # Keep only stable eigenvectors/values
  79:         eigenvalues = eigenvalues[valid_mask]
  80:         eigenvectors = eigenvectors[:, valid_mask]
  81: 
  82: 
  83:         self.eigenvalues_ = eigenvalues
  84:         self.eigenvectors_ = eigenvectors
  85:         diag_mat = torch.diag(1.0 / torch.sqrt(eigenvalues + 1e-5))
  86: 
  87:         self.whitening_matrix_ = eigenvectors @ diag_mat
  88: 
  89:         # Add again the mean to X
  90:         X.add_(self.mean_)  # in-place to save memory [Here, we added back the mean]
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

#### `src/stall.py:270-313`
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
 303: 
 304:         return {
 305:             "embs": embs,
 306:             "spat_ll": spat_ll,
 307:             "temp_ll": temp_ll,
 308:             "spat_ll_agg": spat_agg,
 309:             "temp_ll_agg": temp_agg,
 310:             "spat_percentile": spat_pct,
 311:             "temp_percentile": temp_pct,
 312:             "final_score": 0.5 * (spat_pct + temp_pct),
 313:         }
```

#### `reports/scripts/evaluate_stall_plus_k.py:86-272`
```python
  86:     def __init__(self, params: dict, reg_eps: float = 1e-4, tau_motion: float = 0.05) -> None:
  87:         self.W_s = params["W_spat"].astype(np.float32)
  88:         self.mu_s = params["mu_spat"].astype(np.float32)
  89:         self.W_t = params["W_temp"].astype(np.float32)
  90:         self.mu_t = params["mu_temp"].astype(np.float32)
  91:         self.calib_s = np.sort(np.max(params["calib_ll_spat"], axis=1))
  92:         self.calib_t = np.sort(np.min(params["calib_ll_temp"], axis=1))
  93:         self.reg_eps = float(reg_eps)
  94:         self.tau_motion = float(tau_motion)
  95: 
  96:         # Eigenvalues & descending ordering directly from W_s, W_t (exact up to 1.6e-6)
  97:         self.lam_s = 1.0 / np.sum(self.W_s.astype(np.float64) ** 2, axis=0)
  98:         self.ord_s = np.argsort(-self.lam_s)
  99:         self.lam_s_desc = self.lam_s[self.ord_s]
 100:         self.lam_t = 1.0 / np.sum(self.W_t.astype(np.float64) ** 2, axis=0)
 101:         self.ord_t = np.argsort(-self.lam_t)
 102:         self.lam_t_desc = self.lam_t[self.ord_t]
 103: 
 104:         # Precompute ShrinkLog weight vectors aligned to raw W_s / W_t columns (drop_cliff=True -> top 1021 PCs)
 105:         self.shrink_ws = {}
 106:         self.shrink_wt = {}
 107:         for sname, gs, gt in SHRINK_CONFIGS:
 108:             ws_raw = np.zeros(1024, dtype=np.float64)
 109:             keep_s = self.ord_s[:1021]
 110:             ws_raw[keep_s] = self.lam_s[keep_s] / (self.lam_s[keep_s] + gs)
 111:             ws_raw /= float(np.sum(ws_raw[keep_s]))
 112:             self.shrink_ws[sname] = ws_raw.astype(np.float32)
 113: 
 114:             wt_raw = np.zeros(1023, dtype=np.float64)
 115:             keep_t = self.ord_t[:1021]
 116:             wt_raw[keep_t] = self.lam_t[keep_t] / (self.lam_t[keep_t] + gt)
 117:             wt_raw /= float(np.sum(wt_raw[keep_t]))
 118:             self.shrink_wt[sname] = wt_raw.astype(np.float32)
 119: 
 120:     def extract_all_base(self, embs: np.ndarray, need_ll: bool = False) -> dict[str, np.ndarray]:
 121:         """Single fast pass computing STALL branches, ShrinkLog energies, and 4D kinematics."""
 122:         # Spatial whitening
 123:         ys = mm3(embs - self.mu_s, self.W_s)
 124:         ys2 = ys ** 2
 125:         s_ll = -0.5 * (1024 * np.log(2 * np.pi) + np.sum(ys2, axis=-1))
 126:         s_pct = np.searchsorted(self.calib_s, np.max(s_ll, axis=1), side="right") / len(self.calib_s)
 127: 
 128:         # Temporal differences & kinematics
 129:         diffs = embs[:, 1:, :] - embs[:, :-1, :]
 130:         norms = np.linalg.norm(diffs, axis=-1)
 131:         zero_mask = norms < 1e-6
 132:         zero_frac = np.mean(zero_mask, axis=1)
 133:         safe_n = np.where(zero_mask, 1.0, norms)
 134:         u = (diffs / safe_n[..., None]).astype(np.float32)
 135:         u[zero_mask] = 0.0
 136: 
 137:         yt = mm3(u - self.mu_t, self.W_t)
 138:         t_ll = -0.5 * (1023 * np.log(2 * np.pi) + np.sum(yt ** 2, axis=-1))
 139:         t_ll_off = t_ll.copy()
 140:         t_ll_off[zero_mask] = np.inf
 141:         t_pct_off = np.searchsorted(self.calib_t, np.min(t_ll_off, axis=1), side="right") / len(self.calib_t)
 142:         t_pct_safe = np.where(zero_frac >= 0.999, 0.0, t_pct_off * (1.0 - zero_frac))
 143: 
 144:         # Damped temporal projection for ShrinkLog / ShrinkPct
 145:         dn_damp = (diffs / np.sqrt(norms[..., None] ** 2 + self.tau_motion ** 2)).astype(np.float32)
 146:         yt_damp2 = mm3(dn_damp - self.mu_t, self.W_t) ** 2
 147: 
 148:         shrink_scores = {}
 149:         shrink_s_best = {}
 150:         shrink_t_worst = {}
 151:         for sname, _, _ in SHRINK_CONFIGS:
 152:             es = mm3(ys2, self.shrink_ws[sname][:, None])[..., 0]
 153:             et = mm3(yt_damp2, self.shrink_wt[sname][:, None])[..., 0]
 154:             s_clip = np.min(es, axis=1)
 155:             t_clip = np.max(et, axis=1)
 156:             shrink_scores[sname] = (-0.5 * np.log(s_clip + 1e-8) - 0.5 * np.log(t_clip + 1e-8)).astype(np.float64)
 157:             if sname == "ShrinkLog_2e-2_1e-3":
 158:                 shrink_s_best[sname] = (-s_clip).astype(np.float64)
 159:                 shrink_t_worst[sname] = (-t_clip).astype(np.float64)
 160: 
 161:         # Unnormalized 4D kinematics
 162:         med_step = np.median(norms, axis=1)
 163:         mean_step = np.mean(norms, axis=1)
 164:         step_cv = np.std(norms, axis=1) / np.maximum(mean_step, 1e-8)
 165:         dir_cos = np.sum(u[:, 1:, :] * u[:, :-1, :], axis=-1)
 166:         valid_p = (~zero_mask[:, 1:]) & (~zero_mask[:, :-1])
 167:         dir_coh = np.where(
 168:             valid_p.sum(axis=1) > 0,
 169:             np.sum(np.where(valid_p, dir_cos, 0.0), axis=1) / np.maximum(valid_p.sum(axis=1), 1),
 170:             1.0,
 171:         )
 172:         spread = np.mean(np.linalg.norm(embs - embs.mean(axis=1, keepdims=True), axis=-1), axis=1)
 173:         kmat = np.column_stack([np.log1p(med_step), dir_coh, np.log1p(step_cv), np.log1p(spread)]).astype(np.float64)
 174: 
 175:         out = {
 176:             "s_pct": s_pct.astype(np.float64),
 177:             "t_pct_off": t_pct_off.astype(np.float64),
 178:             "t_pct_safe": t_pct_safe.astype(np.float64),
 179:             "stall_off": (0.5 * (s_pct + t_pct_off)).astype(np.float64),
 180:             "stall_safe": (0.5 * (s_pct + t_pct_safe)).astype(np.float64),
 181:             "zero_frac": zero_frac.astype(np.float64),
 182:             "med_step": med_step.astype(np.float64),
 183:             "dir_coh": dir_coh.astype(np.float64),
 184:             "step_cv": step_cv.astype(np.float64),
 185:             "spread": spread.astype(np.float64),
 186:             "kmat": kmat,
 187:             "shrink_s_best_2e2": shrink_s_best["ShrinkLog_2e-2_1e-3"],
 188:             "shrink_t_worst_2e2": shrink_t_worst["ShrinkLog_2e-2_1e-3"],
 189:         }
 190:         for sname, arr in shrink_scores.items():
 191:             out[sname] = arr
 192:         if need_ll:
 193:             out["s_ll"] = s_ll
 194:             out["t_ll_off"] = t_ll_off
 195:         return out
 196: 
 197:     def fit_two_sided_4d(self, kmat_real: np.ndarray) -> dict:
 198:         mu = np.mean(kmat_real, axis=0)
 199:         cov = np.cov(kmat_real.T) + self.reg_eps * np.eye(kmat_real.shape[1])
 200:         eigvals = np.linalg.eigvalsh(cov)
 201:         inv_cov = np.linalg.inv(cov)
 202:         d2_tr = np.einsum("ij,jk,ik->i", kmat_real - mu, inv_cov, kmat_real - mu)
 203:         return {
 204:             "mu": mu,
 205:             "inv_cov": inv_cov,
 206:             "cond": float(eigvals.max() / max(eigvals.min(), 1e-12)),
 207:             "calib_sorted": np.sort(-d2_tr),
 208:         }
 209: 
 210:     @staticmethod
 211:     def score_two_sided_4d(fit: dict, kmat: np.ndarray, zero_frac: np.ndarray) -> np.ndarray:
 212:         diff = kmat - fit["mu"]
 213:         d2 = np.einsum("ij,jk,ik->i", diff, fit["inv_cov"], diff)
 214:         pct = np.searchsorted(fit["calib_sorted"], -d2, side="right") / len(fit["calib_sorted"])
 215:         return np.where(zero_frac >= 0.5, 0.0, pct)
 216: 
 217:     @staticmethod
 218:     def fit_one_sided_3d(kmat_real: np.ndarray, zero_frac_real: np.ndarray, weights=(0.45, 0.40, 0.15)) -> dict:
 219:         """Exact hand-picked-sign one-sided kinematic composite (+step, -dir_coh, +step_cv)."""
 220:         # Columns of kmat: 0=log1p(med_step), 1=dir_coh, 2=log1p(step_cv)
 221:         signs = np.array([+1.0, -1.0, +1.0], dtype=np.float64)
 222:         wts = np.array(weights, dtype=np.float64)
 223:         X = kmat_real[:, :3]
 224:         meds = np.median(X, axis=0)
 225:         iqrs = np.maximum(np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0), 1e-6)
 226:         raw_tr = np.sum(wts[None, :] * np.clip(signs[None, :] * (X - meds[None, :]) / iqrs[None, :], -3.5, 3.5), axis=1)
 227:         raw_tr = np.where(zero_frac_real >= 0.5, -10.0, raw_tr - 3.0 * zero_frac_real)
 228:         return {"meds": meds, "iqrs": iqrs, "signs": signs, "wts": wts, "calib_sorted": np.sort(raw_tr)}
 229: 
 230:     @staticmethod
 231:     def score_one_sided_3d(fit: dict, kmat: np.ndarray, zero_frac: np.ndarray) -> np.ndarray:
 232:         X = kmat[:, :3]
 233:         raw = np.sum(
 234:             fit["wts"][None, :] * np.clip(fit["signs"][None, :] * (X - fit["meds"][None, :]) / fit["iqrs"][None, :], -3.5, 3.5),
 235:             axis=1,
 236:         )
 237:         raw = np.where(zero_frac >= 0.5, -10.0, raw - 3.0 * zero_frac)
 238:         pct = np.searchsorted(fit["calib_sorted"], raw, side="right") / len(fit["calib_sorted"])
 239:         return np.where(zero_frac >= 0.5, 0.0, pct)
 240: 
 241:     @staticmethod
 242:     def combine(stall_safe: np.ndarray, k_pct: np.ndarray, zero_frac: np.ndarray, beta: float) -> np.ndarray:
 243:         return np.where(zero_frac >= 0.5, 0.0, (1.0 - beta) * stall_safe + beta * k_pct)
 244: 
 245: 
 246: def paired_bootstrap_delta_auc(real_a, fake_a, real_b, fake_b, B: int = 1000, seed: int = 42) -> dict:
 247:     y = np.r_[np.ones(len(real_a)), np.zeros(len(fake_a))]
 248:     auc_a = float(roc_auc_score(y, np.r_[real_a, fake_a]))
 249:     auc_b = float(roc_auc_score(y, np.r_[real_b, fake_b]))
 250:     rng = np.random.RandomState(seed)
 251:     nr, nf = len(real_a), len(fake_a)
 252:     deltas = np.empty(B, dtype=np.float64)
 253:     for b in range(B):
 254:         ir = rng.randint(0, nr, size=nr)
 255:         ifk = rng.randint(0, nf, size=nf)
 256:         deltas[b] = roc_auc_score(y, np.r_[real_b[ir], fake_b[ifk]]) - roc_auc_score(y, np.r_[real_a[ir], fake_a[ifk]])
 257:     p_two = float(2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0)))
 258:     return {
 259:         "auc_a": auc_a,
 260:         "auc_b": auc_b,
 261:         "delta": auc_b - auc_a,
 262:         "delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
 263:         "p_bootstrap": p_two,
 264:     }
 265: 
 266: 
 267: def make_shrink_pct(s_real, t_real, s_te, t_te, zf_te):
 268:     cs = np.sort(s_real)
 269:     ct = np.sort(t_real)
 270:     ps = np.searchsorted(cs, s_te, side="right") / len(cs)
 271:     pt = np.searchsorted(ct, t_te, side="right") / len(ct)
 272:     return np.where(zf_te >= 0.5, 0.0, 0.5 * (ps + pt))
```

#### `reports/scripts/evaluate_stall_plus_k.py:289-305`
```python
 289:     V_tail = (bench.W_s[:, bench.ord_s[768:]] * np.sqrt(bench.lam_s[bench.ord_s[768:]]).astype(np.float32)[None, :]).astype(np.float32)
 290:     fk_e = embs_cgv[idx_fk]
 291:     embs_d50 = (fk_e - 0.5 * mm3(mm3(fk_e - bench.mu_s[None, None, :], V_tail), V_tail.T)).astype(np.float32)
 292:     embs_d100 = (fk_e - 1.0 * mm3(mm3(fk_e - bench.mu_s[None, None, :], V_tail), V_tail.T)).astype(np.float32)
 293:     embs_frz = np.repeat(fk_e[:, :1, :], 16, axis=1)
 294:     D_d50 = bench.extract_all_base(embs_d50)
 295:     D_d100 = bench.extract_all_base(embs_d100)
 296:     D_frz = bench.extract_all_base(embs_frz)
 297: 
 298:     # Synthetic static-real stress tests on genuine MSVD real clips (1,698)
 299:     real_e = embs_cgv[idx_m]
 300:     embs_real_freeze = np.repeat(real_e[:, :1, :], 16, axis=1)
 301:     embs_real_tripod15 = (real_e[:, :1, :] + 0.15 * (real_e - real_e[:, :1, :])).astype(np.float32)
 302:     embs_real_tripod30 = (real_e[:, :1, :] + 0.30 * (real_e - real_e[:, :1, :])).astype(np.float32)
 303:     D_rfrz = bench.extract_all_base(embs_real_freeze)
 304:     D_rtrip15 = bench.extract_all_base(embs_real_tripod15)
 305:     D_rtrip30 = bench.extract_all_base(embs_real_tripod30)
```

#### `reports/scripts/analyze_branch1_stats.py:44-87`
```python
  44: def wilson_ci(k: int, n: int, z: float = 1.95996398454) -> tuple[float, float]:
  45:     if n == 0:
  46:         return (0.0, 1.0)
  47:     p = k / n
  48:     denom = 1.0 + z * z / n
  49:     center = (p + z * z / (2.0 * n)) / denom
  50:     half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
  51:     return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)
  52: 
  53: 
  54: def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
  55:     """Exact Cliff's delta effect size in [-1, 1]: P(X > Y) - P(X < Y)."""
  56:     u, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
  57:     return float(2.0 * u / (len(x) * len(y)) - 1.0)
  58: 
  59: 
  60: def bootstrap_auc_ap(
  61:     real_sc: np.ndarray, fake_sc: np.ndarray, n_boot: int = 2000, seed: int = 42
  62: ) -> dict:
  63:     """Stratified bootstrap 95% CI for ROC AUC and Average Precision."""
  64:     y = np.r_[np.ones(len(real_sc), dtype=np.int8), np.zeros(len(fake_sc), dtype=np.int8)]
  65:     s = np.r_[real_sc, fake_sc]
  66:     auc0 = float(roc_auc_score(y, s))
  67:     ap_r0 = float(average_precision_score(y, s))
  68:     ap_f0 = float(average_precision_score(1 - y, -s))
  69: 
  70:     rng = np.random.RandomState(seed)
  71:     nr, nf = len(real_sc), len(fake_sc)
  72:     aucs = np.empty(n_boot, dtype=np.float64)
  73:     aps_r = np.empty(n_boot, dtype=np.float64)
  74:     for b in range(n_boot):
  75:         ir = rng.randint(0, nr, size=nr)
  76:         ifk = rng.randint(0, nf, size=nf)
  77:         sb = np.r_[real_sc[ir], fake_sc[ifk]]
  78:         aucs[b] = roc_auc_score(y, sb)
  79:         aps_r[b] = average_precision_score(y, sb)
  80: 
  81:     return {
  82:         "auc": auc0,
  83:         "auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
  84:         "ap_real_pos": ap_r0,
  85:         "ap_real_ci95": [float(np.percentile(aps_r, 2.5)), float(np.percentile(aps_r, 97.5))],
  86:         "ap_fake_pos": ap_f0,
  87:     }
```

#### `reports/scripts/analyze_branch2_stats.py:70-83`
```python
  70: def fnr_block(scores: np.ndarray, thr: float) -> dict:
  71:     k = int(np.sum(scores >= thr))
  72:     n = int(len(scores))
  73:     lo, hi = wilson_ci(k, n)
  74:     return {"k": k, "n": n, "pct": float(100.0 * k / n), "ci95": [lo, hi]}
  75: 
  76: 
  77: def fnr_at_fixed_real_fpr(real_scores: np.ndarray, fake_scores: np.ndarray, target_fpr: float) -> dict:
  78:     tau = float(np.quantile(real_scores, target_fpr))
  79:     actual_real_fpr = float(100.0 * np.mean(real_scores < tau))
  80:     fb = fnr_block(fake_scores, tau)
  81:     fb["threshold"] = tau
  82:     fb["actual_real_fpr_pct"] = actual_real_fpr
  83:     return fb
```

### 4. Experimental Setup & Raw Results

**Environment & Hardware (Scoring/Analysis Runtime):**
- OS: `Windows-11-10.0.22631-SP0` | CPU: `Intel64 Family 6 Model 186 Stepping 2` (16 logical cores) | Python: `3.12.10`
- Libraries: `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `pandas 3.1.1`, `torch 2.14.1+cu126`, `matplotlib 3.11.2`.
- Backbone: `dinov3_vitl16` (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`), `float32`, resize `224x224`, 8 FPS, 2-second window (16 frames), `seed=42`.
- Frozen VATEX Parameters (`precomputed/stall_params_vatex_dino_v3.npz`): `mu_spat (1024,)`, `W_spat (1024,1024)` (`cond=753.2`), `calib_ll_spat (33976,16)`, `mu_temp (1024,)`, `W_temp (1024,1023)` (`cond=26.3`), `calib_ll_temp (33976,15)`. Reconstructed $V_{\text{spat}}$ orthogonality `max_err = 1.635e-6`. ComGenVid baseline reproduction `max_abs_diff = 0.00`.

**Datasets & Splits (Total Evaluated Clips = 34,004 + 33,976 VATEX Calibration):**
- **Branch 1 Real Bundle (`N=453` kept from 475 screened; 22 exclusions logged in `excluded_clips.json`):** `Doi_Chung_UCF101` (119; 1 `<2s`), `Mua_Roi` (39, YouTube `<2022-01-01`; 2 removed), `Quang_Hoc_Duoi_Nuoc` (128, WebUOT-238; 1 `<2s` + 6 CGI/game/UI removed), `Phan_Chieu_Mat_Nuoc` (45, YouTube `<2022-01-01`; 7 removed), `Quang_Hoc_Noi_Soi` (122, EndoSCOP-V; 5 `<2s`). `Pooled_3_Optical = 295`.
- **ComGenVid (`N=5,098`):** `MSVD` real (1,698), `Sora` AI (1,700), `VEO3` AI (1,700).
- **VideoFeedback (`N=28,453`):** Real `DiDeMo + Panda70M` (4,080) + 10 AI generators (`N=24,373`): `AnimateDiff` (992), `Fast-SVD` (959), `LVDM` (2,973), `LaVie-base` (2,789), `ModelScope` (3,772), `Pika` (1,906), `SoRA-Clip` (898), `Text2Video-Zero` (4,519), `VideoCrafter2` (3,543), `ZeroScope-576w` (2,022).

**Hyperparameters & Protocols:**
- Fixed Baseline Cutoffs: ComGenVid `tau_youden = 0.090299`, `tau_cgv_bal = 0.163763`, `tau_strict = 0.0500`, `msvd_fpr10 = 0.037999`, `msvd_fpr05 = 0.019745`; VideoFeedback `vf_fpr10 = 0.025371`, `vf_fpr05 = 0.015156`.
- `STALL+K` Calibration: 5-fold OOF (`KFold(n_splits=5, shuffle=True, random_state=42)`) on MSVD real (`N=1,698`, 4D covariance `cond=75.43`); blind transfer to Branch 1, VideoFeedback, and attacks. Reverse-blind check: 4D Gaussian fitted on VideoFeedback Real (`N=4,080`, `cond=65.77`), 5-fold OOF on VF Real, blind on ComGenVid & Branch 1.
- `reg_eps = 1e-4`, `tau_motion = 0.05`, `ShrinkLog (gs, gt) in {(0.0,0.0), (2e-2,1e-3), (5e-2,2e-3)}` keeping top 1,021 PCs; `OneSided weights=(0.45, 0.40, 0.15)` clipped to `[-3.5, 3.5]`; `beta in {0.10, 0.15, 0.20, 0.25, 0.33, 1.00}`; bootstrap `B=2000` (B1/B2), `B=1000` (paired CGV/B1/attacks), `B=500` (paired VF), `seed=42`.

#### Raw Table 4.1: Branch 1 Real-to-AI Results (vs. 3,400 Sora + VEO3)

| Domain | N | Med Final (S / T) | FPR <0.0903 [95% CI] | FPR <0.1638 [95% CI] | ROC AUC Total (S / T) | MWU vs MSVD (p, Cliff's delta) | S/T PC 769-1024(3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UCF101 | 119 | 0.402 (0.272/0.454) | 4.2% [1.8-9.5] | 19.3% [13.2-27.3] | 0.9386 (0.937/0.906) | 4.92e-8, +0.299 | 1.039 / 1.328 |
| Stage Puppetry | 39 | 0.300 (0.174/0.365) | 17.9% [9.0-32.7] | 28.2% [16.5-43.8] | 0.9002 (0.908/0.872) | 0.346, +0.088 | 1.322 / 1.337 |
| MSVD (Ref) | 1,698 | 0.240 (0.184/0.264) | 21.3% [19.4-23.3] | 35.5% [33.3-37.8] | 0.8525 (0.840/0.820) | - | 1.408 / 1.440 |
| Underwater | 128 | 0.098 (0.008/0.173) | 47.7% [39.2-56.3] | 75.8% [67.7-82.4] | 0.7456 (0.436/0.782) | 2.90e-19, -0.475 | 2.571 / 1.430 |
| Water Refl. | 45 | 0.040 (0.033/0.026) | 84.4% [71.2-92.3] | 93.3% [82.1-97.7] | 0.5385 (0.649/0.435) | 7.45e-17, -0.727 | 2.389 / 2.163 |
| Endoscopy | 122 | 0.014 (0.005/0.021) | 100.0% [96.9-100] | 100.0% [96.9-100] | 0.3059 (0.328/0.365) | 7.78e-65, -0.920 | 2.925 / 2.349 |
| Pooled Optical | 295 | 0.034 (0.007/0.043) | 74.9% [69.7-79.5] | 88.5% [84.3-91.6] | 0.5322 (0.424/0.557) | 9.15e-82, -0.698 | - |

- **Branch 1 Confound & Mechanism Logs (`N=453`):**
  - HD (>= 720p) FPR@0.0903: Puppetry 16.0% (`n=25`), Underwater 60.4% (`n=91`), Water Refl. 85.3% (`n=34`), Endoscopy 100.0% (`n=122`).
  - Bright (`mean_luma >= 90`) FPR@0.0903: UCF101 4.7% (`n=64`, luma 116.5), Puppetry 10.5% (`n=19`, 110.2), Underwater 34.9% (`n=63`, 112.6), Water Refl. 83.9% (`n=31`, 127.7), Endoscopy 100.0% (`n=93`, 99.8).
  - Nested OLS rank-regression (`log(pixels), mean_luma, fps, frame_spread` -> `+Domain`): `R^2: 0.4213 -> 0.5662`, `delta_R^2 = +0.1449`, `F = 37.08`, `p < 1e-16`.
  - 2nd-min temporal rescue rate from `temp_pct < 0.05`: `0.0%` across all 4 non-UCF101 domains (vs. `2.55%` on MSVD).
  - Tail rank correlation (`N=453`): Spatial PC 769-1024 vs `spat_pct` `rho = -0.9744` (`p = 2.66e-294`); Temporal PC 769-1023 vs `temp_pct` `rho = -0.9443` (`p = 9.60e-220`).
  - Single-band Spatial PCA ROC AUC on `Pooled_3_Optical`: PC 1-64 `0.447`, 65-128 `0.402`, 129-256 `0.256`, 257-512 `0.382`, 513-768 `0.404`, 769-1024 `0.504`.

#### Raw Table 4.2: Branch 2 AI-to-Real Results & White-Box Ablations

| Generator / Suite | N | FNR @0.0903 | FNR @10% FPR | FNR @5% FPR | >= 0.240 | ROC AUC (Total / S / T) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Sora (CGV) | 1,700 | 25.8% (438) | 48.9% (831) | 65.4% (1,111) | 7.3% (124) | 0.8402 (0.816 / 0.816) |
| VEO3 (CGV) | 1,700 | 20.5% (349) | 41.6% (707) | 59.5% (1,011) | 5.5% (94) | 0.8647 (0.863 / 0.825) |
| Pooled CGV AI | 3,400 | 23.1% (787) | 45.2% (1,538) | 62.4% (2,122) | 6.4% (218) | 0.8525 (0.840 / 0.820) |
| Pooled VF AI (10 models) | 24,373 | 16.7% (4,070) | 47.8% (11,651) | 63.5% (15,477) | 3.9% (945) | 0.8470 (0.786 / 0.853) |

- **Archetypes (`>=0.0903`):** VEO3 (`n=349`): Type A (`S<0.05`) `47.6%` (`S<0.01`: `10.3%`), Type B (`T<0.05`) `0.9%`, C2 `34.4%`, C1 (`S,T>=0.15`) `17.2%`. Sora (`n=438`): Type A `31.7%` (`S<0.01`: `5.5%`), Type B `3.2%`, C2 `42.9%`, C1 `22.1%`.
- **Counterfactual Branch Fusion (CGV AUC | Sora/VEO3 FNR@5% | Sora/VEO3 FNR@10% | VF AUC | Opt AUC):**
  - `0.5(S+T)`: `0.8525 | 65.4/59.5% | 48.9/41.6% | 0.8470 | 0.5322`
  - `Fisher`: `0.8531 | 76.9/68.4% | 52.9/42.3% | 0.8372 | 0.4898`
  - `Geometric`: `0.8527 | 77.2/68.6% | 52.9/42.3% | 0.8368 | 0.4888`
  - `Harmonic`: `0.8484 | 83.9/76.4% | 55.2/44.6% | 0.8250 | 0.4517`
  - `Min(S,T)`: `0.8448 | 85.2/77.2% | 59.9/48.7% | 0.8166 | 0.4425`
- **VATEX-Recalibrated Pooling (CGV AUC | FNR@10%):** `max/min` `0.8525 | 45.2%`, `q75/min` `0.8457 | 47.2%`, `mean/min` `0.8404 | 47.6%`, `median/min` `0.8399 | 47.9%`, `min/min` `0.8267 | 52.8%`, `max/2nd-min` `0.8456 | 48.8%`, `max/mean` `0.8321 | 54.6%`, `mean/mean` `0.8212 | 57.4%`.
- **Residual Kinematic ROC AUC on Evaders vs. MSVD:** VEO3 `>=0.0903` (`n=349`): `dir_coh` `0.688` (`p=1.74e-28`; `>=0.240`: `0.640`), `med_step` `0.674` (`p=1.26e-24`), `spread` `0.644` (`p=2.39e-17`). Sora `>=0.0903` (`n=438`): `step_cv` `0.599` (`p=1.63e-10`; `>=0.240`: `0.615`). Sora aspect ratio Kruskal-Wallis: `H=1.29, p=0.524`.
- **1s Half-Window Split (3,400 Frontier):** Disagreement `12.4%` (Sora `12.9%`, VEO3 `11.8%`); best-of-2-halves FNR `31.4%` (flipped caught `11.4%`).
- **White-Box Spatial Tail Damping (3,400 AI vs. MSVD):** `PC 897-1024, alpha=0.5` (`cos=0.9961`): FNR@0.09 `50.9%`, AUC `0.7158`; `PC 769-1024, alpha=0.5` (`cos=0.9896`): FNR@0.09 `77.4%`, AUC `0.5545` (S `0.693` / T `0.441`); `PC 769-1024, alpha=0.0` (`cos=0.9566`): FNR@0.09 `95.8%`, AUC `0.4006` (S `0.600` / T `0.268`); `PC 513-1024, alpha=0.5` (`cos=0.9711`): FNR@0.09 `98.2%`, AUC `0.2752`.

#### Raw Table 4.3: 34,004-Video Comparative Benchmark (`reports/data/improvement_validation_results.json`)

| Config (MSVD Real Calib) | CGV AUC (FNR@10 / @5%) | VF Blind AUC (FNR@10%) | Pup AUC (FPR@10%) | Opt / End AUC (End FPR@10%) | Damp50 / Frz AUC | 1s Disag. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official_STALL | 0.8525 (45.2 / 62.4%) | 0.8470 (47.8%) | 0.9002 (2.6%) | 0.532 / 0.306 (91.8%) | 0.555 / 0.182 | 12.4% |
| STALL_FrozenPatch_Only | 0.8519 (45.6 / 62.7%) | 0.8472 (47.8%) | 0.9002 (2.6%) | 0.532 / 0.306 (91.8%) | 0.554 / 1.000 | 12.4% |
| ShrinkLog_0_0 | 0.8521 (52.0 / 77.6%) | 0.8130 (62.0%) | 0.9163 (0.0%) | 0.467 / 0.332 (79.5%) | 0.650 / 0.000 | 5.4% |
| ShrinkLog_2e-2_1e-3 | 0.8357 (60.9 / 84.2%) | 0.7705 (75.1%) | 0.9103 (0.0%) | 0.417 / 0.304 (75.4%) | 0.716 / 0.000 | 5.4% |
| ShrinkLog_5e-2_2e-3 | 0.8282 (63.0 / 85.9%) | 0.7506 (79.9%) | 0.9098 (0.0%) | 0.398 / 0.290 (74.6%) | 0.731 / 0.000 | 5.2% |
| ShrinkPct_2e-2_1e-3 | 0.8329 (55.3 / 76.4%) | 0.7810 (67.7%) | 0.8980 (2.6%) | 0.481 / 0.304 (83.6%) | 0.673 / 1.000 | 11.4% |
| OneSided_beta015 | 0.8715 (36.8 / 50.4%) | 0.7536 (71.9%) | 0.8779 (10.3%) | 0.667 / 0.570 (56.6%) | 0.624 / 1.000 | 13.9% |
| OneSided_beta020 | 0.8705 (37.4 / 51.3%) | 0.7262 (72.9%) | 0.8692 (12.8%) | 0.683 / 0.607 (48.4%) | 0.646 / 1.000 | 14.2% |
| OneSided_beta033 | 0.8610 (38.4 / 52.5%) | 0.6589 (75.5%) | 0.8476 (15.4%) | 0.710 / 0.671 (34.4%) | 0.694 / 1.000 | 17.4% |
| OneSided_Kin_Only | 0.7569 (59.1 / 73.1%) | 0.4092 (88.2%) | 0.7267 (7.7%) | 0.742 / 0.772 (5.7%) | 0.769 / 1.000 | 23.8% |
| TwoSided_beta010 | 0.8628 (39.7 / 53.0%) | 0.8527 (49.5%) | 0.9068 (5.1%) | 0.607 / 0.475 (60.7%) | 0.589 / 1.000 | 14.2% |
| TwoSided_beta015 | 0.8593 (39.4 / 53.6%) | 0.8491 (50.2%) | 0.9060 (5.1%) | 0.620 / 0.511 (51.6%) | 0.605 / 1.000 | 14.2% |
| TwoSided_beta020 | 0.8534 (41.1 / 55.3%) | 0.8439 (51.4%) | 0.9037 (5.1%) | 0.628 / 0.538 (49.2%) | 0.620 / 1.000 | 17.1% |
| TwoSided_beta025 | 0.8453 (42.9 / 57.2%) | 0.8374 (51.7%) | 0.8985 (5.1%) | 0.633 / 0.559 (45.9%) | 0.633 / 1.000 | 22.6% |
| TwoSided_beta033 | 0.8287 (46.0 / 59.1%) | 0.8247 (53.0%) | 0.8886 (2.6%) | 0.639 / 0.583 (40.2%) | 0.651 / 1.000 | 25.4% |
| TwoSided_Kin_4D_Only | 0.6638 (74.3 / 85.6%) | 0.6972 (67.8%) | 0.7270 (7.7%) | 0.654 / 0.661 (13.1%) | 0.673 / 1.000 | 29.1% |

- **Paired Bootstrap Delta AUC (`TwoSided_beta015` vs. `Official_STALL`):** CGV `+0.0069 [+0.0007, +0.0133]` (`p=0.026`), VEO3 `+0.0157 [+0.0093, +0.0222]` (`p<0.001`), Pooled Opt `+0.0873 [+0.0630, +0.1120]` (`p<0.001`), Endoscopy `+0.2055 [+0.1591, +0.2506]` (`p<0.001`), Puppetry `+0.0059 [-0.0170, +0.0224]` (`p=0.486`), Damp50 `+0.0506 [+0.0452, +0.0560]` (`p<0.001`), VF Pooled `+0.0021 [-0.0022, +0.0060]` (`p=0.420`).
- **Paired Bootstrap Delta AUC (`TwoSided_beta015` vs. `OneSided_beta015`):** CGV `-0.0121 [-0.0176, -0.0060]` (`p<0.001`), Pooled Opt `-0.0470 [-0.0719, -0.0225]` (`p<0.001`), Puppetry `+0.0281 [+0.0066, +0.0487]` (`p=0.012`), VF Pooled `+0.0955 [+0.0898, +0.1014]` (`p<0.001`).
- **Reverse-Blind Calibration Swap (Calibrated on 4,080 DiDeMo+Panda70M Real, Blind on CGV & B1):**
  - `beta=0.15`: CGV_blind `0.8531` (VEO3 `0.8742`, FNR@10 `41.4%`, @5 `54.8%`), Opt_blind `0.603` (End `0.474`, End_FPR10 `59.0%`, Pup `0.908`), VF_oof `0.8541` (FNR@10 `47.9%`), Damp50 `0.596`.
  - `beta=0.20`: CGV_blind `0.8450` (FNR@10 `43.3%`, @5 `56.6%`), Opt_blind `0.610` (End `0.499`, End_FPR10 `54.9%`, Pup `0.907`), VF_oof `0.8496` (FNR@10 `48.8%`), Damp50 `0.608`.

#### Raw Table 4.4: All 10 Blind VideoFeedback Generators (vs. 4,080 Real) & Static-Real Risk Audit

| VF Model (N) | Med `step / coh / cv` | Off AUC (FNR@10) | 1S(0.15) AUC (delta; FNR@10) | 2S(0.15) AUC (delta; FNR@10) | 1S / 2S Alone |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ZeroScope-576w (2,022) | 4.67 / -0.31 / 0.52 | 0.7872 (67.7%) | 0.6550 (-0.1322; 96.8%) | 0.8607 (+0.0735; 44.4%) | 0.215 / 0.839 |
| Text2Video-Zero (4,519) | 6.05 / -0.42 / 0.35 | 0.8363 (48.0%) | 0.6320 (-0.2043; 97.3%) | 0.8863 (+0.0500; 34.2%) | 0.085 / 0.849 |
| VideoCrafter2 (3,543) | 1.74 / -0.22 / 0.53 | 0.9373 (20.5%) | 0.9270 (-0.0104; 24.6%) | 0.9671 (+0.0298; 8.2%) | 0.752 / 0.904 |
| Pika (1,906) | 1.92 / -0.18 / 0.21 | 0.7977 (58.7%) | 0.8539 (+0.0562; 41.3%) | 0.8159 (+0.0181; 52.5%) | 0.832 / 0.701 |
| SoRA-Clip (898) | 2.83 / -0.22 / 0.41 | 0.8313 (48.6%) | 0.8163 (-0.0150; 53.2%) | 0.8321 (+0.0008; 55.1%) | 0.635 / 0.687 |
| LaVie-base (2,789) | 3.06 / -0.28 / 0.28 | 0.8235 (54.6%) | 0.7758 (-0.0477; 68.0%) | 0.8098 (-0.0137; 61.2%) | 0.514 / 0.619 |
| AnimateDiff (992) | 2.68 / -0.25 / 0.31 | 0.8460 (48.6%) | 0.8253 (-0.0207; 56.1%) | 0.8198 (-0.0261; 61.1%) | 0.619 / 0.596 |
| Fast-SVD (959) | 2.02 / -0.22 / 0.21 | 0.8841 (34.3%) | 0.8990 (+0.0149; 27.6%) | 0.8563 (-0.0278; 46.2%) | 0.779 / 0.639 |
| ModelScope (3,772) | 4.47 / -0.35 / 0.20 | 0.8219 (56.0%) | 0.6931 (-0.1288; 91.3%) | 0.7802 (-0.0417; 75.8%) | 0.266 / 0.526 |
| LVDM (2,973) | 5.20 / -0.36 / 0.22 | 0.8749 (46.6%) | 0.7005 (-0.1744; 96.6%) | 0.8021 (-0.0728; 80.7%) | 0.181 / 0.466 |

- **Natural `zero_frac` Audit:** Across 6,231 real clips: `9` (`0.144%`) have any zero step; `1` (`0.016%`, MSVD) has `zero_frac >= 0.50`. Across 27,773 AI clips: `565` (`2.034%`, all VF) have any zero step; `3` (`0.011%`) have `zero_frac >= 0.50`.
- **Static-Real / Slow-Camera Real FPR @10% Cutoff (`MSVD slow10% / slow5% | VF slow10% / slow5% | RealFreeze | Tripod15% | Tripod30%`):**
  - `Official_STALL`: `16.5% / 20.0% | 17.9% / 18.1% | 0.0% | 11.0% | 10.7%`
  - `STALL_FrozenPatch_Only`: `17.1% / 21.2% | 17.9% / 18.1% | 100.0% | 11.0% | 10.5%`
  - `ShrinkLog_2e-2_1e-3`: `14.1% / 16.5% | 17.2% / 18.6% | 0.0% | 11.1% | 9.8%`
  - `OneSided_beta015`: `30.6% / 35.3% | 42.2% / 49.5% | 100.0% | 25.9% | 21.7%`
  - `TwoSided_beta015`: `28.2% / 36.5% | 39.0% / 48.0% | 100.0% | 29.7% | 23.6%`
  - `TwoSided_Kin_4D_Only`: `29.4% / 43.5% | 48.0% / 67.6% | 100.0% | 96.8% | 53.9%`

### 5. Explicit Limitations & Unverified Elements

1. **Development-Set Selection Bias:** Although the 4D Gaussian parameters use zero AI labels, kinematic feature selection, One-Sided directional weights, and the fusion weight `beta=0.15` were chosen while inspecting ComGenVid (`N=5,098`). Only VideoFeedback (`N=28,453`) and Branch 1 (`N=453`) are strictly blind holdouts for `STALL+K`.
2. **Calibration Corpus Mismatch (`MSVD` vs. `VATEX`) `[UNVERIFIED]`:** `precomputed/stall_params_vatex_dino_v3.npz` omits the raw 33,976 VATEX embeddings, preventing direct VATEX calibration of the 4D kinematic density. Swapping calibration from MSVD (`N=1,698`) to DiDeMo+Panda70M (`N=4,080`) shifts ComGenVid AUC (`0.8593 -> 0.8531`) and VideoFeedback AUC (`0.8491 -> 0.8541`). Direct 33,976-clip VATEX kinematic calibration is `[UNVERIFIED]`.
3. **Per-Generator & Per-Domain Regressions:** Under `TwoSided_beta015`, 5 of 10 blind VideoFeedback generators drop in AUC (`LVDM -0.0728`, `ModelScope -0.0417`, `Fast-SVD -0.0278`, `AnimateDiff -0.0261`, `LaVie-base -0.0137`), pooled VF FNR@10% rises (`47.8% -> 50.2%`), Endoscopy FPR@10% remains `51.6%`, Underwater FPR@10% rises (`14.8% -> 19.5%`, AUC `0.7456 -> 0.7431`), and Stage Puppetry FPR@10% rises by 1 clip (`2.6% -> 5.1%`, `1/39 -> 2/39`).
4. **Static-Real & Slow-Camera False-Alarm Risk:** The `zero_frac >= 0.50` rule assigns `0.0` to `100.0%` of synthetic exact-freeze real clips; slow real clips (`MSVD`/`VF` slowest 10% and synthetic `15%-30%` tripod clips) exhibit `23.6%-39.0%` FPR at the nominal 10% cutoff (vs. `10.7%-17.9%` for Official STALL).
5. **Short-Window Variance:** 1-second half-window label disagreement rises from `12.4%` (Official STALL) to `14.2%` (`beta=0.15`) and `17.1%` (`beta=0.20`).
6. **Embedding-Space vs. Pixel-Space Approximations `[UNVERIFIED]`:** Tail-damping attacks (`damp50`, `damp100`) and synthetic tripod/freeze stress tests modify DINOv3 embedding vectors directly rather than re-encoding pixels. Pixel-space compression (`H.264/CRF`), re-sampling, and physical tripod captures are `[UNVERIFIED]`.
7. **External Assets & Baselines `[UNVERIFIED]`:**
   - Original STALL paper (`arXiv:2603.15026`, CVPR 2026) text and external benchmark tables are not bundled in the repository `[UNVERIFIED]`.
   - Raw Branch 1 `.mp4` videos, pre-2022 YouTube metadata logs, visual contact sheets, and `excluded_clips.json` reside in an external dataset repository (`[BLINDED_HF_DATASET]`), not in the local repository tree `[UNVERIFIED]`.
   - Exact GPU hardware used during initial float32 DINOv3 extraction is not recorded in raw JSON logs `[UNVERIFIED]`.
   - Head-to-head comparisons against supervised or competing training-free video detectors are absent `[UNVERIFIED]`.
