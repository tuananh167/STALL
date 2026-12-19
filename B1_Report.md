# Branch 1 Appendix: Real-to-AI False Alarms on Non-Everyday Camera Optics in STALL (CVPR 2026)

## 1. Executive Summary

> **Core Hypothesis:** We hypothesized that STALL (CVPR 2026, arXiv:2603.15026, `src/stall.py`) mistakes genuine real-world videos filmed under non-everyday camera optics for AI-generated content — even when sharpness and brightness are completely normal — because its frozen single-domain VATEX whitening matrix produces severe **full-spectrum (`PC 1–1024`) out-of-distribution shifts** under non-everyday camera physics (with worst Real<AI spatial inversion in mid-spectrum `PC 129–256` alongside tail magnitude inflation in `PC 769–1024`). We also tested whether unusual visual subject matter alone (Stage Puppetry under normal lighting) breaks STALL.

> **Headline Test Results (453 visually audited real clips vs. 3,400 Sora & VEO3 AI clips):** While our everyday-action control (**UCF101**, N = 119) stays clean (**4.2%** false alarms at the standard 0.090 cutoff, ROC AUC = **0.939**), STALL breaks down systematically across all three non-everyday optical domains (N = 295 pooled: **74.9%** false alarms at < 0.090, **88.5%** at < 0.164, pooled ROC AUC = **0.532**, p = 9.15 × 10⁻⁸², Cliff's δ = −0.698 vs. MSVD): **47.7%** false alarms on Underwater clips (Spatial AUC flipped to **0.436**), **84.4%** on pre-2022 Water Reflections (Temporal AUC flipped to **0.435**, overall AUC **0.538**), and **100.0% (122/122)** on Clinical Endoscopy (overall AUC flipped backward to **0.306**). Conversely, **Stage Puppetry** (N = 39, pre-2022) achieves **ROC AUC = 0.900** and is indistinguishable from standard MSVD real video (17.9% vs. 21.3% FPR, MWU p = 0.346, δ = +0.088), though its false-alarm rate is **4.3× higher than the in-bundle UCF101 control** (17.9% vs. 4.2%, Fisher's exact p = 0.0102, OR = 4.99×, MWU p = 0.0218) — indicating a modest sensitivity under low-light/stage conditions on an underpowered N = 39 sample rather than full immunity.

> **Key Deductions (Including Phase 1A–1C Controls):** Controlled tests rule out dim lighting, resolution, aspect ratio, compression/codec, sharpness, and isolated single-frame glitches as sole explanations, while quantifying a significant **partial contribution** from endoscopic circular framing: (1) adding **bitrate (bits/pixel)** and **codec (H.264 vs. MPEG-4)** across **451/453 (99.6%)** clips (`377` `ffprobe`-verified files + `74` `yt-dlp`-matched proxies) preserves a massive rank-OLS optical domain effect (**R² = 0.5642 → 0.7528, ΔR² = +0.1885, nested F = 83.69, Bell–McCaffrey CR2 F = 97.28, df = 122.0, p = 5.38 × 10⁻³⁷, WCR p = 0.0002**; excluding Endoscopy `N = 329`: **ΔR² = +0.1535, CR2 F = 79.10, df = 91.0, WCR p = 0.0002**), and adding uniform full-frame Laplacian sharpness on the locally cached `N = 377` raw-frame sub-analysis preserves **ΔR² = +0.1260 (CR2 F = 53.43, df = 10.6, p = 5.81 × 10⁻⁷, WCR p = 0.0174)**; (2) **interior center-cropping EndoSCOP-V (`N = 122`)** to remove 100% of the black circular lens bezel and corner timestamps significantly lowers Endoscopy FPR@10% by **−14.75 pp** (`91.8% → 77.0%` inscribed; `69.7%` fixed 50%) and lifts Spatial AUC (`0.328 → 0.482 / 0.541`) and Total AUC (`0.306 → 0.402 / 0.448`, Wilcoxon `p = 2.82 × 10⁻¹² / 3.02 × 10⁻¹⁴`), yet **94.3% / 92.6%** of zero-border tissue clips still fail `< 0.090` (vs. **2.5%** FPR@10% on 50%-cropped UCF101; paired interior-cropped OLS `ΔR² = +0.2442, CR2 F = 256.07, WCR p = 0.0002`) with Temporal AUC completely invariant (`0.365 → 0.362 / 0.378`); (3) **matched optical AI controls** show that on Underwater (**AUC 0.853** vs. VF prompt-matched AI `N = 165`; **0.714** vs. visually audited ComGenVid AI `N = 22`) and Water Reflections (**0.660** vs. VF `N = 32`; **0.798** vs. audited ComGenVid `N = 13`), Branch 1 is primarily a **severe global-threshold calibration collapse** (`47.7%` and `84.4%` real FPR at `< 0.090`) rather than total within-domain ranking collapse — while Underwater spatial scoring remains inverted even within-domain (**0.445** vs. VF matched AI) and **0** clinical endoscopy AI clips exist across 27,773 ComGenVid/VideoFeedback AI clips; and (4) the 2nd-worst transition lifts **0.0%** of temporally failing optical clips (`T < 0.05`) to normal motion (`T_2nd ≥ 0.20`). Opening STALL's weights falsifies single-band `PC 769–1024` causality: `PC 769–1024` yields **single-band ROC AUC = 0.504** on pooled optical vs. AI and removing it (`sum_{k=1..768} y_k^2`) *worsens* Optical Spatial AUC (**0.424 → 0.367**), whereas removing mid-spectrum `PC 129–256` (`single-band AUC = 0.256`) improves AUC most (**0.424 → 0.439**) — proving STALL behaves as a full-spectrum single-domain VATEX outlier detector rather than an intrinsic AI-artifact detector.

## 2. Hypothesis Origin, Experimental Design, and Dataset Rigor

### 2.1 Why We Suspected Optical False Alarms

Inspecting `src/whitening_transform.py` (line 79) reveals that STALL rescales every DINOv3 feature direction by dividing by the square root of its variance on 33,976 everyday YouTube clips (VATEX) plus a tiny floor (10⁻⁵). Directions capturing optical phenomena rarely seen on YouTube — underwater light scattering, rippling water reflections, or circular coaxial endoscopic cameras — have near-zero VATEX variance and therefore receive massive weight amplification. To isolate optical physics from unusual visual content, we constructed a five-domain test suite spanning one everyday positive control (UCF101), one semantic-novelty boundary test under normal optics (Stage Puppetry), and three genuinely distinct optical domains (Underwater, Water Reflections, Clinical Endoscopy).

### 2.2 Pipeline Verification and Frame-by-Frame Data Auditing

All 453 real clips were processed using STALL's exact unmodified feature extractor (frozen DINOv3 ViT-L/16, pure float32 without autocast or TF32, 8 FPS, 2-second window with seed 42) and scored against the frozen VATEX calibration library (`precomputed/stall_params_vatex_dino_v3.npz`) against all **3,400 frontier AI clips** (1,700 Sora + 1,700 VEO3) and **1,698 MSVD real clips** from ComGenVid (bit-exact baseline reproduction, maximum absolute error **0.00**).

Every decision cutoff was fixed strictly on standard ComGenVid (never tuned on our 453 test clips): **standard Youden cutoff (0.090)**, **balanced ComGenVid cutoff (0.164)**, and **strict 5% bottom tail cutoff (0.050)**. Confidence intervals use 95% Wilson bounds for false-alarm rates and stratified bootstrap (B = 2,000, seed 42) for ROC AUC; pairwise tests use two-sided Mann–Whitney U with Cliff's δ and Fisher's exact Odds Ratio.

To guarantee zero CGI, game-footage, or AI contamination, we visually audited frame contact sheets for all 475 candidate clips, documented every removal publicly in `excluded_clips.json`, and verified **pre-2022 upload timestamps** (< 2022-01-01) for every YouTube clip:

| Real Domain (Public Bundle) | Source & Provenance | Kept (N) | Removed & Exact Audit Reason (`excluded_clips.json`) |
| :--- | :--- | :---: | :--- |
| Everyday Control (UCF101) | bitmind/UCF101-Videos (2012) | **119** | 1 clip shorter than 2 seconds (1.48s) |
| Stage Puppetry (Boundary) | Pre-2022 YouTube (< 2022-01-01) | **39** | 2 behind-the-scenes AP news carving clips (plus rock concerts/interviews filtered before extraction) |
| Underwater (WebUOT-238) | Voxel51/WebUOT-238-Test (≤ 10 MB) | **128** | 1 short clip (1.96s) + **6 CGI/game/UI clips removed** (3D submarines, *Subnautica* HUD gameplay, CGI Kraken, camera UI) |
| Water Reflections | Pre-2022 YouTube (< 2022-01-01) | **45** | 7 audited removals (2 slow-motion/240fps, 2 off-topic, 1 pitch-dark, 1 duplicate, 1 *Risk of Rain 2* game cover) + watermarked stock filtered out |
| Clinical Endoscopy (EndoSCOP-V) | Abhi25t/EndoSCOP-V (≤ 30 MB) | **122** | 5 clips shorter than 2 seconds (1.00s–1.96s) |
| **Total Audited Suite** | **5 verified real domains** | **453** | **22 removed across 475 screened — 100% visually verified real** |

## 3. Core Test Results Across Five Audited Real Domains

Evaluating all five audited real domains and standard MSVD against the same 3,400 Sora and VEO3 AI clips exposes a monotonic collapse governed by physical camera optics (Figure 1):

| Real Video Domain (100% Audited) | Clips (N) | Median Score [IQR] (Frame / Motion) | False Alarms < 0.090 [95% CI] | False Alarms < 0.164 [95% CI] | ROC AUC: Total (Frame / Motion) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| UCF101 (Everyday Control) | 119 | 0.402 [0.216–0.584] (0.272 / 0.454) | **4.2%** [1.8–9.5%] | 19.3% [13.2–27.3%] | **0.939** [0.920–0.955] (0.937 / 0.906) |
| Stage Puppetry (Boundary) | 39 | 0.300 [0.136–0.434] (0.174 / 0.365) | 17.9% [9.0–32.7%] | 28.2% [16.5–43.8%] | **0.900** [0.858–0.936] (0.908 / 0.872) |
| MSVD (Standard Real Ref) | 1,698 | 0.240 [0.109–0.440] (0.184 / 0.264) | 21.3% [19.4–23.3%] | 35.5% [33.3–37.8%] | 0.852 [0.842–0.863] (0.840 / 0.820) |
| Underwater (WebUOT-238) | 128 | 0.098 [0.058–0.161] (**0.008** / 0.173) | **47.7%** [39.2–56.3%] | **75.8%** [67.7–82.4%] | **0.746** [0.713–0.778] (**0.436** / 0.782) |
| Water Reflections (Pre-2022) | 45 | 0.040 [0.021–0.082] (0.033 / **0.026**) | **84.4%** [71.2–92.3%] | **93.3%** [82.1–97.7%] | **0.538** [0.465–0.605] (0.649 / **0.435**) |
| Clinical Endoscopy (EndoSCOP-V) | 122 | **0.014** [0.009–0.020] (**0.005** / **0.021**) | **100.0%** [96.9–100%] | **100.0%** [96.9–100%] | **0.306** [0.275–0.335] (**0.328** / **0.365**) |
| **Pooled 3 Optical Domains** | **295** | **0.034** [0.014–0.090] (**0.007** / 0.043) | **74.9%** [69.7–79.5%] | **88.5%** [84.3–91.6%] | **0.532** [0.499–0.565] (**0.424** / 0.557) |

Statistical comparisons confirm extreme separation from normal real video: compared with MSVD, Mann–Whitney U tests yield **p = 2.90 × 10⁻¹⁹** (δ = −0.475) for Underwater, **p = 7.45 × 10⁻¹⁷** (δ = −0.727) for Water Reflections, **p = 7.78 × 10⁻⁶⁵** (δ = −0.920) for Endoscopy, and **p = 9.15 × 10⁻⁸²** (δ = −0.698) for Pooled Optical — whereas Stage Puppetry shows no drop relative to MSVD (**p = 0.346**, δ = +0.088) and UCF101 scores significantly higher (**p = 4.92 × 10⁻⁸**, δ = +0.299). Compared with the in-bundle UCF101 control at the 0.090 cutoff, false-alarm Odds Ratios reach **4.99×** for Stage Puppetry (17.9% vs. 4.2%, Fisher's exact **p = 0.0102**, MWU **p = 0.0218**, δ = −0.245 — tempering any claim of complete immunity on this N = 39 sample), **20.8×** (Underwater, p = 4.03 × 10⁻¹⁶), **123.8×** (Water Reflections, p = 1.24 × 10⁻²⁴), **∞** (Endoscopy, p = 1.43 × 10⁻⁶³), and **68.1×** (Pooled Optical, p = 4.98 × 10⁻⁴⁴). The collapse holds identically against each frontier generator individually: Pooled Optical ROC AUC is **0.509** [0.475, 0.542] vs. Sora and **0.556** [0.522, 0.589] vs. VEO3 (Endoscopy: **0.283** vs. Sora, **0.329** vs. VEO3).

![Figure 1: Detection curves and real-video false alarm rates across five audited domains](reports/figures/branch1_fig1_roc_and_fpr.png)
*Figure 1: (a) Detection curves comparing each audited real domain and MSVD against 3,400 Sora and VEO3 clips (95% bootstrap CIs in legend); (b) Percentage of genuine real videos wrongly flagged as AI at standard (< 0.090) and balanced (< 0.164) cutoffs with 95% Wilson error bars.*

## 4. Deep Analysis: Branch Divergence, Confound Controls, and Semantic Boundary

### 4.1 Three Distinct Physical Failure Signatures Across Spatial and Temporal Branches

Splitting STALL's combined score 0.5 × (Frame + Motion) into its two branches reveals that the three optical domains break STALL through three physically distinct mechanisms (Figure 2):

1. **Underwater — Single-branch spatial collapse (motion stays intact):** Rayleigh/Mie scattering and red-channel attenuation distort single-frame statistics, pushing **82.8%** of underwater clips below 0.05 on single frames (median **0.008**) and flipping Spatial ROC AUC backward to **0.436**. Because fish and divers still move as rigid bodies, the motion branch remains normal (median **0.173**, Temporal AUC **0.782**), rescuing roughly half of the clips through simple averaging.
2. **Water Reflections — Dual collapse led by non-rigid motion inversion:** Mirror distortion flags **60.0%** of clips below 0.05 on single frames, while continuous shimmering surface ripples warp reflected shapes non-rigidly between every frame pair — pushing **68.9%** below 0.05 on motion (median **0.026**) and flipping Temporal ROC AUC backward to **0.435**.
3. **Clinical Endoscopy — Complete dual-branch inversion:** A dark circular field-of-view mask, wet specular mucosa, and a moving coaxial LED light push **97.5%** of clips below 0.05 on frames (median **0.005**, Spatial AUC **0.328**) and **91.0%** below 0.05 on motion (median **0.021**, Temporal AUC **0.365**), flagging **122/122** clinical videos (**94.3%** below 0.05 overall).

**Refuting the single-glitch motion hypothesis:** STALL takes the minimum score across 15 frame transitions (`src/stall.py`). Replacing the worst transition with the second-worst transition lifts **0.0%** of temporally failing clips (T < 0.05) to normal motion (T_2nd ≥ 0.20) across Underwater, Water Reflections, Endoscopy, and Stage Puppetry (compared with 2.55% on MSVD) — proving that optical motion failure is sustained across every frame pair rather than caused by an isolated blurry jump.

![Figure 2: Single-frame versus motion score scatter and branch-by-branch separation](reports/figures/branch1_fig2_spatial_temporal_scatter.png)
*Figure 2: (a) Scatter of single-frame and motion scores across all 453 audited real clips and 900 sampled Sora/VEO3 clips; (b) Separate ROC AUC for combined, single-frame, and motion scores showing single-branch vs. dual-branch inversions.*

### 4.2 Confound Controls: Ruling Out Resolution and Lighting Differences

To verify that optical false alarms are not artifacts of higher resolution (relative to 320×240 UCF101) or dim scenes, we ran strict stratified controls and nested regression across all 453 clips (Figure 5a):

| Real Video Domain | Fixed HD Resolution (≥ 720p): n · FPR (< 0.090) · Tail PC | Fixed Bright Scenes (Luma ≥ 90): n · Median Luma · FPR (< 0.090) · Tail PC |
| :--- | :---: | :---: |
| UCF101 (Everyday Control) | N/A (all 320×240) | n = 64 · luma 116.5 · **FPR 4.7%** · PC 1.05 |
| Stage Puppetry (HD Control) | n = 25 · **FPR 16.0%** (med 0.343) · PC 1.38 | n = 19 · luma 110.2 · **FPR 10.5%** · PC 1.17 |
| Underwater (WebUOT-238) | n = 91 · **FPR 60.4%** (med 0.079) · PC 2.81 | n = 63 · luma 112.6 · **FPR 34.9%** · PC 2.32 |
| Water Reflections (Pre-2022) | n = 34 · **FPR 85.3%** (med 0.032) · PC 2.60 | n = 31 · **luma 127.7 (brightest!)** · **FPR 83.9%** · PC 2.18 |
| Clinical Endoscopy (EndoSCOP-V) | n = 122 · **FPR 100.0%** (med 0.014) · PC 2.92 | n = 93 · luma 99.8 · **FPR 100.0%** · PC 2.98 |

In our baseline true rank-transformed nested OLS regression (`scipy.stats.rankdata`) over all 453 real clips controlling simultaneously for ranked `log10(pixels)`, mean brightness, frame rate, feature motion spread, and aspect ratio (`model_0`), adding optical domain membership raises explained variance from **R² = 0.5470 → 0.7464** (**ΔR² = +0.1993, nested F = 87.04, Bell–McCaffrey CR2 F = 69.71, df = 85.4, p = 4.26 × 10⁻²⁶, restricted wild cluster bootstrap WCR p = 0.0002 over B = 4,999** across 453 source clusters).

To test whether file-size caps (WebUOT-238 ≤ 10 MB, EndoSCOP-V ≤ 30 MB), heterogeneous codecs (H.264 vs. MPEG-4), compression bitrates, or uniform full-frame sharpness confound this result (**Phase 1B**), we probed exact container metadata across **377/453 locally cached raw videos via `ffprobe`** (`128/128` WebUOT-238 SHA-256 matches, `122/122` EndoSCOP-V, `119/119` UCF101, `5` Stage Puppetry, `3` Water Reflections) plus **`yt-dlp` format-matched proxies for 74/76 remaining YouTube clips** (explicitly flagged separately from `ffprobe`-verified files; 2 Water Reflections videos unavailable) and computed uniform 16-frame **full-frame** Laplacian sharpness across all 377 raw videos:

| Nested Rank-OLS Specification (Phase 1B) | N | Confound Covariates Controlled | R² (Confounds → +Domain) | ΔR² (Domain) | Nested F (p) | CR2 Satterthwaite F (df, p) | WCR p (B=4,999) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `model_0` (Original 5 covs) | 453 | Pixels, luma, FPS, spread, aspect | 0.5470 → 0.7464 | **+0.1993** | 87.04 (1.61 × 10⁻⁵⁴) | 69.71 (85.4, 4.26 × 10⁻²⁶) | **0.0002** |
| **`model_B` (Headline: +Bitrate & Codec)** | **451** | Base 5 + `bitrate_bpp` + `codec_is_h264` | **0.5642 → 0.7528** | **+0.1885** | **83.69 (9.02 × 10⁻⁵³)** | **97.28 (122.0, 5.38 × 10⁻³⁷)** | **0.0002** |
| `model_C` (No Endoscopy: +Bitrate & Codec) | 329 | Base 5 + `bitrate_bpp` + `codec_is_h264` | 0.3870 → 0.5405 | **+0.1535** | 35.41 (9.00 × 10⁻²⁰) | 79.10 (91.0, 2.87 × 10⁻²⁵) | **0.0002** |
| `model_A` (Raw-Frame Sub-Analysis: +Full Sharpness)* | 377 | Base 5 + bitrate + codec + `laplacian_sharpness_full` | 0.6537 → 0.7796 | **+0.1260** | 52.02 (1.03 × 10⁻³⁴) | 53.43 (10.6, 5.81 × 10⁻⁷) | **0.0174** |
| `model_D` (Raw Sub-Analysis, No Endoscopy)* | 255 | Base 5 + bitrate + codec + sharpness + border* | 0.4933 → 0.5262 | **+0.0329** | 5.61 (9.88 × 10⁻⁴) | 31.39 (7.6 [min 3.1], 1.23 × 10⁻⁴) | **0.5796 (n.s.)** |
| `model_E` (Paired Interior Crop: Endo vs UCF101) | 241 | Luma, FPS, spread, bitrate + `sharpness_interior` | 0.5308 → 0.7750 | **+0.2442** | 254.00 (5.66 × 10⁻³⁹) | 256.07 (81.9, 6.25 × 10⁻²⁷) | **0.0002** |

*\*Transparency note on raw-frame sub-analysis (`N = 377`), `yt-dlp` proxies, and small-cluster inference:* Headline evidence for bitrate and codec rests on **`model_B` (`N = 451`, 377 `ffprobe`-verified + 74 `yt-dlp`-matched proxies, ΔR² = +0.1885, CR2 F = 97.28, WCR p = 0.0002)** and **`model_C` (`N = 329`, ΔR² = +0.1535, WCR p = 0.0002)**; notably, Endoscopy actually carries the *highest* median bitrate (**8,148 kbps / 0.233 bpp**, MPEG-4) yet fails 100%, while within Underwater (`N = 128`) bitrate shows no link to STALL score (`ρ = −0.037, p = 0.681`). The `N = 377` raw-frame sub-analysis drops 87% of Stage Puppetry (`5/39` cached locally) and 93% of Water Reflections (`3/45` cached locally), leaving `model_D` (`N = 255`, excluding Endoscopy) severely underpowered (`min_coord_df = 3.1` clusters on WR), where restricted wild cluster bootstrap (`WCR p = 0.5796`) confirms the sub-analysis is **not** significant once 93% of Water Reflections are missing (correcting an earlier unadjusted `CR1` small-cluster blow-up). Furthermore, automated `boundary_dark_mask (gray < 15)` reports higher median dark-edge fractions on Water Reflections (`39.4%`, `n = 3`), Stage Puppetry (`27.3%`, `n = 5`), and UCF101 (`7.8%`) than on Endoscopy (`7.0%`) because dark stage curtains and night water touching frame edges count as "border"; we therefore do **not** rely on `border_mask_frac` inside OLS and instead isolate circular endoscopic framing causally via direct interior cropping below (`model_E`: `ΔR² = +0.2442, WCR p = 0.0002`).

### 4.3 Boundary Insight: Inside Stage Puppetry (32 Passed vs. 7 Failed Clips)

Stage Puppetry provides a sharp causal boundary inside a single artistic domain. Its **32 passing clips** (≥ 0.090) are well-lit stages (median brightness 93.9, strong motion spread 3.79) whose finest detail band stays normal (**PC 769–1024 = 1.16**). Its **7 failing clips** (< 0.090, 17.9%) are almost all dim, strongly colored, or water-stage scenes (median brightness 48.3, spread 2.51) whose finest tail spikes sharply to **2.06** (**MWU p = 3.90 × 10⁻⁶**):

| Failed Stage Puppetry Clip ID (< 0.090) | Frame Score | Motion Score | Combined Score | Brightness (Luma) | Spatial PC 769–1024 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| puppet_20110725_2HrHziup_I4 | 0.0127 | 0.0343 | **0.0235** | 86.8 | 2.888 |
| puppet_20180703_5hHuoPHe550 | 0.0336 | 0.0935 | **0.0635** | 107.1 | 2.345 |
| puppet_20101011_LWLA36uWhyw | 0.0598 | 0.0748 | **0.0673** | 28.3 | 1.626 |
| puppet_20060426_eYP0gd2uEaQ | 0.0325 | 0.1079 | **0.0702** | 40.4 | 1.853 |
| puppet_20191204_fENljSAki60 | 0.0395 | 0.1034 | **0.0715** | 48.3 | 1.934 |
| puppet_20090928_5Ql7DxcWILE | 0.1487 | 0.0084 | **0.0785** | 2.0 | 1.890 |
| puppet_20151118_HEO1wlQGv9E | 0.0277 | 0.1346 | **0.0811** | 91.1 | 1.916 |

### 4.4 Phase 1A: Endoscopy Interior Center-Crop & Border-Mask Ablation

Because EndoSCOP-V frames include a black circular endoscopic bezel and corner green timestamps absent from VATEX, we tested whether trivial black-border framing explains Endoscopy's 100% failure (**Phase 1A**). Re-extracting all **122/122 EndoSCOP-V** and **119/119 UCF101** raw videos (`100%` SHA-256 matches; **`0.000`** max abs embedding diff on uncropped parity) under progressive interior crops — including an adaptive **Euclidean distance-transform inscribed tissue square** ($0.95\,R/\sqrt{2}$ inside the active lens circle, median area fraction `36.0%`) and a strict **fixed 50% center crop** — separates lens framing from intrinsic coaxial tissue optics:

| Domain & Crop Condition (N) | Median Score | FPR < 0.090 | FPR @ 10% MSVD (0.038) | ROC AUC: Total (Spatial / Temporal) | Spatial PC 769–1024 | Paired Wilcoxon p vs. Uncropped |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EndoSCOP-V (122) — Uncropped Official** | 0.0138 | **100.0%** | **91.8%** | **0.306** (0.328 / 0.365) | 2.925 | — |
| EndoSCOP-V (122) — Square Center Crop | 0.0157 | 98.4% | 91.0% | 0.334 (0.355 / 0.384) | 2.825 | 7.84 × 10⁻⁴ |
| **EndoSCOP-V (122) — Inscribed Tissue Crop** | 0.0198 | **94.3%** | **77.0%** | **0.402** (**0.482** / **0.362**) | **2.460** | **2.82 × 10⁻¹²** |
| **EndoSCOP-V (122) — Fixed 50% Center Crop** | 0.0223 | **92.6%** | **69.7%** | **0.448** (**0.541** / **0.378**) | **2.383** | **3.02 × 10⁻¹⁴** |
| **UCF101 Control (119) — Uncropped Official** | 0.4024 | **4.2%** | **0.8%** | **0.939** (0.937 / 0.906) | 1.039 | — |
| UCF101 Control (119) — Square Center Crop | 0.3568 | 9.2% | 0.0% | 0.929 (0.932 / 0.897) | 1.075 | 0.0638 |
| **UCF101 Control (119) — Fixed 50% Center Crop** | 0.2585 | **15.1%** | **2.5%** | **0.892** (0.908 / 0.850) | 1.311 | **4.25 × 10⁻¹³** |

Three clean conclusions follow (Figure 3): (1) **Framing contributes materially to the spatial penalty, but does not explain Endoscopy failure:** stripping 100% of the black circular border and corner timestamps lowers `PC 769–1024` (`2.925 → 2.460 / 2.383`) and lifts Spatial AUC from severe inversion (`0.328`) up to chance (`0.482 / 0.541`), yet **94.3% / 92.6%** of pure-tissue clips still fail `< 0.090` (**77.0% / 69.7%** at 10% MSVD FPR; Total AUC **0.402 / 0.448**); (2) **Temporal collapse is 100% invariant to border removal:** Temporal AUC stays deeply inverted at **0.365 → 0.362 / 0.378** (`Temporal PC 769–1023` actually edges up from `2.349 → 2.412 / 2.410`), proving that specular coaxial illumination moving across wet mucosa drives the temporal collapse; and (3) **Field-of-view cropping alone cannot mimic Endoscopy:** applying the exact same `fixed_50pct_center_crop` to everyday UCF101 trims AUC modestly (`0.939 → 0.892`) while keeping FPR@10% at just **2.5%** (versus **69.7%–77.0%** on cropped Endoscopy). Visual inspection of Figure 3 confirms **0%** black circular bezel or green corner timestamp in the cropped panels; any non-zero residual `post-mask` (`mean 1.9%`, e.g., `10.4%` on `c1567` and `11.2%` on `e1949`) comes exclusively from dark anatomical stomach lumen touching the crop edge.

![Figure 3: Visual verification of Endoscopy interior center-crop and border-mask ablation](reports/figures/phase1_endoscopy_crop_verification.png)
*Figure 3: Visual verification across six EndoSCOP-V clips comparing uncropped frames (with circular black bezel and corner timestamps), Euclidean distance-transform inscribed tissue crops, and fixed 50% center crops. Cropped views contain 0% lens border; residual `post-mask` readings (e.g., `10.4%` on `c1567`, `11.2%` on `e1949`) reflect dark anatomical lumen touching the crop boundary.*

### 4.5 Phase 1C: Matched Optical AI Controls (Global-Threshold Calibration Collapse vs. Within-Domain Ranking)

Because our primary Branch 1 tables pair real optical clips against generic Sora and VEO3 scenes, a critical question is whether STALL still ranks **Real Optical** above **AI-Generated Optical** clips from the same physical domain (**Phase 1C**). We constructed two matched optical AI sets — (i) prompt-matched **VideoFeedback** AI clips (`N = 165` Underwater, `N = 32` Water Reflections) and (ii) **ComGenVid** frontier AI candidates retrieved via DINOv3 cosine similarity and manually visually audited on contact sheets (`N = 22` Underwater: 19 VEO3, 3 Sora; `N = 13` Water Reflections: 9 Sora, 4 VEO3) — while verifying that **0** genuine clinical endoscopy AI clips exist across all 3,400 ComGenVid clips (max DINOv3 cosine similarity `0.465`) or 24,373 VideoFeedback prompts:

| Optical Domain Comparison (Phase 1C) | Real / AI Clips | Real / AI Median | Real FPR (< 0.090 / @10%) | AI FNR (@10% MSVD) | ROC AUC [95% CI] | Spatial / Temporal AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Real Underwater vs. Generic Sora+VEO3 | 128 / 3,400 | 0.098 / 0.032 | 47.7% / 14.8% | 45.2% | 0.746 [0.713–0.778] | **0.436** / 0.782 |
| **Real Underwater vs. VF Matched AI UW** | 128 / 165 | 0.098 / 0.022 | 47.7% / 14.8% | 32.7% | **0.853** [0.807–0.893] | **0.445** / 0.895 |
| **Real Underwater vs. Audited ComGenVid AI UW** | 128 / 22 | 0.098 / 0.052 | 47.7% / 14.8% | **54.5%** | **0.714** [0.589–0.827] | 0.608 / 0.702 |
| Real Water Refl. vs. Generic Sora+VEO3 | 45 / 3,400 | 0.040 / 0.032 | **84.4%** / 46.7% | 45.2% | 0.538 [0.465–0.605] | 0.649 / **0.435** |
| **Real Water Refl. vs. VF Matched AI WR** | 45 / 32 | 0.040 / 0.019 | **84.4%** / 46.7% | 28.1% | **0.660** [0.533–0.781] | 0.697 / 0.578 |
| **Real Water Refl. vs. Audited ComGenVid AI WR** | 45 / 13 | 0.040 / 0.006 | **84.4%** / 46.7% | 15.4% | **0.798** [0.631–0.937] | 0.810 / 0.709 |

This refines our diagnosis with important honesty: on Underwater and Water Reflections, Branch 1 is primarily a **severe global-threshold calibration collapse** rather than total within-domain ranking collapse — optical physics shifts *both* real and AI scores downward, so within-domain ranking partially recovers (`0.853` on VF Underwater, `0.660–0.798` on Water Reflections) even though **47.7% and 84.4%** of real clips still fail the global `< 0.090` cutoff (**14.8% and 46.7%** at 10% MSVD FPR). At the same time, two genuine ranking failures remain even within matched domains: **Underwater spatial scoring stays inverted (`AUC = 0.445 [0.373, 0.515]`)** against VideoFeedback matched AI, and frontier ComGenVid AI Underwater clips remain severely degraded (**AUC = 0.714**, with **54.5%** AI FNR@10% — worse than generic Sora+VEO3's 45.2%). *Limitations disclosed:* audited ComGenVid matched sets are small (`N = 22` [19 VEO3, 3 Sora]; `N = 13` [9 Sora, 4 VEO3]) with wide bootstrap CIs, candidates were retrieved via DINOv3 cosine similarity before visual auditing, and `0` AI Endoscopy clips exist in ComGenVid/VideoFeedback.

## 5. White-Box Proof From STALL's Whitening Model: The Tail-Dominance Paradox

STALL projects each frame vector $x_t \in \mathbb{R}^{1024}$ and unit-scaled difference $u_t$ through frozen VATEX whitening matrices $W_{\text{spat}}$ (1024 × 1024, condition number **753.2**) and $W_{\text{temp}}$ (1024 × 1023, condition number **26.3**; the 1,024th axis is dropped due to DINOv3's final LayerNorm hyperplane). Because isotropic Gaussian negative log-likelihood scales linearly with squared whitened energy,

$$-\log p(y) \propto \sum_{k=1}^{D} y_k^2, \quad \mathbb{E}_{\text{VATEX}}[y_k^2] = 1.0,$$

decomposing average squared energy across six ordered principal-component bands (broad layout PC 1–64 down to tiniest micro-details PC 769–1024) explains every Branch 1 result quantitatively (Figure 4):

| Video Domain | Spatial PC 1–64 | Spatial PC 513–768 | **Spatial PC 769–1024** | Temporal PC 1–64 | **Temporal PC 769–1023** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| UCF101 (Real Control) | 1.239 | 0.960 | **1.039** | 0.826 | **1.328** |
| Stage Puppetry (Boundary) | 0.687 | 1.222 | **1.322** | 0.637 | **1.337** |
| MSVD (Standard Real Ref) | 0.833 | 1.354 | **1.408** | 0.640 | **1.440** |
| Underwater (Real Optical) | 0.587 | 2.448 | **2.571** | 0.480 | **1.430** (≈ MSVD) |
| Water Reflections (Real Optical) | 0.488 | 2.062 | **2.389** | 0.417 | **2.163** (≈ AI) |
| Clinical Endoscopy (Real Optical) | 0.558 | 2.817 | **2.925** (> Sora) | 0.399 | **2.349** (> Sora & VEO3) |
| Sora AI (ComGenVid) | 0.575 | 2.191 | **2.645** | 0.479 | **2.215** |
| VEO3 AI (ComGenVid) | 0.568 | 2.430 | **3.092** | 0.466 | **2.209** |

![Figure 4: Deviation profiles across six feature bands for real domains versus Sora and VEO3](reports/figures/branch1_fig3_6band_pca_profiles.png)
*Figure 4: Average squared whitened energy (1.0 = typical VATEX real video) across six PCA feature bands for single frames (left) and frame-to-frame motion (right).*

Three mathematical proofs follow directly from this decomposition:

1. **Full-spectrum domain shift & falsification of single-band `PC 769–1024` causality (Figure 5b):** Across all 453 audited real clips, energy in `PC 769–1024` correlates with within-real Mahalanobis magnitude (**Spearman ρ = −0.9744, p = 2.66 × 10⁻²⁹⁴** spatially; **ρ = −0.9443, p = 9.60 × 10⁻²²⁰** temporally) due to part-whole coupling and collinear `PC 1–768` shifts. However, because `PC 769–1024` rises similarly in both optical real clips and AI clips, `PC 769–1024` alone yields **ROC AUC = 0.504** on Pooled Optical vs. AI, and a leave-band-out counterfactual (`sum_{k not in B} y_k^2`) shows that removing `PC 769–1024` *worsens* Optical Spatial AUC (**0.424 → 0.367**), whereas removing mid-spectrum `PC 129–256` (`single-band AUC = 0.256`) improves it most (**0.424 → 0.439**; leave-out AUCs for bands 1–6: `0.424, 0.427, 0.439, 0.438, 0.437, 0.367`).
2. **Exact physical match to branch inversions:** Underwater spikes in Spatial PC 769–1024 (**2.571**, near Sora's 2.645) and mid-spectrum bands while Temporal PC 769–1023 (**1.430**) matches MSVD (**1.440**); Endoscopy surpasses Sora spatially (**2.925 > 2.645**) and surpasses *both* Sora and VEO3 temporally (**2.349 > 2.215 / 2.209**).
3. **Why reweighting VATEX PCA bands cannot fix optical false alarms:** Evaluating single-band ROC AUC against the 3,400 Sora and VEO3 clips shows Real<AI inversion concentrated in mid-spectrum bands `PC 129–512` and no single band exceeding chance (`0.504`) on pooled optical video:

| Audited Real Group | PC 1–64 | PC 65–128 | PC 129–256 | PC 257–512 | PC 513–768 | PC 769–1024 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UCF101 (Everyday Control) | 0.068 | 0.367 | 0.727 | 0.926 | 0.941 | **0.953** |
| Stage Puppetry (Boundary) | 0.275 | 0.559 | 0.868 | 0.866 | 0.878 | **0.896** |
| **Pooled 3 Optical Domains** | 0.447 | 0.402 | 0.256 | 0.382 | 0.404 | **0.504** |
| Clinical Endoscopy | 0.420 | 0.530 | 0.159 | 0.298 | 0.293 | 0.424 |

Because no individual PCA band exceeds **0.504** on Pooled Optical, STALL is fundamentally acting as an **out-of-distribution detector relative to YouTube action clips (VATEX)** rather than an intrinsic detector of generative synthesis artifacts.

![Figure 5: Confound checks for brightness and HD resolution plus tail-score correlation](reports/figures/branch1_fig4_confound_controls.png)
*Figure 5: (a) Real false-alarm rates persist cleanly within bright (luma ≥ 90) and HD (≥ 720p) subsets; (b) Near-deterministic rank correlation (ρ = −0.974) between the finest 256 frame details and STALL's single-frame score across all 453 audited real clips.*

## 6. Conclusion

Branch 1 confirms that STALL's single-domain VATEX whitening produces severe, systematic real-video false alarms whenever physical camera optics diverge from everyday YouTube video (**100.0%** Endoscopy, **84.4%** Water Reflections, **47.7%** Underwater at `< 0.090`), driven by **full-spectrum (`PC 1–1024`) domain shift** with worst Real<AI inversion in mid-spectrum `PC 129–512` (`PC 129–256` AUC **0.256**, leave-band-out `0.424 → 0.439`) rather than `PC 769–1024` alone (`AUC 0.504`, leave-band-out `0.424 → 0.367`). Ordinary optics with unusual visual subjects (**Stage Puppetry**, N = 39, AUC **0.900**) match MSVD (p = 0.346) yet still exhibit a 4.3× higher FPR than UCF101 (17.9% vs. 4.2%, Fisher's p = 0.0102). Our **Phase 1A–1C diagnostic controls** lock down all three primary confounds: (1) adding **bitrate and codec** across 451/453 clips (`model_B`, 377 `ffprobe` + 74 `yt-dlp`, **ΔR² = +0.1885, Bell–McCaffrey CR2 F = 97.28, df = 122.0, p = 5.38 × 10⁻³⁷, WCR p = 0.0002**) plus uniform full-frame sharpness in the `N = 377` raw-frame sub-analysis (`ΔR² = +0.1260, CR2 F = 53.43, WCR p = 0.0174`) rules out compression/quality artifacts; (2) **interior center-cropping EndoSCOP-V** shows a significant partial circular-framing contribution (`−14.75 pp` FPR@10%, Spatial AUC `+0.154`, `p = 2.82 × 10⁻¹²`) yet leaves **94.3% / 92.6%** of zero-border pure-tissue clips failing `< 0.090` (**77.0% / 69.7%** at 10% FPR, Temporal AUC invariant at **0.362–0.378**, vs. **2.5%** FPR@10% on 50%-cropped UCF101; paired interior OLS `ΔR² = +0.2442, WCR p = 0.0002`); and (3) **matched optical AI controls** establish that on Underwater (`0.853` VF / `0.714` audited ComGenVid) and Water Reflections (`0.660` VF / `0.798` audited ComGenVid), Branch 1 is primarily a **global-threshold calibration collapse** rather than total within-domain ranking collapse — while Underwater spatial scoring stays inverted (`0.445` vs. VF) and `0` AI Endoscopy clips exist in current benchmarks. As shown in our main report, restoring 4-scalar additive kinematics (`STALL+K`, β = 0.15) lifts pooled optical AUC (`0.532 → 0.610`) yet leaves Endoscopy at **89.3%** FPR at matched `< 0.090` (**51.6%** at 10% FPR) while Underwater and Water Reflections regress at strict FPR caps — showing that full clinical reliability requires moving beyond a single unimodal global Gaussian toward **semantic-conditioned local density modeling (e.g., Mixture-of-Gaussians over coarse PCs 1–64 to avoid global variance dilution)**.

## 7. References and Companion Reports

- **Main Unified Report:** [STALL_Findings_Report.pdf](STALL_Findings_Report.pdf) (Unifying Branch 1, Branch 2, and the STALL+K Improvement).
- **Branch 2 Companion Appendix:** [B2_Report.pdf](B2_Report.pdf) (AI → Real Evasion & White-Box Spectral Fragility).
- **Audited Branch 1 Optical Dataset (Public):** [Nqhieu517/stall-spatial-optical-embeddings](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings) (453 verified clips, frame contact sheets, and `excluded_clips.json`).
- **Original STALL Paper:** Ben-Hayun et al., *"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026 (arXiv:2603.15026).
