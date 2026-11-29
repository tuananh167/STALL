# Why STALL Fails in Both Directions — and Where Restoring Motion Physics Helps (and Where It Regresses): Research Findings & Improvement Report

## 1. Executive Summary

> **Core Hypothesis:** We hypothesized that the training-free AI video detector **STALL** (CVPR 2026, arXiv:2603.15026, `src/stall.py`) fails in **two mirror-opposite directions** because of a single design weakness: over-reliance on tiny, heavily amplified visual details calibrated on everyday YouTube clips (VATEX), combined with a motion branch that erases raw speed and multi-frame movement smoothness. Specifically, we predicted that (1) real videos recorded under non-everyday camera optics would trigger severe false alarms (Branch 1), and (2) modern AI generators would slip past detection in large numbers at realistic moderation settings (Branch 2).

> **Headline Test Results (34,004 test videos + 33,976 VATEX reference clips):** Both halves of the hypothesis were strongly confirmed. On visually audited real videos, **100.0%** of Clinical Endoscopy clips, **84.4%** of pre-2022 Water Reflections, and **47.7%** of Underwater clips are wrongly flagged as AI at the standard 0.090 cutoff (pooled optical separation ROC AUC = **0.532**, p = 9.15 × 10⁻⁸²), whereas everyday control clips (UCF101) stay clean (**4.2%** false alarms, ROC AUC = **0.939**). Across **27,773 AI videos from 12 generators**, fixing normal real false alarms at a realistic **10%** allows **45.2%** of Sora and VEO3 clips and **47.8%** of VideoFeedback AI clips to slip past undetected (rising to **62.4%** and **63.5%** at **5%** false alarms).

> **Key Deductions & First-Stage Improvement:** Opening STALL's internal weights (after subtracting the 10⁻⁵ whitening ridge in `float64`) proves that the quietest 25% of frame features (carrying **3.13%** of raw spatial variance; **6.45%** temporally) receive **498.8×** effective weight amplification (`17.5×` temporally). While `PC 769–1024` dominates within-clip Mahalanobis magnitude (`ρ = −0.974`), its single-band Optical vs. AI AUC is **0.504** — the Real<AI spatial inversion (**0.424**) stems from mid-spectrum bands `PC 129–512` (**0.256–0.382**). Testing three candidate remedies across all 34,004 videos with symmetric 5-fold calibration, strictly real-only thresholds, cadence-normalized (`Δt`) cut-tolerant kinematics (`IQR/median`, `log`, `arctanh`), and a continuous spatial-fallback motion guard ($w_{\text{act}}$, $\tau_0 = 10^{-2}$) yielded clear positive and negative lessons: (i) the **continuous frozen-frame guard alone (`STALL_FrozenPatch_Only`)** closes the frozen-frame loophole and $\delta$-drift bypass (`Frz AUC 0.182 → 0.946`, `Frz vs. RealFreeze = 0.814 → 0.814`, `RealFreeze FPR@10%: 0.0% → 29.9%` vs. Official STALL, avoiding the analytical `100.0%` FPR / `0.500` AUC collapse of hard zero-clamping) with zero clean degradation; (ii) controlled spectral shrinkage (`ShrinkLog/ShrinkPct 2e−2, 1e−3`) hurts clean detection (**0.8525 → 0.8337** CGV, **0.8470 → 0.7956** VF, **0.532 → 0.477** Optical) while modestly hardening white-box `Damp50` (**0.555 → 0.680**); (iii) **Two-Sided STALL+K (β = 0.15, 0 AI labels)** substantially improves unseen optical pooled AUC (**0.532 → 0.610**, Endoscopy **0.306 → 0.506**, FPR@10% **91.8% → 51.6%**, though remaining **89.3%** at matched 21.3% MSVD FPR while Underwater and Water Reflections regress at strict FPR caps), Stage Puppetry (**0.900 → 0.906**), VEO3 (**0.865 → 0.880**, p < 0.001), `Damp50` (**0.555 → 0.603**), and frozen-frame resistance (**0.979**, `vRF = 0.814`) while beating One-Sided on VideoFeedback by **+0.0665** (p < 0.001) — **however**, once FPS-rounding cadence coupling, `log1p` floors, and OOF asymmetries are removed, ComGenVid dev pooled AUC gain is modest and non-significant (**0.8525 → 0.8558**, p = 0.280; **Sora significantly regresses 0.8402 → 0.8320, Δ = −0.0083, p = 0.012**; blind VF-real calibration drops ComGenVid to **0.8494**, Sora **0.8265**, though FNR@5% improves **62.4% → 55.1% / 57.1%**), and blind **VideoFeedback regresses** (pooled AUC **0.8470 → 0.8268**, p < 0.001; 10-generator macro-AUC **0.8440 → 0.8222**; pooled FNR@10% **47.8% → 58.0%**, macro **48.4% → 58.5%**, regressing on 8 of 10 generators). Full tradeoffs are disclosed in Section 6.4.

## 2. In-Depth Analysis of the Hypothesis: Origin and STALL's Suspected Weaknesses

### 2.1 How STALL Works (Brief Primer & Quick Concept Guide)

Before tracing how our hypothesis formed, it helps to summarize STALL's unmodified pipeline in four plain steps. Rather than training a neural classifier on fake videos, STALL learns what "normal real video" looks like from **33,976 everyday YouTube clips** (VATEX). For any 2-second test video (16 frames at 8 frames per second):

1. **Extract visual features:** A frozen DINOv3 ViT-L/16 model converts each frame into 1,024 numbers capturing scene content and texture.
2. **Score single frames (Spatial branch):** STALL rescales each frame vector using a frozen VATEX covariance ("whitening") matrix so every feature direction has equal spread, measures how far the frame falls from the VATEX average, keeps the **most realistic single frame** out of 16 (maximum score), and converts it to a 0-to-1 percentile rank.
3. **Score frame-to-frame motion (Temporal branch):** STALL subtracts consecutive frames, scales every step down to unit length (erasing movement speed so only direction remains), rescales via a frozen VATEX motion matrix, keeps the **most unusual single transition** out of 15 (minimum score), and converts it to a 0-to-1 percentile rank.
4. **Combine both branches:** The final score is the simple average 0.5 × (Frame Score + Motion Score) in [0, 1], where **higher means more likely real** and **lower means more likely AI**.

| Term Used in This Report | Plain-English Meaning | How to Interpret the Scale |
| :--- | :--- | :--- |
| Separation score (ROC AUC) | Ability to rank real videos above AI videos across every possible cutoff | 1.00 = perfect; 0.50 = coin flip; below 0.50 = real and AI flipped backward |
| Real false alarm rate (Real FPR) | Share of genuine real videos wrongly flagged as AI below a cutoff | Lower is better; practical moderation typically allows at most 5%–10% |
| AI miss rate (AI FNR) | Share of AI videos slipping past detection above a cutoff | Lower is better; high miss rates mean AI content passes as real |
| Broad vs. finest feature bands | The 1,024 frame features sorted from broad layout (PC 1–64) to tiniest details (PC 769–1024) | 1.0 = typical VATEX real video; values above 2.0 indicate strong anomaly |
| Rank correlation (Spearman ρ) | Strength of monotonic link between two metrics (−1 to +1) | Values near −1.0 mean one metric almost completely dictates the other |

### 2.2 How the Hypothesis Was Discovered

Our unified hypothesis did not start as a guess — it emerged directly from inspecting STALL's published source code (`src/stall.py`, `src/whitening_transform.py`) and observing two puzzling failure patterns in early screening checks:

- **Clue 1 — Extreme sensitivity of single-domain whitening to non-everyday optics (leading to Branch 1):** In `src/whitening_transform.py` (line 79), STALL divides every feature direction by the square root of its VATEX variance plus a tiny floor (10⁻⁵). Directions that barely fluctuate in everyday YouTube videos therefore receive massive amplification. Early sanity tests on non-everyday real clips suggested that scenes with unusual physical optics — such as water scattering, rippling reflections, or medical endoscopes — scored dramatically below ordinary action clips. This prompted **Branch 1**: *Does STALL mistake genuine non-VATEX camera physics for AI artifacts, even when video sharpness and lighting are completely normal, and does unusual subject matter alone (like stage puppets) break STALL or not?*
- **Clue 2 — Asymmetric score averaging and discarded motion physics (leading to Branch 2):** Inspecting `src/stall.py` revealed three structural blind spots in how STALL judges AI videos. First, taking a simple average 0.5 × (Frame + Motion) creates a striking numerical paradox: an AI clip caught red-handed on single frames (Frame = 0.005 — bottom 0.5% of real video) yet moving smoothly (Motion = 0.450) still scores **0.228**, *higher than a genuine real clip scoring (0.20, 0.20) = 0.200*. Second, scaling every consecutive difference to unit length erases raw movement speed, and inspecting only 2-frame jumps ignores multi-frame path smoothness and pacing rhythm. Third, line 285 of `src/stall.py` assigns +∞ likelihood whenever two consecutive frames are identical, creating a potential frozen-frame loophole. This prompted **Branch 2**: *How badly does STALL miss modern frontier AI (Sora, VEO3) and older AI models at realistic 5%–10% real false-alarm cutoffs, why do those clips escape, and can discarded motion clues still catch them?*

Combining both clues led to eight explicit, falsifiable hypotheses tested throughout this report: **H1–H4** probe optical real-video false alarms, quality confounds, semantic boundaries, and single-frame glitch hypotheses; **H5–H8** probe realistic-cutoff AI miss rates, motion-masked evasion and score-combining traps, pooling/zero-diff suspects, and tail fragility versus discarded motion clues.

## 3. Test Phase: Datasets, Validation Rigor, and Core Test Results

### 3.1 Dataset Quality, Sample Adequacy, and Zero-Leakage Protocol

A failure study is only as trustworthy as its test data. We explicitly designed our test suite so that every conclusion rests on **clean, verified, unbiased, and statistically sufficient data** backed by four concrete guarantees:

1. **Zero pipeline bias and bit-exact baseline verification:** Re-scoring all **5,098 ComGenVid clips** reproduces official STALL outputs with **0.00 maximum absolute error**. On our independently collected everyday-action control set (**UCF101**, N = 119), STALL reaches **ROC AUC = 0.939** with just **4.2%** false alarms — outperforming STALL's own MSVD benchmark (0.852, 21.3% false alarms). This positive control proves our float32 DINOv3 extraction introduces zero artificial penalty against real video.
2. **Frame-by-frame visual auditing and pre-2022 AI-free guarantees (475 screened → 22 excluded → 453 spotless clips):** Rather than trusting raw scraped folders, we visually inspected frame contact sheets for every newly curated Branch 1 clip and logged all **22 exclusions** publicly in `excluded_clips.json` — removing 6 CGI/game/UI clips from WebUOT-238 (including 3D CGI submarines and *Subnautica* gameplay), 7 off-topic, slow-motion, pitch-dark, game, or duplicate clips from Water Reflections, 2 behind-the-scenes news clips from Stage Puppetry, and 7 clips under 2 seconds across UCF101, WebUOT, and EndoSCOP-V. Every YouTube clip (Stage Puppetry and Water Reflections) carries a verified **pre-2022 upload timestamp** (< 2022-01-01), making generative AI contamination physically impossible.
3. **Large scale and multi-generation breadth (34,004 evaluated test videos):** Branch 2 spans **27,773 AI videos across 12 distinct generators** (3,400 frontier Sora and VEO3 clips plus 24,373 VideoFeedback clips across 10 earlier architectures) tested against **5,778 standard real clips** (1,698 MSVD + 4,080 DiDeMo and Panda70M) and calibrated against STALL's **33,976 VATEX videos**.
4. **Proven statistical sufficiency and strict cutoff discipline:** Every decision cutoff is fixed exclusively on standard benchmarks — never tuned on our optical domains: the **standard cutoff (0.090)** maximizes combined ComGenVid separation (where 21.3% of MSVD real clips already trigger false alarms), the **balanced cutoff (0.164)** balances ComGenVid errors, and realistic moderation cutoffs cap normal real false alarms at **10%** (0.038 ComGenVid; 0.025 VideoFeedback) or **5%** (0.020 ComGenVid; 0.015 VideoFeedback). Even our smallest curated domains (N = 39–45) yield unmistakable 95% confidence intervals and extreme significance: pooled optical ROC AUC is **0.532 [0.499, 0.565]** (**p = 9.15 × 10⁻⁸²**), Endoscopy false alarms are **100.0% [96.9%, 100.0%]** (**p = 7.78 × 10⁻⁶⁵**), Water Reflections are **84.4% [71.2%, 92.3%]** (**p = 7.45 × 10⁻¹⁷**), at the fixed `0.090` cutoff, frontier generators (N = 1,700 each) have Wilson 95% CIs within **±2.1 percentage points** and VideoFeedback (N = 24,373) narrows Wilson CIs to **±0.5 percentage points**, whereas fixed-FPR (`10%`/`5%`) CIs use stratified two-sample bootstrap (half-widths up to **±4.7–5.5 pp** for frontier generators and **±3.1 pp** for VideoFeedback).

| Study Part | Dataset / Video Domain | Kept (Removed) | Source, Auditing & Role |
| :--- | :--- | :---: | :--- |
| Reference | VATEX Calibration Library | 33,976 (—) | Frozen reference library defining STALL's normal real baseline |
| Branch 1 | UCF101 (Everyday Control) | 119 (1 short) | 2012 everyday actions; positive control proving zero pipeline bias |
| Branch 1 | Stage Puppetry (Boundary) | 39 (2 audited) | Pre-2022 YouTube; unusual visual content under normal optics |
| Branch 1 | Underwater (WebUOT-238) | 128 (6 CGI, 1 short) | Audited real underwater scenes; scattering & red-channel loss |
| Branch 1 | Water Reflections | 45 (7 audited) | Pre-2022 YouTube; mirror & non-rigid rippling water surfaces |
| Branch 1 | Clinical Endoscopy (EndoSCOP-V) | 122 (5 short) | Real medical camera clips; circular mask & direct coaxial light |
| Branch 1 & 2 | ComGenVid (MSVD, Sora, VEO3) | 5,098 (—) | Benchmark real MSVD (1,698) + frontier Sora (1,700) & VEO3 (1,700) |
| Branch 2 | VideoFeedback (10 AI + 2 Real) | 28,453 (—) | Cross-generation scale check (24,373 AI + 4,080 DiDeMo/Panda70M) |

### 3.2 Core Test Results Across Both Branches

Placing everyday real video, real optical environments, and frontier AI side by side at two fixed cutoffs exposes the dual-direction breakdown immediately:

| Video Group Evaluated | Clips (N) | Standard Cutoff (0.090) | Realistic 10% False-Alarm Cutoff (0.038) |
| :--- | :---: | :--- | :--- |
| Everyday Real — UCF101 (Control) | 119 | **95.8%** kept real · **4.2%** false alarm | **99.2%** kept real · **0.8%** false alarm |
| Standard Real — MSVD (Benchmark) | 1,698 | **78.7%** kept real · **21.3%** false alarm | **90.0%** kept real · **10.0%** false alarm |
| Real Optical — Pooled 3 Domains | 295 | **25.1%** kept real · **74.9%** false alarm | **48.5%** kept real · **51.5%** false alarm |
| Frontier AI — Pooled Sora + VEO3 | 3,400 | **76.9%** caught · **23.1%** missed as real | **54.8%** caught · **45.2%** missed as real |

#### Branch 1 Results: Audited Real Domains vs. 3,400 Sora & VEO3 AI Clips

| Real Video Domain (100% Audited) | Clips (N) | Median Score | False Alarms (< 0.090) | False Alarms (< 0.164) | ROC AUC: Total (Frame / Motion) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| UCF101 (Everyday Control) | 119 | 0.402 | **4.2%** [1.8–9.5%] | 19.3% | **0.939** (0.937 / 0.906) |
| Stage Puppetry (Boundary) | 39 | 0.300 | 17.9% [9.0–32.7%] | 28.2% | **0.900** (0.908 / 0.872) |
| MSVD (Standard Real Ref) | 1,698 | 0.240 | 21.3% [19.4–23.3%] | 35.5% | 0.852 (0.840 / 0.820) |
| Underwater (WebUOT-238) | 128 | 0.098 | **47.7%** [39.2–56.3%] | **75.8%** | **0.746** (**0.436** / 0.782) |
| Water Reflections (Pre-2022) | 45 | 0.040 | **84.4%** [71.2–92.3%] | **93.3%** | **0.538** (0.649 / **0.435**) |
| Clinical Endoscopy (EndoSCOP-V) | 122 | **0.014** | **100.0%** [96.9–100%] | **100.0%** | **0.306** (**0.328** / **0.365**) |
| Pooled 3 Optical Domains | 295 | **0.034** | **74.9%** [69.7–79.5%] | **88.5%** | **0.532** (**0.424** / 0.557) |

All three optical domains fall sharply below MSVD (Mann–Whitney U: Underwater p = 2.90 × 10⁻¹⁹, δ = −0.475; Water Reflections p = 7.45 × 10⁻¹⁷, δ = −0.727; Clinical Endoscopy p = 7.78 × 10⁻⁶⁵, δ = −0.920; Pooled p = 9.15 × 10⁻⁸², δ = −0.698), whereas Stage Puppetry matches MSVD (17.9% vs. 21.3%, MWU p = 0.346, δ = +0.088) yet exhibits a **4.3× higher FPR than the in-bundle UCF101 control** (17.9% vs. 4.2%, Fisher's exact p = 0.0102, OR = 4.99×, MWU p = 0.0218 on N = 39) while UCF101 scores higher than MSVD (p = 4.92 × 10⁻⁸) (Figure 1).

![Figure 1: Detection curves and real-video false alarm rates across five audited domains](reports/figures/branch1_fig1_roc_and_fpr.png)
*Figure 1: (a) Detection curves comparing each audited real domain and MSVD against 3,400 Sora and VEO3 clips (95% bootstrap CIs in legend); (b) Percentage of genuine real videos wrongly flagged as AI at standard (< 0.090) and balanced (< 0.164) cutoffs with 95% Wilson bars.*

#### Branch 2 Results: 27,773 AI Clips Across 12 Generators

| AI Video Generator | Clips (N) | Miss @ Standard (≥ 0.090) | Miss @ 10% Real False Alarms | Miss @ 5% Real False Alarms | Separation (ROC AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sora (ComGenVid) | 1,700 | **25.8%** (438) | **48.9%** (831) | **65.4%** (1,111) | 0.840 |
| VEO3 (ComGenVid) | 1,700 | **20.5%** (349) | **41.6%** (707) | **59.5%** (1,011) | 0.865 |
| Pooled Sora + VEO3 | 3,400 | **23.1%** (787) | **45.2%** (1,538) | **62.4%** (2,122) | **0.852** |
| ZeroScope-576w (VF — Hardest) | 2,022 | 25.4% | **67.7%** | **81.8%** | 0.787 |
| Pika (VF) | 1,906 | **26.8%** | **58.7%** | **71.6%** | 0.798 |
| VideoCrafter2 (VF — Easiest) | 3,543 | 3.6% | 20.5% | 34.7% | 0.937 |
| Pooled VideoFeedback (10 models) | 24,373 | **16.7%** (4,070) | **47.8%** (11,651) | **63.5%** (15,477) | **0.847** |

Even at the aggressive 0.090 cutoff, **218 frontier AI clips (6.4%)** — 7.3% of Sora and 5.5% of VEO3 — score higher than the median real video in MSVD (0.240), and 21 AI clips exceed 0.50. Sora slips past detection significantly more often than VEO3 (p = 7.60 × 10⁻⁶, δ = +0.089), driven entirely by more realistic single frames (p = 4.04 × 10⁻²⁵) while both models match on motion (p = 0.513) (Figure 2).

![Figure 2: AI miss rates across 12 generators and the false-alarm vs. miss-rate tradeoff](reports/figures/branch2_fig1_fnr_and_12generators.png)
*Figure 2: (a) AI miss rates across all 12 generators at the 10% real false-alarm cutoff and standard 0.090 cutoff; (b) Tradeoff curve showing severe low-FPR misses and how stricter score-combining rules (Geometric mean, Min) backfire.*

## 4. Deep Analysis of Test Results

### 4.1 Where Real-Video Failure Peaks, Physical Signatures, and Confound Controls

Breaking Branch 1 down by single-frame versus motion branch (Figure 3) and across all six feature bands (Figure 4) reveals **where STALL succeeds and fails most sharply** — and uncovers three distinct physical failure signatures:

- **Highest success — everyday cameras and normal-lighting stage footage:** UCF101 (ROC AUC **0.939**) and Stage Puppetry (**0.900**) keep deviation near VATEX's baseline (1.0) across all six bands. Even though puppets look unusual semantically, Stage Puppetry matches MSVD statistically (p = 0.346); only **7 of 39** clips failed (< 0.090), concentrated in dim or water-stage scenes whose finest frame tail jumped sharply (PC 769–1024 = **2.06 vs. 1.16**, p = 3.90 × 10⁻⁶).
- **Partial failure — Underwater video breaks single frames only:** Light scattering and red-channel loss drive the finest frame tail to **2.57** (leaving **82.8%** of clips below 0.05 on single frames and flipping frame ROC AUC to **0.436**), while rigid-body swimming keeps the motion tail normal (**1.43** vs. MSVD 1.44; motion AUC **0.782**).
- **Severe motion failure — Water reflections flip motion backward:** Rippling surfaces warp reflected shapes non-rigidly between frames, driving the motion tail to **2.16** (matching Sora's 2.22) and flipping motion ROC AUC to **0.435**, pulling overall separation down to a coin flip (**0.538**, 95% CI [0.465, 0.605]).
- **Total failure — Clinical endoscopy flips both branches backward:** A dark circular camera mask, glossy wet tissue, and moving coaxial illumination push both the frame tail (**2.92** > Sora's 2.65) and motion tail (**2.35** > Sora's 2.22 and VEO3's 2.21) past AI levels, flagging **122/122** real clinical videos (94.3% < 0.05; ROC AUC **0.306**).

![Figure 3: Single-frame versus motion score scatter and branch-by-branch separation](reports/figures/branch1_fig2_spatial_temporal_scatter.png)
*Figure 3: (a) Scatter of single-frame and motion scores across all 453 audited real clips and 900 sampled Sora/VEO3 clips; (b) Separate ROC AUC for combined, single-frame, and motion scores showing single-branch vs. dual-branch inversions.*

![Figure 4: Deviation profiles across six feature bands for real domains versus Sora and VEO3](reports/figures/branch1_fig3_6band_pca_profiles.png)
*Figure 4: Average deviation from normal VATEX real video (1.0 = typical) across six PCA feature bands for single frames (left) and frame-to-frame motion (right).*

Crucially, controlled tests rule out three alternative explanations (Figure 5):
1. **Not resolution or darkness:** Holding video sharpness high (HD ≥ 720p), false alarms at < 0.090 still climb from **16.0%** (Puppetry) → **60.4%** (Underwater) → **85.3%** (Water Reflections) → **100.0%** (Endoscopy). Holding brightness high (≥ 90), Water Reflections are **brighter** (median **127.7**) than UCF101 (**116.5**) yet suffer **83.9%** false alarms versus UCF101's **4.7%**, while Endoscopy remains **100.0%**. True rank-transformed nested OLS controlling for ranked pixels, brightness, frame rate, motion spread, and aspect ratio confirms a large independent optical-domain effect (**ΔR² = +0.199, nested F = 87.04, CR1 cluster-robust F = 72.86, p < 10⁻¹⁶, cluster-permutation p = 0.0005**; within-Underwater bitrate bits/pixel ρ = −0.037, p = 0.681; endoscopic circular border-mask fraction remains external to the embedding bundle).
2. **Not a single glitchy transition:** Replacing STALL's worst-pair temporal rule with the second-worst pair lifts **0.0%** of temporally failing optical clips (T < 0.05) to normal motion (T_2nd ≥ 0.20; versus 2.55% on MSVD).
3. **Mid-spectrum Real<AI inversion vs. tail magnitude dominance:** Across the 295 pooled optical clips, `PC 769–1024` dominates within-clip Mahalanobis magnitude (`ρ = −0.974`) yet yields **ROC AUC = 0.504** (zero Real<AI inversion), whereas the actual Real<AI spatial inversion (**Full Spatial AUC = 0.424**) originates in mid-spectrum bands `PC 129–512` (bands 1–6 score 0.447, 0.402, **0.256**, **0.382**, 0.404, and **0.504**).

![Figure 5: Confound checks for brightness and HD resolution plus tail-score correlation](reports/figures/branch1_fig4_confound_controls.png)
*Figure 5: (a) False alarm rates persist cleanly within well-lit (brightness ≥ 90) and HD (≥ 720p) subsets; (b) Near-deterministic link (ρ = −0.974) between the finest 256 frame details and STALL's single-frame score across all 453 audited real clips.*

### 4.2 Where AI Detection Fails, Why Naive Fixes Backfire, and What Signals Survive

Analyzing all 787 missed Sora and VEO3 videos (≥ 0.090) exposes both *how* modern AI evades STALL and *which suspected causes turned out to be wrong* (Figure 6):

- **Generational shift toward Type A (smooth motion hides fake frames):** **47.6% of missed VEO3 clips** (166/349) and **31.7% of missed Sora clips** (139/438) — **38.8% combined**, up from **23.9%** in VideoFeedback — already fail STALL's single-frame check (< 5%, including **10.3% of missed VEO3 clips** below 1%!), yet escape because smooth motion pulls the simple average above cutoff. Meanwhile, Type B (odd motion rescued by a realistic frame) drops from **12.9%** in VideoFeedback to just **0.9%** on VEO3 (2.2% combined), while Type C (passes both branches) makes up **59.1%** (19.9% strongly ≥ 15% on both).
- **Why stricter AND-style combining backfires (Pareto Trap, Figure 2b):** Replacing 0.5 × (Frame + Motion) with geometric mean $\sqrt{S \cdot T}$, harmonic mean, Fisher log-sum, or $\min(S, T)$ *worsens* realistic deployment misses: $\min(S, T)$ drives Sora misses at 5% false alarms from **65.4% → 85.2%** (geometric mean: 77.1%), pooled misses from **62.4% → 81.2%**, Sora misses at 10% false alarms from **48.9% → 59.9%**, VideoFeedback AUC from **0.847 → 0.817**, and Branch 1 optical AUC from **0.532 → 0.443**. Because **22.5% of normal MSVD real clips** (and 82.8% of Underwater real clips) naturally dip below 5% on the spatial branch, stricter AND rules penalize real videos faster than AI videos.
- **Ruling out natural-data pooling and metadata suspects:** The identical-frame loophole (`src/stall.py`, line 285) occurred in **0 of 3,400** natural Sora/VEO3 clips (though it remains an exploitable adversarial bug). Recalibrating 11 alternative pooling rules on VATEX confirmed that STALL's original best-frame / worst-motion rule (ROC AUC **0.8525**, 45.2% missed at 10% FPR) still beats 75th-percentile (0.8457), average (0.8404), median (0.8399), and average + average (0.8212, 57.4% missed) because real MSVD varies more across 16 frames than VEO3 (max minus median log-likelihood 70.8 vs. 48.6–53.7). Sora miss rates are also independent of orientation (Kruskal–Wallis H = 1.29, p = 0.524; all 1,700 VEO3 clips share identical 1280×720, 8s, 24fps settings).

![Figure 6: Anatomy of missed Sora and VEO3 videos and comparison with VideoFeedback](reports/figures/branch2_fig2_evasion_archetypes_and_fusion.png)
*Figure 6: (a) Distribution of all 3,400 Sora and VEO3 clips across the four pass/fail archetypes; (b) Generational shift toward Type A (motion masking fake frames) in VEO3 and Sora compared with VideoFeedback.*

- **What properties the hardest missed AI clips reveal (Figure 7):** Top missed Sora and VEO3 clips (≥ 0.240, n = 218) are active clips (speed correlation ρ = +0.454 Sora, +0.396 VEO3, p < 10⁻⁶⁴) that match MSVD across all six PCA bands (VEO3's motion tail averages **1.19**, even smoother than MSVD's 1.44, p = 4.31 × 10⁻¹¹). **Yet four simple unnormalized motion clues discarded by STALL still separate already-missed AI clips from real MSVD:** on missed VEO3 (n = 349), **path smoothness** achieves **ROC AUC = 0.688** (p = 1.62 × 10⁻²⁸; **0.640** on ≥ 0.240), **motion speed** **0.674** (p = 1.26 × 10⁻²⁴), and **scene variety** **0.644** (p = 2.39 × 10⁻¹⁷); on missed Sora (n = 438), **pacing regularity** achieves **0.599** (p = 1.63 × 10⁻¹⁰; **0.615** on ≥ 0.240). Additionally, slicing 2-second clips into two 1-second halves and evaluating at the **1-second real-only 10% FPR cutoff (`tau10_1s = 0.0331`)** causes **15.9%** label disagreement, and picking the higher-scoring 1-second half lifts frontier FNR@10% to **58.6%** (vs. 50.7% / 50.6% per half), flipping **24.8%** of 2s-caught clips.

![Figure 7: Six-band mimicry of top missed AI clips and discarded motion clues that still catch them](reports/figures/branch2_fig3_spectral_and_kinematic_signatures.png)
*Figure 7: (a) Top missed Sora and VEO3 clips (≥ 0.240) replicate MSVD real video across all six feature bands; (b) Four motion clues discarded by STALL still achieve ROC AUC 0.60–0.69 on AI clips STALL completely missed.*

### 4.3 Which Parts of Our Hypotheses Were Confirmed vs. Refuted

| ID | Hypothesis / Question Tested | Verdict | Core Quantitative Outcome |
| :-: | :--- | :--- | :--- |
| H1 | Non-everyday camera optics cause severe real-video false alarms | **Confirmed** | Endoscopy **100.0%**, Water Reflections **84.4%**, Underwater **47.7%** false alarms (pooled AUC **0.532**, p = 9.15 × 10⁻⁸²). |
| H2 | Branch 1 false alarms are merely low resolution or dim lighting | **Refuted** | Persists in HD ≥ 720p (16% → 100%) and bright clips ≥ 90 (4.7% → 83.9% → 100%); rank-OLS **CR1 F = 72.86, p < 10⁻¹⁶**. |
| H3 | Unusual visual content (Stage Puppetry) is enough to break STALL | **Mixed (N = 39)** | Matches MSVD (17.9% vs. 21.3%, p = 0.346, AUC **0.900**), yet 4.3× higher FPR than UCF101 (4.2%, Fisher's p = 0.0102). |
| H4 | Optical motion failures stem from a single noisy frame jump | **Refuted** | Switching worst pair to 2nd-worst lifts **0.0%** of temporally failing optical clips (T < 0.05) to normal motion (T_2nd ≥ 0.20; vs. 2.55% on MSVD). |
| H5 | AI videos evade STALL heavily at realistic false-alarm budgets | **Confirmed** | At 10% real FPR: **48.9%** Sora, **41.6%** VEO3, **47.8%** VideoFeedback missed (**62.4%** frontier missed at 5%). |
| H6 | Averaging allows smooth motion to mask fake single frames | **Confirmed + Trap** | **47.6%** of missed VEO3 clips score < 5% on frames (10.3% < 1%), yet stricter AND rules worsen low-FPR misses. |
| H7 | Best-frame pooling or identical-frame bugs drive natural AI misses | **Refuted naturally** | **0/3,400** natural frontier clips freeze frames; max/min pooling beats average/median after exact VATEX recalibration. |
| H8 | STALL's finest tail is fragile while discarded motion clues survive | **Confirmed (Embed-Space Bound)** | Fake-only halving of PC 769–1024 (99.0% match; embedding-space upper bound, pixel-space untested) lifts misses to **77.4%** (AUC **0.555**); discarded motion clues hold **0.60–0.69** AUC. |

## 5. Proving the Unified Hypothesis From STALL's Model and Paper

Synthesizing our test results with STALL's exact mathematics (`src/stall.py`, `src/whitening_transform.py`, `precomputed/stall_params_vatex_dino_v3.npz`) and the core assumptions of Ben-Hayun et al. (CVPR 2026) proves *why* Branch 1 and Branch 2 are two halves of one unified mechanism:

1. **Proof 1 — Single-domain isotropic Gaussian whitening creates a 3.13% vs. 498.8× Tail-Dominance Paradox:** The STALL paper assumes that rescaling DINOv3 embeddings $x_t$ and unit-scaled differences $u_t = (x_{t+1} - x_t)/\|x_{t+1} - x_t\|_2$ onto a standard Gaussian $\mathcal{N}(0, I_D)$ turns real-video likelihood into an equal-weight squared sum:
   $$-\log p(y) \propto \sum_{k=1}^{D} y_k^2 = \sum_{k=1}^{D} \frac{1}{\lambda_k} \left((x - \mu)^\top v_k\right)^2, \quad \mathbb{E}_{\text{VATEX}}[y_k^2] = 1.0$$
   (Note: DINOv3's final LayerNorm restricts all 1,024 outputs onto a 1,023-degree-of-freedom hyperplane; `src/whitening_transform.py`'s original `eigenvalues > 0` filter therefore dropped the zero-variance 1,024th axis in the motion matrix — leaving 1,023 columns — while tiny positive float32 rounding let it survive in the spatial matrix; our updated `src/whitening_transform.py` now uses `float64` symmetrized covariance with relative tolerance `eigenvalues > 1e-6 * eigenvalues[0]`.) Recovering ridge-subtracted eigenvalues $\lambda_k^{\text{raw}} = \max(1 / \|W_{:,k}\|_2^2 - 10^{-5}, 0)$ directly from VATEX (Figure 8a) proves an extreme distortion: the 64 broadest scene directions (PC 1–64) hold **41.51%** of raw variation yet point *backward* on ComGenVid (ROC AUC **0.233** spatial, **0.264** temporal), whereas the 256 quietest micro-details (PC 769–1024) hold just **3.13%** (`3.127%`) of variation yet receive **498.8×** effective whitening weight (motion tail PC 769–1023 holds **6.45%** at **17.5×** boost). Using **only** PC 769–1024 achieves spatial ROC AUC **0.863** on ComGenVid and dictates within-real score magnitude across our 453 real clips (**ρ = −0.974** spatially, **ρ = −0.944** temporally), while on Pooled Optical vs. AI `PC 769–1024` yields **AUC = 0.504** (with Real<AI inversion driven by `PC 129–512`, AUC **0.256–0.382**).
2. **Proof 2 — Theoretical white-box fake-only embedding bound vs. symmetric detector damping (Figure 8b):** To bound embedding-space tail sensitivity, we projected *only* the 3,400 Sora and VEO3 embeddings along PC 769–1024 while leaving real MSVD untouched (an asymmetric white-box upper bound not yet verified in uint8 RGB + H.264 pixel space). Raw DINOv3 features stay **99.0% identical** (cosine similarity 0.9896), yet STALL's AI miss rate at 0.090 jumps from **23.1% → 77.4%** and ROC AUC collapses from **0.8525 → 0.5545** (zeroing PC 769–1024 reaches **95.8%** missed, ROC AUC **0.4006**). By contrast, **symmetric detector-side ridge damping** applied identically to real and fake clips (`ShrinkLog/ShrinkPct 2e−2, 1e−3`, Section 6.1) reduces ComGenVid ROC AUC by only **−0.0188** (**0.8525 → 0.8337**).
3. **Proof 3 — Geometric mirror collision in the 3.13% tail plane (Figure 9):** Plotting all groups in (Spatial PC 769–1024, Temporal PC 769–1023) closes the logical loop visually and mathematically (group means below; Figure 9b plots group medians with IQRs): **Zone 1** places top missed Sora/VEO3 clips right inside normal real video; **Zone 2** places real Underwater video (2.57, 1.43) on the exact same coordinates as Type A motion-masked AI (2.40, 1.36); and **Zone 3** places real Endoscopy (2.92, 2.35) and Water Reflections (2.39, 2.16) directly inside caught Sora/VEO3 AI (3.01–3.40, 2.42–2.48). Simultaneously, the paper's assumption that consecutive differences must be unit-normalized erases the raw physical motion invariants that separate real cameras from AI even when visual optics shift completely.

![Figure 8: STALL's 498.8x tail weight imbalance and white-box stress test on 3,400 AI clips](reports/figures/branch2_fig4_spectral_duality_and_perturbation.png)
*Figure 8: (a) Share of normal VATEX real-video variation versus relative weight boost across six PCA bands; (b) Theoretical white-box embedding-space upper bound (asymmetric fake-only projection; pixel-space realizability untested) showing that halving only PC 769–1024 (99.0% feature match) lifts frontier AI misses to 77.4% and drops ROC AUC to 0.55.*

![Figure 9: Score overlap and three real-vs-AI collision zones in STALL's finest visual details](reports/figures/unified_fig0_dual_failure_overview.png)
*Figure 9: (a) Unified score overlap showing genuine optical videos dropping below missed Sora and VEO3 clips; (b) Three collision zones in the smallest 25% of frame and motion features proving both failure branches are mirror halves of one mechanism.*

## 6. Proposed Improvement (STALL+K): Ablations, Implementation, Proof & Honest Tradeoffs

### 6.1 Two Valuable Negative Findings: Why Spectral Shrinkage and One-Sided Motion Rules Fail

Guided by our proof in Section 5, we first evaluated two tempting fixes across all 34,004 videos — and both produced instructive negative results that directly shaped our final design:

- **Negative Finding A — Controlled `ShrinkLog` / `ShrinkPct` failure (why smoothing eigenvalues cannot cure STALL):** Isolating pure spectral ridge shrinkage $w_k \propto \lambda_k^{\text{raw}}/(\lambda_k^{\text{raw}} + \gamma)$ on standard unit transitions $u_t$ with linear Mahalanobis energies mapped through 5-fold real percentiles and our smooth motion guard $w_{\text{act}}$ proves that spectral damping still harms **every clean benchmark**:
  1. Unshrunk top-1021 recalibration (`ShrinkLog 0, 0`) stays close to Official STALL (**0.8502** CGV, **0.8399** VF, **0.514** Optical, 1s disagreement **15.4%** at 1s-calibrated `tau10_1s`).
  2. Adding ridge shrinkage (`ShrinkLog/ShrinkPct 2e−2, 1e−3` and `5e−2, 2e−3`) hardens against fake-only 50% tail damping (**0.555 → 0.680 / 0.700**) and trims 1s half-window disagreement (**15.9% → 13.7% / 12.4%**), yet degrades clean detection everywhere: ComGenVid AUC falls to **0.8337 / 0.8285** (FNR@10% **54.9% / 56.9%**, FNR@5% **76.3% / 78.6%**), blind VideoFeedback drops to **0.7956 / 0.7792** (macro-AUC **0.7953 / 0.7795**, FNR@10% **64.0% / 69.3%**), and Optical AUC drops to **0.477 / 0.461** (while the continuous guard fixes frozen-frame detection to **0.883 / 0.879**, `Frz vs. RealFreeze = 0.802 / 0.793`).
  *Scientific takeaway:* On DINOv3, STALL's clean discrimination resides heavily in the 3.13% tail while non-VATEX optical domains invert across mid-spectrum `PC 129–512`, so symmetric detector-side eigenvalue shrinkage removes clean detection power faster than it removes optical bias.

- **Negative Finding B — One-Sided STALL+K collapses on flickery 2023 AI and dips Stage Puppetry (Figure 10a):** Our first kinematic prototype combined three discarded motion features using **hand-picked directional signs** (+0.45 speed, −0.40 path smoothness, +0.15 pacing rhythm) — assuming faster, less linear motion is always "more real." On ComGenVid (where Sora and VEO3 are over-smoothed) and optical cameras, One-Sided STALL+K (β = 0.15) looked strong (ComGenVid **0.8710**, Optical **0.669**). **However, blind validation on 28,453 VideoFeedback clips exposed a severe failure:** plotting all 34,004 clips reveals that **all seven real camera domains sit inside one middle "Goldilocks" motion band**, whereas AI generators miss from opposite sides — modern smooth models (**Sora, VEO3, Pika, VideoCrafter2**) undershoot, while flickery 2023 models (**Text2Video-Zero, LVDM, ZeroScope-576w, ModelScope**) overshoot. Hand-picked one-sided signs crash blind VideoFeedback AUC from **0.8470 → 0.7603 (−0.087, p < 0.001, macro-AUC 0.7853)**, spike pooled FNR@10% from **47.8% → 70.0%**, and degrade real **Stage Puppetry** (**0.900 → 0.878** at β = 0.15, raising Puppetry FPR@10% from **2.6% → 12.8%**).

### 6.2 Implementation of True Two-Sided STALL+K (Continuous Motion Guard, Unconstrained Cadence-Normalized 4D Kinematics, 0 AI Labels)

To eliminate hand-picked AI-era signs, $\delta$-drift step cliffs, `log1p` lower-tail walls, FPS-rounding cadence artifacts, and OOF-vs-full scoring asymmetries, we implemented **True Two-Sided STALL+K** with zero backbone changes, zero AI labels, and strictly real-only quantile cutoffs:

1. **Continuous spatial-fallback motion guard ($w_{\text{act}}$):** Replaces both `src/stall.py` line 285's +∞ frozen-clip bug (which now falls back to `spat_pct` on all-static clips) and discontinuous `zero_frac >= 0.5 -> 0.0` clamping with a smooth active-transition weight $w_{\text{act}} = \text{mean}\!\left(\|\Delta x_t\|_2^2 / (\|\Delta x_t\|_2^2 + \tau_0^2)\right)$ ($\tau_0 = 10^{-2}$). As motion vanishes ($\delta \le 10^{-3}$), scores fall back continuously to spatial-only $S_{\text{pct}}$, closing both the $\delta$-drift evasion and the `100.0%` static-real collapse (`Frz` vs. `RealFreeze` AUC = **0.814** = spatial-only AUC).
2. **Unconstrained, cut-tolerant, cadence-normalized 4D real-only kinematic Gaussian ($K_{\text{pct}} \in [0, 1]$):** Normalizes consecutive embedding step norms by exact frame-index timestamp deltas $\Delta t_t / 0.125$ (removing 3-vs-4 frame rounding oscillation on 29.97/30 FPS videos), replaces cut-fragile `std/mean` with robust `step_iqr_ratio = (Q75 − Q25) / max(med_step, 1e-6)`, and maps features to unconstrained marginals $k = [\log(\max(\text{med\_step}, 10^{-6})),\; \operatorname{arctanh}(\operatorname{clip}(\text{dir\_coh}, -0.999, 0.999)),\; \log(\max(\text{step\_iqr\_ratio}, 10^{-6})),\; \log(\max(\text{spread}, 10^{-6}))]$. Fits a 4×4 `float64` Gaussian via symmetric 5-fold OOF with Hotelling OOF scaling $\frac{N_{\text{tr}}(N_{\text{tr}}-p-1)}{(N_{\text{tr}}-1)(N_{\text{tr}}+1)}$ (condition number **80.0** on MSVD real, **67.4** on VF real) and scores all external/fake clips via the ensemble average of the exact same 5 fold models.
3. **Continuous arithmetic fusion:** $S_{\text{STALL+K}}(V) = (1 - w_{\text{act}})\, S_{\text{pct}} + w_{\text{act}}\!\left[(1 - \beta)\,\tfrac{1}{2}(S_{\text{pct}} + T_{\text{pct}}) + \beta\, K_{\text{pct}}\right] \in [0, 1]$ (default $\beta = 0.15$).

### 6.3 Comparative Proof Across All 34,004 Videos & All 10 Blind VideoFeedback Generators

All methods were benchmarked identically with symmetric 5-fold real-only calibration and strictly real-only thresholds (`tau10`, `tau05`, `tau10_1s`; zero fake labels in calibration or thresholding) (Figure 10b):

| Method (MSVD Real 5-Fold Calibration, 0 AI Labels) | ComGenVid Dev (Pooled [Sora / VEO3] AUC · FNR@10% / @5%) | VideoFeedback Blind (Pooled / Macro AUC · Pooled / Macro FNR@10%) | Stage Puppetry (AUC · FPR@10%) | Optical / Endoscopy (AUC · End FPR@10%) | Attacks: Damp50 / Frozen / Frz-vs-RF (AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Official STALL (Baseline) | 0.8525 [0.840 / 0.865] · 45.2% / 62.4% | **0.8470 / 0.8440 · 47.8% / 48.4%** | 0.900 · 2.6% | 0.532 / 0.306 · 91.8% | 0.555 / 0.182 / 0.814 |
| **STALL + Continuous Guard Only (β = 0)** | 0.8525 [0.840 / 0.865] · 45.2% / 62.4% | **0.8471 / 0.8441 · 47.8% / 48.3%** | 0.900 · 2.6% | 0.532 / 0.306 · 91.8% | 0.555 / **0.946** / 0.814 |
| ShrinkLog / ShrinkPct (2e−2, 1e−3) [Negative] | 0.8337 [0.820 / 0.848] · 54.9% / 76.3% | 0.7956 / 0.7953 · 64.0% / 64.0% | 0.898 · 2.6% | 0.477 / 0.304 · 85.2% | **0.680** / 0.883 / 0.802 |
| One-Sided STALL+K (β = 0.15) | **0.8710** [0.848 / 0.894] · 36.4% / 50.8% | **0.7603 / 0.7853 · 70.0% / 63.0%** | **0.878 · 12.8%** | **0.669** / 0.571 · 53.3% | 0.624 / 0.976 / 0.814 |
| One-Sided STALL+K (β = 0.20) | 0.8697 [0.844 / 0.896] · 37.4% / 50.6% | **0.7347 / 0.7660 · 71.1% / 64.0%** | **0.870 · 12.8%** | 0.686 / 0.607 · 46.7% | 0.645 / 0.979 / 0.814 |
| Two-Sided STALL+K (β = 0.10) | 0.8603 [0.839 / 0.881] · 42.4% / 53.6% | 0.8356 / 0.8314 · 54.7% / 55.3% | **0.907** · 2.6% | 0.600 / 0.468 · 59.8% | 0.588 / 0.975 / 0.814 |
| **Two-Sided STALL+K (β = 0.15)** | 0.8558 [**0.832** / **0.880**] · 43.0% / **55.1%** | **0.8268 / 0.8222 · 58.0% / 58.5%** | **0.906** · 5.1% | **0.610 / 0.506 · 51.6%** | **0.603 / 0.979** / 0.814 |
| Two-Sided STALL+K (β = 0.20) | 0.8487 [0.822 / 0.875] · 44.1% / 57.5% | 0.8171 / 0.8120 · 60.7% / 61.3% | 0.904 · 5.1% | 0.617 / 0.534 · 43.4% | 0.616 / 0.982 / 0.814 |
| Two-Sided 4D Kinematic Alone | 0.6571 [0.598 / 0.716] · 72.5% / 81.9% | 0.6236 / 0.6152 · 80.5% / 81.7% | 0.726 · 7.7% | **0.639 / 0.661 · 13.1%** | 0.668 / 0.974 / 0.814 |

Paired bootstrap (`B = 2,000` on VideoFeedback, `B = 1,000` on ComGenVid/Branch 1) confirms that **Two-Sided STALL+K (β = 0.15)** significantly beats **Official STALL** on VEO3 (**+0.0149**, 95% CI [+0.0084, +0.0210], p < 0.001; FNR@10% **41.6% → 35.5%**, FNR@5% **59.5% → 46.6%**), Pooled Optical (**+0.0779**, p < 0.001), Endoscopy (**+0.1999**, p < 0.001), and 50% Tail-Damp (**+0.0481**, p < 0.001), and beats **One-Sided STALL+K (β = 0.15)** by **+0.0665** (p < 0.001) on VideoFeedback and **+0.0276** (p < 0.001) on Stage Puppetry. However, on **standalone Sora** Two-Sided STALL+K **significantly regresses** (**0.8402 → 0.8320, Δ = −0.0083**, 95% CI [−0.0150, −0.0016], **p = 0.012**; FNR@10% worsens **48.9% → 50.5%**, FNR@5% 65.4% → 63.5%), leaving the pooled **ComGenVid** dev gain modest and non-significant (**+0.0033**, 95% CI [−0.0025, +0.0099], p = 0.280), while on **blind VideoFeedback** Two-Sided STALL+K **significantly regresses** vs. Official STALL (**−0.0202**, 95% CI [−0.0250, −0.0158], p < 0.001).

#### Branch 1 Before/After Comparison at Matched Section 3 Operating Points (No Threshold Shifting)

Because Section 3 evaluates Branch 1 at `< 0.090` (**21.3%** MSVD FPR) and `< 0.164` (**35.5%** MSVD FPR) whereas mixing $K_{\text{pct}}$ shifts the score scale upward (MSVD's 10th percentile rises from `0.0380 → 0.1000`, so the raw `< 0.0903` cutoff shifts MSVD's own real FPR from **21.3% → 8.4%**), comparing raw `< 0.0903` alone conflates detector gains with threshold tightening. The table below reports **exact matched MSVD-FPR operating points** corresponding to Section 3 (`21.3%` and `35.5%` MSVD FPR) alongside `10%` and `5%` MSVD FPR and raw `< 0.0903` (`STALL_FrozenPatch_Only` matches Official STALL identically on every row):

| Audited Real Domain (N) | ROC AUC (Off → 2S β=0.15) | Matched `< 0.090` [21.3% MSVD FPR: `< 0.0903` → `< 0.1515`] | Matched `< 0.164` [35.5% MSVD FPR: `< 0.1638` → `< 0.2124`] | Matched 10% MSVD FPR (`< 0.0380` → `< 0.1000`) | Matched 5% MSVD FPR (`< 0.0197` → `< 0.0728`) | Raw `< 0.0903` (MSVD: 21.3% → 8.4%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UCF101 Control (119) | 0.939 → 0.934 | 4.2% → **8.4%** | 19.3% → 16.8% | 0.8% → 0.8% | 0.0% → 0.0% | 4.2% → 0.0% |
| Stage Puppetry (39) | 0.900 → 0.906 | 17.9% → 12.8% | 28.2% → 23.1% | 2.6% → **5.1%** | 0.0% → 0.0% | 17.9% → 2.6% |
| Underwater (128) | 0.746 → **0.737** | 47.7% → 43.8% | 75.8% → 70.3% | 14.8% → **18.0%** | 4.7% → **12.5%** | 47.7% → 15.6% |
| Water Reflections (45) | 0.538 → **0.531** | 84.4% → 80.0% | 93.3% → **95.6%** | 46.7% → 46.7% | 24.4% → **37.8%** | 84.4% → 42.2% |
| Clinical Endoscopy (122) | 0.306 → **0.506** | 100.0% → **89.3%** | 100.0% → **100.0%** | 91.8% → **51.6%** | 73.0% → **36.1%** | 100.0% → 44.3% |
| **Pooled 3 Optical (295)** | 0.532 → **0.610** | 74.9% → **68.1%** | 88.5% → 86.4% | 51.5% → **36.3%** | 35.9% → **26.1%** | 74.9% → 31.5% |

At matched Section 3 operating points, Endoscopy false alarms remain severe (**89.3%** at matched `< 0.090` and **100.0%** at matched `< 0.164`), UCF101 doubles (**4.2% → 8.4%** at matched `< 0.090`), and at strict `10%`/`5%` MSVD FPR budgets **2 of 3 optical domains fail to improve** (Underwater and Water Reflections both regress in AUC and FPR@5%).

![Figure 10: Real-camera Goldilocks motion band and four-way method comparison across 34,004 videos](reports/figures/improvement_fig10_stall_plus_k.png)
*Figure 10: (a) Median cadence-normalized speed versus path smoothness showing all seven real domains inside one middle "Goldilocks" band missed from opposite sides by modern smooth AI and flickery 2023 AI; (b) Four-way ROC AUC comparison of Official STALL, controlled ShrinkLog, One-Sided STALL+K, and Two-Sided STALL+K across 34,004 videos and two attacks.*

#### Does STALL+K Help or Hurt Older Flickering Generators on Blind VideoFeedback? (All 10 Models)

Disaggregating all **24,373 AI clips across 10 unseen VideoFeedback generators** (versus 4,080 DiDeMo+Panda70M real clips, Figure 11a) exposes a decisive post-audit finding: once FPS-rounding cadence artifacts (`Δt`) and cut-fragile `std/mean` are corrected, **Two-Sided STALL+K (β = 0.15) avoids One-Sided's catastrophic collapses (−0.11 to −0.20) yet improves only 2 of 10 VideoFeedback generators (`Pika +0.0229`, `Text2Video-Zero +0.0146`) while regressing on 8 of 10 generators in AUC and 8 of 10 in FNR@10%**:

| Blind VideoFeedback Model (N) | Median Speed / Smoothness (IQR Ratio) | Official STALL (AUC · FNR@10%) | One-Sided β = 0.15 (AUC · Δ) | **Two-Sided β = 0.15 (AUC · Δ · FNR@10%)** | 2S Kin Alone (AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pika (1,906 — Smooth) | 1.92 / −0.18 (0.26) | 0.798 · 58.7% | **0.852 (+0.054)** | **0.821 (+0.023) · 51.7%** | 0.716 |
| Text2Video-Zero (4,519 — Flickery) | 6.05 / −0.42 (0.32) | 0.836 · 48.0% | 0.638 (**−0.198**) | **0.851 (+0.015) · 47.8%** | **0.737** |
| SoRA-Clip (898 — Smooth) | 2.83 / −0.22 (0.25) | 0.831 · 48.6% | 0.838 (+0.007) | 0.815 (**−0.016**) · 56.5% | 0.635 |
| LaVie-base (2,789 — Middle) | 3.06 / −0.28 (0.31) | 0.823 · 54.6% | 0.782 (−0.042) | 0.802 (**−0.021**) · 62.7% | 0.594 |
| ModelScope (3,772 — Flickery) | 4.47 / −0.35 (0.26) | 0.822 · 56.0% | 0.693 (**−0.129**) | 0.793 (**−0.029**) · 71.0% | 0.563 |
| ZeroScope-576w (2,022 — Flickery) | 4.67 / −0.31 (0.41) | 0.787 · 67.7% | 0.674 (**−0.113**) | 0.758 (**−0.030**) · 74.6% | 0.520 |
| Fast-SVD (959 — Smooth) | 2.02 / −0.22 (0.28) | 0.884 · 34.3% | **0.896 (+0.012)** | 0.853 (**−0.031**) · 48.0% | 0.630 |
| VideoCrafter2 (3,543 — Smooth) | 1.74 / −0.22 (0.36) | 0.937 · 20.5% | **0.944 (+0.006)** | 0.902 (**−0.035**) · 35.8% | 0.684 |
| AnimateDiff (992 — Middle) | 2.68 / −0.25 (0.27) | 0.846 · 48.6% | 0.836 (−0.010) | 0.809 (**−0.037**) · 64.0% | 0.563 |
| LVDM (2,973 — Flickery) | 5.20 / −0.36 (0.27) | 0.875 · 46.6% | 0.700 (**−0.175**) | 0.818 (**−0.057**) · 73.3% | 0.511 |

### 6.4 Honest Disclosure of All Tradeoffs, Calibration Mismatches & Static-Real Risks

To prevent overclaiming, we disclose five concrete methodological tradeoffs and limitations measured directly across our full 34,004-video benchmark:

1. **Dev-set selection boundaries & holdout integrity:** Although the 4D real-only Gaussian parameters $(\mu_k, \Sigma_k)$ use **zero AI labels** and strictly real-only thresholds, the four kinematic features and $\beta = 0.15$ were originally explored on ComGenVid while inspecting VideoFeedback to reject One-Sided signs — meaning neither ComGenVid nor VideoFeedback is a pristine hyper-parameter holdout, and unadjusted p-values reflect post-selection exploration.
2. **MSVD (1,698) vs. VATEX (33,976) calibration mismatch — checked via reverse-blind swap (DiDeMo+Panda70M, N = 4,080):** STALL's published `precomputed/stall_params_vatex_dino_v3.npz` omits raw 33,976 VATEX embeddings, forcing 4D kinematic calibration on MSVD (1,698) or VideoFeedback Real (4,080). Under **100% blind reverse calibration on 4,080 VideoFeedback Real clips** (symmetric 5-fold ensemble, β = 0.15): ComGenVid blind AUC is **0.8494** (**−0.0030** vs. Official STALL's 0.8525 — with **Sora dropping to 0.8265**, FNR@10% **51.9%** / @5% **64.9%**, while VEO3 rises to **0.8723**, FNR@10% **37.7%** / @5% **49.2%**, pooled FNR@10% / @5% **44.8% / 57.1%**), Pooled Optical rises to **0.592** (Endoscopy **0.467**, FPR@10% **58.2%**), Stage Puppetry rises to **0.913**, 50% Tail-Damp rises to **0.593**, and VideoFeedback OOF is **0.8298** (FNR@10% **57.6%**). Thus, while optical/VEO3/tail-damp gains transfer blindly across real corpora, clean general-domain AUC does **not** beat Official STALL out-of-domain without full 33,976-clip VATEX calibration.
3. **Residual domain & generator regressions:** Beyond standalone Sora (**0.8402 → 0.8320, p = 0.012**) and the 8-of-10 VideoFeedback generator regressions above (pooled FNR@10% **47.8% → 58.0%**, macro FNR@10% **48.4% → 58.5%**), Clinical Endoscopy remains near chance (**AUC 0.506**; **89.3%** FPR at matched `< 0.090` / 21.3% MSVD FPR and **51.6%** at 10% MSVD FPR) because 85% of the score still rests on STALL's single-domain VATEX tail. On Branch 1, Two-Sided STALL+K (β = 0.15) keeps Stage Puppetry at **0.906** (FPR@10% **2.6% → 5.1%**, +1 clip), while **2 of 3 optical domains regress at strict FPR budgets**: Underwater drops (AUC **0.746 → 0.737**, FPR@10% **14.8% → 18.0%**, FPR@5% **4.7% → 12.5%**) and Water Reflections drops (AUC **0.538 → 0.531**, FPR@10% flat at **46.7%**, FPR@5% **24.4% → 37.8%**, matched `< 0.164` **93.3% → 95.6%**).
4. **Static-real and locked-off tripod false-alarm risk (Figure 11b):** Using our continuous spatial-fallback guard ($w_{\text{act}}$) instead of naive hard `zero_frac >= 0.5 -> 0.0` clamping **avoids the analytical 100.0% FPR / 0.500 AUC collapse of hard zero-clamping**, while trading off against Official STALL's +∞ frozen-frame loophole:
   - On **synthetic exact-freeze genuine real frames** (16× identical real frame), relative to the **Official STALL baseline** (`0.0%` FPR due to +∞ clamping), `RealFreeze` FPR@10% rises from **0.0% → 29.9%** (`STALL_FrozenPatch_Only`) and **50.9%** (`TwoSided β = 0.15`) — well below the analytical **100.0%** FPR of hard zero-clamping — while `Frz` (AI) vs. `RealFreeze` (Real) ROC AUC remains **0.814 → 0.814** (matching spatial-only AUC, versus an analytical **0.500** under hard zero-clamping).
   - On **slowest 10% / 5% of natural real clips**, false alarms at the 10% overall real cutoff still rise under `TwoSided β = 0.15` from **14.7% / 18.8% → 27.6% / 34.1%** in MSVD and **17.9% → 40.2%** in VideoFeedback Real (slowest 5%: **49.5%**), and on **synthetic tripod real clips** (30% / 15% speed) from **10.7% / 11.0% → 23.9% / 29.3%**.
5. **Short-window variance (at 1s real-only `tau10_1s`):** 1-second half-window disagreement rises from **15.9%** (Official STALL) to **24.0%** at β = 0.15 (**24.5%** at β = 0.20) because estimating 4D kinematic covariance over 7 transitions increases variance (whereas `STALL_FrozenPatch_Only` holds **15.8%** and `ShrinkLog 2e−2, 1e−3` holds **13.7%**).

![Figure 11: Per-generator blind VideoFeedback audit and quantified static-real false-alarm risk](reports/figures/improvement_fig11_vf_and_static_risk.png)
*Figure 11: (a) Blind VideoFeedback AUC change across all 10 generators (24,373 AI clips), showing One-Sided's severe crashes on flickery 2023 models versus True Two-Sided's gains on Pika and Text2Video-Zero alongside honest dips on the other eight models; (b) Quantified false-alarm risk on slow, tripod-simulated, and exact-freeze genuine real videos.*

## 7. Conclusion

### 7.1 Hypotheses Proven Right

- **H1 (Real optical false alarms):** Non-everyday real camera optics systematically break STALL across Underwater, Water Reflections, and Clinical Endoscopy video.
- **H5 (Realistic-cutoff AI misses):** Nearly half to two-thirds of AI videos across 12 generators slip past STALL when false alarms on normal real video are capped at realistic 10% or 5% moderation budgets.
- **H6 (Motion-masked evasion):** Nearly half of missed VEO3 videos are already caught on single frames before smooth motion rescues them through simple averaging — and stricter AND-style score combining backfires at low false-alarm budgets.
- **H8 (Tail fragility & discarded motion clues — embedding-space upper bound):** STALL's 498.8× finest-detail tail collapses in theoretical white-box fake-only embedding-space sensitivity bounds (pending pixel-space H.264/blur verification), while unnormalized multi-frame motion cues discarded by STALL still flag AI clips STALL misses.

### 7.2 Hypotheses Proven Wrong

- **H2 (Quality confound):** Branch 1 false alarms are **not** caused by dim lighting or low video resolution.
- **H3 (Semantic novelty — mixed on N = 39):** Unusual visual objects alone (Stage Puppetry) match MSVD (17.9% vs. 21.3%, p = 0.346, AUC = 0.900) rather than collapsing like optical domains, yet still show a 4.3× higher FPR than the UCF101 control (17.9% vs. 4.2%, Fisher's p = 0.0102).
- **H4 (Single-frame motion glitches):** Optical motion collapse is **not** caused by occasional outlier frame jumps.
- **H7 (Natural-data pooling / zero-diff suspects):** STALL's natural AI misses on ComGenVid are **not** caused by the identical-frame code loophole or by max/min frame pooling, nor by Sora video orientation.

### 7.3 Core Deductions

Three overarching lessons emerge from this study: (1) STALL's opposite failures on real optical cameras and modern AI videos are mirror consequences of betting nearly its entire score on a fragile 3.13% slice of single-domain YouTube feature variation; (2) simple heuristic tweaks (threshold tuning, AND-style combining, average pooling, or naive ridge shrinkage) cannot solve both failures simultaneously; and (3) real cameras across vastly different optical environments share a largely consistent unnormalized motion band that extreme AI generators miss from opposite sides (too smooth in modern models, too flickery in older models) — though middle-band generators (e.g., LaVie-base) overlap the real band and adding 4D kinematics regresses on 8 of 10 blind VideoFeedback models (pooled AUC 0.8470 → 0.8268) while remaining non-significant on pooled ComGenVid dev AUC (+0.0033, p = 0.280; blind VF-real 0.8494).

### 7.4 Improvement Summary & Revised Next-Phase Roadmap

Building directly on these deductions — and on two instructive negative ablations showing that neither controlled spectral shrinkage (`ShrinkLog`/`ShrinkPct`) nor hand-picked one-sided motion rules generalize across AI eras — we implemented and verified a **continuous spatial-fallback motion guard (`STALL_FrozenPatch_Only`)** and **True Two-Sided STALL+K** (a cadence-normalized, cut-tolerant 4D real-only kinematic Gaussian). The continuous motion guard closes the frozen-frame loophole and $\delta$-drift evasion (`Frz AUC 0.182 → 0.946`, `Frz vs. RealFreeze = 0.814`) with zero clean degradation. Adding the 4D kinematic term (`β = 0.15`) substantially improves unseen optical pooled AUC (`0.532 → 0.610`), VEO3 (`0.865 → 0.880`), and 50% tail-damping resilience (`0.555 → 0.603`), while our post-audit controls reveal decisive limitations: standalone Sora regresses (`0.8402 → 0.8320, p = 0.012`), blind VideoFeedback regresses (`0.8470 → 0.8268`, macro-AUC `0.8440 → 0.8222`, 8/10 generators worse), reverse-blind ComGenVid drops below baseline (`0.8494`), 2 of 3 optical domains regress at strict FPR caps while Endoscopy remains `89.3%` at matched `< 0.090` (`51.6%` at 10% FPR), and slow/tripod real clips incur severe FPR inflation.

Accordingly, **we treat 4-scalar additive STALL+K as a preliminary ablation rather than a finished fix**, and explicitly **rule out two conceptually flawed directions**: (a) *test-time tail-adaptive spatial-vs-kinematic down-weighting*, which hits a fundamental identifiability trap because real Endoscopy (`2.925`) and Sora/VEO3 (`2.645–3.092`) occupy the exact same spatial tail coordinates (Section 5, Proof 3) so down-weighting on high tail energy without domain labels would pass AI videos undetected; and (b) *naive multi-domain pooling inside STALL's single unimodal global Gaussian*, which would dilute global covariance along optical directions and absorb AI artifacts just as `ShrinkLog` does. Our next phase instead targets:
1. **Diagnostic & benchmark completion:** Full **GenVideo** evaluation (completing STALL's official CVPR 2026 suite), **interior center-cropped Endoscopy controls** isolating circular vignette framing from coaxial tissue optics, **full codec/bitrate/sharpness/mask OLS covariates**, **matched optical AI controls** (Real-Optical vs. AI-Optical), **pixel-space stress testing** (H.264/CRF, Gaussian blur, downscale-upscale), and **supervised detector baselines**.
2. **Principled architectural pivot (zero AI labels):** **Full 33,976-clip VATEX calibration** (eliminating MSVD confounding), replacing the single unimodal global Gaussian with a **semantic-conditioned local density / Mixture-of-Gaussians conditioned on coarse PCs 1–64** (tightening everyday real clusters while letting optical real banks form separate components without global variance dilution), **clip-centered scale-invariant multi-scale temporal dynamics** (eliminating tripod/slow-camera regressions), and **static-clip routing** to single-image detectors.

## 8. References and Companion Reports

- **Original STALL Paper:** Ben-Hayun et al., *"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026 (arXiv:2603.15026).
- **Audited Branch 1 Optical Dataset (Public):** [Nqhieu517/stall-spatial-optical-embeddings](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings) (453 visually verified real clips across 5 domains, frame contact sheets, and `excluded_clips.json` audit trails).
- **Benchmark Datasets Evaluated:** ComGenVid (MSVD, Sora, VEO3), VideoFeedback (10 AI generators + DiDeMo/Panda70M real), VATEX (STALL's frozen 33,976-clip calibration library), UCF101, WebUOT-238, and EndoSCOP-V.
- **Detailed Branch Appendices:** [B1_Report.pdf](B1_Report.pdf) (Branch 1: Real → AI Optical False Alarms) · [B2_Report.pdf](B2_Report.pdf) (Branch 2: AI → Real Evasion & Spectral Fragility).
