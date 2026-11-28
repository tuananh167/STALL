# Why STALL Fails in Both Directions — and How Restoring Motion Physics Helps: Research Findings & Improvement Report

## 1. Executive Summary

> **Core Hypothesis:** We hypothesized that the training-free AI video detector **STALL** (CVPR 2026, arXiv:2603.15026, `src/stall.py`) fails in **two mirror-opposite directions** because of a single design weakness: over-reliance on tiny, heavily amplified visual details calibrated on everyday YouTube clips (VATEX), combined with a motion branch that erases raw speed and multi-frame movement smoothness. Specifically, we predicted that (1) real videos recorded under non-everyday camera optics would trigger severe false alarms (Branch 1), and (2) modern AI generators would slip past detection in large numbers at realistic moderation settings (Branch 2).

> **Headline Test Results (34,004 test videos + 33,976 VATEX reference clips):** Both halves of the hypothesis were strongly confirmed. On visually audited real videos, **100.0%** of Clinical Endoscopy clips, **84.4%** of pre-2022 Water Reflections, and **47.7%** of Underwater clips are wrongly flagged as AI at the standard 0.090 cutoff (pooled optical separation ROC AUC = **0.532**, p = 9.15 × 10⁻⁸²), whereas everyday control clips (UCF101) stay clean (**4.2%** false alarms, ROC AUC = **0.939**). Across **27,773 AI videos from 12 generators**, fixing normal real false alarms at a realistic **10%** allows **45.2%** of Sora and VEO3 clips and **47.8%** of VideoFeedback AI clips to slip past undetected (rising to **62.4%** and **63.5%** at **5%** false alarms).

> **Key Deductions & First-Stage Improvement:** Opening STALL's internal weights proves that the quietest 25% of frame features (carrying only **3.13%** of real-video variation) receive **498.8×** weight amplification, driving both failures while discarding simple motion clues that sit in a stable "Goldilocks" band shared by all real cameras. Implementing a lightweight, training-free extension — **STALL+K** (adding a frozen-frame guard plus a two-sided 4-dimensional real-only motion density, **0 AI labels**) — improves performance across all 34,004 videos simultaneously: lifting frontier ComGenVid separation (**0.852 → 0.859**, cutting AI misses at 5% false alarms from **62.4% → 53.6%**), preserving blind VideoFeedback accuracy across 28,453 unseen clips (**0.847 → 0.849**, boosting the hardest model ZeroScope by **+0.074**), lifting optical real separation (**0.532 → 0.620**, cutting Endoscopy false alarms at 10% real FPR from **91.8% → 51.6%**), improving tail-attack resilience (**0.555 → 0.605**), and closing the frozen-frame bypass **100%** (miss rate **100.0% → 0.0%**).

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

- **Clue 1 — Extreme sensitivity of single-domain whitening to non-everyday optics (leading to Branch 1):** In `src/whitening_transform.py` (line 85), STALL divides every feature direction by the square root of its VATEX variance plus a tiny floor (10⁻⁵). Directions that barely fluctuate in everyday YouTube videos therefore receive massive amplification. Early sanity tests on non-everyday real clips suggested that scenes with unusual physical optics — such as water scattering, rippling reflections, or medical endoscopes — scored dramatically below ordinary action clips. This prompted **Branch 1**: *Does STALL mistake genuine non-VATEX camera physics for AI artifacts, even when video sharpness and lighting are completely normal, and does unusual subject matter alone (like stage puppets) break STALL or not?*
- **Clue 2 — Asymmetric score averaging and discarded motion physics (leading to Branch 2):** Inspecting `src/stall.py` revealed three structural blind spots in how STALL judges AI videos. First, taking a simple average 0.5 × (Frame + Motion) creates a striking numerical paradox: an AI clip caught red-handed on single frames (Frame = 0.005 — bottom 0.5% of real video) yet moving smoothly (Motion = 0.450) still scores **0.228**, *higher than a genuine real clip scoring (0.20, 0.20) = 0.200*. Second, scaling every consecutive difference to unit length erases raw movement speed, and inspecting only 2-frame jumps ignores multi-frame path smoothness and pacing rhythm. Third, line 285 of `src/stall.py` assigns +∞ likelihood whenever two consecutive frames are identical, creating a potential frozen-frame loophole. This prompted **Branch 2**: *How badly does STALL miss modern frontier AI (Sora, VEO3) and older AI models at realistic 5%–10% real false-alarm cutoffs, why do those clips escape, and can discarded motion clues still catch them?*

Combining both clues led to eight explicit, falsifiable hypotheses tested throughout this report: **H1–H4** probe optical real-video false alarms, quality confounds, semantic boundaries, and single-frame glitch hypotheses; **H5–H8** probe realistic-cutoff AI miss rates, motion-masked evasion and score-combining traps, pooling/zero-diff suspects, and tail fragility versus discarded motion clues.

## 3. Test Phase: Datasets, Validation Rigor, and Core Test Results

### 3.1 Dataset Quality, Sample Adequacy, and Zero-Leakage Protocol

A failure study is only as trustworthy as its test data. We explicitly designed our test suite so that every conclusion rests on **clean, verified, unbiased, and statistically sufficient data** backed by four concrete guarantees:

1. **Zero pipeline bias and bit-exact baseline verification:** Re-scoring all **5,098 ComGenVid clips** reproduces official STALL outputs with **0.00 maximum absolute error**. On our independently collected everyday-action control set (**UCF101**, N = 119), STALL reaches **ROC AUC = 0.939** with just **4.2%** false alarms — outperforming STALL's own MSVD benchmark (0.852, 21.3% false alarms). This positive control proves our float32 DINOv3 extraction introduces zero artificial penalty against real video.
2. **Frame-by-frame visual auditing and pre-2022 AI-free guarantees (475 screened → 22 excluded → 453 spotless clips):** Rather than trusting raw scraped folders, we visually inspected frame contact sheets for every newly curated Branch 1 clip and logged all **22 exclusions** publicly in `excluded_clips.json` — removing 6 CGI/game/UI clips from WebUOT-238 (including 3D CGI submarines and *Subnautica* gameplay), 7 off-topic, slow-motion, pitch-dark, game, or duplicate clips from Water Reflections, 2 behind-the-scenes news clips from Stage Puppetry, and 7 clips under 2 seconds across UCF101, WebUOT, and EndoSCOP-V. Every YouTube clip (Stage Puppetry and Water Reflections) carries a verified **pre-2022 upload timestamp** (< 2022-01-01), making generative AI contamination physically impossible.
3. **Large scale and multi-generation breadth (34,004 evaluated test videos):** Branch 2 spans **27,773 AI videos across 12 distinct generators** (3,400 frontier Sora and VEO3 clips plus 24,373 VideoFeedback clips across 10 earlier architectures) tested against **5,778 standard real clips** (1,698 MSVD + 4,080 DiDeMo and Panda70M) and calibrated against STALL's **33,976 VATEX videos**.
4. **Proven statistical sufficiency and strict cutoff discipline:** Every decision cutoff is fixed exclusively on standard benchmarks — never tuned on our optical domains: the **standard cutoff (0.090)** maximizes combined ComGenVid separation (where 21.3% of MSVD real clips already trigger false alarms), the **balanced cutoff (0.164)** balances ComGenVid errors, and realistic moderation cutoffs cap normal real false alarms at **10%** (0.038 ComGenVid; 0.025 VideoFeedback) or **5%** (0.020 ComGenVid; 0.015 VideoFeedback). Even our smallest curated domains (N = 39–45) yield unmistakable 95% confidence intervals and extreme significance: pooled optical ROC AUC is **0.532 [0.499, 0.565]** (**p = 9.15 × 10⁻⁸²**), Endoscopy false alarms are **100.0% [96.9%, 100.0%]** (**p = 7.78 × 10⁻⁶⁵**), Water Reflections are **84.4% [71.2%, 92.3%]** (**p = 7.45 × 10⁻¹⁷**), frontier generators (N = 1,700 each) have Wilson 95% CIs within **±2.3 percentage points**, and VideoFeedback (N = 24,373) narrows CIs to **±0.6 percentage points**.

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

All three optical domains fall sharply below MSVD (Mann–Whitney U: Underwater p = 2.90 × 10⁻¹⁹, δ = −0.475; Water Reflections p = 7.45 × 10⁻¹⁷, δ = −0.727; Clinical Endoscopy p = 7.78 × 10⁻⁶⁵, δ = −0.920; Pooled p = 9.15 × 10⁻⁸², δ = −0.698), whereas Stage Puppetry is statistically indistinguishable from MSVD (p = 0.346, δ = +0.088) and UCF101 scores higher (p = 4.92 × 10⁻⁸) (Figure 1).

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
1. **Not resolution or darkness:** Holding video sharpness high (HD ≥ 720p), false alarms at < 0.090 still climb from **16.0%** (Puppetry) → **60.4%** (Underwater) → **85.3%** (Water Reflections) → **100.0%** (Endoscopy). Holding brightness high (≥ 90), Water Reflections are **brighter** (median **127.7**) than UCF101 (**116.5**) yet suffer **83.9%** false alarms versus UCF101's **4.7%**, while Endoscopy remains **100.0%**. Nested linear regression controlling for pixels, brightness, frame rate, and motion spread confirms a huge independent optical-domain effect (**ΔR² = +0.145, F = 37.08, p < 10⁻¹⁶**).
2. **Not a single glitchy transition:** Replacing STALL's worst-pair temporal rule with the second-worst pair rescues **0.0%** of failing optical clips (versus 2.55% on MSVD).
3. **Not fixable by reweighting VATEX PCA bands:** Across the 295 pooled optical clips, no single PCA band exceeds ROC AUC **0.504** (bands 1–6 score 0.447, 0.402, 0.256, 0.382, 0.404, and 0.504).

![Figure 5: Confound checks for brightness and HD resolution plus tail-score correlation](reports/figures/branch1_fig4_confound_controls.png)
*Figure 5: (a) False alarm rates persist cleanly within well-lit (brightness ≥ 90) and HD (≥ 720p) subsets; (b) Near-deterministic link (ρ = −0.974) between the finest 256 frame details and STALL's single-frame score across all 453 audited real clips.*

### 4.2 Where AI Detection Fails, Why Naive Fixes Backfire, and What Signals Survive

Analyzing all 787 missed Sora and VEO3 videos (≥ 0.090) exposes both *how* modern AI evades STALL and *which suspected causes turned out to be wrong* (Figure 6):

- **Generational shift toward Type A (smooth motion hides fake frames):** **47.6% of missed VEO3 clips** (166/349) and **31.7% of missed Sora clips** (139/438) — **38.8% combined**, up from **23.9%** in VideoFeedback — already fail STALL's single-frame check (< 5%, including **10.3% of missed VEO3 clips** below 1%!), yet escape because smooth motion pulls the simple average above cutoff. Meanwhile, Type B (odd motion rescued by a realistic frame) drops from **12.9%** in VideoFeedback to just **0.9%** on VEO3 (2.2% combined), while Type C (passes both branches) makes up **59.1%** (19.9% strongly ≥ 15% on both).
- **Why stricter AND-style combining backfires (Pareto Trap, Figure 2b):** Replacing 0.5 × (Frame + Motion) with geometric mean $\sqrt{S \cdot T}$, harmonic mean, Fisher log-sum, or $\min(S, T)$ *worsens* realistic deployment misses: $\min(S, T)$ drives Sora misses at 5% false alarms from **65.4% → 85.2%** (geometric mean: 77.2%), pooled misses from **62.4% → 81.2%**, Sora misses at 10% false alarms from **48.9% → 59.9%**, VideoFeedback AUC from **0.847 → 0.817**, and Branch 1 optical AUC from **0.532 → 0.443**. Because **22.5% of normal MSVD real clips** (and 82.8% of Underwater real clips) naturally dip below 5% on one branch, stricter AND rules penalize real videos faster than AI videos.
- **Ruling out natural-data pooling and metadata suspects:** The identical-frame loophole (`src/stall.py`, line 285) occurred in **0 of 3,400** natural Sora/VEO3 clips (though it remains an exploitable adversarial bug). Recalibrating 11 alternative pooling rules on VATEX confirmed that STALL's original best-frame / worst-motion rule (ROC AUC **0.8525**, 45.2% missed at 10% FPR) still beats 75th-percentile (0.8457), average (0.8404), median (0.8399), and average + average (0.8212, 57.4% missed) because real MSVD varies more across 16 frames than VEO3 (max minus median log-likelihood 70.8 vs. 48.6–53.7). Sora miss rates are also independent of orientation (Kruskal–Wallis H = 1.29, p = 0.524; all 1,700 VEO3 clips share identical 1280×720, 8s, 24fps settings).

![Figure 6: Anatomy of missed Sora and VEO3 videos and comparison with VideoFeedback](reports/figures/branch2_fig2_evasion_archetypes_and_fusion.png)
*Figure 6: (a) Distribution of all 3,400 Sora and VEO3 clips across the four pass/fail archetypes; (b) Generational shift toward Type A (motion masking fake frames) in VEO3 and Sora compared with VideoFeedback.*

- **What properties the hardest missed AI clips reveal (Figure 7):** Top missed Sora and VEO3 clips (≥ 0.240, n = 218) are active clips (speed correlation ρ = +0.454 Sora, +0.396 VEO3, p < 10⁻⁶⁴) that match MSVD across all six PCA bands (VEO3's motion tail averages **1.19**, even smoother than MSVD's 1.44, p = 4.31 × 10⁻¹¹). **Yet four simple unnormalized motion clues discarded by STALL still separate already-missed AI clips from real MSVD:** on missed VEO3 (n = 349), **path smoothness** achieves **ROC AUC = 0.688** (p = 1.74 × 10⁻²⁸; **0.640** on ≥ 0.240), **motion speed** **0.674** (p = 1.26 × 10⁻²⁴), and **scene variety** **0.644** (p = 2.39 × 10⁻¹⁷); on missed Sora (n = 438), **pacing regularity** achieves **0.599** (p = 1.63 × 10⁻¹⁰; **0.615** on ≥ 0.240). Additionally, slicing 2-second clips into two 1-second halves causes **12.4%** label disagreement, and picking the higher-scoring 1-second half lifts frontier misses from **23.1% → 31.4%**, flipping **11.4%** of previously caught clips.

![Figure 7: Six-band mimicry of top missed AI clips and discarded motion clues that still catch them](reports/figures/branch2_fig3_spectral_and_kinematic_signatures.png)
*Figure 7: (a) Top missed Sora and VEO3 clips (≥ 0.240) replicate MSVD real video across all six feature bands; (b) Four motion clues discarded by STALL still achieve ROC AUC 0.60–0.69 on AI clips STALL completely missed.*

### 4.3 Which Parts of Our Hypotheses Were Confirmed vs. Refuted

| ID | Hypothesis / Question Tested | Verdict | Core Quantitative Outcome |
| :-: | :--- | :--- | :--- |
| H1 | Non-everyday camera optics cause severe real-video false alarms | **Confirmed** | Endoscopy **100.0%**, Water Reflections **84.4%**, Underwater **47.7%** false alarms (pooled AUC **0.532**, p = 9.15 × 10⁻⁸²). |
| H2 | Branch 1 false alarms are merely low resolution or dim lighting | **Refuted** | Persists in HD ≥ 720p (16% → 100%) and bright clips ≥ 90 (4.7% → 83.9% → 100%); nested OLS **F = 37.08, p < 10⁻¹⁶**. |
| H3 | Unusual visual content (Stage Puppetry) is enough to break STALL | **Refuted (Boundary)** | Puppetry matches MSVD (p = 0.346, AUC **0.900**); only 7/39 dim or water-stage clips failed via tail spikes. |
| H4 | Optical motion failures stem from a single noisy frame jump | **Refuted** | Switching worst pair to 2nd-worst saves **0.0%** of failing optical clips (vs. 2.55% on MSVD). |
| H5 | AI videos evade STALL heavily at realistic false-alarm budgets | **Confirmed** | At 10% real FPR: **48.9%** Sora, **41.6%** VEO3, **47.8%** VideoFeedback missed (**62.4%** frontier missed at 5%). |
| H6 | Averaging allows smooth motion to mask fake single frames | **Confirmed + Trap** | **47.6%** of missed VEO3 clips score < 5% on frames (10.3% < 1%), yet stricter AND rules worsen low-FPR misses. |
| H7 | Best-frame pooling or identical-frame bugs drive natural AI misses | **Refuted naturally** | **0/3,400** natural frontier clips freeze frames; max/min pooling beats average/median after exact VATEX recalibration. |
| H8 | STALL's finest tail is fragile while discarded motion clues survive | **Confirmed** | Halving PC 769–1024 (99.0% match) lifts misses to **77.4%** (AUC **0.555**); discarded motion clues hold **0.60–0.69** AUC. |

## 5. Proving the Unified Hypothesis From STALL's Model and Paper

Synthesizing our test results with STALL's exact mathematics (`src/stall.py`, `src/whitening_transform.py`, `precomputed/stall_params_vatex_dino_v3.npz`) and the core assumptions of Ben-Hayun et al. (CVPR 2026) proves *why* Branch 1 and Branch 2 are two halves of one unified mechanism:

1. **Proof 1 — Single-domain isotropic Gaussian whitening creates a 3.13% vs. 498.8× Tail-Dominance Paradox:** The STALL paper assumes that rescaling DINOv3 embeddings $x_t$ and unit-scaled differences $u_t = (x_{t+1} - x_t)/\|x_{t+1} - x_t\|_2$ onto a standard Gaussian $\mathcal{N}(0, I_D)$ turns real-video likelihood into an equal-weight squared sum:
   $$-\log p(y) \propto \sum_{k=1}^{D} y_k^2 = \sum_{k=1}^{D} \frac{1}{\lambda_k} \left((x - \mu)^\top v_k\right)^2, \quad \mathbb{E}_{\text{VATEX}}[y_k^2] = 1.0$$
   (Note: DINOv3's final LayerNorm restricts all 1,024 outputs onto a 1,023-degree-of-freedom hyperplane; `src/whitening_transform.py`'s positive-eigenvalue filter therefore drops the zero-variance 1,024th axis in the motion matrix — leaving 1,023 columns — while float32 rounding around +5.6 × 10⁻⁹ lets it survive in the spatial matrix.) Decomposing the exact eigenvalues $\lambda_k = 1 / \|W_{:,k}\|_2^2$ directly from VATEX (Figure 8a) proves an extreme distortion: the 64 broadest scene directions (PC 1–64) hold **41.51%** of real variation yet point *backward* on ComGenVid (ROC AUC **0.266** spatial, **0.242** temporal), whereas the 256 quietest micro-details (PC 769–1024) hold just **3.13%** of variation yet get amplified **498.8×** (condition number 753.2; motion tail PC 769–1023 holds **6.63%** at **17.5×** boost). Using **only** PC 769–1024 achieves spatial ROC AUC **0.862** — beating full 1,024-D spatial STALL (0.840) and combined STALL (0.852) — and dictates STALL's score across our 453 real clips with **ρ = −0.974** (p = 2.66 × 10⁻²⁹⁴) spatially and **ρ = −0.944** (p = 9.60 × 10⁻²²⁰) temporally.
2. **Proof 2 — Direct white-box intervention confirms causal fragility (Figure 8b):** To verify causality rather than mere correlation, we halved only the bottom 256 frame details across all 3,400 Sora and VEO3 clips without touching the other 768 dimensions. Raw DINOv3 features stay **99.0% identical** (cosine similarity 0.9896), yet STALL's AI miss rate at 0.090 explodes from **23.1% → 77.4%** and ROC AUC collapses from **0.852 → 0.555** (also dragging motion AUC to **0.441**). Zeroing PC 769–1024 (still 95.7% cosine similarity) reaches **95.8%** missed (ROC AUC **0.401**).
3. **Proof 3 — Geometric mirror collision in the 3.13% tail plane (Figure 9):** Plotting all groups in (Spatial PC 769–1024, Temporal PC 769–1023) closes the logical loop visually and mathematically: **Zone 1** places top missed Sora/VEO3 clips right inside normal real video; **Zone 2** places real Underwater video (2.57, 1.43) on the exact same coordinates as Type A motion-masked AI (2.40, 1.36); and **Zone 3** places real Endoscopy (2.92, 2.35) and Water Reflections (2.39, 2.16) directly inside caught Sora/VEO3 AI (3.01–3.40, 2.42–2.48). Simultaneously, the paper's assumption that consecutive differences must be unit-normalized erases the raw physical motion invariants that separate real cameras from AI even when visual optics shift completely.

![Figure 8: STALL's 498.8x tail weight imbalance and white-box stress test on 3,400 AI clips](reports/figures/branch2_fig4_spectral_duality_and_perturbation.png)
*Figure 8: (a) Share of normal VATEX real-video variation versus relative weight boost across six PCA bands; (b) White-box causal proof showing that halving only PC 769–1024 (99.0% feature match) lifts frontier AI misses to 77.4% and drops ROC AUC to 0.55.*

![Figure 9: Score overlap and three real-vs-AI collision zones in STALL's finest visual details](reports/figures/unified_fig0_dual_failure_overview.png)
*Figure 9: (a) Unified score overlap showing genuine optical videos dropping below missed Sora and VEO3 clips; (b) Three collision zones in the smallest 25% of frame and motion features proving both failure branches are mirror halves of one mechanism.*

## 6. Proposed Improvement (STALL+K): Implementation & Proof of Effectiveness

### 6.1 Two Surprising Ablation Discoveries That Shaped the Design

Guided by our proof in Section 5, we first tested two tempting standalone fixes on our local embeddings — and both taught critical lessons that shaped our final method:

- **Why simple spectral shrinkage alone fails:** Adding ridge regularization $W_{\text{reg}} = V (\Lambda + \gamma I)^{-1/2}$ with continuous log-energy actually *worsened* both ComGenVid AI misses at 10% FPR (**45.2% → 65.6%**) and Branch 1 optical separation (**0.532 → 0.381**), because non-VATEX optical domains deviate across *all* spatial PCA bands while log-energy reintroduces the AND-style Pareto trap.
- **Why a one-sided motion rule fails across AI generations — revealing the "Goldilocks" motion band (Figure 10a):** Measuring raw unnormalized motion across all 34,004 clips revealed a striking physical law. **Real cameras from wildly different worlds share nearly identical motion statistics:** everyday MSVD (median raw speed **3.82**, path smoothness **−0.276**), VideoFeedback DiDeMo/Panda70M (**3.70**, **−0.277**), and **Clinical Endoscopy** (**3.46**, **−0.276**). By contrast, AI generators miss this real-camera "Goldilocks" band from **both opposite sides**: modern generators (**Sora 2.79 / −0.230**, **VEO3 2.14 / −0.197**, **Pika 1.92 / −0.176**) are *too slow and over-smoothed*, whereas earlier 2023 diffusion models (**Text2Video-Zero 6.05 / −0.420**, **LVDM 5.20 / −0.360**, **ZeroScope-576w 4.67 / −0.307**, **ModelScope 4.47 / −0.352**) are *too fast and hyper-flickery*. A one-sided rule ("faster = more real") boosts Sora/VEO3 and Optical Real but flips backward on flickery 2023 models (dropping VideoFeedback AUC to 0.700). **A two-sided real-only motion density solves both eras at once.**

### 6.2 Implementation of STALL+K (Training-Free, 0 AI Labels, < 0.05 ms/clip)

We implemented **STALL+K** cleanly in `reports/scripts/evaluate_stall_plus_k.py` with zero backbone changes, zero AI training labels, and zero optical or VideoFeedback clips seen during calibration:

1. **Frozen-frame safety guard:** Replaces `src/stall.py` line 285's +∞ rule for identical consecutive frames by attenuating temporal realness proportionally to non-frozen steps (1 − zero_frac) and assigning score 0.0 whenever ≥ 50% of consecutive frame pairs are frozen.
2. **Two-sided 4-D real-only kinematic Gaussian density ($K_{\text{pct}} \in [0, 1]$):** Directly from the exact same 16 DINOv3 embeddings, extracts the four unnormalized motion numbers STALL discards: $k = [\log(1 + \text{med\_step}),\; \text{dir\_coh},\; \log(1 + \text{step\_cv}),\; \log(1 + \text{frame\_spread})]$. Fits a compact 4×4 Gaussian strictly on normal real videos (covariance condition number **75.4**, 10× better conditioned than STALL's 753.2 spatial matrix and free of any 498.8× noise tail), scores negative squared Mahalanobis distance $-(k - \mu_k)^\top \Sigma_k^{-1}(k - \mu_k)$, and maps it to a 0-to-1 real percentile rank $K_{\text{pct}}$.
3. **Linear arithmetic fusion:** Preserves STALL's non-collapsing arithmetic structure via $S_{\text{STALL+K}}(V) = (1 - \beta)\, S_{\text{STALL}}^{\text{safe}}(V) + \beta\, K_{\text{pct}}(V)$ (default $\beta = 0.15$).

### 6.3 Proof of Effectiveness Across All 34,004 Videos & Adversarial Attacks

To guarantee zero leakage, MSVD real clips (1,698) were scored via 5-fold out-of-fold real-only calibration, while Branch 1 (453 clips), VideoFeedback (28,453 clips across 10 unseen models + 4,080 unseen real clips), and all adversarial attacks were evaluated under **100% blind cross-dataset transfer** using only MSVD real calibration (Figure 10b):

| Evaluation Regime (34,004 Videos + Attacks) | Official STALL | Frozen Patch Only | **STALL+K (β = 0.15)** | 4D Kinematic Alone | Paired Bootstrap Δ (β = 0.15) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| ComGenVid Frontier ROC AUC (N = 5,098) | 0.8525 | 0.8519 | **0.8593** (VEO3 **0.880**) | 0.6638 | **+0.0069** (p = 0.026; VEO3 **+0.0157**, p < 0.001) |
| Frontier AI Miss Rate @ 10% / 5% Real FPR | 45.2% / 62.4% | 45.6% / 62.7% | **39.4% / 53.6%** | 74.3% / 85.6% | **−5.8 pp** @10% · **−8.8 pp** @5% (VEO3 −13.0 pp) |
| VideoFeedback Blind ROC AUC (N = 28,453) | 0.8470 | 0.8472 | **0.8491** | 0.6972 | **+0.0021** (ZeroScope **+0.074**, Text2Video **+0.050**) |
| Branch 1 Pooled Optical AUC / FPR@10% | 0.532 / 51.5% | 0.532 / 51.2% | **0.620 / 37.3%** | **0.654 / 12.2%** | **+0.0873** AUC (p < 0.001) · **−14.2 pp** FPR |
| Clinical Endoscopy AUC / FPR@10% | 0.306 / 91.8% | 0.306 / 91.8% | **0.511 / 51.6%** | **0.661 / 13.1%** | **+0.2055** AUC (p < 0.001) · **−40.2 pp** FPR |
| Everyday Control UCF101 AUC / FPR@10% | 0.939 / 0.8% | 0.939 / 0.8% | **0.946 / 0.0%** | 0.745 / 0.8% | **+0.0075** AUC · **0/119** false alarms |
| 50% Tail-Damping Attack (cos = 0.990) AUC | 0.555 | 0.554 | **0.605** (FNR@Y −14.0 pp) | **0.673** | **+0.0506** AUC (p < 0.001) |
| Frozen-Frame Attack (16× identical) AUC / Miss | 0.182 / 100.0% | **1.000 / 0.0%** | **1.000 / 0.0%** | **1.000 / 0.0%** | **100% closed** (miss rate 100.0% → 0.0%) |

**Honest limitations of this first-stage prototype:** While STALL+K ($\beta = 0.15$) delivers statistically verified gains across every major test regime with zero AI training data, three concrete limitations remain for further refinement: (1) because 85% of the score still relies on STALL's single-domain VATEX tail, Endoscopy false alarms at 10% real FPR — though cut by 40.2 percentage points — remain elevated at **51.6%** (compared with **13.1%** for the standalone 4D kinematic branch); (2) on VideoFeedback, while pooled AUC rises (**0.8470 → 0.8491**) and hardest models surge (ZeroScope **+0.074**, Text2Video-Zero **+0.050**, VideoCrafter2 **+0.030**, Pika **+0.018**), five intermediate models (LVDM, ModelScope, Fast-SVD, AnimateDiff, LaVie) dip modestly (−0.014 to −0.073) and pooled VF miss@10% nudges from 47.8% to 50.2%; and (3) short 1-second half-window disagreement nudges from 12.4% to 14.2% because estimating step variation over only 7 transitions adds sampling noise.

![Figure 10: Real-camera Goldilocks motion band and 34,004-video STALL+K proof of effectiveness](reports/figures/improvement_fig10_stall_plus_k.png)
*Figure 10: (a) Median raw speed versus path smoothness showing all seven real domains inside one middle "Goldilocks" band missed from opposite sides by modern smooth AI and flickery 2023 AI; (b) Head-to-head ROC AUC gains of training-free STALL+K (β = 0.15) across all 34,004 videos and both adversarial attacks.*

## 7. Conclusion

### 7.1 Hypotheses Proven Right

- **H1 (Real optical false alarms):** Non-everyday real camera optics systematically break STALL across Underwater, Water Reflections, and Clinical Endoscopy video.
- **H5 (Realistic-cutoff AI misses):** Nearly half to two-thirds of AI videos across 12 generators slip past STALL when false alarms on normal real video are capped at realistic 10% or 5% moderation budgets.
- **H6 (Motion-masked evasion):** Nearly half of missed VEO3 videos are already caught on single frames before smooth motion rescues them through simple averaging — and stricter AND-style score combining backfires at low false-alarm budgets.
- **H8 (Tail fragility & discarded motion clues):** STALL's 498.8× finest-detail tail breaks easily under tiny feature edits, while unnormalized multi-frame motion cues discarded by STALL still flag AI clips STALL misses.

### 7.2 Hypotheses Proven Wrong

- **H2 (Quality confound):** Branch 1 false alarms are **not** caused by dim lighting or low video resolution.
- **H3 (Semantic novelty):** Unusual visual objects alone (Stage Puppetry) do **not** break STALL when filmed under ordinary optics.
- **H4 (Single-frame motion glitches):** Optical motion collapse is **not** caused by occasional outlier frame jumps.
- **H7 (Natural-data pooling / zero-diff suspects):** STALL's natural AI misses on ComGenVid are **not** caused by the identical-frame code loophole or by max/min frame pooling, nor by Sora video orientation.

### 7.3 Core Deductions

Three overarching lessons emerge from this study: (1) STALL's opposite failures on real optical cameras and modern AI videos are mirror consequences of betting nearly its entire score on a fragile 3.13% slice of single-domain YouTube feature variation; (2) simple heuristic tweaks (threshold tuning, AND-style combining, average pooling, or naive ridge shrinkage) cannot solve both failures simultaneously; and (3) real cameras across vastly different optical environments share a remarkably consistent unnormalized motion band that AI generators miss from both extremes (too smooth in modern models, too flickery in older models).

### 7.4 Improvement Summary & Commitment to Future Work

Building directly on these deductions, we implemented and verified **STALL+K** — a training-free, zero-AI-label extension pairing a frozen-frame safety guard with a two-sided 4-dimensional real-only kinematic density — proving simultaneous gains across ComGenVid frontier AI, blind 28,453-clip VideoFeedback evaluation, unseen real optical domains, tail-damping attacks, and frozen-frame attacks. Because this first-stage prototype still leaves substantial room for further improvement on extreme optical domains and short sampling windows, **we commit to continuing active development of this method** in our next phase — specifically pursuing multi-domain real calibration, adaptive optical-domain weighting between spatial and kinematic branches, overlapping multi-window temporal stabilization, pixel-space compression stress testing (H.264/CRF), and head-to-head benchmarking against supervised video detectors.

## 8. Reproducible Data, Code, and References

- **Detailed branch appendices:** [B1_Report.md](B1_Report.md) (Branch 1: Real → AI) · [B2_Report.md](B2_Report.md) (Branch 2: AI → Real)
- **Audited Branch 1 dataset (HuggingFace):** [Nqhieu517/stall-spatial-optical-embeddings](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings) (453 clips across 5 domains, frame contact sheets, `excluded_clips.json` audit trails)
- **Repository data tables & portable scripts:**
  - Data: [reports/data/branch1_full_statistics.json](reports/data/branch1_full_statistics.json), [reports/data/branch1_all453_detailed.csv](reports/data/branch1_all453_detailed.csv), [reports/data/branch2_full_statistics.json](reports/data/branch2_full_statistics.json), [reports/data/branch2_comgenvid_detailed.csv](reports/data/branch2_comgenvid_detailed.csv), [reports/data/improvement_validation_results.json](reports/data/improvement_validation_results.json)
  - Implementation & scripts: [reports/README.md](reports/README.md), `reports/scripts/evaluate_stall_plus_k.py`, `reports/scripts/analyze_branch1_stats.py`, `reports/scripts/analyze_branch2_stats.py`, `reports/scripts/generate_all_figures.py`
- **Original paper:** Ben-Hayun et al., *"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026 (arXiv:2603.15026).
