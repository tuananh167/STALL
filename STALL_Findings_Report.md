# Why STALL Fails in Both Directions: Findings Report on Real-Video False Alarms and Missed AI Videos

> **Scope and Reproducibility:** This report summarizes an independent evaluation of the unmodified **STALL** video detector (*"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026, arXiv:2603.15026, `src/stall.py`). Across **34,004 test videos** compared against STALL's frozen **33,976-video VATEX reference library**, we audited **453 visually verified real clips** from 5 domains ([Nqhieu517/stall-spatial-optical-embeddings](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings)), **5,098 ComGenVid clips** (1,700 Sora, 1,700 VEO3, and 1,698 real MSVD clips; exact score reproduction error 0.00), and **28,453 VideoFeedback clips** (24,373 AI clips from 10 generators plus 4,080 real DiDeMo and Panda70M clips). Detailed branch appendices remain archived in [B1_Report.md](B1_Report.md) and [B2_Report.md](B2_Report.md).

## 1. Executive Summary

STALL tries to spot AI-generated videos without training a classifier. For any 2-second clip (16 frames at 8 frames per second), it extracts 1,024 numerical features per frame using the DINOv3 vision model, measures how far those frames and frame-to-frame changes stray from everyday real videos in the VATEX library, and averages a single-frame score (Spatial) with a motion score (Temporal). The output sits on a 0-to-1 scale: higher scores mean "looks real," and lower scores mean "looks AI-generated."

Through large-scale testing and direct inspection of STALL's internal weights, we discovered that two seemingly opposite failures — **falsely flagging real videos filmed under unusual lighting or optics as AI (Branch 1)** and **missing nearly half of modern AI videos at realistic moderation settings (Branch 2)** — come from the **exact same design flaw**:

> **Core Discovery — Over-Reliance on the Smallest 3% of Visual Details:** When STALL rescales DINOv3 frame features to match its VATEX reference library, the 256 quietest, finest-grained feature directions (PC 769–1024) carry only **3.13%** of normal real-video variation, yet receive **498.8× more weight** than the 64 broadest scene features (PC 1–64, which hold **41.51%** of real variation). Because STALL effectively ignores broad scene content and bets almost its entire score on that tiny 3.13% slice of fine details, any real-world camera effect that perturbs those tiny details causes massive false alarms, while any AI generator that keeps those tiny details smooth slips right past detection.

### Four Main Findings at a Glance

1. **Real videos from three natural camera environments drop straight into the AI score range (Figure 1a).** Everyday action clips from UCF101 (N = 119) score cleanly as real (median 0.402; only **4.2%** false alarms at the standard 0.090 cutoff; separation score ROC AUC = **0.939**, where 1.00 is perfect and 0.50 is a random coin flip). In stark contrast, real videos from three optical environments collapse: **Clinical Endoscopy** (N = 122) suffers **100.0%** false alarms (median 0.014, ROC AUC = **0.306** — scored as *more fake* than Sora and VEO3), **Water Reflections** filmed before 2022 (N = 45) suffers **84.4%** false alarms (ROC AUC = **0.538**, essentially a coin flip), and **Underwater Video** (N = 128) suffers **47.7%** false alarms (**75.8%** at the balanced 0.164 cutoff). Matching video sharpness (HD ≥ 720p) and lighting (well-lit brightness ≥ 90) does not remove this collapse (regression F = 37.08, p < 10⁻¹⁶).
2. **Nearly half to two-thirds of AI videos slip past STALL at realistic false-alarm settings.** When the decision cutoff is tuned so no more than **10%** of normal real videos trigger false alarms, **48.9% of Sora** (831/1,700), **41.6% of VEO3** (707/1,700) — **45.2% combined** — and **47.8% of VideoFeedback AI clips** (11,651/24,373 across 10 older generators) pass as real. At a stricter **5%** false-alarm budget, **62.4% of Sora and VEO3** (65.4% Sora, 59.5% VEO3) and **63.5% of VideoFeedback** go undetected. Even at the aggressive standard benchmark cutoff (0.090, which already falsely flags 21.3% of standard MSVD real videos), **23.1%** of Sora and VEO3 clips (787 videos) still slip through, and **218 AI clips (6.4%)** outscore the median real video in MSVD (0.240).
3. **Real and AI clips collide in three distinct zones of the smallest 25% visual details (Figure 1b).** Plotting STALL's two finest-detail tail measures reveals why no simple threshold can separate them: **Zone 1** puts top missed Sora and VEO3 clips right inside normal real video; **Zone 2** puts real Underwater video on the exact same coordinates as motion-masked AI clips (Type A, which make up **47.6%** of missed VEO3 videos); and **Zone 3** puts real Endoscopy and Water Reflections directly on top of caught Sora and VEO3 videos.
4. **STALL breaks under tiny tail edits while throwing away useful motion clues.** Softening just half the strength of those bottom 256 frame details across all 3,400 Sora and VEO3 clips — keeping raw DINOv3 visual features **99.0% identical** (cosine similarity 0.9896) — sends the AI miss rate at the standard cutoff from **23.1% to 77.4%** and drops separation from **0.852 to 0.555**. Meanwhile, STALL's motion step discards movement speed and multi-frame path smoothness, even though those discarded clues still separate already-missed VEO3 and Sora clips from real video (remaining ROC AUC **0.60–0.69**, p < 10⁻²⁴).

![Figure 1: Score overlap and three real-vs-AI collision zones in STALL's finest visual details](reports/figures/unified_fig0_dual_failure_overview.png)
*Figure 1: (a) Distribution of STALL scores showing real optical videos (Branch 1) falling below missed Sora and VEO3 videos (Branch 2); (b) Median deviation in the smallest 25% of frame and motion features, illustrating the three zones where real and AI videos overlap.*

## 2. Study Setup, Datasets, and Evaluation Standards

All experiments ran directly on the official STALL code (`src/stall.py`) and frozen VATEX reference weights (`precomputed/stall_params_vatex_dino_v3.npz`) with zero retraining or code changes. Every newly collected Branch 1 clip was visually inspected frame by frame using contact sheets to strip out CGI, video games, watermarks, slow-motion clips, or short clips under 2 seconds, and all 453 cleaned embeddings were extracted using STALL's exact float32 DINOv3 ViT-L/16 pipeline (224×224 resize, 8 frames per second, 16 frames per 2-second clip).

| Study Part | Dataset / Video Domain | Clips (N) | Source, Verification & Role |
| :--- | :--- | :---: | :--- |
| Reference | VATEX Calibration Library | 33,976 | Frozen reference set defining STALL's normal real baseline |
| Branch 1 | UCF101 (Everyday Control) | 119 | Real everyday actions (2012); verifies pipeline behaves normally |
| Branch 1 | Stage Puppetry (Boundary) | 39 | Pre-2022 YouTube clips; tests unusual content with normal optics |
| Branch 1 | Underwater (WebUOT-238) | 128 | Real underwater scenes (6 CGI/game clips manually removed) |
| Branch 1 | Water Reflections | 45 | Pre-2022 YouTube clips; real mirror and rippling water surfaces |
| Branch 1 | Clinical Endoscopy (EndoSCOP-V) | 122 | Real medical camera footage with circular border and direct light |
| Branch 1 & 2 | ComGenVid (MSVD, Sora, VEO3) | 5,098 | Standard benchmark: 1,698 real MSVD + 1,700 Sora + 1,700 VEO3 |
| Branch 2 | VideoFeedback (10 AI + 2 Real) | 28,453 | Cross-generation check: 24,373 AI (10 models) + 4,080 real clips |

To keep all comparisons fair and leak-free, every score cutoff was fixed strictly on standard benchmarks rather than on our test sets: the **standard benchmark cutoff (0.090)** maximizes combined separation on ComGenVid (where 21.3% of MSVD real videos already trigger false alarms); the **balanced cutoff (0.164)** balances real and AI errors on ComGenVid; and realistic moderation cutoffs cap false alarms on normal real videos at **10%** (score 0.038 on ComGenVid, 0.025 on VideoFeedback) or **5%** (score 0.020 on ComGenVid, 0.015 on VideoFeedback). For statistical rigor, we report 95% Wilson intervals for all error rates, 2,000-round bootstrap 95% intervals for separation scores (ROC AUC), two-sided Mann–Whitney U tests with Cliff's delta effect sizes, Kruskal–Wallis tests, and nested linear regression F-tests.

## 3. Inside STALL: Why 3.1% of Visual Details Control Almost the Entire Score

STALL converts each 1,024-number frame vector $x_t$ and each direction-only frame-to-frame difference $u_t = (x_{t+1} - x_t) / \|x_{t+1} - x_t\|_2$ into rescaled ("whitened") coordinates using two frozen VATEX matrices: one for single frames (1,024 dimensions, condition number 753.2) and one for motion transitions (1,023 dimensions, condition number 26.3). STALL then scores how far a clip lands from the VATEX average by summing the squared rescaled values:

$$-\log p(y) \propto \sum_{k=1}^{D} y_k^2 = \sum_{k=1}^{D} \frac{1}{\lambda_k} \left((x - \mu)^\top v_k\right)^2, \quad \mathbb{E}_{\text{VATEX}}[y_k^2] = 1.0$$

Here each $\lambda_k$ measures how much everyday real videos naturally vary along feature direction $v_k$. Dividing by $\lambda_k$ treats every direction as equally important — even directions that barely move at all in normal real videos. Sorting all 1,024 frame directions from broadest scene structure (PC 1–64) down to the tiniest micro-details (PC 769–1024) exposes two striking imbalances (Figure 2a):

- **Extreme weight imbalance (3.13% variation gets 498.8× weight):** In everyday VATEX videos, the top 64 broad scene directions account for **41.51%** of total feature variation. The bottom 256 fine-detail directions (PC 769–1024) account for just **3.13%**, yet STALL amplifies any deviation there by **498.8×** relative to PC 1–64. The motion matrix behaves similarly, giving its bottom 255 directions (**6.63%** of variation) a **17.5×** boost.
- **Total dependence on the tail:** On standard ComGenVid (MSVD vs. Sora and VEO3), the 64 broad scene features actually point *backward* (ROC AUC = **0.266** for frames, **0.242** for motion). Meanwhile, using **only** the bottom 256 fine details reaches a single-frame separation of **0.862** — higher than STALL's full 1,024-feature frame score (0.840) and higher than STALL's combined score (0.852). Across our 453 real clips, the bottom 256 details alone predict STALL's single-frame score with a near-deterministic rank correlation of **ρ = −0.974** (p = 2.66 × 10⁻²⁹⁴), and **ρ = −0.944** (p = 9.60 × 10⁻²²⁰) for motion.

To test how fragile this tail dependence is, we gently damped only those bottom 256 frame details on all 3,400 Sora and VEO3 clips without touching the other 768 features (Figure 2b). Cutting their amplitude in half leaves the raw DINOv3 features **99.0% identical** (cosine similarity 0.9896), yet rockets the AI miss rate at the standard cutoff from **23.1% to 77.4%** and collapses overall separation from **0.852 to 0.555** (also dragging motion separation down to 0.441). Zeroing out just those 256 tail features (still 95.7% cosine similarity) pushes the miss rate to **95.8%** (ROC AUC = 0.401).

![Figure 2: STALL's 498.8x tail weight imbalance and white-box stress test on 3,400 AI clips](reports/figures/branch2_fig4_spectral_duality_and_perturbation.png)
*Figure 2: (a) Share of normal real-video variation versus the relative weight boost applied by STALL across six feature bands; (b) Stress test on 3,400 Sora and VEO3 clips showing that halving only the bottom 256 details (99.0% feature similarity) causes 77.4% of AI clips to slip past detection.*

## 4. Branch 1 Findings: Real Videos Wrongly Flagged as AI

### 4.1 Systematic False Alarms Across Three Real Optical Domains

When tested against the same 3,400 Sora and VEO3 AI clips, STALL performs strongly on everyday real video (UCF101) and normal-lighting stage footage (Stage Puppetry), confirming our extraction pipeline introduces zero bias. Yet performance collapses sharply across all three real optical environments (Figure 3):

| Real Video Domain (100% Audited) | Clips (N) | Median Score | False Alarms (< 0.090) | False Alarms (< 0.164) | ROC AUC: Total (Frame / Motion) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| UCF101 (Everyday Control) | 119 | 0.402 | **4.2%** [1.8–9.5%] | 19.3% | **0.939** (0.937 / 0.906) |
| Stage Puppetry (Boundary) | 39 | 0.300 | 17.9% [9.0–32.7%] | 28.2% | **0.900** (0.908 / 0.872) |
| MSVD (Standard Real Ref) | 1,698 | 0.240 | 21.3% [19.4–23.3%] | 35.5% | 0.852 (0.840 / 0.820) |
| Underwater (WebUOT-238) | 128 | 0.098 | **47.7%** [39.2–56.3%] | **75.8%** | **0.746** (**0.436** / 0.782) |
| Water Reflections (Pre-2022) | 45 | 0.040 | **84.4%** [71.2–92.3%] | **93.3%** | **0.538** (0.649 / **0.435**) |
| Clinical Endoscopy (EndoSCOP-V) | 122 | **0.014** | **100.0%** [96.9–100%] | **100.0%** | **0.306** (**0.328** / **0.365**) |
| Pooled 3 Optical Domains | 295 | **0.034** | **74.9%** [69.7–79.5%] | **88.5%** | **0.532** (**0.424** / 0.557) |

Compared with standard MSVD real videos, all three optical domains score drastically lower (Mann–Whitney U: Underwater p = 2.90 × 10⁻¹⁹, δ = −0.475; Water Reflections p = 7.45 × 10⁻¹⁷, δ = −0.727; Clinical Endoscopy p = 7.78 × 10⁻⁶⁵, δ = −0.920; Pooled optical p = 9.15 × 10⁻⁸², δ = −0.698). By contrast, Stage Puppetry is statistically indistinguishable from MSVD (p = 0.346, δ = +0.088), and UCF101 actually scores higher than MSVD (p = 4.92 × 10⁻⁸).

![Figure 3: Detection curves and real-video false alarm rates across five audited domains](reports/figures/branch1_fig1_roc_and_fpr.png)
*Figure 3: (a) Detection curves comparing each real domain and MSVD against 3,400 Sora and VEO3 clips (95% bootstrap intervals in legend); (b) Percentage of real videos wrongly flagged as AI at standard (< 0.090) and balanced (< 0.164) cutoffs with 95% Wilson error bars.*

### 4.2 Three Distinct Physical Failure Patterns — Not Just One-Frame Glitches

Breaking scores down by single-frame versus motion branch (Figure 4) and across all six feature bands (Figure 5) shows that each real optical domain breaks STALL in a different physical way:

- **Underwater video breaks only the single-frame branch:** Water scattering and loss of red wavelengths push the finest frame tail (PC 769–1024) up to **2.57** (1.0 is typical real), leaving **82.8%** of clips with a frame score under 0.05 and flipping single-frame separation backward (**ROC AUC = 0.436**). Because fish and divers still move like rigid physical objects, the motion tail stays normal (**1.43**, matching MSVD's 1.44; motion AUC = **0.782**).
- **Water reflections break both branches and flip motion backward:** Continuously rippling reflections distort surfaces in non-rigid ways from frame to frame, spiking the motion tail to **2.16** (on par with Sora's 2.22) and flipping motion separation backward (**ROC AUC = 0.435**). Overall separation drops to **0.538** (95% CI [0.465, 0.605]) — indistinguishable from flipping a coin.
- **Clinical endoscopy flips both branches backward:** Combining a dark circular camera mask, wet glossy tissue, and a moving coaxial light pushes both the frame tail (**2.92**, exceeding Sora's 2.65) and the motion tail (**2.35**, exceeding both Sora's 2.22 and VEO3's 2.21) past AI levels. All **122 out of 122** real clinical videos are flagged as AI (94.3% score below 0.05), yielding **ROC AUC = 0.306**.

Two potential quick fixes fail completely here. First, these motion failures are **not** caused by a single noisy transition: replacing STALL's worst-pair rule with the second-worst pair rescues **0.0%** of failing clips across all three optical domains (versus 2.55% on MSVD). Second, **reweighting feature bands cannot rescue STALL** on its frozen VATEX reference: across the 295 pooled optical clips, not a single one of the six PCA bands exceeds ROC AUC **0.504** (bands 1 through 6 score 0.447, 0.402, 0.256, 0.382, 0.404, and 0.504).

![Figure 4: Single-frame versus motion score scatter and branch-by-branch separation](reports/figures/branch1_fig2_spatial_temporal_scatter.png)
*Figure 4: (a) Scatter of single-frame and motion scores across all 453 audited real clips and 900 sampled Sora/VEO3 clips; (b) Separate ROC AUC for combined, single-frame, and motion scores showing single-branch vs. dual-branch inversions.*

![Figure 5: Deviation profiles across six feature bands for real domains versus Sora and VEO3](reports/figures/branch1_fig3_6band_pca_profiles.png)
*Figure 5: Average deviation from normal VATEX real video (1.0 = typical) across six PCA feature bands for single frames (left) and frame-to-frame motion (right).*

### 4.3 Ruling Out Video Quality and Lighting — and What Stage Puppetry Proves

A natural skepticism is whether these false alarms simply reflect dark or low-resolution footage. Controlled comparisons rule that out decisively (Figure 6):

- **Holding resolution high (HD ≥ 720p):** False alarms at < 0.090 still climb steeply from **16.0%** (Stage Puppetry, n = 25) to **60.4%** (Underwater, n = 91), **85.3%** (Water Reflections, n = 34), and **100.0%** (Endoscopy, n = 122).
- **Holding brightness high (well-lit brightness ≥ 90):** Well-lit Water Reflections have a higher median brightness (**127.7**) than everyday UCF101 clips (**116.5**), yet still suffer **83.9%** false alarms compared to UCF101's **4.7%**, while well-lit Endoscopy remains at **100.0%**. In a nested linear regression across all 453 clips that already accounts for pixel count, brightness, frame rate, and motion amount, adding optical domain explains a large independent jump in STALL scores (**ΔR² = +0.145, F = 37.08, p < 10⁻¹⁶**).
- **Stage Puppetry defines the exact boundary:** Although puppets look visually unusual compared to everyday human actions, well-lit puppetry clips pass STALL as easily as MSVD (overall ROC AUC = **0.900**, p = 0.346). Only **7 of 39** puppetry clips failed (< 0.090) — mostly dim or water-stage performances whose finest frame tail jumped sharply (PC 769–1024 = **2.06 vs. 1.16**, p = 3.90 × 10⁻⁶). In short, **unusual subject matter alone does not break STALL; physical optical shifts that excite the 498.8× tail do.**

![Figure 6: Confound checks for brightness and HD resolution plus tail-score correlation](reports/figures/branch1_fig4_confound_controls.png)
*Figure 6: (a) False alarm rates remain essentially unchanged when restricted to well-lit (brightness ≥ 90) or HD (≥ 720p) clips; (b) Near-deterministic link (ρ = −0.974) between the finest 256 frame details and STALL's single-frame score across all 453 audited real clips.*

## 5. Branch 2 Findings: AI Videos That Slip Past Detection

### 5.1 High Miss Rates Across 12 AI Generators at Realistic Moderation Cutoffs

High headline ROC AUC scores (0.84–0.86) hide a severe practical problem: to catch most AI videos, STALL forces a high false-alarm rate on normal real videos (21.3% on MSVD at the standard 0.090 cutoff). When tuned to practical moderation levels — allowing only **10%** or **5%** false alarms on normal real videos — miss rates surge across both frontier generators (Sora, VEO3) and all 10 VideoFeedback generators (Figure 7):

| AI Video Generator | Clips (N) | Miss @ Standard (≥ 0.090) | Miss @ 10% Real False Alarms | Miss @ 5% Real False Alarms | Separation (ROC AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sora (ComGenVid) | 1,700 | **25.8%** (438) | **48.9%** (831) | **65.4%** (1,111) | 0.840 |
| VEO3 (ComGenVid) | 1,700 | **20.5%** (349) | **41.6%** (707) | **59.5%** (1,011) | 0.865 |
| Pooled Sora + VEO3 | 3,400 | **23.1%** (787) | **45.2%** (1,538) | **62.4%** (2,122) | **0.852** |
| ZeroScope-576w (VF — Hardest) | 2,022 | 25.4% | **67.7%** | **81.8%** | 0.787 |
| Pika (VF) | 1,906 | **26.8%** | **58.7%** | **71.6%** | 0.798 |
| VideoCrafter2 (VF — Easiest) | 3,543 | 3.6% | 20.5% | 34.7% | 0.937 |
| Pooled VideoFeedback (10 models) | 24,373 | **16.7%** (4,070) | **47.8%** (11,651) | **63.5%** (15,477) | **0.847** |

Even at the aggressive standard cutoff (0.090), **6.4%** of Sora and VEO3 videos (218 clips; 7.3% of Sora, 5.5% of VEO3) score higher than the **median real video in MSVD (0.240)**, and 21 AI clips score above 0.50. Sora slips past detection significantly more often than VEO3 (p = 7.60 × 10⁻⁶, δ = +0.089); this gap comes entirely from Sora's more realistic single frames (p = 4.04 × 10⁻²⁵), whereas both models score identically on motion (p = 0.513).

![Figure 7: AI miss rates across 12 generators and the false-alarm vs. miss-rate tradeoff](reports/figures/branch2_fig1_fnr_and_12generators.png)
*Figure 7: (a) Percentage of AI clips missed across all 12 generators at the 10% real false-alarm cutoff and standard 0.090 cutoff; (b) Operating tradeoff curve showing that stricter score-combining rules (Geometric mean and Min) backfire sharply at low false-alarm budgets.*

### 5.2 How Smooth Motion Hides Fake Frames — and Why Stricter Combining Backfires

Sorting all 787 missed Sora and VEO3 videos (≥ 0.090) into four mutually exclusive groups reveals a major generational shift (Figure 8):

- **Type A — Smooth motion hides fake frames (frame score < 5%):** Accounts for **47.6% of all missed VEO3 clips** (166/349) and **31.7% of missed Sora clips** (139/438) — **38.8% combined**, up sharply from **23.9%** in VideoFeedback. Strikingly, **10.3% of missed VEO3 clips** score in the bottom 1% of real frames (almost guaranteed fake by single-frame inspection), yet escape because STALL takes a simple average, 0.5 × (Frame + Motion).
- **Type B — Realistic frame hides odd motion (motion score < 5%):** Shrinks from **12.9%** in VideoFeedback to just **0.9% on VEO3** and **3.2% on Sora** (2.2% combined), reflecting how fluid modern AI video motion has become.
- **Type C — Passes both signals:** Accounts for **59.1%** of missed frontier clips (65.1% Sora, 51.6% VEO3), including **19.9%** (157 clips) that pass strongly with both single-frame and motion scores at or above 15%.

It is tempting to block Type A misses by replacing STALL's simple average with a stricter "AND-style" rule such as the geometric mean $\sqrt{S \cdot T}$, harmonic mean, Fisher log-sum, or $\min(S, T)$. **Counterfactual testing proves this backfires at realistic false-alarm settings (Figure 7b):** switching to $\min(S, T)$ drives Sora's miss rate at 5% false alarms from **65.4% up to 85.2%** (geometric mean: 77.2%), lifts Pooled Sora+VEO3 misses at 5% false alarms from **62.4% to 81.2%**, lifts Sora's miss rate at 10% false alarms from **48.9% to 59.9%**, drops VideoFeedback separation from **0.847 to 0.817**, and worsens Branch 1 optical separation from **0.532 to 0.443**. The reason is simple: **22.5% of normal real MSVD videos** (and 82.8% of Underwater real videos) also dip below 5% on a single branch, so stricter AND-style rules penalize real videos faster than AI videos in the low-false-alarm region.

We also ruled out two suspected implementation bugs. First, STALL's rule assigning infinite likelihood to identical consecutive frames (`src/stall.py`, line 285) occurred in **0 of 3,400** natural Sora and VEO3 clips (though it remains an exploitable loophole if someone intentionally freezes frames). Second, testing 11 alternative frame-combining rules with exact VATEX recalibration confirmed that STALL's original best-frame / worst-motion rule (Frame = max, Motion = min; ROC AUC **0.8525**, 45.2% missed at 10% false alarms) still beats 75th-percentile (0.8457), average (0.8404), median (0.8399), and average + average (0.8212, 57.4% missed), because real MSVD videos show wider natural quality spread across 16 frames than VEO3 clips do (max minus median log-likelihood 70.8 vs. 48.6–53.7).

![Figure 8: Anatomy of missed Sora and VEO3 videos and comparison with VideoFeedback](reports/figures/branch2_fig2_evasion_archetypes_and_fusion.png)
*Figure 8: (a) How all 3,400 Sora and VEO3 clips distribute across the four pass/fail archetypes; (b) Shift toward Type A (motion masking fake frames) in VEO3 and Sora compared with older VideoFeedback models.*

### 5.3 Full-Spectrum Mimicry, Discarded Motion Clues, and Window Instability

Contrary to the intuition that AI clips only fool detectors when sitting still, top missed Sora and VEO3 clips (≥ 0.240, n = 218) feature *more* motion and broader scene variety than caught clips (motion speed rank correlation ρ = +0.454 for Sora and +0.396 for VEO3, p < 10⁻⁶⁴) and faithfully replicate normal MSVD real video across all six PCA bands (Figure 9a; VEO3's motion tail averages **1.19**, even smoother than real MSVD's 1.44, p = 4.31 × 10⁻¹¹). Metadata checks also confirm that Sora's miss rate is unrelated to orientation or aspect ratio (Kruskal–Wallis H = 1.29, p = 0.524; all 1,700 VEO3 clips share identical 1280×720, 8s, 24fps settings).

However, inspecting STALL's motion pipeline reveals a crucial blind spot. Because STALL scales every frame-to-frame change down to unit length (erasing motion speed) and examines only two adjacent frames at a time, it **throws away three simple motion clues** that still separate *already-missed* AI clips from real MSVD video (Figure 9b):

- **On missed VEO3 clips (n = 349):** Multi-frame **path smoothness** (how closely consecutive motion steps stay aligned) still achieves **ROC AUC = 0.688** (p = 1.74 × 10⁻²⁸, and **0.640** even on the hardest ≥ 0.240 clips); **motion speed** (average step size) achieves **0.674** (p = 1.26 × 10⁻²⁴); and **scene variety across all 16 frames** achieves **0.644** (p = 2.39 × 10⁻¹⁷).
- **On missed Sora clips (n = 438):** **Pacing regularity** (AI clips move with unnaturally steady step sizes compared to real camera bursts) achieves **ROC AUC = 0.599** (p = 1.63 × 10⁻¹⁰), climbing to **0.615** on the top missed clips (≥ 0.240).

Finally, STALL's 2-second sampling window is sensitive to where a video is sliced. Recalibrating exact 1-second windows on VATEX and scoring the first and second halves of each 2-second ComGenVid clip separately produces **12.4%** label disagreement on the exact same video; picking the higher-scoring 1-second half pushes the frontier AI miss rate at 0.090 from **23.1% to 31.4%** (33.6% Sora, 29.1% VEO3), flipping **11.4%** of clips that STALL had caught over 2 seconds.

![Figure 9: Six-band mimicry of top missed AI clips and discarded motion clues that still catch them](reports/figures/branch2_fig3_spectral_and_kinematic_signatures.png)
*Figure 9: (a) Top missed Sora and VEO3 clips (≥ 0.240) match standard real MSVD across all six feature bands; (b) Four motion clues discarded by STALL still achieve ROC AUC 0.60–0.69 on AI videos that STALL completely missed.*

## 6. Summary of All Tested Hypotheses

| ID | Question Tested | Verdict | Key Quantitative Evidence |
| :-: | :--- | :--- | :--- |
| H1 | Do non-everyday camera optics cause severe real-video false alarms? | **Strongly confirmed** | Endoscopy **100.0%**, Water Reflections **84.4%**, Underwater **47.7%** false alarms (pooled ROC AUC = **0.532**, p = 9.15 × 10⁻⁸²). |
| H2 | Are Branch 1 false alarms just low resolution or poor lighting? | **Refuted** | Persists in HD ≥ 720p (16% → 100%) and bright clips ≥ 90 (4.7% → 83.9% → 100%); nested regression **F = 37.08, p < 10⁻¹⁶**. |
| H3 | Is unusual visual content (Stage Puppetry) enough to break STALL? | **Refuted (Boundary)** | Puppetry matches MSVD (p = 0.346, ROC AUC = **0.900**); only 7/39 dim or water-stage clips failed via tail spikes. |
| H4 | Are optical motion failures caused by one noisy frame transition? | **Refuted** | Switching worst pair to second-worst pair rescues **0.0%** of failing optical clips (vs. 2.55% on MSVD). |
| H5 | Do many AI videos slip past STALL at realistic false-alarm budgets? | **Strongly confirmed** | At 10% false alarms: **48.9%** Sora, **41.6%** VEO3, **47.8%** VideoFeedback missed (**62.4%** frontier missed at 5%). |
| H6 | Does averaging allow smooth motion to hide fake single frames? | **Confirmed + Backfire** | **47.6%** of missed VEO3 clips score < 5% on frames (10.3% < 1%), yet stricter AND combining worsens low-FPR miss rates. |
| H7 | Are best-frame selection or identical-frame bugs causing AI misses? | **Refuted naturally** | **0/3,400** frontier clips trigger identical-frame bugs; max/min pooling still beats average/median after exact VATEX recalibration. |
| H8 | Is the 498.8× tail fragile, and does STALL discard useful motion clues? | **Strongly confirmed** | Halving PC 769–1024 (99.0% match) lifts misses to **77.4%** (AUC **0.555**); path smoothness & speed still score **0.67–0.69** on missed VEO3. |

## 7. Conclusion

### 7.1 Five Newly Proven Findings

Evaluating **34,004 videos** against STALL's frozen **33,976-video VATEX reference** proves five core scientific conclusions about the limits of STALL (CVPR 2026):

1. **A single weight imbalance — 3.13% of visual variation amplified 498.8× — drives both failure modes.** STALL ignores broad scene content (PC 1–64 is inverted at ROC AUC 0.266) and relies almost deterministically on the quietest 25% of feature directions (PC 769–1024, rank correlation ρ = −0.974 for frames and −0.944 for motion). This creates a direct mirror duality: physical optics that add energy to those tiny details trigger mass false alarms (Branch 1), while AI models that smooth them out slip past detection (Branch 2).
2. **Real camera optics outside VATEX systematically break STALL independently of sharpness or lighting.** Endoscopy (**100.0%** false alarms, ROC AUC **0.306**), Water Reflections (**84.4%**, ROC AUC **0.538**), and Underwater video (**47.7%** at < 0.090 / **75.8%** at < 0.164, frame AUC **0.436**) fail through three distinct physical signatures that survive HD and well-lit matching (F = 37.08, p < 10⁻¹⁶) and cannot be fixed by reweighting PCA bands on VATEX (every band ≤ 0.504). Stage Puppetry (ROC AUC **0.900**, p = 0.346 vs. MSVD) proves that unusual objects do not break STALL — only optical shifts reaching the finest feature tail do.
3. **STALL misses nearly half to two-thirds of AI videos at realistic deployment cutoffs across all 12 generators.** Fixing false alarms on normal real video at **10%** allows **45.2%** of Sora and VEO3 (48.9% Sora, 41.6% VEO3) and **47.8%** of VideoFeedback AI clips (up to 67.7% on ZeroScope-576w) to slip through; at **5%** false alarms, **62.4%** of frontier AI and **63.5%** of VideoFeedback go undetected.
4. **Motion-masked evasion (Type A) dominates VEO3 misses, yet stricter score combining cannot fix it.** Nearly half (**47.6%**) of missed VEO3 videos are already caught by STALL's single-frame check (< 5%, including 10.3% below 1%) before smooth motion rescues them through simple averaging. However, switching to stricter AND-style rules ($\min$, geometric mean, harmonic mean, Fisher) makes low-false-alarm miss rates much worse (pushing Sora misses at 5% false alarms from 65.4% to **85.2%**) because real videos themselves frequently dip on a single branch.
5. **The 498.8× tail is highly fragile to tiny edits, while STALL's motion scaling throws away working detection signals.** Softening just 50% of the bottom 256 frame details across 3,400 Sora and VEO3 clips (preserving 99.0% raw feature similarity) drives misses from **23.1% to 77.4%** and drops ROC AUC to **0.555**, while slicing 2-second clips into 1-second halves causes **12.4%** label disagreement. Conversely, simple unnormalized motion features discarded by STALL — path smoothness (**0.688**), motion speed (**0.674**), scene variety (**0.644**) on missed VEO3, and pacing regularity (**0.599–0.615**) on missed Sora — still separate missed AI videos from real footage.

### 7.2 Four Ruled-Out Explanations

To keep follow-up improvement work focused on real causes, our experiments rule out four plausible distractors: (1) Branch 1 false alarms are **not** caused by low resolution or dim lighting; (2) optical motion failures are **not** caused by single noisy frame jumps; (3) natural AI misses on ComGenVid are **not** caused by the identical-frame code loophole (0/3,400 clips) or Sora video orientation (p = 0.524); and (4) STALL's best-frame / worst-motion (max/min) clip pooling is **not** a bug, as it beats average and median pooling under exact VATEX recalibration.

### 7.3 Overall Takeaway

No simple threshold tweak or score-averaging swap can simultaneously stop real-video false alarms and catch modern AI videos. Solving both failures requires addressing the two proven root causes directly: **(1) taming the extreme 498.8× weight amplification on single-domain VATEX tail features**, and **(2) restoring unnormalized multi-frame motion cues that STALL's current pipeline discards.**

## 8. Candidate Directions for Next-Phase Improvement

Based on these findings, three targeted, training-free (or light-calibration) directions stand out for follow-up experiments after team review:

1. **Tame tail weights and broaden the reference library:** Apply regularized whitening (such as ridge or Ledoit–Wolf shrinkage $W_{\text{reg}} = V (\Lambda + \gamma I)^{-1/2}$) or a multi-domain real reference mixture to cap the 498.8× tail boost, then measure the exact tradeoff between reducing optical false alarms and retaining sensitivity to Sora and VEO3.
2. **Restore discarded motion clues:** Add an auxiliary unnormalized motion branch tracking speed, multi-frame path smoothness, scene variety, and pacing regularity — signals already proven to hold **0.60–0.69 ROC AUC** on AI videos that fool STALL completely, without relying on the fragile 498.8× tail.
3. **Stabilize window sampling and close the identical-frame loophole:** Aggregate scores across overlapping windows to cut the 12.4% half-clip disagreement, and patch the rule in `src/stall.py` (line 285) that awards infinite realness likelihood to frozen duplicate frames.

## 9. Reproducible Resources & Data

- **Detailed branch appendices:** [B1_Report.md](B1_Report.md) (Branch 1: Real → AI) · [B2_Report.md](B2_Report.md) (Branch 2: AI → Real)
- **Audited Branch 1 dataset (HuggingFace):** [Nqhieu517/stall-spatial-optical-embeddings](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings) (453 clips across 5 domains, frame contact sheets, exclusion logs)
- **Statistical tables and portable scripts in this repository:**
  - Data: [reports/data/branch1_full_statistics.json](reports/data/branch1_full_statistics.json), [reports/data/branch1_all453_detailed.csv](reports/data/branch1_all453_detailed.csv), [reports/data/branch2_full_statistics.json](reports/data/branch2_full_statistics.json), [reports/data/branch2_comgenvid_detailed.csv](reports/data/branch2_comgenvid_detailed.csv)
  - Scripts & guide: [reports/README.md](reports/README.md), `reports/scripts/analyze_branch1_stats.py`, `reports/scripts/analyze_branch2_stats.py`, `reports/scripts/generate_all_figures.py`
- **Original paper:** Ben-Hayun et al., *"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026 (arXiv:2603.15026).
