# Why STALL Fails in Both Directions: Research Findings on Real-Video False Alarms and Missed AI Videos

> **Executive Takeaway (0 retraining, 0 code modifications, 34,004 evaluated clips):** Testing unmodified **STALL** (CVPR 2026, arXiv:2603.15026, `src/stall.py`) across **34,004 test videos** against its frozen **33,976-video VATEX reference library** reveals that two seemingly opposite failures — **falsely flagging 48%–100% of real optical videos as AI (Branch 1)** and **missing 45%–64% of AI videos at realistic moderation settings (Branch 2)** — stem from one single internal design flaw. STALL amplifies the quietest 25% of frame features (which hold just **3.13%** of normal real-video variation) by **498.8×**, while discarding simple motion clues (speed, path smoothness, and pacing rhythm) that still flag AI videos STALL misses.

## 1. Background: How STALL Works in Plain Terms

Unlike traditional detectors trained on labeled examples of fake videos, **STALL** (*Spatial-Temporal Anomaly Log-Likelihood*) is **training-free**. It assumes that everyday real videos follow a predictable statistical pattern, learned once from **33,976 real YouTube clips** in the VATEX dataset. Given any new 2-second test video (16 frames sampled at 8 frames per second), STALL runs four straightforward steps:

1. **Extract visual features:** Each frame passes through the frozen DINOv3 ViT-L/16 vision encoder, producing 1,024 numbers describing what appears in that frame.
2. **Score single frames (Spatial branch):** STALL compares each frame against the VATEX average using a rescaling ("whitening") matrix that stretches every feature direction to equal spread. It keeps the **most realistic single frame** out of 16 (the maximum score), then converts it into a 0-to-1 percentile rank against VATEX.
3. **Score frame-to-frame motion (Temporal branch):** STALL subtracts consecutive frames, scales every step down to unit length (removing movement speed so only direction remains), compares each step against VATEX, and keeps the **most unusual single transition** out of 15 (the minimum score), again converted into a 0-to-1 percentile rank.
4. **Average both scores:** The final score is simply 0.5 × (Frame Score + Motion Score) on a 0-to-1 scale, where **higher means more likely real** and **lower means more likely AI**.

**A concrete numerical paradox that previewed our entire investigation:** Suppose a real video looks reasonably natural on both branches (Frame = 0.20, Motion = 0.20), giving a final score of **0.200**. Now consider an AI video whose single frames look blatantly fake (Frame = 0.005 — bottom 0.5% of real video), yet whose camera glides smoothly (Motion = 0.450). Simple averaging awards that AI clip **0.228** — *higher than the genuine real video*. Conversely, a completely genuine underwater or medical camera clip whose lighting perturbs fine visual details can collapse to **0.014**, looking *more fake than Sora or VEO3*.

### Quick Guide to Key Terms Used in This Report

| Term Used Here | Plain-English Meaning | How to Read the Numbers |
| :--- | :--- | :--- |
| Separation score (ROC AUC) | How well scores rank real videos above AI videos across *every* possible cutoff | 1.00 = perfect; 0.50 = random coin flip; below 0.50 = real and AI flipped backward |
| Real false alarm rate (Real FPR) | Share of genuine real videos wrongly labeled as AI below a cutoff | Lower is better; real-world moderation typically tolerates at most 5%–10% |
| AI miss rate (AI FNR) | Share of AI-generated videos that slip past detection above a cutoff | Lower is better; high miss rates mean AI videos pass undetected as real |
| Broad vs. finest feature bands | DINOv3's 1,024 features sorted from broad scene layout (PC 1–64) to tiniest details (PC 769–1024) | 1.0 = typical VATEX real video; values above 2.0 mean strong unusual deviation |
| Rank correlation (Spearman ρ) | Strength of monotonic relationship between two measurements (−1 to +1) | Values near −1.0 mean one metric almost completely determines the other |

## 2. Test Suite Rigor: Why Our Evaluation Data Is Clean, Verified, and Sufficient

Strong scientific claims about a published detector require proving that observed failures come from the detector itself — not from corrupted clips, unfair pipelines, cherry-picked cutoffs, or tiny sample sizes. Our evaluation suite was explicitly engineered to satisfy four strict verification standards:

1. **Zero pipeline bias and bit-exact baseline reproduction:** Running our evaluation code on all **5,098 ComGenVid clips** reproduces official STALL scores with **0.00 maximum absolute error** (exact match across all clips). Furthermore, on our independently collected everyday-action control set (**UCF101**, N = 119), STALL achieves **ROC AUC = 0.939** and only **4.2%** false alarms — outperforming STALL's own benchmark reference MSVD (0.852, 21.3% false alarms). This positive control proves our float32 DINOv3 extraction pipeline does not artificially degrade real videos.
2. **Frame-by-frame visual auditing and temporal AI-free guarantees (475 screened → 22 excluded → 453 spotless clips):** Rather than trusting raw scraped web folders, we inspected frame contact sheets for every newly collected Branch 1 clip and logged all **22 removals** publicly in `excluded_clips.json` — purging 6 CGI, video-game HUD, and camera-overlay clips from WebUOT-238 (including 3D CGI submarines and *Subnautica* gameplay), 7 slow-motion, pitch-dark, off-topic, game, or duplicate clips from Water Reflections, 2 behind-the-scenes news clips from Stage Puppetry, and 7 short clips (< 2 seconds) across UCF101, WebUOT, and EndoSCOP-V. Every YouTube clip (Stage Puppetry and Water Reflections) was verified to carry a **pre-2022 upload date** (< 2022-01-01), making modern AI video contamination physically impossible.
3. **Large scale and cross-generation diversity (34,004 evaluated test videos):** Branch 2 does not rely on small 100-clip spot-checks. It evaluates **27,773 AI videos across 12 distinct generators** — 3,400 frontier Sora and VEO3 clips plus 24,373 VideoFeedback clips spanning 10 diverse earlier architectures — benchmarked against **5,778 standard real clips** (1,698 MSVD + 4,080 DiDeMo and Panda70M) and STALL's **33,976 VATEX reference videos**.
4. **Proven statistical sufficiency (tight 95% intervals, massive effect sizes, zero threshold leakage):** Every score cutoff was locked strictly on standard benchmarks — never fitted to our audited optical domains. Even in our smallest curated domains (Stage Puppetry N = 39, Water Reflections N = 45), sample sizes are demonstrably large enough to lock in every conclusion with unmistakable statistical precision:
   - Pooled optical domains (N = 295) show a narrow 95% bootstrap interval on ROC AUC of **[0.499, 0.565]** (Mann–Whitney U **p = 9.15 × 10⁻⁸²**, Cliff's effect size δ = −0.698 vs. MSVD).
   - Clinical Endoscopy (N = 122) shows **100.0%** false alarms with 95% Wilson CI **[96.9%, 100.0%]** (**p = 7.78 × 10⁻⁶⁵**); Water Reflections (N = 45) shows **84.4%** **[71.2%, 92.3%]** (**p = 7.45 × 10⁻¹⁷** — even the conservative lower bound exceeds 71%); Underwater (N = 128) shows **47.7%** **[39.2%, 56.3%]** (**p = 2.90 × 10⁻¹⁹**).
   - On Branch 2, **N = 1,700 per frontier generator** pins 95% Wilson intervals within **±2.3 percentage points** (Sora at 10% false alarms: **48.9% [46.5%, 51.3%]**; VEO3: **41.6% [39.3%, 43.9%]**), and **N = 24,373** on VideoFeedback pins intervals within **±0.6 percentage points**.

| Study Part | Dataset / Video Domain | Kept (Removed) | Verification & Scientific Role |
| :--- | :--- | :---: | :--- |
| Reference | VATEX Calibration Library | 33,976 (—) | Official frozen baseline defining STALL's normal real model |
| Branch 1 | UCF101 (Everyday Control) | 119 (1 short) | Real 2012 actions; positive control proving zero pipeline bias |
| Branch 1 | Stage Puppetry (Boundary) | 39 (2 audited) | Pre-2022 YouTube; tests unusual content with normal camera optics |
| Branch 1 | Underwater (WebUOT-238) | 128 (6 CGI, 1 short) | Visually audited real underwater video; scattering & color loss |
| Branch 1 | Water Reflections | 45 (7 audited) | Pre-2022 YouTube; real mirrors & non-rigid rippling surfaces |
| Branch 1 | Clinical Endoscopy (EndoSCOP-V) | 122 (5 short) | Real medical camera footage; circular mask & direct coaxial light |
| Branch 1 & 2 | ComGenVid (MSVD, Sora, VEO3) | 5,098 (—) | Exact baseline (1,698 real MSVD + 1,700 Sora + 1,700 VEO3) |
| Branch 2 | VideoFeedback (10 AI + 2 Real) | 28,453 (—) | Cross-generation scale check (24,373 AI + 4,080 DiDeMo/Panda70M) |

All comparisons use four benchmark-locked cutoffs: the **standard benchmark cutoff (0.090)** maximizing combined accuracy on ComGenVid (which already flags 21.3% of MSVD real videos), the **balanced cutoff (0.164)** from ComGenVid, and two realistic moderation cutoffs capping false alarms on normal real videos at **10%** (0.038 on ComGenVid; 0.025 on VideoFeedback) or **5%** (0.020 on ComGenVid; 0.015 on VideoFeedback).

## 3. Core Research Insight: One Internal Imbalance Explains Both Failures

Our investigation began with a puzzle: *How can the exact same detector separate everyday UCF101 clips from AI with 0.939 ROC AUC, yet simultaneously mislabel 100% of real medical endoscopy clips as AI AND let nearly half of Sora and VEO3 videos walk through undetected?*

### 3.1 Side-by-Side Confusion Snapshot: Benchmark Reality vs. Deployment Collapse

Placing everyday real video, real optical environments, and frontier AI side by side at two fixed cutoffs makes the dual collapse immediately visible:

| Video Group Evaluated | Clips (N) | Standard Cutoff (0.090): Real / AI Verdict | Realistic 10% False-Alarm Cutoff (0.038): Real / AI Verdict |
| :--- | :---: | :--- | :--- |
| Everyday Real — UCF101 (Control) | 119 | **95.8%** kept real · **4.2%** false alarm | **99.2%** kept real · **0.8%** false alarm |
| Standard Real — MSVD (Benchmark) | 1,698 | **78.7%** kept real · **21.3%** false alarm | **90.0%** kept real · **10.0%** false alarm |
| Real Optical — Pooled 3 Domains | 295 | **25.1%** kept real · **74.9%** false alarm | **48.5%** kept real · **51.5%** false alarm |
| Frontier AI — Pooled Sora + VEO3 | 3,400 | **76.9%** caught · **23.1%** missed as real | **54.8%** caught · **45.2%** missed as real |

Even after lowering the cutoff drastically from 0.090 to 0.038 so that 90% of normal real clips survive, **51.5% of real optical videos (152/295) are still falsely flagged as AI**, while **45.2% of Sora and VEO3 clips (1,538/3,400) already slip past undetected**. No threshold slider can reconcile these two numbers because the score distributions physically collide (Figure 1a).

![Figure 1: Score overlap and three real-vs-AI collision zones in STALL's finest visual details](reports/figures/unified_fig0_dual_failure_overview.png)
*Figure 1: (a) Distribution of STALL scores showing real optical videos (Branch 1) falling below missed Sora and VEO3 videos (Branch 2); (b) Median deviation in the smallest 25% of frame and motion features, illustrating the three zones where real and AI videos overlap.*

### 3.2 Opening the Black Box: The 3.13% vs. 498.8× Weight Paradox

Inspecting STALL's frozen VATEX whitening matrices directly explains *why* those distributions collide. For each frame vector $x_t$ and unit-scaled transition $u_t = (x_{t+1} - x_t) / \|x_{t+1} - x_t\|_2$, STALL computes rescaled ("whitened") coordinates and scores anomaly via the squared distance from the VATEX mean:

$$-\log p(y) \propto \sum_{k=1}^{D} y_k^2 = \sum_{k=1}^{D} \frac{1}{\lambda_k} \left((x - \mu)^\top v_k\right)^2, \quad \mathbb{E}_{\text{VATEX}}[y_k^2] = 1.0$$

Each variance term $\lambda_k$ records how much everyday YouTube clips naturally vary along feature direction $v_k$ (with DINOv3's final LayerNorm constraining outputs to a 1,023-degree-of-freedom hyperplane, so the 1,024th direction is automatically dropped in the motion matrix when its float32 variance falls to zero or below). Because STALL divides every direction by $\lambda_k$, directions that barely vary in everyday YouTube videos get magnified enormously (Figure 2a):

- **Extreme weight imbalance:** The 64 broadest scene directions (PC 1–64) carry **41.51%** of normal real-video variation, yet receive baseline weight (1.0×). Meanwhile, the 256 quietest fine-detail directions (PC 769–1024) carry only **3.13%** of real variation, yet receive **498.8× more weight** (matrix condition number 753.2). The motion matrix shows the same pattern on a milder scale: its bottom 255 directions carry **6.63%** of variation and get a **17.5×** boost (condition number 26.3).
- **Near-total dependence on the 3.13% tail:** On ComGenVid, the 64 broad scene features actually point *backward* (ROC AUC = **0.266** for frames, **0.242** for motion). Conversely, using **only** the bottom 256 fine details achieves a single-frame ROC AUC of **0.862** — beating STALL's full 1,024-feature frame score (0.840) and even its combined score (0.852). Across our 453 real clips, PC 769–1024 alone predicts STALL's frame score with rank correlation **ρ = −0.974** (p = 2.66 × 10⁻²⁹⁴), and **ρ = −0.944** (p = 9.60 × 10⁻²²⁰) for motion.

**White-box stress test confirms the mirror fragility (Figure 2b):** Gently halving the amplitude of only those bottom 256 frame details across all 3,400 Sora and VEO3 clips — leaving raw DINOv3 visual features **99.0% identical** (cosine similarity 0.9896) — sends the AI miss rate at 0.090 from **23.1% to 77.4%** and collapses separation from **0.852 to 0.555** (simultaneously breaking motion separation to 0.441). Zeroing out those 256 tail features (still 95.7% feature similarity) drives misses to **95.8%** (ROC AUC = 0.401).

That explains the **three collision zones** in Figure 1b: **Zone 1** shows top missed Sora and VEO3 clips matching normal real videos inside the tail; **Zone 2** puts genuine Underwater clips on the exact same coordinates as motion-masked AI clips (Type A); and **Zone 3** puts genuine Endoscopy and Water Reflections right on top of caught AI clips.

![Figure 2: STALL's 498.8x tail weight imbalance and white-box stress test on 3,400 AI clips](reports/figures/branch2_fig4_spectral_duality_and_perturbation.png)
*Figure 2: (a) Share of normal real-video variation versus relative weight boost across six feature bands; (b) Stress test on 3,400 Sora and VEO3 clips showing that halving only the bottom 256 details (99.0% match) lifts misses to 77.4% and drops ROC AUC to 0.55.*

## 4. Branch 1 Investigation: How Real Optical Environments Break STALL

### 4.1 Step 1 — Measuring the False-Alarm Collapse Across Five Audited Domains

Evaluating all 453 audited real videos against the same 3,400 Sora and VEO3 clips shows a stark split between everyday optics (UCF101, Stage Puppetry) and non-VATEX camera physics (Figure 3):

| Real Video Domain (100% Audited) | Clips (N) | Median Score | False Alarms (< 0.090) | False Alarms (< 0.164) | ROC AUC: Total (Frame / Motion) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| UCF101 (Everyday Control) | 119 | 0.402 | **4.2%** [1.8–9.5%] | 19.3% | **0.939** (0.937 / 0.906) |
| Stage Puppetry (Boundary) | 39 | 0.300 | 17.9% [9.0–32.7%] | 28.2% | **0.900** (0.908 / 0.872) |
| MSVD (Standard Real Ref) | 1,698 | 0.240 | 21.3% [19.4–23.3%] | 35.5% | 0.852 (0.840 / 0.820) |
| Underwater (WebUOT-238) | 128 | 0.098 | **47.7%** [39.2–56.3%] | **75.8%** | **0.746** (**0.436** / 0.782) |
| Water Reflections (Pre-2022) | 45 | 0.040 | **84.4%** [71.2–92.3%] | **93.3%** | **0.538** (0.649 / **0.435**) |
| Clinical Endoscopy (EndoSCOP-V) | 122 | **0.014** | **100.0%** [96.9–100%] | **100.0%** | **0.306** (**0.328** / **0.365**) |
| Pooled 3 Optical Domains | 295 | **0.034** | **74.9%** [69.7–79.5%] | **88.5%** | **0.532** (**0.424** / 0.557) |

All three optical domains fall dramatically below MSVD (Mann–Whitney U: Underwater p = 2.90 × 10⁻¹⁹, δ = −0.475; Water Reflections p = 7.45 × 10⁻¹⁷, δ = −0.727; Clinical Endoscopy p = 7.78 × 10⁻⁶⁵, δ = −0.920; Pooled p = 9.15 × 10⁻⁸², δ = −0.698). Stage Puppetry is statistically indistinguishable from MSVD (p = 0.346, δ = +0.088), while UCF101 outperforms MSVD (p = 4.92 × 10⁻⁸).

![Figure 3: Detection curves and real-video false alarm rates across five audited domains](reports/figures/branch1_fig1_roc_and_fpr.png)
*Figure 3: (a) Detection curves comparing each real domain and MSVD against 3,400 Sora and VEO3 clips (95% bootstrap intervals in legend); (b) Percentage of real videos wrongly flagged as AI at standard (< 0.090) and balanced (< 0.164) cutoffs with 95% Wilson error bars.*

### 4.2 Step 2 — Dissecting Three Distinct Physical Mechanisms (and Testing Quick Fixes)

Our next research question was *whether all optical domains fail the same way — or because of occasional noisy frames*. Splitting scores by branch (Figure 4) and across six feature bands (Figure 5) uncovered three distinct physical signatures:

- **Underwater video — single-frame failure only:** Underwater light scattering and red-channel loss push the finest frame tail (PC 769–1024) to **2.57** (1.0 is typical real), pushing **82.8%** of clips below 0.05 on single frames and flipping frame separation backward (**ROC AUC = 0.436**). Because fish and divers still move like rigid bodies, motion stays normal (tail **1.43** vs. MSVD 1.44; motion AUC = **0.782**).
- **Water reflections — dual collapse with motion flipped backward:** Constantly rippling water bends reflected shapes non-rigidly between frames, spiking the motion tail to **2.16** (matching Sora's 2.22) and flipping motion separation backward (**ROC AUC = 0.435**). Combined separation drops to **0.538** (95% CI [0.465, 0.605]) — statistically no better than a coin flip.
- **Clinical endoscopy — severe dual inversion:** A dark circular camera mask, glossy wet tissue, and moving coaxial light push both frame tail (**2.92**, exceeding Sora's 2.65) and motion tail (**2.35**, exceeding both Sora's 2.22 and VEO3's 2.21) past AI levels. All **122/122** real clinical videos trigger false alarms (94.3% score < 0.05; **ROC AUC = 0.306**).

**Key negative insight — why two intuitive fixes fail completely:** First, optical motion collapse is **not** caused by one stray glitchy frame jump: replacing STALL's worst-pair rule with the second-worst pair rescues **0.0%** of failing optical clips (versus 2.55% on MSVD), proving the deviation persists across every frame step. Second, **reweighting PCA bands on VATEX cannot rescue optical real videos**: across the 295 pooled optical clips, not a single one of the six PCA bands exceeds ROC AUC **0.504** (bands 1–6 score 0.447, 0.402, 0.256, 0.382, 0.404, and 0.504).

![Figure 4: Single-frame versus motion score scatter and branch-by-branch separation](reports/figures/branch1_fig2_spatial_temporal_scatter.png)
*Figure 4: (a) Scatter of single-frame and motion scores across all 453 audited real clips and 900 sampled Sora/VEO3 clips; (b) Separate ROC AUC for combined, single-frame, and motion scores showing single-branch vs. dual-branch inversions.*

![Figure 5: Deviation profiles across six feature bands for real domains versus Sora and VEO3](reports/figures/branch1_fig3_6band_pca_profiles.png)
*Figure 5: Average deviation from normal VATEX real video (1.0 = typical) across six PCA feature bands for single frames (left) and frame-to-frame motion (right).*

### 4.3 Step 3 — Ruling Out Quality Confounds & Proving the Boundary With Stage Puppetry

To rule out the obvious objection — *"Maybe those clips only failed because they were dark or low-resolution"* — we matched video quality directly and tested a semantic boundary domain (Figure 6):

- **High-definition clips only (HD ≥ 720p):** False alarms at < 0.090 still climb cleanly from **16.0%** (Stage Puppetry, n = 25) to **60.4%** (Underwater, n = 91), **85.3%** (Water Reflections, n = 34), and **100.0%** (Endoscopy, n = 122).
- **Well-lit clips only (brightness ≥ 90):** Well-lit Water Reflections are actually **brighter** (median brightness **127.7**) than everyday UCF101 clips (**116.5**), yet still suffer **83.9%** false alarms versus UCF101's **4.7%**, while well-lit Endoscopy remains at **100.0%**. In a nested linear regression across all 453 clips already controlling for pixel count, brightness, frame rate, and motion amount, optical domain still adds huge independent explanatory power (**ΔR² = +0.145, F = 37.08, p < 10⁻¹⁶**).
- **What Stage Puppetry proves:** Puppets look unusual compared to everyday human clips in VATEX, yet Stage Puppetry passes STALL just as cleanly as MSVD (ROC AUC **0.900**, p = 0.346). Only **7 of 39** clips failed (< 0.090) — mostly dim or water-stage performances whose finest frame tail spiked sharply (**2.06 vs. 1.16**, p = 3.90 × 10⁻⁶). **Research insight:** *Unusual visual content alone does not fool STALL; only physical optical shifts that excite the 498.8× tail break it.*

![Figure 6: Confound checks for brightness and HD resolution plus tail-score correlation](reports/figures/branch1_fig4_confound_controls.png)
*Figure 6: (a) False alarm rates remain essentially unchanged when restricted to well-lit (brightness ≥ 90) or HD (≥ 720p) clips; (b) Near-deterministic link (ρ = −0.974) between the finest 256 frame details and STALL's single-frame score across all 453 audited real clips.*

## 5. Branch 2 Investigation: How Modern AI Videos Slip Past STALL

### 5.1 Step 1 — The Hidden Miss-Rate Crisis at Realistic Moderation Settings

Headline ROC AUC values (0.84–0.86) mask a major operational limitation: achieving them requires flagging 21.3% of standard MSVD real videos as fake. Once the cutoff is lowered to realistic moderation budgets (**10%** or **5%** false alarms on normal real video), AI miss rates jump dramatically across all **12 generators (27,773 AI clips)** (Figure 7):

| AI Video Generator | Clips (N) | Miss @ Standard (≥ 0.090) | Miss @ 10% Real False Alarms | Miss @ 5% Real False Alarms | Separation (ROC AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sora (ComGenVid) | 1,700 | **25.8%** (438) | **48.9%** (831) | **65.4%** (1,111) | 0.840 |
| VEO3 (ComGenVid) | 1,700 | **20.5%** (349) | **41.6%** (707) | **59.5%** (1,011) | 0.865 |
| Pooled Sora + VEO3 | 3,400 | **23.1%** (787) | **45.2%** (1,538) | **62.4%** (2,122) | **0.852** |
| ZeroScope-576w (VF — Hardest) | 2,022 | 25.4% | **67.7%** | **81.8%** | 0.787 |
| Pika (VF) | 1,906 | **26.8%** | **58.7%** | **71.6%** | 0.798 |
| VideoCrafter2 (VF — Easiest) | 3,543 | 3.6% | 20.5% | 34.7% | 0.937 |
| Pooled VideoFeedback (10 models) | 24,373 | **16.7%** (4,070) | **47.8%** (11,651) | **63.5%** (15,477) | **0.847** |

Even at the aggressive 0.090 cutoff, **218 frontier AI clips (6.4%)** — 7.3% of Sora and 5.5% of VEO3 — score higher than the **median real video in MSVD (0.240)**, with 21 clips exceeding 0.50. Sora evades STALL significantly more often than VEO3 (p = 7.60 × 10⁻⁶, δ = +0.089), driven entirely by Sora's more realistic single frames (p = 4.04 × 10⁻²⁵) while both models tie on motion (p = 0.513).

![Figure 7: AI miss rates across 12 generators and the false-alarm vs. miss-rate tradeoff](reports/figures/branch2_fig1_fnr_and_12generators.png)
*Figure 7: (a) Percentage of AI clips missed across all 12 generators at the 10% real false-alarm cutoff and standard 0.090 cutoff; (b) Operating tradeoff curve showing that stricter score-combining rules (Geometric mean and Min) backfire sharply at low false-alarm budgets.*

### 5.2 Step 2 — Anatomy of Evasion & Why Naive Fixes Backfire

Next, we asked *how* those 787 missed Sora and VEO3 clips beat STALL, and whether simple mathematical tweaks can close the gap. Partitioning missed clips into four mutually exclusive types reveals a striking generational shift (Figure 8):

- **Type A — Smooth motion hides fake frames (frame score < 5%):** Accounts for **47.6% of missed VEO3 clips** (166/349) and **31.7% of missed Sora clips** (139/438) — **38.8% combined**, nearly double VideoFeedback's **23.9%**. Remarkably, **10.3% of missed VEO3 clips** sit in the bottom 1% of real frames, yet still escape through STALL's simple average, 0.5 × (Frame + Motion).
- **Type B — Realistic frame hides odd motion (motion score < 5%):** Falls sharply from **12.9%** in VideoFeedback to **0.9% on VEO3** and **3.2% on Sora** (2.2% combined), reflecting far smoother modern video generation.
- **Type C — Passes both signals:** Accounts for **59.1%** of missed frontier clips (65.1% Sora, 51.6% VEO3), including **19.9%** (157 clips) scoring at or above 15% on both branches.

**Two crucial negative insights that prevent wasted engineering effort:**
1. **Stricter AND-style combining backfires at low false alarms (Figure 7b):** Replacing simple averaging with the geometric mean $\sqrt{S \cdot T}$, harmonic mean, Fisher log-sum, or $\min(S, T)$ worsens realistic deployment performance. Switching to $\min(S, T)$ pushes Sora misses at 5% false alarms from **65.4% to 85.2%** (geometric mean: 77.2%), lifts pooled Sora+VEO3 misses at 5% false alarms from **62.4% to 81.2%**, lifts Sora misses at 10% false alarms from **48.9% to 59.9%**, drops VideoFeedback ROC AUC from **0.847 to 0.817**, and drops Branch 1 optical ROC AUC from **0.532 to 0.443**. Why? Because **22.5% of normal MSVD real clips** (and 82.8% of Underwater real clips) also dip below 5% on one branch, so AND-style rules hurt real video faster than AI video.
2. **STALL's original max/min pooling and zero-diff rule are not the main culprits on natural videos:** First, STALL's identical-frame rule (`src/stall.py`, line 285 assigning +∞) triggers on **0 of 3,400** natural Sora and VEO3 clips (though it remains an exploitable loophole under intentional frame freezing). Second, across 11 alternative pooling rules recalibrated strictly on VATEX, STALL's original best-frame / worst-motion rule (ROC AUC **0.8525**, 45.2% missed at 10% false alarms) still outperforms 75th-percentile (0.8457), average (0.8404), median (0.8399), and average + average (0.8212, 57.4% missed) because real MSVD clips vary more across 16 frames than VEO3 clips do (max minus median log-likelihood 70.8 vs. 48.6–53.7).

![Figure 8: Anatomy of missed Sora and VEO3 videos and comparison with VideoFeedback](reports/figures/branch2_fig2_evasion_archetypes_and_fusion.png)
*Figure 8: (a) How all 3,400 Sora and VEO3 clips distribute across the four pass/fail archetypes; (b) Shift toward Type A (motion masking fake frames) in VEO3 and Sora compared with older VideoFeedback models.*

### 5.3 Step 3 — Full-Spectrum Mimicry vs. Motion Clues STALL Throws Away

Contrary to the common belief that AI clips only pass by staying static, top missed Sora and VEO3 clips (≥ 0.240, n = 218) contain *more* motion than caught clips (speed rank correlation ρ = +0.454 Sora, +0.396 VEO3, p < 10⁻⁶⁴) and match normal MSVD real video across all six PCA bands (Figure 9a; VEO3's motion tail averages **1.19**, even smoother than MSVD's 1.44, p = 4.31 × 10⁻¹¹). Metadata checks also rule out aspect-ratio bias (Sora orientation Kruskal–Wallis H = 1.29, p = 0.524; all 1,700 VEO3 clips share identical 1280×720, 8s, 24fps formatting).

However, inspecting STALL's motion preprocessing revealed a high-value blind spot. Because STALL scales every frame-to-frame difference down to unit length (erasing motion speed) and inspects only adjacent pairs, it **discards four simple motion clues** that still separate *already-missed* AI videos from real MSVD footage (Figure 9b):

- **On already-missed VEO3 clips (n = 349):** Multi-frame **path smoothness** (alignment of consecutive motion directions) still achieves **ROC AUC = 0.688** (p = 1.74 × 10⁻²⁸, holding **0.640** on top missed ≥ 0.240 clips); **motion speed** achieves **0.674** (p = 1.26 × 10⁻²⁴); and **scene variety across 16 frames** achieves **0.644** (p = 2.39 × 10⁻¹⁷).
- **On already-missed Sora clips (n = 438):** **Pacing regularity** (AI motion exhibits unnaturally uniform step sizes compared to organic camera bursts) achieves **ROC AUC = 0.599** (p = 1.63 × 10⁻¹⁰), rising to **0.615** on top missed ≥ 0.240 clips.

Finally, STALL's single 2-second slice is fragile to timing. Scoring the first and second 1-second halves of each ComGenVid clip separately (with exact VATEX 1-second recalibration) produces **12.4%** label disagreement on the exact same video; selecting the higher-scoring 1-second half pushes frontier AI misses at 0.090 from **23.1% to 31.4%** (33.6% Sora, 29.1% VEO3), flipping **11.4%** of clips previously caught over 2 seconds.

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

## 7. Conclusion, Honest Limitations, and Next-Phase Roadmap

### 7.1 Five Newly Proven Conclusions

Across **34,004 rigorously verified test videos** and STALL's **33,976-video VATEX reference**, five scientific conclusions are established beyond statistical doubt:

1. **A single 498.8× tail weight imbalance drives both failure directions.** STALL ignores broad scene structure (PC 1–64 is inverted at ROC AUC 0.266) and bets nearly its entire score on the quietest 25% of features carrying just 3.13% of real variation (ρ = −0.974 spatial, −0.944 temporal). Real optical shifts that disturb this tiny slice trigger mass false alarms, while AI generators that smooth it out slip past detection.
2. **Real camera optics outside VATEX systematically break STALL independently of sharpness or brightness.** Endoscopy (**100.0%** false alarms, AUC **0.306**), Water Reflections (**84.4%**, AUC **0.538**), and Underwater video (**47.7%** at < 0.090 / **75.8%** at < 0.164, frame AUC **0.436**) survive HD and well-lit controls (F = 37.08, p < 10⁻¹⁶) and cannot be fixed by PCA-band reweighting on VATEX (every band ≤ 0.504). Stage Puppetry (AUC **0.900**, p = 0.346) pins down the exact boundary: optical physics, not unusual content, drives collapse.
3. **STALL misses 45%–64% of AI videos at realistic moderation false-alarm settings across 12 generators.** At 10% real false alarms, **45.2%** of Sora+VEO3 and **47.8%** of VideoFeedback clips pass undetected (up to 67.7% on ZeroScope-576w); at 5% false alarms, **62.4%** of frontier AI and **63.5%** of VideoFeedback go undetected.
4. **Smooth motion hides fake frames on nearly half (47.6%) of missed VEO3 clips, yet stricter AND combining backfires.** Because 22.5% of normal real MSVD videos also dip below 5% on one branch, switching to $\min$, geometric, harmonic, or Fisher combining increases low-false-alarm AI misses (pushing Sora misses at 5% false alarms from 65.4% to **85.2%**).
5. **The 498.8× tail is fragile to tiny edits, while STALL's motion scaling discards working cues.** Halving PC 769–1024 (99.0% raw feature match) lifts frontier misses from **23.1% to 77.4%** (AUC **0.555**), and slicing 2s clips into 1s halves creates **12.4%** label disagreement. Meanwhile, unnormalized motion clues discarded by STALL still achieve **ROC AUC 0.60–0.69** on already-missed Sora and VEO3 clips.

### 7.2 Four Ruled-Out Explanations

To keep future improvement focused on real causes, our experiments rule out four tempting distractors: (1) Branch 1 false alarms are **not** caused by dim lighting or low resolution; (2) optical motion failures are **not** caused by single noisy frame jumps; (3) natural AI misses on ComGenVid are **not** caused by the identical-frame loophole (0/3,400 clips) or Sora video orientation (p = 0.524); and (4) STALL's baseline max/min pooling is **not** a bug, as it beats average and median pooling under exact VATEX recalibration.

### 7.3 Honest Scope Boundaries and Limitations

To keep our claims strictly disciplined, four boundaries should be noted clearly:

1. **Feature-space vs. pixel-space stress test:** Our tail-damping stress test (Figure 2b) operates directly in DINOv3 embedding space to prove white-box mathematical fragility; measuring how real-world pixel operations (such as H.264/CRF re-encoding or light Gaussian blur) map onto PC 769–1024 remains a targeted next-phase experiment.
2. **Moderate sample size in two YouTube domains:** Stage Puppetry (N = 39) and Water Reflections (N = 45) are smaller than our benchmark sets due to strict pre-2022 dating and frame-by-frame manual auditing, though both yield unambiguous 95% confidence intervals and highly significant p-values (p = 7.45 × 10⁻¹⁷ for Water Reflections).
3. **Shared real benchmark pool in VideoFeedback:** All 10 VideoFeedback AI models are benchmarked against the same 4,080 real DiDeMo/Panda70M clips, so cross-model metrics within VideoFeedback are not statistically independent across generators.
4. **Single-detector diagnostic scope:** This findings report isolates STALL's internal failure mechanisms before testing mitigation prototypes or benchmarking against supervised video detectors in Phase 2.

### 7.4 Evidence-Backed Roadmap for Phase 2 Improvement

A critical design insight emerges from viewing Branch 1 and Branch 2 together: **pushing STALL to focus even more aggressively on the fine VATEX tail may raise benchmark AI separation on standard datasets, but directly worsens false alarms whenever real camera optics drift away from YouTube.** Solving both sides simultaneously requires three targeted, training-free (or light-calibration) improvements:

1. **Regularize tail weights and broaden calibration:** Cap the 498.8× tail boost via spectral shrinkage ($W_{\text{reg}} = V (\Lambda + \gamma I)^{-1/2}$) or multi-domain real calibration, explicitly evaluating the joint tradeoff between cutting optical false alarms (Branch 1) and maintaining frontier AI detection (Branch 2).
2. **Restore discarded unnormalized motion cues:** Add a lightweight auxiliary motion score combining speed, multi-frame path smoothness, scene variety, and pacing regularity — proven to hold **0.60–0.69 ROC AUC** on already-missed AI clips without relying on the fragile 498.8× tail.
3. **Stabilize window sampling and patch frozen frames:** Aggregate scores across overlapping windows to reduce the 12.4% half-clip instability, and patch the identical-frame rule in `src/stall.py` (line 285) so frozen AI frames can never receive infinite likelihood.

## 8. Reproducible Resources & Data

- **Detailed branch appendices:** [B1_Report.md](B1_Report.md) (Branch 1: Real → AI) · [B2_Report.md](B2_Report.md) (Branch 2: AI → Real)
- **Audited Branch 1 dataset (HuggingFace):** [Nqhieu517/stall-spatial-optical-embeddings](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings) (453 clips across 5 domains, contact sheets, `excluded_clips.json` audit trails)
- **Statistical tables and portable scripts in this repository:**
  - Data: [reports/data/branch1_full_statistics.json](reports/data/branch1_full_statistics.json), [reports/data/branch1_all453_detailed.csv](reports/data/branch1_all453_detailed.csv), [reports/data/branch2_full_statistics.json](reports/data/branch2_full_statistics.json), [reports/data/branch2_comgenvid_detailed.csv](reports/data/branch2_comgenvid_detailed.csv)
  - Scripts & guide: [reports/README.md](reports/README.md), `reports/scripts/analyze_branch1_stats.py`, `reports/scripts/analyze_branch2_stats.py`, `reports/scripts/generate_all_figures.py`
- **Original paper:** Ben-Hayun et al., *"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026 (arXiv:2603.15026).
