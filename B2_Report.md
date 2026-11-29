# Branch 2 Appendix: AI-to-Real Evasion and Spectral Fragility in STALL (CVPR 2026)

## 1. Executive Summary

> **Core Hypothesis:** We hypothesized that STALL's headline ROC AUC (~0.85) hides severe AI miss rates (False Negatives) at realistic moderation false-alarm budgets (5%–10% real FPR), driven by three structural weaknesses in `src/stall.py`: (1) simple averaging 0.5 × (Frame + Motion) letting smooth AI motion mask fake single frames, (2) unit-length motion scaling erasing raw speed and multi-frame path physics, and (3) extreme 498.8× weight amplification on the quietest 3.13% of frame features creating a fragile evasion vulnerability.

> **Headline Test Results (27,773 AI videos across 12 generators + 5,778 benchmark real clips):** Fixing normal real false alarms at **10%** allows **48.9%** of Sora clips (831/1,700), **41.6%** of VEO3 clips (707/1,700) — **45.2% pooled** — and **47.8%** of VideoFeedback AI clips (11,651/24,373, peaking at **67.7%** on ZeroScope-576w) to slip past undetected. At **5%** real false alarms, misses jump to **62.4%** on frontier AI (**65.4%** Sora, **59.5%** VEO3) and **63.5%** on VideoFeedback. Even at the aggressive 0.090 cutoff, **23.1%** of frontier clips escape, and **6.4% (218 clips)** outscore the median real video in MSVD (0.240).

> **Key Deductions:** Nearly half of missed VEO3 clips (**47.6%**) already fail STALL's single-frame check (< 5%, including **10.3%** below 1%) before smooth motion rescues them, yet stricter AND-style score combining backfires at low FPR (**Pareto Trap**: Min drives Sora misses at 5% FPR from **65.4% → 85.2%**; continuity-corrected Fisher and Geometric means are strictly monotonic with identical **0.8528** AUC). Natural ComGenVid misses are *not* caused by max/min pooling or the identical-frame code bug (0/3,400 natural frozen clips). In a theoretical white-box embedding-space upper bound (asymmetric fake-only projection onto `PC 769–1024`, unverified in uint8/H.264 pixel space), halving the bottom 256 fake coordinates (**99.0%** raw cosine match) lifts frontier AI misses from **23.1% → 77.4%** (ROC AUC **0.8525 → 0.5545**), whereas symmetric detector-side spectral damping (`ShrinkPct/ShrinkLog 2e−2, 1e−3`) reduces ComGenVid AUC more modestly (**0.8525 → 0.8337**, −0.0188). Meanwhile, unnormalized motion clues discarded by STALL still achieve **ROC AUC 0.60–0.69** on AI clips STALL completely missed.

## 2. Hypothesis Origin, Scale, and Evaluation Protocol

### 2.1 Structural Suspects Inspected in STALL's Codebase

Direct inspection of `src/stall.py` and `src/whitening_transform.py` identified four concrete failure mechanisms to test systematically:
- **Simple branch averaging (0.5 × Frame + 0.5 × Motion):** Allows an AI clip scoring in the bottom 0.5% on single frames (Frame = 0.005) to pass easily if motion looks smooth (Motion = 0.450 → combined 0.228).
- **Frame pooling and identical-frame loophole:** Keeping the best single frame (max) and worst motion step (min) — plus line 285 assigning +∞ likelihood to identical consecutive frames — could potentially shelter AI clips with isolated lucky frames or frozen segments.
- **L2 normalization of frame differences:** Scaling every consecutive transition to unit length erases raw movement speed, pacing variability, and multi-frame trajectory curvature.
- **Extreme tail amplification:** Dividing by tiny VATEX eigenvalues concentrates nearly all detection signal in a tiny 3.13% tail of raw DINOv3 variance.

### 2.2 Large-Scale Multi-Generation Evaluation Rigor

Branch 2 evaluates **27,773 AI videos from 12 generators** against **5,778 standard real videos** using STALL's unmodified scoring pipeline (`src/stall.py`, bit-exact **0.00** reproduction error on ComGenVid):
- **Frontier AI (ComGenVid):** **1,700 OpenAI Sora** + **1,700 Google VEO3** clips tested against **1,698 MSVD real clips** (fixed real-only cutoffs: 10% real FPR → **0.0380**; 5% real FPR → **0.0197**; standard Youden cutoff → **0.0903**).
- **Cross-Generation Scale Check (VideoFeedback):** **24,373 AI clips across 10 earlier architectures** tested against **4,080 DiDeMo + Panda70M real clips** (10% real FPR → **0.0254**; 5% real FPR → **0.0152**).
- **Exact VATEX Recalibration:** Every counterfactual test (alternative pooling rules and 1-second vs. 2-second window slicing) was recalibrated directly on all **33,976 VATEX reference clips** stored in `precomputed/stall_params_vatex_dino_v3.npz`.

## 3. Core Test Results Across 12 AI Generators (27,773 AI Clips)

Moderate headline ROC AUC (~0.85) masks severe AI evasion across both frontier and earlier video generators once real false alarms are held to realistic 5%–10% levels (Figure 1):

| AI Video Generator (Source) | Clips (N) | Miss @ Standard ≥ 0.090 [95% CI] | Miss @ 10% Real FPR [95% CI] | Miss @ 5% Real FPR [95% CI] | ROC AUC (Total · S / T) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sora** (ComGenVid) | 1,700 | **25.8%** [23.7–27.9%] | **48.9%** [44.2–53.5%] | **65.4%** [60.5–68.3%] | **0.840** (0.816 / 0.816) |
| **VEO3** (ComGenVid) | 1,700 | **20.5%** [18.7–22.5%] | **41.6%** [36.9–46.2%] | **59.5%** [53.9–63.6%] | **0.865** (0.863 / 0.825) |
| **Pooled Sora + VEO3** | **3,400** | **23.1%** [21.8–24.6%] | **45.2%** [40.9–49.4%] | **62.4%** [57.7–65.6%] | **0.852** (0.840 / 0.820) |
| ZeroScope-576w (VF) | 2,022 | 25.4% [23.5–27.3%] | **67.7%** [63.3–70.6%] | **81.8%** [79.2–85.4%] | 0.787 (0.679 / 0.839) |
| Pika (VF) | 1,906 | **26.8%** [24.9–28.8%] | **58.7%** [55.0–61.3%] | **71.6%** [68.4–75.2%] | 0.798 (0.786 / 0.769) |
| ModelScope (VF) | 3,772 | 20.8% [19.5–22.1%] | 56.0% [52.5–58.6%] | 72.0% [69.0–75.0%] | 0.822 (0.740 / 0.844) |
| LaVie-base (VF) | 2,789 | 20.4% [18.9–21.9%] | 54.6% [51.0–57.0%] | 69.6% [66.5–72.9%] | 0.823 (0.773 / 0.822) |
| AnimateDiff (VF) | 992 | 16.8% [14.6–19.3%] | 48.6% [44.3–52.3%] | 65.1% [60.9–69.5%] | 0.846 (0.828 / 0.818) |
| SoRA-Clip (VF) | 898 | 20.6% [18.1–23.4%] | 48.6% [44.3–52.7%] | 60.6% [56.3–64.5%] | 0.831 (0.805 / 0.818) |
| Text2Video-Zero (VF) | 4,519 | 18.9% [17.8–20.0%] | 48.0% [44.7–50.3%] | 62.6% [59.6–65.7%] | 0.836 (0.755 / 0.860) |
| LVDM (VF) | 2,973 | 8.7% [7.7–9.7%] | 46.6% [42.3–49.5%] | 68.2% [64.1–72.4%] | 0.875 (0.822 / 0.867) |
| Fast-SVD (VF) | 959 | 10.5% [8.7–12.6%] | 34.3% [30.2–38.6%] | 54.5% [49.7–59.1%] | 0.884 (0.858 / 0.865) |
| VideoCrafter2 (VF) | 3,543 | 3.6% [3.1–4.3%] | 20.5% [18.0–22.6%] | 34.7% [31.4–38.0%] | 0.937 (0.882 / 0.934) |
| **Pooled VideoFeedback (10)** | **24,373** | **16.7%** [16.2–17.2%] | **47.8%** [44.7–49.8%] | **63.5%** [60.8–66.4%] | **0.847** (0.786 / 0.853) |

*(Fixed-FPR 95% CIs above use stratified two-sample bootstrap `B = 2,000, seed = 42` jointly resampling real quantile thresholds and fake scores; equal-weighted 10-generator VideoFeedback macro-AUC = **0.8440**, macro-FNR@10% = **48.4%**.)*

Sora slips past detection significantly more often than VEO3 (Mann–Whitney U **p = 7.60 × 10⁻⁶**, Cliff's δ = +0.089), driven entirely by stronger single-frame realism (**p = 4.04 × 10⁻²⁵**, δ = +0.205) while both models perform identically on motion (**p = 0.513**, δ = +0.013). High-confidence evasion is substantial: **218 frontier clips (6.4%)** — 7.3% of Sora and 5.5% of VEO3 (plus 945 / 3.9% of VideoFeedback) — outscore the median real video in MSVD (0.240), and **21 frontier clips** (14 Sora, 7 VEO3) exceed 0.50.

![Figure 1: AI miss rates across 12 generators and the false-alarm vs. miss-rate tradeoff](reports/figures/branch2_fig1_fnr_and_12generators.png)
*Figure 1: (a) AI miss rates across all 12 generators at the 10% real false-alarm cutoff and standard 0.090 cutoff; (b) Tradeoff curve showing high low-FPR misses and why stricter AND-style score combining backfires.*

## 4. Deep Analysis: Evasion Archetypes, Fusion Trap, Pooling Controls, and Discarded Motion Clues

### 4.1 Four Evasion Archetypes and the Pareto Trap of Stricter Combining

Partitioning all missed AI clips (≥ 0.090) into four mutually exclusive archetypes exposes a sharp generational shift toward **Type A (motion masking fake single frames)** (Figure 2):

| AI Group Missed (≥ 0.090) | Total Missed (k / N) | Type A: Motion Hides Fake Frames (S < 5%) | Extreme Type A (S < 1%) | Type B: Frame Hides Odd Motion (T < 5%) | Type C: Passes Both (C2 Mod / C1 Strong ≥ 15%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VEO3** | 349 / 1,700 (20.5%) | **47.6%** (166) | **10.3%** (36) | **0.9%** (3) | 34.4% (120) / 17.2% (60) |
| **Sora** | 438 / 1,700 (25.8%) | **31.7%** (139) | 5.5% (24) | 3.2% (14) | 42.9% (188) / 22.1% (97) |
| **Pooled Sora + VEO3** | 787 / 3,400 (23.1%) | **38.8%** (305) | **7.6%** (60) | **2.2%** (17) | 39.1% (308) / 19.9% (157) |
| VideoFeedback (10 models) | 4,070 / 24,373 (16.7%) | 23.9% (974) | 4.7% (192) | **12.9%** (526) | 44.5% (1,812) / 18.6% (758) |

![Figure 2: Anatomy of missed Sora and VEO3 videos and comparison with VideoFeedback](reports/figures/branch2_fig2_evasion_archetypes_and_fusion.png)
*Figure 2: (a) Distribution of all 3,400 Sora and VEO3 clips across the four pass/fail archetypes; (b) Generational shift toward Type A (motion masking fake frames) in VEO3 and Sora compared with VideoFeedback.*

Because Type A drives nearly half of VEO3 evasion, we tested whether replacing STALL's arithmetic mean 0.5 × (S + T) with stricter AND-style rules fixes low-FPR misses. **Every AND-style rule backfired (Pareto Trap, Figure 1b):**

| Score-Combining Rule (0 Retraining) | ComGenVid AUC (Sora / VEO3) | Miss @ 5% FPR (Sora / VEO3) | Miss @ 10% FPR (Sora / VEO3) | VideoFeedback AUC (28.4k) | Branch 1 Optical AUC (N = 295) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Official STALL: 0.5 × (S + T)** | 0.8525 (0.840 / 0.865) | **65.4% / 59.5%** | **48.9% / 41.6%** | **0.8470** | **0.5322** |
| Fisher Log-Sum: log(S_cc · T_cc) | **0.8528** (0.837 / **0.868**) | 77.1% / 68.4% | 52.9% / 42.3% | 0.8369 | 0.4892 |
| Geometric Mean: √(S_cc · T_cc) | **0.8528** (0.837 / **0.868**) | 77.1% / 68.4% | 52.9% / 42.3% | 0.8369 | 0.4892 |
| Harmonic Mean: 2 S_cc T_cc/(S_cc + T_cc) | 0.8485 (0.831 / 0.866) | 83.9% / 76.3% | 55.2% / 44.6% | 0.8251 | 0.4518 |
| Stricter Min: min(S, T) | 0.8448 (0.827 / 0.863) | 85.2% / 77.2% | 59.9% / 48.7% | 0.8166 | 0.4425 |
| Single Branch Only (Frame / Motion) | 0.840 / 0.820 | 87.4% / 58.4% (Sora) | 66.1% / 48.4% (Sora) | 0.786 / 0.853 | 0.424 / 0.557 |

Although AND-style rules trim misses slightly at an impractical 20% real FPR (25.6% → 22.2%), they penalize the **22.5% of normal MSVD real clips** (and 82.8% of Underwater clips) that naturally dip below 5% on the spatial branch, forcing cutoffs downward and worsening AI evasion at 5%–10% FPR.

### 4.2 Ruling Out Natural-Data Pooling, Identical-Frame Bugs, and Metadata Confounds

Three plausible secondary hypotheses were rigorously falsified:
1. **Identical-frame loophole (`src/stall.py` line 285):** Occurred in **0 of 3,400** natural Sora and VEO3 clips (and only 2/1,698 MSVD real clips) — ruled out as a natural ComGenVid failure driver, though it remains a 100%-effective adversarial exploit addressed in our main report.
2. **Frame/transition pooling (max / min):** Even though 37.0% of missed VEO3 clips and 27.6% of missed Sora clips have at least half their frames below the 5th VATEX percentile, exact recalibration across all 33,976 VATEX clips proves STALL's original max / min rule outperforms every alternative because real MSVD varies more widely across 16 frames than VEO3 (max minus median log-likelihood 70.8 vs. 48.6–53.7):

| Spatial / Temporal Pooling (Exact 33,976-VATEX Recalibration) | Spatial AUC | Temporal AUC | Combined AUC (Sora / VEO3) | Miss @ 10% FPR (Arith / Geo) |
| :--- | :---: | :---: | :---: | :---: |
| **max / min (Official STALL)** | **0.8397** | **0.8202** | **0.8525** (0.840 / 0.865) | **45.2%** / 47.6% |
| 75th-percentile / min | 0.8265 | 0.8202 | 0.8457 (0.835 / 0.856) | 47.2% / 50.6% |
| mean / min | 0.8184 | 0.8202 | 0.8404 (0.830 / 0.851) | 47.6% / 51.3% |
| median / min | 0.8163 | 0.8202 | 0.8399 (0.830 / 0.850) | 47.9% / 53.1% |
| min / min | 0.7884 | 0.8202 | 0.8267 (0.817 / 0.836) | 52.8% / 56.8% |
| max / 2nd-min | 0.8397 | 0.8133 | 0.8456 (0.833 / 0.858) | 48.8% / 49.8% |
| max / mean | 0.8397 | 0.8009 | 0.8321 (0.822 / 0.843) | 54.6% / 53.9% |
| mean / mean | 0.8184 | 0.8009 | 0.8212 (0.813 / 0.830) | 57.4% / 57.7% |

3. **Video metadata and orientation:** All 1,700 VEO3 clips share identical 1280×720, 8.0s, 24fps encoding. On Sora (N = 1,700), miss rates at 0.090 do not differ by aspect ratio (landscape 25.1%, portrait 25.7%, square 29.3%; Kruskal–Wallis **H = 1.29, p = 0.524**).

### 4.3 Full-Spectrum Mimicry and Discarded Motion Clues That Still Catch Evaders

Contrary to intuition, top missed AI clips (≥ 0.240, n = 218) are *not* static scenes: within both Sora and VEO3, STALL scores correlate positively with motion speed (**ρ = +0.454 / +0.396**, p < 10⁻⁶⁴), scene variety (**ρ = +0.377 / +0.354**), and broad layout energy PC 1–64 (**ρ = +0.495 / +0.471**), while matching MSVD across all six PCA bands (Figure 3a):

| Video Group | Clips (N) | Spatial PC 1–64 / PC 769–1024 | Temporal PC 1–64 / PC 769–1023 | Raw Speed (med_step) | Path Smoothness (dir_coh) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MSVD Real (Standard)** | 1,698 | 0.833 / 1.408 | 0.640 / 1.440 | 3.82 | −0.276 |
| Caught Sora (< 0.090) | 1,262 | 0.512 / 3.011 | 0.424 / 2.483 | 2.54 | −0.221 |
| Caught VEO3 (< 0.090) | 1,351 | 0.517 / 3.396 | 0.421 / 2.423 | 1.99 | −0.193 |
| Type A: Motion-Masked AI | 305 | 0.585 / **2.404** | 0.593 / **1.356** | 3.11 | −0.235 |
| **Top Missed Sora (≥ 0.240)** | 124 | **0.876 / 1.233** | 0.760 / **1.240** | 3.74 | −0.272 |
| **Top Missed VEO3 (≥ 0.240)** | 94 | **0.922 / 1.340** | 0.777 / **1.192** | 3.35 | −0.229 |
| **Type C1: Strong Dual Pass** | 157 | **0.930 / 1.083** | 0.740 / **1.322** | 3.73 | −0.245 |

**Crucial residual clues discarded by STALL (Figure 3b):** Because STALL L2-normalizes consecutive frame differences and examines only 2-frame jumps, it throws away four simple kinematic features that still separate already-missed AI clips from MSVD real video:
- On **missed VEO3 (≥ 0.090, n = 349):** **path smoothness** reaches **ROC AUC = 0.688** (p = 1.62 × 10⁻²⁸; **0.640** even on ≥ 0.240), **motion speed** reaches **0.674** (p = 1.26 × 10⁻²⁴; 0.587 on ≥ 0.240), and **scene variety** reaches **0.644** (p = 2.39 × 10⁻¹⁷).
- On **missed Sora (≥ 0.090, n = 438):** **pacing regularity** (step variation CV = 0.216 vs. MSVD 0.252) reaches **ROC AUC = 0.599** (p = 1.63 × 10⁻¹⁰), rising to **0.615** (p = 1.89 × 10⁻⁵) on top missed Sora clips (≥ 0.240).

![Figure 3: Six-band mimicry of top missed AI clips and discarded motion clues that still catch them](reports/figures/branch2_fig3_spectral_and_kinematic_signatures.png)
*Figure 3: (a) Top missed Sora and VEO3 clips (≥ 0.240) replicate MSVD real video across all six PCA bands; (b) Four unnormalized motion clues discarded by STALL still achieve ROC AUC 0.60–0.69 on AI clips STALL completely missed.*

## 5. White-Box Proof: Spectral Tail Fragility and Window Instability

### 5.1 Sampling Window Instability (1-Second vs. 2-Second Halves)

Recalibrating STALL on the first and second 1-second halves ([0:8] and [8:16]) of the exact same 3,400 frontier clips and evaluating at the **1-second real-only 10% FPR threshold (`tau10_1s = 0.0331`, vs. 2s `tau10_2s = 0.0380`)** shows substantial sampling instability: on Pooled Frontier AI, 1s half-window miss rates are **50.7% / 50.6%**, picking the best of two 1s halves lifts FNR@10% to **58.6%** (flipping **24.8%** of 2s-caught clips), and the two 1s halves disagree on **15.9%** of clips.

### 5.2 Spectral Duality (3.13% vs. 498.8×) and White-Box Fake-Only Embedding Bound vs. Symmetric Detector Damping

Decomposing ridge-subtracted eigenvalues $\lambda_k^{\text{raw}} = \max(1 / \|W_{:,k}\|_2^2 - 10^{-5},\, 0)$ in `float64` directly from VATEX's whitening matrices (keeping $1/(\lambda_k^{\text{raw}} + 10^{-5})$ as the effective whitening weight, Figure 4a) proves extreme spectral skew: in $W_{\text{spat}}$, the 64 broadest directions (PC 1–64) hold **41.51%** of raw DINOv3 variance (1.0× weight), whereas the 256 quietest directions (PC 769–1024) hold just **3.13%** (`3.127%`) of variance yet receive **498.8×** relative weight amplification (in $W_{\text{temp}}$, PC 769–1023 holds **6.45%** after subtracting the $10^{-5}$ ridge at **17.5×** boost).

To quantify a **theoretical white-box embedding-space upper bound** (note: this asymmetric intervention projects *only* fake embeddings and is not verified for uint8 RGB + H.264 pixel-space realizability), damping tail directions toward the VATEX mean via $x' = x - (1 - \alpha)(x - \mu_{\text{spat}}) V_{\text{tail}} V_{\text{tail}}^\top$ across all **3,400 Sora and VEO3 clips** collapses separation sharply (Figure 4b); by contrast, **symmetric detector-side ridge damping** applied identically to real and fake clips (`ShrinkPct/ShrinkLog 2e−2, 1e−3` in the main report) reduces ComGenVid ROC AUC by only **−0.0188** (`0.8525 → 0.8337`):

| Tail Subspace Softened | Scale α | Relative L2 Shift | Raw Cosine Match | AI Miss @ 0.090 / @ 0.164 | ROC AUC vs. MSVD (Total · S / T) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Original (No Change) | 1.00 | 0.00% | 1.0000 | 23.1% / 12.1% | 0.8525 (0.840 / 0.820) |
| PC 897–1024 (128 dims) | 0.50 | 8.64% | **0.9961** | **50.9%** / 30.8% | **0.7158** (0.777 / 0.636) |
| **PC 769–1024 (256 dims)** | **0.50** | 14.28% | **0.9896** | **77.4% / 57.3%** | **0.5545** (0.693 / **0.441**) |
| **PC 769–1024 (256 dims)** | 0.00 | 28.56% | 0.9566 | **95.8% / 82.4%** | **0.4006** (0.600 / 0.268) |
| PC 513–1024 (512 dims) | 0.50 | 24.63% | 0.9711 | **98.2%** / 90.9% | **0.2752** (0.433 / 0.195) |
| PC 513–1024 (512 dims) | 0.25 | 36.94% | 0.9288 | **100.0%** / 100.0% | **0.0664** (0.204 / 0.023) |

Notably, even though this intervention touches *only* the spatial tail subspace, **Temporal ROC AUC collapses faster than Spatial ROC AUC** (**0.820 → 0.441** at cosine 0.990) because damping PC 769–1024 strips high-frequency frame-to-frame jitter from $x_{t+1} - x_t$, pulling normalized transitions straight into VATEX's real center.

![Figure 4: STALL's 498.8x tail weight imbalance and white-box stress test on 3,400 AI clips](reports/figures/branch2_fig4_spectral_duality_and_perturbation.png)
*Figure 4: (a) Share of normal VATEX real-video variation versus relative weight boost across six PCA bands; (b) Theoretical white-box embedding-space upper bound (asymmetric fake-only projection; pixel-space realizability untested) showing that halving only PC 769–1024 (99.0% feature match) lifts frontier AI misses to 77.4% and drops ROC AUC to 0.55.*

## 6. Conclusion and Unified Bridge to Branch 1

Branch 2 establishes that STALL misses **45%–64%** of AI videos at realistic 5%–10% real false-alarm budgets across 12 generators, cannot be patched via stricter AND-style score combining or alternative frame pooling, and collapses in theoretical white-box embedding-space tail-damping bounds (pending pixel-space H.264/blur verification). Connecting Branch 1 and Branch 2 reveals **one unified cause**: STALL concentrates its entire decision in a 498.8×-amplified 3.13% VATEX tail while discarding unnormalized motion physics.

| Failure Branch | Core Quantitative Outcome | Shared White-Box Mechanism | Design Lesson Verified in Main Report |
| :--- | :--- | :--- | :--- |
| **Branch 1 (Real → AI)** (453 audited real clips) | Endoscopy **100.0%**, Water Reflections **84.4%**, Underwater **47.7%** false alarms (pooled AUC **0.532**, CR1 F = 72.86, p < 10⁻¹⁶) | Non-VATEX optics invert mid-spectrum bands (PC 129–512 AUC 0.256–0.382) alongside tail-magnitude inflation (PC 769–1024 = 2.39–2.92, ρ = −0.974, AUC 0.504); every single PCA band stays ≤ 0.504 AUC | Pure eigenvalue shrinkage (ShrinkLog) fails because optical shift spans all bands; requires non-unimodal semantic-conditioned local density modeling (e.g., MoG over coarse PCs 1–64) plus matched optical AI and interior-cropped controls |
| **Branch 2 (AI → Real)** (27,773 AI clips, 12 models) | At 10% FPR: **48.9%** Sora, **41.6%** VEO3, **47.8%** VideoFeedback missed (**62.4%** frontier missed at 5%); **47.6%** missed VEO3 is Type A | 0.5(S+T) enables motion masking (AND hits Pareto Trap); fake-only halving of PC 769–1024 (99.0% match; embedding-space upper bound) lifts misses to **77.4%**; L2 scaling erases motion clues (0.60–0.69 AUC) | A **continuous frozen-frame guard (`STALL_FrozenPatch_Only`)** closes frozen/δ-drift exploits with zero clean loss; adding a **two-sided 4D real-only kinematic density (STALL+K, β = 0.15)** aids VEO3 (`0.865 → 0.880`), pooled optical (`0.532 → 0.610`), and 2 VF models (Pika, Text2Video-Zero) while significantly regressing on standalone Sora (`0.840 → 0.832, p = 0.012`) and 8 of 10 blind VideoFeedback generators (pooled `0.8470 → 0.8268`) |

## 7. References and Companion Reports

- **Main Unified Report:** [STALL_Findings_Report.pdf](STALL_Findings_Report.pdf) (Unifying Branch 1, Branch 2, and the STALL+K Comparative Benchmark & Proof).
- **Branch 1 Companion Appendix:** [B1_Report.pdf](B1_Report.pdf) (Real → AI Optical False Alarms on 453 Visually Audited Real Clips).
- **Original STALL Paper:** Ben-Hayun et al., *"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026 (arXiv:2603.15026).
