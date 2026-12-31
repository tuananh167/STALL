# TideNB

TideNB is a training-free detector of AI-generated video. It starts from STALL and fixes two errors in how STALL measures a clip:

1. **Error 1 (fixed by HardNB).** STALL adds up the energy of all 1024 whitened axes with equal weight. Fake videos differ from real ones mostly on the last (minor) axes: the fake/real energy ratio is 2.12 in the band 901–1020 but only 1.40 over all axes. HardNB measures energy only in that band.
2. **Error 2 (fixed by TIDE-L24).** Along 120 TIDE directions, the ratio reaches 5.15, but STALL does not look along these directions. About 78% (spatial) and 89% (temporal) of their weight lies outside the band.

TideNB measures both energies, half and half, in both of STALL's branches, inside STALL's official VATEX whitening. No parameter is learned from generated videos, and the mixing weight alpha = 0.5 is fixed in advance.

This folder holds only the computation: building the TIDE banks and scoring clips. It needs NumPy and nothing else.

## Files

| File | What it is |
|---|---|
| `tidenb.py` | Builds the two banks and scores clips (`TideNB` class and a command-line tool). |
| `test_tidenb.py` | CPU test on synthetic embeddings. |
| `tide_nb_params.npz` | STALL's VATEX whitening (`mu_spat`, `W_spat`, `mu_temp`, `W_temp`) and HardNB's bands. Other arrays in the file are not used. |
| `decoder_deltas_l24.npz` | The 120 TIDE differences and the IDs of their Kinetics-400 clips. |

The scorer checks the SHA-256 of both `.npz` files when it loads them.

## How TideNB is built

**Input.** DINOv3 ViT-L/16, layer-24 normalized CLS embedding of every frame; 8 frames per second, 2-second windows (T = 16 frames).

**Banks, built once from real videos only.** Each of 120 real Kinetics-400 clips is reconstructed by the Wan2.1 VAE in two ways: the whole clip in one pass (joint) and each frame on its own (framewise). Both reconstructions go through DINOv3 layer 24. Their difference is the TIDE difference delta_i = x^J_i − x^F_i. The differences are passed through STALL's whitening and normalized to unit length, keeping every axis:

    d_i = unit(delta_i W_spat)   (1024 axes, spatial bank)
    e_i = unit(delta_i W_temp)   (1023 axes, temporal bank)

**Scoring one clip x_1, ..., x_T.**

    spatial   ybar = mean_t (x_t - mu_spat) W_spat
              H    = mean over band 901..1020 of ybar_k^2
              T    = mean_i (ybar . d_i)^2
    temporal  z_t  = (unit(x_{t+1} - x_t) - mu_temp) W_temp
              H_t  = mean over band 948..1020 of z_{t,k}^2
              T_t  = mean_i (z_t . e_i)^2
    score     S = 0.5 log(0.5 H + 0.5 T + eps) + 0.5 log max_t (0.5 H_t + 0.5 T_t),   eps = 1e-8

Steps with ||x_{t+1} − x_t|| ≤ 1e-6 are skipped; a clip without a valid step gets 0 for the temporal term. A higher score means the clip looks more generated. With alpha = 0 the same formula is HardNB, and `score_batch` returns that score too.

## Run

From the repository root:

    python tidenb_final/test_tidenb.py

In Python:

    import sys
    import numpy as np
    sys.path.insert(0, "tidenb_final")
    from tidenb import TideNB

    detector = TideNB()
    with np.load("features.npz", allow_pickle=False) as z:
        result = detector.score_batch(z["native__d3_l24"])   # [N, T, 1024]
    scores = result["TideNB"]
    valid = result["is_valid"]

From the command line:

    python tidenb_final/tidenb.py --input features.npz --key native__d3_l24 --limit 10

## Results

Seven benchmarks, 35 generators (VideoFeedback, GenVideo, ComGenVID, AEGIS, GenBuster-Bench++, GenBuster-200K, DeepAction). AUROC is computed per generator against the real videos of the same benchmark and averaged. R@1% is the share of fake clips caught when 1% of real clips are flagged.

| Method | 3 STALL sets (23 gen.) | 4 new sets (12 gen.) | All 35 | R@1%, all 35 |
|---|---:|---:|---:|---:|
| STALL | 0.824 | 0.677 | 0.774 | 11.1 |
| HardNB | 0.886 | 0.734 | 0.834 | 26.5 |
| TIDE-L24 | 0.879 | 0.702 | 0.818 | 36.0 |
| TideNB | 0.939 | 0.801 | 0.891 | 60.0 |

TideNB is 0.058 above HardNB (95% paired bootstrap interval 0.055 to 0.061) and better on all 35 generators; it is better than TIDE-L24 on 34. With 120 random unit directions in place of the TIDE bank, the same formula gives 0.820 to 0.822. DeepAction's CogVideoX-5B (0.455) and Veo (0.492) stay below 0.5.

This scorer gives exactly the same scores as the scorer named `TideNB-K` in `tidenb_k/tide_nb_k.py` on branch `tidenb-k`; the process report uses the name TideNB for that method.
