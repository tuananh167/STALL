# TideNB-K

TideNB-K is TideNB (`../tidenb`) changed so that it takes one idea from each of the two methods it builds on, HardNB and TIDE-L24, while keeping STALL's VATEX whitening. It is training-free: no parameter is learned from generated videos, and it adds no constant to TideNB.

## What changes from TideNB

TideNB adds 120 TIDE directions to HardNB's spatial branch and cuts them to HardNB's minor-axis band. TideNB-K changes two things.

1. From HardNB, which scores both branches with the same formula: the temporal branch also mixes in the bank energy.
2. From TIDE-L24, which measures TIDE directions over the whole embedding space: the bank keeps all 1024 (spatial) or 1023 (temporal) whitened axes. After VATEX whitening, about 78% (spatial) and 89% (temporal) of the energy of a TIDE difference lies outside HardNB's band, and TideNB drops it.

The rest is TideNB's frozen setting: DINOv3 ViT-L/16 layer-24 CLS embeddings, VATEX whitening, the bands 901–1020 and 948–1020 (zero-based), the 120 TIDE differences, the mixing weight 0.5 and eps = 1e-8. The spatial bank is the matrix `D_temporal_full` that `tidenb/tide_nb_params.npz` already ships. The temporal bank is built from the same differences in `tidenb/decoder_deltas_l24.npz`. The scorer checks the SHA-256 of both files when it loads them.

## Method

For one clip with frame embeddings x_1, ..., x_T and the 120 TIDE differences delta_i (Wan2.1 VAE joint minus framewise reconstruction of real Kinetics-400 clips):

    spatial   ybar = mean_t (x_t - mu_spat) W_spat
              H    = mean over band 901..1020 of ybar_k^2
              T    = mean_i (ybar . d_i)^2,     d_i = unit(delta_i W_spat), 1024 axes
    temporal  z_t  = (unit(x_{t+1} - x_t) - mu_temp) W_temp
              H_t  = mean over band 948..1020 of z_{t,k}^2
              T_t  = mean_i (z_t . e_i)^2,      e_i = unit(delta_i W_temp), 1023 axes
    score     S = 0.5 log(0.5 H + 0.5 T + eps) + 0.5 log max_t (0.5 H_t + 0.5 T_t)

Steps with ||x_{t+1} - x_t|| <= 1e-6 are skipped, and a clip without a valid step gets 0 for the temporal term, as in HardNB and TideNB. Higher scores mean stronger evidence that the video is generated.

The mixing weight stays at TideNB's default of 0.5. The `alpha` argument exists for the sensitivity sweep and for the check that alpha = 0 gives HardNB exactly. Choosing alpha by AUROC on the evaluation sets would use their labels.

## Run

From the repository root, with NumPy installed:

    python tidenb_k/test_tide_nb_k.py

The test uses synthetic embeddings. It checks the banks, the trace-1 operators, that the same pass reproduces the frozen TideNB and HardNB scorers, that alpha = 0 gives the original HardNB code (`stall_pnb_research/src/simple_nb.py`), a step-by-step closed form, frozen clips and invalid inputs.

In Python:

    import sys
    import numpy as np
    sys.path.insert(0, "tidenb_k")
    from tide_nb_k import TideNBK

    detector = TideNBK()                      # reads tidenb/tide_nb_params.npz and decoder_deltas_l24.npz
    with np.load("features.npz", allow_pickle=False) as z:
        result = detector.score_batch(z["native__d3_l24"])   # [N, T, 1024]
    scores = result["TideNB-K"]
    valid = result["is_valid"]

`score_batch` also returns `HardNB` and `TideNB` from the same pass, the branch terms (`H`, `T`, `Q`, `spat_log`, `temp_log`) and `n_valid_steps`. `score_clip` scores one clip of shape [T, 1024]. From the command line:

    python tidenb_k/tide_nb_k.py --input features.npz --key native__d3_l24 --limit 10

## Results

Seven benchmarks of the HardNB paper, 35 generators: VideoFeedback, GenVideo and ComGenVID (the three STALL sets), and AEGIS, GenBuster-Bench++, GenBuster-200K and DeepAction. AUROC is computed per generator against the real videos of the same benchmark and averaged over generators. R@1% is the share of generated clips caught when 1% of real clips are flagged.

| Method | 3 STALL sets (23 gen.) | 4 other sets (12 gen.) | All 35 | R@1%, all 35 |
|---|---:|---:|---:|---:|
| STALL | 0.824 | 0.677 | 0.774 | 11.1 |
| HardNB | 0.886 | 0.734 | 0.834 | 26.5 |
| TideNB | 0.914 | 0.768 | 0.864 | 48.2 |
| TIDE-L24 | 0.879 | 0.702 | 0.818 | 36.0 |
| TideNB-K | 0.939 | 0.801 | 0.891 | 60.0 |

TideNB-K is 0.027 above TideNB (95% paired bootstrap interval 0.025 to 0.030) and better on all 35 generators. With 120 random unit directions in place of the TIDE bank the same formula gives 0.820 to 0.822, below HardNB. On 6,286 clips this package reproduces the report's TideNB-K scores to within 1.55e-8 (`reports/tidenb_process/scripts/s14_parity_k.py`).

Known limits:

- DeepAction's CogVideoX-5B (0.455) and Veo (0.492) stay below 0.5: their generated clips carry less minor-axis energy than the real clips.
- On AEGIS re-encoded at CRF 35, TideNB-K (0.632) is below the variant whose bank is cut to the band in both branches (0.638).
- The shift between real-video sources is slightly larger than TideNB's (0.0985 against 0.0947, mean |AUROC - 0.5| over 36 pairs).
- The four non-STALL sets were examined before (in the HardNB paper and in the failure analysis of the report), so they are not blind test sets.

The full process report, in Vietnamese, is `reports/tidenb_process/report/main.pdf`.
