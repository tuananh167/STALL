# TideNB

Joint SC203 Scientific Method research model integrating **HardNB** (Kiet Nguyen) and **TIDE** (Tran Ngoc Tuan Anh) using STALL's frozen genuine-video reference. The branch starts from the team's paper-hardnb commit, so the original HardNB implementation is available under stall_pnb_research/src/simple_nb.py.

## Method

Use DINOv3 ViT-L/16 layer-24 normalized CLS embeddings for each video frame. Let v be the spatial mean embedding whitened with the original VATEX parameters and restricted to HardNB's 120-dimensional spatial band. The frozen directions d_i come from 120 genuine Kinetics-400 videos reconstructed jointly and framewise with Wan2.1, with each difference projected into the same band and normalized.

- H = mean(v²), the HardNB spatial energy.
- T = mean((v · d_i)²), the temporal decoder intervention energy.
- Q = (H + T)/2, the equal-weight trace-normalized quadratic energy.

The final score averages log(Q + 1e-8) and HardNB's original temporal log-energy. Higher scores indicate stronger generated-video evidence. Setting the mixing weight to zero recovers HardNB. The original temporal branch uses 73 whitened minor components. The model uses genuine reference statistics and requires a single frozen DINOv3 encoder at inference.

## Run

From the STALL repository root, install NumPy into your Python environment and run the standalone test.

    python -m pip install numpy
    python tidenb/test_tide_nb.py

For saved DINOv3 features shaped (number of clips, number of frames, 1024):

    python tidenb/tide_nb.py --input /path/to/features.npz --key native__d3_l24 --limit 10

For use in experiments:

    import sys
    import numpy as np
    sys.path.insert(0, "tidenb")
    from tide_nb import TideNB

    detector = TideNB("tidenb/tide_nb_params.npz")
    with np.load("features.npz", allow_pickle=False) as z:
        result = detector.score_batch(z["native__d3_l24"], include_controls=False)
    scores = result["TideNB"]
    valid = result["is_valid"]

Use the same feature extraction and sampling protocol as HardNB for comparisons. For the existing evaluation, each clip had 16 sampled frames. The scorer also accepts a single clip via score_clip with at least two frames. Check the validity flag when computing metrics.

## Rebuild or extend

The bundled parameter file is the frozen Phase 20 model used for the results below. The compact intervention bank contains 120 raw layer-24 feature differences (joint minus framewise and framewise minus original), their source IDs, and the source-log checksum. This supports rebuilding the exact bank in altered whitening or PC coordinates and implementing additional controls. The reference data are derived from genuine Kinetics-400 inputs.

    python tidenb/tide_nb.py --build --params /tmp/tide_nb_rebuilt.npz

The builder checks the distributed bank and original VATEX parameter checksums. Rebuilt numerical arrays agree with the frozen model to within 1e-12 in float64. The Python builder additionally supports the original decoder-bank log input. For research variants, modify the band construction or pass a custom normalized bank to score_batch. Its alpha argument adjusts the mixing weight, with 0.5 as the frozen default. Keep your proposed variant and its evaluation results separately versioned.

## Frozen evaluation

The published scorer was evaluated on 3,526 unique videos across development and regression cohorts, with both native and symmetric CRF23 views. Macro AUROCs are equal-weight means of the six development tiers. All values are percentages.

| Model | Native | CRF23 |
|---|---:|---:|
| Original STALL | 62.05 | 62.07 |
| HardNB | 69.68 | 68.48 |
| TideNB | 73.54 | 71.33 |
| TIDE-Core (three encoders) | 77.27 | 82.32 |

TideNB improved all twelve native/CRF23 development tier comparisons against HardNB. It also improved HardNB on fresh GenBuster, AEGIS Hard and GenVidBench Pair1 regression cohorts. These were previously examined data, so further independent validation is needed for generalization claims. Bank rotations and the spatial reconstruction control are available in the scorer, and full-space direction weighting is included as an ablation.

See tide_nb_params_meta.json for the frozen artifact checksums and build provenance.
