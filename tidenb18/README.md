# TideNB18 (DINOv3 L18)

Standalone NumPy-only **DINOv3 ViT-L/16 layer-18 (`L18`)** variant of **TideNB**, combining `HardNB_0.99` normal-bundle energy with 120 frozen Wan2.1 VAE temporal-vs-framewise shift directions.

- **Single backbone:** `facebook/dinov3-vitl16-pretrain-lvd1689m` layer-18 CLS (`dim=1024`).
- **Score direction:** **higher = stronger AI-generated video evidence**.
- **Dependencies:** `numpy` only. Zero fake labels. No VAE needed at inference.
- **Two modes bundled in `tide_nb18_params.npz`:**
  1. **Full mode (`score_batch` / `score_clip`, `[N, T, 1024]`):** Spatial + temporal, fitted on **500 genuine GenBuster 16-frame clips** (`8,000` frames; bands `k_s=627`, `k_t=220`). *Do not evaluate on GenBuster dev reals.*
  2. **K400 spatial-only mode (`score_pooled`, `[N, 1024]`):** Disjoint from all evaluation benchmarks, fitted on **877 genuine Kinetics-400 clips** (excluding the 120 Wan2.1 intervention IDs; band `k_s=464`).

## Install & Test

```bash
python -m pip install numpy
python tidenb18/test_tide_nb18.py
```

## Python Usage

```python
import sys
sys.path.insert(0, "tidenb18")
from tide_nb18 import TideNB18

model = TideNB18()  # loads tidenb18/tide_nb18_params.npz

# Full spatial + temporal mode: per-frame embeddings [N, T, 1024]
res = model.score_batch(embs_3d)
scores = res["TideNB18"]
valid = res["is_valid"]

# Single clip: [T, 1024] -> scalar float
score_one = model.score_clip(clip_2d)

# K400 spatial-only mode: pooled embeddings [N, 1024]
res_p = model.score_pooled(embs_2d)
scores_p = res_p["TideNB18_spat"]
```

## CLI Usage

```bash
# Auto-detects frames [N, T, 1024] vs pooled [N, 1024]
python tidenb18/tide_nb18.py --input /path/to/features.npz --key native__d3_l18 --out-npy scores.npy
```

## Benchmark: TideNB18 vs. TIDE-Core (AUROC)

### 1. K400 Spatial-Only `TideNB18` (1 encoder) vs. `TIDE-Core` (3 encoders)

| Dataset | View | `n` | TideNB18 (spat) | TIDE-Core | Delta (`pp`) |
|---|---|---:|---:|---:|---:|
| ViF-Bench | native | 735 | **0.6437** | 0.6416 | `+0.21` |
| ViF-Bench | CRF 23 | 735 | **0.6619** | 0.6544 | `+0.75` |
| FakeParts (unique) | native | 1,150 | 0.8534 | **0.9464** | `-9.30` |
| FakeParts (unique) | CRF 23 | 1,150 | 0.7875 | **0.8685** | `-8.10` |
| Dev 6-Tier Macro | native | — | **0.7784** | 0.7727 | `+0.57` |
| Dev 6-Tier Macro | CRF 23 | — | 0.7878 | **0.8232** | `-3.54` |
| GenBuster ID | native | 700 | 0.9406 | **0.9908** | `-5.03` |
| GenBuster ID | CRF 23 | 700 | 0.8775 | **0.9506** | `-7.30` |
| GenBuster OOD | native | 900 | **0.9411** | 0.9270 | `+1.41` |
| GenBuster OOD | CRF 23 | 900 | **0.9363** | 0.9203 | `+1.60` |
| GenBuster Wild | native | 650 | 0.8225 | **0.8586** | `-3.62` |
| GenBuster Wild | CRF 23 | 650 | 0.7993 | **0.8419** | `-4.25` |
| RealOrFake | native | 300 | 0.6600 | **0.7184** | `-5.84` |
| RealOrFake | CRF 23 | 300 | 0.6274 | **0.6933** | `-6.59` |
| HD Veo | native | 300 | 0.7084 | **0.7636** | `-5.53` |
| HD Veo | CRF 23 | 300 | **0.7293** | 0.7217 | `+0.76` |
| DeepAction | native | 400 | **0.5979** | 0.3774 | `+22.05` |
| DeepAction | CRF 23 | 400 | 0.7566 | **0.8115** | `-5.49` |
| Fresh GB ID | native | 400 | 0.9389 | **0.9805** | `-4.16` |
| Fresh GB ID | CRF 23 | 400 | 0.8852 | **0.9498** | `-6.46` |
| Fresh GB OOD | native | 400 | **0.9321** | 0.9251 | `+0.70` |
| Fresh GB OOD | CRF 23 | 400 | **0.9270** | 0.9235 | `+0.35` |
| GenVidBench Pair1 | native | 240 | 0.9374 | **0.9904** | `-5.30` |
| GenVidBench Pair1 | CRF 23 | 240 | 0.9013 | **0.9592** | `-5.79` |

### 2. Full `TideNB18` (Spatial + Temporal, GenBuster-real ref) vs. `TIDE-Core`

| Dataset | View | `n` | TideNB18 (full) | TIDE-Core | Delta (`pp`) |
|---|---|---:|---:|---:|---:|
| RealOrFake | native | 300 | **0.8129** | 0.7184 | `+9.45` |
| RealOrFake | CRF 23 | 300 | **0.7459** | 0.6933 | `+5.26` |
| HD Veo | native | 300 | 0.5535 | **0.7636** | `-21.01` |
| HD Veo | CRF 23 | 300 | 0.6538 | **0.7217** | `-6.79` |
| DeepAction | native | 400 | 0.1689 | **0.3774** | `-20.85` |
| DeepAction | CRF 23 | 400 | 0.6126 | **0.8115** | `-19.89` |
| Fresh GB ID | native | 400 | 0.9417 | **0.9805** | `-3.87` |
| Fresh GB ID | CRF 23 | 400 | 0.8561 | **0.9498** | `-9.38` |
| Fresh GB OOD | native | 400 | 0.9044 | **0.9251** | `-2.07` |
| Fresh GB OOD | CRF 23 | 400 | 0.8892 | **0.9235** | `-3.43` |

## Caveats
- **Full mode** fits temporal/spatial whitening on 500 GenBuster genuine clips (much smaller than VATEX) and shows weakness on **native DeepAction** (`0.1689`) and **HD Veo native** (`0.5535`).
- **K400 spatial-only mode** is cleaner and more stable across benchmarks (matches or beats 3-encoder TIDE-Core on ViF-Bench, Dev native macro, and GB/Fresh-GB OOD using just 1 encoder), while **TIDE-Core** still leads clearly on FakeParts (`+8.1` to `+9.3 pp`), GenVidBench (`+5.3` to `+5.8 pp`), and CRF 23 dev macro (`+3.5 pp`).
- Setting `alpha=0.0` recovers `HardNB18` (`HardNB_0.99` on L18) identically.

## Artifact Checksum
- `tide_nb18_params.npz`: SHA-256 `69da4fe34e1df75f804449365c47a2f503ca04fd67088afa6b401b100235bb35`
- See `tide_nb18_params_meta.json` for band indices, direction norms, and source provenance.
