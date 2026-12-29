# TIDE-L24 (DINOv3 L24-Only)

Standalone NumPy-only scorer for the **DINOv3 L24-only** variant of TIDE-Core.

- **Backbone:** `facebook/dinov3-vitl16-pretrain-lvd1689m`, layer-24 normalized CLS embeddings (`dim=1024`).
- **Score direction:** **higher = stronger AI-generated video evidence**.
- **Reference:** 120 genuine Kinetics-400 Wan2.1 VAE temporal-vs-framewise shift directions, Ledoit-Wolf whitened on 701 genuine clips, standardized on 176 held-out genuine clips (zero fake labels, no VAE needed at inference).
- **Note:** Full **TIDE-Core** fuses 3 encoders (`DINOv3 L18 + CLIP L12 + SigLIP 2`). This package is strictly the single-backbone **DINOv3 L24** variant for existing L24 embedding caches.

## Install & Test

Only `numpy` is required:

```bash
python -m pip install numpy
python tide_l24/test_tide_l24.py
```

## Python Usage

```python
import sys
import numpy as np

sys.path.insert(0, "tide_l24")
from tide_l24 import TIDEL24

detector = TIDEL24()  # loads tide_l24/tide_l24_params.npz

# Per-frame embeddings: shape [N, T, 1024]
scores_from_frames = detector.score_frames(embs_3d)

# Already temporally pooled embeddings: shape [N, 1024]
scores_from_pooled = detector.score_pooled(embs_2d)

# Single unpooled clip: shape [T, 1024] -> scalar float
score_one = detector.score_clip(clip_2d)
```

> **Shape note:** `detector.score(x)` treats 2D `[N, 1024]` as `N` pooled clips. Use `score_clip(x)` for a single unpooled clip `[T, 1024]`.

## CLI Usage

```bash
python tide_l24/tide_l24.py \
  --input /path/to/features.npz \
  --key native__d3_l24 \
  --out-npy /tmp/tide_l24_scores.npy
```

Add `--limit 10` for a quick smoke test.

## Artifact Checksum

- `tide_l24_params.npz`: SHA-256 `e8f886a01747ccdd64d4417512e5956f3096da4013d889708910f89eb1acbb10`
- See `tide_l24_params_meta.json` for split counts and numerical constants.
