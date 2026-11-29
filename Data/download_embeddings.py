# pip install -U huggingface_hub numpy pandas
from pathlib import Path
import json
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

local_dir = Path(snapshot_download(
    repo_id="PeaceDestroyer167/darkact-rgb-dinov3-vitl16",
    repo_type="dataset",
    local_dir="./darkact_stall_bundle",
))

data = np.load(local_dir / "darkact_rgb_dinov3_vitl16_embs.npz", allow_pickle=False)
ids = data["ids"]                 # [N]
embs = data["embeddings"]         # [N, 16, 1024] float32
meta_df = pd.read_csv(local_dir / "darkact_rgb_scores_and_meta.csv")
calib = dict(np.load(local_dir / "stall_params_vatex_dino_v3.npz"))
summary = json.loads((local_dir / "darkact_summary.json").read_text())

print(f"Loaded {len(ids)} clips | embs: {embs.shape} {embs.dtype}")
print(f"Baseline % wrong: {summary['pct_got_wrong']:.2f}%")