"""Fit on unlabeled STALL features once, then score independent DINOv3 windows."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

PARAMS = Path(__file__).resolve().parents[1] / "precomputed/stall_params_vatex_dino_v3.npz"
BACKBONE = "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"


def tails(s, q):
    order = np.argsort(s, kind="stable")
    k = int(q * len(s))
    if k < 1 or k * 2 > len(s):
        raise ValueError("Need two nonempty, disjoint tails")
    return order[-k:], order[:k]


def direction(z, s, q=0.2, rounds=0, rng=None, crossfit=True, trace=None):
    """Each round scores the other fold. The final direction always uses both."""
    if not 0 < q <= 0.5 or rounds < 0:
        raise ValueError("Expected 0 < q <= 0.5 and nonnegative rounds")
    if rounds and crossfit:
        rng = np.random.RandomState(42) if rng is None else rng
        fold = rng.permutation(len(z)) % 2
        splits = [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in (0, 1)]
    else:
        ids = np.arange(len(z))
        splits = [(ids, ids)]
    for r in range(rounds + 1):
        hi, lo = tails(s, q)
        w = z[hi].mean(0) - z[lo].mean(0)
        if trace is not None:
            trace.append((hi, lo, w))
        if r == rounds:
            return w
        proj = np.empty(len(z), dtype=np.float64)
        for tr, te in splits:
            pos, neg = tails(s[tr], q)
            v = z[tr[pos]].mean(0) - z[tr[neg]].mean(0)
            p = z[te] @ v
            proj[te] = (p - p.mean()) / (p.std() + 1e-12)
        s = rankdata(proj) / len(z)


@dataclass
class FrozenDirection:
    mu: np.ndarray
    sd: np.ndarray
    w: np.ndarray
    metadata: dict
    thresholds: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, features, stall_scores, *, q=0.2, rounds=0, seed=42, params=PARAMS):
        """features: [N,D] whitened spatial means. No target data or labels."""
        x, s = np.asarray(features, np.float64), np.asarray(stall_scores, np.float64)
        if x.ndim != 2 or s.shape != (len(x),) or not np.isfinite(s).all() or not np.isfinite(x).all():
            raise ValueError("Expected finite [N,D] features and [N] STALL scores")
        if not len(s) or np.ptp(s) == 0:
            raise ValueError("The reference ranking is empty or constant")
        mu, sd = x.mean(0), x.std(0) + 1e-6
        w = direction((x - mu) / sd, s, q, rounds, np.random.RandomState(seed))
        if not np.linalg.norm(w):
            raise ValueError("No direction between the two tails")
        return cls(mu, sd, w, {
            "q": q, "rounds": rounds, "seed": seed, "n": len(x), "higher_is_real": True,
            "params_sha256": hashlib.sha256(Path(params).read_bytes()).hexdigest(),
            "backbone": BACKBONE, "fps": 8,
        })

    def score(self, features):
        x = np.asarray(features, np.float64)
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.w) or not np.isfinite(x).all():
            raise ValueError("Expected a finite whitened mean or batch of means")
        return ((x - self.mu) / self.sd) @ self.w

    def score_embeddings(self, frames, params=PARAMS):
        """Score raw [T,D] or [B,T,D] CLS windows without any test-batch statistics."""
        e = np.asarray(frames, np.float32)
        if e.ndim not in (2, 3) or e.shape[-2] not in (8, 16):
            raise ValueError("Expected an 8- or 16-frame DINOv3 window")
        if hashlib.sha256(Path(params).read_bytes()).hexdigest() != self.metadata["params_sha256"]:
            raise ValueError("VATEX parameters differ from those used at fit time")
        with np.load(params, allow_pickle=False) as p:
            u = (e - p["mu_spat"].astype(np.float32)) @ p["W_spat"].astype(np.float32)
        return self.score(u.mean(axis=-2))

    def calibrate(self, real_features, frames, fpr=0.05):
        if frames not in (8, 16) or not 0 < fpr < 1:
            raise ValueError("Invalid duration or FPR")
        s = self.score(real_features)
        if s.ndim != 1 or not len(s):
            raise ValueError("Expected held-out real calibration rows")
        self.thresholds[str(frames)] = float(np.quantile(s, fpr))
        self.metadata[f"calibration_{frames}"] = {"n": len(s), "target_fpr": fpr}

    def save(self, path):
        np.savez(path, mu=self.mu, sd=self.sd, w=self.w,
                 metadata=json.dumps(self.metadata, sort_keys=True),
                 thresholds=json.dumps(self.thresholds, sort_keys=True))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            model = cls(d["mu"], d["sd"], d["w"], json.loads(str(d["metadata"])),
                        json.loads(str(d["thresholds"])))
        if (model.mu.shape != model.sd.shape or model.w.shape != model.mu.shape
                or model.w.ndim != 1 or (model.sd <= 0).any()
                or not np.isfinite([model.mu, model.sd, model.w]).all()):
            raise ValueError("Invalid direction artifact")
        return model


def video_window(path, duration, params, device):
    # Optional dependency: cached embeddings never require the DINOv3 checkpoint.
    from stall import STALL, load_video_frames
    from video_index import compute_windows, downsample_frames, get_video_metadata

    m = get_video_metadata(path)
    if not m or not m["num_frames"] or m["fps"] < 8:
        raise ValueError("Cannot read video at 8 FPS")
    frames = downsample_frames(m["num_frames"], m["fps"])
    indices = compute_windows(frames)[f"{duration}_sec_idxs"]
    if not indices:
        raise ValueError("Video too short for the requested window")
    images = load_video_frames(path, indices)
    if len(images) != len(indices):
        raise ValueError("Failed to decode all requested frames")
    with np.load(params, allow_pickle=False) as p:
        return STALL(device, p).frames_to_embeddings([images])[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--embeddings", type=Path, help=".npy or .npz with raw CLS embeddings")
    source.add_argument("--video", type=Path)
    p.add_argument("--row", type=int, default=0)
    p.add_argument("--duration", type=int, default=2, choices=(1, 2))
    p.add_argument("--device", default="cpu")
    p.add_argument("--params", type=Path, default=PARAMS)
    args = p.parse_args()
    model = FrozenDirection.load(args.model)
    if args.video:
        e = video_window(args.video, args.duration, args.params, args.device)
    else:
        if args.embeddings.suffix == ".npz":
            with np.load(args.embeddings, allow_pickle=False) as data:
                e = data["embeddings" if "embeddings" in data else "X"]
        else:
            e = np.load(args.embeddings, mmap_mode="r", allow_pickle=False)
        if e.ndim == 3:
            e = e[args.row]
    score = float(model.score_embeddings(e, args.params))
    tau = model.thresholds.get(str(len(e)))
    print(json.dumps({"frames": len(e), "realness": score, "threshold": tau,
                      "predicted_ai": None if tau is None else score < tau}))


if __name__ == "__main__":
    main()
