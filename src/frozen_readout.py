"""Frozen spatial projection plus optional, clip-local STALL energy terms."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from frozen_direction import PARAMS, video_window

D = 1024
TERMS = ("STALL", "Spatial", "Temporal", "Minor", "Energy", "Shape", "Relative",
         "Radius", "FrameTail", "TimeTail", "Bias")
FORMAT = "fd-readout-v1"
LOG2PI = np.log(2 * np.pi)


def design(x, spatial_pct, temporal_pct, t_ll, s_tail, t_tail):
    """One design row per clip. x is the mean in VATEX-whitened spatial coordinates."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != D:
        raise ValueError("Expected whitened spatial means [N,1024]")

    def log_energy(a):
        return np.log(np.maximum(a, 1e-12))

    def band(lo, hi):
        b = x[:, lo:hi]
        return log_energy(np.einsum("ij,ij->i", b, b) / b.shape[1])

    # The 120-axis spatial band excludes the nearly null end of VATEX's spectrum.
    minor = -band(900, 1020)
    temporal = -log_energy(-np.asarray(t_tail) / 128)
    full = log_energy((-2 * np.asarray(t_ll) - 1023 * LOG2PI) / 1023)
    valid = np.isfinite(t_ll) & np.isfinite(t_tail)
    # There is no temporal observation when every frame is identical.
    temporal = np.where(valid, temporal, minor)
    rel = minor + band(128, 900)
    relative = (rel + np.where(valid, temporal + full, rel)) / 2
    stall = (np.asarray(spatial_pct) + np.asarray(temporal_pct)) / 2
    columns = (stall, spatial_pct, temporal_pct, minor, (minor + temporal) / 2,
               minor + band(0, 128), relative, -band(0, D), -log_energy(-np.asarray(s_tail) / 64),
               temporal, np.ones(len(x)))
    features = np.column_stack((x, *columns))
    if features.shape[1] != D + len(TERMS) or not np.isfinite(features).all():
        raise ValueError("Invalid score features")
    return features


class WindowFeatures:
    """Use exactly the STALL frame indexing supplied by the caller. No pool normalization."""

    def __init__(self, params=PARAMS):
        self.sha = hashlib.sha256(Path(params).read_bytes()).hexdigest()
        with np.load(params, allow_pickle=False) as p:
            self.mu_s, self.ws = p["mu_spat"].astype("f"), p["W_spat"].astype("f")
            self.mu_t, self.wt = p["mu_temp"].astype("f"), p["W_temp"].astype("f")
            self.s, self.t = np.sort(p["calib_ll_spat"].max(1)), np.sort(p["calib_ll_temp"].min(1))

    def transform(self, frames):
        e = np.asarray(frames, dtype=np.float32)
        if e.ndim != 3 or e.shape[1] not in (8, 16) or e.shape[2] != D or not np.isfinite(e).all():
            raise ValueError("Expected finite raw DINOv3 CLS windows [N,8 or 16,1024]")
        u = (e - self.mu_s) @ self.ws
        d = np.diff(e, axis=1)
        norm = np.linalg.norm(d, axis=2)
        v = (d / np.where(norm == 0, 1., norm)[:, :, None] - self.mu_t) @ self.wt
        s2, t2 = u.astype(float)**2, v.astype(float)**2
        t_ll = -.5 * (1023 * LOG2PI + np.where(norm > 0, t2.sum(2), -np.inf).max(1))
        s_ll = -.5 * (D * LOG2PI + s2.sum(2).min(1))
        s_tail = -s2[:, :, -64:].sum(2).min(1)
        t_tail = -np.where(norm > 0, t2[:, :, -128:].sum(2), -np.inf).max(1)
        return design(u.mean(1), np.searchsorted(self.s, s_ll, "right") / len(self.s),
                      np.searchsorted(self.t, t_ll, "right") / len(self.t), t_ll, s_tail, t_tail)


@dataclass
class FrozenReadout:
    weights: np.ndarray
    metadata: dict
    thresholds: dict

    def score_embeddings(self, frames, extractor=None):
        extractor = extractor or WindowFeatures()
        if extractor.sha != self.metadata["params_sha256"]:
            raise ValueError("Wrong VATEX statistics")
        single = np.ndim(frames) == 2
        x = extractor.transform(np.asarray(frames)[None] if single else frames)
        scores = x @ self.weights
        return float(scores[0]) if single else scores

    def save(self, path):
        np.savez(path, weights=self.weights, terms=np.array(TERMS), version=FORMAT,
                 metadata=json.dumps(self.metadata, sort_keys=True),
                 thresholds=json.dumps(self.thresholds, sort_keys=True))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if str(z["version"]) != FORMAT or tuple(z["terms"]) != TERMS:
                raise ValueError("Incompatible readout feature definitions")
            model = cls(z["weights"], json.loads(str(z["metadata"])), json.loads(str(z["thresholds"])))
        if (model.weights.shape != (D + len(TERMS),) or not np.isfinite(model.weights).all()
                or not model.metadata.get("higher_is_real") or not model.metadata.get("params_sha256")
                or set(model.thresholds) != {"8", "16"}
                or not np.isfinite(list(model.thresholds.values())).all()):
            raise ValueError("Invalid readout")
        return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--embeddings", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--duration", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--params", type=Path, default=PARAMS)
    args = parser.parse_args()
    model = FrozenReadout.load(args.model)
    if args.video:
        e = video_window(args.video, args.duration, args.params, args.device)
    elif args.embeddings.suffix == ".npz":
        with np.load(args.embeddings, allow_pickle=False) as data:
            e = data["embeddings" if "embeddings" in data else "X"]
    else:
        e = np.load(args.embeddings, allow_pickle=False, mmap_mode="r")
    if e.ndim == 3:
        e = e[args.row]
    score = model.score_embeddings(e, WindowFeatures(args.params))
    threshold = model.thresholds[str(len(e))]
    print(json.dumps(dict(method=model.metadata["method"], frames=len(e), realness=score,
                          threshold=threshold, predicted_ai=score < threshold)))


if __name__ == "__main__":
    main()
