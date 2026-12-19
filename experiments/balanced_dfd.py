"""Rebuild the Balanced DFD readout from trusted full-protocol caches."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import full_protocol_eval as protocol
from frozen_direction import PARAMS, direction
from frozen_readout import TERMS, FrozenReadout


def load_pool(cache):
    tables, means = [], []
    params = protocol.Params(PARAMS)
    for name in protocol.DATASETS:
        table = pd.read_pickle(cache / f"fullproto_{name}.pkl")
        x = np.load(cache / f"fullproto_{name}.npy", mmap_mode="r")
        if len(table) != len(x):
            raise ValueError(f"Misaligned cache for {name}")
        idx = protocol.view(table, 42)
        m = table.iloc[idx].copy()
        m["bench"] = protocol.SHORT[name]
        m["uid"] = m.bench + "/" + m.source_model + "/" + m.filename
        m["stall"] = (protocol.pct(m.S_all, params.cal_s) +
                      protocol.pct(m.T_all, params.cal_t)) / 2
        tables.append(m)
        means.append(x[idx])
    return pd.concat(tables, ignore_index=True), np.concatenate(means)


def reference_split(m, x):
    two = m[m.w == 16].copy()
    if not two.uid.is_unique:
        raise ValueError("Repeated reference window ID")
    two["feature_hash"] = [hashlib.sha256(row).hexdigest() for row in x[two.index]]
    unique = two.drop_duplicates("feature_hash")
    chosen = set()
    for _, group in unique[unique.subset == "real"].groupby("source_model"):
        ids = sorted(group.uid, key=lambda uid: hashlib.sha256(uid.encode()).digest())
        chosen.update(ids[:len(ids) // 5])
    # Only 16-frame windows fit the direction. Reuse held-out IDs at both lengths.
    fit = m.index.isin(unique.index) & ~m.uid.isin(chosen)
    cal = m.uid.isin(chosen)
    if not (m.subset[cal] == "real").all():
        raise ValueError("Non-real calibration window")
    two["split"] = np.where(fit[two.index], "fit",
                            np.where(cal[two.index], "calibration", "duplicate"))
    manifest = two[["uid", "feature_hash", "split"]].to_csv(index=False, lineterminator="\r\n")
    return fit, cal, hashlib.sha256(manifest.encode()).hexdigest()


def balanced_weights(x, scores, groups):
    x = np.asarray(x, dtype=float)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = (x - mu) / sd
    axes = [direction(z[groups == g], scores[groups == g], q=0.2, rounds=0)
            for g in np.unique(groups)]
    # Fold global standardization into the projection and constant bias.
    v = np.mean(axes, axis=0) / sd
    return np.r_[v, np.zeros(len(TERMS) - 1), -mu @ v]


def rebuild(cache):
    m, x = load_pool(cache)
    fit, cal, split_hash = reference_split(m, x)
    weights = balanced_weights(x[fit], m.stall[fit].to_numpy(), m.bench[fit].to_numpy())
    thresholds, counts = {}, {}
    for w in (8, 16):
        windows = x[cal & (m.w == w)]
        scores = windows.astype(float) @ weights[:x.shape[1]] + weights[-1]
        thresholds[str(w)] = float(np.quantile(scores, .05))
        counts[str(w)] = len(windows)
    info = dict(method="Balanced", role="mixed", mixed_fit=True, fit=int(fit.sum()),
                calibration=counts, higher_is_real=True, fps=8, target_fpr=.05,
                params_sha256=hashlib.sha256(PARAMS.read_bytes()).hexdigest(),
                split_sha256=split_hash, drift_pairs=0)
    return FrozenReadout(weights, info, thresholds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=protocol.CACHE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = rebuild(args.cache)
    with args.out.open("xb") as output:
        model.save(output)
