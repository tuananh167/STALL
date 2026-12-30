"""Standalone unit and CLI smoke tests for TideNB18."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tide_nb18 import DEFAULT_PARAMS_PATH, TideNB18, sha256_file  # noqa: E402


def main() -> None:
    meta_path = HERE / "tide_nb18_params_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(DEFAULT_PARAMS_PATH)
    assert actual_sha == meta["params_sha256"], f"SHA mismatch: {actual_sha} != {meta['params_sha256']}"

    model = TideNB18(DEFAULT_PARAMS_PATH)
    rng = np.random.default_rng(7)
    X_frames = rng.standard_normal((6, 16, 1024)).astype(np.float32)
    X_pooled = X_frames.astype(np.float64).mean(axis=1)

    # 1. Full spatial + temporal mode
    res = model.score_batch(X_frames, alpha=0.5)
    assert res["is_valid"].all() and np.isfinite(res["TideNB18"]).all()
    assert not res["all_zero_motion"].any()
    c0 = model.score_clip(X_frames[0], alpha=0.5)
    assert np.isclose(c0, res["TideNB18"][0], atol=1e-12, rtol=0.0)

    # 2. alpha=0.0 recovers HardNB18 exactly
    res0 = model.score_batch(X_frames, alpha=0.0)
    assert np.allclose(res0["TideNB18"], res0["HardNB18"], atol=0.0, rtol=0.0)

    # 3. Frozen-frame (all-zero motion) safety
    frozen = np.repeat(X_frames[:1, :1, :], 16, axis=1)
    rf = model.score_batch(frozen)
    assert rf["is_valid"][0] and rf["all_zero_motion"][0]
    assert rf["temp_log"][0] == 0.0 and np.isfinite(rf["TideNB18"][0])

    # 4. NaN handling (flags invalid, does not poison valid clips)
    X_bad = X_frames.copy()
    X_bad[2, 3, 4] = np.nan
    rb = model.score_batch(X_bad)
    assert rb["is_valid"].tolist() == [True, True, False, True, True, True]
    assert np.isnan(rb["TideNB18"][2]) and np.isfinite(rb["TideNB18"][0])

    # 5. Spatial-only K400 pooled mode
    rp = model.score_pooled(X_pooled, alpha=0.5)
    assert rp["is_valid"].all() and np.isfinite(rp["TideNB18_spat"]).all()
    rp0 = model.score_pooled(X_pooled, alpha=0.0)
    assert np.allclose(rp0["TideNB18_spat"], rp0["HardNB18_spat"], atol=0.0, rtol=0.0)

    # 6. Bad shape raises ValueError
    for fn in [
        lambda: model.score_batch(np.zeros((2, 16, 512))),
        lambda: model.score_batch(np.zeros((2, 1, 1024))),
        lambda: model.score_pooled(np.zeros((2, 512))),
    ]:
        try:
            fn()
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass

    # 7. CLI smoke test (frames + pooled)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        in_npz = tp / "sample.npz"
        out_f = tp / "f.npy"
        out_p = tp / "p.npy"
        np.savez(in_npz, f=X_frames, p=X_pooled)
        p1 = subprocess.run(
            [sys.executable, str(HERE / "tide_nb18.py"), "--input", str(in_npz), "--key", "f", "--limit", "4", "--out-npy", str(out_f)],
            check=True, capture_output=True, text=True,
        )
        j1 = json.loads(p1.stdout)
        assert j1["mode"] == "frames" and j1["n_valid"] == 4
        assert np.allclose(np.load(out_f), res["TideNB18"][:4], atol=1e-12, rtol=0.0)

        p2 = subprocess.run(
            [sys.executable, str(HERE / "tide_nb18.py"), "--input", str(in_npz), "--key", "p", "--out-npy", str(out_p)],
            check=True, capture_output=True, text=True,
        )
        j2 = json.loads(p2.stdout)
        assert j2["mode"] == "pooled" and j2["n_valid"] == 6
        assert np.allclose(np.load(out_p), rp["TideNB18_spat"], atol=1e-12, rtol=0.0)

    print("PASS: all TideNB18 checksum, parity, frozen-frame, NaN, pooled, and CLI tests passed.")


if __name__ == "__main__":
    main()
