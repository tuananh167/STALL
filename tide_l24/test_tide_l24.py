"""Standalone unit and CLI smoke tests for TIDE-L24."""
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

from tide_l24 import DEFAULT_PARAMS_PATH, EXPECTED_PARAMS_SHA256, TIDEL24, sha256_file  # noqa: E402


def main() -> None:
    # 1. Parameter checksum check
    actual_sha = sha256_file(DEFAULT_PARAMS_PATH)
    assert actual_sha == EXPECTED_PARAMS_SHA256, (
        f"Parameter SHA mismatch: {actual_sha} != {EXPECTED_PARAMS_SHA256}"
    )

    scorer = TIDEL24(DEFAULT_PARAMS_PATH)
    rng = np.random.default_rng(42)
    X_frames = rng.standard_normal((8, 16, 1024)).astype(np.float32)
    X_frames /= np.linalg.norm(X_frames, axis=-1, keepdims=True)
    X_pooled = X_frames.astype(np.float64).mean(axis=1)

    # 2. Equivalence across scoring entrypoints
    s_pooled = scorer.score_pooled(X_pooled)
    s_frames = scorer.score_frames(X_frames)
    s_clip0 = scorer.score_clip(X_frames[0])
    s_disp_1d = scorer.score(X_pooled[0])
    s_disp_2d = scorer.score(X_pooled)
    s_disp_3d = scorer.score(X_frames)

    assert s_pooled.shape == (8,) and np.isfinite(s_pooled).all()
    assert np.allclose(s_frames, s_pooled, atol=0.0, rtol=0.0)
    assert np.isclose(s_clip0, s_frames[0], atol=1e-12, rtol=0.0)
    assert np.allclose(s_disp_1d, s_pooled[:1], atol=1e-12, rtol=0.0)
    assert np.allclose(s_disp_2d, s_pooled, atol=0.0, rtol=0.0)
    assert np.allclose(s_disp_3d, s_frames, atol=0.0, rtol=0.0)

    # 3. Error handling on bad shapes and non-finite inputs
    for label, fn in [
        ("bad_dim_pooled", lambda: scorer.score_pooled(np.zeros((2, 512)))),
        ("bad_dim_frames", lambda: scorer.score_frames(np.zeros((2, 4, 512)))),
        ("nan_pooled", lambda: scorer.score_pooled(np.full((1, 1024), np.nan))),
        ("inf_frames", lambda: scorer.score_frames(np.full((1, 2, 1024), np.inf))),
    ]:
        try:
            fn()
            raise AssertionError(f"Expected ValueError for {label}")
        except ValueError:
            pass

    # 4. CLI smoke test on temp .npz
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_npz = tmp / "sample_embs.npz"
        out_npy = tmp / "scores.npy"
        np.savez(in_npz, d3_l24=X_frames)
        proc = subprocess.run(
            [
                sys.executable,
                str(HERE / "tide_l24.py"),
                "--input",
                str(in_npz),
                "--key",
                "d3_l24",
                "--limit",
                "5",
                "--out-npy",
                str(out_npy),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        info = json.loads(proc.stdout)
        assert info["n_scored"] == 5 and info["all_finite"] is True
        saved = np.load(out_npy)
        assert saved.shape == (5,) and np.allclose(saved, s_frames[:5], atol=0.0, rtol=0.0)

    print("PASS: all TIDE-L24 checksum, equivalence, validation, and CLI tests passed.")


if __name__ == "__main__":
    main()
