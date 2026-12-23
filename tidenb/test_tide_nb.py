"""Self-contained CPU smoke and parity check against the HardNB branch."""
from pathlib import Path
import sys
import tempfile

import numpy as np

from tide_nb import TideNB, build_tide_nb_params

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "stall_pnb_research/src"))
from simple_nb import SimpleNB


def main():
    vatex = ROOT / "precomputed/stall_params_vatex_dino_v3.npz"
    frozen = HERE / "tide_nb_params.npz"
    model = TideNB(frozen)
    with tempfile.TemporaryDirectory() as tmp:
        rebuilt = Path(tmp) / "rebuilt.npz"
        build_tide_nb_params(vatex, HERE / "decoder_deltas_l24.npz", rebuilt)
        with np.load(frozen, allow_pickle=False) as exported, np.load(rebuilt, allow_pickle=False) as fresh:
            for key in exported.files:
                if key == "meta_json":
                    continue
                if np.issubdtype(exported[key].dtype, np.number):
                    np.testing.assert_allclose(exported[key], fresh[key], rtol=0.0, atol=1e-12)
                else:
                    np.testing.assert_array_equal(exported[key], fresh[key])

    # Synthetic feature arrays allow everyone to run the test without dataset access.
    rng = np.random.default_rng(20261223)
    x = rng.normal(size=(8, 16, 1024))
    x = x / np.linalg.norm(x, axis=-1, keepdims=True) * 32
    x[0] = x[0, 0]
    with np.load(vatex, allow_pickle=False) as p:
        hardnb = SimpleNB(p)
    reference = hardnb.scores(hardnb.energies(x))["HardNB_0.99"]
    result = model.score_batch(x, alpha=0.0)
    np.testing.assert_allclose(result["TideNB"], reference, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(result["HardNB_0.99"], reference, rtol=0.0, atol=1e-8)
    assert result["temp_log"][0] == 0.0
    primary = model.score_batch(x, include_controls=False)
    np.testing.assert_allclose(primary["Q"], (primary["H"] + primary["T"]) / 2)
    np.testing.assert_allclose(primary["TideNB"], [model.score_clip(row)["TideNB"] for row in x], atol=1e-12)
    op = model.spatial_operator()
    np.testing.assert_allclose(np.trace(op), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(op).min() >= -1e-12
    x[2, 0, 0] = np.nan
    invalid = model.score_batch(x, include_controls=False)
    assert not invalid["is_valid"][2] and np.isnan(invalid["TideNB"][2])
    print("PASS: rebuild, HardNB parity, scoring, trace/PSD, frozen frames and invalid inputs")


if __name__ == "__main__":
    main()
