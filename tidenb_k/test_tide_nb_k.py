"""Self-contained CPU check of TideNB-K: banks, parity with TideNB and HardNB, closed form, edge cases.

Run from the repository root:  python tidenb_k/test_tide_nb_k.py
Synthetic embeddings are used, so no dataset is needed.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tidenb"))
sys.path.insert(0, str(ROOT / "stall_pnb_research/src"))
from tide_nb_k import EPS, TideNBK  # noqa: E402
from tide_nb import TideNB  # noqa: E402  (frozen TideNB release)
from simple_nb import SimpleNB  # noqa: E402  (original HardNB implementation)


def closed_form(model: TideNBK, x: np.ndarray, alpha: float = 0.5) -> float:
    """TideNB-K of one clip written out step by step."""
    ybar = np.mean([(xt - model.mu_s) @ model.W_s for xt in x], axis=0)
    H = np.mean(ybar[model.band_s] ** 2)
    T = np.mean([(ybar @ d) ** 2 for d in model.D])
    best = -np.inf
    for t in range(len(x) - 1):
        de = x[t + 1] - x[t]
        n = np.linalg.norm(de)
        if n <= 1e-6:
            continue
        z = (de / n - model.mu_t) @ model.W_t
        Ht = np.mean(z[model.band_t] ** 2)
        Tt = np.mean([(z @ e) ** 2 for e in model.E])
        best = max(best, (1 - alpha) * Ht + alpha * Tt)
    lt = 0.0 if best == -np.inf else np.log(max(best, EPS))
    return 0.5 * np.log((1 - alpha) * H + alpha * T + EPS) + 0.5 * lt


def main():
    model = TideNBK()
    tidenb = TideNB(ROOT / "tidenb/tide_nb_params.npz")

    # frozen pieces inherited from HardNB and TideNB
    np.testing.assert_array_equal(model.band_s, np.arange(901, 1021))
    np.testing.assert_array_equal(model.band_t, np.arange(948, 1021))
    assert model.D.shape == (120, 1024) and model.E.shape == (120, 1023)
    np.testing.assert_allclose(np.linalg.norm(model.D, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(model.E, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(model.D, tidenb.D_temp_full, rtol=0.0, atol=1e-12)
    for branch in ("spatial", "temporal"):
        op = model.operator(branch)
        np.testing.assert_allclose(np.trace(op), 1.0, atol=1e-12)
        assert np.linalg.eigvalsh(op).min() >= -1e-12

    rng = np.random.default_rng(20261231)
    x = rng.normal(size=(8, 16, 1024))
    x = x / np.linalg.norm(x, axis=-1, keepdims=True) * 32
    x[0] = x[0, 0]                                   # frozen clip: no valid step
    res = model.score_batch(x)

    # same pass gives TideNB and HardNB exactly as the frozen implementations do
    ref = tidenb.score_batch(x, alpha=0.5, include_controls=False)
    np.testing.assert_allclose(res["TideNB"], ref["TideNB"], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(res["HardNB"], ref["HardNB_0.99"], rtol=0.0, atol=1e-10)
    with np.load(ROOT / "precomputed/stall_params_vatex_dino_v3.npz", allow_pickle=False) as p:
        hardnb = SimpleNB(p)
    hard = hardnb.scores(hardnb.energies(x))["HardNB_0.99"]
    np.testing.assert_allclose(model.score_batch(x, alpha=0.0)["TideNB-K"], hard, rtol=0.0, atol=1e-8)

    # closed form, operator form, single-clip API
    np.testing.assert_allclose(res["TideNB-K"], [closed_form(model, c) for c in x], rtol=0.0, atol=1e-10)
    ybar = (x.mean(axis=1) - model.mu_s) @ model.W_s
    np.testing.assert_allclose(res["Q"], np.einsum("nd,de,ne->n", ybar, model.operator("spatial"), ybar),
                               rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(res["TideNB-K"], [model.score_clip(c)["TideNB-K"] for c in x], rtol=0.0, atol=1e-12)

    # edge cases
    assert res["n_valid_steps"][0] == 0 and res["temp_log"][0] == 0.0
    assert (res["n_valid_steps"][1:] == 15).all() and res["is_valid"].all()
    x[2, 0, 0] = np.nan
    bad = model.score_batch(x)
    assert not bad["is_valid"][2] and np.isnan(bad["TideNB-K"][2])
    np.testing.assert_allclose(np.delete(bad["TideNB-K"], 2), np.delete(res["TideNB-K"], 2), rtol=0.0, atol=0.0)
    print("PASS: banks, trace/PSD, TideNB and HardNB parity, alpha=0 is HardNB, closed form, "
          "frozen frames and invalid inputs")


if __name__ == "__main__":
    main()
