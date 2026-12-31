"""Self-contained CPU check of TideNB: banks, operators, closed form, HardNB at alpha = 0, edge cases.

Run from the repository root:  python tidenb_final/test_tidenb.py
Synthetic embeddings are used, so no dataset is needed.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tidenb import EPS, TideNB  # noqa: E402


def closed_form(model: TideNB, x: np.ndarray, alpha: float = 0.5) -> float:
    """TideNB of one clip written out step by step."""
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


def synthetic(rng: np.random.Generator, n: int, t: int = 16) -> np.ndarray:
    X = rng.normal(size=(n, t, 1024)) * 0.05 + rng.normal(size=(n, 1, 1024))
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def main() -> None:
    rng = np.random.default_rng(0)
    model = TideNB()

    # banks: 120 unit directions over all whitened axes
    assert model.D.shape == (120, 1024) and model.E.shape == (120, 1023)
    assert np.allclose(np.linalg.norm(model.D, axis=1), 1.0)
    assert np.allclose(np.linalg.norm(model.E, axis=1), 1.0)
    assert len(model.band_s) == 120 and model.band_s[0] == 901 and model.band_s[-1] == 1020
    assert len(model.band_t) == 73 and model.band_t[0] == 948 and model.band_t[-1] == 1020

    # trace-1 operators reproduce the branch energies
    X = synthetic(rng, 12)
    res = model.score_batch(X)
    for branch in ("spatial", "temporal"):
        M = model.operator(branch)
        assert abs(np.trace(M) - 1.0) < 1e-12
    ybar = (X.mean(axis=1) - model.mu_s) @ model.W_s
    Q_op = np.einsum("bi,ij,bj->b", ybar, model.operator("spatial"), ybar)
    assert np.allclose(Q_op, res["Q"], rtol=1e-10, atol=1e-12)

    # batch scorer equals the step-by-step closed form
    for i in range(len(X)):
        assert abs(res["TideNB"][i] - closed_form(model, X[i])) < 1e-10
    # alpha = 0 is HardNB
    res0 = model.score_batch(X, alpha=0.0)
    assert np.allclose(res0["TideNB"], res["HardNB"], atol=1e-12)
    assert abs(res0["TideNB"][0] - closed_form(model, X[0], alpha=0.0)) < 1e-10

    # single clip, frozen clip, invalid input
    one = model.score_clip(X[3])
    assert abs(one["TideNB"] - res["TideNB"][3]) < 1e-12
    frozen = np.repeat(X[:1, :1], 16, axis=1)
    rf = model.score_batch(frozen)
    assert rf["n_valid_steps"][0] == 0 and rf["temp_log"][0] == 0.0
    bad = X[:2].copy()
    bad[1, 0, 0] = np.nan
    rb = model.score_batch(bad)
    assert rb["is_valid"].tolist() == [True, False] and np.isnan(rb["TideNB"][1])
    for shape in ((16, 1024), (2, 1, 1024), (2, 16, 512)):
        try:
            model.score_batch(np.zeros(shape))
        except ValueError:
            pass
        else:
            raise AssertionError(f"shape {shape} was accepted")

    print("all TideNB checks passed")


if __name__ == "__main__":
    main()
