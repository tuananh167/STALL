"""Step 1: one pass over every clip of the 35 generators (+ reals, + AEGIS CRF views).

For each group we store what all later scripts need, so the raw embeddings are read only once:
  ybar     [N,1024]  whitened clip mean  ((mean_t x_t - mu_s) @ W_s), float32
  lls_max  [N]       max_t spatial log-likelihood (STALL spatial branch, before percentile)
  llt_min  [N]       min_t temporal log-likelihood over valid steps (+inf if no valid step)
  Zb       [N,T-1,73] whitened normalised frame differences on the HardNB temporal band, float32
  zm       [N,T-1]   zero-motion steps (||x_{t+1}-x_t|| <= 1e-6)
  dn       [N,T-1]   raw step norms ||x_{t+1}-x_t||
  fn       [N,T]     raw frame norms ||x_t||
  spread   [N]       within-clip variation on the spatial band: mean_t mean_k (y_tk - ybar_k)^2
  z2sum    [1024]    sum over valid steps of the squared whitened temporal coordinates (per-axis ratio)
  nz       []        number of valid steps
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import CACHE, PARAMS, DIFF_FLOOR, groups, compression_groups  # noqa: E402

p = np.load(PARAMS)
mu_s, W_s = p["mu_spat"].astype(np.float64), p["W_spat"].astype(np.float64)
mu_t, W_t = p["mu_temp"].astype(np.float64), p["W_temp"].astype(np.float64)
BAND_S = np.arange(901, 1021)
BAND_T = np.arange(948, 1021)
out_dir = CACHE / "feat"
out_dir.mkdir(parents=True, exist_ok=True)


def features(X: np.ndarray, chunk: int = 128) -> dict:
    keys = ("ybar", "lls_max", "llt_min", "Zb", "zm", "dn", "fn", "spread")
    acc = {k: [] for k in keys}
    z2sum = np.zeros(W_t.shape[1])
    nz = 0
    Ds, Dt = W_s.shape[1], W_t.shape[1]
    for i in range(0, len(X), chunk):
        E = np.asarray(X[i:i + chunk], np.float64)
        U = (E - mu_s) @ W_s                                   # [B,T,1024]
        ybar = U.mean(1)
        lls = -0.5 * (Ds * np.log(2 * np.pi) + (U ** 2).sum(-1))
        de = E[:, 1:] - E[:, :-1]
        dn = np.linalg.norm(de, axis=-1)
        zm = dn <= DIFF_FLOOR
        Z = (de / np.where(zm, 1.0, dn)[..., None] - mu_t) @ W_t   # [B,T-1,1024]
        llt = -0.5 * (Dt * np.log(2 * np.pi) + (Z ** 2).sum(-1))
        llt = np.where(zm, np.inf, llt)
        z2sum += (Z[~zm] ** 2).sum(0)
        nz += int((~zm).sum())
        Ub = U[..., BAND_S]
        acc["ybar"].append(ybar.astype(np.float32))
        acc["lls_max"].append(lls.max(1))
        acc["llt_min"].append(llt.min(1))
        acc["Zb"].append(Z[..., BAND_T].astype(np.float32))
        acc["zm"].append(zm)
        acc["dn"].append(dn.astype(np.float32))
        acc["fn"].append(np.linalg.norm(E, axis=-1).astype(np.float32))
        acc["spread"].append(((Ub - ybar[:, None, BAND_S]) ** 2).mean((1, 2)))
    res = {k: np.concatenate(v) for k, v in acc.items()}
    res["z2sum"] = z2sum
    res["nz"] = np.array(nz)
    return res


def main():
    index = []
    t0 = time.time()
    for gen in (groups(), compression_groups()):
        for bench, win, src, is_real, X, stems in gen:
            name = f"{bench}__{win}__{src}"
            f = out_dir / f"{name}.npz"
            if not f.exists():
                F = features(X)
                np.savez(f, stems=stems, is_real=np.array(is_real), **F)
            index.append(dict(bench=bench, win=win, src=src, is_real=bool(is_real), n=int(len(X)),
                              T=int(X.shape[1]), file=f.name))
            print(f"{time.time() - t0:7.1f}s  {name:45s} {X.shape} real={is_real}", flush=True)
            del X
    (CACHE / "index.json").write_text(json.dumps(index, indent=1))
    print("done", len(index), "groups")


if __name__ == "__main__":
    main()
