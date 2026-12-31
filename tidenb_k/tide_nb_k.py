"""TideNB-K: TideNB with the TIDE bank in both branches, measured in the whole whitened space.

Standalone, NumPy only, training-free. Higher score = more likely generated.

TideNB-K keeps everything TideNB (../tidenb) already fixed:
  - DINOv3 ViT-L/16 layer-24 normalized CLS embeddings, 16 frames per 2 s window,
  - STALL's official VATEX whitening (mu_spat, W_spat, mu_temp, W_temp),
  - HardNB's minor-axis bands: spatial 901..1020 and temporal 948..1020 (zero-based, inclusive),
  - the 120 TIDE differences delta_i = x^J_i - x^F_i (Wan2.1 VAE joint minus framewise
    reconstruction of 120 real Kinetics-400 clips, DINOv3 layer 24),
  - the mixing weight alpha = 0.5 and eps = 1e-8.

It changes two things, one inherited from each parent method:
  1. from HardNB (one formula for both branches): the temporal branch gets the bank too;
  2. from TIDE-L24 (no band cut): the bank directions keep every whitened axis.

  spatial   ybar = mean_t (x_t - mu_spat) W_spat                                  [1024]
            H    = mean_{k in band_s} ybar_k^2
            T    = (1/120) sum_i (ybar . d_i)^2      d_i = unit(delta_i W_spat)    [1024]
  temporal  z_t  = (unit(x_{t+1} - x_t) - mu_temp) W_temp                         [1023]
            H_t  = mean_{k in band_t} z_{t,k}^2
            T_t  = (1/120) sum_i (z_t . e_i)^2       e_i = unit(delta_i W_temp)    [1023]
  score     S = 0.5 log(0.5 H + 0.5 T + eps) + 0.5 log max_t (0.5 H_t + 0.5 T_t)

Steps with ||x_{t+1} - x_t|| <= 1e-6 are skipped; a clip without a valid step gets 0 for the
temporal term (as in HardNB and TideNB). The spatial bank d_i is the matrix D_temporal_full
that tidenb/tide_nb_params.npz already ships; the temporal bank e_i is built from the same
120 differences in tidenb/decoder_deltas_l24.npz. alpha = 0 gives HardNB exactly.

Usage on saved embeddings (run from the repository root):
    python tidenb_k/tide_nb_k.py --input features.npz --key native__d3_l24 --limit 5
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

VERSION = "1.0.0"
ALPHA = 0.5
EPS = 1e-8
DIFF_NORM_FLOOR = 1e-6
EMBED_DIM = 1024
N_BANK = 120

HERE = Path(__file__).resolve().parent
TIDENB_DIR = HERE.parent / "tidenb"
# files of the frozen TideNB release (branch codex/tidenb, commit 6b778cd5)
EXPECTED_PARAMS_SHA256 = "93d6a0e048d776aecaeb021da55632d1f111f6ba606a67ea0fda137e587dca84"
EXPECTED_DELTAS_SHA256 = "408659cfb6222a2d88a5c8ff1ee14d1aedf04e3d93d6ddd38213a24774d7740a"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unit_rows(A: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(A, axis=1, keepdims=True)
    if (n <= floor).any():
        raise ValueError("bank direction with (near) zero norm")
    return A / n


def log_max_valid(e_steps: np.ndarray, zero_motion: np.ndarray, eps: float = EPS) -> np.ndarray:
    """log of the largest energy over valid steps; 0.0 for a clip with no valid step."""
    m = np.where(zero_motion, -np.inf, e_steps).max(axis=1)
    return np.where(np.isfinite(m), np.log(np.maximum(m, eps)), 0.0)


class TideNBK:
    """Training-free TideNB-K scorer built from the frozen TideNB files."""

    def __init__(
        self,
        params_path: Optional[Path | str] = None,
        deltas_path: Optional[Path | str] = None,
        eps: float = EPS,
        verify: bool = True,
    ):
        self.params_path = Path(params_path) if params_path else TIDENB_DIR / "tide_nb_params.npz"
        self.deltas_path = Path(deltas_path) if deltas_path else TIDENB_DIR / "decoder_deltas_l24.npz"
        self.eps = float(eps)
        if verify:
            for path, want in ((self.params_path, EXPECTED_PARAMS_SHA256), (self.deltas_path, EXPECTED_DELTAS_SHA256)):
                got = sha256_file(path)
                if got != want:
                    raise ValueError(f"SHA-256 mismatch for {path.name}: got {got}, expected {want}")

        with np.load(self.params_path, allow_pickle=False) as z:
            self.mu_s = np.asarray(z["mu_spat"], dtype=np.float64)
            self.W_s = np.asarray(z["W_spat"], dtype=np.float64)
            self.mu_t = np.asarray(z["mu_temp"], dtype=np.float64)
            self.W_t = np.asarray(z["W_temp"], dtype=np.float64)
            self.band_s = np.asarray(z["band_idx_spat"], dtype=np.int64)
            self.band_t = np.asarray(z["band_idx_temp"], dtype=np.int64)
            self.D_band = np.asarray(z["D_temporal_band"], dtype=np.float64)   # TideNB bank, cut to the band
            D_full_tidenb = np.asarray(z["D_temporal_full"], dtype=np.float64)
            tidenb_ids = [str(c) for c in z["bank_clip_ids"].tolist()]
        with np.load(self.deltas_path, allow_pickle=False) as z:
            delta = np.asarray(z["temporal_delta"], dtype=np.float64)          # [120, 1024] x^J - x^F
            self.bank_clip_ids = [str(c) for c in z["clip_ids"].tolist()]

        if delta.shape != (N_BANK, EMBED_DIM) or self.bank_clip_ids != tidenb_ids:
            raise ValueError("decoder deltas do not match the TideNB bank")
        self.D = unit_rows(delta @ self.W_s)        # [120, 1024] spatial bank, whole space
        self.E = unit_rows(delta @ self.W_t)        # [120, 1023] temporal bank, whole space
        gap = float(np.abs(self.D - D_full_tidenb).max())
        if gap > 1e-10:
            raise ValueError(f"spatial bank differs from TideNB's D_temporal_full by {gap:.2e}")

    def operator(self, branch: str = "spatial", alpha: float = ALPHA) -> np.ndarray:
        """Trace-1 quadratic operator M of one branch: energy(y) = y M y^T = (1-alpha) H + alpha T."""
        if branch == "spatial":
            dim, band, bank = self.W_s.shape[1], self.band_s, self.D
        elif branch == "temporal":
            dim, band, bank = self.W_t.shape[1], self.band_t, self.E
        else:
            raise ValueError("branch must be 'spatial' or 'temporal'")
        P = np.zeros((dim, dim), dtype=np.float64)
        P[band, band] = 1.0 / len(band)
        return (1.0 - alpha) * P + alpha * (bank.T @ bank) / len(bank)

    def score_batch(self, X: np.ndarray, chunk: int = 256, alpha: float = ALPHA) -> Dict[str, np.ndarray]:
        """Score X of shape [N, T, 1024]. Besides TideNB-K, returns HardNB and TideNB from the same pass.

        alpha is frozen at 0.5; other values exist only for the sensitivity sweep and for the
        alpha = 0 check against HardNB.
        """
        X_arr = np.asarray(X)
        if X_arr.ndim != 3 or X_arr.shape[2] != EMBED_DIM:
            raise ValueError(f"Expected X shape [N, T, {EMBED_DIM}], got {X_arr.shape}")
        if X_arr.shape[1] < 2:
            raise ValueError(f"Expected T >= 2 frames, got T={X_arr.shape[1]}")

        N = X_arr.shape[0]
        keys = ("TideNB-K", "spat_log", "temp_log", "H", "T", "Q", "HardNB", "TideNB")
        out: Dict[str, np.ndarray] = {k: np.full(N, np.nan, dtype=np.float64) for k in keys}
        out["is_valid"] = np.zeros(N, dtype=bool)
        out["n_valid_steps"] = np.zeros(N, dtype=np.int64)
        eps = self.eps

        for start in range(0, N, chunk):
            Ec = np.asarray(X_arr[start:start + chunk], dtype=np.float64)
            ok = np.isfinite(Ec).all(axis=(1, 2))
            out["is_valid"][start:start + len(Ec)] = ok
            if not ok.any():
                continue
            E = Ec[ok]
            idx = start + np.flatnonzero(ok)

            # spatial branch: clip mean, VATEX whitening
            ybar = (E.mean(axis=1) - self.mu_s) @ self.W_s                     # [B, 1024]
            H = np.mean(ybar[:, self.band_s] ** 2, axis=1)
            T = np.mean((ybar @ self.D.T) ** 2, axis=1)
            Q = (1.0 - alpha) * H + alpha * T
            spat_log = np.log(Q + eps)

            # temporal branch: unit frame differences, VATEX whitening, largest step energy
            de = E[:, 1:, :] - E[:, :-1, :]
            dn = np.linalg.norm(de, axis=-1)
            zm = dn <= DIFF_NORM_FLOOR
            Z = (de / np.where(zm, 1.0, dn)[..., None] - self.mu_t) @ self.W_t  # [B, T-1, 1023]
            Ht = np.mean(Z[..., self.band_t] ** 2, axis=-1)
            Tt = np.mean((Z @ self.E.T) ** 2, axis=-1)
            temp_log = log_max_valid((1.0 - alpha) * Ht + alpha * Tt, zm, eps)

            # references from the same pass: HardNB and TideNB (band-cut bank, spatial branch only)
            temp_log_H = log_max_valid(Ht, zm, eps)
            T_band = np.mean((ybar[:, self.band_s] @ self.D_band.T) ** 2, axis=1)

            out["n_valid_steps"][idx] = (~zm).sum(axis=1)
            out["H"][idx] = H
            out["T"][idx] = T
            out["Q"][idx] = Q
            out["spat_log"][idx] = spat_log
            out["temp_log"][idx] = temp_log
            out["TideNB-K"][idx] = 0.5 * spat_log + 0.5 * temp_log
            out["HardNB"][idx] = 0.5 * np.log(H + eps) + 0.5 * temp_log_H
            out["TideNB"][idx] = 0.5 * np.log(0.5 * H + 0.5 * T_band + eps) + 0.5 * temp_log_H
        return out

    def score_clip(self, x: np.ndarray, alpha: float = ALPHA) -> Dict[str, Any]:
        """Score one clip x of shape [T, 1024] (T >= 2)."""
        arr = np.asarray(x)
        if arr.ndim != 2 or arr.shape[1] != EMBED_DIM or arr.shape[0] < 2:
            raise ValueError(f"Expected x shape [T >= 2, {EMBED_DIM}], got {arr.shape}")
        b = self.score_batch(arr[None], chunk=1, alpha=alpha)
        res: Dict[str, Any] = {}
        for k, v in b.items():
            val = v[0]
            if v.dtype == bool:
                res[k] = bool(val)
            elif np.issubdtype(v.dtype, np.integer):
                res[k] = int(val)
            else:
                res[k] = float(val)
        return res


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Score saved DINOv3 L24 embeddings with TideNB-K.")
    ap.add_argument("--input", type=Path, required=True, help="NPZ with an array [N, T, 1024]")
    ap.add_argument("--key", type=str, default="native__d3_l24", help="array key in --input")
    ap.add_argument("--limit", type=int, default=5, help="number of clips to print")
    args = ap.parse_args()
    model = TideNBK()
    with np.load(args.input, allow_pickle=False) as z:
        X = z[args.key][: args.limit]
        ids = z["clip_ids"].astype(str)[: args.limit] if "clip_ids" in z.files else [str(i) for i in range(len(X))]
    res = model.score_batch(X)
    for i, cid in enumerate(ids):
        print(f"{cid} | TideNB-K={res['TideNB-K'][i]:+.5f} | TideNB={res['TideNB'][i]:+.5f} | "
              f"HardNB={res['HardNB'][i]:+.5f} | H={res['H'][i]:.4f} T={res['T'][i]:.4f} lt={res['temp_log'][i]:+.4f}")


if __name__ == "__main__":
    _cli()
