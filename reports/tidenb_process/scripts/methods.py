"""Detectors evaluated in the report, all computed from the cached features of s01_features.py.

Every score: higher = more likely generated. Nothing here uses generated videos or labels:
  - the whitening and the bands come from the official VATEX statistics of STALL,
  - the TIDE bank comes from 120 real Kinetics-400 clips decoded by the Wan2.1 VAE (branch codex/tidenb).
The TideNB-K family needs the whole-space temporal energies of s12_inherit.py (cache/s12_energies.npz).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, EPS, PARAMS, TIDE_DIR  # noqa: E402

P = np.load(PARAMS)
W_S = P["W_spat"].astype(np.float64)
W_T = P["W_temp"].astype(np.float64)
CAL_S = np.sort(np.asarray(P["calib_ll_spat"]).max(1))
CAL_T = np.sort(np.asarray(P["calib_ll_temp"]).min(1))
BAND_S = np.arange(901, 1021)          # HardNB spatial band (120 axes), see k_cliff rule
BAND_T = np.arange(948, 1021)          # HardNB temporal band (73 axes)

TP = np.load(TIDE_DIR / "tide_nb_params.npz", allow_pickle=False)
assert np.array_equal(TP["band_idx_spat"], BAND_S) and np.array_equal(TP["band_idx_temp"], BAND_T)
D_TB = TP["D_temporal_band"].astype(np.float64)    # [120, 120] TideNB bank (joint - framewise), spatial band
D_SB = TP["D_spatial_band"].astype(np.float64)     # [120, 120] control bank (framewise - original)
D_TF = TP["D_temporal_full"].astype(np.float64)    # [120, 1024] full-space bank
RAW = np.load(TIDE_DIR / "decoder_deltas_l24.npz", allow_pickle=False)
DELTA_T = RAW["temporal_delta"].astype(np.float64)  # [120, 1024] raw DINOv3 L24 differences
DELTA_S = RAW["spatial_delta"].astype(np.float64)


def unit_rows(A: np.ndarray) -> np.ndarray:
    return A / np.linalg.norm(A, axis=1, keepdims=True)


# Bank mapped into the temporal branch: a small shift eps*delta of a frame difference moves the
# whitened temporal coordinate by eps*(delta @ W_temp); keep the HardNB temporal band, normalise.
E_TB = unit_rows((DELTA_T @ W_T)[:, BAND_T])        # [120, 73]
E_SB = unit_rows((DELTA_S @ W_T)[:, BAND_T])        # control: spatial (framewise - original) bank


def load_group(fname: str) -> dict:
    with np.load(CACHE / "feat" / fname, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def bank_energy(V: np.ndarray, D: np.ndarray) -> np.ndarray:
    """mean_i (v . d_i)^2 ; V [..., k], D [M, k] (unit rows) -> [...]"""
    return np.mean((V @ D.T) ** 2, axis=-1)


def temporal_max(e_steps: np.ndarray, zm: np.ndarray) -> np.ndarray:
    """log of the max over valid steps; 0 if a clip has no valid step (as in HardNB / TideNB)."""
    m = np.where(zm, -np.inf, e_steps).max(1)
    return np.where(np.isfinite(m), np.log(np.maximum(m, EPS)), 0.0)


def score_all(g: dict, rand_banks=None, key=None) -> dict:
    """All per-clip scores for one group of clips."""
    yb = g["ybar"].astype(np.float64)
    v = yb[:, BAND_S]
    Zb = g["Zb"].astype(np.float64)
    zm = g["zm"]
    S = {}
    # --- STALL (B0): percentile of the most typical frame and of the least typical step, sign flipped
    p_s = np.searchsorted(CAL_S, g["lls_max"], side="right") / len(CAL_S)
    p_t = np.searchsorted(CAL_T, g["llt_min"], side="right") / len(CAL_T)
    S["STALL"] = -(0.5 * (p_s + p_t))
    # --- HardNB
    H = np.mean(v ** 2, 1)
    Ht_steps = np.mean(Zb ** 2, -1)                          # [N, T-1]
    lt = temporal_max(Ht_steps, zm)
    S["HardNB"] = 0.5 * np.log(H + EPS) + 0.5 * lt
    S["HardNB_spat"] = np.log(H + EPS)
    S["HardNB_temp"] = lt
    # --- TideNB (frozen, alpha = 0.5): TIDE bank on the spatial branch only
    T = bank_energy(v, D_TB)
    Q = 0.5 * H + 0.5 * T
    S["TideNB"] = 0.5 * np.log(Q + EPS) + 0.5 * lt
    S["TideNB_spat"] = np.log(Q + EPS)
    S["TIDE_spat_only"] = np.log(T + EPS)                    # bank energy alone (spatial)
    # controls shipped with TideNB
    Tsc = bank_energy(v, D_SB)
    S["TideNB_spatctrl"] = 0.5 * np.log(0.5 * H + 0.5 * Tsc + EPS) + 0.5 * lt
    Hf = np.mean(yb ** 2, 1)
    Tf = bank_energy(yb, D_TF)
    S["TideNB_fullspace"] = 0.5 * np.log(0.5 * Hf + 0.5 * Tf + EPS) + 0.5 * lt
    # --- Idea 1: the same bank on the temporal branch (HardNB temporal band), max over steps
    Tt_steps = bank_energy(Zb, E_TB)                         # [N, T-1]
    Qt_steps = 0.5 * Ht_steps + 0.5 * Tt_steps
    lt_Q = temporal_max(Qt_steps, zm)
    S["TIDE_temp_only"] = temporal_max(Tt_steps, zm)
    S["Q_temp"] = lt_Q                                           # temporal branch of Idea 1 alone
    S["HardNB+TIDEtemp"] = 0.5 * np.log(H + EPS) + 0.5 * lt_Q   # TIDE on the temporal branch only
    S["TideNB_full"] = 0.5 * np.log(Q + EPS) + 0.5 * lt_Q        # TIDE on both branches
    # control: temporal branch with the spatial (framewise - original) bank
    Tts = bank_energy(Zb, E_SB)
    S["TideNB_full_spatctrl"] = 0.5 * np.log(Q + EPS) + 0.5 * temporal_max(0.5 * Ht_steps + 0.5 * Tts, zm)
    S["Idea1"] = S["TideNB_full"]                                   # (Q spatial, Q temporal), bank cut to the bands
    # --- random-direction controls (same number of unit directions, isotropic in the band)
    if rand_banks is not None:
        for j, (Rs, Rt) in enumerate(rand_banks):
            Tr = bank_energy(v, Rs)
            S[f"rand{j}_TideNB"] = 0.5 * np.log(0.5 * H + 0.5 * Tr + EPS) + 0.5 * lt
            Trt = bank_energy(Zb, Rt)
            S[f"rand{j}_TideNB_full"] = (0.5 * np.log(0.5 * H + 0.5 * Tr + EPS)
                                         + 0.5 * temporal_max(0.5 * Ht_steps + 0.5 * Trt, zm))
    # --- TideNB-K family: the TIDE energy measured in the whole whitened space (idea of TIDE-L24)
    if key is not None:
        S.update(k_family(key, H, Ht_steps, lt, zm))
    # diagnostics (not detectors)
    S["_H"], S["_T"], S["_Ht"], S["_Tt"] = H, T, np.where(zm, np.nan, Ht_steps), np.where(zm, np.nan, Tt_steps)
    return S


_K = None


def k_family(key, H, Ht_steps, lt, zm) -> dict:
    """Scores that use the whole-space TIDE energies (spatial T_full, temporal T_t,full) of s12_inherit.py.
    Idea 2 = whole-space bank on the spatial branch only; TideNB-K = Idea 1 + Idea 2 (both branches)."""
    global _K
    if _K is None:
        _K = np.load(CACHE / "s12_energies.npz")
    b, w, s = key
    e = lambda k: _K[f"{b}|{w}|{s}|{k}"].astype(np.float64)  # noqa: E731
    assert np.array_equal(_K[f"{b}|{w}|{s}|zm"], zm), "energy file and feature cache disagree"
    Tf, Ttf = e("T_full"), e("Tt_full")
    S = {}
    S["Idea2"] = 0.5 * np.log(0.5 * H + 0.5 * Tf + EPS) + 0.5 * lt
    S["TideNB-K"] = 0.5 * np.log(0.5 * H + 0.5 * Tf + EPS) + 0.5 * temporal_max(0.5 * Ht_steps + 0.5 * Ttf, zm)
    S["K_spat"] = np.log(0.5 * H + 0.5 * Tf + EPS)
    S["K_temp"] = temporal_max(0.5 * Ht_steps + 0.5 * Ttf, zm)
    S["TIDEfull_spat_only"] = np.log(Tf + EPS)
    S["TIDEfull_temp_only"] = temporal_max(Ttf, zm)
    S["HardNB+TIDEfull_temp"] = 0.5 * np.log(H + EPS) + 0.5 * S["K_temp"]
    S["TIDE-L24"] = e("L24")
    # sensitivity to the mixing weight (same alpha in both branches); TideNB-K keeps alpha = 0.5 by rule
    for a in (0.0, 0.25, 0.75, 1.0):
        S[f"Kalpha{a}"] = (0.5 * np.log((1 - a) * H + a * Tf + EPS)
                           + 0.5 * temporal_max((1 - a) * Ht_steps + a * Ttf, zm))
    # controls: spatial bank delta^S and five random banks, whole space, both branches
    Tc, Ttc = e("T_full_ctrl"), e("Tt_full_ctrl")
    S["TideNB-K_spatctrl"] = 0.5 * np.log(0.5 * H + 0.5 * Tc + EPS) + 0.5 * temporal_max(0.5 * Ht_steps + 0.5 * Ttc, zm)
    j = 0
    while f"{b}|{w}|{s}|T_full_rand{j}" in _K.files:
        Tr, Ttr = e(f"T_full_rand{j}"), e(f"Tt_full_rand{j}")
        S[f"rand{j}_TideNB-K"] = 0.5 * np.log(0.5 * H + 0.5 * Tr + EPS) + 0.5 * temporal_max(0.5 * Ht_steps + 0.5 * Ttr, zm)
        j += 1
    return S


def random_banks(n: int = 5, seed: int = 20261231):
    rng = np.random.default_rng(seed)
    return [(unit_rows(rng.normal(size=(120, len(BAND_S)))), unit_rows(rng.normal(size=(120, len(BAND_T)))))
            for _ in range(n)]


def random_banks_full(n: int = 5, seed: int = 20261231):
    """Random unit directions in the whole whitened space (1024 spatial axes, 1023 temporal axes)."""
    rng = np.random.default_rng(seed)
    return [(unit_rows(rng.normal(size=(120, W_S.shape[1]))), unit_rows(rng.normal(size=(120, W_T.shape[1]))))
            for _ in range(n)]


def index():
    return json.loads((CACHE / "index.json").read_text())
