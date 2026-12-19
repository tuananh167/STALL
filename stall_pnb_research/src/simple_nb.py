"""
simple_nb.py — Simplified Normal-Bundle scores for STALL (numpy only, training-free, real-only).

Everything here is computed from the *official* STALL VATEX parameters (mu_spat, W_spat, mu_temp, W_temp,
calib_ll_spat, calib_ll_temp). No fake data, no learned parameters, no test-time adaptation; each video
is scored independently.

STALL whitening (src/whitening_transform.py) is PCA whitening W = U diag(1/sqrt(lam + 1e-5)), so
    lam_k := 1 / ||W[:, k]||^2 = lam_true_k + 1e-5   and   lam_k * y_k^2 = (u_k^T (x - mu))^2 exactly.

Scores (higher = more FAKE). Spatial branch uses the clip mean ybar = mean_t y_t; temporal branch uses
max_t over valid steps of the energy of whitened L2-normalised frame differences z_t (as in Step1_full).

  B0           : official STALL (percentile of max_t spatial LL and min_t temporal LL), sign-flipped.
  Step1_wN     : current band-pass w^N (5 shape constants) — reference.
  Uniform_log  : same pipeline, all whitened dims with equal weight (isolates the effect of the weighting).
  HardNB_c     : whitened, uniform weight on PCs whose preceding cumulative variance >= c, below k_cliff
                 (= "partial Mahalanobis" on minor components).            1 constant (c) + k_cliff rule.
  HardNBall_c  : as HardNB_c but WITHOUT the k_cliff cut (shows whether the cliff rule is needed).
  SPE_c        : un-whitened residual energy ||P_{k>=k_c} (xbar - mu)||^2 = sum_k lam_k ybar_k^2
                 (Q-statistic / squared prediction error of PCA process monitoring).   1 constant (c), no cliff.
  SPErel_c     : SPE_c divided by the total energy ||xbar - mu||^2 (normal fraction, scale-free spatial).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

EPS = 1e-8
WHITEN_REG = 1e-5  # the +1e-5 used inside STALL's whitening


# ----------------------------------------------------------------------------- spectrum helpers

def eigvals_from_W(W: np.ndarray) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64)
    return 1.0 / (W ** 2).sum(0)


def k_cliff_tail(lam: np.ndarray, cliff_ratio=2.0, rel_floor=1e-5, tail_frac=0.90, tail_cum=0.995) -> int:
    """Tail-only cliff rule (identical to stall_tf_research decompose_stall_whitening)."""
    D = len(lam)
    cum_full = np.cumsum(lam) / lam.sum()
    ratios = lam[:-1] / np.maximum(lam[1:], 1e-18)
    rel_next = lam[1:] / lam[0]
    in_tail = (np.arange(D - 1) >= max(2, int(np.floor(tail_frac * D)))) | (cum_full[:-1] >= tail_cum)
    cl = np.where(in_tail & ((ratios > cliff_ratio) | (rel_next < rel_floor)))[0]
    if not len(cl):
        return D
    c0 = int(cl[0])
    return c0 if lam[c0] / lam[0] < rel_floor else c0 + 1


def w_normal_current(lam, cum_var_normal=0.99, width=0.15, floor_margin=1.5) -> np.ndarray:
    """Current Step-1 band-pass w^N (stall_tf_research/src/tf_stall.py), sum = 1."""
    D = len(lam)
    kc = k_cliff_tail(lam)
    lam_nd = lam[:kc]
    cum_nd = np.cumsum(lam_nd) / lam_nd.sum()
    log_rem = np.log10(np.maximum(1 - cum_nd, 1e-6))
    log_thr = np.log10(max(1 - cum_var_normal, 1e-6))
    hp = 1 / (1 + np.exp(np.clip((log_rem - log_thr) / width, -40, 40)))
    fl = lam_nd ** 4 / (lam_nd ** 4 + (floor_margin * lam_nd[-1]) ** 4)
    w = np.zeros(D)
    w[:kc] = hp * fl / (hp * fl).sum()
    return w


def k_from_cumvar(lam: np.ndarray, c: float) -> int:
    """First PC index k whose *preceding* cumulative explained variance is >= c."""
    before = np.concatenate([[0.0], np.cumsum(lam)[:-1]]) / lam.sum()
    return int(np.searchsorted(before, c, side="left"))


@dataclass
class Bank:
    """Weight vectors for one branch (spatial or temporal). Each column is one weighting."""
    names: List[str] = field(default_factory=list)
    cols: List[np.ndarray] = field(default_factory=list)

    def add(self, name, w):
        self.names.append(name); self.cols.append(np.asarray(w, dtype=np.float64))

    def matrix(self):
        return np.stack(self.cols, 1)


def build_banks(lam_s, lam_t, cumvars=(0.95, 0.98, 0.99, 0.995, 0.998)) -> Tuple[Bank, Bank, dict]:
    info = {}
    banks = []
    for tag, lam in (("s", lam_s), ("t", lam_t)):
        D = len(lam)
        kc = k_cliff_tail(lam)
        b = Bank()
        b.add("wN", w_normal_current(lam))
        u = np.zeros(D); u[:] = 1.0 / D
        b.add("uniform", u)
        for c in cumvars:
            k0 = k_from_cumvar(lam, c)
            h = np.zeros(D); h[k0:kc] = 1.0 / max(kc - k0, 1)
            ha = np.zeros(D); ha[k0:] = 1.0 / (D - k0)
            q = np.zeros(D); q[k0:] = lam[k0:]
            b.add(f"hard{c}", h); b.add(f"hardall{c}", ha); b.add(f"spe{c}", q)
            info[f"k_lo_{tag}_{c}"] = k0
        b.add("total", lam.copy())  # ||x - mu||^2 (for the relative SPE)
        info[f"k_cliff_{tag}"] = kc
        banks.append(b)
    return banks[0], banks[1], info


# ----------------------------------------------------------------------------- scoring

class SimpleNB:
    def __init__(self, params: dict, cumvars=(0.95, 0.98, 0.99, 0.995, 0.998)):
        self.mu_s = np.asarray(params["mu_spat"], np.float64)
        self.W_s = np.asarray(params["W_spat"], np.float64)
        self.mu_t = np.asarray(params["mu_temp"], np.float64)
        self.W_t = np.asarray(params["W_temp"], np.float64)
        self.lam_s, self.lam_t = eigvals_from_W(self.W_s), eigvals_from_W(self.W_t)
        self.bank_s, self.bank_t, self.info = build_banks(self.lam_s, self.lam_t, cumvars)
        self.Ms, self.Mt = self.bank_s.matrix(), self.bank_t.matrix()
        self.cumvars = cumvars
        self.cal_s = np.sort(np.asarray(params["calib_ll_spat"]).max(1))
        self.cal_t = np.sort(np.asarray(params["calib_ll_temp"]).min(1))

    def energies(self, X: np.ndarray, chunk: int = 256) -> Dict[str, np.ndarray]:
        """X: [N, T, 1024] raw DINOv3 L24 CLS. Returns per-clip branch energies for every weighting."""
        outs = {"b0": [], "es": [], "et": []}
        for i in range(0, len(X), chunk):
            E = np.asarray(X[i:i + chunk], np.float64)
            U = (E - self.mu_s) @ self.W_s                       # [B,T,Ds]
            de = E[:, 1:] - E[:, :-1]
            dn = np.linalg.norm(de, axis=-1)
            zm = dn <= 1e-6
            Z = (de / np.where(zm, 1.0, dn)[..., None] - self.mu_t) @ self.W_t   # [B,T-1,Dt]
            # B0 (exact STALL)
            ll_s = -0.5 * (U.shape[-1] * np.log(2 * np.pi) + (U ** 2).sum(-1))
            ll_t = -0.5 * (Z.shape[-1] * np.log(2 * np.pi) + (Z ** 2).sum(-1))
            ll_t = np.where(zm, np.inf, ll_t)
            p_s = np.searchsorted(self.cal_s, ll_s.max(1), side="right") / len(self.cal_s)
            p_t = np.searchsorted(self.cal_t, ll_t.min(1), side="right") / len(self.cal_t)
            outs["b0"].append(0.5 * (p_s + p_t))
            # spatial: clip mean
            ybar = U.mean(1)
            outs["es"].append((ybar ** 2) @ self.Ms)              # [B, n_s]
            # temporal: max over valid steps
            et = (Z ** 2) @ self.Mt                               # [B, T-1, n_t]
            et = np.where(zm[..., None], -np.inf, et).max(1)
            outs["et"].append(et)
        return {k: np.concatenate(v) for k, v in outs.items()}

    def scores(self, en: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Per-clip fake scores (higher = more fake) for every method."""
        bs, bt = self.bank_s.names, self.bank_t.names
        es = lambda n: en["es"][:, bs.index(n)]
        et_raw = lambda n: en["et"][:, bt.index(n)]

        def lt(n):  # temporal log-energy; clips with no valid step get 0 (as in Step1_full)
            v = et_raw(n)
            return np.where(np.isfinite(v), np.log(np.maximum(v, EPS)), 0.0)

        S = {"B0": -en["b0"],
             "Step1_wN": 0.5 * np.log(es("wN") + EPS) + 0.5 * lt("wN"),
             "Uniform_log": 0.5 * np.log(es("uniform") + EPS) + 0.5 * lt("uniform")}
        for c in self.cumvars:
            S[f"HardNB_{c}"] = 0.5 * np.log(es(f"hard{c}") + EPS) + 0.5 * lt(f"hard{c}")
            S[f"HardNBall_{c}"] = 0.5 * np.log(es(f"hardall{c}") + EPS) + 0.5 * lt(f"hardall{c}")
            S[f"SPE_{c}"] = 0.5 * np.log(es(f"spe{c}") + EPS) + 0.5 * lt(f"spe{c}")
            S[f"SPErel_{c}"] = 0.5 * np.log(es(f"spe{c}") / (es("total") + EPS) + EPS) + 0.5 * lt(f"spe{c}")
        # branch-level diagnostics
        S["spat_wN"], S["temp_wN"] = np.log(es("wN") + EPS), lt("wN")
        S["spat_SPE_0.99"], S["temp_SPE_0.99"] = np.log(es("spe0.99") + EPS), lt("spe0.99")
        S["spat_HardNB_0.99"], S["temp_HardNB_0.99"] = np.log(es("hard0.99") + EPS), lt("hard0.99")
        return S


# ----------------------------------------------------------------------------- metrics

try:
    from scipy.stats import rankdata as _ranks  # average ranks for ties
except ImportError:  # pragma: no cover
    def _ranks(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
        return r


def auroc(fake: np.ndarray, real: np.ndarray) -> float:
    s = np.concatenate([fake, real])
    r = _ranks(s)
    n1, n0 = len(fake), len(real)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ap_fake(fake, real) -> float:
    s = np.concatenate([fake, real]); y = np.concatenate([np.ones(len(fake)), np.zeros(len(real))])
    o = np.argsort(-s, kind="mergesort"); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def recall_at_fpr(fake, real, fpr) -> float:
    thr = np.quantile(real, 1 - fpr)
    return float((fake > thr).mean())


def paired_bootstrap_delta(fakes: List[np.ndarray], reals: List[np.ndarray], fakes_ref: List[np.ndarray],
                           reals_ref: List[np.ndarray], n_boot=1000, seed=0):
    """Macro-AUROC difference (method - ref) over generators, clip-level paired bootstrap. Returns (mean, lo, hi, p)."""
    rng = np.random.default_rng(seed)
    deltas = np.zeros(n_boot)
    for b in range(n_boot):
        d = []
        for f, r, fr, rr in zip(fakes, reals, fakes_ref, reals_ref):
            i = rng.integers(0, len(f), len(f)); j = rng.integers(0, len(r), len(r))
            d.append(auroc(f[i], r[j]) - auroc(fr[i], rr[j]))
        deltas[b] = np.mean(d)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return float(deltas.mean()), float(lo), float(hi), float(max(p, 1.0 / n_boot))
