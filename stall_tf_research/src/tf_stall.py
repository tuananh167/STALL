"""
TF-STALL: Tangent-Fiber Conditional Normal-Bundle STALL
=======================================================
A STALL-centered, 100% training-free, single-video inductive improvement built directly
on STALL's frozen DINOv3 ViT-L/16 embeddings and STALL's real-only whitening (mu, W, mu_Delta, W_Delta).

Zero extra backbones (no V-JEPA 2, SigLIP, CLIP, optical flow, LLM).
Zero fake labels, zero supervised layers, zero test-time batch adaptation.
Always outputs BOTH exact S_STALL(X) and S_TF_STALL(X) side by side (direction: HIGHER_IS_REAL).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import torch


@dataclass
class SpectralSplit:
    mu: np.ndarray        # [D] float32
    W: np.ndarray         # [D, D_out] float32
    w_N: np.ndarray       # [D_out] float32  non-degenerate normal-bundle weights (sum = 1)
    w_T: np.ndarray       # [D_out] float32  tangent-head weights (sum = 1)
    lam: np.ndarray       # [D_out] float32  reconstructed eigenvalues
    k_cliff: int          # tail numerical cliff cutoff
    k_head: int           # tangent base dimension (90% CumVar)


def decompose_stall_whitening(
    mu: np.ndarray,
    W: np.ndarray,
    cum_var_head: float = 0.90,
    cum_var_normal: float = 0.99,
    transition_width: float = 0.15,
    cliff_ratio: float = 2.0,
    cliff_rel_floor: float = 1e-5,
    cliff_tail_min_frac: float = 0.90,
    cliff_tail_min_cumvar: float = 0.995,
    floor_margin: float = 1.5,
) -> SpectralSplit:
    """
    Analytically recover eigenvalues lam_k = 1 / ||W[:, k]||_2^2 from STALL's own whitening matrix W
    and partition the whitened coordinates into:
      - Base Tangent Subspace T (PC 0..k_head-1)
      - Non-Degenerate Normal Bundle N (smooth band-pass above cum_var_normal, below tail cliff)
      - Degenerate Numerical Floor E (k >= k_cliff, zero weight)
    Tail-only cliff search prevents leading-PC eigengaps from ever triggering k_cliff = 0.
    """
    W64 = np.asarray(W, dtype=np.float64)
    D_out = W64.shape[1]
    col_norms = np.linalg.norm(W64, axis=0)
    lam = 1.0 / np.maximum(col_norms ** 2, 1e-18)

    cum_full = np.cumsum(lam) / np.sum(lam)
    ratios = lam[:-1] / np.maximum(lam[1:], 1e-18)
    rel_next = lam[1:] / lam[0]

    tail_start = max(2, int(np.floor(cliff_tail_min_frac * D_out)))
    in_tail = (np.arange(D_out - 1) >= tail_start) | (cum_full[:-1] >= cliff_tail_min_cumvar)
    cliffs = np.where(in_tail & ((ratios > cliff_ratio) | (rel_next < cliff_rel_floor)))[0]
    if len(cliffs) > 0:
        c0 = int(cliffs[0])
        k_cliff = c0 if (lam[c0] / lam[0] < cliff_rel_floor) else (c0 + 1)
        k_cliff = max(2, min(k_cliff, D_out))
    else:
        k_cliff = D_out

    lam_nd = lam[:k_cliff]
    lam_floor = float(lam_nd[-1])
    cum_nd = np.cumsum(lam_nd) / np.sum(lam_nd)

    k_head = int(np.searchsorted(cum_nd, cum_var_head)) + 1
    k_head = max(1, min(k_head, k_cliff - 1))

    log_rem = np.log10(np.maximum(1.0 - cum_nd, 1e-6))
    log_thr = np.log10(max(1.0 - cum_var_normal, 1e-6))
    gate_hp = 1.0 / (1.0 + np.exp(np.clip((log_rem - log_thr) / transition_width, -40.0, 40.0)))
    gate_fl = (lam_nd ** 4) / (lam_nd ** 4 + (floor_margin * lam_floor) ** 4)

    w_N = np.zeros(D_out, dtype=np.float64)
    raw = gate_hp * gate_fl
    if raw.sum() <= 1e-18:
        raw = np.zeros(k_cliff, dtype=np.float64)
        raw[k_head:] = 1.0
    w_N[:k_cliff] = raw / raw.sum()

    w_T = np.zeros(D_out, dtype=np.float64)
    w_T[:k_head] = 1.0 / k_head

    return SpectralSplit(
        mu=np.asarray(mu, dtype=np.float32),
        W=np.asarray(W, dtype=np.float32),
        w_N=w_N.astype(np.float32),
        w_T=w_T.astype(np.float32),
        lam=lam.astype(np.float32),
        k_cliff=k_cliff,
        k_head=k_head,
    )


@dataclass
class TFSTALLCalibration:
    spat: SpectralSplit
    temp: SpectralSplit
    # Real-only Tangent-Fiber Manifold Bank (from disjoint real calibration clips)
    ref_h_unit: np.ndarray      # [N_cal, k_head] float32 unit tangent vectors on S^{k_head - 1}
    ref_n_bar: np.ndarray       # [N_cal, D_s] float32 weighted normal coordinates u_bar * sqrt(w_N)
    ref_s_temp: np.ndarray      # [N_cal] float32 real temporal scores per calibration clip
    ref_s_tan: np.ndarray       # [N_cal] float32 real tangent-motion scores per calibration clip
    # Scalar real-only thresholds & robust standardization stats
    K_nn: int
    kappa: float                # von Mises-Fisher concentration on S^{k_head - 1}
    tau_v: float                # 0.5 * median_real(E_var^N)
    theta_cut: float            # Q_0.995^real(||du_t^T||^2)
    med: Dict[str, float]
    mad: Dict[str, float]
    # Exact official STALL B0 sorted calibration arrays
    b0_calib_spat_sorted: np.ndarray
    b0_calib_temp_sorted: np.ndarray


class TFSTALL:
    """
    Tangent-Fiber Conditional Normal-Bundle STALL (TF-STALL).

    Score polarity: HIGHER_IS_REAL.
    Always outputs BOTH exact `S_STALL` (`B0_stall`) and `S_TF_STALL` (`TF_STALL`).
    """

    def __init__(
        self,
        calib: TFSTALLCalibration,
        eps: float = 1e-8,
        device: str = "cpu",
    ):
        self.calib = calib
        self.eps = float(eps)
        self.device = torch.device(device)

        self.mu_s = torch.from_numpy(calib.spat.mu).to(self.device)
        self.W_s = torch.from_numpy(calib.spat.W).to(self.device)
        self.wN_s = torch.from_numpy(calib.spat.w_N).to(self.device)
        self.sqrt_wN_s = torch.sqrt(self.wN_s)
        self.wT_s = torch.from_numpy(calib.spat.w_T).to(self.device)
        self.kc_s = calib.spat.k_cliff
        self.kh_s = calib.spat.k_head

        self.mu_t = torch.from_numpy(calib.temp.mu).to(self.device)
        self.W_t = torch.from_numpy(calib.temp.W).to(self.device)
        self.wN_t = torch.from_numpy(calib.temp.w_N).to(self.device)

        self.ref_h_unit = torch.from_numpy(calib.ref_h_unit).to(self.device)
        self.ref_n_bar = torch.from_numpy(calib.ref_n_bar).to(self.device)
        self.ref_s_temp = torch.from_numpy(calib.ref_s_temp).to(self.device)
        self.ref_s_tan = torch.from_numpy(calib.ref_s_tan).to(self.device)

    @classmethod
    @torch.no_grad()
    def fit_from_real_clips(
        cls,
        stall_params: Dict[str, np.ndarray],
        X_real_cal: np.ndarray,
        K_nn: int = 30,
        kappa: float = 10.0,
        tau_v_factor: float = 0.5,
        cut_quantile: float = 0.995,
        eps: float = 1e-8,
        chunk_size: int = 1024,
        device: str = "cpu",
    ) -> "TFSTALL":
        """
        Build TF-STALL strictly from official STALL whitening params + disjoint real calibration clips.
        ZERO fake labels, ZERO test data. Uses leave-one-out self-exclusion when estimating
        calibration medians/MADs on X_real_cal so reference stats are unbiased.
        """
        dev = torch.device(device)
        spat = decompose_stall_whitening(stall_params["mu_spat"], stall_params["W_spat"])
        temp = decompose_stall_whitening(stall_params["mu_temp"], stall_params["W_temp"])

        mu_s = torch.from_numpy(spat.mu).to(dev)
        W_s = torch.from_numpy(spat.W).to(dev)
        wN_s = torch.from_numpy(spat.w_N).to(dev)
        sqrt_wN_s = torch.sqrt(wN_s)
        wT_s = torch.from_numpy(spat.w_T).to(dev)
        kc_s, kh_s = spat.k_cliff, spat.k_head

        mu_t = torch.from_numpy(temp.mu).to(dev)
        W_t = torch.from_numpy(temp.W).to(dev)
        wN_t = torch.from_numpy(temp.w_N).to(dev)

        ref_h_list, ref_n_list, E_vars, tan_jumps = [], [], [], []
        for i in range(0, len(X_real_cal), chunk_size):
            E = torch.from_numpy(np.ascontiguousarray(X_real_cal[i : i + chunk_size], dtype=np.float32)).to(dev)
            U = torch.matmul(E - mu_s, W_s)
            ub = U.mean(dim=1)
            uc = U - ub.unsqueeze(1)
            h = ub[:, :kh_s]
            h_unit = h / (torch.linalg.norm(h, dim=-1, keepdim=True) + eps)
            ref_h_list.append(h_unit.cpu().numpy())
            ref_n_list.append((ub * sqrt_wN_s).cpu().numpy())
            E_vars.append(((uc.pow(2).mean(dim=1)) * wN_s).sum(dim=-1).cpu().numpy())
            du = U[:, 1:, :] - U[:, :-1, :]
            tan_jumps.append((du.pow(2) * wT_s).sum(dim=-1).cpu().numpy().reshape(-1))

        ref_h_unit = np.concatenate(ref_h_list, axis=0).astype(np.float32)
        ref_n_bar = np.concatenate(ref_n_list, axis=0).astype(np.float32)
        tau_v = max(float(tau_v_factor * np.median(np.concatenate(E_vars))), 1e-4)
        theta_cut = float(np.quantile(np.concatenate(tan_jumps), cut_quantile))

        # Pass 1: compute cut-gated s_temp and s_tan on real calibration clips
        ref_st_list, ref_stan_list = [], []
        for i in range(0, len(X_real_cal), chunk_size):
            E = torch.from_numpy(np.ascontiguousarray(X_real_cal[i : i + chunk_size], dtype=np.float32)).to(dev)
            U = torch.matmul(E - mu_s, W_s)
            de = E[:, 1:, :] - E[:, :-1, :]
            dn = torch.linalg.norm(de, dim=-1)
            zmask = dn <= 1e-6
            de_u = de / torch.where(zmask, torch.ones_like(dn), dn).unsqueeze(-1)
            Z = torch.matmul(de_u - mu_t, W_t)
            du = U[:, 1:, :] - U[:, :-1, :]
            valid = (~zmask) & ((du.pow(2) * wT_s).sum(dim=-1) <= theta_cut)
            et_N = (Z.pow(2) * wN_t).sum(dim=-1)
            en_du = (du.pow(2) * wN_s).sum(dim=-1)
            et_du = du[:, :, :kc_s].pow(2).mean(dim=-1) + eps
            neg_inf = torch.tensor(-float("inf"), device=dev, dtype=et_N.dtype)
            et_m = torch.where(valid, et_N, neg_inf).max(dim=1).values
            tr_m = torch.where(valid, en_du / et_du, neg_inf).max(dim=1).values
            has_v = valid.any(dim=1)
            ref_st_list.append(torch.where(has_v, -torch.log(torch.clamp(et_m, min=eps)), torch.zeros_like(et_m)).cpu().numpy())
            ref_stan_list.append(torch.where(has_v, -torch.log(torch.clamp(tr_m, min=eps)), torch.zeros_like(tr_m)).cpu().numpy())

        ref_s_temp = np.concatenate(ref_st_list).astype(np.float32)
        ref_s_tan = np.concatenate(ref_stan_list).astype(np.float32)

        b0_s = np.sort(np.max(stall_params["calib_ll_spat"], axis=1))
        b0_t = np.sort(np.min(stall_params["calib_ll_temp"], axis=1))

        # Construct temporary model to run leave-one-out real calibration for med & mad
        K_eff = min(int(K_nn), max(1, len(X_real_cal) - 1))
        tmp_cal = TFSTALLCalibration(
            spat=spat, temp=temp,
            ref_h_unit=ref_h_unit, ref_n_bar=ref_n_bar,
            ref_s_temp=ref_s_temp, ref_s_tan=ref_s_tan,
            K_nn=K_eff, kappa=float(kappa), tau_v=tau_v, theta_cut=theta_cut,
            med={}, mad={},
            b0_calib_spat_sorted=b0_s, b0_calib_temp_sorted=b0_t,
        )
        tmp_model = cls(tmp_cal, eps=eps, device=device)
        raw_cal = tmp_model._score_raw(X_real_cal, exclude_self=True, chunk_size=chunk_size)

        med, mad = {}, {}
        for k, arr in raw_cal.items():
            if k.startswith("s_"):
                m = float(np.median(arr))
                med[k] = m
                mad[k] = float(np.median(np.abs(arr - m)))

        final_cal = TFSTALLCalibration(
            spat=spat, temp=temp,
            ref_h_unit=ref_h_unit, ref_n_bar=ref_n_bar,
            ref_s_temp=ref_s_temp, ref_s_tan=ref_s_tan,
            K_nn=K_eff, kappa=float(kappa), tau_v=tau_v, theta_cut=theta_cut,
            med=med, mad=mad,
            b0_calib_spat_sorted=b0_s, b0_calib_temp_sorted=b0_t,
        )
        return cls(final_cal, eps=eps, device=device)

    @torch.no_grad()
    def _score_raw(
        self,
        embs_np: np.ndarray,
        exclude_self: bool = False,
        disable_cutgate: bool = False,
        chunk_size: int = 1024,
    ) -> Dict[str, np.ndarray]:
        eps = self.eps
        K_nn = self.calib.K_nn
        kappa = self.calib.kappa
        tau_v = self.calib.tau_v
        theta_cut = float("inf") if disable_cutgate else self.calib.theta_cut
        neutral_temp = self.calib.med.get("s_temp", 0.0)
        neutral_tan = self.calib.med.get("s_tan", 0.0)

        out: Dict[str, list] = {}
        for i in range(0, len(embs_np), chunk_size):
            E = torch.from_numpy(np.ascontiguousarray(embs_np[i : i + chunk_size], dtype=np.float32)).to(self.device)
            B, T, D = E.shape

            # 1. Exact STALL Whitened Spatial & Temporal Representations
            U = torch.matmul(E - self.mu_s, self.W_s)                     # [B, T, D]
            u_bar = U.mean(dim=1)                                         # [B, D]
            u_cen = U - u_bar.unsqueeze(1)                                # [B, T, D]

            de = E[:, 1:, :] - E[:, :-1, :]                               # [B, T-1, D]
            dn = torch.linalg.norm(de, dim=-1)                            # [B, T-1]
            zmask = dn <= 1e-6
            de_u = de / torch.where(zmask, torch.ones_like(dn), dn).unsqueeze(-1)
            Z = torch.matmul(de_u - self.mu_t, self.W_t)                  # [B, T-1, D_t]

            # 2. Exact Bit-Faithful Official STALL Baseline S_STALL(X)
            D_s, D_t = U.shape[-1], Z.shape[-1]
            spat_ll = -0.5 * (D_s * np.log(2.0 * np.pi) + (U.double() ** 2).sum(dim=-1))
            temp_ll = -0.5 * (D_t * np.log(2.0 * np.pi) + (Z.double() ** 2).sum(dim=-1))
            pos_inf = torch.tensor(float("inf"), device=self.device, dtype=torch.float64)
            temp_ll = torch.where(zmask, pos_inf, temp_ll)
            spat_agg = spat_ll.max(dim=1).values.cpu().numpy()
            temp_agg = temp_ll.min(dim=1).values.cpu().numpy()
            p_s = np.searchsorted(self.calib.b0_calib_spat_sorted, spat_agg, side="right") / len(self.calib.b0_calib_spat_sorted)
            p_t = np.searchsorted(self.calib.b0_calib_temp_sorted, temp_agg, side="right") / len(self.calib.b0_calib_temp_sorted)
            b0 = 0.5 * (p_s + p_t)

            # 3. vMF Local Tangent-Fiber Kernel on S^{k_head - 1}
            h = u_bar[:, : self.kh_s]
            h_unit = h / (torch.linalg.norm(h, dim=-1, keepdim=True) + eps)
            sim = h_unit @ self.ref_h_unit.T                              # [B, N_cal]
            if exclude_self:
                r = torch.arange(B, device=self.device)
                sim[r, r + i] = -float("inf")
            top_sim, nn_idx = sim.topk(K_nn, dim=1, largest=True)         # [B, K]
            alpha = torch.softmax(top_sim * kappa, dim=1)                 # [B, K]

            # Spatial conditional fiber center in Normal Bundle
            local_n_mu = (self.ref_n_bar[nn_idx] * alpha.unsqueeze(-1)).sum(dim=1)  # [B, D]
            n_bar = u_bar * self.sqrt_wN_s                                # [B, D]
            E_fiber = (n_bar - local_n_mu).pow(2).sum(dim=-1)             # [B]
            E_flat = n_bar.pow(2).sum(dim=-1)                             # [B] (ViM-style flat baseline)
            E_var = (u_cen.pow(2).mean(dim=1) * self.wN_s).sum(dim=-1)    # [B]
            E_tot = u_bar[:, : self.kc_s].pow(2).mean(dim=-1) + eps       # [B]

            s_fiber = -torch.log(E_fiber + eps)
            s_flat_nb = -torch.log(E_flat + eps)
            s_icc = -torch.log((E_fiber + eps) / (E_var + tau_v))
            s_nf = -torch.log(E_fiber / E_tot + eps)

            # 4. Tangent-Jump Cut-Gated Temporal & Spatial-Conditioned Temporal Fiber Residual
            du = U[:, 1:, :] - U[:, :-1, :]
            tan_jump = (du.pow(2) * self.wT_s).sum(dim=-1)
            cut_mask = tan_jump > theta_cut
            valid = (~zmask) & (~cut_mask)

            et_N = (Z.pow(2) * self.wN_t).sum(dim=-1)
            en_du = (du.pow(2) * self.wN_s).sum(dim=-1)
            et_du = du[:, :, : self.kc_s].pow(2).mean(dim=-1) + eps
            neg_inf = torch.tensor(-float("inf"), device=self.device, dtype=et_N.dtype)
            et_max = torch.where(valid, et_N, neg_inf).max(dim=1).values
            tr_max = torch.where(valid, en_du / et_du, neg_inf).max(dim=1).values
            has_v = valid.any(dim=1)

            s_temp = torch.where(has_v, -torch.log(torch.clamp(et_max, min=eps)), torch.full_like(et_max, neutral_temp))
            s_tan = torch.where(has_v, -torch.log(torch.clamp(tr_max, min=eps)), torch.full_like(tr_max, neutral_tan))

            # Cross-coupled spatial-tangent-conditioned temporal baselines (using exact same vMF kernel alpha!)
            mu_temp_local = (self.ref_s_temp[nn_idx] * alpha).sum(dim=1)
            mu_tan_local = (self.ref_s_tan[nn_idx] * alpha).sum(dim=1)
            s_temp_cond = s_temp - mu_temp_local
            s_tan_cond = s_tan - mu_tan_local

            batch_dict = {
                "B0_stall": b0.astype(np.float64),
                "B0_spat": p_s.astype(np.float64),
                "B0_temp": p_t.astype(np.float64),
                "n_cuts_gated": cut_mask.sum(dim=1).cpu().numpy().astype(np.int64),
                "n_static_steps": zmask.sum(dim=1).cpu().numpy().astype(np.int64),
                "s_flat_nb": s_flat_nb.cpu().numpy().astype(np.float64),
                "s_fiber": s_fiber.cpu().numpy().astype(np.float64),
                "s_icc": s_icc.cpu().numpy().astype(np.float64),
                "s_nf": s_nf.cpu().numpy().astype(np.float64),
                "s_temp": s_temp.cpu().numpy().astype(np.float64),
                "s_tan": s_tan.cpu().numpy().astype(np.float64),
                "s_temp_cond": s_temp_cond.cpu().numpy().astype(np.float64),
                "s_tan_cond": s_tan_cond.cpu().numpy().astype(np.float64),
            }
            for k, v in batch_dict.items():
                out.setdefault(k, []).append(v)

        return {k: np.concatenate(v) for k, v in out.items()}

    def score_batch(
        self,
        embs_np: np.ndarray,
        disable_cutgate: bool = False,
        chunk_size: int = 1024,
    ) -> Dict[str, np.ndarray]:
        """
        Score batch of [N, T, D] embeddings strictly independently (single-video inductive).
        Always outputs BOTH exact `B0_stall` (S_STALL) AND `TF_STALL` (S_improved),
        plus full ablation tracks.
        """
        raw = self._score_raw(embs_np, exclude_self=False, disable_cutgate=disable_cutgate, chunk_size=chunk_size)
        m, dm, eps = self.calib.med, self.calib.mad, self.eps
        z = {k: (raw[k] - m[k]) / (1.4826 * dm[k] + eps) for k in m}

        # Prior-art / Simple baseline (Flat Global Normal-Bundle — ViM-style on STALL space)
        p1_flat_nb = 0.5 * z["s_flat_nb"] + 0.5 * z["s_temp"]

        # TF-STALL Ablations
        tf_spat_only = z["s_fiber"]
        tf_no_cross = (2.0 * z["s_fiber"] + z["s_icc"] + z["s_nf"] + z["s_temp"] + z["s_tan"]) / 6.0
        tf_no_icc = (2.0 * z["s_fiber"] + z["s_nf"] + z["s_temp_cond"] + z["s_tan_cond"]) / 5.0
        # Full Unified TF-STALL (vMF Local Tangent-Fiber Spatial + Spatial-Conditioned Temporal Fiber)
        tf_full = (2.0 * z["s_fiber"] + z["s_icc"] + z["s_nf"] + z["s_temp_cond"] + z["s_tan_cond"]) / 6.0

        return {
            **raw,
            "P1_flat_nb_vim": p1_flat_nb,
            "A_tf_spat_only": tf_spat_only,
            "A_tf_no_cross": tf_no_cross,
            "A_tf_no_icc": tf_no_icc,
            "TF_STALL": tf_full,
        }
