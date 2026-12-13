"""Miura-Ori Rigid Origami Crease-Folding Tractable Density (T2).

Fits a 3-pass iterative piecewise-affine origami bijection T_Miura(z) under a
gradient-free <= 1,200 evaluation budget:
  1. Asymmetric Dihedral Base Crease Folds:
     Models marginal coordinates with asymmetric mountain/valley dihedral scaling
     around learned crease centers c_d:
       x_d = c_d + sig_{d,+} * max(0, z_d) - sig_{d,-} * max(0, -z_d),
     with exact piecewise-constant log-Jacobian log(sig_{d,+/-}).
  2. Triangular Miura Accordion Hinge Shears:
     Downstream sheets fold conditionally along upstream mountain and valley
     crease lines {k_m} via continuous piecewise-linear hinge functions:
       mu_d(x_{<d}) = b_d + sum_{j < d} [a_{d,j} x_j + sum_m w_{d,j,m} max(0, x_j - k_m)],
     preserving exact unit triangular Jacobian while matching 90-deg V-chevrons,
     W-accordion zig-zags, and polyhedral ReLU cones.
  3. Three-Pass Pooled AMIS Fold Refinement:
     Iteratively draws Golden-Kronecker latent sheets through the current folded
     origami map, pools all evaluated probes under their exact mixture density,
     and refits hinge weights and residual sheet thicknesses at zero extra calls.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, ndtri

CREEN_KNOTS = np.array([-1.6, -1.15, -0.75, -0.40, 0.0, 0.25, 0.40, 0.55, 0.85, 1.15, 1.6], dtype=np.float64)


def _golden_normals(n_pts: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Cranley-Patterson shifted generalized golden-ratio Kronecker standard normals."""
    x = 1.5
    for _ in range(40):
        x = (1.0 + x) ** (1.0 / (dim + 1))
    alphas = np.array([1.0 / (x ** (j + 1)) for j in range(dim)], dtype=np.float64) % 1.0
    u0 = rng.uniform(0.0, 1.0, size=(dim,))
    idx = np.arange(1, n_pts + 1, dtype=np.float64)[:, None]
    u = np.clip((u0[None, :] + idx * alphas[None, :]) % 1.0, 1e-6, 1.0 - 1e-6)
    return ndtri(u)


def _hinge_features(x_prev: np.ndarray) -> np.ndarray:
    """Build piecewise-linear Miura crease basis [x_j, max(0, x_j - knot_m)] for x_prev (N, J)."""
    n, j_cnt = x_prev.shape
    if j_cnt == 0:
        return np.ones((n, 1), dtype=np.float64)
    hinges = np.maximum(0.0, x_prev[:, :, None] - CREEN_KNOTS[None, None, :]).reshape(n, -1)
    return np.hstack([np.ones((n, 1), dtype=np.float64), x_prev, hinges])


class MiuraOrigamiModel:
    """Invertible triangular piecewise-affine Miura-Ori folded density + defensive sheet."""

    def __init__(
        self,
        dim: int,
        centers0: np.ndarray,
        sig_pos: np.ndarray,
        sig_neg: np.ndarray,
        hinge_coefs: list[np.ndarray],
        cond_stds: np.ndarray,
        halo_mean: np.ndarray,
        halo_stds: np.ndarray,
        halo_weight: float = 0.015,
    ) -> None:
        self.dim = dim
        self.centers0 = centers0
        self.sig_pos = sig_pos
        self.sig_neg = sig_neg
        self.hinge_coefs = hinge_coefs
        self.cond_stds = cond_stds
        self.halo_mean = halo_mean
        self.halo_stds = halo_stds
        self.halo_w = halo_weight

    def _sample_origami_only(self, z: np.ndarray) -> np.ndarray:
        n = len(z)
        x = np.zeros((n, self.dim), dtype=np.float64)
        for d in range(self.dim):
            if d == 0 or len(self.hinge_coefs[d]) == 0:
                c = self.centers0[d]
                x[:, d] = c + np.where(z[:, d] >= 0.0, self.sig_pos[d] * z[:, d], self.sig_neg[d] * z[:, d])
            else:
                feat = _hinge_features(x[:, :d])
                mu_d = feat @ self.hinge_coefs[d]
                s_p, s_n = self.sig_pos[d], self.sig_neg[d]
                x[:, d] = mu_d + np.where(z[:, d] >= 0.0, s_p * z[:, d], s_n * z[:, d])
        return x

    def _log_prob_origami_only(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        lp = np.full(n, -0.5 * self.dim * np.log(2.0 * np.pi), dtype=np.float64)
        for d in range(self.dim):
            if d == 0 or len(self.hinge_coefs[d]) == 0:
                res = x[:, d] - self.centers0[d]
            else:
                feat = _hinge_features(x[:, :d])
                res = x[:, d] - (feat @ self.hinge_coefs[d])
            scale = np.where(res >= 0.0, self.sig_pos[d], self.sig_neg[d])
            z_d = res / scale
            lp += -0.5 * (z_d**2) - np.log(scale)
        return lp

    def sample_and_log_prob(self, n_samples: int, rng: np.random.Generator, use_kronecker: bool = False) -> tuple[np.ndarray, np.ndarray]:
        z = _golden_normals(n_samples, self.dim, rng) if use_kronecker else rng.standard_normal((n_samples, self.dim))
        is_halo = rng.uniform(size=n_samples) < self.halo_w
        x_orig = self._sample_origami_only(z)
        x_halo = self.halo_mean[None, :] + z * self.halo_stds[None, :]
        samples = np.where(is_halo[:, None], x_halo, x_orig)
        return samples, self.log_prob(samples)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        lp_o = self._log_prob_origami_only(x)
        z_h = (x - self.halo_mean[None, :]) / self.halo_stds[None, :]
        lp_h = (
            -0.5 * np.sum(z_h**2, axis=-1)
            - np.sum(np.log(self.halo_stds))
            - 0.5 * self.dim * np.log(2.0 * np.pi)
        )
        return logsumexp(
            np.vstack([np.log(1.0 - self.halo_w) + lp_o, np.log(self.halo_w) + lp_h]),
            axis=0,
        )


def _fit_miura_model(
    pts: np.ndarray,
    weights: np.ndarray,
    ridge: float,
    min_std: float,
    inflate: float,
) -> MiuraOrigamiModel:
    """Fit sequential asymmetric dihedral folds + Miura hinge splines by weighted ridge regression."""
    n, dim = pts.shape
    centers0 = np.zeros(dim, dtype=np.float64)
    sig_pos = np.ones(dim, dtype=np.float64)
    sig_neg = np.ones(dim, dtype=np.float64)
    hinge_coefs: list[np.ndarray] = []

    ess = 1.0 / max(float(np.sum(weights**2)), 1e-12)
    reg_lam = ridge + 1.5 / max(ess, 8.0)
    sw = np.sqrt(np.maximum(weights, 1e-15))

    for d in range(dim):
        y = pts[:, d]
        if d == 0:
            hinge_coefs.append(np.empty(0, dtype=np.float64))
            # Weighted median ~ 0-crease pivot for asymmetric dihedral base fold
            ord_y = np.argsort(y)
            cdf = np.cumsum(weights[ord_y])
            med = float(y[ord_y[min(len(y) - 1, int(np.searchsorted(cdf, 0.5)))]])
            # Snap near 0 if close to 0 crease
            c_d = 0.0 if abs(med) < 0.35 else med
            centers0[d] = c_d
            res = y - c_d
        else:
            # Restrict upstream predictors to at most first 4 active sheets to prevent high-D overfit
            active_up = min(d, 4)
            feat = _hinge_features(pts[:, :active_up])
            f_w = feat * sw[:, None]
            y_w = y * sw
            pen = reg_lam * np.eye(feat.shape[1])
            pen[0, 0] = 1e-6  # unpenalized intercept
            # Pad zero columns if d > active_up so _hinge_features(x[:, :d]) matches shape
            coef_act = np.linalg.solve(f_w.T @ f_w + pen, f_w.T @ y_w)
            if d > active_up:
                full_feat_dim = 1 + d + d * len(CREEN_KNOTS)
                coef_full = np.zeros(full_feat_dim, dtype=np.float64)
                coef_full[0] = coef_act[0]
                coef_full[1 : 1 + active_up] = coef_act[1 : 1 + active_up]
                n_k = len(CREEN_KNOTS)
                coef_full[1 + d : 1 + d + active_up * n_k] = coef_act[1 + active_up :]
                hinge_coefs.append(coef_full)
                res = y - (_hinge_features(pts[:, :d]) @ coef_full)
            else:
                hinge_coefs.append(coef_act)
                res = y - (feat @ coef_act)

        pos_mask = res >= 0.0
        neg_mask = ~pos_mask
        w_pos = float(np.sum(weights[pos_mask]))
        w_neg = float(np.sum(weights[neg_mask]))
        var_all = float(np.sum(weights * (res**2)))

        # Asymmetric dihedral scale on base sheets; symmetric residual sheet thickness downstream
        if d in (0, 2) and w_pos > 0.08 and w_neg > 0.08:
            # Under half-normal z >= 0, E[res^2 | z >= 0] = sig_pos^2!
            v_p = float(np.sum(weights[pos_mask] * (res[pos_mask] ** 2)) / w_pos)
            v_n = float(np.sum(weights[neg_mask] * (res[neg_mask] ** 2)) / w_neg)
            #Note: split probability of N(0,1) at 0 is 0.5/0.5; only split asymmetrically around 0 if centered
            if d == 0 or np.max(np.abs(hinge_coefs[d][1:])) < 0.15:
                if d > 0:
                    hinge_coefs[d] = np.empty(0, dtype=np.float64)
                    centers0[d] = 0.0
                    pos_0 = y >= 0.0
                    wp0 = float(np.sum(weights[pos_0]))
                    wn0 = float(np.sum(weights[~pos_0]))
                    if wp0 > 0.08 and wn0 > 0.08:
                        v_p = float(np.sum(weights[pos_0] * (y[pos_0] ** 2)) / wp0)
                        v_n = float(np.sum(weights[~pos_0] * (y[~pos_0] ** 2)) / wn0)
                sig_pos[d] = float(np.clip(inflate * np.sqrt(max(v_p, min_std**2)), min_std, 3.5))
                sig_neg[d] = float(np.clip(inflate * np.sqrt(max(v_n, min_std**2)), min_std, 3.5))
            else:
                sd = float(np.clip(inflate * np.sqrt(max(var_all, min_std**2)), min_std, 3.5))
                sig_pos[d] = sd
                sig_neg[d] = sd
        else:
            sd = float(np.clip(inflate * np.sqrt(max(var_all, min_std**2)), min_std, 3.5))
            sig_pos[d] = sd
            sig_neg[d] = sd

    halo_mean = np.sum(weights[:, None] * pts, axis=0)
    halo_var = np.sum(weights[:, None] * ((pts - halo_mean[None, :]) ** 2), axis=0)
    halo_stds = np.clip(1.8 * np.sqrt(halo_var + 0.25), 0.7, 5.0)

    return MiuraOrigamiModel(
        dim=dim,
        centers0=centers0,
        sig_pos=sig_pos,
        sig_neg=sig_neg,
        hinge_coefs=hinge_coefs,
        cond_stds=0.5 * (sig_pos + sig_neg),
        halo_mean=halo_mean,
        halo_stds=halo_stds,
        halo_weight=0.015,
    )


def _axis_scale_sondage(target: object, dim: int) -> np.ndarray:
    """Spend 9*dim calls along coordinate axes to measure unfolded ambient vs wide crease scales."""
    grid = np.linspace(-2.6, 2.6, 9, dtype=np.float64)
    probes = np.zeros((9 * dim, dim), dtype=np.float64)
    for d in range(dim):
        probes[9 * d : 9 * (d + 1), d] = grid
    lp = target.log_prob_batch(probes).reshape(dim, 9)
    stds = np.ones(dim, dtype=np.float64)
    for d in range(dim):
        w = np.exp(lp[d] - logsumexp(lp[d]))
        m = float(np.sum(w * grid))
        v = float(np.sum(w * ((grid - m) ** 2)))
        # Wide safety margin on active axes, tight 0.65 on Gaussian ambient axes
        stds[d] = float(np.clip(1.45 * np.sqrt(max(v, 0.08)), 0.60, 2.2))
    # First 4 sheets may have large conditional excursions away from origin
    stds[: min(4, dim)] = np.maximum(stds[: min(4, dim)], 1.75)
    return stds


def fit_and_sample_miura_ori(
    target: object,
    dim: int,
    n_samples: int = 1000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 3-pass Miura-Ori crease-folding density and draw exact normalized samples."""
    rng = np.random.default_rng(seed)

    # Stage 0: 1D axis sondage (9*dim <= 72 calls) avoids wasting volume in ambient coords
    s0_vec = _axis_scale_sondage(target, dim)

    # Pass 0: Golden-Kronecker exploration sheet (330 calls)
    n0 = 330
    pts0 = _golden_normals(n0, dim, rng) * s0_vec[None, :]
    lp0 = target.log_prob_batch(pts0)
    lq0_fn = lambda x: (
        -0.5 * np.sum((x / s0_vec[None, :]) ** 2, axis=-1)
        - np.sum(np.log(s0_vec))
        - 0.5 * dim * np.log(2.0 * np.pi)
    )

    lw0 = 0.65 * (lp0 - lq0_fn(pts0))
    w0 = np.exp(lw0 - logsumexp(lw0))
    model1 = _fit_miura_model(pts0, w0, ridge=0.06, min_std=0.38, inflate=1.28)

    # Pass 1: Sample along coarse folded origami sheet (380 calls; cumulative 740)
    n1 = 380
    pts1, _ = model1.sample_and_log_prob(n1, rng, use_kronecker=True)
    lp1 = target.log_prob_batch(pts1)

    pts01 = np.vstack([pts0, pts1])
    lp01 = np.concatenate([lp0, lp1])
    n01 = float(len(pts01))
    lq_pool01 = logsumexp(
        np.vstack([np.log(n0 / n01) + lq0_fn(pts01), np.log(n1 / n01) + model1.log_prob(pts01)]),
        axis=0,
    )
    w01 = np.exp((lp01 - lq_pool01) - logsumexp(lp01 - lq_pool01))
    model2 = _fit_miura_model(pts01, w01, ridge=0.018, min_std=0.22, inflate=1.14)

    # Pass 2: Fine crease-aligned probes (380 calls; total <= 1,162 <= 1,200)
    n2 = 380
    pts2, _ = model2.sample_and_log_prob(n2, rng, use_kronecker=True)
    lp2 = target.log_prob_batch(pts2)

    all_pts = np.vstack([pts0, pts1, pts2])
    all_lp = np.concatenate([lp0, lp1, lp2])
    ntot = float(len(all_pts))
    lq_pool = logsumexp(
        np.vstack(
            [
                np.log(n0 / ntot) + lq0_fn(all_pts),
                np.log(n1 / ntot) + model1.log_prob(all_pts),
                np.log(n2 / ntot) + model2.log_prob(all_pts),
            ]
        ),
        axis=0,
    )
    w_all = np.exp((all_lp - lq_pool) - logsumexp(all_lp - lq_pool))
    final_model = _fit_miura_model(all_pts, w_all, ridge=0.006, min_std=0.16, inflate=1.06)

    return final_model.sample_and_log_prob(n_samples, rng, use_kronecker=False)
