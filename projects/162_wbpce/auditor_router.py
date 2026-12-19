"""Stage-4 entry gate: certify the compiled proposal or escalate to the SIMD polish."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from fermi_stein import stein_kernel

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared.metrics import pareto_khat as pareto_khat_shared  # noqa: E402,F401


def _gpdfit(x, prior_n=10, prior_k=0.5):
    """Zhang-Stephens GPD fit as in the reference PSIS code (loo / ArviZ).

    k is evaluated at the posterior-mean theta and shrunk towards 0.5 by a weakly
    informative prior worth ``prior_n`` observations.
    """
    n = x.size
    m = 30 + int(np.sqrt(n))
    q25 = x[int(n / 4 + 0.5) - 1]
    b = 1.0 / x[-1] + (1.0 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))) / (3.0 * q25)
    k = np.log1p(-b[:, None] * x[None, :]).mean(axis=1)
    len_scale = n * (np.log(-(b / k)) - k - 1.0)
    w = 1.0 / np.exp(len_scale - len_scale[:, None]).sum(axis=1)
    keep = w >= 10 * np.finfo(float).eps
    w, b = w[keep] / w[keep].sum(), b[keep]
    b_post = np.sum(b * w)
    k_post = np.log1p(-b_post * x).mean()
    return (n * k_post + prior_n * prior_k) / (n + prior_n)


def pareto_khat(log_weights):
    """PSIS k-hat (Vehtari et al. 2024) on the upper tail of the importance weights."""
    lw = np.asarray(log_weights, float).ravel()
    if not np.all(np.isfinite(lw)):
        return float("inf")
    s = lw.size
    m_tail = int(min(np.ceil(3 * np.sqrt(s)), s // 5))
    srt = np.sort(lw)
    cutoff = srt[-m_tail - 1]
    tail = np.exp(srt[-m_tail:] - srt[-1])
    x = tail - np.exp(cutoff - srt[-1])
    x = x[x > 0]
    if x.size < 5:
        return float("inf")
    return float(_gpdfit(np.sort(x)))


def ksd_ratio(U, G, logw, sig, n_pts, rng):
    """Weighted KSD^2 over its diagonal part on a random subset of the draws.

    For exact draws the off-diagonal Stein-kernel terms average to zero, so the ratio
    sits near 1; systematic bias in the weighted cloud drives it up.
    """
    idx = rng.choice(U.shape[0], size=min(n_pts, U.shape[0]), replace=False)
    w = np.exp(logw[idx] - logsumexp(logw[idx]))
    K = stein_kernel(U[idx], G[idx], sig, np.sqrt(U.shape[1]))
    return float((w @ K @ w) / max(np.sum(w**2 * np.diag(K)), 1e-300))


def gate(U, G, logw, sig, rng, khat_max=0.5, ksd_ratio_max=5.0, ksd_points=256):
    """Return (passed, k_hat, ksd_ratio). The gate judges every draw it would return."""
    k_hat = float(pareto_khat(logw))
    ksd = ksd_ratio(U, G, logw, sig, ksd_points, rng)
    return (k_hat <= khat_max and ksd <= ksd_ratio_max), k_hat, ksd
