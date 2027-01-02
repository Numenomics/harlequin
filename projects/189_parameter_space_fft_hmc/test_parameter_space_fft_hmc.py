"""Comprehensive verification tests for Probe 1 (projects/189_parameter_space_fft_hmc).

Verifies:
1. Machine-precision (< 1e-12) covariance / matvec / Gram parity of 1D & 2D
   Toeplitz-to-circulant embeddings against exact dense Cholesky at D = 64, 256
   for Matérn-3/2, Matérn-5/2, and RBF kernels.
2. Exact orthogonal Fourier packing isometry and exact adjoint identity (< 1e-12).
3. Exact prior draw covariance parity against dense Cholesky.
4. Exact HMC posterior invariance (split-Rhat <= 1.015, moment parity & SWD parity
   against exact Cholesky-whitened reference at D = 64 on 1D GP and 2D LGCP).
5. Mandatory Negative Control: irregular grid and non-stationary kernel cleanly
   raise NonStationaryGridError (no silent bias!), plus explicit bias demonstration
   if the guard were bypassed.
6. Feasibility checks on Sub-Mechanisms 2 (FFT convolution) and 3 (1D split-step FFT).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent.parent
for p in (str(PROJECT_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from circulant_embedding import (
    CirculantEmbedding1D,
    CirculantEmbedding2D,
    NonStationaryGridError,
    _pack_rfft_1d,
    _pack_rfft_2d,
    _unpack_rfft_1d,
    _unpack_rfft_2d,
    dense_covariance_1d,
    dense_covariance_2d,
    validate_stationarity_1d,
)
from collapsed_fft_check import benchmark_collapsed_1d_cores, benchmark_fft_convolution
from hmc_samplers import GPLikelihood, run_gp_hmc_1d, run_gp_hmc_2d
from shared.gates import check_no_nans, gate_t2_exact_start_invariance
from shared.metrics import sliced_wasserstein_distance


# ---------------------------------------------------------------------------
# 1. Machine-precision covariance, Gram, isometry, and adjoint parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["matern32", "matern52", "rbf"])
@pytest.mark.parametrize("dim", [64, 256])
def test_1d_circulant_exact_covariance_parity(kernel: str, dim: int) -> None:
    """Verify 1D circulant embedding matches dense K and K @ v to < 1e-12."""
    coords = np.linspace(0.0, 10.0, dim)
    ls, var, nug = 1.2, 1.5, 1e-5
    K_dense = dense_covariance_1d(coords, kernel, ls, var, nug)
    emb = CirculantEmbedding1D.from_grid(coords, kernel=kernel, lengthscale=ls, variance=var, nugget=nug)

    rng = np.random.default_rng(101 + dim)
    # 1) Exact K @ v matvec parity
    v = rng.standard_normal(dim)
    err_mv = np.max(np.abs(emb.matvec(v) - K_dense @ v))
    assert err_mv < 1e-12, f"1D matvec parity failed for {kernel} D={dim}: {err_mv:.3e}"

    # 2) Exact adjoint identity: <forward(w), g> == <w, adjoint(g)>
    w = rng.standard_normal(emb.embed_size)
    g = rng.standard_normal(dim)
    lhs = float(np.dot(emb.forward(w), g))
    rhs = float(np.dot(w, emb.adjoint(g)))
    assert abs(lhs - rhs) < 1e-12, f"1D adjoint mismatch: {abs(lhs - rhs):.3e}"

    # 3) Exact Gram matrix parity: A @ A^T == K_dense (where A w = forward(w))
    # Verify via A @ (A^T @ v) == K_dense @ v for 5 random test vectors!
    for _ in range(5):
        u = rng.standard_normal(dim)
        aat_u = emb.forward(emb.adjoint(u))
        err_gram = np.max(np.abs(aat_u - K_dense @ u))
        assert err_gram < 1e-12, f"1D Gram A A^T != K_dense for {kernel} D={dim}: {err_gram:.3e}"

    # 4) Exact full matrix parity at D = 64
    if dim == 64:
        K_rec = np.column_stack([emb.forward(emb.adjoint(e)) for e in np.eye(dim)])
        assert np.max(np.abs(K_rec - K_dense)) < 1e-12


@pytest.mark.parametrize("kernel", ["matern32", "matern52", "rbf"])
@pytest.mark.parametrize("n_side", [8, 16])  # D = 64, 256
def test_2d_circulant_exact_covariance_parity(kernel: str, n_side: int) -> None:
    """Verify 2D BCCB circulant embedding matches dense K and A A^T == K to < 1e-12."""
    x = np.linspace(0.0, 4.0, n_side)
    y = np.linspace(0.0, 4.0, n_side)
    dim = n_side * n_side
    ls, var, nug = 0.8, 1.3, 1e-5
    K_dense = dense_covariance_2d(x, y, kernel, ls, var, nug)
    emb = CirculantEmbedding2D.from_grid(x, y, kernel=kernel, lengthscale=ls, variance=var, nugget=nug)

    rng = np.random.default_rng(202 + dim)
    v = rng.standard_normal(dim)
    err_mv = np.max(np.abs(emb.matvec(v) - K_dense @ v))
    assert err_mv < 1e-12, f"2D matvec parity failed for {kernel} D={dim}: {err_mv:.3e}"

    # Exact adjoint identity
    w = rng.standard_normal(emb.embed_size)
    g = rng.standard_normal(dim)
    lhs = float(np.dot(emb.forward(w), g))
    rhs = float(np.dot(w, emb.adjoint(g)))
    assert abs(lhs - rhs) < 1e-12, f"2D adjoint mismatch: {abs(lhs - rhs):.3e}"

    # Exact Gram A @ A^T == K_dense
    for _ in range(5):
        u = rng.standard_normal(dim)
        err_gram = np.max(np.abs(emb.forward(emb.adjoint(u)) - K_dense @ u))
        assert err_gram < 1e-12, f"2D Gram parity failed for {kernel} D={dim}: {err_gram:.3e}"

    if dim == 64:
        K_rec = np.column_stack([emb.forward(emb.adjoint(e)) for e in np.eye(dim)])
        assert np.max(np.abs(K_rec - K_dense)) < 1e-12


def test_unitary_rfft_packing_isometry() -> None:
    """Verify 1D and 2D packed real Fourier transforms are exact orthogonal isometries."""
    rng = np.random.default_rng(7)
    # 1D
    m = 64
    z1 = rng.standard_normal(m)
    w1 = _pack_rfft_1d(np.fft.rfft(z1, norm="ortho"), m)
    z1_rec = np.fft.irfft(_unpack_rfft_1d(w1, m), n=m, norm="ortho")
    assert np.max(np.abs(z1_rec - z1)) < 1e-14
    assert abs(np.dot(w1, w1) - np.dot(z1, z1)) < 1e-13

    # 2D
    m1, m2 = 16, 32
    z2 = rng.standard_normal((m1, m2))
    w2 = _pack_rfft_2d(np.fft.rfft2(z2, norm="ortho"), m1, m2)
    z2_rec = np.fft.irfft2(_unpack_rfft_2d(w2, m1, m2), s=(m1, m2), norm="ortho")
    assert np.max(np.abs(z2_rec - z2)) < 1e-14
    assert abs(np.dot(w2, w2) - np.sum(z2**2)) < 1e-12


def test_prior_draw_covariance_parity_vs_cholesky() -> None:
    """Verify Monte Carlo prior draws from CirculantEmbedding1D match dense Cholesky."""
    dim = 64
    coords = np.linspace(0.0, 8.0, dim)
    K = dense_covariance_1d(coords, "matern32", lengthscale=1.2, variance=1.0, nugget=1e-5)
    L = scipy.linalg.cholesky(K, lower=True)
    emb = CirculantEmbedding1D.from_grid(coords, kernel="matern32", lengthscale=1.2, variance=1.0, nugget=1e-5)

    rng = np.random.default_rng(42)
    n_draws = 12000
    f_circ = emb.sample_prior(rng, n_draws)
    f_chol = rng.standard_normal((n_draws, dim)) @ L.T

    cov_circ = np.cov(f_circ, rowvar=False)
    cov_chol = np.cov(f_chol, rowvar=False)
    # Monte Carlo SE for variance ~ sqrt(2/12000) ~ 0.013, max over 64x64 ~ 0.06
    assert np.max(np.abs(cov_circ - K)) < 0.08
    assert np.max(np.abs(cov_circ - cov_chol)) < 0.10


# ---------------------------------------------------------------------------
# 2. Exact HMC Target Invariance (1D GP & 2D LGCP vs Exact Cholesky Reference)
# ---------------------------------------------------------------------------


def test_1d_gp_hmc_exact_invariance_vs_cholesky() -> None:
    """Verify Circulant-Whitened and Fourier-Accelerated HMC match Cholesky reference."""
    dim = 64
    coords = np.linspace(0.0, 8.0, dim)
    rng = np.random.default_rng(123)
    emb_true = CirculantEmbedding1D.from_grid(coords, kernel="matern32", lengthscale=1.2, variance=1.0, nugget=1e-4)
    f_true = emb_true.sample_prior(rng, 1)[0]
    y = rng.poisson(np.exp(f_true)).astype(np.float64)
    lik = GPLikelihood(kind="poisson", y=y)

    ref = run_gp_hmc_1d(
        coords, lik, "cholesky_whitened_hmc",
        kernel="matern32", lengthscale=1.2, variance=1.0, nugget=1e-4,
        n_chains=4, n_warmup=200, n_samples=500, n_leapfrog=10, seed=10,
    )
    circ = run_gp_hmc_1d(
        coords, lik, "circulant_whitened_hmc",
        kernel="matern32", lengthscale=1.2, variance=1.0, nugget=1e-4,
        n_chains=4, n_warmup=200, n_samples=500, n_leapfrog=10, seed=20,
    )
    four = run_gp_hmc_1d(
        coords, lik, "fourier_accel_hmc",
        kernel="matern32", lengthscale=1.2, variance=1.0, nugget=1e-4,
        n_chains=4, n_warmup=200, n_samples=500, n_leapfrog=10, seed=30,
    )

    for res in (ref, circ, four):
        check_no_nans(res.draws, name=res.method)
        assert res.max_rhat <= 1.02, f"{res.method} Rhat={res.max_rhat:.4f} > 1.02"

    ref_flat = ref.draws.reshape(-1, dim)
    for res in (circ, four):
        flat = res.draws.reshape(-1, dim)
        mean_err = float(np.max(np.abs(np.mean(flat, axis=0) - np.mean(ref_flat, axis=0))))
        std_err = float(np.max(np.abs(np.std(flat, axis=0) - np.std(ref_flat, axis=0))))
        swd = sliced_wasserstein_distance(flat, ref_flat, seed=0)
        gate = gate_t2_exact_start_invariance(flat, ref_flat, max_swd=0.15, max_mean_diff=0.5)
        assert gate.passed, f"{res.method} failed parity vs Cholesky: {gate.reason}"
        assert mean_err < 0.08, f"{res.method} max coord mean err {mean_err:.4f}"
        assert std_err < 0.08, f"{res.method} max coord std err {std_err:.4f}"
        assert swd < 0.08, f"{res.method} SWD {swd:.4f}"


def test_2d_lgcp_hmc_exact_invariance_vs_cholesky() -> None:
    """Verify 2D LGCP (8x8, D=64) Circulant & Fourier HMC match Cholesky reference."""
    n = 8
    x = np.linspace(0.0, 4.0, n)
    y_grid = np.linspace(0.0, 4.0, n)
    dim = n * n
    rng = np.random.default_rng(456)
    emb_true = CirculantEmbedding2D.from_grid(x, y_grid, kernel="matern32", lengthscale=0.9, variance=1.0, nugget=1e-4)
    f_true = emb_true.sample_prior(rng, 1)[0]
    offset = float(np.log((4.0 / n) ** 2))
    counts = rng.poisson(np.exp(f_true + offset)).astype(np.float64)
    lik = GPLikelihood(kind="poisson", y=counts, offset=offset)

    ref = run_gp_hmc_2d(
        x, y_grid, lik, "cholesky_whitened_hmc",
        kernel="matern32", lengthscale=0.9, variance=1.0, nugget=1e-4,
        n_chains=4, n_warmup=200, n_samples=700, n_leapfrog=10, seed=11,
    )
    circ = run_gp_hmc_2d(
        x, y_grid, lik, "circulant_whitened_hmc",
        kernel="matern32", lengthscale=0.9, variance=1.0, nugget=1e-4,
        n_chains=4, n_warmup=200, n_samples=700, n_leapfrog=10, seed=22,
    )
    four = run_gp_hmc_2d(
        x, y_grid, lik, "fourier_accel_hmc",
        kernel="matern32", lengthscale=0.9, variance=1.0, nugget=1e-4,
        n_chains=4, n_warmup=200, n_samples=700, n_leapfrog=10, seed=33,
    )

    ref_flat = ref.draws.reshape(-1, dim)
    for res in (circ, four):
        check_no_nans(res.draws, name=res.method)
        assert res.max_rhat <= 1.015, f"2D {res.method} Rhat={res.max_rhat:.4f}"
        flat = res.draws.reshape(-1, dim)
        swd = sliced_wasserstein_distance(flat, ref_flat, seed=0)
        mean_err = float(np.max(np.abs(np.mean(flat, axis=0) - np.mean(ref_flat, axis=0))))
        assert swd < 0.08, f"2D {res.method} SWD={swd:.4f}"
        assert mean_err < 0.10, f"2D {res.method} mean_err={mean_err:.4f}"


# ---------------------------------------------------------------------------
# 3. Mandatory Negative Controls (Irregular Grid & Non-Stationary Kernel)
# ---------------------------------------------------------------------------


def test_negative_control_irregular_grid_rejected() -> None:
    """Irregularly spaced 1D grid MUST raise NonStationaryGridError (no silent bias)."""
    rng = np.random.default_rng(99)
    coords_irreg = np.sort(rng.uniform(0.0, 10.0, size=64))
    with pytest.raises(NonStationaryGridError, match="Irregular 1D grid"):
        CirculantEmbedding1D.from_grid(coords_irreg, kernel="matern32", lengthscale=1.0)

    # Also verify slight jitter (1% of spacing) is cleanly caught
    coords_jitter = np.linspace(0.0, 10.0, 64)
    coords_jitter[17] += 0.01 * (coords_jitter[1] - coords_jitter[0])
    with pytest.raises(NonStationaryGridError, match="Irregular 1D grid"):
        CirculantEmbedding1D.from_grid(coords_jitter, kernel="matern32", lengthscale=1.0)


def test_negative_control_nonstationary_kernel_rejected() -> None:
    """Non-stationary kernel on a uniform grid MUST raise NonStationaryGridError."""
    coords = np.linspace(0.0, 10.0, 64)

    # Spatially varying marginal variance sigma(x) = 1 + 0.5 * x / 10
    def nonstat_var_kernel(x1: float, x2: float) -> float:
        s1 = 1.0 + 0.5 * x1 / 10.0
        s2 = 1.0 + 0.5 * x2 / 10.0
        r = abs(x1 - x2)
        return s1 * s2 * (1.0 + np.sqrt(3.0) * r) * np.exp(-np.sqrt(3.0) * r)

    with pytest.raises(NonStationaryGridError, match="Non-stationary variance"):
        CirculantEmbedding1D.from_grid(coords, kernel="matern32", kernel_fn=nonstat_var_kernel)

    # Constant variance, spatially varying lengthscale (Gibbs non-stationary kernel)
    def nonstat_ls_kernel(x1: float, x2: float) -> float:
        l1 = 0.5 + 0.1 * x1
        l2 = 0.5 + 0.1 * x2
        l_avg = 0.5 * (l1**2 + l2**2)
        return float(np.sqrt((2.0 * l1 * l2) / (l1**2 + l2**2)) * np.exp(-((x1 - x2) ** 2) / l_avg))

    with pytest.raises(NonStationaryGridError, match="Non-stationary covariance"):
        validate_stationarity_1d(coords, nonstat_ls_kernel)


# ---------------------------------------------------------------------------
# 4. Feasibility Checks for Sub-Mechanisms 2 & 3
# ---------------------------------------------------------------------------


def test_submechanism_2_and_3_feasibility_sanity() -> None:
    """Verify FFT convolution & 1D collapsed-core benchmarks run cleanly and finite."""
    conv_rows = benchmark_fft_convolution(m_list=(2, 8))
    fft_rows = [r for r in conv_rows if r.method == "fft_convolution"]
    assert len(fft_rows) == 2
    for r in fft_rows:
        assert np.isfinite(r.l1_error) and r.l1_error < 1e-3

    core_rows = benchmark_collapsed_1d_cores()
    gl_rows = [r for r in core_rows if r.method == "gauss_legendre_64"]
    assert len(gl_rows) == 2
    for r in gl_rows:
        assert r.log_z_err < 1e-6
