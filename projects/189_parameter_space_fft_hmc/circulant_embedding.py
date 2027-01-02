"""Exact 1D and 2D Toeplitz-to-Circulant embedding with unitary real Fourier packing.

Implements Dietrich-Newsam / Wood-Chan exact circulant embedding for stationary
Matérn-3/2, Matérn-5/2, and RBF Gaussian process priors on uniform 1D and 2D grids.

Key properties:
- Exact O(D log D) prior covariance action K @ v and exact square-root mapping
  f = P C^{1/2} Q^T w (where w ~ N(0, I_M) in real unitary Fourier coordinates).
- Only ONE irfft (forward) and ONE rfft (adjoint) per gradient evaluation.
- Diagonal k-space mass matrix M_w(k) acts in O(M) elementwise operations with
  ZERO extra FFTs (Lattice QCD Fourier acceleration).
- Strict structural validation: irregular grids or non-stationary kernels raise
  NonStationaryGridError / CirculantEmbeddingError rather than silently biasing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import scipy.fft

KernelName = Literal["matern32", "matern52", "rbf"]


class CirculantEmbeddingError(ValueError):
    """Raised when a covariance structure cannot be embedded as a PSD circulant."""


class NonStationaryGridError(CirculantEmbeddingError):
    """Raised when coordinates are non-uniform or the kernel is non-stationary."""


# ---------------------------------------------------------------------------
# Stationary kernels
# ---------------------------------------------------------------------------


def kernel_value(
    r: np.ndarray,
    kernel: KernelName,
    lengthscale: float,
    variance: float = 1.0,
) -> np.ndarray:
    """Evaluate stationary isotropic kernel k(r) at Euclidean lag r >= 0."""
    if lengthscale <= 0.0:
        raise ValueError(f"lengthscale must be positive, got {lengthscale}")
    if variance <= 0.0:
        raise ValueError(f"variance must be positive, got {variance}")
    r_arr = np.asarray(r, dtype=np.float64)
    u = r_arr / float(lengthscale)
    if kernel == "matern32":
        s = np.sqrt(3.0) * u
        return variance * (1.0 + s) * np.exp(-s)
    if kernel == "matern52":
        s = np.sqrt(5.0) * u
        return variance * (1.0 + s + (s**2) / 3.0) * np.exp(-s)
    if kernel == "rbf":
        return variance * np.exp(-0.5 * u**2)
    raise ValueError(f"Unsupported kernel '{kernel}'. Choose matern32, matern52, or rbf.")


def dense_covariance_1d(
    coords: np.ndarray,
    kernel: KernelName,
    lengthscale: float,
    variance: float = 1.0,
    nugget: float = 1e-6,
) -> np.ndarray:
    """Build exact dense D x D stationary covariance matrix on 1D coordinates."""
    x = np.asarray(coords, dtype=np.float64).ravel()
    dist = np.abs(x[:, None] - x[None, :])
    cov = kernel_value(dist, kernel, lengthscale, variance)
    if nugget > 0.0:
        cov[np.diag_indices_from(cov)] += float(nugget)
    return cov


def dense_covariance_2d(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    kernel: KernelName,
    lengthscale: float,
    variance: float = 1.0,
    nugget: float = 1e-6,
) -> np.ndarray:
    """Build exact dense (n1*n2) x (n1*n2) covariance matrix on 2D tensor grid (row-major)."""
    x = np.asarray(x_coords, dtype=np.float64).ravel()
    y = np.asarray(y_coords, dtype=np.float64).ravel()
    gx, gy = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    cov = kernel_value(dist, kernel, lengthscale, variance)
    if nugget > 0.0:
        cov[np.diag_indices_from(cov)] += float(nugget)
    return cov


# ---------------------------------------------------------------------------
# Strict Toeplitz / Stationarity Validation (Negative Control Guard)
# ---------------------------------------------------------------------------


def validate_uniform_grid_1d(
    coords: np.ndarray,
    rtol: float = 1e-7,
    atol: float = 1e-10,
) -> float:
    """Verify 1D coordinates are strictly uniform and sorted; return grid spacing h."""
    x = np.asarray(coords, dtype=np.float64)
    if x.ndim != 1 or x.size < 2:
        raise NonStationaryGridError(f"Expected 1D coordinate vector of length >= 2, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise NonStationaryGridError("Coordinates contain non-finite values.")
    diffs = np.diff(x)
    h = float(diffs[0])
    if h <= 0.0:
        raise NonStationaryGridError(f"Coordinates must be strictly increasing, got initial step {h}.")
    max_dev = float(np.max(np.abs(diffs - h)))
    if max_dev > atol + rtol * abs(h):
        raise NonStationaryGridError(
            f"Irregular 1D grid detected: max spacing deviation {max_dev:.3e} "
            f"exceeds tolerance (h={h:.6g}, min_step={np.min(diffs):.6g}, max_step={np.max(diffs):.6g}). "
            "Toeplitz-to-circulant embedding requires a uniform grid."
        )
    return h


def validate_stationarity_1d(
    coords: np.ndarray,
    kernel_fn: Callable[[float, float], float],
    rtol: float = 1e-7,
    atol: float = 1e-10,
) -> None:
    """Probe a general bivariate kernel_fn(x, x') for shift-invariance on a 1D grid."""
    x = np.asarray(coords, dtype=np.float64).ravel()
    n = len(x)
    if n < 3:
        return
    # Probe diagonal variance constancy and several off-diagonal lags across the domain
    probe_idx = np.unique(np.linspace(0, n - 1, min(n, 8), dtype=int))
    k0 = float(kernel_fn(float(x[0]), float(x[0])))
    for idx in probe_idx[1:]:
        ki = float(kernel_fn(float(x[idx]), float(x[idx])))
        if abs(ki - k0) > atol + rtol * max(abs(k0), 1.0):
            raise NonStationaryGridError(
                f"Non-stationary variance detected: k(x[0], x[0])={k0:.6g} != k(x[{idx}], x[{idx}])={ki:.6g}."
            )
    max_lag = min(n - 1, 5)
    for lag in range(1, max_lag + 1):
        ref = float(kernel_fn(float(x[0]), float(x[lag])))
        shifts = np.unique(np.linspace(0, n - 1 - lag, min(n - lag, 6), dtype=int))
        for s in shifts[1:]:
            val = float(kernel_fn(float(x[s]), float(x[s + lag])))
            if abs(val - ref) > atol + rtol * max(abs(ref), 1.0):
                raise NonStationaryGridError(
                    f"Non-stationary covariance detected at lag {lag}: "
                    f"k(x[0], x[{lag}])={ref:.6g} != k(x[{s}], x[{s+lag}])={val:.6g}."
                )


def validate_uniform_grid_2d(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    rtol: float = 1e-7,
    atol: float = 1e-10,
) -> tuple[float, float]:
    """Verify 2D tensor grid has strictly uniform spacing along both axes."""
    hx = validate_uniform_grid_1d(x_coords, rtol=rtol, atol=atol)
    hy = validate_uniform_grid_1d(y_coords, rtol=rtol, atol=atol)
    return hx, hy


# ---------------------------------------------------------------------------
# Unitary Real Fourier Packing (Exact Orthogonal Maps R^M <-> rfft)
# ---------------------------------------------------------------------------


def _pack_rfft_1d(z_hat: np.ndarray, m: int) -> np.ndarray:
    """Pack unitary 1D rfft array (length m//2 + 1) into real vector of length m."""
    out = np.empty(m, dtype=np.float64)
    half = m // 2
    out[0] = z_hat[0].real
    out[half] = z_hat[half].real
    # Interior modes 1 .. half - 1 scaled by sqrt(2) so norm is preserved
    s2 = np.sqrt(2.0)
    out[1:half] = z_hat[1:half].real * s2
    out[half + 1 :] = z_hat[1:half].imag * s2
    return out


def _unpack_rfft_1d(w: np.ndarray, m: int) -> np.ndarray:
    """Unpack real vector of length m into unitary 1D rfft array (length m//2 + 1)."""
    half = m // 2
    inv_s2 = 1.0 / np.sqrt(2.0)
    z_hat = np.empty(half + 1, dtype=np.complex128)
    z_hat[0] = w[0]
    z_hat[half] = w[half]
    z_hat[1:half] = (w[1:half] + 1j * w[half + 1 :]) * inv_s2
    return z_hat


def _pack_rfft_2d(z_hat: np.ndarray, m1: int, m2: int) -> np.ndarray:
    """Pack unitary 2D rfft2 array (m1, m2//2 + 1) into real vector of length m1 * m2."""
    h1 = m1 // 2
    h2 = m2 // 2
    s2 = np.sqrt(2.0)
    out = np.empty(m1 * m2, dtype=np.float64)
    pos = 0
    # 4 purely real corner modes
    out[0] = z_hat[0, 0].real
    out[1] = z_hat[h1, 0].real
    out[2] = z_hat[0, h2].real
    out[3] = z_hat[h1, h2].real
    pos = 4
    # Conjugate-paired vertical lines j=0 and j=h2 for 1 <= i < h1
    n_line = h1 - 1
    if n_line > 0:
        for col in (0, h2):
            seg = z_hat[1:h1, col]
            out[pos : pos + n_line] = seg.real * s2
            pos += n_line
            out[pos : pos + n_line] = seg.imag * s2
            pos += n_line
    # Interior columns 1 <= j < h2 (all m1 rows are independent complex modes)
    n_int = m1 * (h2 - 1)
    if n_int > 0:
        block = z_hat[:, 1:h2].ravel()
        out[pos : pos + n_int] = block.real * s2
        pos += n_int
        out[pos : pos + n_int] = block.imag * s2
        pos += n_int
    return out


def _unpack_rfft_2d(w: np.ndarray, m1: int, m2: int) -> np.ndarray:
    """Unpack real vector of length m1 * m2 into unitary 2D rfft2 array (m1, m2//2 + 1)."""
    h1 = m1 // 2
    h2 = m2 // 2
    inv_s2 = 1.0 / np.sqrt(2.0)
    z_hat = np.empty((m1, h2 + 1), dtype=np.complex128)
    z_hat[0, 0] = w[0]
    z_hat[h1, 0] = w[1]
    z_hat[0, h2] = w[2]
    z_hat[h1, h2] = w[3]
    pos = 4
    n_line = h1 - 1
    if n_line > 0:
        for col in (0, h2):
            re = w[pos : pos + n_line]
            pos += n_line
            im = w[pos : pos + n_line]
            pos += n_line
            seg = (re + 1j * im) * inv_s2
            z_hat[1:h1, col] = seg
            # Enforce exact conjugate symmetry on mirrored rows m1-1 .. h1+1
            z_hat[m1 - 1 : h1 : -1, col] = np.conj(seg)
    n_int = m1 * (h2 - 1)
    if n_int > 0:
        re = w[pos : pos + n_int]
        pos += n_int
        im = w[pos : pos + n_int]
        pos += n_int
        z_hat[:, 1:h2] = ((re + 1j * im) * inv_s2).reshape(m1, h2 - 1)
    return z_hat


# ---------------------------------------------------------------------------
# 1D Circulant Embedding
# ---------------------------------------------------------------------------


@dataclass
class CirculantEmbedding1D:
    """Exact 1D Toeplitz-to-circulant embedding on a uniform grid."""

    dim: int
    embed_size: int
    spacing: float
    kernel: KernelName
    lengthscale: float
    variance: float
    nugget: float
    periodic: bool
    eigvals_rfft: np.ndarray  # shape (M//2 + 1,), strictly positive
    sqrt_eigvals_rfft: np.ndarray  # shape (M//2 + 1,)
    eigvals_packed: np.ndarray  # shape (M,), aligned with packed real Fourier coords w

    @classmethod
    def from_grid(
        cls,
        coords: np.ndarray,
        kernel: KernelName = "matern32",
        lengthscale: float = 1.0,
        variance: float = 1.0,
        nugget: float = 1e-6,
        periodic: bool = False,
        max_pad_factor: int = 16,
        kernel_fn: Callable[[float, float], float] | None = None,
    ) -> "CirculantEmbedding1D":
        """Construct an exact PSD circulant embedding after validating grid & stationarity."""
        h = validate_uniform_grid_1d(coords)
        if kernel_fn is not None:
            validate_stationarity_1d(coords, kernel_fn)

        d = int(len(coords))
        if periodic:
            if d % 2 != 0:
                raise CirculantEmbeddingError(f"Periodic embedding requires even D, got {d}.")
            m_init = d
            max_m = d
        else:
            # Minimum even power-of-2 >= 2*(D - 1)
            min_m = max(2, 2 * (d - 1))
            m_init = 1 << (min_m - 1).bit_length()
            max_m = m_init * max_pad_factor

        m = m_init
        eigvals = None
        while m <= max_m:
            half = m // 2
            lags = np.arange(0, half + 1, dtype=np.float64) * h
            c_half = kernel_value(lags, kernel, lengthscale, variance)
            c_half[0] += float(nugget)
            first_row = np.empty(m, dtype=np.float64)
            first_row[: half + 1] = c_half
            first_row[half + 1 :] = c_half[half - 1 : 0 : -1]

            eigs = scipy.fft.rfft(first_row).real
            if float(np.min(eigs)) > 0.0:
                eigvals = eigs
                break
            if periodic:
                break
            m *= 2

        if eigvals is None:
            raise CirculantEmbeddingError(
                f"Failed to obtain PSD 1D circulant embedding up to M={max_m} "
                f"(kernel={kernel}, lengthscale={lengthscale}, h={h}, min_eig={float(np.min(eigs)):.3e})."
            )

        sqrt_eigs = np.sqrt(eigvals)
        # Map eigenvalues to packed real Fourier coordinates w
        eig_packed = np.empty(m, dtype=np.float64)
        half = m // 2
        eig_packed[0] = eigvals[0]
        eig_packed[half] = eigvals[half]
        eig_packed[1:half] = eigvals[1:half]
        eig_packed[half + 1 :] = eigvals[1:half]

        return cls(
            dim=d,
            embed_size=m,
            spacing=h,
            kernel=kernel,
            lengthscale=float(lengthscale),
            variance=float(variance),
            nugget=float(nugget),
            periodic=periodic,
            eigvals_rfft=eigvals,
            sqrt_eigvals_rfft=sqrt_eigs,
            eigvals_packed=eig_packed,
        )

    def forward(self, w: np.ndarray) -> np.ndarray:
        """Map standard-normal packed Fourier vector w (M,) -> GP draw f (D,) using 1 irfft."""
        z_hat = _unpack_rfft_1d(w, self.embed_size)
        f_ext = scipy.fft.irfft(self.sqrt_eigvals_rfft * z_hat, n=self.embed_size, norm="ortho")
        return f_ext[: self.dim]

    def adjoint(self, g_f: np.ndarray) -> np.ndarray:
        """Adjoint of forward(): map likelihood gradient g_f (D,) -> grad_w (M,) using 1 rfft."""
        if self.embed_size == self.dim:
            padded = g_f
        else:
            padded = np.zeros(self.embed_size, dtype=np.float64)
            padded[: self.dim] = g_f
        g_hat = scipy.fft.rfft(padded, norm="ortho")
        return _pack_rfft_1d(self.sqrt_eigvals_rfft * g_hat, self.embed_size)

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Compute exact K @ v in O(D log D)."""
        if self.embed_size == self.dim:
            padded = v
        else:
            padded = np.zeros(self.embed_size, dtype=np.float64)
            padded[: self.dim] = v
        v_hat = scipy.fft.rfft(padded)
        out = scipy.fft.irfft(self.eigvals_rfft * v_hat, n=self.embed_size)
        return out[: self.dim]

    def sample_prior(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """Draw exact i.i.d. prior samples f ~ N(0, K) of shape (n_samples, D)."""
        w = rng.standard_normal((n_samples, self.embed_size))
        out = np.empty((n_samples, self.dim), dtype=np.float64)
        for i in range(n_samples):
            out[i] = self.forward(w[i])
        return out


# ---------------------------------------------------------------------------
# 2D Block-Circulant-with-Circulant-Blocks (BCCB) Embedding
# ---------------------------------------------------------------------------


@dataclass
class CirculantEmbedding2D:
    """Exact 2D BTTB-to-BCCB circulant embedding on a uniform n1 x n2 grid."""

    n1: int
    n2: int
    m1: int
    m2: int
    hx: float
    hy: float
    kernel: KernelName
    lengthscale: float
    variance: float
    nugget: float
    periodic: bool
    eigvals_rfft2: np.ndarray  # shape (m1, m2//2 + 1)
    sqrt_eigvals_rfft2: np.ndarray  # shape (m1, m2//2 + 1)
    eigvals_packed: np.ndarray  # shape (m1 * m2,)

    @property
    def dim(self) -> int:
        return self.n1 * self.n2

    @property
    def embed_size(self) -> int:
        return self.m1 * self.m2

    @classmethod
    def from_grid(
        cls,
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        kernel: KernelName = "matern32",
        lengthscale: float = 1.0,
        variance: float = 1.0,
        nugget: float = 1e-6,
        periodic: bool = False,
        max_pad_factor: int = 8,
    ) -> "CirculantEmbedding2D":
        """Construct an exact PSD 2D BCCB circulant embedding."""
        hx, hy = validate_uniform_grid_2d(x_coords, y_coords)
        n1, n2 = int(len(x_coords)), int(len(y_coords))

        if periodic:
            if n1 % 2 != 0 or n2 % 2 != 0:
                raise CirculantEmbeddingError(f"Periodic 2D embedding requires even (n1, n2), got ({n1}, {n2}).")
            m1_init, m2_init = n1, n2
            max_mult = 1
        else:
            min_m1 = max(2, 2 * (n1 - 1))
            min_m2 = max(2, 2 * (n2 - 1))
            m1_init = 1 << (min_m1 - 1).bit_length()
            m2_init = 1 << (min_m2 - 1).bit_length()
            max_mult = max_pad_factor

        mult = 1
        eigvals = None
        m1, m2 = m1_init, m2_init
        while mult <= max_mult:
            m1 = m1_init * mult
            m2 = m2_init * mult
            i_idx = np.arange(m1)
            j_idx = np.arange(m2)
            dx = np.minimum(i_idx, m1 - i_idx) * hx
            dy = np.minimum(j_idx, m2 - j_idx) * hy
            r = np.sqrt(dx[:, None] ** 2 + dy[None, :] ** 2)
            first_block = kernel_value(r, kernel, lengthscale, variance)
            first_block[0, 0] += float(nugget)

            eigs = scipy.fft.rfft2(first_block).real
            if float(np.min(eigs)) > 0.0:
                eigvals = eigs
                break
            mult *= 2

        if eigvals is None:
            raise CirculantEmbeddingError(
                f"Failed to obtain PSD 2D BCCB embedding up to ({m1}, {m2}) "
                f"(kernel={kernel}, lengthscale={lengthscale}, min_eig={float(np.min(eigs)):.3e})."
            )

        sqrt_eigs = np.sqrt(eigvals)
        # Pack eigenvalues to match _pack_rfft_2d ordering
        h1, h2 = m1 // 2, m2 // 2
        eig_packed = np.empty(m1 * m2, dtype=np.float64)
        eig_packed[0] = eigvals[0, 0]
        eig_packed[1] = eigvals[h1, 0]
        eig_packed[2] = eigvals[0, h2]
        eig_packed[3] = eigvals[h1, h2]
        pos = 4
        n_line = h1 - 1
        if n_line > 0:
            for col in (0, h2):
                seg = eigvals[1:h1, col]
                eig_packed[pos : pos + n_line] = seg
                pos += n_line
                eig_packed[pos : pos + n_line] = seg
                pos += n_line
        n_int = m1 * (h2 - 1)
        if n_int > 0:
            block = eigvals[:, 1:h2].ravel()
            eig_packed[pos : pos + n_int] = block
            pos += n_int
            eig_packed[pos : pos + n_int] = block
            pos += n_int

        return cls(
            n1=n1,
            n2=n2,
            m1=m1,
            m2=m2,
            hx=hx,
            hy=hy,
            kernel=kernel,
            lengthscale=float(lengthscale),
            variance=float(variance),
            nugget=float(nugget),
            periodic=periodic,
            eigvals_rfft2=eigvals,
            sqrt_eigvals_rfft2=sqrt_eigs,
            eigvals_packed=eig_packed,
        )

    def forward(self, w: np.ndarray) -> np.ndarray:
        """Map standard-normal packed vector w (m1*m2,) -> flattened GP field f (n1*n2,)."""
        z_hat = _unpack_rfft_2d(w, self.m1, self.m2)
        f_ext = scipy.fft.irfft2(self.sqrt_eigvals_rfft2 * z_hat, s=(self.m1, self.m2), norm="ortho")
        return f_ext[: self.n1, : self.n2].ravel()

    def adjoint(self, g_f: np.ndarray) -> np.ndarray:
        """Adjoint of forward(): map likelihood gradient g_f (n1*n2,) -> grad_w (m1*m2,)."""
        g_grid = g_f.reshape(self.n1, self.n2)
        if self.m1 == self.n1 and self.m2 == self.n2:
            padded = g_grid
        else:
            padded = np.zeros((self.m1, self.m2), dtype=np.float64)
            padded[: self.n1, : self.n2] = g_grid
        g_hat = scipy.fft.rfft2(padded, norm="ortho")
        return _pack_rfft_2d(self.sqrt_eigvals_rfft2 * g_hat, self.m1, self.m2)

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Compute exact K @ v in O(D log D) for flattened v (n1*n2,)."""
        v_grid = v.reshape(self.n1, self.n2)
        if self.m1 == self.n1 and self.m2 == self.n2:
            padded = v_grid
        else:
            padded = np.zeros((self.m1, self.m2), dtype=np.float64)
            padded[: self.n1, : self.n2] = v_grid
        v_hat = scipy.fft.rfft2(padded)
        out = scipy.fft.irfft2(self.eigvals_rfft2 * v_hat, s=(self.m1, self.m2))
        return out[: self.n1, : self.n2].ravel()

    def sample_prior(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """Draw exact i.i.d. prior samples f ~ N(0, K) of shape (n_samples, n1*n2)."""
        w = rng.standard_normal((n_samples, self.embed_size))
        out = np.empty((n_samples, self.dim), dtype=np.float64)
        for i in range(n_samples):
            out[i] = self.forward(w[i])
        return out
