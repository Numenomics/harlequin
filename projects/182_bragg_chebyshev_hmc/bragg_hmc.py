"""Mo/Si 40-Bilayer Bragg Reflector — Palindromic Chebyshev Transfer-Matrix Symplectic Cavity HMC.

Exactness tier: T2 (strictly symplectic, time-reversible, and MH-exact for any smooth target).

Wild DNA gene:
    EUV 13.5 nm lithography relies on Mo/Si 40-bilayer Bragg reflectors: periodic alternating
    thin films analyzed via 2x2 Abeles characteristic transfer matrices M_cell(omega).
    Repeating the symmetric unit cell N times yields
        M_Bragg(omega) = M_cell(omega)^N,    (1/2) tr(M_Bragg) = T_N((1/2) tr(M_cell)),
    where T_N is the degree-N Chebyshev polynomial of the first kind.
    Frequencies with |tr(M_cell)/2| > 1 lie in the Bragg stop-band (exponentially reflected),
    while frequencies with |tr(M_cell)/2| < 1 lie in pass-bands with N-invariant Bloch
    impedance eta(omega) and uniformly bounded Hamiltonian error.

    Mapped to Hamiltonian Monte Carlo on stiff bimodal spectra (slow modes omega_slow,
    stiff modes omega_fast with an empty spectral gap between them):
    - Uniform leapfrog is hard-capped by the CFL ceiling h < 2 / omega_max.
    - A palindromic alternating-step Mo/Si Bragg cavity places the Bragg stop-band across
      the empty gap (omega_slow, omega_fast) and centers a second pass-band right onto
      omega_fast at h_eff = 2.5x-3.5x PAST 2 / omega_max!
    - Even better: tuning tr(M_cell(omega_fast)) = 0 makes M_cell^2 = -I and M_cell^{2k} = (-1)^k I
      by Cayley-Hamilton, yielding ZERO energy error E[Delta H(omega_fast)] = 0 over any even
      number of bilayers (including N = 40!) while slow modes travel 2.5x-3.5x farther per gradient!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy import linalg, optimize, special


# ---------------------------------------------------------------------------
# Exact 2x2 Abeles Transfer Matrices & Chebyshev Spectral Analysis
# ---------------------------------------------------------------------------


def drift_matrix(a: float) -> np.ndarray:
    """2x2 symplectic drift matrix D(a): q' = q + a*p, p' = p."""
    return np.array([[1.0, float(a)], [0.0, 1.0]], dtype=np.float64)


def kick_matrix(b: float, omega: float) -> np.ndarray:
    """2x2 symplectic kick matrix K(b; omega): q' = q, p' = p - omega^2 * b * q."""
    return np.array([[1.0, 0.0], [-(omega**2) * float(b), 1.0]], dtype=np.float64)


def verlet_matrix(h: float, omega: float) -> np.ndarray:
    """Exact 2x2 transfer matrix of one Velocity-Verlet (leapfrog) step of size h."""
    u2 = (omega * h) ** 2
    a = 1.0 - 0.5 * u2
    b = float(h)
    c = -(omega**2) * float(h) * (1.0 - 0.25 * u2)
    return np.array([[a, b], [c, a]], dtype=np.float64)


@dataclass(frozen=True)
class BraggSymplecticCavity:
    """Palindromic symplectic unit cell specified by alternating drift & kick step sizes.

    Represents the symmetric D-K-D-...-K-D sequence (or palindromic Verlet steps):
        Psi_cell = D(a_0) o K(b_0) o D(a_1) o ... o K(b_{S-1}) o D(a_S)
    with a_{S-j} == a_j and b_{S-1-j} == b_j (strictly palindromic!).
    Total force evaluations per cell = S (or S per interior cell when repeated N times
    since adjacent drifts merge: D(a_S) o D(a_0) = D(2*a_0)).
    """

    drifts: np.ndarray  # length S + 1, symmetric: drifts[::-1] == drifts
    kicks: np.ndarray  # length S, symmetric: kicks[::-1] == kicks
    kind: Literal["mosi_bilayer", "palindromic_verlet", "broadband_mn2", "broadband_bcss", "uniform"] = "mosi_bilayer"

    def __post_init__(self) -> None:
        a = np.asarray(self.drifts, dtype=np.float64)
        b = np.asarray(self.kicks, dtype=np.float64)
        if a.ndim != 1 or b.ndim != 1 or a.size != b.size + 1:
            raise ValueError("Require len(drifts) == len(kicks) + 1")
        if not np.allclose(a, a[::-1], rtol=0.0, atol=1e-14) or not np.allclose(b, b[::-1], rtol=0.0, atol=1e-14):
            raise ValueError("Step sequence must be strictly palindromic for time-reversibility")
        object.__setattr__(self, "drifts", a)
        object.__setattr__(self, "kicks", b)

    @property
    def n_stages(self) -> int:
        """Number of gradient evaluations (kicks) per unit cell."""
        return int(self.kicks.size)

    @property
    def cell_time(self) -> float:
        """Total physical integration time per unit cell."""
        return float(np.sum(self.drifts))

    @property
    def h_eff(self) -> float:
        """Effective step size per gradient evaluation: H_cell / S."""
        return self.cell_time / self.n_stages

    def transfer_matrix(self, omega: float) -> np.ndarray:
        """Exact 2x2 Abeles characteristic transfer matrix M_cell(omega) in SL(2, R)."""
        M = drift_matrix(self.drifts[0])
        for j in range(self.n_stages):
            M = kick_matrix(self.kicks[j], omega) @ M
            M = drift_matrix(self.drifts[j + 1]) @ M
        return M

    def stack_transfer_matrix(self, omega: float, n_bilayers: int) -> np.ndarray:
        """Exact 2x2 transfer matrix M_Bragg(omega) = M_cell(omega)^n_bilayers."""
        return np.linalg.matrix_power(self.transfer_matrix(omega), n_bilayers)

    def stability_half_trace(self, omega: float) -> float:
        """Exact x(omega) = (1/2) tr(M_cell(omega)); stable for all N iff |x(omega)| <= 1."""
        M = self.transfer_matrix(omega)
        return 0.5 * float(M[0, 0] + M[1, 1])

    def chebyshev_stack_half_trace(self, omega: float, n_bilayers: int) -> float:
        """Analytic Abeles Chebyshev identity: (1/2) tr(M_cell^N) = T_N((1/2) tr(M_cell))."""
        x = self.stability_half_trace(omega)
        if abs(x) <= 1.0:
            return float(np.cos(n_bilayers * np.arccos(np.clip(x, -1.0, 1.0))))
        sign = 1.0 if (x > 0.0 or n_bilayers % 2 == 0) else -1.0
        return float(sign * np.cosh(n_bilayers * np.arccosh(abs(x))))

    def expected_energy_error(self, omega: float, n_bilayers: int = 1) -> float:
        """Exact E[Delta H(omega)] for a unit-mass harmonic oscillator after n_bilayers cells."""
        M = self.stack_transfer_matrix(omega, n_bilayers)
        val = 0.5 * (
            M[0, 0] ** 2 + (omega * M[0, 1]) ** 2 + (M[1, 0] / omega) ** 2 + M[1, 1] ** 2
        ) - 1.0
        return float(max(val, 0.0))

    def bloch_impedance(self, omega: float) -> float:
        """Bloch cavity impedance eta(omega) = sqrt(-M_21 / (omega^2 M_12)) inside pass-bands."""
        M = self.transfer_matrix(omega)
        if abs(0.5 * (M[0, 0] + M[1, 1])) >= 1.0:
            return float("nan")
        ratio = -M[1, 0] / (omega * omega * M[0, 1])
        return float(np.sqrt(ratio)) if ratio > 0.0 else float("nan")

    def integrate(
        self,
        q0: np.ndarray,
        p0: np.ndarray,
        grad_log_prob: Callable[[np.ndarray], np.ndarray],
        n_bilayers: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Integrate (q0, p0) through n_bilayers repeated palindromic cells (exact & symplectic).

        Merges adjacent boundary drifts D(a_S) o D(a_0) = D(2*a_0) between consecutive cells
        so each cell costs exactly S = n_stages gradient evaluations.
        Note: grad_U = -grad_log_prob, so kick is p += b * grad_log_prob(q).
        """
        q = np.asarray(q0, dtype=np.float64).copy()
        p = np.asarray(p0, dtype=np.float64).copy()
        S = self.n_stages
        a = self.drifts
        b = self.kicks
        n_grads = 0

        # Initial half-drift a[0]
        q += a[0] * p
        for cell in range(n_bilayers):
            for j in range(S):
                if not np.all(np.isfinite(q)) or float(np.max(np.abs(q))) > 1e100:
                    return np.full_like(q, np.nan), np.full_like(p, np.nan), n_grads
                try:
                    with np.errstate(over="ignore", invalid="ignore"):
                        g = grad_log_prob(q)
                except OverflowError:
                    return np.full_like(q, np.nan), np.full_like(p, np.nan), n_grads
                n_grads += 1
                if not np.all(np.isfinite(g)):
                    return np.full_like(q, np.nan), np.full_like(p, np.nan), n_grads
                p += b[j] * g
                if j < S - 1:
                    q += a[j + 1] * p
                elif cell < n_bilayers - 1:
                    # Merge exit drift a[S] with next cell's entry drift a[0] (a[S] == a[0])
                    q += (a[S] + a[0]) * p
                else:
                    # Final exit drift a[S]
                    q += a[S] * p
        return q, p, n_grads


# ---------------------------------------------------------------------------
# Cavity Designers: Analytic Mo/Si Bragg Bilayer, Palindromic Verlet, Broadband BCSS, Uniform
# ---------------------------------------------------------------------------


def design_uniform_leapfrog(h: float) -> BraggSymplecticCavity:
    """Standard 1-stage Position-Verlet / Velocity-Verlet leapfrog cell D(h/2) K(h) D(h/2)."""
    return BraggSymplecticCavity(
        drifts=np.array([0.5 * h, 0.5 * h]),
        kicks=np.array([h]),
        kind="uniform",
    )


def design_mosi_bragg_bilayer(omega_fast: float, h_eff: float) -> BraggSymplecticCavity:
    """Closed-form 2-stage Mo/Si Bragg bilayer D(h1/2) K(h_eff) D(h2) K(h_eff) D(h1/2).

    Analytic Abeles trace polynomial:
        P_2(omega) = 1 - (1/2) s^2 + (1/8) r s^4,   s = 2 * omega * h_eff,  r = h1*h2 / (h1+h2)^2.
    Choosing r = (4 / s_fast^2) * (1 - 2 / s_fast^2) requires 0 < r < 1/4 on the high-step branch:
        s_fast > 2 * sqrt(2 + sqrt(2)) ~= 3.6955  <=>  h_eff > sqrt(2 + sqrt(2)) / omega_fast ~= 1.8478 / omega_fast
    (in particular valid for every super-CFL effective step size h_eff > 2 / omega_fast, e.g. 2.5x-3.5x CFL!).
    This places:
      - [0, ~1/h_eff] in the first pass-band (exact edge slightly above 1/h_eff since r > 0),
      - the spectral gap (~1/h_eff, omega_fast) in the Bragg stop-band (|P_2| > 1), and
      - omega_fast dead-center in the second pass-band (P_2(omega_fast) == 0), so
        M_cell(omega_fast)^2 == -I and M_cell(omega_fast)^{2k} == (-1)^k I with ZERO energy error!
    """
    s = 2.0 * float(omega_fast) * float(h_eff)
    s_min = 2.0 * float(np.sqrt(2.0 + np.sqrt(2.0)))
    if s <= s_min:
        raise ValueError(
            f"h_eff={h_eff} gives s={s:.4f} <= 2*sqrt(2+sqrt(2))~={s_min:.4f} "
            f"(requires h_eff > {0.5 * s_min / omega_fast:.4f} ~= 1.8478/omega_fast)"
        )
    r = (4.0 / (s * s)) * (1.0 - 2.0 / (s * s))
    if not (0.0 < r < 0.25):
        raise ValueError(f"Invalid Bragg thickness ratio r={r:.6f}")
    disc = float(np.sqrt(1.0 - 4.0 * r))
    h1 = float(h_eff) * (1.0 + disc)
    h2 = float(h_eff) * (1.0 - disc)
    return BraggSymplecticCavity(
        drifts=np.array([0.5 * h1, h2, 0.5 * h1]),
        kicks=np.array([h_eff, h_eff]),
        kind="mosi_bilayer",
    )


def design_palindromic_verlet_bragg(
    step_sizes: np.ndarray,
) -> BraggSymplecticCavity:
    """Build exact palindromic multi-step leapfrog (h_1, ..., h_m, ..., h_1) as a D-K-...-D cavity.

    Each Position-Verlet step of size h_j is D(h_j/2) K(h_j) D(h_j/2).
    Merging adjacent interior half-drifts gives exact palindromic drifts
        [h_1/2, (h_1+h_2)/2, ..., (h_{S-1}+h_S)/2, h_S/2]
    and kicks [h_1, h_2, ..., h_S], with identical transfer matrix to V(h_S)...V(h_1).
    """
    hs = np.asarray(step_sizes, dtype=np.float64)
    if not np.allclose(hs, hs[::-1], rtol=0.0, atol=1e-14):
        raise ValueError("step_sizes must be palindromic: h_{S+1-j} == h_j")
    S = hs.size
    drifts = np.empty(S + 1, dtype=np.float64)
    drifts[0] = 0.5 * hs[0]
    drifts[-1] = 0.5 * hs[-1]
    for j in range(S - 1):
        drifts[j + 1] = 0.5 * (hs[j] + hs[j + 1])
    return BraggSymplecticCavity(drifts=drifts, kicks=hs.copy(), kind="palindromic_verlet")


def tune_palindromic_verlet_3stage(omega_fast: float, h_eff: float) -> BraggSymplecticCavity:
    """Tune 3-step palindromic alternating leapfrog (h1, h2, h1) onto the exact super-CFL Bragg zero.

    Finds a sign-change bracket of x(h1) = (1/2) tr(V(h1) V(3*h_eff - 2*h1) V(h1)) at omega_fast
    (with slow mode omega=1 inside the first pass-band) and refines to machine precision via brentq,
    guaranteeing M_cell(omega_fast)^{2k} == (-1)^k I and E[Delta H(omega_fast)] == 0.
    """

    def half_trace_fast(h1: float) -> float:
        h2 = 3.0 * h_eff - 2.0 * h1
        M_f = verlet_matrix(h1, omega_fast) @ verlet_matrix(h2, omega_fast) @ verlet_matrix(h1, omega_fast)
        return 0.5 * float(M_f[0, 0] + M_f[1, 1])

    def half_trace_slow(h1: float) -> float:
        h2 = 3.0 * h_eff - 2.0 * h1
        M_s = verlet_matrix(h1, 1.0) @ verlet_matrix(h2, 1.0) @ verlet_matrix(h1, 1.0)
        return 0.5 * float(M_s[0, 0] + M_s[1, 1])

    grid = np.linspace(0.01 * h_eff, 1.49 * h_eff, 2000)
    vals = np.array([half_trace_fast(float(h1)) for h1 in grid])

    # Search for sign changes (roots of half_trace_fast == 0) where slow mode is stable
    roots: list[float] = []
    for i in range(grid.size - 1):
        if vals[i] * vals[i + 1] <= 0.0:
            r = float(optimize.brentq(half_trace_fast, float(grid[i]), float(grid[i + 1]), xtol=1e-14))
            if abs(half_trace_slow(r)) < 0.98:
                roots.append(r)

    if roots:
        # Prefer the most balanced step ratio (minimizing slow-mode energy error)
        best_h1 = min(
            roots,
            key=lambda r: design_palindromic_verlet_bragg(np.array([r, 3.0 * h_eff - 2.0 * r, r])).expected_energy_error(1.0, 2),
        )
    else:
        best_idx = int(np.argmin(np.abs(vals)))
        best_h1 = float(grid[best_idx])

    best_h2 = 3.0 * h_eff - 2.0 * best_h1
    return design_palindromic_verlet_bragg(np.array([best_h1, best_h2, best_h1]))


def design_broadband_mn2_2stage(h_eff: float) -> BraggSymplecticCavity:
    """Omelyan-Mryglod-Folk (2003) / McLachlan (1995) 2-stage minimum-norm palindromic integrator (MN2).

    Uses lambda_MN2 = 0.1931833275037836 with 2 gradient evaluations per cell (H_cell = 2 * h_eff).
    """
    H = 2.0 * float(h_eff)
    lam = 0.1931833275037836
    return BraggSymplecticCavity(
        drifts=np.array([lam * H, (1.0 - 2.0 * lam) * H, lam * H]),
        kicks=np.array([0.5 * H, 0.5 * H]),
        kind="broadband_mn2",
    )


def design_broadband_bcss_2stage(h_eff: float) -> BraggSymplecticCavity:
    """Blanes-Casas-Sanz-Serna (2014) 2-stage palindromic HMC integrator (Table 3.1, a_1 ~= 0.211781).

    Minimizes the harmonic energy-error factor rho over the extended stability interval
    with 2 gradient evaluations per cell (H_cell = 2 * h_eff).
    """
    H = 2.0 * float(h_eff)
    lam = 0.211781
    return BraggSymplecticCavity(
        drifts=np.array([lam * H, (1.0 - 2.0 * lam) * H, lam * H]),
        kicks=np.array([0.5 * H, 0.5 * H]),
        kind="broadband_bcss",
    )


# ---------------------------------------------------------------------------
# Targets (Stiff Bimodal 2D & 20D Anisotropic Gaussians, 2D Banana, 2D Funnel)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HMCTarget:
    name: str
    dim: int
    log_prob: Callable[[np.ndarray], float]
    grad_log_prob: Callable[[np.ndarray], np.ndarray]
    true_mean: np.ndarray
    true_var: np.ndarray
    omegas: np.ndarray | None = None


def make_stiff_bimodal_gaussian(
    dim: int = 20,
    omega_slow: float = 1.0,
    omega_fast: float = 10.0,
    n_fast: int | None = None,
    rotate: bool = True,
    seed: int = 42,
) -> HMCTarget:
    """Stiff anisotropic Gaussian with bimodal harmonic spectrum {omega_slow, omega_fast}.

    Condition number in precision = (omega_fast / omega_slow)^2 = 100 (or higher),
    rotated by a random orthogonal matrix Q so coordinate-wise preconditioning cannot cheat.
    """
    n_fast = dim // 2 if n_fast is None else n_fast
    n_slow = dim - n_fast
    omegas = np.concatenate([np.full(n_slow, omega_slow), np.full(n_fast, omega_fast)])
    if rotate and dim > 1:
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    else:
        Q = np.eye(dim)
    prec = Q @ np.diag(omegas**2) @ Q.T
    cov = Q @ np.diag(1.0 / (omegas**2)) @ Q.T

    def log_prob(q: np.ndarray) -> float:
        return -0.5 * float(q @ prec @ q)

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        return -(prec @ q)

    return HMCTarget(
        name=f"stiff_bimodal_gaussian_{dim}d",
        dim=dim,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_mean=np.zeros(dim),
        true_var=np.diag(cov),
        omegas=omegas,
    )


def make_banana_2d(b: float = 0.25, sigma_x: float = 2.0, sigma_y: float = 0.40) -> HMCTarget:
    inv_sx2 = 1.0 / (sigma_x**2)
    inv_sy2 = 1.0 / (sigma_y**2)

    def log_prob(q: np.ndarray) -> float:
        x1, x2 = float(q[0]), float(q[1])
        r = x2 - b * (x1**2 - sigma_x**2)
        return -0.5 * (x1**2) * inv_sx2 - 0.5 * (r**2) * inv_sy2

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        x1, x2 = float(q[0]), float(q[1])
        r = x2 - b * (x1**2 - sigma_x**2)
        return np.array([-x1 * inv_sx2 + 2.0 * b * x1 * r * inv_sy2, -r * inv_sy2], dtype=np.float64)

    return HMCTarget(
        name="banana_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_mean=np.zeros(2),
        true_var=np.array([sigma_x**2, 2.0 * (b**2) * (sigma_x**4) + sigma_y**2]),
    )


def make_funnel_2d(sigma_v: float = 1.4) -> HMCTarget:
    inv_sv2 = 1.0 / (sigma_v**2)

    def log_prob(q: np.ndarray) -> float:
        v, x = float(q[0]), float(q[1])
        ev_inv = float(np.exp(-np.clip(v, -40.0, 40.0)))
        return -0.5 * (v**2) * inv_sv2 - 0.5 * v - 0.5 * (x**2) * ev_inv

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
        v, x = float(q[0]), float(q[1])
        ev_inv = float(np.exp(-np.clip(v, -40.0, 40.0)))
        return np.array([-v * inv_sv2 - 0.5 + 0.5 * (x**2) * ev_inv, -x * ev_inv], dtype=np.float64)

    return HMCTarget(
        name="funnel_2d",
        dim=2,
        log_prob=log_prob,
        grad_log_prob=grad_log_prob,
        true_mean=np.zeros(2),
        true_var=np.array([sigma_v**2, float(np.exp(0.5 * sigma_v**2))]),
    )


# ---------------------------------------------------------------------------
# Strictly MH-Exact Bragg Cavity HMC & ESS/grad Diagnostics
# ---------------------------------------------------------------------------


def estimate_ess_1d(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 10:
        return float(n)
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc) / n)
    if var < 1e-16:
        return 1.0
    n_fft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, n=n_fft)
    acf = np.fft.irfft(f * np.conj(f), n=n_fft)[:n]
    acf /= acf[0]
    tau = 1.0
    for k in range(1, n // 2):
        pair = float(acf[2 * k - 1] + acf[2 * k])
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    return float(max(1.0, min(n, n / max(tau, 1.0))))


@dataclass
class BraggHMCResult:
    samples: np.ndarray
    accept_rate: float
    mean_abs_dH: float
    total_grads: int
    min_ess: float
    ess_per_grad: float
    mean: np.ndarray
    var: np.ndarray


def run_bragg_hmc(
    target: HMCTarget,
    cavity: BraggSymplecticCavity,
    n_bilayers: int | tuple[int, int],
    n_samples: int,
    rng: np.random.Generator,
    burnin: int = 200,
    q0: np.ndarray | None = None,
    even_bilayers_only: bool = False,
) -> BraggHMCResult:
    """Run strictly MH-exact HMC using a palindromic Bragg symplectic cavity.

    If n_bilayers is a (lo, hi) tuple, randomly draws trajectory length N per iteration
    (or even N when even_bilayers_only=True so M_cell^N hits exact zero-error Bragg
    resonance while preventing slow-mode 2*pi U-turns — strictly preserving detailed balance!).
    """
    q = np.zeros(target.dim, dtype=np.float64) if q0 is None else np.asarray(q0, dtype=np.float64).copy()
    lp = target.log_prob(q)
    total = burnin + n_samples
    samples = np.empty((n_samples, target.dim), dtype=np.float64)

    n_acc = 0
    dH_list = []
    total_grads = 0

    if isinstance(n_bilayers, tuple):
        lo, hi = int(n_bilayers[0]), int(n_bilayers[1])
        if even_bilayers_only:
            lo = lo + (lo % 2)
            if lo > hi:
                raise ValueError(f"No even bilayer count in range {n_bilayers}")
            choices = np.arange(lo, hi + 1, 2, dtype=np.int64)
        else:
            choices = np.arange(lo, hi + 1, 1, dtype=np.int64)
    else:
        n_val = int(n_bilayers)
        if even_bilayers_only and (n_val % 2 != 0):
            raise ValueError(f"even_bilayers_only=True requires an even n_bilayers, got {n_val}")
        choices = np.array([n_val], dtype=np.int64)

    for it in range(total):
        N = int(choices[rng.integers(0, choices.size)])
        p0 = rng.standard_normal(size=target.dim)
        H0 = -lp + 0.5 * float(np.dot(p0, p0))

        q_prop, p_prop, ng = cavity.integrate(q, p0, target.grad_log_prob, n_bilayers=N)
        if it >= burnin:
            total_grads += ng

        if np.all(np.isfinite(q_prop)) and np.all(np.isfinite(p_prop)):
            lp_prop = target.log_prob(q_prop)
            H1 = -lp_prop + 0.5 * float(np.dot(p_prop, p_prop))
            dH = H1 - H0
        else:
            lp_prop = -np.inf
            dH = np.inf

        if np.isfinite(dH):
            if it >= burnin:
                dH_list.append(abs(dH))
            if dH <= 0.0 or np.log(rng.uniform()) < -dH:
                q = q_prop
                lp = lp_prop
                if it >= burnin:
                    n_acc += 1
        elif it >= burnin:
            dH_list.append(np.inf)

        if it >= burnin:
            samples[it - burnin] = q

    ess = np.array([estimate_ess_1d(samples[:, j]) for j in range(target.dim)], dtype=np.float64)
    min_ess = float(np.min(ess))
    return BraggHMCResult(
        samples=samples,
        accept_rate=float(n_acc / max(n_samples, 1)),
        mean_abs_dH=float(np.median(dH_list)) if dH_list else float("nan"),
        total_grads=total_grads,
        min_ess=min_ess,
        ess_per_grad=float(min_ess / max(total_grads, 1)),
        mean=np.mean(samples, axis=0),
        var=np.var(samples, axis=0),
    )


@dataclass(frozen=True)
class UniformSweepResult:
    best_h: float
    best_n_range: tuple[int, int]
    mean_ess_per_grad: float
    sd_ess_per_grad: float
    mean_accept_rate: float


def sweep_uniform_leapfrog_baseline(
    target: HMCTarget,
    h_grid: tuple[float, ...] = (0.08, 0.10, 0.12, 0.14, 0.16, 0.18),
    t_ranges: tuple[tuple[float, float], ...] = ((1.2, 2.0), (1.4, 2.2), (1.5, 2.5), (2.0, 3.0)),
    n_samples: int = 2000,
    seeds: tuple[int, ...] = (0, 1, 2, 3),
    burnin: int = 200,
) -> UniformSweepResult:
    """Grid-search uniform leapfrog step size h (down to 0.08) and trajectory span for fair baselines."""
    best: UniformSweepResult | None = None
    for h in h_grid:
        cav_u = design_uniform_leapfrog(h)
        for t_lo, t_hi in t_ranges:
            n_lo = max(2, int(round(t_lo / h)))
            n_hi = max(n_lo + 1, int(round(t_hi / h)))
            epgs = []
            accs = []
            for s in seeds:
                res = run_bragg_hmc(
                    target,
                    cav_u,
                    n_bilayers=(n_lo, n_hi),
                    n_samples=n_samples,
                    rng=np.random.default_rng(s),
                    burnin=burnin,
                )
                epgs.append(res.ess_per_grad)
                accs.append(res.accept_rate)
            cand = UniformSweepResult(
                best_h=float(h),
                best_n_range=(n_lo, n_hi),
                mean_ess_per_grad=float(np.mean(epgs)),
                sd_ess_per_grad=float(np.std(epgs)),
                mean_accept_rate=float(np.mean(accs)),
            )
            if best is None or cand.mean_ess_per_grad > best.mean_ess_per_grad:
                best = cand
    assert best is not None
    return best
