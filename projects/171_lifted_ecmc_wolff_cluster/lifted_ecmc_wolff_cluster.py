"""Universal Lifted Event-Chain Monte Carlo (ECMC) & Embedded-Cluster Reflection (Wild DNA #171, T2 exact).

Implements TWO exact, rejection-free non-reversible / collective-move physics samplers:

1. Factorized Lifted Event-Chain Monte Carlo (ECMC, arXiv:2610.01659):
   Decomposes the target potential into factors U(x) = sum_M U_M(x_M). An active
   coordinate `a` moves ballistically at unit velocity v in {-1, +1} while each
   factor M containing `a` runs an independent inhomogeneous Poisson event clock
   with rate:

       lambda_M(t) = max(0, v * d U_M(x + t v e_a) / d x_a).

   Event times are sampled EXACTLY via closed-form analytical inversion (for
   quadratic unary/pairwise factors) or exact Lewis-Shedler Poisson thinning with
   mathematically rigorous segment upper bounds (for Ring, Four Modes, and
   quartic anharmonic potentials). When factor M* triggers, exact global balance is
   preserved rejection-free via minimum-reflection lifting (Suwa-Todo / direct
   baton handoff): for translation-invariant pairwise bonds U_{ij}(x_i - x_j), the
   velocity baton transfers deterministically (a, v) -> (b, v) with zero reflection!

2. Continuous Embedded-Cluster Hyperplane Reflection (Wolff Fortuin-Kasteleyn):
   Given a reflection involution R (e.g. R(x_i) = -x_i on a coupled chain or
   hyperplane reflection R(x) = x - 2 ((x - c) . n) n), grows a Fortuin-Kasteleyn
   cluster C by activating coupled bonds (i, j) with exact probability:

       p_{ij} = 1 - exp(-max(0, U_{ij}(R(x_i), x_j) - U_{ij}(x_i, x_j)))

   and reflects every site in C simultaneously. When unary terms are reflection-
   symmetric, boundary bond factors cancel the Boltzmann ratio identically, giving
   EXACT acceptance alpha === 1 (rejection-free!) across massive energy barriers
   and zero-density mode chasms.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np


# ===========================================================================
# Part 1: Universal Factorized Lifted Event-Chain Monte Carlo (ECMC)
# ===========================================================================


class Factor(ABC):
    """Base class for a potential factor U_M(x_M) in Factorized Lifted ECMC."""

    def __init__(self, vars: tuple[int, ...]) -> None:
        self.vars = tuple(int(v) for v in vars)

    @abstractmethod
    def grad_vars(self, x: np.ndarray) -> np.ndarray:
        """Return partial derivatives [dU_M/dx_k for k in self.vars]."""

    @abstractmethod
    def next_event(
        self,
        x: np.ndarray,
        active_var: int,
        vel: float,
        max_dt: float,
        rng: np.random.Generator,
    ) -> tuple[float, bool]:
        """Sample exact first Poisson event time on [0, max_dt].

        Returns (dt, fired). If fired is False, no event occurred in [0, max_dt]
        and dt == max_dt.
        """


class QuadraticUnaryFactor(Factor):
    """Exact analytical factor U(x_i) = 0.5 * k * (x_i - center)^2."""

    def __init__(self, var: int, stiffness: float, center: float = 0.0) -> None:
        super().__init__((var,))
        self.var = int(var)
        self.k = float(stiffness)
        self.center = float(center)

    def grad_vars(self, x: np.ndarray) -> np.ndarray:
        return np.array([self.k * (x[self.var] - self.center)], dtype=np.float64)

    def next_event(
        self,
        x: np.ndarray,
        active_var: int,
        vel: float,
        max_dt: float,
        rng: np.random.Generator,
    ) -> tuple[float, bool]:
        assert active_var == self.var
        if self.k <= 0.0:
            return max_dt, False
        u = float(x[self.var] - self.center)
        vu = vel * u
        e = float(rng.exponential(1.0))
        z0 = max(0.0, vu)
        wait = max(0.0, -vu)
        tau = wait + float(np.sqrt(z0 * z0 + 2.0 * e / self.k)) - z0
        if tau < max_dt:
            return tau, True
        return max_dt, False


class QuadraticPairFactor(Factor):
    """Exact analytical translation-invariant bond U(x_i, x_j) = 0.5 * J * (x_i - x_j)^2."""

    def __init__(self, var_i: int, var_j: int, coupling: float) -> None:
        super().__init__((var_i, var_j))
        self.i = int(var_i)
        self.j = int(var_j)
        self.J = float(coupling)

    def grad_vars(self, x: np.ndarray) -> np.ndarray:
        d = self.J * (x[self.i] - x[self.j])
        return np.array([d, -d], dtype=np.float64)

    def next_event(
        self,
        x: np.ndarray,
        active_var: int,
        vel: float,
        max_dt: float,
        rng: np.random.Generator,
    ) -> tuple[float, bool]:
        if self.J <= 0.0:
            return max_dt, False
        other = self.j if active_var == self.i else self.i
        u = float(x[active_var] - x[other])
        vu = vel * u
        e = float(rng.exponential(1.0))
        z0 = max(0.0, vu)
        wait = max(0.0, -vu)
        tau = wait + float(np.sqrt(z0 * z0 + 2.0 * e / self.J)) - z0
        if tau < max_dt:
            return tau, True
        return max_dt, False


class ThinningFactor(Factor):
    """Exact Lewis-Shedler Poisson thinning factor given a rigorous segment upper bound."""

    def __init__(
        self,
        vars: tuple[int, ...],
        grad_fn: Callable[[np.ndarray], np.ndarray],
        upper_bound_fn: Callable[[np.ndarray, int, float, float], float],
        max_horizon: float = 0.5,
    ) -> None:
        super().__init__(vars)
        self._grad_fn = grad_fn
        self._upper_bound_fn = upper_bound_fn
        self.max_horizon = float(max_horizon)
        self.var_to_pos = {v: idx for idx, v in enumerate(self.vars)}

    def grad_vars(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._grad_fn(x), dtype=np.float64)

    def next_event(
        self,
        x: np.ndarray,
        active_var: int,
        vel: float,
        max_dt: float,
        rng: np.random.Generator,
    ) -> tuple[float, bool]:
        horizon = min(float(max_dt), self.max_horizon)
        lam_bar = float(self._upper_bound_fn(x, active_var, vel, horizon))
        if lam_bar <= 1e-15:
            return horizon, False

        pos = self.var_to_pos[active_var]
        t = 0.0
        x_cur = x.copy()
        while t < horizon:
            dt_prop = float(rng.exponential(1.0 / lam_bar))
            if t + dt_prop >= horizon:
                return horizon, False
            t += dt_prop
            x_cur[active_var] = x[active_var] + vel * t
            g_active = float(self._grad_fn(x_cur)[pos])
            lam_true = max(0.0, vel * g_active)
            if lam_true > lam_bar * (1.0 + 1e-7) + 1e-9:
                raise RuntimeError(
                    f"Poisson thinning upper bound violated: true={lam_true} > bound={lam_bar}"
                )
            if rng.random() * lam_bar < lam_true:
                return t, True
        return horizon, False


def _lifting_handoff(
    factor_vars: tuple[int, ...],
    grad: np.ndarray,
    active_var: int,
    vel: float,
    rng: np.random.Generator,
) -> tuple[int, float, bool]:
    """Exact minimum-reflection global-balance lifting rule (Suwa-Todo / direct lifting).

    Returns (next_active_var, next_vel, was_handoff).
    """
    m = len(factor_vars)
    if m == 1:
        return active_var, -vel, False

    idx_a = factor_vars.index(active_var)
    if m == 2:
        idx_b = 1 - idx_a
        ga = abs(float(grad[idx_a]))
        gb = abs(float(grad[idx_b]))
        if ga <= 1e-15:
            return active_var, -vel, False
        p_handoff = min(1.0, gb / ga)
        if rng.random() < p_handoff:
            next_v = -1.0 if grad[idx_b] > 0.0 else 1.0
            return factor_vars[idx_b], next_v, True
        return active_var, -vel, False

    # General m >= 3: exact Suwa-Todo zero-bias minimum-reflection allocation on weights |g_k|
    w = np.abs(grad)
    wa = float(w[idx_a])
    if wa <= 1e-15:
        return active_var, -vel, False
    order = np.argsort(-w)  # descending so max weight comes first (optimal Suwa-Todo)
    w_ord = w[order]
    cum = np.cumsum(w_ord)
    w_max = float(w_ord[0])
    pos_a = int(np.where(order == idx_a)[0][0])

    # Transition flow v_{pos_a -> j} under Suwa-Todo cyclic allocation
    s_a_prev = 0.0 if pos_a == 0 else float(cum[pos_a - 1])
    s_a = float(cum[pos_a])
    probs = np.zeros(m, dtype=np.float64)
    for j in range(m):
        s_j_prev = 0.0 if j == 0 else float(cum[j - 1])
        s_j = float(cum[j])
        delta_ij = s_a_prev - s_j_prev + w_max
        flow = max(0.0, min(delta_ij, s_a - s_j_prev, s_j - s_a_prev, float(w_ord[pos_a]) + float(w_ord[j]) - delta_ij))
        # Simpler exact circular-shift overlap on [0, W]:
        # interval A = [s_a_prev, s_a], shifted target J = [s_j_prev - w_max, s_j - w_max] mod W
        W = float(cum[-1])
        a0, a1 = s_a_prev, s_a
        b0, b1 = (s_j_prev - w_max) % W, (s_j - w_max) % W
        if b0 <= b1:
            overlap = max(0.0, min(a1, b1) - max(a0, b0))
        else:
            overlap = max(0.0, min(a1, W) - max(a0, b0)) + max(0.0, min(a1, b1) - max(a0, 0.0))
        probs[order[j]] = overlap / wa

    probs /= np.sum(probs)
    chosen_idx = int(rng.choice(m, p=probs))
    if chosen_idx == idx_a:
        return active_var, -vel, False
    next_v = -1.0 if grad[chosen_idx] > 0.0 else 1.0
    return factor_vars[chosen_idx], next_v, True


@dataclass
class ECMCConfig:
    """Configuration for Factorized Lifted Event-Chain Monte Carlo."""

    sample_interval: float = 1.5  # Travel distance between recorded unweighted samples
    refresh_interval: float = 4.0  # Travel distance before refreshing active (a, v)
    max_events_per_sample: int = 5000


@dataclass
class ECMCResult:
    """Samples and event diagnostics from Lifted ECMC (rejection-free, alpha === 1)."""

    samples: np.ndarray
    n_events: int
    n_handoffs: int
    n_reflections: int
    accept_rate: float = 1.0  # Rejection-free PDMP


class LiftedECMC:
    """Universal rejection-free Factorized Lifted Event-Chain Monte Carlo sampler."""

    def __init__(
        self,
        dim: int,
        factors: list[Factor],
        config: ECMCConfig | None = None,
    ) -> None:
        self.dim = int(dim)
        self.factors = list(factors)
        self.config = config or ECMCConfig()
        # Adjacency index: coordinate -> list of incident factors
        self.var_factors: list[list[Factor]] = [[] for _ in range(self.dim)]
        for f in self.factors:
            for v in f.vars:
                self.var_factors[v].append(f)

    def sample(
        self,
        x_init: np.ndarray,
        n_samples: int,
        burn_in_samples: int = 200,
        seed: int = 0,
    ) -> ECMCResult:
        """Simulate continuous-time lifted ECMC and slice at constant travel intervals."""
        rng = np.random.default_rng(seed)
        x = np.array(x_init, dtype=np.float64, copy=True)
        active = int(rng.integers(0, self.dim))
        vel = 1.0 if rng.random() < 0.5 else -1.0

        total_slices = burn_in_samples + n_samples
        samples = np.empty((n_samples, self.dim), dtype=np.float64)

        t_until_refresh = float(rng.exponential(self.config.refresh_interval))
        n_events = 0
        n_handoffs = 0
        n_reflections = 0

        for slice_idx in range(total_slices):
            t_rem = float(self.config.sample_interval)
            events_this_slice = 0
            while t_rem > 1e-14:
                events_this_slice += 1
                if events_this_slice > self.config.max_events_per_sample:
                    raise RuntimeError("Exceeded max_events_per_sample in LiftedECMC.")

                step_cap = min(t_rem, t_until_refresh)
                best_dt = step_cap
                best_factor: Factor | None = None

                for fac in self.var_factors[active]:
                    dt_f, fired = fac.next_event(x, active, vel, best_dt, rng)
                    if dt_f < best_dt:
                        best_dt = dt_f
                        best_factor = fac if fired else None
                    elif fired and dt_f == best_dt and best_factor is None:
                        best_factor = fac

                # Ballistic straight-line motion of active coordinate
                x[active] += vel * best_dt
                t_rem -= best_dt
                t_until_refresh -= best_dt

                if best_factor is not None:
                    g = best_factor.grad_vars(x)
                    active, vel, handed_off = _lifting_handoff(
                        best_factor.vars, g, active, vel, rng
                    )
                    if slice_idx >= burn_in_samples:
                        n_events += 1
                        if handed_off:
                            n_handoffs += 1
                        else:
                            n_reflections += 1
                elif t_until_refresh <= 1e-14:
                    # Poisson velocity/coordinate refresh for ergodicity
                    active = int(rng.integers(0, self.dim))
                    vel = 1.0 if rng.random() < 0.5 else -1.0
                    t_until_refresh = float(rng.exponential(self.config.refresh_interval))

            if slice_idx >= burn_in_samples:
                samples[slice_idx - burn_in_samples] = x

        return ECMCResult(
            samples=samples,
            n_events=n_events,
            n_handoffs=n_handoffs,
            n_reflections=n_reflections,
            accept_rate=1.0,
        )


# ===========================================================================
# Part 2: Continuous Embedded-Cluster Hyperplane Reflection (Wolff FK)
# ===========================================================================


@dataclass
class WolffResult:
    """Samples and cluster diagnostics from Continuous Wolff Embedded-Cluster Reflection."""

    samples: np.ndarray
    accept_rate: float
    mean_cluster_size: float
    n_cluster_flips: int


class WolffClusterSampler:
    """Continuous embedded-cluster reflection sampler (Fortuin-Kasteleyn bond activation).

    For a coupled system on N sites with edges E, bond potential U_{ij}(x_i, x_j)
    symmetric under reflection R (i.e. U_{ij}(R(x_i), R(x_j)) = U_{ij}(x_i, x_j)),
    and unary potentials U_i(x_i):

        p_{ij} = 1 - exp(-max(0, U_{ij}(R(x_i), x_j) - U_{ij}(x_i, x_j)))

    grows a cluster C via BFS and flips all sites in C simultaneously. When unary
    potentials satisfy U_i(R(x_i)) = U_i(x_i), the acceptance probability is
    IDENTICALLY alpha === 1.0 (rejection-free!).
    """

    def __init__(
        self,
        n_sites: int,
        edges: list[tuple[int, int]],
        bond_potential: Callable[[int, int, float, float], float],
        unary_potential: Callable[[int, float], float] | None = None,
    ) -> None:
        self.n_sites = int(n_sites)
        self.edges = list(edges)
        self.bond_potential = bond_potential
        self.unary_potential = unary_potential
        self.adj: list[list[int]] = [[] for _ in range(self.n_sites)]
        for i, j in self.edges:
            self.adj[i].append(j)
            self.adj[j].append(i)

    def wolff_step(
        self,
        x: np.ndarray,
        rng: np.random.Generator,
        pivot: float = 0.0,
    ) -> tuple[np.ndarray, bool, int]:
        """Single Fortuin-Kasteleyn embedded-cluster reflection around `pivot`: R(u) = 2*pivot - u."""
        seed_site = int(rng.integers(0, self.n_sites))
        in_cluster = np.zeros(self.n_sites, dtype=bool)
        in_cluster[seed_site] = True
        queue: deque[int] = deque([seed_site])
        cluster = [seed_site]

        while queue:
            i = queue.popleft()
            xi = float(x[i])
            r_xi = 2.0 * pivot - xi
            for j in self.adj[i]:
                if in_cluster[j]:
                    continue
                xj = float(x[j])
                du_ij = float(self.bond_potential(i, j, r_xi, xj) - self.bond_potential(i, j, xi, xj))
                if du_ij > 0.0:
                    p_bond = -float(np.expm1(-du_ij))  # 1 - exp(-du_ij), numerically accurate
                    if rng.random() < p_bond:
                        in_cluster[j] = True
                        queue.append(j)
                        cluster.append(j)

        # Residual external unary potential change (identically 0 for symmetric unary potentials)
        du_ext = 0.0
        if self.unary_potential is not None:
            for i in cluster:
                xi = float(x[i])
                du_ext += float(self.unary_potential(i, 2.0 * pivot - xi) - self.unary_potential(i, xi))

        if du_ext <= 1e-14 or np.log(rng.random()) < -du_ext:
            x_new = x.copy()
            for i in cluster:
                x_new[i] = 2.0 * pivot - x[i]
            return x_new, True, len(cluster)
        return x, False, len(cluster)


def hyperplane_reflection_step(
    x: np.ndarray,
    log_prob: Callable[[np.ndarray], float],
    normal: np.ndarray,
    anchor: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, bool]:
    """Exact involutive hyperplane reflection R(x) = x - 2 * ((x - anchor) . normal) * normal.

    When log_prob is symmetric across the hyperplane (e.g. Ring across any line through
    the origin, or symmetric Four Modes across coordinate axes), log_alpha === 0 so
    acceptance is identically 1.0 (rejection-free!).
    """
    n = normal / np.linalg.norm(normal)
    x_ref = x - 2.0 * float(np.dot(x - anchor, n)) * n
    lp_cur = float(log_prob(x))
    lp_ref = float(log_prob(x_ref))
    if not np.isfinite(lp_ref):
        return x, False
    log_alpha = lp_ref - lp_cur
    if log_alpha >= -1e-14 or np.log(rng.random()) < log_alpha:
        return x_ref, True
    return x, False


# ===========================================================================
# Factorized Target Builders (Ring, Four Modes, 10D Gaussian & phi^4 Chains)
# ===========================================================================


def build_ring_2d_ecmc(radius: float = 2.5, sigma: float = 0.30) -> list[Factor]:
    """Single 2D Ring factor U(x, y) = 0.5 * ((sqrt(x^2 + y^2) - R) / sigma)^2 with rigorous thinning bound."""
    inv_s2 = 1.0 / (sigma * sigma)

    def grad_fn(x: np.ndarray) -> np.ndarray:
        r = float(np.hypot(x[0], x[1]))
        if r < 1e-12:
            return np.zeros(2, dtype=np.float64)
        coeff = (r - radius) * inv_s2 / r
        return np.array([coeff * x[0], coeff * x[1]], dtype=np.float64)

    def upper_bound_fn(x: np.ndarray, active_var: int, vel: float, dt: float) -> float:
        r_max = float(np.hypot(x[0], x[1])) + dt
        return (r_max + radius) * inv_s2

    return [ThinningFactor((0, 1), grad_fn, upper_bound_fn, max_horizon=0.4)]


def build_four_modes_2d_ecmc(
    modes: np.ndarray | None = None,
) -> tuple[list[Factor], Callable[[np.ndarray], float]]:
    """2D Four Modes factor with exact rigorous Poisson thinning bound."""
    if modes is None:
        # Atlas 2D Four Modes: (mx, my, sigma, weight)
        modes = np.array(
            [
                [-2.5, -2.2, 0.42, 0.30],
                [2.5, -2.0, 0.42, 0.25],
                [2.4, 2.3, 0.42, 0.25],
                [-2.2, 2.5, 0.45, 0.20],
            ],
            dtype=np.float64,
        )
    centers = modes[:, :2]
    sigmas = modes[:, 2]
    inv_s2 = 1.0 / (sigmas**2)
    log_pref = np.log(modes[:, 3] / (sigmas**2))

    def log_prob(x: np.ndarray) -> float:
        diff = x[None, :] - centers
        exps = log_pref - 0.5 * np.sum(diff**2, axis=1) * inv_s2
        m = float(np.max(exps))
        return float(m + np.log(np.sum(np.exp(exps - m))))

    def grad_u(x: np.ndarray) -> np.ndarray:
        diff = x[None, :] - centers
        exps = log_pref - 0.5 * np.sum(diff**2, axis=1) * inv_s2
        m = float(np.max(exps))
        w = np.exp(exps - m)
        w /= np.sum(w)
        # grad U = -grad log pi = sum_m w_m * (x - mu_m) / sigma_m^2
        return np.sum((w * inv_s2)[:, None] * diff, axis=0)

    def upper_bound_fn(x: np.ndarray, active_var: int, vel: float, dt: float) -> float:
        # Convex combination bound: |dU/dx_a| <= max_m (|x_a - mu_{m,a}| + dt) / sigma_m^2
        return float(np.max((np.abs(x[active_var] - centers[:, active_var]) + dt) * inv_s2))

    return [ThinningFactor((0, 1), grad_u, upper_bound_fn, max_horizon=0.35)], log_prob


def build_coupled_gaussian_chain(
    dim: int = 10,
    mass_sq: float = 0.5,
    coupling: float = 1.5,
) -> tuple[list[Factor], WolffClusterSampler, np.ndarray]:
    """Coupled 1D Gaussian chain U(x) = 0.5*m^2 sum x_i^2 + 0.5*J sum (x_i - x_{i+1})^2.

    Returns (ecmc_factors, wolff_sampler, exact_covariance_matrix).
    """
    factors: list[Factor] = [QuadraticUnaryFactor(i, mass_sq) for i in range(dim)]
    edges = [(i, i + 1) for i in range(dim - 1)]
    for i, j in edges:
        factors.append(QuadraticPairFactor(i, j, coupling))

    # Exact precision matrix Q and covariance Sigma = Q^{-1}
    Q = np.eye(dim, dtype=np.float64) * mass_sq
    for i, j in edges:
        Q[i, i] += coupling
        Q[j, j] += coupling
        Q[i, j] -= coupling
        Q[j, i] -= coupling
    exact_cov = np.linalg.inv(Q)

    def bond_pot(i: int, j: int, xi: float, xj: float) -> float:
        return 0.5 * coupling * (xi - xj) ** 2

    def unary_pot(i: int, xi: float) -> float:
        return 0.5 * mass_sq * xi * xi

    wolff = WolffClusterSampler(dim, edges, bond_pot, unary_pot)
    return factors, wolff, exact_cov


def build_coupled_phi4_chain(
    dim: int = 10,
    well_a: float = 1.4,
    quartic_c: float = 0.8,
    coupling: float = 1.2,
) -> tuple[list[Factor], WolffClusterSampler]:
    """Non-Gaussian ferromagnetic 10D phi^4 double-well chain:
        U(x) = sum_i (c/4) (x_i^2 - a^2)^2 + (J/2) sum_{i} (x_i - x_{i+1})^2.

    Symmetric under global sign flip x -> -x with massive barrier between +a and -a basins!
    """
    factors: list[Factor] = []
    for i in range(dim):
        def make_dw(idx: int):
            def grad_fn(x: np.ndarray) -> np.ndarray:
                xi = float(x[idx])
                return np.array([quartic_c * xi * (xi * xi - well_a * well_a)], dtype=np.float64)

            def bound_fn(x: np.ndarray, active_var: int, vel: float, dt: float) -> float:
                m = abs(float(x[idx])) + dt
                # Rigorous upper bound on |c * u * (u^2 - a^2)| for |u| <= m
                interior_peak = (2.0 / (3.0 * np.sqrt(3.0))) * (well_a**3)
                return quartic_c * max(m * abs(m * m - well_a * well_a), m * m * m, interior_peak) + 1e-6

            return ThinningFactor((idx,), grad_fn, bound_fn, max_horizon=0.35)

        factors.append(make_dw(i))

    edges = [(i, i + 1) for i in range(dim - 1)]
    for i, j in edges:
        factors.append(QuadraticPairFactor(i, j, coupling))

    def bond_pot(i: int, j: int, xi: float, xj: float) -> float:
        return 0.5 * coupling * (xi - xj) ** 2

    def unary_pot(i: int, xi: float) -> float:
        return 0.25 * quartic_c * (xi * xi - well_a * well_a) ** 2

    wolff = WolffClusterSampler(dim, edges, bond_pot, unary_pot)
    return factors, wolff
