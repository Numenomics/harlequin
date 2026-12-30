"""174 · Autonomous Beckmann Transport / Training-Free Coulomb Flow (arXiv:2608.01692).

Exactness tier: T2 (exact autonomous Coulomb flux + continuous-time Liouville
ODE divergence integrated by RK4 for consistent IS polishing).

Core idea:
    Lift a target distribution mu_1 on R^d onto the hyperplane z = 0 inside
    R^{d+1}, with points p = (x, z) in R^d x R_{>=0}. Using the (d+1)-dimensional
    Coulomb / Poisson electrostatic kernel
        K(p - q) = (1 / omega_{d+1}) * (p - q) / ||p - q||^{d+1},
    where omega_{d+1} = 2 pi^{(d+1)/2} / Gamma((d+1)/2) is the unit sphere area
    in R^{d+1}, define the autonomous, time-independent Coulomb flux field
        E(x, z) = -(2 / omega_{d+1}) * integral [(x - y, z) / (||x - y||^2 + z^2)^{(d+1)/2}] dmu_1(y).

    Exact electrostatic properties:
      1. Zero divergence in the upper half-space z > 0:
             div_{(x,z)} E(x, z) = 0   (exact Beckmann flux conservation).
      2. Exact boundary flux at z -> 0^+:
             lim_{z -> 0^+} (-E_z(x, z)) = mu_1(x)   (Poisson kernel identity).
      3. Far-field monopole symmetry: on a large upper hemisphere S^d_+(R),
             -E(p) . n_hat(p) -> 1 / Area(S^d_+(R))  (uniform inward flux!).
      4. Strict downward monotonicity: E_z(x, z) < 0 everywhere for z > 0, so
         every autonomous streamline dp/dtau = E(p) / ||E(p)|| lands cleanly on
         z = 0 (with self-braking / linear crossing stop) without stalls.

    Training-free construction from unnormalized pi(x):
      Approximate the Coulomb integral with an importance-weighted anchor cloud
      {(y_j, w_j)}_{j=1}^M (zero neural training, zero gradient calls!).
      Because the vertical-slice ODE
          dx/dz = v(x, z) := E_x(x, z) / E_z(x, z),   z: z_0 -> z_end
      is a smooth diffeomorphism from the Poisson/Cauchy source slice
          q_{z_0}(x) = (2 / omega_{d+1}) * z_0 / (||x||^2 + z_0^2)^{(d+1)/2}
      onto z = z_end, integrating the continuous-time Liouville divergence
      div_x v(x, z) along every streamline via RK4 yields the continuous-flow
      pushforward log-density log q_flow(x) up to O(h^4) time-discretization
      error (not the exact Jacobian of the discrete RK4 map). In the exact
      continuous-pushforward limit, the linear normalizing-constant estimator
      Z_hat = mean(pi(x_i) / q_flow(x_i)) is unbiased, while self-normalized IS
      moments and log Z_hat are consistent (asymptotically unbiased, with
      finite-sample ratio / Jensen bias).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import gamma, gammaln, logsumexp


def sphere_area(n: int) -> float:
    """Surface area omega_n of the unit sphere S^{n-1} in R^n."""
    return float(2.0 * (np.pi ** (0.5 * n)) / gamma(0.5 * n))


# ---------------------------------------------------------------------------
# Standard 2D & 6D targets
# ---------------------------------------------------------------------------


def four_modes_log_prob_batch(X: np.ndarray) -> np.ndarray:
    centers = np.array([[-2.5, -2.5], [-2.5, 2.5], [2.5, -2.5], [2.5, 2.5]])
    weights = np.array([0.2, 0.3, 0.3, 0.2])
    sigma = 0.65
    diff = X[:, None, :] - centers[None, :, :]
    log_norm = -np.log(2.0 * np.pi * sigma**2)
    comp = np.log(weights)[None, :] + log_norm - 0.5 * np.sum(diff**2, axis=2) / sigma**2
    return logsumexp(comp, axis=1)


def banana_log_prob_batch(
    X: np.ndarray, a: float = 1.0, b: float = 0.8, c: float = 0.45
) -> np.ndarray:
    x0 = X[:, 0]
    x1 = X[:, 1]
    mean1 = c * (x0 * x0 - a * a)
    return (
        -0.5 * (x0 / a) ** 2
        - 0.5 * ((x1 - mean1) / b) ** 2
        - np.log(2.0 * np.pi * a * b)
    )


def ring_log_prob_batch(
    X: np.ndarray, radius: float = 2.6, width: float = 0.38
) -> np.ndarray:
    r = np.linalg.norm(X, axis=1)
    return -0.5 * ((r - radius) / width) ** 2


def gmm_6d_log_prob_batch(X: np.ndarray) -> np.ndarray:
    centers = np.zeros((2, 6), dtype=np.float64)
    centers[0, 0] = -2.0
    centers[1, 0] = 2.0
    weights = np.array([0.4, 0.6])
    sigma = 0.8
    diff = X[:, None, :] - centers[None, :, :]
    log_norm = -3.0 * np.log(2.0 * np.pi * sigma**2)
    comp = np.log(weights)[None, :] + log_norm - 0.5 * np.sum(diff**2, axis=2) / sigma**2
    return logsumexp(comp, axis=1)


# ---------------------------------------------------------------------------
# Prior distributions: Upper Hemisphere S^d_+(R) & Poisson/Cauchy slice at z_0
# ---------------------------------------------------------------------------


def sample_upper_hemisphere(
    rng: np.random.Generator, n: int, dim: int, radius: float
) -> np.ndarray:
    """Uniform samples on upper hemisphere S^d_+(R) = {(x, z) in R^{d+1} : ||p||=R, z>0}."""
    g = rng.standard_normal((n, dim + 1))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    g[:, -1] = np.abs(g[:, -1])
    # Guard against exact z == 0
    g[:, -1] = np.maximum(g[:, -1], 1e-6)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return radius * g


def sample_poisson_slice(
    rng: np.random.Generator, n: int, dim: int, z0: float
) -> np.ndarray:
    """Exact draws from d-dim Cauchy / Poisson kernel P_{z0}(x) propto z0 / (||x||^2 + z0^2)^{(d+1)/2}.

    Equivalent to multivariate Student-t(nu=1, scale=z0 * I_d):
        x = z0 * g / sqrt(chi2_1),  g ~ N(0, I_d), chi2_1 ~ N(0, 1)^2.
    """
    g = rng.standard_normal((n, dim))
    s = np.abs(rng.standard_normal((n, 1)))
    s = np.maximum(s, 1e-12)
    return z0 * g / s


def log_prob_poisson_slice(X: np.ndarray, z0: float) -> np.ndarray:
    """Exact log-density of P_{z0}(x) = (2 / omega_{d+1}) * z0 / (||x||^2 + z0^2)^{(d+1)/2}."""
    d = X.shape[1]
    log_omega = np.log(2.0) + 0.5 * (d + 1) * np.log(np.pi) - gammaln(0.5 * (d + 1))
    r2 = np.sum(X**2, axis=1) + z0 * z0
    return (np.log(2.0) - log_omega + np.log(z0)) - 0.5 * (d + 1) * np.log(r2)


# ---------------------------------------------------------------------------
# Autonomous Training-Free Coulomb Flux Field
# ---------------------------------------------------------------------------


@dataclass
class CoulombFlowResult:
    samples: np.ndarray  # (N, d) landed on z=z_end
    log_q_flow: np.ndarray  # (N,) continuous-flow pushforward log density (RK4 O(h^4))
    log_weights: np.ndarray  # (N,) log pi(x) - log q_flow(x)
    norm_weights: np.ndarray  # (N,) self-normalized IS weights
    ess: float
    ess_fraction: float
    log_z_est: float
    trajectories: np.ndarray | None  # optional recorded streamlines for visualization


class AutonomousCoulombFlow:
    """Training-free autonomous Beckmann / Coulomb electrostatic transport."""

    def __init__(
        self,
        anchors: np.ndarray,
        anchor_weights: np.ndarray,
        softening: float = 0.0,
    ) -> None:
        """Initialize Coulomb field from weighted target anchors {(y_j, w_j)}.

        Args:
            anchors: (M, d) charge locations on the hyperplane z = 0.
            anchor_weights: (M,) nonnegative normalized weights summing to 1.
            softening: optional Plummer softening eps >= 0 (0.0 for exact div E = 0).
        """
        self.anchors = np.asarray(anchors, dtype=np.float64)
        w = np.asarray(anchor_weights, dtype=np.float64)
        self.weights = w / np.sum(w)
        self.dim = int(self.anchors.shape[1])
        self.softening = float(softening)
        self.omega = sphere_area(self.dim + 1)
        self.prefactor = -2.0 / self.omega

    @classmethod
    def from_unnormalized_target(
        cls,
        log_prob_batch: Callable[[np.ndarray], np.ndarray],
        dim: int,
        n_anchors: int = 1200,
        proposal_scale: float = 3.5,
        softening: float = 0.08,
        seed: int = 0,
    ) -> AutonomousCoulombFlow:
        """Training-free construction directly from unnormalized log_prob via broad IS anchors."""
        rng = np.random.default_rng(seed)
        # Heavy-tailed Student-t(df=4) anchor proposal covers modes and tails safely
        df = 4.0
        g = rng.standard_normal((n_anchors, dim))
        u = rng.chisquare(df, size=(n_anchors, 1))
        anchors = proposal_scale * g / np.sqrt(u / df)

        # Log density of Student-t(df, scale=proposal_scale)
        r2 = np.sum((anchors / proposal_scale) ** 2, axis=1)
        log_q = -0.5 * (df + dim) * np.log1p(r2 / df)
        log_p = log_prob_batch(anchors)
        lw = log_p - log_q
        # Keep finite anchors
        mask = np.isfinite(lw)
        anchors = anchors[mask]
        lw = lw[mask]
        w = np.exp(lw - logsumexp(lw))
        return cls(anchors=anchors, anchor_weights=w, softening=softening)

    def field(self, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate autonomous Coulomb flux E(x, z) = (E_x, E_z) for batch x (N, d), z (N,).

        E(x, z) = -(2 / omega_{d+1}) sum_j w_j (x - y_j, z) / (||x - y_j||^2 + z^2 + eps^2)^{(d+1)/2}.
        """
        diff = x[:, None, :] - self.anchors[None, :, :]  # (N, M, d)
        r2 = (
            np.sum(diff**2, axis=2)
            + (z[:, None] ** 2)
            + (self.softening * self.softening)
        )  # (N, M)
        p = 0.5 * (self.dim + 1)
        inv_r_pow = r2 ** (-p)  # (N, M)
        coef = self.prefactor * self.weights[None, :] * inv_r_pow  # (N, M)
        E_x = np.einsum("nm,nmd->nd", coef, diff)
        E_z = np.sum(coef, axis=1) * z
        return E_x, E_z

    def field_divergence(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Exact analytical (d+1)-dimensional divergence div_{(x,z)} E(x, z).

        When softening == 0 and z > 0, this is identically 0 to machine precision!
        """
        diff = x[:, None, :] - self.anchors[None, :, :]
        r2 = (
            np.sum(diff**2, axis=2)
            + (z[:, None] ** 2)
            + (self.softening * self.softening)
        )
        n = self.dim + 1
        # For K(u) = u / (||u||^2 + eps^2)^{n/2},
        # div K(u) = n / (||u||^2 + eps^2)^{n/2} - n * ||u||^2 / (||u||^2 + eps^2)^{n/2 + 1}
        #          = n * eps^2 / (||u||^2 + eps^2)^{n/2 + 1}.
        u2 = np.sum(diff**2, axis=2) + (z[:, None] ** 2)
        term1 = n * (r2 ** (-0.5 * n))
        term2 = n * u2 * (r2 ** (-0.5 * n - 1.0))
        return self.prefactor * np.sum(self.weights[None, :] * (term1 - term2), axis=1)

    def velocity_and_x_div(
        self, x: np.ndarray, z: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute slice ODE velocity v(x, z) = E_x / E_z and exact div_x v(x, z).

        Let A_x = sum_j c_j (x - y_j), A_z = z * sum_j c_j,
        where c_j = w_j * r_j^{-(d+1)} and r_j^2 = ||x - y_j||^2 + z^2 + eps^2.
        Then v(x, z) = A_x / A_z (the prefactor -2/omega cancels!).
        Exact x-derivatives:
            dc_j / dx = -(d+1) * w_j * r_j^{-(d+3)} * (x - y_j) = -(d+1) * (c_j / r_j^2) * (x - y_j).
            div_x A_x = d * sum_j c_j - (d+1) * sum_j c_j * ||x - y_j||^2 / r_j^2,
            grad_x A_z = -z * (d+1) * sum_j (c_j / r_j^2) * (x - y_j),
            div_x (A_x / A_z) = (div_x A_x) / A_z - (A_x . grad_x A_z) / A_z^2.
        """
        d = self.dim
        diff = x[:, None, :] - self.anchors[None, :, :]  # (N, M, d)
        dx2 = np.sum(diff**2, axis=2)  # (N, M)
        r2 = dx2 + (z * z) + (self.softening * self.softening)
        p = 0.5 * (d + 1)
        c = self.weights[None, :] * (r2 ** (-p))  # (N, M)
        c_over_r2 = c / r2  # (N, M)

        sum_c = np.sum(c, axis=1)  # (N,)
        A_z = z * sum_c  # (N,)
        A_x = np.einsum("nm,nmd->nd", c, diff)  # (N, d)
        v = A_x / A_z[:, None]

        div_Ax = d * sum_c - (d + 1) * np.sum(c_over_r2 * dx2, axis=1)
        grad_Az = -z * (d + 1) * np.einsum("nm,nmd->nd", c_over_r2, diff)
        div_v = div_Ax / A_z - np.sum(A_x * grad_Az, axis=1) / (A_z * A_z)
        return v, div_v

    def integrate_hemisphere_streamlines(
        self,
        p0: np.ndarray,
        dt: float = 0.08,
        max_steps: int = 800,
        record_every: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Integrate autonomous streamlines dp/dtau = E(p) / ||E(p)|| from hemisphere to z=0.

        Uses self-braking step adaptation near z=0 and exact linear crossing stop.
        """
        p = np.asarray(p0, dtype=np.float64).copy()
        n = p.shape[0]
        active = np.ones(n, dtype=bool)
        traj_list = [p.copy()] if record_every > 0 else None

        for step in range(max_steps):
            if not np.any(active):
                break
            idx = np.where(active)[0]
            x_act = p[idx, :-1]
            z_act = p[idx, -1]

            def unit_field(x_in: np.ndarray, z_in: np.ndarray) -> np.ndarray:
                Ex, Ez = self.field(x_in, np.maximum(z_in, 1e-12))
                E = np.column_stack([Ex, Ez])
                norms = np.linalg.norm(E, axis=1, keepdims=True)
                return E / np.maximum(norms, 1e-15)

            k1 = unit_field(x_act, z_act)
            # Self-braking step size: never step past z=0 by more than one sub-step
            # Since k1[:, -1] < 0, exact distance to plane along k1 is -z_act / k1[:, -1]
            step_to_plane = -z_act / np.minimum(k1[:, -1], -1e-12)
            h = np.minimum(dt, 0.95 * step_to_plane)
            # If close enough to land on z=0 in one crisp linear crossing step:
            landing = step_to_plane <= 1.05 * dt
            if np.any(landing):
                h_land = step_to_plane[landing]
                land_idx = idx[landing]
                p[land_idx, :-1] = p[land_idx, :-1] + h_land[:, None] * k1[landing, :-1]
                p[land_idx, -1] = 0.0
                active[land_idx] = False

            rem = ~landing
            if np.any(rem):
                rem_idx = idx[rem]
                h_r = h[rem][:, None]
                p_r = p[rem_idx]
                k1_r = k1[rem]
                # Midpoint RK2 step for remaining active streamlines
                p_mid = p_r + 0.5 * h_r * k1_r
                k2_r = unit_field(p_mid[:, :-1], p_mid[:, -1])
                p_next = p_r + h_r * k2_r
                # Crossing interpolation safeguard if midpoint crossed z <= 0
                crossed = p_next[:, -1] <= 0.0
                if np.any(crossed):
                    frac = p_r[crossed, -1] / np.maximum(
                        p_r[crossed, -1] - p_next[crossed, -1], 1e-15
                    )
                    p_next[crossed, :-1] = p_r[crossed, :-1] + frac[:, None] * (
                        p_next[crossed, :-1] - p_r[crossed, :-1]
                    )
                    p_next[crossed, -1] = 0.0
                    active[rem_idx[crossed]] = False
                p[rem_idx] = p_next

            if traj_list is not None and (step + 1) % record_every == 0:
                traj_list.append(p.copy())

        traj = np.stack(traj_list, axis=0) if traj_list is not None else None
        return p[:, :-1], traj

    def transport_from_slice(
        self,
        x0: np.ndarray,
        z0: float = 8.0,
        z_end: float = 0.02,
        n_steps: int = 36,
        record_trajectories: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Integrate dx/dz = v(x, z) and continuous Liouville d(log|det J|)/dz = div_x v via RK4.

        Using logarithmic z-grid u = log(z) from log(z0) down to log(z_end):
            dz/du = z  =>  dx/du = z * v(x, z),   d(log|det J|)/du = z * div_x v(x, z).
        Going from u0 = log(z0) to u1 = log(z_end) (so du < 0):
            log q(x(z_end)) = log q(x0) - integral_{u0}^{u1} z * div_x v(x, z) du.

        Note: integrating continuous div_x v via RK4 approximates the continuous-time
        ODE flow log-Jacobian with O(h^4) time-discretization error rather than the
        exact discrete Jacobian of the finite-step RK4 map.
        """
        x = np.asarray(x0, dtype=np.float64).copy()
        n = x.shape[0]
        log_det_j = np.zeros(n, dtype=np.float64)

        u_grid = np.linspace(np.log(z0), np.log(z_end), n_steps + 1)
        traj_list = (
            [np.column_stack([x, np.full(n, z0)])] if record_trajectories else None
        )

        for i in range(n_steps):
            u_a = float(u_grid[i])
            u_b = float(u_grid[i + 1])
            h = u_b - u_a  # negative!
            u_m = 0.5 * (u_a + u_b)
            za, zm, zb = np.exp(u_a), np.exp(u_m), np.exp(u_b)

            v1, d1 = self.velocity_and_x_div(x, za)
            kx1, kl1 = za * v1, za * d1

            v2, d2 = self.velocity_and_x_div(x + 0.5 * h * kx1, zm)
            kx2, kl2 = zm * v2, zm * d2

            v3, d3 = self.velocity_and_x_div(x + 0.5 * h * kx2, zm)
            kx3, kl3 = zm * v3, zm * d3

            v4, d4 = self.velocity_and_x_div(x + h * kx3, zb)
            kx4, kl4 = zb * v4, zb * d4

            # Continuous-time RK4 update (O(h^4) time-discretization error vs discrete map Jacobian)
            x = x + (h / 6.0) * (kx1 + 2.0 * kx2 + 2.0 * kx3 + kx4)
            log_det_j = log_det_j + (h / 6.0) * (kl1 + 2.0 * kl2 + 2.0 * kl3 + kl4)

            if traj_list is not None:
                traj_list.append(np.column_stack([x, np.full(n, zb)]))

        traj = np.stack(traj_list, axis=0) if traj_list is not None else None
        return x, log_det_j, traj

    def sample_and_polish(
        self,
        log_prob_batch: Callable[[np.ndarray], np.ndarray],
        n_samples: int = 2000,
        z0: float = 8.0,
        z_end: float = 0.02,
        n_steps: int = 36,
        seed: int = 0,
        record_trajectories: bool = False,
    ) -> CoulombFlowResult:
        """Draw from Poisson slice q_{z0}, integrate to z_end, and compute IS polishing weights.

        In the exact continuous-pushforward limit (h -> 0), the linear normalizing-constant
        estimator Z_hat = mean(exp(log_w)) is unbiased; self-normalized IS moments and
        log Z_hat = log(Z_hat) are consistent (asymptotically unbiased, with finite-sample
        ratio / Jensen bias and O(h^4) RK4 time-discretization error).
        """
        rng = np.random.default_rng(seed)
        x0 = sample_poisson_slice(rng, n_samples, self.dim, z0)
        log_q0 = log_prob_poisson_slice(x0, z0)

        x_land, log_det_j, traj = self.transport_from_slice(
            x0, z0=z0, z_end=z_end, n_steps=n_steps, record_trajectories=record_trajectories
        )
        # Change of variables: q_flow(T(x0)) = q0(x0) / |det dT/dx0|
        log_q_flow = log_q0 - log_det_j
        log_pi = log_prob_batch(x_land)
        log_w = log_pi - log_q_flow

        log_z_est = float(logsumexp(log_w) - np.log(n_samples))
        norm_w = np.exp(log_w - logsumexp(log_w))
        ess = float(1.0 / np.sum(norm_w**2))

        return CoulombFlowResult(
            samples=x_land,
            log_q_flow=log_q_flow,
            log_weights=log_w,
            norm_weights=norm_w,
            ess=ess,
            ess_fraction=ess / n_samples,
            log_z_est=log_z_est,
            trajectories=traj,
        )


if __name__ == "__main__":
    flow = AutonomousCoulombFlow.from_unnormalized_target(
        banana_log_prob_batch, dim=2, n_anchors=1500, proposal_scale=3.0, softening=0.06, seed=1
    )
    res = flow.sample_and_polish(banana_log_prob_batch, n_samples=2000, z0=8.0, seed=2)
    raw_mean = res.samples.mean(axis=0)
    is_mean = np.sum(res.norm_weights[:, None] * res.samples, axis=0)
    is_var = np.sum(res.norm_weights[:, None] * (res.samples - is_mean) ** 2, axis=0)
    print(
        f"Banana Coulomb Flow: ESS={res.ess:.0f}/{len(res.samples)} ({100*res.ess_fraction:.1f}%), "
        f"logZ={res.log_z_est:.3f} (true 0.000)"
    )
    print(f"  raw mean={np.round(raw_mean, 3)}, IS mean={np.round(is_mean, 3)}, IS var={np.round(is_var, 3)}")
