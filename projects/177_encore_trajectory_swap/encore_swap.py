"""177 · ENCORE: Trajectory-Space Non-Equilibrium Replica Exchange + Non-Reversible DEO Swaps
(NeurIPS 2026 PriGM + arXiv:2501.16506).

Exactness tier: T2 (exact target-invariant trajectory-space replica exchange).

Core math:
    Consider a temperature/annealing ladder 0 = beta_0 < beta_1 < ... < beta_{L-1} = 1
    bridging a tractable reference pi_0 (exact i.i.d. draws) to the target pi_1 = pi:
        log pi_beta(x) = (1 - beta) * log pi_0(x) + beta * log pi(x).

    Between adjacent levels k and k+1, define a forward non-equilibrium annealed
    bridge F_k that takes state x_k at level k and runs M micro-annealing steps
    along gamma_0 = beta_k < gamma_1 < ... < gamma_M = beta_{k+1}, applying a
    pi_{gamma_m}-reversible MCMC kernel K_{gamma_m}(u_m | u_{m-1}) at each micro-step.
    Let u = (u_0 = x_k, u_1, ..., u_M = x_{k+1}) be the resulting bridge segment.
    Its exact Jarzynski / AIS incremental log-work is:
        Delta W_k(u) = sum_{m=0}^{M-1} [log pi_{gamma_{m+1}}(u_m) - log pi_{gamma_m}(u_m)].

    Define the extended trajectory-space target at level k over full trajectories
    X_k = (x_0, seg_0, seg_1, ..., seg_{k-1}) ending at x_k:
        Pi_k(X_k) = pi_k(x_k) * prod_{j=0}^{k-1} F_tilde_j(seg_j | x_{j+1}),
    where F_tilde_j is the exact time-reversal of F_j.
    Integrating out all past segments yields the EXACT marginal pi_k(x_k)!

    THE ENCORE BREAKTHROUGH — Upward Swaps as Exact O(1) Trajectory Truncations:
        To swap replica k (trajectory X_k) and replica k+1 (trajectory Y_{k+1}):
          - Downward move (k -> k+1): EXTEND X_k forward by one bridge segment
                u_x ~ F_k(. | x_k)  =>  X'_{k+1} = (X_k, u_x).
          - Upward move (k+1 -> k): TRUNCATE Y_{k+1} by simply DROPPING its
            stored last segment u_y  =>  Y'_k = Y_{k+1}[:-1]  (ZERO simulation!).

        In the MH acceptance ratio for (X_k, Y_{k+1}) <-> (Y'_k, X'_{k+1}),
        all earlier reverse kernels F_tilde_0..F_tilde_{k-1} cancel identically,
        and by telescoping detailed balance of K_{gamma_m}, the ratio of
        time-reversed to forward bridge densities simplifies EXACTLY to:
            [Pi_k(Y'_k) Pi_{k+1}(X'_{k+1}) F_k(u_y | y_k)] /
            [Pi_k(X_k)  Pi_{k+1}(Y_{k+1})  F_k(u_x | x_k)]
            = exp(Delta W_k(u_x) - Delta W_k(u_y))!

        Thus exact truncation is mathematically equivalent to the intractable
        time-reversal proposal, cuts bridge compute in half, and preserves
        Pi_0 x Pi_1 x ... x Pi_{L-1} EXACTLY (T2)!

    Non-Reversible Deterministic Even-Odd (DEO) Swaps (arXiv:2501.16506):
        - Level 0 refreshes x_0 ~ pi_0 i.i.d. every sweep (exact Gibbs move on Pi_0).
        - Reversible REO picks Even vs Odd swap pairs at random -> O(L^2) diffusive
          round-trip time.
        - Non-reversible DEO strictly alternates Even -> Odd -> Even -> Odd.
          Each sweep leaves Pi_0 x ... x Pi_{L-1} strictly invariant (global balance),
          giving ballistic index transport and O(L) round-trip time!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.special import logsumexp


# ---------------------------------------------------------------------------
# Targets (log_prob and grad_log_prob for MALA/RWMH bridge kernels)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BridgeTarget:
    name: str
    dim: int
    log_prob: Callable[[np.ndarray], float]
    grad_log_prob: Callable[[np.ndarray], np.ndarray] | None = None


def make_four_modes_target() -> BridgeTarget:
    """2D well-separated asymmetric-weight Four Modes."""
    centers = np.array([[-3.2, -3.2], [-3.2, 3.2], [3.2, -3.2], [3.2, 3.2]])
    weights = np.array([0.15, 0.35, 0.30, 0.20])
    sigma = 0.55
    var = sigma * sigma
    log_w = np.log(weights) - np.log(2.0 * np.pi * var)

    def lp(x: np.ndarray) -> float:
        diff = x[None, :] - centers
        comp = log_w - 0.5 * np.sum(diff**2, axis=1) / var
        return float(logsumexp(comp))

    def glp(x: np.ndarray) -> np.ndarray:
        diff = x[None, :] - centers
        comp = log_w - 0.5 * np.sum(diff**2, axis=1) / var
        resp = np.exp(comp - logsumexp(comp))
        return -np.sum((resp / var)[:, None] * diff, axis=0)

    return BridgeTarget("four_modes_2d", 2, lp, glp)


def make_neals_funnel_target(dim: int = 2, sigma_v: float = 1.8) -> BridgeTarget:
    """d-dimensional Neal's Funnel: v ~ N(0, sigma_v^2), z_i | v ~ N(0, exp(v))."""
    log_2pi = float(np.log(2.0 * np.pi))

    def lp(x: np.ndarray) -> float:
        v = float(x[0])
        if abs(v) > 20.0:
            return -np.inf
        z = x[1:]
        ev = np.exp(-v)
        return float(
            -0.5 * (v / sigma_v) ** 2
            - np.log(sigma_v)
            - 0.5 * log_2pi
            + np.sum(-0.5 * z * z * ev - 0.5 * v - 0.5 * log_2pi)
        )

    def glp(x: np.ndarray) -> np.ndarray:
        v = float(x[0])
        z = x[1:]
        ev = np.exp(-np.clip(v, -20.0, 20.0))
        gv = -v / (sigma_v**2) + 0.5 * float(np.sum(z * z)) * ev - 0.5 * (dim - 1)
        gz = -z * ev
        return np.concatenate([[gv], gz])

    return BridgeTarget(f"neals_funnel_{dim}d", dim, lp, glp)


def make_banana_target(a: float = 1.0, b: float = 0.7, c: float = 0.5) -> BridgeTarget:
    """2D Rosenbrock/Banana: x0 ~ N(0, a^2), x1 | x0 ~ N(c*(x0^2 - a^2), b^2)."""

    def lp(x: np.ndarray) -> float:
        x0, x1 = float(x[0]), float(x[1])
        r = x1 - c * (x0 * x0 - a * a)
        return float(-0.5 * (x0 / a) ** 2 - 0.5 * (r / b) ** 2 - np.log(2.0 * np.pi * a * b))

    def glp(x: np.ndarray) -> np.ndarray:
        x0, x1 = float(x[0]), float(x[1])
        r = x1 - c * (x0 * x0 - a * a)
        g0 = -x0 / (a * a) + (r / (b * b)) * (2.0 * c * x0)
        g1 = -r / (b * b)
        return np.array([g0, g1], dtype=np.float64)

    return BridgeTarget("banana_2d", 2, lp, glp)


# ---------------------------------------------------------------------------
# Trajectory representation & reversible bridge micro-kernel
# ---------------------------------------------------------------------------


@dataclass
class ReplicaTrajectory:
    """Stored forward trajectory from level 0 up to replica level k.

    endpoints[j] is the state x_j at level j (0 <= j <= k).
    seg_works[j] is the exact Jarzynski incremental log-work Delta W_j of the
    forward bridge segment connecting level j to level j+1 (0 <= j <= k-1).
    tracker_id tracks the replica lineage for round-trip measurement!
    """

    endpoints: list[np.ndarray]  # length k + 1
    seg_works: list[float]  # length k
    tracker_id: int
    trip_dir: int  # +1 moving up toward L-1, -1 moving down toward 0

    @property
    def level(self) -> int:
        return len(self.seg_works)

    @property
    def current_state(self) -> np.ndarray:
        return self.endpoints[-1]

    def extend(self, new_state: np.ndarray, seg_work: float) -> ReplicaTrajectory:
        """Return extended trajectory at level k + 1."""
        return ReplicaTrajectory(
            endpoints=self.endpoints + [new_state.copy()],
            seg_works=self.seg_works + [float(seg_work)],
            tracker_id=self.tracker_id,
            trip_dir=self.trip_dir,
        )

    def truncate(self) -> tuple[ReplicaTrajectory, float]:
        """EXACT O(1) upward-swap truncation from level k + 1 to level k."""
        assert self.level >= 1
        dropped_work = self.seg_works[-1]
        return (
            ReplicaTrajectory(
                endpoints=self.endpoints[:-1],
                seg_works=self.seg_works[:-1],
                tracker_id=self.tracker_id,
                trip_dir=self.trip_dir,
            ),
            dropped_work,
        )


def _rwmh_step(
    x: np.ndarray,
    log_p_x: float,
    log_p_fn: Callable[[np.ndarray], float],
    step_scale: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Strictly pi_gamma-reversible symmetric random-walk MH micro-step."""
    y = x + step_scale * rng.standard_normal(x.shape[0])
    lp_y = log_p_fn(y)
    if np.isfinite(lp_y) and np.log(rng.random()) < min(0.0, lp_y - log_p_x):
        return y, lp_y
    return x, log_p_x


def _slice_or_mixed_step(
    x: np.ndarray,
    log_p_x: float,
    log_p_fn: Callable[[np.ndarray], float],
    step_scale: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Mixture of coarse & fine strictly reversible RWMH kernels (handles multi-scale funnels!)."""
    # Randomly pick fine or coarse scale with fixed 50/50 probability (still strictly reversible!)
    s = step_scale if rng.random() < 0.5 else 0.25 * step_scale
    return _rwmh_step(x, log_p_x, log_p_fn, s, rng)


# ---------------------------------------------------------------------------
# ENCORE Sampler (DEO vs REO)
# ---------------------------------------------------------------------------


@dataclass
class ENCOREConfig:
    n_levels: int = 10
    bridge_steps: int = 6  # M micro-annealing steps per adjacent level pair
    ref_scale: float = 3.0
    step_scale_cold: float = 0.55
    step_scale_hot: float = 1.8
    schedule: Literal["deo", "reo"] = "deo"
    # Optional power spacing beta_k = (k / (L-1))^beta_power (higher concentrates near 0)
    beta_power: float = 1.5


@dataclass
class ENCOREResult:
    samples: np.ndarray  # (n_samples, d) from top level L-1 (exact pi!)
    swap_accept_rates: np.ndarray  # (L-1,) acceptance rate per adjacent pair
    mean_swap_accept: float
    round_trips: int  # full 0 -> L-1 -> 0 round trips during production
    round_trip_rate: float  # round_trips / n_sweeps
    betas: np.ndarray


class ENCORESampler:
    """Trajectory-Space Non-Equilibrium Replica Exchange with DEO or REO swaps (T2)."""

    def __init__(
        self,
        target: BridgeTarget,
        cfg: ENCOREConfig | None = None,
        ref_mean: np.ndarray | None = None,
    ) -> None:
        self.target = target
        self.dim = target.dim
        self.cfg = cfg or ENCOREConfig()
        self.ref_mean = (
            np.zeros(self.dim, dtype=np.float64)
            if ref_mean is None
            else np.asarray(ref_mean, dtype=np.float64)
        )
        self.betas = np.linspace(0.0, 1.0, self.cfg.n_levels) ** self.cfg.beta_power
        self._ref_log_norm = -0.5 * self.dim * np.log(
            2.0 * np.pi * (self.cfg.ref_scale**2)
        )

    def log_pi0(self, x: np.ndarray) -> float:
        diff = x - self.ref_mean
        return float(
            self._ref_log_norm - 0.5 * np.dot(diff, diff) / (self.cfg.ref_scale**2)
        )

    def sample_pi0(self, rng: np.random.Generator) -> np.ndarray:
        return self.ref_mean + self.cfg.ref_scale * rng.standard_normal(self.dim)

    def log_pi_beta(self, x: np.ndarray, beta: float) -> float:
        if beta <= 0.0:
            return self.log_pi0(x)
        lp1 = self.target.log_prob(x)
        if not np.isfinite(lp1):
            return -np.inf
        if beta >= 1.0:
            return lp1
        return float((1.0 - beta) * self.log_pi0(x) + beta * lp1)

    def _step_scale(self, beta: float) -> float:
        """Deterministic beta-only step scale (guarantees strict pi_beta reversibility)."""
        return float(
            self.cfg.step_scale_hot * (1.0 - beta) + self.cfg.step_scale_cold * beta
        )

    def forward_bridge(
        self, x_start: np.ndarray, level_k: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, float]:
        """Run M-step annealed forward bridge from beta_k to beta_{k+1}.

        Returns:
            (x_end, delta_W_k): final state at beta_{k+1} and exact Jarzynski log-work.
        """
        b0 = float(self.betas[level_k])
        b1 = float(self.betas[level_k + 1])
        M = self.cfg.bridge_steps
        gammas = np.linspace(b0, b1, M + 1)

        u = x_start.copy()
        delta_w = 0.0

        for m in range(M):
            g_prev = float(gammas[m])
            g_next = float(gammas[m + 1])
            lp_prev = self.log_pi_beta(u, g_prev)
            lp_next = self.log_pi_beta(u, g_next)
            delta_w += lp_next - lp_prev

            # Strictly pi_{g_next}-reversible transition K_{g_next}(u_new | u)
            step_s = self._step_scale(g_next)
            u, _ = _slice_or_mixed_step(
                u, lp_next, lambda z, g=g_next: self.log_pi_beta(z, g), step_s, rng
            )

        return u, float(delta_w)

    def _init_replicas(self, rng: np.random.Generator) -> list[ReplicaTrajectory]:
        """Initialize all L replicas by extending forward from exact pi_0 draws."""
        L = self.cfg.n_levels
        replicas: list[ReplicaTrajectory] = []
        for k in range(L):
            x0 = self.sample_pi0(rng)
            traj = ReplicaTrajectory(
                endpoints=[x0], seg_works=[], tracker_id=k, trip_dir=+1
            )
            for j in range(k):
                x_next, dw = self.forward_bridge(traj.current_state, j, rng)
                traj = traj.extend(x_next, dw)
            replicas.append(traj)
        return replicas

    def sample(
        self,
        n_sweeps: int = 2000,
        burn_in: int = 300,
        seed: int = 0,
    ) -> ENCOREResult:
        """Run ENCORE with DEO or REO swap schedule."""
        rng = np.random.default_rng(seed)
        L = self.cfg.n_levels
        replicas = self._init_replicas(rng)
        next_tracker_id = L

        samples = np.empty((n_sweeps, self.dim), dtype=np.float64)
        swap_attempts = np.zeros(L - 1, dtype=np.int64)
        swap_accepts = np.zeros(L - 1, dtype=np.int64)
        round_trips = 0

        total_sweeps = burn_in + n_sweeps
        for sweep in range(total_sweeps):
            # 1. Exact Gibbs refresh at level 0: x_0 ~ pi_0 i.i.d.
            #    Note: preserve a fresh lineage tracker starting upward from level 0
            replicas[0] = ReplicaTrajectory(
                endpoints=[self.sample_pi0(rng)],
                seg_works=[],
                tracker_id=next_tracker_id,
                trip_dir=+1,
            )
            next_tracker_id += 1

            # 2. Choose pair parity: DEO strictly alternates 0, 1, 0, 1...; REO flips a coin!
            if self.cfg.schedule == "deo":
                parity = sweep % 2
            else:
                parity = int(rng.integers(0, 2))

            # 3. Attempt ENCORE extend/truncate swaps on all disjoint pairs (k, k+1)
            for k in range(parity, L - 1, 2):
                traj_k = replicas[k]
                traj_kp1 = replicas[k + 1]

                # Downward proposal (k -> k+1): extend traj_k forward by one bridge
                x_ext, dw_x = self.forward_bridge(traj_k.current_state, k, rng)
                # Upward proposal (k+1 -> k): EXACT O(1) truncation of traj_kp1!
                traj_trunc, dw_y = traj_kp1.truncate()

                log_alpha = dw_x - dw_y
                if sweep >= burn_in:
                    swap_attempts[k] += 1

                if np.isfinite(log_alpha) and np.log(rng.random()) < min(0.0, log_alpha):
                    if sweep >= burn_in:
                        swap_accepts[k] += 1
                    new_kp1 = traj_k.extend(x_ext, dw_x)
                    new_k = traj_trunc

                    # Update round-trip state flags
                    if k + 1 == L - 1 and new_kp1.trip_dir == +1:
                        # Reached top level L-1! Now reverse flag to track return to 0.
                        new_kp1.trip_dir = -1
                    if k == 0 and new_k.trip_dir == -1:
                        # Completed full 0 -> L-1 -> 0 round trip!
                        if sweep >= burn_in:
                            round_trips += 1
                        new_k.trip_dir = +1

                    replicas[k] = new_k
                    replicas[k + 1] = new_kp1

            if sweep >= burn_in:
                samples[sweep - burn_in] = replicas[L - 1].current_state

        rates = swap_accepts / np.maximum(swap_attempts, 1)
        return ENCOREResult(
            samples=samples,
            swap_accept_rates=rates,
            mean_swap_accept=float(np.mean(rates)),
            round_trips=round_trips,
            round_trip_rate=round_trips / max(n_sweeps, 1),
            betas=self.betas.copy(),
        )


if __name__ == "__main__":
    t = make_four_modes_target()
    for sched in ("reo", "deo"):
        cfg = ENCOREConfig(n_levels=8, bridge_steps=6, ref_scale=3.2, schedule=sched)
        res = ENCORESampler(t, cfg).sample(n_sweeps=2500, burn_in=300, seed=42)
        centers = np.array([[-3.2, -3.2], [-3.2, 3.2], [3.2, -3.2], [3.2, 3.2]])
        assign = np.argmin(
            np.linalg.norm(res.samples[:, None, :] - centers[None, :, :], axis=2), axis=1
        )
        emp = np.bincount(assign, minlength=4) / len(assign)
        print(
            f"ENCORE [{sched.upper()}]: weights={np.round(emp, 4)} (true [0.15, 0.35, 0.30, 0.20]), "
            f"swap_acc={res.mean_swap_accept:.3f}, round_trips={res.round_trips} "
            f"(rate={res.round_trip_rate:.4f}/sweep)"
        )
