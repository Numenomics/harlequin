"""Count-vector orbit-mass estimation under broken exchangeability (issue #10).

Labeled binary configurations z in {0,1}^N fall into exact orbits
O_n = {z : sum(z) = n}, |O_n| = C(N, n).  The orbit mass

    F(n) = sum_{z in O_n} f(z)

is estimated without enumeration by the nonnegative unbiased orbit-sum estimator

    F_hat(n) = (1/m) sum_j f(z_j) / r_n(z_j),   z_j iid r_n on O_n,

for any normalized full-support assignment distribution r_n.  Pseudo-marginal
Metropolis-Hastings runs on (n, z_{1:m}) with a symmetric proposal on n,
accepts with F_hat_prop / F_hat_cur, and keeps the old pool on rejection.
Picking z_j from the retained pool in proportion to f(z_j)/r_n(z_j) restores a
labeled draw with conditional law f(z)/F(n), so the labeled stream targets
f(z) / sum_z f(z) exactly.

Two assignment distributions r_n:

* ``uniform``: r_n(z) = 1/C(N, n).  Under exact exchangeability every weight
  f(z_j)/r_n(z_j) equals F(n), so m = 1 is exact.
* ``tilted``: a conditional-Bernoulli law r_n(z) = exp(theta_n . z) / e_n(exp theta_n)
  (e_n = elementary symmetric polynomial).  It is normalized and full-support on
  O_n for every finite theta_n, is sampled and evaluated in O(N n) by a DP, and
  so works on orbits far too large to enumerate.  theta_n is fitted in a pilot
  phase from ``pilot_draws`` uniform draws per orbit (self-normalized inclusion
  estimates, theta_i = logit pi_i).  The pilot evaluations count against the
  budget.  The fitted proposal is then frozen, so F_hat stays unbiased.

Discrete-only PoC: no continuous external parameter x.  Requires
jax_enable_x64=True (``import shared``).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations
from math import comb, log
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import BudgetExceededError, check_no_nans, check_normalized_weights

LogFBatch = Callable[[jax.Array], jax.Array]   # (k, N) labelings -> (k,) log f
GradLogF = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Evaluation counting
# ---------------------------------------------------------------------------


def new_counter() -> dict[str, int]:
    return {"n_evals": 0, "n_grad": 0}


def total_evals(counter: dict[str, int]) -> int:
    return int(counter["n_evals"]) + int(counter["n_grad"])


def _charge(counter: dict[str, int], key: str, n: int, max_evals: int | None, what: str) -> None:
    if max_evals is not None and total_evals(counter) + n > max_evals:
        raise BudgetExceededError(f"Budget exceeded ({what}): {total_evals(counter) + n} > {max_evals}")
    counter[key] += int(n)


def evaluate_log_f(
    log_f_batch: LogFBatch,
    zs: np.ndarray,
    counter: dict[str, int],
    max_evals: int | None = None,
    what: str = "log_f",
) -> np.ndarray:
    """log f on a batch of labelings, charged one evaluation per row."""
    zs = np.atleast_2d(np.asarray(zs, dtype=np.float64))
    _charge(counter, "n_evals", len(zs), max_evals, what)
    out = np.asarray(log_f_batch(jnp.asarray(zs)), dtype=np.float64).reshape(-1)
    if out.shape[0] != len(zs):
        raise ValueError(f"log_f_batch returned shape {out.shape}, expected ({len(zs)},)")
    check_no_nans(out, name=f"{what}_log_f")
    return out


def evaluate_f(log_f_batch, zs, counter, max_evals=None, what="f") -> np.ndarray:
    return np.exp(evaluate_log_f(log_f_batch, zs, counter, max_evals, what))


# ---------------------------------------------------------------------------
# Exact enumeration (ground truth on small N)
# ---------------------------------------------------------------------------


def enumerate_labeled(N: int) -> np.ndarray:
    """All 2^N binary labelings, shape (2^N, N), by bit decomposition."""
    idx = np.arange(2**N, dtype=np.int64)[:, None]
    return ((idx >> np.arange(N)) & 1).astype(np.float64)


def enumerate_orbit(N: int, n: int) -> np.ndarray:
    """All members of O_n, shape (C(N,n), N), by index combinations."""
    members = np.zeros((comb(N, n), N), dtype=np.float64)
    for r, combo in enumerate(combinations(range(N), n)):
        members[r, list(combo)] = 1.0
    return members


def orbit_size(N: int, n: int) -> int:
    return comb(int(N), int(n))


# ---------------------------------------------------------------------------
# Assignment distributions r_n on O_n
# ---------------------------------------------------------------------------


def _log_esp_suffix(theta: np.ndarray, n: int) -> np.ndarray:
    """E[k, i] = log e_k(exp(theta[i:])) for k = 0..n, i = 0..N (suffix DP)."""
    N = len(theta)
    E = np.full((n + 1, N + 1), -np.inf)
    E[0, :] = 0.0
    for i in range(N - 1, -1, -1):
        for k in range(1, n + 1):
            E[k, i] = np.logaddexp(E[k, i + 1], theta[i] + E[k - 1, i + 1])
    return E


@dataclass(frozen=True)
class TiltedOrbit:
    """Conditional-Bernoulli r_n(z) = exp(theta.z) / e_n(exp theta) on O_n."""

    theta: np.ndarray
    n: int
    log_e: np.ndarray  # suffix DP table

    @classmethod
    def from_theta(cls, theta: np.ndarray, n: int) -> "TiltedOrbit":
        theta = np.asarray(theta, dtype=np.float64)
        return cls(theta=theta, n=int(n), log_e=_log_esp_suffix(theta, int(n)))

    def log_prob(self, zs: np.ndarray) -> np.ndarray:
        return np.atleast_2d(zs) @ self.theta - self.log_e[self.n, 0]

    def sample(self, m: int, rng: np.random.Generator) -> np.ndarray:
        N = len(self.theta)
        zs = np.zeros((m, N))
        for j in range(m):
            r = self.n
            for i in range(N):
                if r == 0:
                    break
                p_in = np.exp(self.theta[i] + self.log_e[r - 1, i + 1] - self.log_e[r, i])
                if rng.uniform() < p_in:
                    zs[j, i] = 1.0
                    r -= 1
        return zs


class OrbitProposal:
    """r_n for every orbit n: ``uniform`` or a pilot-fitted ``tilted`` law."""

    def __init__(self, N: int, tilts: dict[int, TiltedOrbit] | None = None) -> None:
        self.N = int(N)
        self.tilts = tilts
        self.kind = "uniform" if tilts is None else "tilted"

    def draw(self, n: int, m: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """m iid draws from r_n and their log r_n values."""
        if self.tilts is None or n not in self.tilts:
            zs = np.zeros((m, self.N))
            for j in range(m):
                zs[j, rng.choice(self.N, size=n, replace=False)] = 1.0
            return zs, np.full(m, -log(orbit_size(self.N, n)))
        tilt = self.tilts[n]
        zs = tilt.sample(m, rng)
        return zs, tilt.log_prob(zs)

    def log_prob(self, n: int, zs: np.ndarray) -> np.ndarray:
        if self.tilts is None or n not in self.tilts:
            return np.full(len(np.atleast_2d(zs)), -log(orbit_size(self.N, n)))
        return self.tilts[n].log_prob(zs)


def fit_tilted_proposal(
    log_f_batch: LogFBatch,
    N: int,
    pilot_draws: int,
    rng: np.random.Generator,
    counter: dict[str, int],
    max_evals: int | None = None,
    clip: float = 1e-3,
) -> OrbitProposal:
    """Pilot phase: per orbit 0<n<N, fit theta_n = logit(self-normalized inclusion).

    Costs ``pilot_draws * (N - 1)`` evaluations; orbits n = 0, N have one member.
    """
    uniform = OrbitProposal(N)
    tilts: dict[int, TiltedOrbit] = {}
    for n in range(1, N):
        zs, _ = uniform.draw(n, pilot_draws, rng)
        lf = evaluate_log_f(log_f_batch, zs, counter, max_evals, what=f"pilot n={n}")
        w = np.exp(lf - lf.max())
        pi = np.clip((w @ zs) / w.sum(), clip, 1.0 - clip)
        tilts[n] = TiltedOrbit.from_theta(np.log(pi) - np.log1p(-pi), n)
    return OrbitProposal(N, tilts)


# ---------------------------------------------------------------------------
# Orbit-sum estimator and label restoration
# ---------------------------------------------------------------------------


@dataclass
class OrbitSample:
    pool: np.ndarray       # (m, N) draws from r_n
    log_w: np.ndarray      # (m,) log f(z_j) - log r_n(z_j)
    log_F_hat: float       # log of (1/m) sum_j w_j

    @property
    def weights(self) -> np.ndarray:
        return np.exp(self.log_w)

    @property
    def F_hat(self) -> float:
        return float(np.exp(self.log_F_hat))


def orbit_sum_estimate(
    log_f_batch: LogFBatch,
    proposal: OrbitProposal,
    n: int,
    m: int,
    rng: np.random.Generator,
    counter: dict[str, int],
    max_evals: int | None = None,
) -> OrbitSample:
    """One m-draw unbiased estimate of F(n) (m evaluations)."""
    pool, log_r = proposal.draw(int(n), int(m), rng)
    log_w = evaluate_log_f(log_f_batch, pool, counter, max_evals, what=f"orbit n={n}") - log_r
    a = float(log_w.max())
    return OrbitSample(pool=pool, log_w=log_w, log_F_hat=a + float(np.log(np.mean(np.exp(log_w - a)))))


def restore_label(pool: np.ndarray, log_w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pick z_j with probability proportional to its summand f(z_j)/r_n(z_j)."""
    p = np.exp(log_w - np.max(log_w))
    p /= p.sum()
    check_normalized_weights(p)
    return pool[int(rng.choice(len(pool), p=p))].copy()


# ---------------------------------------------------------------------------
# Pseudo-marginal MH on (n, z_{1:m})
# ---------------------------------------------------------------------------


@dataclass
class ChainResult:
    labels: np.ndarray      # (n_keep, N) labeled draws
    counts: np.ndarray      # (n_keep,) count n (orbit chain only)
    log_F_hat: np.ndarray   # (n_keep,) retained log F_hat (orbit chain only)
    accept_rate: float
    n_steps: int


def orbit_pmh(
    log_f_batch: LogFBatch,
    N: int,
    proposal: OrbitProposal,
    m: int,
    n_steps: int,
    burn_in: int,
    seed: int,
    n0: int | None = None,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
    stop_evals: int | None = None,
) -> ChainResult:
    """Pseudo-marginal MH over n with n -> n +/- 1 proposals and pool retention.

    Off-range proposals (n' < 0 or n' > N) are rejected without evaluation; the
    walk is symmetric so no Hastings correction is needed.  ``stop_evals``
    ends the chain once the next proposal would exceed that many evaluations
    (for budget-matched comparisons); ``max_evals`` raises instead.
    """
    rng = np.random.default_rng(seed)
    counter = new_counter() if counter is None else counter
    n_cur = N // 2 if n0 is None else int(n0)
    cur = orbit_sum_estimate(log_f_batch, proposal, n_cur, m, rng, counter, max_evals)

    labels, counts, logF = [], [], []
    n_acc = 0
    steps = n_steps
    for t in range(n_steps):
        if stop_evals is not None and total_evals(counter) + m > stop_evals:
            steps = t
            break
        n_prop = n_cur + (1 if rng.uniform() < 0.5 else -1)
        if 0 <= n_prop <= N:
            prop = orbit_sum_estimate(log_f_batch, proposal, n_prop, m, rng, counter, max_evals)
            if np.log(rng.uniform()) < prop.log_F_hat - cur.log_F_hat:
                n_cur, cur = n_prop, prop
                n_acc += 1
        if t >= burn_in:
            labels.append(restore_label(cur.pool, cur.log_w, rng))
            counts.append(n_cur)
            logF.append(cur.log_F_hat)
    return ChainResult(
        labels=np.asarray(labels).reshape(-1, N),
        counts=np.asarray(counts, dtype=np.int64),
        log_F_hat=np.asarray(logF),
        accept_rate=n_acc / max(steps, 1),
        n_steps=steps,
    )


# ---------------------------------------------------------------------------
# Baseline 1: labeled single-site Gibbs (one new evaluation per site)
# ---------------------------------------------------------------------------


def labeled_gibbs(
    log_f_batch: LogFBatch,
    N: int,
    n_sweeps: int,
    burn_in: int,
    seed: int,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
) -> ChainResult:
    """Systematic-scan Gibbs; caches log f(z) so each site update costs one evaluation."""
    rng = np.random.default_rng(seed)
    counter = new_counter() if counter is None else counter
    z = rng.integers(0, 2, size=N).astype(np.float64)
    lf = float(evaluate_log_f(log_f_batch, z, counter, max_evals, what="gibbs_init")[0])
    out = np.zeros((max(n_sweeps - burn_in, 0), N))
    for t in range(n_sweeps):
        for i in range(N):
            z_flip = z.copy()
            z_flip[i] = 1.0 - z_flip[i]
            lf_flip = float(evaluate_log_f(log_f_batch, z_flip, counter, max_evals, what="gibbs")[0])
            # P(z_i = flipped value | z_-i) = f(z_flip) / (f(z) + f(z_flip))
            if rng.uniform() < 1.0 / (1.0 + np.exp(lf - lf_flip)):
                z, lf = z_flip, lf_flip
        if t >= burn_in:
            out[t - burn_in] = z
    return ChainResult(labels=out, counts=out.sum(1).astype(np.int64), log_F_hat=np.zeros(0),
                       accept_rate=float("nan"), n_steps=n_sweeps)


# ---------------------------------------------------------------------------
# Baseline 2: locally balanced multi-flip (Gibbs-with-Gradients k=1..3; issue #12)
# ---------------------------------------------------------------------------


def _log_prob_ordered(logits: np.ndarray, order: tuple[int, ...]) -> float:
    mask = np.ones(len(logits), dtype=bool)
    lp = 0.0
    for idx in order:
        avail = logits[mask]
        a = avail.max()
        lp += float(logits[idx] - (a + np.log(np.exp(avail - a).sum())))
        mask[idx] = False
    return lp


def _log_prob_set(logits: np.ndarray, indices: tuple[int, ...]) -> float:
    lps = np.array([_log_prob_ordered(logits, p) for p in permutations(indices)])
    a = lps.max()
    return float(a + np.log(np.exp(lps - a).sum()))


def _sample_set(rng: np.random.Generator, logits: np.ndarray, k: int) -> tuple[int, ...]:
    mask = np.ones(len(logits), dtype=bool)
    chosen = []
    for _ in range(k):
        avail = np.flatnonzero(mask)
        p = np.exp(logits[avail] - logits[avail].max())
        idx = int(avail[rng.choice(len(avail), p=p / p.sum())])
        chosen.append(idx)
        mask[idx] = False
    return tuple(chosen)


def locally_balanced_flips(
    log_f_batch: LogFBatch,
    grad_log_f: GradLogF,
    N: int,
    n_steps: int,
    burn_in: int,
    seed: int,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
    sharpness: float = 0.65,
) -> ChainResult:
    """Flip k in {1,2,3} sites (probs .45/.35/.20) chosen by softmax of locally
    balanced logits sharpness*(1-2x)*grad, without replacement; exact MH with
    unordered-set forward/reverse proposal probabilities.  2 evaluations/step
    (log f + gradient at the proposal)."""
    rng = np.random.default_rng(seed)
    counter = new_counter() if counter is None else counter

    def logits(x, g):
        return np.clip(sharpness * (1.0 - 2.0 * x) * g, -30.0, 30.0)

    def grad(x):
        _charge(counter, "n_grad", 1, max_evals, "lbf_grad")
        return np.asarray(grad_log_f(x), dtype=np.float64)

    x = rng.integers(0, 2, size=N).astype(np.float64)
    lp = float(evaluate_log_f(log_f_batch, x, counter, max_evals, what="lbf")[0])
    g = grad(x)
    out = np.zeros((max(n_steps - burn_in, 0), N))
    n_acc = 0
    for t in range(n_steps):
        k = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
        fwd = logits(x, g)
        idx = _sample_set(rng, fwd, k)
        x_prop = x.copy()
        x_prop[list(idx)] = 1.0 - x_prop[list(idx)]
        lp_prop = float(evaluate_log_f(log_f_batch, x_prop, counter, max_evals, what="lbf")[0])
        g_prop = grad(x_prop)
        log_alpha = lp_prop + _log_prob_set(logits(x_prop, g_prop), idx) - lp - _log_prob_set(fwd, idx)
        if np.log(rng.uniform()) < log_alpha:
            x, lp, g = x_prop, lp_prop, g_prop
            n_acc += 1
        if t >= burn_in:
            out[t - burn_in] = x
    return ChainResult(labels=out, counts=out.sum(1).astype(np.int64), log_F_hat=np.zeros(0),
                       accept_rate=n_acc / max(n_steps, 1), n_steps=n_steps)


# ---------------------------------------------------------------------------
# Synthetic broken-exchangeability target
# ---------------------------------------------------------------------------


def make_linear_target(N: int, delta: float, a: float = 0.0) -> tuple[LogFBatch, GradLogF]:
    """log f(z) = a n + delta v.z with v_i = i/N.  delta = 0 is exactly
    exchangeable; delta -> inf makes z = all-ones dominate.  Returns
    (batched log f, gradient of its continuous extension)."""
    v = np.arange(1, N + 1, dtype=np.float64) / N
    vj = jnp.asarray(v)

    @jax.jit
    def log_f_batch(zs: jax.Array) -> jax.Array:
        return a * zs.sum(axis=1) + delta * (zs @ vj)

    g = a + delta * v
    return log_f_batch, (lambda z: g.copy())


# ---------------------------------------------------------------------------
# Exact truth and error metrics
# ---------------------------------------------------------------------------


@dataclass
class ExactDist:
    states: np.ndarray        # (2^N, N)
    p: np.ndarray             # (2^N,) exact labeled posterior
    inclusion: np.ndarray     # (N,)
    count_dist: np.ndarray    # (N+1,)
    F_orbit: np.ndarray       # (N+1,) F(n)
    F_total: float
    dominant_index: int
    n_effective_labelings: float   # exp(entropy)

    @property
    def dominant_prob(self) -> float:
        return float(self.p[self.dominant_index])


def exact_distribution(log_f_batch: LogFBatch, N: int) -> ExactDist:
    states = enumerate_labeled(N)
    f = evaluate_f(log_f_batch, states, new_counter(), what="exact")
    p = f / f.sum()
    counts = states.sum(1).astype(int)
    pos = p[p > 0]
    return ExactDist(
        states=states,
        p=p,
        inclusion=p @ states,
        count_dist=np.bincount(counts, weights=p, minlength=N + 1),
        F_orbit=np.bincount(counts, weights=f, minlength=N + 1),
        F_total=float(f.sum()),
        dominant_index=int(np.argmax(p)),
        n_effective_labelings=float(np.exp(-np.sum(pos * np.log(pos)))),
    )


@dataclass
class Metrics:
    inclusion_max_err: float
    count_tvd: float
    label_tvd: float
    count_dist: np.ndarray

    @property
    def combined_err(self) -> float:
        return self.inclusion_max_err + self.count_tvd + self.label_tvd


def empirical_metrics(samples: np.ndarray, exact: ExactDist) -> Metrics:
    N = exact.states.shape[1]
    s = np.asarray(samples)
    if s.ndim != 2 or s.shape[1] != N or len(s) == 0:
        raise ValueError(f"samples must be (n_keep>0, {N}); got {s.shape}")
    codes = (s.astype(np.int64) << np.arange(N)).sum(1)   # matches enumerate_labeled order
    label_dist = np.bincount(codes, minlength=2**N) / len(s)
    count_dist = np.bincount(s.sum(1).astype(int), minlength=N + 1) / len(s)
    return Metrics(
        inclusion_max_err=float(np.max(np.abs(s.mean(0) - exact.inclusion))),
        count_tvd=float(0.5 * np.abs(count_dist - exact.count_dist).sum()),
        label_tvd=float(0.5 * np.abs(label_dist - exact.p).sum()),
        count_dist=count_dist,
    )


def relative_weight_variance(sample: OrbitSample) -> float:
    """Var(w_j) / mean(w_j)^2 of per-draw orbit-sum weights."""
    w = np.exp(sample.log_w - sample.log_w.max())
    return float(np.var(w) / np.mean(w) ** 2)

