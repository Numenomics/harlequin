"""
projects/112_orbit_mass/orbit_mass.py
Project #112: Count-Vector Orbit-Mass Estimation under Broken Exchangeability.

Partition labeled discrete configurations z in {0,1}^N into exact orbits
O_n = { z : sum(z) = n } sharing the same count n (a scalar count vector here;
the construction extends verbatim to K-ary count vectors n in N_0^K with
multinomial multiplicities |O_n| = N! / prod_k n_k!).

For continuous external parameters x, the exact quotient density is

    F(x, n) = sum_{z in O_n} f(x, z).

Because exchangeability is *not* assumed, F(x, n) is not in general
|O_n| * f(x, z); but F(x, n) still aggregates exactly over labelings sharing
the same counts, and the quotient density is exact.

Unbiased orbit-sum estimator.  Draw m labeled assignments z_j iid from a
normalized full-support assignment distribution r_n(z | x) on O_n.  Then

    F_hat(x, n) = (1/m) sum_{j=1..m}  f(x, z_j) / r_n(z_j | x)

is a nonnegative unbiased estimator of F(x, n):
    E[f(z_j)/r_n(z_j)] = sum_{z in O_n} r_n(z) f(z)/r_n(z) = F(x,n).

Pseudo-marginal Metropolis-Hastings.  Run MH on extended state
(x, n, z_{1:m}) with any valid proposal Q on (x, n); the auxiliary pool
z_{1:m} ~ iid r_n(. | x_prop, n_prop) is drawn for the proposed (x, n);
acceptance uses F_hat_prop / F_hat_cur; on rejection the old pool is retained
(the proposal on (x,n) is independent of z_{1:m}, auxiliary pools are
refreshed only for proposed moves, never mutated in place).  Stationary
distribution of (x, n) marginal is pi(x, n) prop F(x,n).

Conditional label restoration.  From the extended stationary distribution,
draw j in {1..m} with probability proportional to the summand
    f(x, z_j) / r_n(z_j | x);
then z_j ~ P(z | x, n) = f(x, z) / F(x, n).

Proposals on O_n provided:
  * "uniform":       r_n(z | x) = 1 / |O_n|,  |O_n| = C(N, n)   (binary case)
  * "pilot_tilted":  r_n(z | x) = (1 - floor) * pilot(z) + floor * (1/|O_n|),
        pilot(z) = f(x, z) / F(x, n)   (normalized, full-support, pilot-tilted)
    On small orbits the pilot weights are constructed from an exact pilot
    pass over O_n; on huge orbits a pilot phase would estimate per-labeling
    mass instead (documented simplification; see README).

Exact exchangeability.  If f(x, z) = f(x, pi(z)) for any permutation pi of
labels (within groups), then f(x, z) = F(x,n)/|O_n| for every z in O_n.
With uniform r_n, f(z)/r_n(z) = F(x,n) for every z in O_n, hence within-orbit
weight variance is zero, and a single draw (m=1) is exact:
    F_hat(x,n) = F(x,n)  a.s.
With uniform r_n under exact exchangeability, F_hat_m=1 * ... equivalently
|O_n| * f(x, z_1) = F(x,n);  F_hat_m=1 already equals F(x,n) because
r_n(z_1) = 1/|O_n|.  Both statements coincide.

Count proposals on n.  Pseudo-marginal correctness needs only a valid
reversible proposal Q on n (with matching proposal-ratio correction).
Provided:
  * "walk":   symmetric random walk n -> n +/- 1, invalid boundary proposals
              rejected (n in {0, ..., N}); Q symmetric, no ratio correction.
  * "uniform": n' ~ Uniform{0..N}; Q symmetric; no ratio correction.

The PoC is discrete-only (no continuous x); hooks are kept (log_f_batch takes
labeling vectors; external parameters would be prepended and proposed with a
continuous kernel) but not exercised.  See README "Scope of this PoC".

Requires jax_enable_x64=True (import shared).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, permutations
from math import comb, exp, log
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    check_no_nans,
    check_normalized_weights,
)

assert jax.config.jax_enable_x64, (
    "orbit_mass.py requires jax_enable_x64=True for exact orbit-sum checks."
)

# Batched log-density on labeled configurations.
#   log_f_batch : (k, N) float array of binary labelings -> (k,) log f(z)
# We evaluate f(z) = exp(log_f(z)); log_f may be any finite real.
LogFBatch = Callable[[jax.Array], jax.Array]
GradLogF = Callable[[np.ndarray], np.ndarray]

ProposalKind = str  # "uniform" | "pilot_tilted"
CountProposal = str  # "walk" | "uniform"


# ---------------------------------------------------------------------------
# Counters & budget
# ---------------------------------------------------------------------------


def new_counter() -> dict[str, int]:
    return {"n_evals": 0, "n_grad": 0}


def _total(counter: dict[str, int]) -> int:
    return int(counter.get("n_evals", 0)) + int(counter.get("n_grad", 0))


def _record_eval(counter: dict[str, int], n: int, max_evals: int | None, what: str) -> None:
    if max_evals is not None and _total(counter) + n > max_evals:
        raise BudgetExceededError(
            f"Budget exceeded ({what}): {_total(counter) + n} > {max_evals}"
        )
    counter["n_evals"] = counter.get("n_evals", 0) + int(n)


def _record_grad(counter: dict[str, int], n: int, max_evals: int | None, what: str) -> None:
    if max_evals is not None and _total(counter) + n > max_evals:
        raise BudgetExceededError(
            f"Budget exceeded ({what}): {_total(counter) + n} > {max_evals}"
        )
    counter["n_grad"] = counter.get("n_grad", 0) + int(n)


def evaluate_f(
    log_f_batch: LogFBatch,
    zs: np.ndarray,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
    what: str = "evaluate_f",
) -> np.ndarray:
    """Evaluate unnormalized f(z) = exp(log_f(z)) on a batch of labelings."""
    zs = np.asarray(zs, dtype=np.float64)
    if zs.ndim == 1:
        zs = zs[None, :]
    k = int(zs.shape[0])
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    check_no_nans(zs, name=f"{what}_inputs")
    if counter is None:
        counter = new_counter()
    _record_eval(counter, k, max_evals, what)
    log_vals = np.asarray(log_f_batch(jnp.asarray(zs, dtype=jnp.float64)), dtype=np.float64)
    log_vals = log_vals.reshape(-1)
    if log_vals.shape[0] != k:
        raise ValueError(f"log_f_batch returned shape {log_vals.shape}, expected ({k},)")
    check_no_nans(log_vals, name=f"{what}_log_f")
    fvals = np.exp(log_vals)
    check_no_nans(fvals, name=f"{what}_f")
    return fvals


def evaluate_log_f(
    log_f_batch: LogFBatch,
    z: np.ndarray,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
    what: str = "evaluate_log_f",
) -> float:
    """Evaluate log f(z) on one labeling."""
    z = np.asarray(z, dtype=np.float64).reshape(1, -1)
    if counter is None:
        counter = new_counter()
    _record_eval(counter, 1, max_evals, what)
    val = float(np.asarray(log_f_batch(jnp.asarray(z, dtype=jnp.float64)), dtype=np.float64).reshape(-1)[0])
    if not np.isfinite(val):
        raise ValueError(f"{what}: log_f returned non-finite value {val}")
    return val


def evaluate_grad(
    grad_log_f: GradLogF,
    z: np.ndarray,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
    what: str = "evaluate_grad",
) -> np.ndarray:
    """Evaluate grad log f(z) in a continuous extension at binary z."""
    z = np.asarray(z, dtype=np.float64)
    if counter is None:
        counter = new_counter()
    _record_grad(counter, 1, max_evals, what)
    g = np.asarray(grad_log_f(z.copy()), dtype=np.float64).reshape(-1)
    check_no_nans(g, name=f"{what}_grad")
    return g


# ---------------------------------------------------------------------------
# Exact labeled enumeration & exact orbits
# ---------------------------------------------------------------------------


def enumerate_labeled(N: int) -> np.ndarray:
    """All 2^N binary labelings, shape (2^N, N)."""
    N = int(N)
    if N <= 0:
        raise ValueError("N must be positive")
    idx = np.arange(2**N, dtype=np.int64)[:, None]
    bits = ((idx >> np.arange(N)) & 1).astype(np.float64)
    return bits


def enumerate_orbit(N: int, n: int) -> np.ndarray:
    """All labelings in O_n = {z in {0,1}^N : sum(z) = n}; shape (C(N,n), N)."""
    N = int(N)
    n = int(n)
    if not (0 <= n <= N):
        raise ValueError(f"count n={n} outside 0..{N}")
    k = comb(N, n)
    members = np.zeros((k, N), dtype=np.float64)
    for r, combo in enumerate(combinations(range(N), n)):
        if combo:
            members[r, list(combo)] = 1.0
    return members


def orbit_size(N: int, n: int) -> int:
    """|O_n| = C(N, n) for the binary case (multinomial N!/prod n_k! in general)."""
    return comb(int(N), int(n))


def orbit_multiplicities(N: int) -> list[int]:
    """Exact multiplicities |O_n| for n = 0..N; sums to 2^N."""
    return [orbit_size(N, n) for n in range(int(N) + 1)]


def orbit_partition(N: int) -> dict[int, set[tuple[int, ...]]]:
    """Partition all 2^N labeled configurations into disjoint orbits keyed by count n."""
    parts: dict[int, set[tuple[int, ...]]] = {n: set() for n in range(N + 1)}
    for row in enumerate_labeled(N):
        key = tuple(row.astype(int).tolist())
        parts[int(sum(key))].add(key)
    return parts


# ---------------------------------------------------------------------------
# Orbit assignment proposals r_n(z) on O_n  (full support, normalized)
# ---------------------------------------------------------------------------


def sample_orbit_uniform(N: int, n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """m iid draws from Uniform(O_n); shape (m, N)."""
    N = int(N)
    n = int(n)
    m = int(m)
    zs = np.zeros((m, N), dtype=np.float64)
    if not (0 <= n <= N):
        raise ValueError(f"count n={n} outside 0..{N}")
    for j in range(m):
        if n > 0:
            idx = rng.choice(N, size=n, replace=False)
            zs[j, idx] = 1.0
    return zs


def build_pilot_tilted_tables(
    log_f_batch: LogFBatch,
    N: int,
    floor: float = 1e-3,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray, dict[tuple[int, ...], int]]]:
    """Build exact pilot-tilted normalized assignment proposals per orbit (small orbits).

    For orbit n with members {z_1..z_K} (K = |O_n|), pilot weights are
    f(z_i)/F, F = sum_j f(z_j), gathered here from an exact pilot pass over
    O_n.  The actual proposal mixes in a uniform floor for full support:

        r_n(z_i) = (1 - floor) * pilot(z_i) + floor * (1/K),   floor in (0,1].

    Returns tables[n] = (members, probs, index).  On huge orbits an exact
    pilot pass is infeasible; a pilot phase would estimate per-labeling mass
    (see README simplifications).  Under exact exchangeability pilot(z_i) =
    1/K and r_n = Uniform(O_n).
    """
    N = int(N)
    if counter is None:
        counter = new_counter()
    floor = float(np.clip(floor, 0.0, 1.0))
    tables: dict[int, tuple[np.ndarray, np.ndarray, dict[tuple[int, ...], int]]] = {}
    for n in range(N + 1):
        members = enumerate_orbit(N, n)
        k = len(members)
        fvals = evaluate_f(log_f_batch, members, counter, max_evals, what=f"pilot_tilt n={n}")
        F = float(np.sum(fvals))
        uniform = np.full(k, 1.0 / k, dtype=np.float64)
        if F > 0.0 and np.isfinite(F):
            pilot = fvals / F
        else:
            pilot = uniform.copy()
        if floor > 0.0:
            probs = (1.0 - floor) * pilot + floor * uniform
        else:
            probs = pilot
        probs = np.maximum(probs, 0.0)
        total = probs.sum()
        if not np.isfinite(total) or total <= 0.0:
            probs = uniform.copy()
        else:
            probs = probs / total
        check_normalized_weights(probs, atol=1e-5)
        if floor > 0.0:
            assert np.all(probs > 0.0), "pilot-tilted proposal lost full support"
        index = {tuple(row.astype(int).tolist()): i for i, row in enumerate(members)}
        tables[n] = (members, probs, index)
    return tables


def pilot_tilted_sample(
    tables: dict[int, tuple[np.ndarray, np.ndarray, dict[tuple[int, ...], int]]],
    n: int,
    m: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """m iid draws from r_n(.); returns (pool, r_vals) with r_vals = r_n(z_j)."""
    members, probs, _ = tables[int(n)]
    k = len(members)
    idx = rng.choice(k, size=int(m), p=probs)
    pool = members[idx].copy()
    r_vals = probs[idx].copy()
    return pool, r_vals


# ---------------------------------------------------------------------------
# Orbit-sum estimator
# ---------------------------------------------------------------------------


@dataclass
class OrbitSample:
    n: int
    pool: np.ndarray       # (m, N) labeled draws from r_n, conditioned on orbit n
    weights: np.ndarray    # (m,) per-draw summands f(z_j)/r_n(z_j)
    F_hat: float           # (1/m) sum_j f(z_j)/r_n(z_j); unbiased for F(n)
    proposal: str
    m: int


def _sample_pool_and_weights(
    log_f_batch: LogFBatch,
    N: int,
    n: int,
    m: int,
    rng: np.random.Generator,
    proposal: ProposalKind = "uniform",
    pilot_tables: dict[int, tuple[np.ndarray, np.ndarray, dict[tuple[int, ...], int]]] | None = None,
    pilot_floor: float = 1e-3,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
    what: str = "orbit",
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Draw m pool members from r_n and return (pool, weights, F_hat, r_vals)."""
    N = int(N)
    n = int(n)
    m = int(m)
    if m <= 0:
        raise ValueError("m must be positive")
    if not (0 <= n <= N):
        raise ValueError(f"count n={n} outside 0..{N}")
    if counter is None:
        counter = new_counter()

    if proposal == "uniform":
        k_orbit = orbit_size(N, n)
        pool = sample_orbit_uniform(N, n, m, rng)
        r_vals = np.full(m, 1.0 / k_orbit, dtype=np.float64)
    elif proposal == "pilot_tilted":
        if pilot_tables is None:
            pilot_tables = build_pilot_tilted_tables(
                log_f_batch, N, floor=pilot_floor, counter=counter, max_evals=max_evals
            )
        pool, r_vals = pilot_tilted_sample(pilot_tables, n, m, rng)
    else:
        raise ValueError(f"unknown orbit proposal {proposal!r}; use 'uniform' or 'pilot_tilted'")

    if np.any(r_vals <= 0.0):
        raise ValueError("orbit proposal r_n must have full support (r_n(z) > 0 on O_n)")

    fvals = evaluate_f(log_f_batch, pool, counter, max_evals, what=f"{what} n={n}")
    weights = fvals / r_vals
    check_no_nans(weights, name=f"{what}_weights")
    if np.any(weights < 0.0):
        raise ValueError("orbit-sum weights must be nonnegative (f(z) >= 0); log_f produced f < 0")
    F_hat = float(np.mean(weights))
    if not np.isfinite(F_hat):
        raise ValueError("F_hat is not finite")
    return pool, weights, F_hat, r_vals


def orbit_sum_estimate(
    log_f_batch: LogFBatch,
    N: int,
    n: int,
    m: int,
    rng: np.random.Generator | None = None,
    proposal: ProposalKind = "uniform",
    pilot_tables: dict[int, tuple[np.ndarray, np.ndarray, dict[tuple[int, ...], int]]] | None = None,
    pilot_floor: float = 1e-3,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
) -> OrbitSample:
    """One m-draw orbit-sum estimate of F(n) = sum_{z in O_n} f(z)."""
    if rng is None:
        rng = np.random.default_rng(0)
    if counter is None:
        counter = new_counter()
    pool, weights, F_hat, _ = _sample_pool_and_weights(
        log_f_batch, N, n, m, rng,
        proposal=proposal, pilot_tables=pilot_tables, pilot_floor=pilot_floor,
        counter=counter, max_evals=max_evals, what="orbit_sum_estimate",
    )
    return OrbitSample(n=int(n), pool=pool, weights=weights, F_hat=F_hat, proposal=proposal, m=int(m))


# ---------------------------------------------------------------------------
# Conditional label restoration
# ---------------------------------------------------------------------------


def restore_label(pool: np.ndarray, weights: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Pick z_j in proportion to its summand w_j = f(z_j)/r_n(z_j)."""
    pool = np.asarray(pool, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if pool.ndim != 2 or len(pool) == 0 or w.shape[0] != len(pool):
        raise ValueError("pool must be (m, N); weights must be (m,)")
    check_no_nans(w, name="restore_weights")
    total = float(np.sum(w))
    if total <= 0.0 or not np.isfinite(total):
        p = np.full(len(pool), 1.0 / len(pool))
    else:
        p = w / total
        p = p / np.sum(p)
    check_normalized_weights(p, atol=1e-5)
    j = int(rng.choice(len(pool), p=p))
    return pool[j].copy(), j


# ---------------------------------------------------------------------------
# Count proposal on n
# ---------------------------------------------------------------------------


def propose_count(
    n_cur: int,
    N: int,
    rng: np.random.Generator,
    kind: CountProposal = "walk",
) -> tuple[int, bool]:
    """Propose n_prop; returns (n_prop, valid).  Both kinds are symmetric (Q=Q^T).

    kind="walk":   n' = n +/- 1 w.p. 1/2 each; invalid boundary proposals
                   (n' < 0 or n' > N) are rejected before evaluation.
    kind="uniform": n' ~ Uniform{0..N}; symmetric.
    """
    n_cur = int(n_cur)
    N = int(N)
    if kind == "walk":
        step = 1 if rng.uniform() < 0.5 else -1
        n_prop = n_cur + step
        valid = 0 <= n_prop <= N
        if not valid:
            n_prop = n_cur  # returned value unused when valid=False
        return int(n_prop), bool(valid)
    if kind == "uniform":
        return int(rng.integers(0, N + 1)), True
    raise ValueError(f"unknown count_proposal {kind!r}; use 'walk' or 'uniform'")


def _log_accept(F_prop: float, F_cur: float, log_q_ratio: float = 0.0) -> float:
    """log MH acceptance for pseudo-marginal target F(n) with symmetric count proposal.

    log_q_ratio = log Q(n_cur <- n_prop) - log Q(n_prop <- n_cur); 0 for symmetric Q.
    Handles F=0 (orbit with no mass): log F = -inf; accept iff F_prop > 0 given F_cur == 0.
    """
    if F_prop < 0.0 or F_cur < 0.0 or not np.isfinite(F_prop) or not np.isfinite(F_cur):
        raise ValueError(f"F_hat must be finite nonnegative; got F_prop={F_prop}, F_cur={F_cur}")
    if F_prop == 0.0 and F_cur == 0.0:
        return 0.0
    if F_cur == 0.0:
        return float("inf") if F_prop > 0.0 else 0.0
    if F_prop == 0.0:
        return float("-inf")
    return float(log(F_prop) - log(F_cur) + log_q_ratio)


# ---------------------------------------------------------------------------
# Pseudo-marginal Metropolis-Hastings on (n, z_{1:m})   [discrete-only PoC]
# ---------------------------------------------------------------------------


@dataclass
class PMHResult:
    counts: np.ndarray          # (n_keep,) int counts n
    labels: np.ndarray          # (n_keep, N) restored labeled configurations
    F_hat: np.ndarray           # (n_keep,) orbit-sum estimates at retained states
    accept_rate: float
    n_steps: int
    n_keep: int
    n_evals: int
    n_grad: int
    n_proposals: int
    n_accepted: int
    proposal: str
    count_proposal: str
    m: int
    extra: dict = field(default_factory=dict)


def orbit_pmh(
    log_f_batch: LogFBatch,
    N: int,
    m: int = 4,
    n_steps: int = 4000,
    burn_in: int = 500,
    seed: int = 0,
    proposal: ProposalKind = "uniform",
    count_proposal: CountProposal = "walk",
    n0: int | None = None,
    pilot_floor: float = 1e-3,
    record_every: int = 1,
    max_evals: int | None = None,
    counter: dict[str, int] | None = None,
    conditional_x=None,  # reserved; continuous external parameters not implemented in PoC
) -> PMHResult:
    """Pseudo-marginal MH over count n + auxiliary pool z_{1:m}; restore labeled z.

    Discrete-only PoC: state (n, z_{1:m}); proposal Q on n is symmetric;
    within-orbit assignment proposal r_n(.) is 'uniform' or 'pilot_tilted';
    on rejection the auxiliary pool is retained; on acceptance replaced by the
    freshly drawn pool for proposed n.  Conditional on retained pool, output
    labeling z_restored ~ P(z | n) = f(z)/F(n) via restore_label.
    """
    N = int(N)
    m = int(m)
    n_steps = int(n_steps)
    burn_in = int(max(0, burn_in))
    if burn_in >= n_steps:
        raise ValueError("burn_in must be < n_steps")
    record_every = max(1, int(record_every))
    rng = np.random.default_rng(seed)
    if counter is None:
        counter = new_counter()

    pilot_tables = None
    if proposal == "pilot_tilted":
        pilot_tables = build_pilot_tilted_tables(
            log_f_batch, N, floor=pilot_floor, counter=counter, max_evals=max_evals
        )
    elif proposal != "uniform":
        raise ValueError(f"unknown orbit proposal {proposal!r}")

    if n0 is None:
        n0 = N // 2
    n_cur = int(max(0, min(N, n0)))

    pool_cur, w_cur, F_cur, _ = _sample_pool_and_weights(
        log_f_batch, N, n_cur, m, rng,
        proposal=proposal, pilot_tables=pilot_tables, pilot_floor=pilot_floor,
        counter=counter, max_evals=max_evals, what="pmh_init",
    )

    counts_out: list[int] = []
    labels_out: list[np.ndarray] = []
    Fhat_out: list[float] = []
    n_accepted = 0
    n_proposals = 0

    for t in range(n_steps):
        n_prop, valid = propose_count(n_cur, N, rng, kind=count_proposal)
        accepted = False
        if valid:
            n_proposals += 1
            pool_prop, w_prop, F_prop, _ = _sample_pool_and_weights(
                log_f_batch, N, n_prop, m, rng,
                proposal=proposal, pilot_tables=pilot_tables, pilot_floor=pilot_floor,
                counter=counter, max_evals=max_evals, what="pmh_prop",
            )
            log_alpha = _log_accept(F_prop, F_cur, log_q_ratio=0.0)
            if log_alpha >= 0.0 or np.log(rng.uniform()) < log_alpha:
                n_cur = n_prop
                pool_cur = pool_prop
                w_cur = w_prop
                F_cur = F_prop
                accepted = True
        if accepted:
            n_accepted += 1

        if t >= burn_in and (t - burn_in) % record_every == 0:
            z_restored, _ = restore_label(pool_cur, w_cur, rng)
            counts_out.append(int(n_cur))
            labels_out.append(z_restored)
            Fhat_out.append(float(F_cur))

    n_keep = len(counts_out)
    counts = np.asarray(counts_out, dtype=np.int64).reshape(-1)
    labels = np.asarray(labels_out, dtype=np.float64).reshape(n_keep, N)
    Fhat = np.asarray(Fhat_out, dtype=np.float64).reshape(-1)
    check_no_nans(labels, name="pmh_labels")
    check_no_nans(Fhat, name="pmh_Fhat")
    return PMHResult(
        counts=counts,
        labels=labels,
        F_hat=Fhat,
        accept_rate=(n_accepted / n_steps) if n_steps else 0.0,
        n_steps=n_steps,
        n_keep=n_keep,
        n_evals=int(counter.get("n_evals", 0)),
        n_grad=int(counter.get("n_grad", 0)),
        n_proposals=n_proposals,
        n_accepted=n_accepted,
        proposal=proposal,
        count_proposal=count_proposal,
        m=m,
    )


# ---------------------------------------------------------------------------
# Baseline 1: labeled single-site Gibbs
# ---------------------------------------------------------------------------


@dataclass
class BaselineResult:
    labels: np.ndarray
    n_evals: int
    n_grad: int
    n_steps: int
    n_keep: int
    accept_rate: float | None = None
    name: str = "baseline"


def labeled_gibbs(
    log_f_batch: LogFBatch,
    N: int,
    n_steps: int = 2000,
    burn_in: int = 500,
    seed: int = 0,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
    name: str = "labeled_gibbs",
) -> BaselineResult:
    """Single-site scan Gibbs on labeled binary configurations (exact in the long run)."""
    N = int(N)
    n_steps = int(n_steps)
    burn_in = int(max(0, burn_in))
    if burn_in >= n_steps:
        raise ValueError("burn_in must be < n_steps")
    rng = np.random.default_rng(seed)
    if counter is None:
        counter = new_counter()

    n_keep = max(0, (n_steps - burn_in))
    out = np.zeros((n_keep, N), dtype=np.float64)
    out_i = 0
    z = rng.integers(0, 2, size=N).astype(np.float64)

    for t in range(n_steps):
        for i in range(N):
            z0 = z.copy(); z0[i] = 0.0
            z1 = z.copy(); z1[i] = 1.0
            pair = evaluate_f(
                log_f_batch, np.stack([z0, z1]), counter, max_evals, what="labeled_gibbs"
            )
            f0, f1 = float(pair[0]), float(pair[1])
            denom = f0 + f1
            p1 = f1 / denom if denom > 0.0 and np.isfinite(denom) else 0.5
            z[i] = 1.0 if rng.uniform() < p1 else 0.0
        if t >= burn_in:
            out[out_i] = z
            out_i += 1

    check_no_nans(out, name="labeled_gibbs_labels")
    return BaselineResult(
        labels=out,
        n_evals=int(counter.get("n_evals", 0)),
        n_grad=int(counter.get("n_grad", 0)),
        n_steps=n_steps,
        n_keep=n_keep,
        name=name,
    )


# ---------------------------------------------------------------------------
# Baseline 2: locally balanced multi-flip (GWG k=1-3; ported pattern of #12)
# ---------------------------------------------------------------------------


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits)
    shifted = logits - m
    return shifted - np.log(np.sum(np.exp(shifted)))


def _log_prob_ordered(logits: np.ndarray, order: tuple[int, ...]) -> float:
    mask = np.ones(logits.shape[0], dtype=bool)
    lp = 0.0
    for idx in order:
        avail = np.where(mask)[0]
        avail_logits = logits[avail]
        m = np.max(avail_logits)
        logz = m + np.log(np.sum(np.exp(avail_logits - m)))
        lp += float(logits[idx] - logz)
        mask[idx] = False
    return lp


def _log_prob_unordered_set(logits: np.ndarray, indices: tuple[int, ...]) -> float:
    k = len(indices)
    if k == 1:
        i = indices[0]
        m = np.max(logits)
        return float(logits[i] - (m + np.log(np.sum(np.exp(logits - m)))))
    lps = [_log_prob_ordered(logits, perm) for perm in permutations(indices)]
    a = max(lps)
    return float(a + np.log(sum(np.exp(lp - a) for lp in lps)))


def _sample_without_replacement(rng: np.random.Generator, logits: np.ndarray, k: int) -> tuple[int, ...]:
    mask = np.ones(logits.shape[0], dtype=bool)
    chosen: list[int] = []
    for _ in range(k):
        avail = np.where(mask)[0]
        avail_logits = logits[avail]
        m = np.max(avail_logits)
        probs = np.exp(avail_logits - m)
        probs = probs / np.sum(probs)
        pick = int(rng.choice(len(avail), p=probs))
        idx = int(avail[pick])
        chosen.append(idx)
        mask[idx] = False
    return tuple(chosen)


def _make_logits(x: np.ndarray, grad: np.ndarray, sharpness: float = 0.65) -> np.ndarray:
    logits = sharpness * (1.0 - 2.0 * x) * grad
    return np.clip(logits, -30.0, 30.0)


def locally_balanced_flips(
    log_f_batch: LogFBatch,
    grad_log_f: GradLogF,
    N: int,
    n_steps: int = 2000,
    burn_in: int = 500,
    seed: int = 0,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
    sharpness: float = 0.65,
    max_k: int = 3,
    name: str = "locally_balanced_flips",
) -> BaselineResult:
    """Locally balanced multi-flip proposals (Gibbs-with-Gradients, k=1..3), exact MH.

    Ported pattern of projects/12_discrete_multiflip (issue #12): proposal sites
    sampled sequentially without replacement from softmax of locally balanced
    logits; MH uses exact unordered-set forward/reverse proposal probabilities;
    flip count k in {1,2,3} (probs 0.45/0.35/0.20) drawn independently of state.
    """
    N = int(N)
    n_steps = int(n_steps)
    burn_in = int(max(0, burn_in))
    if burn_in >= n_steps:
        raise ValueError("burn_in must be < n_steps")
    rng = np.random.default_rng(seed)
    if counter is None:
        counter = new_counter()

    max_k = max(1, min(int(max_k), N))
    if max_k == 1:
        k_choices = np.array([1])
        k_probs = np.array([1.0])
    elif max_k == 2:
        k_choices = np.array([1, 2])
        k_probs = np.array([0.55, 0.45])
    else:
        k_choices = np.array([1, 2, 3])
        k_probs = np.array([0.45, 0.35, 0.20])

    n_keep = max(0, n_steps - burn_in)
    out = np.zeros((n_keep, N), dtype=np.float64)
    out_i = 0

    x = rng.integers(0, 2, size=N).astype(np.float64)
    lp = evaluate_log_f(log_f_batch, x, counter, max_evals, what="lbf_init")
    grad = evaluate_grad(grad_log_f, x, counter, max_evals, what="lbf_init_grad")

    for t in range(n_steps):
        k = int(rng.choice(k_choices, p=k_probs))
        fwd_logits = _make_logits(x, grad, sharpness)
        indices = _sample_without_replacement(rng, fwd_logits, k)

        x_prop = x.copy()
        for i in indices:
            x_prop[i] = 1.0 - x_prop[i]

        lp_prop = evaluate_log_f(log_f_batch, x_prop, counter, max_evals, what="lbf_prop")
        grad_prop = evaluate_grad(grad_log_f, x_prop, counter, max_evals, what="lbf_prop_grad")
        rev_logits = _make_logits(x_prop, grad_prop, sharpness)

        log_q_fwd = _log_prob_unordered_set(fwd_logits, indices)
        log_q_rev = _log_prob_unordered_set(rev_logits, indices)

        log_alpha = (lp_prop + log_q_rev) - (lp + log_q_fwd)
        if np.log(rng.uniform()) < log_alpha:
            x = x_prop
            lp = lp_prop
            grad = grad_prop

        if t >= burn_in:
            out[out_i] = x
            out_i += 1

    check_no_nans(out, name="locally_balanced_flips_labels")
    return BaselineResult(
        labels=out,
        n_evals=int(counter.get("n_evals", 0)),
        n_grad=int(counter.get("n_grad", 0)),
        n_steps=n_steps,
        n_keep=n_keep,
        name=name,
    )


# ---------------------------------------------------------------------------
# Synthetic targets with exactly known truth (small enumerable groups)
# ---------------------------------------------------------------------------


def _default_v(N: int, v: np.ndarray | None = None) -> np.ndarray:
    if v is None:
        return np.arange(1, N + 1, dtype=np.float64) / float(N)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if v.shape[0] != N:
        raise ValueError("v must have length N")
    check_no_nans(v, name="v")
    return v


def make_linear_log_f(
    N: int,
    a: float = 0.0,
    v: np.ndarray | None = None,
    delta: float = 0.0,
) -> LogFBatch:
    """Synthetic broken-exchangeability target:  log f(z; delta) = a*n + delta * v . z.

    N labeled binary units in one group.  v_i are fixed per-labeling
    perturbations (distinct per label).  delta >= 0 is the within-group
    symmetry-breaking strength.  At delta = 0, f(z) = exp(a*n); f is exactly
    exchangeable across labels.  At delta -> inf, single labelings dominate:
    for each count n, the n labels with largest v_i; globally z = all-ones when
    a + delta*min(v) > 0.  log f is linear in z; f = exp(log f); every labeling
    has positive support.  (a=0, delta=0 gives f(z)=1 on all 2^N labelings;
    F(n) = C(N,n); total F = 2^N.)
    """
    N = int(N)
    v_arr = _default_v(N, v)
    vj = jnp.asarray(v_arr, dtype=jnp.float64)
    aj = jnp.asarray(float(a), dtype=jnp.float64)
    dj = jnp.asarray(float(delta), dtype=jnp.float64)

    @jax.jit
    def log_f_batch(zs: jax.Array) -> jax.Array:
        zs = jnp.asarray(zs, dtype=jnp.float64)
        n = jnp.sum(zs, axis=1)
        return aj * n + dj * (zs @ vj)

    return log_f_batch


def make_linear_grad_log_f(
    N: int,
    a: float = 0.0,
    v: np.ndarray | None = None,
    delta: float = 0.0,
) -> GradLogF:
    """Gradient of log f in a continuous extension; for log-linear target, grad = a + delta*v."""
    N = int(N)
    v_arr = _default_v(N, v)
    g = float(a) + float(delta) * v_arr

    def grad_log_f(z: np.ndarray) -> np.ndarray:
        return g.copy()

    return grad_log_f


def make_linear_f_single(N: int, a: float = 0.0, v=None, delta: float = 0.0):
    """Pure-Python single-labeling f evaluator matching make_linear_log_f."""
    v_arr = _default_v(N, v)

    def f(z: np.ndarray) -> float:
        z = np.asarray(z, float)
        return float(exp(float(a) * z.sum() + float(delta) * (z @ v_arr)))

    return f


# ---------------------------------------------------------------------------
# Exact distributions & metrics on small enumerable groups
# ---------------------------------------------------------------------------


@dataclass
class ExactDist:
    N: int
    states: np.ndarray         # (2^N, N)
    p: np.ndarray              # (2^N,) exact posterior over labelings (unnormalized f normalized)
    inclusion: np.ndarray      # (N,) P(z_i = 1)
    count_dist: np.ndarray     # (N+1,) P(n = k)
    label_dist: np.ndarray     # (2^N,) P(z = labeling); alias p
    count_mean: float
    dominant_index: int
    dominant_labeling: np.ndarray
    dominant_labeling_prob: float
    n_effective_labelings: float   # exp(entropy); 1 = single labeling dominates
    F_orbit: np.ndarray        # (N+1,) F(n) = sum_{z in O_n} f(z)
    F_total: float             # sum_z f(z)


def exact_distribution(
    log_f_batch: LogFBatch,
    N: int,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
) -> ExactDist:
    """Exact labeled distribution + orbit masses by full enumeration (small N)."""
    N = int(N)
    states = enumerate_labeled(N)
    fvals = evaluate_f(log_f_batch, states, counter, max_evals, what="exact_enumeration")
    check_no_nans(fvals, name="exact_fvals")
    F_total = float(np.sum(fvals))
    if F_total <= 0.0:
        raise ValueError("total unnormalized mass F_total == 0; nothing to normalize")
    p = fvals / F_total
    counts = states.sum(axis=1).astype(int)
    count_dist = np.zeros(N + 1, dtype=np.float64)
    F_orbit = np.zeros(N + 1, dtype=np.float64)
    for k in range(N + 1):
        mask = counts == k
        count_dist[k] = float(np.sum(p[mask]))
        F_orbit[k] = float(np.sum(fvals[mask]))
    inclusion = p @ states
    count_mean = float(counts @ p)
    # guard log(0)
    pos = p[p > 0]
    entropy = float(-np.sum(pos * np.log(pos)))
    dominant_index = int(np.argmax(p))
    dominant_labeling = states[dominant_index].copy()
    return ExactDist(
        N=N,
        states=states,
        p=p,
        inclusion=inclusion,
        count_dist=count_dist,
        label_dist=p.copy(),
        count_mean=count_mean,
        dominant_index=dominant_index,
        dominant_labeling=dominant_labeling,
        dominant_labeling_prob=float(p[dominant_index]),
        n_effective_labelings=float(exp(entropy)),
        F_orbit=F_orbit,
        F_total=F_total,
    )


@dataclass
class EmpiricalMetrics:
    inclusion: np.ndarray
    inclusion_max_err: float
    inclusion_rmse: float
    count_dist: np.ndarray
    count_tvd: float
    count_max_err: float
    count_mean: float
    count_mean_err: float
    label_dist: np.ndarray
    label_tvd: float
    dominant_labeling_prob: float
    dominant_labeling_recall: float
    combined_err: float
    n_samples: int


def empirical_metrics(samples: np.ndarray, exact: ExactDist) -> EmpiricalMetrics:
    """Compare restored labeled samples vs exact truth (small enumerable groups)."""
    samples = np.asarray(samples, dtype=np.float64)
    N = exact.N
    if samples.ndim != 2 or samples.shape[1] != N or len(samples) == 0:
        raise ValueError(f"samples must be (n_keep, N={N}); got {samples.shape}")
    n_samples = len(samples)
    inclusion = samples.mean(axis=0)
    inclusion_err = np.abs(inclusion - exact.inclusion)
    inclusion_max_err = float(np.max(inclusion_err))
    inclusion_rmse = float(np.sqrt(np.mean(inclusion_err**2)))

    counts = samples.sum(axis=1).astype(int)
    count_dist = np.bincount(counts, minlength=N + 1).astype(np.float64)[: N + 1]
    count_dist = count_dist / max(count_dist.sum(), 1.0)
    count_tvd = float(0.5 * np.sum(np.abs(count_dist - exact.count_dist)))
    count_max_err = float(np.max(np.abs(count_dist - exact.count_dist)))
    count_mean = float(counts.mean())
    count_mean_err = float(abs(count_mean - exact.count_mean))

    # labeling distribution over 2^N states
    index = {tuple(row.astype(int).tolist()): i for i, row in enumerate(exact.states)}
    lab_counts = np.zeros(len(exact.states), dtype=np.float64)
    for row in samples:
        key = tuple(row.astype(int).tolist())
        lab_counts[index[key]] += 1.0
    label_dist = lab_counts / n_samples
    label_tvd = float(0.5 * np.sum(np.abs(label_dist - exact.label_dist)))
    dominant_labeling_prob = float(label_dist[exact.dominant_index])
    dominant_labeling_recall = dominant_labeling_prob

    combined = inclusion_max_err + count_tvd + label_tvd
    return EmpiricalMetrics(
        inclusion=inclusion,
        inclusion_max_err=inclusion_max_err,
        inclusion_rmse=inclusion_rmse,
        count_dist=count_dist,
        count_tvd=count_tvd,
        count_max_err=count_max_err,
        count_mean=count_mean,
        count_mean_err=count_mean_err,
        label_dist=label_dist,
        label_tvd=label_tvd,
        dominant_labeling_prob=dominant_labeling_prob,
        dominant_labeling_recall=dominant_labeling_recall,
        combined_err=float(combined),
        n_samples=n_samples,
    )


def orbit_weight_variance(
    log_f_batch: LogFBatch,
    N: int,
    n: int,
    m: int,
    rng: np.random.Generator,
    proposal: ProposalKind = "uniform",
    pilot_tables=None,
    pilot_floor: float = 1e-3,
    counter: dict[str, int] | None = None,
    max_evals: int | None = None,
) -> dict[str, float]:
    """Within-orbit per-draw weight variance diagnostics for w_j = f(z_j)/r_n(z_j)."""
    _, w, F_hat, _ = _sample_pool_and_weights(
        log_f_batch, N, n, m, rng,
        proposal=proposal, pilot_tables=pilot_tables, pilot_floor=pilot_floor,
        counter=counter, max_evals=max_evals, what="weight_variance",
    )
    mean = float(np.mean(w)) if len(w) else 0.0
    var = float(np.var(w)) if len(w) else 0.0
    rel_var = float(var / (mean**2)) if mean > 0.0 else float("nan")
    return {
        "weight_var": var,
        "weight_rel_var": rel_var,
        "weight_cv": float(np.sqrt(var) / mean) if mean > 0.0 else float("nan"),
        "F_hat": float(F_hat),
        "weight_mean": mean,
    }


# ---------------------------------------------------------------------------
# Convenience re-exports
# ---------------------------------------------------------------------------

__all__ = [
    "BudgetExceededError",
    "OrbitSample",
    "PMHResult",
    "BaselineResult",
    "ExactDist",
    "EmpiricalMetrics",
    "new_counter",
    "evaluate_f",
    "evaluate_log_f",
    "evaluate_grad",
    "enumerate_labeled",
    "enumerate_orbit",
    "orbit_size",
    "orbit_multiplicities",
    "orbit_partition",
    "sample_orbit_uniform",
    "build_pilot_tilted_tables",
    "pilot_tilted_sample",
    "orbit_sum_estimate",
    "restore_label",
    "propose_count",
    "orbit_pmh",
    "labeled_gibbs",
    "locally_balanced_flips",
    "make_linear_log_f",
    "make_linear_grad_log_f",
    "make_linear_f_single",
    "exact_distribution",
    "empirical_metrics",
    "orbit_weight_variance",
]
