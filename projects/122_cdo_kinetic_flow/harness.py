"""[IMMUTABLE] Evaluation harness for 122_cdo_kinetic_flow (CDO-Kinetic Flow).

Checks the issue's core mathematical claims against independent ground truth:

* the algebraic lattice involution phi(k,m)=((k+m) mod K, -m);
* exact stationarity and skew detailed balance of the persistent ordinal glide,
  via an explicitly enumerated finite transition matrix (analytic target);
* exact TVD / category-probability error on a small mixed (x,k,c) target whose
  discrete marginal is analytic (Gaussian integrates out in closed form);
* MinESS/eval on a wide count lattice (K=64 > 30) versus the reversible +/-1
  Metropolis-within-HMC baseline (eta_ord = 1/2);
* the conditional-centering remedy for strongly coupled (x,k) targets.

Every target evaluation goes through shared.gates.CountedTarget; budgets and the
wall cap are enforced with shared.gates / run_with_timeout.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from cdo_kinetic_flow import (  # noqa: E402
    evals_per_step,
    lattice_involution,
    sample_chain,
    sample_chain_jit,
)
from shared.gates import (  # noqa: E402
    BudgetExceededError,
    CountedTarget,
    TimeoutError,
    check_no_nans,
    gate_asymptotic_exact,
    run_with_timeout,
)
from shared.metrics import min_ess, sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target  # noqa: E402

RESULTS_FILE = Path(__file__).resolve().parent / "results.tsv"
DEFAULT_TIMEOUT_SEC = 540.0
MAX_WALL_SEC = 480.0

MAX_EVALS_MIXED = 1_500_000
MAX_EVALS_WIDE = 1_000_000
MAX_EVALS_COUPLED = 300_000

ETA_KINETIC = 0.01  # persistent ordinal momentum
ETA_BASELINE = 0.5  # reversible +/-1 Metropolis (m re-uniformed each sweep)

N_CHAINS_MIXED = 2
N_STEPS_MIXED = 30_000
BURN_MIXED = 2_000
N_CHAINS_WIDE = 4
N_STEPS_WIDE = 10_000
BURN_WIDE = 1_000
N_CHAINS_COUPLED = 2
N_STEPS_COUPLED = 1_500
BURN_COUPLED = 200
N_REF = 4_000
AUDIT_STEPS = 120
P_REFRESH = 0.10  # occasional momentum refresh keeps ChEES-style HMC ergodic

FIELDNAMES = [
    "timestamp",
    "git_commit",
    "status",
    "held_in_score",
    "held_out_score",
    "gate_pass",
    "wall_sec",
    "notes",
]


# ---------------------------------------------------------------------------
# Analytic mixed-measure target: x | (k,c) ~ N(mu(k,c), sigma^2), so the
# discrete marginal p(k,c) is exactly softmax(a_k + b_c) with no quadrature.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MixedTarget:
    name: str
    split: str
    dc: int
    do: int
    cat_sizes: tuple[int, ...]
    periods: jnp.ndarray
    a_arrays: tuple[np.ndarray, ...]
    b_arrays: tuple[np.ndarray, ...]
    coef: np.ndarray  # (dc, do + ncat)
    sigma: float
    flat_log_prob: Callable[[jax.Array], jax.Array]
    pmf_flat: np.ndarray  # (K0*...*C0*...,) exact joint pmf of (k..., c...)
    cat_pmf: np.ndarray  # (C0*C1*...,) exact marginal of the categorical block
    exact_mean_x: np.ndarray  # (dc,)
    exact_mean_k: np.ndarray  # (do,)
    exact_var_k: np.ndarray  # (do,)

    def conditional_mean(self, k: jax.Array, c: jax.Array) -> jax.Array:
        disc = jnp.concatenate([k, c])
        return jnp.asarray(self.coef, dtype=jnp.float64) @ disc

    def exact_sample(self, key: jax.Array, n: int) -> np.ndarray:
        idx = jax.random.categorical(key, jnp.log(jnp.asarray(self.pmf_flat)), shape=(n,))
        combos = np.array(np.unravel_index(np.asarray(idx), self.disc_shape)).T
        k = combos[:, : self.do].astype(np.float64)
        c = combos[:, self.do :].astype(np.float64)
        mu = (np.concatenate([k, c], axis=-1) @ self.coef.T)
        kg = jax.random.normal(key, (n, self.dc))
        return np.concatenate([mu + self.sigma * np.asarray(kg), combos.astype(np.float64)], axis=-1)

    @property
    def disc_shape(self) -> tuple[int, ...]:
        return tuple(int(p) for p in self.periods) + tuple(self.cat_sizes)


def build_mixed_target(
    name: str,
    split: str,
    a_arrays: tuple[np.ndarray, ...],
    b_arrays: tuple[np.ndarray, ...],
    coef: np.ndarray,
    sigma: float,
) -> MixedTarget:
    dc = coef.shape[0]
    do = len(a_arrays)
    cat_sizes = tuple(len(b) for b in b_arrays)
    periods_np = np.array([len(a) for a in a_arrays], dtype=np.int64)
    periods = jnp.asarray(periods_np)
    A = [jnp.asarray(a, dtype=jnp.float64) for a in a_arrays]
    B = [jnp.asarray(b, dtype=jnp.float64) for b in b_arrays]
    coef_j = jnp.asarray(coef, dtype=jnp.float64)

    def flat_log_prob(z: jax.Array) -> jax.Array:
        x = z[:dc]
        disc = z[dc:]
        mu = coef_j @ disc
        lp = -0.5 * jnp.sum(((x - mu) / sigma) ** 2)
        for j, Aj in enumerate(A):
            lp = lp + Aj[jnp.asarray(disc[j], dtype=jnp.int32)]
        for m, Bm in enumerate(B):
            lp = lp + Bm[jnp.asarray(disc[do + m], dtype=jnp.int32)]
        return lp

    # Exact discrete marginal by enumeration (no quadrature needed).
    grids = [np.arange(len(a)) for a in a_arrays] + [np.arange(len(b)) for b in b_arrays]
    mesh = np.meshgrid(*grids, indexing="ij")
    combos = np.stack([g.ravel() for g in mesh], axis=-1).astype(np.float64)
    logw = np.zeros(len(combos), dtype=np.float64)
    for j, a in enumerate(a_arrays):
        logw += a[combos[:, j].astype(int)]
    for m, b in enumerate(b_arrays):
        logw += b[combos[:, do + m].astype(int)]
    w = np.exp(logw - logw.max())
    pmf = w / w.sum()

    mu_all = combos @ coef.T  # (n_cells, dc)
    mean_x = pmf @ mu_all
    k_vals = combos[:, :do]
    mean_k = pmf @ k_vals
    var_k = pmf @ ((k_vals - mean_k[None, :]) ** 2)

    if cat_sizes:
        cat_logw = np.zeros(int(np.prod(cat_sizes)), dtype=np.float64)
        cmesh = np.meshgrid(*[np.arange(k) for k in cat_sizes], indexing="ij")
        ccombo = np.stack([g.ravel() for g in cmesh], axis=-1)
        for m, b in enumerate(b_arrays):
            cat_logw += b[ccombo[:, m]]
        cw = np.exp(cat_logw - cat_logw.max())
        cat_pmf = cw / cw.sum()
    else:
        cat_pmf = np.ones(1, dtype=np.float64)

    return MixedTarget(
        name=name,
        split=split,
        dc=dc,
        do=do,
        cat_sizes=cat_sizes,
        periods=periods,
        a_arrays=a_arrays,
        b_arrays=b_arrays,
        coef=coef,
        sigma=sigma,
        flat_log_prob=flat_log_prob,
        pmf_flat=pmf,
        cat_pmf=cat_pmf,
        exact_mean_x=mean_x,
        exact_mean_k=mean_k,
        exact_var_k=var_k,
    )


def build_mixed_suite() -> MixedTarget:
    # d_c=1, K=4 count ring, C=2 categories. Analytic p(k,c)=softmax(a_k+b_c).
    a = np.array([-0.30 * (k - 1.5) ** 2 for k in range(4)], dtype=np.float64)
    b = np.array([0.0, 0.60], dtype=np.float64)
    coef = np.array([[0.5, 0.8]], dtype=np.float64)  # mu = 0.5*k + 0.8*c
    return build_mixed_target("mixed_enum_4x2", "held_in", (a,), (b,), coef, sigma=1.0)


def build_wide_suite() -> MixedTarget:
    # Wide count lattice K=64 (> 30), mild tilt (tau=20) so +/-1 moves are
    # nearly always accepted and the persistent glide can go ballistic.
    a = np.array([-0.5 * ((k - 32.0) / 20.0) ** 2 for k in range(64)], dtype=np.float64)
    b = np.array([0.0, 0.20], dtype=np.float64)
    coef = np.array([[0.05, 0.30]], dtype=np.float64)
    return build_mixed_target("wide_count_64", "held_out", (a,), (b,), coef, sigma=1.0)


def build_coupled_suite() -> MixedTarget:
    # Strong (x,k) coupling: shifting k by 1 moves the conditional mode of x
    # by 5 while sigma=0.3. A conditional centering shift should restore moves.
    a = np.array([-0.15 * (k - 3.5) ** 2 for k in range(8)], dtype=np.float64)
    coef = np.array([[5.0]], dtype=np.float64)
    return build_mixed_target("coupled_8", "held_in", (a,), (), coef, sigma=0.3)


# ---------------------------------------------------------------------------
# Independent exactness checks
# ---------------------------------------------------------------------------


def check_involution() -> float:
    rng = np.random.default_rng(0)
    k = jnp.asarray(rng.integers(0, 7, size=(3,)), dtype=jnp.float64)
    m = jnp.asarray(rng.choice(np.array([-1.0, 1.0]), size=(3,)))
    periods = jnp.asarray([7, 5, 6])
    k2, m2 = lattice_involution(k, m, periods)
    k3, m3 = lattice_involution(k2, m2, periods)
    return float(jnp.max(jnp.abs(k3 - k)) + jnp.max(jnp.abs(m3 - m)))


def check_glide_stationarity(K: int = 6, eta: float = 0.05) -> tuple[float, float]:
    """Enumerate the exact 2K x 2K glide transition matrix.

    Stationarity is checked for the kernel actually used (with refresh eta).
    Skew detailed balance w.r.t. S(k,m)=(k,-m) is checked for the underlying
    accept-keep / reject-bounce lifting (eta=0): the extra momentum refresh is
    measure preserving but does *not* itself satisfy skew detailed balance.
    """
    a = -0.4 * (np.arange(K, dtype=np.float64) - (K - 1) / 2.0) ** 2
    mvals = (1, -1)
    P0 = np.zeros((2 * K, 2 * K), dtype=np.float64)
    for k in range(K):
        for mi, mv in enumerate(mvals):
            s = 2 * k + mi
            kp = (k + mv) % K
            acc = min(1.0, float(np.exp(a[kp] - a[k])))
            # accept: keep momentum; reject: bounce momentum (skew-DB lifting)
            P0[s, 2 * kp + mi] += acc
            P0[s, 2 * k + ((mi + 1) % 2)] += 1.0 - acc

    # P = (1-eta) P0 + eta * (pure momentum flip)
    flip = np.zeros((2 * K, 2 * K), dtype=np.float64)
    for s in range(2 * K):
        flip[s, 2 * (s // 2) + ((s % 2 + 1) % 2)] = 1.0
    P = (1.0 - eta) * P0 + eta * flip

    pmf = np.exp(a - a.max())
    pmf /= pmf.sum()
    stat = np.repeat(pmf / 2.0, 2)
    resid = float(np.max(np.abs(stat @ P - stat)))

    def S(s: int) -> int:
        return 2 * (s // 2) + ((s % 2 + 1) % 2)

    skew = 0.0
    for s in range(2 * K):
        for t in range(2 * K):
            skew = max(skew, abs(stat[s] * P0[s, t] - stat[S(t)] * P0[S(t), S(s)]))
    return resid, float(skew)


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def log_result(
    status: str,
    held_in_score: float | str,
    held_out_score: float | str,
    gate_pass: bool,
    wall_sec: float,
    notes: str = "",
) -> None:
    write_header = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": _git_short_sha(),
                "status": status,
                "held_in_score": (
                    f"{held_in_score:.6f}" if isinstance(held_in_score, float) else held_in_score
                ),
                "held_out_score": (
                    f"{held_out_score:.6f}" if isinstance(held_out_score, float) else held_out_score
                ),
                "gate_pass": str(gate_pass),
                "wall_sec": f"{wall_sec:.2f}",
                "notes": notes,
            }
        )


def _initial_state(tgt: MixedTarget, key: jax.Array) -> tuple[jax.Array, jax.Array]:
    k_idx = jax.random.categorical(key, jnp.log(jnp.asarray(tgt.pmf_flat)))
    combos = np.array(np.unravel_index(int(k_idx), tgt.disc_shape)).astype(np.float64)
    disc = combos
    mu = disc @ tgt.coef.T
    x = mu + tgt.sigma * np.asarray(jax.random.normal(key, (tgt.dc,)))
    z = jnp.asarray(np.concatenate([x, combos]), dtype=jnp.float64)
    m = jnp.asarray(np.where(jax.random.uniform(key, (tgt.do,)) < 0.5, -1.0, 1.0))
    return z, m


def _metered_target(tgt: MixedTarget, max_evals: int) -> CountedTarget:
    wrapper = Target(
        name=tgt.name,
        dim=tgt.dc + tgt.do + len(tgt.cat_sizes),
        split=tgt.split,  # type: ignore[arg-type]
        log_prob=tgt.flat_log_prob,
    )
    return CountedTarget(wrapper, max_evals=max_evals)


def audit_eval_count(tgt: MixedTarget, eta: float, L: int, h: float, shift: bool = False) -> int:
    """Verify the analytic per-step call count against a metered CountedTarget."""
    expected = AUDIT_STEPS * evals_per_step(tgt.do, tgt.cat_sizes, L)
    ct = _metered_target(tgt, expected + 10)
    z0, m0 = _initial_state(tgt, jax.random.PRNGKey(7))
    sample_chain(
        z0,
        m0,
        dc=tgt.dc,
        do=tgt.do,
        periods=tgt.periods,
        cat_sizes=tgt.cat_sizes,
        logp=ct.log_prob,
        vag=ct.value_and_grad,
        key=jax.random.PRNGKey(8),
        n_steps=AUDIT_STEPS,
        burn=0,
        L=L,
        h=h,
        mass_inv=jnp.ones((tgt.dc,), dtype=jnp.float64),
        eta_ord=eta,
        p_refresh=P_REFRESH,
        conditional_mean=tgt.conditional_mean if shift else None,
    )
    if ct.total_calls != expected:
        raise ValueError(
            f"{tgt.name}: metered calls {ct.total_calls} != analytic count {expected}"
        )
    return expected


def evaluate_mixed(tgt: MixedTarget, eta: float, L: int = 2, h: float = 0.15) -> dict:
    audit_eval_count(tgt, eta, L, h)
    logp = tgt.flat_log_prob
    vag = jax.value_and_grad(tgt.flat_log_prob)
    key = jax.random.PRNGKey(1234)
    chains = []
    t0 = time.perf_counter()
    for c in range(N_CHAINS_MIXED):
        key, k_init, k_chain = jax.random.split(key, 3)
        z0, m0 = _initial_state(tgt, k_init)
        ch, _ = sample_chain_jit(
            z0,
            m0,
            dc=tgt.dc,
            do=tgt.do,
            periods=tgt.periods,
            cat_sizes=tgt.cat_sizes,
            logp=logp,
            vag=vag,
            key=k_chain,
            n_steps=N_STEPS_MIXED,
            burn=BURN_MIXED,
            L=L,
            h=h,
            mass_inv=jnp.ones((tgt.dc,), dtype=jnp.float64),
            eta_ord=eta,
            p_refresh=P_REFRESH,
        )
        chains.append(ch)
    wall = time.perf_counter() - t0
    evals = N_CHAINS_MIXED * N_STEPS_MIXED * evals_per_step(tgt.do, tgt.cat_sizes, L)
    if evals > MAX_EVALS_MIXED:
        raise BudgetExceededError(f"{tgt.name}: {evals} evals > {MAX_EVALS_MIXED}")
    chains = np.asarray(chains, dtype=np.float64)
    check_no_nans(chains, name=f"{tgt.name}_chains")
    flat = chains.reshape(-1, tgt.dc + tgt.do + len(tgt.cat_sizes))

    k_idx = flat[:, tgt.dc : tgt.dc + tgt.do].astype(int)
    c_idx = flat[:, tgt.dc + tgt.do :].astype(int)
    n_cells = len(tgt.pmf_flat)
    lin = np.zeros(len(flat), dtype=np.int64)
    for j in range(tgt.do):
        lin = lin * int(tgt.periods[j]) + k_idx[:, j]
    for m, km in enumerate(tgt.cat_sizes):
        lin = lin * km + c_idx[:, m]
    emp = np.bincount(lin, minlength=n_cells).astype(np.float64) / len(lin)
    tvd = float(0.5 * np.sum(np.abs(emp - tgt.pmf_flat)))

    cat_lin = np.zeros(len(flat), dtype=np.int64)
    for m, km in enumerate(tgt.cat_sizes):
        cat_lin = cat_lin * km + c_idx[:, m]
    cat_emp = np.bincount(cat_lin, minlength=len(tgt.cat_pmf)).astype(np.float64) / len(flat)
    cat_err = float(np.max(np.abs(cat_emp - tgt.cat_pmf))) if tgt.cat_sizes else 0.0
    mean_x_err = float(np.linalg.norm(flat[:, : tgt.dc].mean(0) - tgt.exact_mean_x))

    ref_key = jax.random.PRNGKey(99)
    ref = tgt.exact_sample(ref_key, N_REF)
    swd = sliced_wasserstein_distance(flat, ref)
    moment_err = float(np.linalg.norm(flat.mean(0) - ref.mean(0)) / np.sqrt(flat.shape[1]))
    t2_gate = gate_asymptotic_exact(swd, moment_err, max_swd=1.0, max_moment_err=1.0)

    return {
        "tvd": tvd,
        "cat_err": cat_err,
        "mean_x_err": mean_x_err,
        "swd": float(swd),
        "moment_err": moment_err,
        "t2_gate": bool(t2_gate),
        "evals": int(evals),
        "wall": wall,
        "n_samples": len(flat),
    }


def evaluate_wide(tgt: MixedTarget, eta: float, L: int = 2, h: float = 0.15) -> dict:
    audit_eval_count(tgt, eta, L, h)
    logp = tgt.flat_log_prob
    vag = jax.value_and_grad(tgt.flat_log_prob)
    key = jax.random.PRNGKey(5678)
    chains = []
    t0 = time.perf_counter()
    for c in range(N_CHAINS_WIDE):
        key, k_init, k_chain = jax.random.split(key, 3)
        z0, m0 = _initial_state(tgt, k_init)
        ch, _ = sample_chain_jit(
            z0,
            m0,
            dc=tgt.dc,
            do=tgt.do,
            periods=tgt.periods,
            cat_sizes=tgt.cat_sizes,
            logp=logp,
            vag=vag,
            key=k_chain,
            n_steps=N_STEPS_WIDE,
            burn=BURN_WIDE,
            L=L,
            h=h,
            mass_inv=jnp.ones((tgt.dc,), dtype=jnp.float64),
            eta_ord=eta,
            p_refresh=P_REFRESH,
        )
        chains.append(ch)
    wall = time.perf_counter() - t0
    evals = N_CHAINS_WIDE * N_STEPS_WIDE * evals_per_step(tgt.do, tgt.cat_sizes, L)
    if evals > MAX_EVALS_WIDE:
        raise BudgetExceededError(f"{tgt.name}: {evals} evals > {MAX_EVALS_WIDE}")
    chains = np.asarray(chains, dtype=np.float64)
    check_no_nans(chains, name=f"{tgt.name}_chains")
    kchains = chains[:, :, tgt.dc : tgt.dc + tgt.do]
    ess = min_ess(kchains)
    calls = max(evals, 1)
    kvals = kchains.reshape(-1, tgt.do)
    mean_k_err = float(np.abs(kvals.mean(0) - tgt.exact_mean_k).max())
    var_k = kvals.var(0)
    rel_var_err = float(np.abs(var_k - tgt.exact_var_k).max() / max(tgt.exact_var_k.max(), 1.0))
    return {
        "ess": float(ess),
        "evals": int(calls),
        "ess1k": float(ess / calls * 1000.0),
        "mean_k_err": mean_k_err,
        "rel_var_err": rel_var_err,
        "wall": wall,
        "n_samples": int(kvals.shape[0]),
    }


def evaluate_coupling(tgt: MixedTarget, shifted: bool, eta: float = 0.02) -> dict:
    audit_eval_count(tgt, eta, 2, 0.15, shift=shifted)
    logp = tgt.flat_log_prob
    vag = jax.value_and_grad(tgt.flat_log_prob)
    key = jax.random.PRNGKey(4242)
    accs = []
    t0 = time.perf_counter()
    for c in range(N_CHAINS_COUPLED):
        key, k_init, k_chain = jax.random.split(key, 3)
        z0, m0 = _initial_state(tgt, k_init)
        _, acc = sample_chain_jit(
            z0,
            m0,
            dc=tgt.dc,
            do=tgt.do,
            periods=tgt.periods,
            cat_sizes=tgt.cat_sizes,
            logp=logp,
            vag=vag,
            key=k_chain,
            n_steps=N_STEPS_COUPLED,
            burn=BURN_COUPLED,
            L=2,
            h=0.15,
            mass_inv=jnp.ones((tgt.dc,), dtype=jnp.float64),
            eta_ord=eta,
            p_refresh=P_REFRESH,
            conditional_mean=tgt.conditional_mean if shifted else None,
        )
        accs.append(acc)
    evals = N_CHAINS_COUPLED * N_STEPS_COUPLED * evals_per_step(tgt.do, tgt.cat_sizes, 2)
    if evals > MAX_EVALS_COUPLED:
        raise BudgetExceededError(f"{tgt.name}: {evals} evals > {MAX_EVALS_COUPLED}")
    return {"acc": float(np.mean(accs)), "evals": int(evals), "wall": time.perf_counter() - t0}


def run_experiment() -> dict:
    mixed = build_mixed_suite()
    wide = build_wide_suite()
    coupled = build_coupled_suite()
    return {
        "inv_err": check_involution(),
        "glide_stat": check_glide_stationarity(),
        "mixed": {
            "kinetic": evaluate_mixed(mixed, ETA_KINETIC),
            "baseline": evaluate_mixed(mixed, ETA_BASELINE),
        },
        "wide": {
            "kinetic": evaluate_wide(wide, ETA_KINETIC),
            "baseline": evaluate_wide(wide, ETA_BASELINE),
        },
        "couple": {
            "plain": evaluate_coupling(coupled, shifted=False),
            "shifted": evaluate_coupling(coupled, shifted=True),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 122_cdo_kinetic_flow")
    parser.add_argument("--status", default="ok", help="Status label for results.tsv")
    parser.add_argument("--desc", "--notes", dest="notes", default="", help="Run notes")
    parser.add_argument(
        "--method",
        choices=("kinetic", "baseline"),
        default="kinetic",
        help="Which method's scores are logged in results.tsv (both are always evaluated)",
    )
    parser.add_argument("--no-log", action="store_true", help="Skip appending to results.tsv")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
        wall = time.perf_counter() - t0
        mix_k, mix_b = res["mixed"]["kinetic"], res["mixed"]["baseline"]
        wide_k, wide_b = res["wide"]["kinetic"], res["wide"]["baseline"]
        cpl_plain, cpl_shift = res["couple"]["plain"], res["couple"]["shifted"]
        inv_err = res["inv_err"]
        stat_resid, skew_resid = res["glide_stat"]

        ess_ratio = wide_k["ess1k"] / max(wide_b["ess1k"], 1e-12)
        checks = [
            ("lattice glide involution (exact)", inv_err == 0.0, f"max_err={inv_err:.1e}"),
            (
                "ordinal glide stationarity (exact enumeration)",
                stat_resid < 1e-10 and skew_resid < 1e-10,
                f"stat_resid={stat_resid:.2e} skew_resid={skew_resid:.2e}",
            ),
            ("mixed TVD < 0.02 (kinetic)", mix_k["tvd"] < 0.02, f"tvd={mix_k['tvd']:.5f} baseline={mix_b['tvd']:.5f}"),
            (
                "category-prob error < 0.02 (kinetic)",
                mix_k["cat_err"] < 0.02,
                f"cat_err={mix_k['cat_err']:.5f} baseline={mix_b['cat_err']:.5f}",
            ),
            (
                "mixed x mean error < 0.20 (kinetic)",
                mix_k["mean_x_err"] < 0.20,
                f"mean_x_err={mix_k['mean_x_err']:.4f}",
            ),
            (
                "T2 asymptotic-exact gate (kinetic)",
                mix_k["t2_gate"],
                f"swd={mix_k['swd']:.4f} moment_err={mix_k['moment_err']:.4f}",
            ),
            (
                "wide-lattice MinESS/eval kinetic > baseline (ratio > 1.5)",
                ess_ratio > 1.5,
                f"kin={wide_k['ess1k']:.3f} base={wide_b['ess1k']:.3f} ratio={ess_ratio:.2f}",
            ),
            (
                "wide-lattice mean k error < 2.0 (kinetic)",
                wide_k["mean_k_err"] < 2.0,
                f"mean_k_err={wide_k['mean_k_err']:.3f} rel_var_err={wide_k['rel_var_err']:.3f}",
            ),
            (
                "conditional centering restores acceptance",
                cpl_shift["acc"] > cpl_plain["acc"] + 0.20,
                f"plain={cpl_plain['acc']:.4f} shifted={cpl_shift['acc']:.4f}",
            ),
            ("wall cap <= 480s", wall <= MAX_WALL_SEC, f"wall={wall:.2f}s"),
        ]

        print("=" * 78)
        for name, ok, detail in checks:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        print("=" * 78)

        gate_pass = all(ok for _, ok, _ in checks)
        sel = res["mixed"][args.method]
        sel_wide = res["wide"][args.method]
        score_hi = -sel["tvd"] - sel["cat_err"] - 0.02 * sel["wall"]
        score_ho = sel_wide["ess1k"] - 0.5 * sel_wide["rel_var_err"] - 0.02 * sel_wide["wall"]

        summary = (
            f"kin_tvd={mix_k['tvd']:.5f} kin_cat={mix_k['cat_err']:.5f} "
            f"kin_ess1k={wide_k['ess1k']:.3f} base_ess1k={wide_b['ess1k']:.3f} "
            f"ess_ratio={ess_ratio:.2f} kin_evals={wide_k['evals']} "
            f"cpl_plain={cpl_plain['acc']:.3f} cpl_shift={cpl_shift['acc']:.3f}"
        )
        notes = f"{args.notes} | {summary}".strip(" |")
        if not args.no_log:
            log_result(
                args.status if gate_pass else "gate_fail",
                float(score_hi),
                float(score_ho),
                gate_pass,
                wall,
                notes,
            )
        tag = "PASS" if gate_pass else "GATE FAIL"
        print(
            f"[{tag}] held_in_score={score_hi:.6f} held_out_score={score_ho:.6f} "
            f"wall={wall:.2f}s | {summary}"
        )
        if not gate_pass:
            raise SystemExit(1)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
