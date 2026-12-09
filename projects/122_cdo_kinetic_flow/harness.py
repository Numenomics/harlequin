"""Evaluation harness for 122_cdo_kinetic_flow (CDO-Kinetic Flow).

All ordinal coordinates live on bounded lattices {0..K-1}: proposals past an
end are rejected, so persistent momentum must bounce at the walls (no ring
for the walker to circle).  Checks:

* the glide's transition matrix, read off ``ordinal_glide_step`` itself by
  probing its accept boundary, is stationary for the exact conditional and
  satisfies skew detailed balance (eta = 0);
* TVD / category error / x moments on a small mixed target with an analytic
  discrete marginal;
* ordinal MinESS per target evaluation on two wide lattices (K = 64: nearly
  flat and peaked) against the reversible +-1 kernel (eta = 1/2);
* conditional centering on a strongly coupled (x, k) target;
* the analytic evaluation count against a metered ``CountedTarget`` run.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: E402,F401  # Ensures jax_enable_x64=True
from cdo_kinetic_flow import evals_per_step, lattice_involution, ordinal_glide_step, sample_chain  # noqa: E402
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
DEFAULT_TIMEOUT_SEC = 900.0
MAX_WALL_SEC = 900.0
MAX_EVALS = 1_500_000  # per (target, method) run
ETA_KINETIC, ETA_BASELINE = 0.01, 0.5
P_REFRESH = 0.10
L, H = 2, 0.15
N_CHAINS_MIXED, N_STEPS_MIXED, BURN_MIXED = 2, 30_000, 2_000
N_CHAINS_WIDE, N_STEPS_WIDE, BURN_WIDE = 4, 10_000, 1_000
N_CHAINS_COUPLED, N_STEPS_COUPLED, BURN_COUPLED = 2, 1_500, 200
N_REF, AUDIT_STEPS = 4_000, 120
FIELDNAMES = ["timestamp", "git_commit", "status", "held_in_score", "held_out_score", "gate_pass", "wall_sec", "notes"]


@dataclass(frozen=True)
class MixedTarget:
    """x | (k, c) ~ N(coef @ (k, c), sigma^2 I); p(k, c) proportional to exp(a_k + b_c)."""

    name: str
    a: tuple[np.ndarray, ...]
    b: tuple[np.ndarray, ...]
    coef: np.ndarray
    sigma: float

    @property
    def dc(self) -> int:
        return self.coef.shape[0]

    @property
    def do(self) -> int:
        return len(self.a)

    @property
    def sizes(self) -> jnp.ndarray:
        return jnp.asarray([len(a) for a in self.a], dtype=jnp.float64)

    @property
    def cat_sizes(self) -> tuple[int, ...]:
        return tuple(len(b) for b in self.b)

    @property
    def disc_shape(self) -> tuple[int, ...]:
        return tuple(len(a) for a in self.a) + self.cat_sizes

    def log_prob(self, z: jax.Array) -> jax.Array:
        x, disc = z[: self.dc], z[self.dc :]
        lp = -0.5 * jnp.sum(((x - jnp.asarray(self.coef) @ disc) / self.sigma) ** 2)
        for j, t in enumerate(self.a + self.b):
            lp = lp + jnp.asarray(t)[disc[j].astype(jnp.int32)]
        return lp

    def conditional_mean(self, k: jax.Array, c: jax.Array) -> jax.Array:
        return jnp.asarray(self.coef) @ jnp.concatenate([k, c])

    def pmf(self) -> np.ndarray:
        """Exact joint pmf of (k, c) over disc_shape, by enumeration."""
        logw = np.zeros(self.disc_shape)
        for j, t in enumerate(self.a + self.b):
            shape = [1] * len(self.disc_shape)
            shape[j] = len(t)
            logw = logw + t.reshape(shape)
        w = np.exp(logw - logw.max())
        return w / w.sum()

    def exact_sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        pmf = self.pmf()
        cells = np.array(np.unravel_index(rng.choice(pmf.size, size=n, p=pmf.ravel()), self.disc_shape)).T.astype(float)
        x = cells @ self.coef.T + self.sigma * rng.normal(size=(n, self.dc))
        return np.concatenate([x, cells], axis=1)


def mixed_target() -> MixedTarget:
    return MixedTarget("mixed_enum_4x2", (np.array([-0.30 * (k - 1.5) ** 2 for k in range(4)]),), (np.array([0.0, 0.6]),), np.array([[0.5, 0.8]]), 1.0)


def wide_target(tau: float) -> MixedTarget:
    a = np.array([-0.5 * ((k - 32.0) / tau) ** 2 for k in range(64)])
    return MixedTarget(f"wide_count_64_tau{tau:g}", (a,), (np.array([0.0, 0.2]),), np.array([[0.05, 0.30]]), 1.0)


def coupled_target() -> MixedTarget:
    return MixedTarget("coupled_8", (np.array([-0.15 * (k - 3.5) ** 2 for k in range(8)]),), (), np.array([[5.0]]), 0.3)


def _init(tgt: MixedTarget, seed: int) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    z = tgt.exact_sample(rng, 1)[0]
    return jnp.asarray(z), jnp.asarray(rng.choice([-1.0, 1.0], size=tgt.do))


def run_chains(tgt: MixedTarget, eta: float, n_chains: int, n_steps: int, burn: int, seed: int, logp=None, shift=False):
    kwargs = dict(dc=tgt.dc, do=tgt.do, sizes=tgt.sizes, cat_sizes=tgt.cat_sizes, logp=logp or tgt.log_prob, vag=jax.value_and_grad(logp or tgt.log_prob), L=L, h=H, eta_ord=eta, p_refresh=P_REFRESH, conditional_mean=tgt.conditional_mean if shift else None)
    evals = n_chains * n_steps * evals_per_step(tgt.do, tgt.cat_sizes, L)
    if evals > MAX_EVALS:
        raise BudgetExceededError(f"{tgt.name}: {evals} evals > {MAX_EVALS}")
    t0 = time.perf_counter()
    out = [sample_chain(*_init(tgt, seed + c), jax.random.PRNGKey(seed + 100 + c), n_steps=n_steps, burn=burn, **kwargs) for c in range(n_chains)]
    chains = np.stack([o[0] for o in out])
    check_no_nans(chains, name=tgt.name)
    return chains, float(np.mean([o[1] for o in out])), evals, time.perf_counter() - t0


# ------------------------------------------------------------------- checks


def check_involution() -> tuple[bool, str]:
    k, m = jnp.asarray([0.0, 3.0, 6.0]), jnp.asarray([1.0, -1.0, -1.0])
    k2, m2 = lattice_involution(*lattice_involution(k, m))
    err = float(jnp.abs(k2 - k).max() + jnp.abs(m2 - m).max())
    return err == 0.0, f"max_err={err:.1e}"


def check_glide_exactness(K: int = 6, eta: float = 0.05) -> tuple[bool, str]:
    """Transition matrix of ``ordinal_glide_step`` itself (do = 1, x fixed), built by probing.

    For state (k, m) the step is deterministic given (u_acc, u_ref).  With
    alpha = min(1, pi(k+m)/pi(k)) (0 outside the lattice, computed here in
    NumPy), the method is called at u_acc just below and just above alpha and
    at u_ref below and above eta; the four outcomes, weighted alpha, 1 - alpha,
    eta, 1 - eta, give the exact matrix.  Calls just either side of alpha also
    verify that the method's accept boundary sits exactly at alpha.
    """
    a = -0.4 * (np.arange(K) - (K - 1) / 2.0) ** 2
    x_fixed = 0.7
    log_pi = a - 0.5 * (x_fixed - 0.3 * np.arange(K)) ** 2  # conditional of k given x
    pi = np.exp(log_pi - log_pi.max())
    pi /= pi.sum()
    tgt_logp = lambda z: jnp.asarray(a)[z[1].astype(jnp.int32)] - 0.5 * (z[0] - 0.3 * z[1]) ** 2  # noqa: E731
    step = jax.jit(lambda z, m, ua, ur, e: ordinal_glide_step(z, m, ua, ur, 1, 1, jnp.asarray([float(K)]), e, tgt_logp)[:2])
    idx = lambda k, m: 2 * int(k) + (0 if m > 0 else 1)  # noqa: E731

    def matrix(e: float) -> tuple[np.ndarray, int]:
        P = np.zeros((2 * K, 2 * K))
        boundary_errors = 0
        for k in range(K):
            for m in (1.0, -1.0):
                kp = k + int(m)
                alpha = min(1.0, pi[kp] / pi[k]) if 0 <= kp < K else 0.0
                z, mv = jnp.asarray([x_fixed, float(k)]), jnp.asarray([m])
                for ua, wa, want_accept in ((alpha * (1 - 1e-9), alpha, True), (min(alpha * (1 + 1e-9) + 1e-12, 1 - 1e-12), 1 - alpha, False)):
                    if wa <= 0.0:
                        continue
                    for ur, wr in ((e / 2, e), ((1 + e) / 2, 1 - e)):
                        if wr <= 0.0:
                            continue
                        z2, m2 = step(z, mv, jnp.asarray([ua]), jnp.asarray([ur]), e)
                        accepted = float(z2[1]) != k
                        boundary_errors += accepted != want_accept
                        P[idx(k, m), idx(z2[1], float(m2[0]))] += wa * wr
        return P, boundary_errors

    stat = np.repeat(pi / 2.0, 2)
    P, err_eta = matrix(eta)
    P0, err0 = matrix(0.0)
    resid = float(np.abs(stat @ P - stat).max())
    flip = lambda s: s ^ 1  # noqa: E731  # S(k, m) = (k, -m)
    skew = max(abs(stat[s] * P0[s, t] - stat[flip(t)] * P0[flip(t), flip(s)]) for s in range(2 * K) for t in range(2 * K))
    rows = float(np.abs(P.sum(1) - 1).max())
    ok = resid < 1e-10 and skew < 1e-10 and rows < 1e-12 and err_eta + err0 == 0
    return ok, f"stat_resid={resid:.2e} skew_resid={skew:.2e} row_sum_err={rows:.1e} accept_boundary_errors={err_eta + err0}"


def audit_eval_count(tgt: MixedTarget, shift: bool = False) -> int:
    """The analytic per-step count matches a metered CountedTarget run under jit."""
    expected = AUDIT_STEPS * evals_per_step(tgt.do, tgt.cat_sizes, L)
    ct = CountedTarget(Target(name=tgt.name, dim=tgt.dc + tgt.do + len(tgt.cat_sizes), split="held_in", log_prob=tgt.log_prob), max_evals=expected + 10)
    kw = dict(dc=tgt.dc, do=tgt.do, sizes=tgt.sizes, cat_sizes=tgt.cat_sizes, logp=ct.log_prob, vag=ct.value_and_grad, L=L, h=H, eta_ord=ETA_KINETIC, p_refresh=P_REFRESH, conditional_mean=tgt.conditional_mean if shift else None)
    sample_chain(*_init(tgt, 7), jax.random.PRNGKey(8), n_steps=AUDIT_STEPS, burn=0, **kw)
    if ct.total_calls != expected:
        raise ValueError(f"{tgt.name}: metered calls {ct.total_calls} != analytic {expected}")
    return expected


def evaluate_mixed(tgt: MixedTarget, eta: float) -> dict:
    chains, _, evals, wall = run_chains(tgt, eta, N_CHAINS_MIXED, N_STEPS_MIXED, BURN_MIXED, seed=1234)
    flat = chains.reshape(-1, chains.shape[-1])
    cells = np.ravel_multi_index(flat[:, tgt.dc :].astype(int).T, tgt.disc_shape)
    emp = np.bincount(cells, minlength=int(np.prod(tgt.disc_shape))) / len(cells)
    pmf = tgt.pmf().ravel()
    cat_exact = tgt.pmf().sum(axis=tuple(range(tgt.do)))
    cat_emp = emp.reshape(tgt.disc_shape).sum(axis=tuple(range(tgt.do)))
    cells_all = np.array(np.unravel_index(np.arange(pmf.size), tgt.disc_shape)).T.astype(float)
    mu = cells_all @ tgt.coef.T  # exact x moments: E[x] = E[mu], Var[x] = sigma^2 + Var[mu]
    x_mean = pmf @ mu
    x_sd = np.sqrt(tgt.sigma**2 + pmf @ (mu - x_mean) ** 2)
    ref = tgt.exact_sample(np.random.default_rng(99), N_REF)
    swd = float(sliced_wasserstein_distance(flat, ref))
    moment_err = float(np.linalg.norm(flat.mean(0) - ref.mean(0)) / np.sqrt(flat.shape[1]))
    return {
        "tvd": float(0.5 * np.abs(emp - pmf).sum()),
        "cat_err": float(np.abs(cat_emp - cat_exact).max()),
        "x_mean_err": float(np.abs(flat[:, : tgt.dc].mean(0) - x_mean).max()),
        "x_sd_rel_err": float(np.abs(flat[:, : tgt.dc].std(0) / x_sd - 1).max()),
        "swd": swd,
        "moment_err": moment_err,
        "t2_gate": gate_asymptotic_exact(swd, moment_err, max_swd=0.08, max_moment_err=0.05),
        "evals": evals,
        "wall": wall,
    }


def evaluate_wide(tgt: MixedTarget, eta: float) -> dict:
    chains, acc, evals, wall = run_chains(tgt, eta, N_CHAINS_WIDE, N_STEPS_WIDE, BURN_WIDE, seed=5678)
    k = chains[:, :, tgt.dc : tgt.dc + tgt.do]
    pmf_k = tgt.pmf().sum(axis=tuple(range(tgt.do, len(tgt.disc_shape))))
    grid = np.arange(pmf_k.size)
    mean_k, var_k = pmf_k @ grid, pmf_k @ (grid - pmf_k @ grid) ** 2
    ess = float(min_ess(k))
    return {
        "ess1k": ess / evals * 1000.0,
        "ess": ess,
        "acc": acc,
        "mean_k_err": float(abs(k.mean() - mean_k)),
        "rel_var_err": float(abs(k.var() - var_k) / var_k),
        "evals": evals,
        "wall": wall,
    }


def evaluate_coupling(tgt: MixedTarget, shifted: bool) -> float:
    audit_eval_count(tgt, shift=shifted)
    _, acc, _, _ = run_chains(tgt, 0.02, N_CHAINS_COUPLED, N_STEPS_COUPLED, BURN_COUPLED, seed=4242, shift=shifted)
    return acc


def run_experiment() -> dict:
    mix, flat, peak = mixed_target(), wide_target(20.0), wide_target(6.0)
    for t in (mix, flat):
        audit_eval_count(t)
    return {
        "involution": check_involution(),
        "glide": check_glide_exactness(),
        "mixed": {m: evaluate_mixed(mix, e) for m, e in (("kinetic", ETA_KINETIC), ("baseline", ETA_BASELINE))},
        "flat": {m: evaluate_wide(flat, e) for m, e in (("kinetic", ETA_KINETIC), ("baseline", ETA_BASELINE))},
        "peak": {m: evaluate_wide(peak, e) for m, e in (("kinetic", ETA_KINETIC), ("baseline", ETA_BASELINE))},
        "couple": {s: evaluate_coupling(coupled_target(), s) for s in (False, True)},
    }


# -------------------------------------------------------------------- driver


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def log_result(status: str, held_in, held_out, gate_pass: bool, wall: float, notes: str) -> None:
    write_header = not RESULTS_FILE.exists() or RESULTS_FILE.stat().st_size == 0
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        if write_header:
            w.writeheader()
        fmt = lambda v: f"{v:.6f}" if isinstance(v, float) else v  # noqa: E731
        w.writerow({"timestamp": datetime.now(UTC).isoformat(timespec="seconds"), "git_commit": _git_short_sha(), "status": status, "held_in_score": fmt(held_in), "held_out_score": fmt(held_out), "gate_pass": str(gate_pass), "wall_sec": f"{wall:.2f}", "notes": notes})


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 122_cdo_kinetic_flow")
    parser.add_argument("--status", default="ok")
    parser.add_argument("--desc", "--notes", dest="notes", default="")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        res = run_with_timeout(run_experiment, DEFAULT_TIMEOUT_SEC)
    except (BudgetExceededError, TimeoutError, ValueError) as exc:
        wall = time.perf_counter() - t0
        if not args.no_log:
            log_result("gate_fail", "nan", "nan", False, wall, str(exc))
        print(f"[GATE FAIL] {exc} ({wall:.2f}s)")
        raise SystemExit(1) from exc
    wall = time.perf_counter() - t0
    mk, mb = res["mixed"]["kinetic"], res["mixed"]["baseline"]
    fk, fb = res["flat"]["kinetic"], res["flat"]["baseline"]
    pk, pb = res["peak"]["kinetic"], res["peak"]["baseline"]
    flat_ratio, peak_ratio = fk["ess1k"] / fb["ess1k"], pk["ess1k"] / pb["ess1k"]
    plain, shifted = res["couple"][False], res["couple"][True]
    checks: list[tuple[str, bool, str]] = [
        ("lattice involution (exact)", *res["involution"]),
        ("ordinal glide exactness (method's own transition matrix)", *res["glide"]),
        ("mixed TVD < 0.02 (kinetic)", mk["tvd"] < 0.02, f"tvd={mk['tvd']:.5f} baseline={mb['tvd']:.5f}"),
        ("category-prob error < 0.02 (kinetic)", mk["cat_err"] < 0.02, f"cat_err={mk['cat_err']:.5f} baseline={mb['cat_err']:.5f}"),
        ("mixed x moments (kinetic)", mk["x_mean_err"] < 0.08 and mk["x_sd_rel_err"] < 0.08, f"x_mean_err={mk['x_mean_err']:.4f} x_sd_rel_err={mk['x_sd_rel_err']:.4f}"),
        ("T2 gate: SWD < 0.08, moment err < 0.05 (kinetic)", mk["t2_gate"], f"swd={mk['swd']:.4f} moment_err={mk['moment_err']:.4f}"),
        ("bounded flat K=64: MinESS/eval ratio > 1.5", flat_ratio > 1.5, f"kin={fk['ess1k']:.3f} base={fb['ess1k']:.3f} ratio={flat_ratio:.2f} acc={fk['acc']:.3f}/{fb['acc']:.3f}"),
        ("bounded peaked K=64 (sd 6): MinESS/eval ratio > 1.5", peak_ratio > 1.5, f"kin={pk['ess1k']:.3f} base={pb['ess1k']:.3f} ratio={peak_ratio:.2f} acc={pk['acc']:.3f}/{pb['acc']:.3f}"),
        ("wide-lattice mean k (kinetic)", fk["mean_k_err"] < 2.0 and pk["mean_k_err"] < 1.0, f"flat mean_err={fk['mean_k_err']:.3f} rel_var_err={fk['rel_var_err']:.3f} | peaked mean_err={pk['mean_k_err']:.3f} rel_var_err={pk['rel_var_err']:.3f}"),
        ("conditional centering restores acceptance", shifted > plain + 0.20, f"plain={plain:.4f} shifted={shifted:.4f}"),
        (f"wall cap <= {MAX_WALL_SEC:.0f}s", wall <= MAX_WALL_SEC, f"wall={wall:.2f}s"),
    ]
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    gate_pass = all(ok for _, ok, _ in checks)

    def scores(mix: dict, wide: dict) -> tuple[float, float]:
        return -mix["tvd"] - mix["cat_err"] - 0.02 * mix["wall"], wide["ess1k"] - 0.5 * wide["rel_var_err"] - 0.02 * wide["wall"]

    summary = (
        f"kin_tvd={mk['tvd']:.5f} base_tvd={mb['tvd']:.5f} flat_ess1k={fk['ess1k']:.3f}/{fb['ess1k']:.3f} (x{flat_ratio:.2f}) "
        f"peak_ess1k={pk['ess1k']:.3f}/{pb['ess1k']:.3f} (x{peak_ratio:.2f}) cpl={plain:.3f}->{shifted:.3f}"
    )
    if not args.no_log:
        log_result("baseline", *scores(mb, fb), True, wall, f"{args.notes} | reversible +-1 (eta=0.5), bounded lattices | {summary}".strip(" |"))
        log_result(args.status if gate_pass else "gate_fail", *scores(mk, fk), gate_pass, wall, f"{args.notes} | kinetic eta=0.01, bounded lattices | {summary}".strip(" |"))
    hi, ho = scores(mk, fk)
    print(f"[{'PASS' if gate_pass else 'GATE FAIL'}] held_in_score={hi:.6f} held_out_score={ho:.6f} wall={wall:.2f}s | {summary}")
    if not gate_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
