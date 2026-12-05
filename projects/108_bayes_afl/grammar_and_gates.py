"""[IMMUTABLE] Tier A pushforward diffeomorphism AST, Red hygiene, and Oracle Solvability Gate for 108_bayes_afl."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shared  # noqa: F401  # Ensures jax_enable_x64=True
from shared.gates import MeteredTarget, check_no_nans  # noqa: E402
from shared.metrics import energy_distance  # noqa: E402
from shared.targets import Target  # noqa: E402

# Lazy-loaded frozen primitives from 102_bayessort
_BAYESSORT_DIR = REPO_ROOT / "projects" / "102_bayessort"
_PRIMITIVES_MOD: Any = None

SOLVABLE_E_TRUE_MAX = 0.35
MAX_GRAD_NORM_P99 = 500.0
MIN_COV_EIG = 1e-4
MAX_COV_EIG = 1e4


def _get_bayessort_primitives() -> Any:
    """Import frozen 102_bayessort primitives without polluting top-level module names."""
    global _PRIMITIVES_MOD
    if _PRIMITIVES_MOD is None:
        spec = importlib.util.spec_from_file_location(
            "bayessort_primitives", _BAYESSORT_DIR / "primitives.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load primitives from {_BAYESSORT_DIR}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PRIMITIVES_MOD = mod
    return _PRIMITIVES_MOD


@dataclass(frozen=True)
class MixBase:
    """Base mixture distribution ('normal' or 'student_t') in R^D."""

    kind: str  # "normal" | "student_t"
    weights: np.ndarray  # (K,)
    means: np.ndarray  # (K, D)
    scales: np.ndarray  # (K, D)
    df: float = 5.0

    @property
    def dim(self) -> int:
        return int(self.means.shape[1])

    @property
    def n_components(self) -> int:
        return int(self.means.shape[0])

    def _component_log_prob(self, z: jax.Array) -> jax.Array:
        means = jnp.asarray(self.means, dtype=jnp.float64)
        scales = jnp.asarray(self.scales, dtype=jnp.float64)
        diff = (z[None, :] - means) / scales
        if self.kind == "normal":
            lp = -0.5 * jnp.sum(diff**2, axis=-1) - jnp.sum(
                jnp.log(scales) + 0.5 * jnp.log(2.0 * jnp.pi), axis=-1
            )
        elif self.kind == "student_t":
            nu = float(self.df)
            c = (
                gammaln(0.5 * (nu + 1.0))
                - gammaln(0.5 * nu)
                - 0.5 * np.log(nu * np.pi)
            )
            lp_1d = c - jnp.log(scales) - 0.5 * (nu + 1.0) * jnp.log1p((diff**2) / nu)
            lp = jnp.sum(lp_1d, axis=-1)
        else:
            raise ValueError(f"Unknown MixBase kind: {self.kind}")
        return lp

    def log_prob(self, z: jax.Array) -> jax.Array:
        log_w = jnp.log(jnp.asarray(self.weights, dtype=jnp.float64))
        return jax.scipy.special.logsumexp(log_w + self._component_log_prob(z))

    def responsibilities(self, z: jax.Array) -> jax.Array:
        """Exact posterior component membership probabilities of shape (K,)."""
        log_w = jnp.log(jnp.asarray(self.weights, dtype=jnp.float64))
        return jax.nn.softmax(log_w + self._component_log_prob(z))

    def sample_exact(self, key: jax.Array, n: int) -> jax.Array:
        k_comp, k_noise, k_chi = jax.random.split(key, 3)
        probs = jnp.asarray(self.weights, dtype=jnp.float64)
        comp_idx = jax.random.choice(k_comp, self.n_components, shape=(n,), p=probs)
        means = jnp.asarray(self.means, dtype=jnp.float64)[comp_idx]
        scales = jnp.asarray(self.scales, dtype=jnp.float64)[comp_idx]
        eps = jax.random.normal(k_noise, shape=(n, self.dim), dtype=jnp.float64)
        if self.kind == "student_t":
            nu = float(self.df)
            chi2 = 2.0 * jax.random.gamma(k_chi, 0.5 * nu, shape=(n, self.dim), dtype=jnp.float64)
            eps = eps / jnp.sqrt(chi2 / nu)
        return means + scales * eps


@dataclass(frozen=True)
class FunnelWarp:
    """Smoothly capped Neal's funnel warp along a single conditioning axis."""

    axis: int = 0
    alpha: float = 0.5

    def forward_and_log_det(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        d = x.shape[0]
        ax = int(self.axis) % d
        s = 3.5 * jnp.tanh(x[ax] / 3.5)
        log_scale = 0.5 * self.alpha * s
        scale = jnp.exp(log_scale)
        y = x * scale
        y = y.at[ax].set(x[ax])
        return y, (d - 1) * log_scale

    def inverse_and_log_det(self, y: jax.Array) -> tuple[jax.Array, jax.Array]:
        d = y.shape[0]
        ax = int(self.axis) % d
        s = 3.5 * jnp.tanh(y[ax] / 3.5)
        log_scale = 0.5 * self.alpha * s
        scale = jnp.exp(log_scale)
        x = y / scale
        x = x.at[ax].set(y[ax])
        return x, (d - 1) * log_scale


@dataclass(frozen=True)
class RosenbrockShear:
    """Volume-preserving quadratic shear along a conditioning axis."""

    axis: int = 0
    alpha: float = 0.25
    offset: float = 1.0

    def forward_and_log_det(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        d = x.shape[0]
        ax = int(self.axis) % d
        shift = self.alpha * (x[ax] ** 2 - self.offset)
        y = x + shift
        y = y.at[ax].set(x[ax])
        return y, jnp.zeros((), dtype=jnp.float64)

    def inverse_and_log_det(self, y: jax.Array) -> tuple[jax.Array, jax.Array]:
        d = y.shape[0]
        ax = int(self.axis) % d
        shift = self.alpha * (y[ax] ** 2 - self.offset)
        x = y - shift
        x = x.at[ax].set(y[ax])
        return x, jnp.zeros((), dtype=jnp.float64)


@dataclass(frozen=True)
class SinhArcsinh:
    """Elementwise sinh-arcsinh skew and tail-weight diffeomorphism."""

    skew: np.ndarray  # (D,) or scalar
    tail: np.ndarray  # (D,) or scalar, > 0

    def forward_and_log_det(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        skew = jnp.asarray(self.skew, dtype=jnp.float64)
        tail = jnp.asarray(self.tail, dtype=jnp.float64)
        u = tail * jnp.arcsinh(x) + skew
        y = jnp.sinh(u)
        log_det = jnp.sum(jnp.log(jnp.cosh(u)) + jnp.log(tail) - 0.5 * jnp.log1p(x**2))
        return y, log_det

    def inverse_and_log_det(self, y: jax.Array) -> tuple[jax.Array, jax.Array]:
        skew = jnp.asarray(self.skew, dtype=jnp.float64)
        tail = jnp.asarray(self.tail, dtype=jnp.float64)
        u = jnp.arcsinh(y)
        a = (u - skew) / tail
        x = jnp.sinh(a)
        log_det_fwd = jnp.sum(jnp.log(jnp.cosh(u)) + jnp.log(tail) - 0.5 * jnp.log1p(x**2))
        return x, log_det_fwd


@dataclass(frozen=True)
class PlanarPinch:
    """Invertible rank-1 planar diffeomorphism y = x + alpha * tanh(u^T x + bias) * u, |alpha| < 1."""

    direction: np.ndarray  # (D,)
    alpha: float = 0.4
    bias: float = 0.0

    def _unit_dir(self) -> jax.Array:
        u = jnp.asarray(self.direction, dtype=jnp.float64)
        return u / (jnp.linalg.norm(u) + 1e-12)

    def forward_and_log_det(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        u = self._unit_dir()
        s = jnp.dot(u, x)
        t = jnp.tanh(s + self.bias)
        y = x + (self.alpha * t) * u
        log_det = jnp.log1p(self.alpha * (1.0 - t**2))
        return y, log_det

    def inverse_and_log_det(self, y: jax.Array) -> tuple[jax.Array, jax.Array]:
        u = self._unit_dir()
        s_y = jnp.dot(u, y)

        s_x = s_y
        for _ in range(8):
            t = jnp.tanh(s_x + self.bias)
            f = s_x + self.alpha * t - s_y
            df = 1.0 + self.alpha * (1.0 - t**2)
            s_x = s_x - f / df
        t_x = jnp.tanh(s_x + self.bias)
        x = y - (s_y - s_x) * u
        log_det_fwd = jnp.log1p(self.alpha * (1.0 - t_x**2))
        return x, log_det_fwd


@dataclass(frozen=True)
class OrthogonalMix:
    """Rigid orthogonal rotation/reflection + optional shift: y = Q @ x + shift."""

    matrix: np.ndarray  # (D, D), orthogonal
    shift: np.ndarray | None = None

    def forward_and_log_det(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        q = jnp.asarray(self.matrix, dtype=jnp.float64)
        y = q @ x
        if self.shift is not None:
            y = y + jnp.asarray(self.shift, dtype=jnp.float64)
        return y, jnp.zeros((), dtype=jnp.float64)

    def inverse_and_log_det(self, y: jax.Array) -> tuple[jax.Array, jax.Array]:
        q = jnp.asarray(self.matrix, dtype=jnp.float64)
        yr = y if self.shift is None else (y - jnp.asarray(self.shift, dtype=jnp.float64))
        return q.T @ yr, jnp.zeros((), dtype=jnp.float64)


Warp = FunnelWarp | RosenbrockShear | SinhArcsinh | PlanarPinch | OrthogonalMix


@dataclass(frozen=True)
class PushforwardProgram:
    """Exact invertible pushforward generative model: X = T_K(...T_1(Z)), Z ~ MixBase."""

    base: MixBase
    warps: tuple[Warp, ...] = ()
    name: str = "fuzz_target"
    hidden_log_z: float = 0.0

    @property
    def dim(self) -> int:
        return self.base.dim

    def forward_and_log_det(self, z: jax.Array) -> tuple[jax.Array, jax.Array]:
        x = z
        total_ld = jnp.zeros((), dtype=jnp.float64)
        for w in self.warps:
            x, ld = w.forward_and_log_det(x)
            total_ld = total_ld + ld
        return x, total_ld

    def forward(self, z: jax.Array) -> jax.Array:
        x, _ = self.forward_and_log_det(z)
        return x

    def inverse_and_log_det_fwd(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        z = x
        total_ld_fwd = jnp.zeros((), dtype=jnp.float64)
        for w in reversed(self.warps):
            z, ld_fwd = w.inverse_and_log_det(z)
            total_ld_fwd = total_ld_fwd + ld_fwd
        return z, total_ld_fwd

    def inverse(self, x: jax.Array) -> jax.Array:
        z, _ = self.inverse_and_log_det_fwd(x)
        return z

    def log_prob(self, x: jax.Array) -> jax.Array:
        z, ld_fwd = self.inverse_and_log_det_fwd(x)
        return self.base.log_prob(z) - ld_fwd + self.hidden_log_z

    def sample_exact(self, key: jax.Array, n: int) -> jax.Array:
        z = self.base.sample_exact(key, n)
        return jax.vmap(self.forward)(z)

    def with_random_isometry(self, key: jax.Array) -> PushforwardProgram:
        rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
        a = rng.standard_normal((self.dim, self.dim))
        q, r = np.linalg.qr(a)
        signs = np.sign(np.diag(r))
        signs[signs == 0] = 1.0
        q = q * signs[None, :]
        shift = rng.standard_normal(self.dim) * 1.5
        hidden_c = float(rng.uniform(-15.0, 15.0))
        return replace(
            self,
            warps=self.warps + (OrthogonalMix(matrix=q, shift=shift),),
            hidden_log_z=hidden_c,
        )

    def to_target(self, split: str = "fuzz") -> Target:
        return Target(name=self.name, dim=self.dim, split=split, log_prob=self.log_prob)

    def signature(self) -> str:
        w_names = "+".join(type(w).__name__ for w in self.warps) or "Identity"
        return f"d{self.dim}:{self.base.kind}(K={self.base.n_components}):{w_names}"


def _resample_draws(draws: np.ndarray, log_w: np.ndarray, n_out: int, seed: int) -> np.ndarray:
    lw = np.asarray(log_w, dtype=np.float64)
    if np.allclose(lw, lw[0], atol=1e-12):
        if len(draws) <= n_out:
            return draws
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(draws), size=n_out, replace=False)
        return draws[idx]
    lw = lw - logsumexp(lw)
    w = np.exp(lw)
    w /= np.sum(w)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(draws), size=n_out, replace=True, p=w)
    return draws[idx]


def evaluate_against_exact(
    program: PushforwardProgram,
    draws: np.ndarray,
    log_w: np.ndarray,
    seed: int = 0,
) -> dict[str, float]:
    """Compute NED, NQE, exact latent Mode-Weight TVD, and combined e_true."""
    draws_arr = np.asarray(draws, dtype=np.float64)
    lw_arr = np.asarray(log_w, dtype=np.float64)
    check_no_nans(draws_arr, name="eval_draws")
    check_no_nans(lw_arr, name="eval_log_w")

    n_ref = 1000
    draws_eval = _resample_draws(draws_arr, lw_arr, n_out=n_ref, seed=seed + 13)
    exact_samples = np.asarray(
        program.sample_exact(jax.random.PRNGKey(seed + 777), n_ref), dtype=np.float64
    )

    centered = exact_samples - np.mean(exact_samples, axis=0, keepdims=True)
    rms_scale = float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))) + 1e-8
    ed = energy_distance(draws_eval, exact_samples, max_samples=500, seed=seed)
    ned = float(ed / rms_scale)

    rng = np.random.default_rng(seed + 31)
    dirs = rng.standard_normal((program.dim, 32))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12
    px = draws_eval @ dirs
    py = exact_samples @ dirs
    qs = np.linspace(0.05, 0.95, 19)
    qx = np.quantile(px, qs, axis=0)
    qy = np.quantile(py, qs, axis=0)
    std_y = np.std(py, axis=0) + 1e-8
    nqe = float(np.mean(np.sqrt(np.mean(((qx - qy) / std_y[None, :]) ** 2, axis=0))))

    if program.base.n_components == 1:
        tvd = 0.0
    else:
        z_hat = jax.vmap(program.inverse)(jnp.asarray(draws_arr, dtype=jnp.float64))
        resp = np.asarray(jax.vmap(program.base.responsibilities)(z_hat), dtype=np.float64)
        lw_norm = lw_arr - logsumexp(lw_arr)
        w = np.exp(lw_norm)
        w /= np.sum(w)
        w_hat = np.sum(w[:, None] * resp, axis=0)
        tvd = 0.5 * float(np.sum(np.abs(w_hat - program.base.weights)))

    e_true = float(max(ned, nqe, tvd))
    return {"ned": ned, "nqe": nqe, "tvd": tvd, "e_true": e_true}


def _check_grammar_bounds(program: PushforwardProgram) -> tuple[bool, str]:
    """Fast pure-Python/NumPy check of Tier-A grammar bounds."""
    base = program.base
    dim = program.dim
    if not (2 <= dim <= 10):
        return False, f"dim={dim} out of [2, 10]"
    if not (1 <= base.n_components <= 5):
        return False, f"n_components={base.n_components} out of [1, 5]"
    if len(program.warps) > 6:
        return False, f"n_warps={len(program.warps)} > 6"
    if base.kind not in ("normal", "student_t"):
        return False, f"invalid base kind {base.kind}"
    if base.kind == "student_t" and base.df < 2.5:
        return False, f"student_t df={base.df} < 2.5"
    if np.any(base.weights < 0.05) or not np.isclose(np.sum(base.weights), 1.0, atol=1e-4):
        return False, "invalid mixture weights"
    if np.any(base.scales < 0.1) or np.any(base.scales > 5.0):
        return False, "scales out of [0.1, 5.0]"
    if np.any(np.abs(base.means) > 6.0):
        return False, "means out of [-6.0, 6.0]"

    for w in program.warps:
        if isinstance(w, FunnelWarp) and abs(w.alpha) > 1.5:
            return False, f"FunnelWarp alpha={w.alpha} out of [-1.5, 1.5]"
        if isinstance(w, RosenbrockShear) and abs(w.alpha) > 0.8:
            return False, f"RosenbrockShear alpha={w.alpha} out of [-0.8, 0.8]"
        if isinstance(w, SinhArcsinh):
            if np.any(np.abs(w.skew) > 1.8) or np.any(w.tail < 0.4) or np.any(w.tail > 2.2):
                return False, "SinhArcsinh params out of bounds"
        if isinstance(w, PlanarPinch) and abs(w.alpha) > 0.85:
            return False, f"PlanarPinch alpha={w.alpha} out of [-0.85, 0.85]"
        if isinstance(w, OrthogonalMix):
            q = np.asarray(w.matrix, dtype=np.float64)
            if q.shape != (dim, dim) or np.max(np.abs(q.T @ q - np.eye(dim))) > 1e-4:
                return False, "OrthogonalMix matrix not orthogonal"
    return True, "ok"


def check_red_hygiene(
    program: PushforwardProgram, key: jax.Array
) -> tuple[bool, str, dict[str, float]]:
    """Verify grammar bounds, exact bijection + jacfwd Jacobian, finite logp/grad, grad cap, and non-degenerate cov."""
    ok_bounds, reason_bounds = _check_grammar_bounds(program)
    if not ok_bounds:
        return False, reason_bounds, {}
    base = program.base

    k_rt, k_samp = jax.random.split(key)
    z_test = base.sample_exact(k_rt, 4)
    x_test, ld_fwd = jax.vmap(program.forward_and_log_det)(z_test)
    z_rec = jax.vmap(program.inverse)(x_test)
    rt_err = float(jnp.max(jnp.abs(z_rec - z_test)))
    if not np.isfinite(rt_err) or rt_err > 1e-4:
        return False, f"bijection round-trip error {rt_err:.2e}", {}

    def _slogdet_fwd(z: jax.Array) -> jax.Array:
        jac = jax.jacfwd(program.forward)(z)
        _, ld = jnp.linalg.slogdet(jac)
        return ld

    ld_jac = jax.vmap(_slogdet_fwd)(z_test)
    jac_err = float(jnp.max(jnp.abs(ld_jac - ld_fwd)))
    if not np.isfinite(jac_err) or jac_err > 1e-4:
        return False, f"jacfwd Jacobian mismatch {jac_err:.2e}", {}

    xs = program.sample_exact(k_samp, 64)
    lps, grads = jax.vmap(jax.value_and_grad(program.log_prob))(xs)
    lps_np = np.asarray(lps, dtype=np.float64)
    grads_np = np.asarray(grads, dtype=np.float64)
    if not (np.all(np.isfinite(lps_np)) and np.all(np.isfinite(grads_np))):
        return False, "non-finite log_prob or grad on exact samples", {}

    grad_norms = np.linalg.norm(grads_np, axis=-1)
    p99_grad = float(np.percentile(grad_norms, 99))
    if p99_grad > MAX_GRAD_NORM_P99:
        return False, f"p99 grad norm {p99_grad:.1f} > {MAX_GRAD_NORM_P99}", {}

    cov = np.cov(np.asarray(xs, dtype=np.float64), rowvar=False)
    eigs = np.linalg.eigvalsh(cov)
    min_eig, max_eig = float(np.min(eigs)), float(np.max(eigs))
    if not (np.isfinite(min_eig) and np.isfinite(max_eig)):
        return False, "non-finite covariance eigenvalues", {}
    if min_eig < MIN_COV_EIG or max_eig > MAX_COV_EIG:
        return False, f"degenerate covariance eigs [{min_eig:.2e}, {max_eig:.2e}]", {}

    return (
        True,
        "ok",
        {
            "rt_err": rt_err,
            "jac_err": jac_err,
            "p99_grad": p99_grad,
            "min_eig": min_eig,
            "max_eig": max_eig,
        },
    )


def oracle_solvability_gate(
    program: PushforwardProgram, key: jax.Array
) -> tuple[bool, str, float]:
    """Prove at least one frozen #102 BayesSort primitive solves the fuzzed model cleanly."""
    prims = _get_bayessort_primitives()
    target = program.to_target(split="oracle_check")
    k1, k2, k3 = jax.random.split(key, 3)

    metered = MeteredTarget(target)
    scout = prims.prim_scout_lbfgs(metered, k1, n_starts=16, max_steps=60)

    best_e = float("inf")
    # 1. Fast Pathfinder-IS check
    try:
        res_pf = prims.prim_pathfinder_is(
            metered, k2, mode=scout["modes"][0], inv_hess_diag=scout["inv_hess_diag"]
        )
        ev_pf = evaluate_against_exact(program, res_pf["draws"], res_pf["log_w"], seed=11)
        best_e = min(best_e, ev_pf["e_true"])
        if ev_pf["e_true"] <= SOLVABLE_E_TRUE_MAX:
            return True, "prim_pathfinder_is", float(ev_pf["e_true"])
    except Exception:
        pass

    # 2. Escalate to global SMC or preconditioned HMC
    try:
        if scout["n_basins"] > 1 or program.base.n_components > 1:
            res_s3 = prims.prim_global_smc(metered, k3, init_modes=scout["modes"])
            solver_name = "prim_global_smc"
        else:
            res_s3 = prims.prim_geom_hmc(
                metered,
                k3,
                init_pos=scout["modes"][0],
                inv_hess_diag=scout["inv_hess_diag"],
            )
            solver_name = "prim_geom_hmc"
        ev_s3 = evaluate_against_exact(program, res_s3["draws"], res_s3["log_w"], seed=17)
        best_e = min(best_e, ev_s3["e_true"])
        if ev_s3["e_true"] <= SOLVABLE_E_TRUE_MAX:
            return True, solver_name, float(ev_s3["e_true"])
    except Exception:
        pass

    return False, "unsolvable", float(best_e)


def _shrink_warp_toward_identity(w: Warp, factor: float) -> Warp:
    if isinstance(w, FunnelWarp):
        return replace(w, alpha=float(w.alpha * factor))
    if isinstance(w, RosenbrockShear):
        return replace(w, alpha=float(w.alpha * factor))
    if isinstance(w, SinhArcsinh):
        return replace(
            w,
            skew=np.asarray(w.skew, dtype=np.float64) * factor,
            tail=1.0 + (np.asarray(w.tail, dtype=np.float64) - 1.0) * factor,
        )
    if isinstance(w, PlanarPinch):
        return replace(w, alpha=float(w.alpha * factor))
    return w


def delta_shrink(
    program: PushforwardProgram,
    accept_fn: Callable[[PushforwardProgram], bool],
    key: jax.Array,
) -> PushforwardProgram:
    """Prune redundant warps and shrink warp intensities toward identity while preserving failure."""
    cur = program
    # 1. Greedy backward warp pruning
    i = len(cur.warps) - 1
    while i >= 0 and len(cur.warps) > 1:
        cand_warps = cur.warps[:i] + cur.warps[i + 1 :]
        cand = replace(cur, warps=cand_warps)
        ok_b, _ = _check_grammar_bounds(cand)
        if ok_b and accept_fn(cand):
            cur = cand
        i -= 1

    # 2. Halve warp intensities toward identity
    for factor in (0.5, 0.75):
        shrunk_warps = tuple(_shrink_warp_toward_identity(w, factor) for w in cur.warps)
        cand = replace(cur, warps=shrunk_warps)
        ok_b, _ = _check_grammar_bounds(cand)
        if ok_b and accept_fn(cand):
            cur = cand
            break

    ok_hyg, _, _ = check_red_hygiene(cur, key)
    return cur if ok_hyg else program
