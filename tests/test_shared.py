"""Verification tests for shared infrastructure and pre-computed cache."""

from __future__ import annotations

import json
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from shared import get_cache_dir
from shared.gates import (
    BudgetExceededError,
    CountedTarget,
    ExecToken,
    GateResult,
    MeteredTarget,
    PhaseViolationError,
    TimeoutError,
    check_no_nans,
    check_normalized_weights,
    check_unbiased_z,
    gate_asymptotic_exact,
    gate_certified_containment,
    gate_finite_unbiased,
    gate_frequentist_coverage,
    gate_projection_generalization,
    gate_t0_finite_unbiased,
    gate_t1_certified_bounds,
    gate_t2_bayessort_portfolio,
    gate_t2_density_and_logz,
    gate_t2_exact_start_invariance,
    gate_t2_structural_bijection,
    gate_t3_tunable_stability,
    gate_t4_projection_generalization,
    gate_t5_frequentist_coverage,
    gate_tunable_stability,
    run_with_timeout,
)
from shared.metrics import (
    energy_distance,
    is_ess,
    min_ess,
    mmd_rbf,
    mode_weight_tvd,
    pareto_khat,
    sliced_wasserstein_distance,
)
from shared.targets import TARGETS, get_target, list_targets


def test_x64_enabled():
    assert jax.config.jax_enable_x64 is True
    arr = jnp.array([1.0])
    assert arr.dtype == jnp.float64


def test_cache_dir_resolves():
    cdir = get_cache_dir()
    assert cdir.name == "cache"
    assert cdir.parent.name == "shared"
    assert cdir.exists()


def test_targets_registered_and_differentiable():
    held_in = list_targets("held_in")
    held_out = list_targets("held_out")
    assert len(held_in) == 7
    assert len(held_out) == 5

    key = jax.random.PRNGKey(0)
    for name, target in TARGETS.items():
        theta = jnp.zeros(target.dim, dtype=jnp.float64)
        lp, grad = jax.value_and_grad(target.log_prob)(theta)
        assert jnp.isfinite(lp), f"{name} log_prob not finite at 0"
        assert grad.shape == (target.dim,)
        assert jnp.all(jnp.isfinite(grad)), f"{name} grad not finite at 0"
        if target.exact_sample is not None:
            s = target.exact_sample(key, 32)
            assert s.shape == (32, target.dim)
            assert jnp.all(jnp.isfinite(s))


def test_metrics_properties():
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=(500, 5))
    y = rng.normal(0.0, 1.0, size=(500, 5))
    z = rng.normal(3.0, 1.0, size=(500, 5))

    assert sliced_wasserstein_distance(x, y) < sliced_wasserstein_distance(x, z)
    assert energy_distance(x, y) < energy_distance(x, z)
    assert mmd_rbf(x, y) < mmd_rbf(x, z)

    chains = rng.normal(0.0, 1.0, size=(4, 500, 3))
    ess = min_ess(chains)
    assert ess > 1000.0

    # Pareto k-hat: uniform weights -> ~0; heavy-tailed Pareto(alpha=1.5) -> k ~ 0.67
    lw_unif = np.zeros(1000)
    assert pareto_khat(lw_unif) <= 0.1
    assert np.isclose(is_ess(lw_unif), 1000.0)

    pareto_samples = rng.pareto(a=1.2, size=2000) + 1.0
    lw_heavy = np.log(pareto_samples)
    k = pareto_khat(lw_heavy)
    assert 0.4 < k < 1.2

    centers = np.array([[0.0, 0.0], [5.0, 5.0]])
    tw = np.array([0.3, 0.7])
    samples = np.vstack([np.zeros((30, 2)), np.full((70, 2), 5.0)])
    assert np.isclose(mode_weight_tvd(samples, centers, tw), 0.0)


def test_gates_counted_target_eager_and_jit():
    t = get_target("neals_funnel_10d")
    ct = CountedTarget(t, max_evals=5)
    theta = jnp.zeros(t.dim)

    _ = ct.log_prob(theta)
    assert ct.eval_count == 1

    @jax.jit
    def jitted_step(x):
        v, g = ct.value_and_grad(x)
        return v + jnp.sum(g)

    _ = jitted_step(theta)
    _ = jitted_step(theta + 0.1)
    assert ct.grad_count == 2
    assert ct.total_calls == 3

    _ = ct.log_prob(theta)
    _ = ct.log_prob(theta)
    assert ct.total_calls == 5

    with pytest.raises(BudgetExceededError):
        ct.log_prob(theta)

    # Verify vmap and nested vmap count every mapped evaluation accurately
    ct_vmap = CountedTarget(t, max_evals=25)
    batch = jnp.zeros((4, t.dim))
    vals = jax.jit(jax.vmap(ct_vmap.log_prob))(batch)
    assert vals.shape == (4,)
    assert ct_vmap.eval_count == 4
    grads = jax.jit(jax.vmap(ct_vmap.grad_log_prob))(batch)
    assert grads.shape == (4, t.dim)
    assert ct_vmap.grad_count == 4
    assert ct_vmap.total_calls == 8

    nested = jnp.zeros((2, 3, t.dim))
    nvals = jax.jit(jax.vmap(jax.vmap(ct_vmap.log_prob)))(nested)
    assert nvals.shape == (2, 3)
    assert ct_vmap.eval_count == 10
    ngrads = jax.jit(jax.vmap(jax.vmap(ct_vmap.grad_log_prob)))(nested)
    assert ngrads.shape == (2, 3, t.dim)
    assert ct_vmap.grad_count == 10
    assert ct_vmap.total_calls == 20

    # Empty mapped axes (single and nested) must return empty outputs and charge 0 calls
    for empty_shape in ((2, 0, t.dim), (0, 2, t.dim)):
        empty_nested = jnp.zeros(empty_shape)
        ev = jax.jit(jax.vmap(jax.vmap(ct_vmap.log_prob)))(empty_nested)
        eg = jax.jit(jax.vmap(jax.vmap(ct_vmap.grad_log_prob)))(empty_nested)
        assert ev.shape == empty_shape[:2]
        assert eg.shape == empty_shape
    assert ct_vmap.eval_count == 10
    assert ct_vmap.grad_count == 10
    assert ct_vmap.total_calls == 20


def test_gates_timeout_and_validators():
    def fast():
        return 42

    assert run_with_timeout(fast, 1.0) == 42

    def slow():
        import time
        time.sleep(2.0)

    with pytest.raises(TimeoutError):
        run_with_timeout(slow, 0.1)

    check_no_nans(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        check_no_nans(np.array([1.0, np.nan]))

    check_normalized_weights(np.array([0.25, 0.75]))
    with pytest.raises(ValueError):
        check_normalized_weights(np.array([0.25, 0.25]))

    passed, z_score = check_unbiased_z([0.01, -0.02, 0.005, -0.01], true_log_z=0.0)
    assert passed and z_score < 3.0


def test_cache_artifacts_present_and_valid():
    cdir = get_cache_dir()

    # Targets
    for name, target in TARGETS.items():
        path = cdir / "targets" / f"{name}.npz"
        assert path.exists(), f"Missing target cache {path}"
        data = np.load(path)
        assert data["samples"].shape[1] == target.dim
        assert np.all(np.isfinite(data["samples"]))

    # p14_fusion
    p14_manifest = json.loads((cdir / "p14_fusion" / "manifest.json").read_text())
    assert len(p14_manifest) == 6
    for entry in p14_manifest:
        d = np.load(cdir / "p14_fusion" / entry["file"])
        assert d["shard_samples"].shape[0] == entry["K"]
        assert d["full_samples"].shape[1] == entry["dim"]

    # p19_distill
    p19_manifest = json.loads((cdir / "p19_distill" / "manifest.json").read_text())
    assert len(p19_manifest) == 20
    for entry in p19_manifest:
        d = np.load(cdir / "p19_distill" / entry["file"])
        assert d["samples"].shape == (20_000, entry["dim"])

    # p23_repair
    p23_manifest = json.loads((cdir / "p23_repair" / "manifest.json").read_text())
    assert len(p23_manifest) == 30
    for entry in p23_manifest:
        assert entry["baseline_khat"] > 0.9

    # p50_auditor
    p50_manifest = json.loads((cdir / "p50_auditor" / "manifest.json").read_text())
    assert len(p50_manifest) == 100
    labels = [e["label"] for e in p50_manifest]
    assert sum(labels) == 50

    dup_rates = {0: [], 1: []}
    for entry in p50_manifest:
        samples = np.load(cdir / "p50_auditor" / entry["file"])["samples"]
        flat = samples.reshape(-1, samples.shape[-1])
        dup_frac = 1.0 - len(np.unique(flat, axis=0)) / len(flat)
        dup_rates[entry["label"]].append(dup_frac)
    assert abs(np.mean(dup_rates[0]) - np.mean(dup_rates[1])) < 0.01


def test_tier_gate_helpers():
    # T0: finite unbiased
    assert gate_finite_unbiased([1.01, 0.99, 1.02, 0.98], true_val=1.0)
    assert not gate_finite_unbiased([5.0, 5.1, 4.9, 5.05], true_val=1.0)
    assert not gate_finite_unbiased([1.0, np.nan], true_val=1.0)

    # T1: certified containment
    assert gate_certified_containment([(-1.0, 1.0), (2.0, 4.0)], [0.0, 3.0])
    assert not gate_certified_containment([(-1.0, 1.0), (2.0, 4.0)], [0.0, 4.5])
    assert not gate_certified_containment([(2.0, 1.0)], [1.5])

    # T2: asymptotic exact
    assert gate_asymptotic_exact(0.25, 0.15)
    assert not gate_asymptotic_exact(2.5, 0.15)
    assert not gate_asymptotic_exact(0.25, np.nan)

    # T3: tunable stability
    assert gate_tunable_stability(np.array([[0.1, -0.2], [3.0, 4.0]]))
    assert not gate_tunable_stability(np.array([[0.1, 1e7]]))
    assert not gate_tunable_stability(np.array([[np.inf, 0.0]]))

    # T4: projection generalization
    assert gate_projection_generalization(-0.5, -1.2)
    assert not gate_projection_generalization(-0.5, -2e6)
    assert not gate_projection_generalization(np.nan, -1.0)

    # T5: frequentist coverage
    assert gate_frequentist_coverage([0.88, 0.92, 0.95])
    assert not gate_frequentist_coverage([0.70, 0.92])
    assert not gate_frequentist_coverage([0.99, 0.90])


def test_metered_target_jit_vmap_scan_and_no_leakage():
    t = get_target("neals_funnel_10d")
    mt = MeteredTarget(t, max_evals=30)
    assert mt.dim == t.dim
    assert not hasattr(mt, "target")
    assert not hasattr(mt, "name")

    theta = jnp.zeros(t.dim)
    _ = mt.log_prob(theta)
    assert mt.eval_count == 1

    # vmap under jit
    batch = jnp.zeros((4, t.dim))
    vals = jax.jit(jax.vmap(mt.log_prob))(batch)
    assert vals.shape == (4,)
    assert mt.eval_count == 5

    # lax.scan under jit
    def scan_body(carry, x):
        v, g = mt.value_and_grad(x)
        return carry + v + jnp.sum(g), None

    _, _ = jax.jit(lambda xs: jax.lax.scan(scan_body, 0.0, xs))(jnp.zeros((3, t.dim)))
    assert mt.grad_count == 3
    assert mt.total_calls == 8

    # vmap(grad_log_prob)
    grads = jax.jit(jax.vmap(mt.grad_log_prob))(batch)
    assert grads.shape == (4, t.dim)
    assert mt.grad_count == 7
    assert mt.total_calls == 12

    # Nested vmap under jit
    nested = jnp.zeros((2, 3, t.dim))
    nvals = jax.jit(jax.vmap(jax.vmap(mt.log_prob)))(nested)
    assert nvals.shape == (2, 3)
    assert mt.eval_count == 11
    ngrads = jax.jit(jax.vmap(jax.vmap(mt.grad_log_prob)))(nested)
    assert ngrads.shape == (2, 3, t.dim)
    assert mt.grad_count == 13
    assert mt.total_calls == 24

    # Empty mapped axes (single and nested) must return empty outputs and charge 0 calls
    for empty_shape in ((2, 0, t.dim), (0, 2, t.dim)):
        empty_nested = jnp.zeros(empty_shape)
        ev = jax.jit(jax.vmap(jax.vmap(mt.log_prob)))(empty_nested)
        eg = jax.jit(jax.vmap(jax.vmap(mt.grad_log_prob)))(empty_nested)
        assert ev.shape == empty_shape[:2]
        assert eg.shape == empty_shape
    assert mt.eval_count == 11
    assert mt.grad_count == 13
    assert mt.total_calls == 24

    mt.reset()
    assert mt.total_calls == 0

    mt_tight = MeteredTarget(t, max_evals=2)
    _ = mt_tight.log_prob(theta)
    _ = mt_tight.log_prob(theta)
    with pytest.raises(BudgetExceededError):
        _ = mt_tight.log_prob(theta)


def test_exec_token_single_use():
    tok = ExecToken("stage_1")
    assert not tok.consumed
    tok.consume()
    assert tok.consumed
    with pytest.raises(PhaseViolationError):
        tok.consume()

    tok2 = ExecToken("stage_2")
    assert tok2(lambda x: x + 1, 41) == 42
    with pytest.raises(PhaseViolationError):
        tok2(lambda x: x + 1, 41)


def test_pareto_khat_shift_invariance():
    rng = np.random.default_rng(12345)
    lw = rng.normal(loc=0.0, scale=1.5, size=200)
    k0 = pareto_khat(lw)
    assert k0 > 0.1
    assert np.isclose(pareto_khat(lw + 1e6), k0, atol=1e-9)
    assert np.isclose(pareto_khat(lw - 1e6), k0, atol=1e-9)
    assert pareto_khat(np.full(50, 1e6)) == 0.0


def test_hardened_tier_gates_smoke():
    r0 = gate_t0_finite_unbiased([1.01, 0.99, 1.02, 0.98], true_val=1.0)
    assert isinstance(r0, GateResult) and r0.passed and r0.tier == "T0"
    assert not gate_t0_finite_unbiased([5.0, 5.1, 4.9], true_val=1.0).passed

    r1 = gate_t1_certified_bounds([(-1.0, 1.0), (2.0, 4.0)], [0.0, 3.0])
    assert r1.passed and r1.tier == "T1"
    assert not gate_t1_certified_bounds([(-1.0, 1.0)], [2.0]).passed

    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 3))
    b = rng.normal(size=(200, 3))
    assert gate_t2_exact_start_invariance(a, b, max_swd=0.5, max_mean_diff=0.5).passed

    lw = np.zeros(200)
    r2_dl = gate_t2_density_and_logz(a, lw, b, log_z_hat=0.05, log_z_true=0.0)
    assert r2_dl.passed and r2_dl.tier == "T2"

    r2_bij = gate_t2_structural_bijection(a, a * 2.0 + 1.0, lambda z: (z - 1.0) / 2.0)
    assert r2_bij.passed

    r2_port = gate_t2_bayessort_portfolio(
        [{"name": "m1", "gate_pass": True, "swd": 0.2}, {"name": "m2", "gate_pass": True, "swd": 0.4, "tvd": 0.05}]
    )
    assert r2_port.passed
    assert not gate_t2_bayessort_portfolio(
        [{"name": "m1", "gate_pass": True, "swd": 0.2, "tvd": 0.25}]
    ).passed

    assert gate_t3_tunable_stability(a).passed
    assert gate_t4_projection_generalization(-1.0, -1.5, max_gap=1.0).passed
    assert gate_t5_frequentist_coverage([0.88, 0.92, 0.95]).passed


@pytest.mark.parametrize("bad_lz_err", [float("nan"), float("inf"), float("-inf")])
def test_gate_t2_bayessort_portfolio_rejects_nonfinite_log_z_err(bad_lz_err: float):
    res = gate_t2_bayessort_portfolio(
        [{"name": "m1", "gate_pass": True, "swd": 0.2, "log_z_err": bad_lz_err}]
    )
    assert not res.passed
    assert res.metrics["n_failed"] == 1
    assert "log_z_err=" in res.reason


def test_gate_t2_bayessort_portfolio_log_z_err_boundaries():
    # log_z_err=None passes when other criteria pass
    assert gate_t2_bayessort_portfolio(
        [{"name": "m_none", "gate_pass": True, "swd": 0.2, "log_z_err": None}]
    ).passed

    # Finite log_z_err <= max_log_z_err passes (including exact boundary)
    assert gate_t2_bayessort_portfolio(
        [{"name": "m_ok", "gate_pass": True, "swd": 0.2, "log_z_err": 2.5}],
        max_log_z_err=2.5,
    ).passed
    assert gate_t2_bayessort_portfolio(
        [{"name": "m_small", "gate_pass": True, "swd": 0.2, "log_z_err": 0.1}],
        max_log_z_err=2.5,
    ).passed

    # Finite log_z_err > max_log_z_err fails and includes log_z_err in reason
    res_high = gate_t2_bayessort_portfolio(
        [{"name": "m_high", "gate_pass": True, "swd": 0.2, "log_z_err": 2.51}],
        max_log_z_err=2.5,
    )
    assert not res_high.passed
    assert res_high.metrics["n_failed"] == 1
    assert "log_z_err=2.510" in res_high.reason
