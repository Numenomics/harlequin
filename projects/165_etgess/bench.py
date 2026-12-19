"""ET-GESS benchmark against blackjax NUTS (window adaptation, 4 chains x 1000 + 1000).

    uv run python bench.py [case ...]      # writes results/bench.jsonl

Accuracy is measured against exact samples where the target has them, otherwise against
a long independent NUTS reference (8 chains x 3000 after 1500 warm-up).
* q_err: max over coordinates of the mean |quantile error| at 5/25/50/75/95 %, in units of
  the reference IQR.
* z_err: max |mean - ref mean| / ref sd. sd_err: max |sd / ref sd - 1|. On structured
  models both are taken over the global parameters.
Cost: ET-GESS counts forward evaluations of log p (structured engines: full-model forward
passes); NUTS counts gradient evaluations, each costing about 2-4 forward passes.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import shared  # noqa: E402,F401
from shared.metrics import mode_weight_tvd  # noqa: E402
from shared.targets import get_target  # noqa: E402

import models as M  # noqa: E402
import transport as T  # noqa: E402
from etgess import ETGESSConfig, run_etgess  # noqa: E402
from fibers import FiberConfig, run_fiber  # noqa: E402
from hoist import HoistConfig, run_hoist  # noqa: E402
from nuts_ref import run_nuts  # noqa: E402
from scan import ScanConfig, run_scan  # noqa: E402

OUT = HERE / "results" / "bench.jsonl"
QS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])


def metrics(S, R, cols=None):
    S, R = np.asarray(S), np.asarray(R)
    if cols is not None:
        S, R = S[:, cols], R[:, cols]
    qs, qr = np.quantile(S, QS, 0), np.quantile(R, QS, 0)
    iqr = qr[3] - qr[1]
    q_err = float(np.max(np.mean(np.abs(qs - qr), 0) / iqr))
    z_err = float(np.max(np.abs(S.mean(0) - R.mean(0)) / R.std(0)))
    sd_err = float(np.max(np.abs(S.std(0) / R.std(0) - 1)))
    return dict(q_err=round(q_err, 4), z_err=round(z_err, 4), sd_err=round(sd_err, 4))


def emit(rec):
    print(json.dumps(rec), flush=True)
    with OUT.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def nuts_pair(flat, d, x0, seed, ref_needed=True):
    xs, ng, wall = run_nuts(flat, x0, jax.random.PRNGKey(seed))
    comp = dict(x=xs.reshape(-1, d), grads=ng, wall=wall, n_div=None)
    ref = None
    if ref_needed:
        xr, _, _ = run_nuts(flat, x0, jax.random.PRNGKey(seed + 1000), n_warm=1500, n_samp=3000, n_chains=8)
        ref = xr.reshape(-1, d)
    return comp, ref


def case_generic(name, seed=0):
    t = get_target(name)
    d = t.dim
    ref = np.asarray(t.exact_sample(jax.random.PRNGKey(99), 40000))
    cfg = ETGESSConfig(K=256, transport=T.TransportConfig(c_max=4))
    r = run_etgess(t.log_prob, d, jax.random.PRNGKey(seed), cfg)
    rec = dict(case=name, engine="etgess", seed=seed, evals=r.n_evals, wall=round(r.wall, 1), log_z=round(r.log_z, 4),
               log_z_pilot=round(r.info["log_z_pilot"], 4), rungs=len(r.betas), C=max(r.info["pilot"]["C"]), **metrics(r.x, ref))
    if t.mode_centers is not None:
        rec["mode_tvd"] = round(mode_weight_tvd(r.x, t.mode_centers, t.true_weights), 4)
    emit(rec)
    comp, _ = nuts_pair(t.log_prob, d, jnp.zeros(d), seed, ref_needed=False)
    rec = dict(case=name, engine="nuts", seed=seed, grads=comp["grads"], wall=round(comp["wall"], 1), **metrics(comp["x"], ref))
    if t.mode_centers is not None:
        rec["mode_tvd"] = round(mode_weight_tvd(comp["x"], t.mode_centers, t.true_weights), 4)
    emit(rec)


def case_fiber(which, seed=0):
    if which == "eight_schools_fiber":
        fm, flat, d = M.eight_schools()
        x0 = jnp.zeros(d)

        def to_glob(X):
            return X[:, :2]
    else:
        N, db = (1000, 1) if which == "ri_logistic_1000" else (300, 3)
        fm, flat, d = M.ri_logistic(N=N, d_b=db)
        x0 = jnp.zeros(d)

        def to_glob(X):
            return X[:, :2]
    r = run_fiber(fm, jax.random.PRNGKey(seed), FiberConfig(n_polish=20))
    comp, ref = nuts_pair(flat, d, x0, seed)
    R = to_glob(ref)
    emit(dict(case=which, engine="etgess_fiber", seed=seed, forward=r.n_forward, wall=round(r.wall, 1), log_z=round(r.log_z, 4),
              khat=round(r.khat, 3), info={k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.info.items()},
              **metrics(r.phi, R)))
    emit(dict(case=which, engine="nuts", seed=seed, grads=comp["grads"], wall=round(comp["wall"], 1), **metrics(to_glob(comp["x"]), R)))


def case_sv(seed=0, T=500):
    cm, flat, d, truth = M.stoch_vol(T=T)
    r = run_scan(cm, jax.random.PRNGKey(seed), ScanConfig(n_iter=300, n_warm=75))
    S = r["phi_trace"].reshape(-1, 3)
    x0 = jnp.concatenate([jnp.asarray(cm.phi_init), jnp.zeros(T)])
    comp, ref = nuts_pair(flat, d, x0, seed)
    R = ref[:, :3]
    emit(dict(case=f"stoch_vol_{T}", engine="etgess_scan", seed=seed, forward=r["n_forward"], wall=round(r["wall"], 1),
              moved=round(r["moved"], 3), **metrics(S, R)))
    emit(dict(case=f"stoch_vol_{T}", engine="nuts", seed=seed, grads=comp["grads"], wall=round(comp["wall"], 1), **metrics(comp["x"][:, :3], R)))


def case_glm(kink, seed=0, d=25):
    lm, flat, d = M.logistic(d=d, kink=kink)
    r = run_hoist(lm, jax.random.PRNGKey(seed), HoistConfig())
    comp, ref = nuts_pair(flat, d, jnp.zeros(d), seed)
    name = f"logistic_{d}{'_laplace' if kink else ''}"
    emit(dict(case=name, engine="etgess_hoist", seed=seed, grad_equiv=round(r["grad_equiv"]), wall=round(r["wall"], 1),
              log_z=round(r["log_z"], 3), log_z_pilot=round(r["log_z_pilot"], 3), rungs=len(r["betas"]), **metrics(r["theta"], ref)))
    emit(dict(case=name, engine="nuts", seed=seed, grads=comp["grads"], wall=round(comp["wall"], 1), **metrics(comp["x"], ref)))


CASES = {
    "neals_funnel_10d": lambda s: case_generic("neals_funnel_10d", s),
    "rosenbrock_10d": lambda s: case_generic("rosenbrock_10d", s),
    "gmm_4mode_10d": lambda s: case_generic("gmm_4mode_10d", s),
    "student_t_10d": lambda s: case_generic("student_t_10d", s),
    "eight_schools_fiber": lambda s: case_fiber("eight_schools_fiber", s),
    "ri_logistic_1000": lambda s: case_fiber("ri_logistic_1000", s),
    "ri_slopes_300x3": lambda s: case_fiber("ri_slopes_300x3", s),
    "stoch_vol_500": lambda s: case_sv(s),
    "logistic_25": lambda s: case_glm(False, s),
    "logistic_25_laplace": lambda s: case_glm(True, s),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    for n in names:
        t0 = time.perf_counter()
        try:
            CASES[n](0)
        except Exception as e:  # keep the sweep going; record the failure
            emit(dict(case=n, engine="etgess", error=f"{type(e).__name__}: {e}"[:400]))
        print(f"# {n} took {time.perf_counter() - t0:.0f}s", flush=True)
