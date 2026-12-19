"""Check every JAX port in ``pdb_targets`` against the compiled Stan model.

    uv run --with bridgestan==2.9.0 python projects/162_wbpce/pdb_check.py <dir with <model>_model.so>

For 32 random unconstrained points per model: JAX log density minus BridgeStan
``log_density(propto=False, jacobian=True)`` must be constant (it differs only by the
normalising constants that Stan's ``~`` drops), gradients must agree, and ``constrain``
must reproduce BridgeStan's ``param_constrain`` for every reference name.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import bridgestan as bs
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdb_targets import ALL_PDB  # noqa: E402


def _norm(n):
    return re.sub(r"[\[\],]+", ".", n).strip(".")


def check(name, so_dir, n=32, seed=0):
    t = ALL_PDB[name]()
    model = bs.StanModel(str(Path(so_dir) / f"{t.stan_file.stem}_model.so"), json.dumps(t.data))
    assert model.param_unc_num() == t.dim, (model.param_unc_num(), t.dim)
    rng = np.random.default_rng(seed)
    U = t.theta_init + 0.5 * rng.normal(size=(n, t.dim))
    vg = jax.jit(jax.value_and_grad(t.log_prob))
    con = jax.jit(t.constrain)
    names = [_norm(s) for s in model.param_names(include_tp=True)]
    want = [names.index(_norm(r)) for r in t.ref.names]
    dlp, gerr, cerr = [], 0.0, 0.0
    for u in U:
        lp_s, g_s = model.log_density_gradient(u, propto=False, jacobian=True)
        lp_j, g_j = vg(jnp.asarray(u))
        dlp.append(float(lp_j) - lp_s)
        gerr = max(gerr, float(np.max(np.abs(np.asarray(g_j) - g_s)) / (1 + np.max(np.abs(g_s)))))
        c_s = model.param_constrain(u, include_tp=True)[want]
        cerr = max(cerr, float(np.max(np.abs(np.asarray(con(jnp.asarray(u))) - c_s) / (1 + np.abs(c_s)))))
    dlp = np.asarray(dlp)
    spread = float(dlp.max() - dlp.min())
    ok = spread < 1e-8 * (1 + abs(dlp.mean())) + 1e-8 and gerr < 1e-8 and cerr < 1e-10
    print(f"{name:22s} d={t.dim:4d}  lp offset {dlp.mean():+.6f} spread {spread:.1e}  grad err {gerr:.1e}  "
          f"constrain err {cerr:.1e}  {'OK' if ok else 'MISMATCH'}", flush=True)
    return ok


if __name__ == "__main__":
    so_dir = sys.argv[1]
    which = sys.argv[2:] or list(ALL_PDB)
    results = {m: check(m, so_dir) for m in which}
    sys.exit(0 if all(results.values()) else 1)
