"""The method under study of project 11 (the research loop edits this file).

NUTS on a learned transport, with an exact independence step.  A port of the notebook program
`project_11_riemannian_metric` ("Metric discovery for Riemannian HMC", widened to the whole run plan) to the contract
of the harness here: the target is an opaque metered log density, every density evaluation is counted, and the run
must fit a small budget (the harness allows 50,000 evaluations per target and 15 s in total).

What happens in `run_transport_nuts`:

* warm-up: Stan's windowed adaptation (initial buffer, expanding windows, terminal buffer) for all chains in
  LOCKSTEP.  At the end of every window a triangular map is fitted to the draws of all chains (`transport.py`) and
  every chain moves into the space of that map, where the draws are close to unit Gaussians; the step-size search
  restarts there, as after a metric update in Stan.  The first fit, on a short initial buffer, finds the STRUCTURE
  (scale-dependent coordinates from the local geometry at designed probe points, chain coordinates from the draws);
  its coefficients only see draws made before any map existed, so every later window refits them on the draws made
  under the map, reusing the probe geometry (a property of the target, independent of the map) at no cost;
* the independence step: at the start of the terminal buffer a mixture of Gaussians is fitted to the mapped draws
  and rated twice: by the weight ratio pi / q at real proposal draws (the importance ESS fraction -- a proposal
  lighter than the target parks a chain on heavy states, whatever its mean acceptance), and during the terminal
  buffer, where every chain MEASURES the step -- evaluated and counted, never applied, so the warm-up is undisturbed;
* sampling: NUTS transitions and independence attempts, chosen from what the terminal buffer measured.  The score is
  an ESS per 1,000 gradient evaluations, so every elementary move is a kept draw: when the measured acceptance is
  high the independence step carries the chain and NUTS is the safety move that ends any stuck run; when it is low,
  NUTS alone runs.  Every piece is an exact kernel for the same density, so their composition is exact.

The map, the proposal, the step sizes and the metrics are frozen before the first kept draw.  A budget guard caps
the tree depth so that the evaluations left cannot be overspent (a depth-D transition takes fewer than 2^D steps).

`P11_VERBOSE=1` prints what the solver decided and what it spent.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

import transport as T
from nuts import HP as NUTS_HP
from nuts import NutsChain, warmup_group, window_schedule

VERBOSE = bool(os.environ.get("P11_VERBOSE"))

PLAN = {
    "chains": 4,
    "warmup": 140,           # warm-up iterations, at least for small dimensions (see init, first_window, term)
    "init": 12,              # the initial buffer: iterations under the identity before the first fit; min(init_max, dim)
    "init_max": 16,          # when it is larger (4 chains x 28 kept draws = 112 > 102 for the first dense layer)
    "first_window": 16,      # the first window after it, every following one twice as long
    "term": 30,              # the terminal buffer: step size only, and the independence step is measured here
    "eval_share": 0.75,      # of the evaluation budget: the rest is margin for the wall clock (about 55 us per
                             # metered evaluation on the CPU this was written on)
    "warm_cap": 0.50,        # of the budget: the most the warm-up, fits included, may spend
    "fit_cap": 0.16,         # of the budget: the most the transport fits may spend; a later window end then only
                             # updates the metric
    "warm_depth": 3,         # tree-depth cap during the warm-up only (adaptation needs short trajectories)
    "keep_from": 4,          # the initial buffer's first fourth is burn-in; the draws after it feed the first fit
    "prop_draws": 100,       # the most recent draws per chain that rate the independence proposal
    "nuts_floor": 0.12,      # the NUTS share of the sampling evaluations when the independence step is on
    "max_attempts": 64,      # independence attempts per NUTS transition, at most
    "weight_points": 200,    # real proposal draws at which the proposal's weight ratio pi/q is rated
    "max_draws": 200_000,    # per chain, whatever the budget says: memory grows with the draws
    "wall": 1.50,            # seconds per target: the harness allows 15 s over four targets; a slower or busier machine
                             # simply gets fewer draws (the score is per evaluation), never a failed gate
    "warm_until": 0.68,      # of the wall: after this the warm-up hands over whatever it has (exact, maybe unmapped)
    "dense": True,           # the dense layer from the draws' gradients (transport.dense_layer)
    "geom_budget": 800,      # the scale screen of the fitter: min(8, geom_budget // dim) draws, 2 * dim evaluations each
}
# The notebook's fitter probes cost density evaluations: fewer of them under a small budget.
T.TF.update({"max_probe_points": 100, "geom_probe_points": 8})
T.MH.update({"select": 400, "acc_points": 64})

LAST: dict = {}              # diagnostics of the last run (the harness only takes the chains)


class _Counted:
    """The target as the kernel and the fitter see it: one metered call per point, NumPy in, NumPy out."""

    def __init__(self, metered_target):
        self.mt = metered_target

    def __call__(self, x):
        lp, g = self.mt.value_and_grad(np.asarray(x, float))
        return float(lp), np.asarray(g, float)

    @property
    def used(self) -> int:
        return int(self.mt.grad_count)


class _Independence:
    """Independence Metropolis step with a frozen mixture of diagonal Gaussians in the sampling space.  The ratio
    [pi(z') q(z)] / [pi(z) q(z')] leaves pi invariant for ANY proposal q; the fitted component masses only raise the
    acceptance.  One density evaluation per attempt."""

    def __init__(self, prop, rng, f):
        self.prop, self.rng, self.f = prop, rng, f
        self.lq_cur = None                      # log q at the current state while it does not change
        self.att = self.acc = 0

    def _lq(self, z):
        p = self.prop
        r = ((z[None, :] - p["mean"]) * p["sd"]) ** 2 + p["log_var"]
        a = p["logw"] - 0.5 * r.sum(axis=1)
        m = float(a.max())
        return m + math.log(float(np.exp(a - m).sum()))

    def attempt(self, chain, apply: bool) -> int:
        """One attempt from `chain`'s state; moves the chain when `apply` and accepted.  Returns 1 when accepted."""
        p = self.prop
        u = self.rng.random()
        j = min(int(np.searchsorted(p["cumw"], u, side="right")), len(p["cumw"]) - 1)
        zp = p["mean"][j] + p["sd"][j] * self.rng.standard_normal(chain.d)
        lq_new = self._lq(zp)
        if self.lq_cur is None:                 # the state did not change since the last attempt
            self.lq_cur = self._lq(chain.q)
        lpn, gp = self.f(zp)
        self.att += 1
        la = (lpn + self.lq_cur) - (chain.lp + lq_new)
        if math.isnan(la) or not math.log(1.0 - self.rng.random()) < la:
            return 0
        self.acc += 1
        if apply:
            chain.q, chain.g, chain.lp = zp, gp, lpn
            self.lq_cur = None
        return 1


def _schedule(a: float, c: float, floor: float, amax: int) -> tuple[int, float]:
    """How many independence attempts follow every NUTS transition during sampling.  Each attempt costs one
    evaluation and is a kept draw; a NUTS transition costs `c` evaluations (the measured mean) and is one.  With
    acceptance a an attempt leaves the state as it was with probability r = 1 - a, so within a cycle of k attempts
    after a refreshing NUTS draw the lag-t correlation is r^t: the model below is the ESS per evaluation of that
    cycle (k = 0: NUTS alone).  The largest wins, except that NUTS keeps at least `floor` of the evaluations: a
    proposal lighter than the target somewhere can park a chain on one point, and a NUTS transition always moves it
    on.  Returns (k, the estimated ESS per evaluation)."""
    c = max(float(c), 2.0)
    if not (a == a) or a <= 0.0:                # no measurement, or nothing accepted: NUTS alone
        return 0, 1.0 / c
    r = min(max(1.0 - a, 0.0), 0.999999)

    def rate(k: int) -> float:
        L = k + 1                               # draws per cycle
        tau = 1.0 + 2.0 * sum((1.0 - t / L) * r ** t for t in range(1, L))
        return L / ((k + c) * tau)

    kmax = amax if floor <= 0.0 else min(amax, max(1, int((1.0 - floor) / floor * c)))
    best = max(range(0, kmax + 1), key=rate)
    return best, rate(best)


def _sample_group(kernels, inds, n_att: int, cap: int, left, stop=None, min_draws: int = 8) -> list:
    """Sampling for all chains in LOCKSTEP, one cycle per chain and turn, until the evaluations `left(c)` of a chain run
    out or `stop()` says so -- so a wall deadline cuts every chain alike.  A cycle is a NUTS transition, then (when the
    independence step is on) `n_att` independence attempts.  Every move is a kept draw (per chain, in its own space).
    Each chain takes at least `min_draws` draws (while budget remains) so a tight wall deadline never yields empty chains."""
    outs = [[] for _ in kernels]
    for k in kernels:
        k.s_nleap, k.s_acc, k.s_div, k.s_ntr = 0, 0.0, 0, 0
    active = list(range(len(kernels)))
    while active:
        past_min = all(len(outs[c]) >= min_draws for c in active)
        if past_min and stop is not None and stop():
            break
        over = stop is not None and stop()
        for c in list(active):
            k = kernels[c]
            room = left(c)
            if room <= 0.0:
                active.remove(c)
                continue
            k.max_depth = min(cap, max(1, int(math.floor(math.log2(max(room - 2.0, 1.0))))))
            if over:
                k.max_depth = min(k.max_depth, 3)
            k.nuts()
            k.s_nleap += k.t_nleap
            k.s_acc += k.t_acc
            k.s_div += k.t_div
            k.s_ntr += 1
            outs[c].append(k.q.copy())
            if n_att > 0:
                ind = inds[c]
                ind.lq_cur = None                    # the transition moved the chain
                for _ in range(n_att):
                    if left(c) < 1.0:
                        break
                    ind.attempt(k, apply=True)
                    outs[c].append(k.q.copy())
        for c in list(active):                       # a chain whose share ran out in the last round
            if left(c) < 1.0:
                active.remove(c)
    for k in kernels:
        k.max_depth = cap
    return [np.array(o) if o else np.empty((0, kernels[0].d)) for o in outs]


def _weight_quality(m, prop, row, n: int, seed) -> float:
    """The importance ESS fraction of the proposal's weights pi / q at `n` draws from the proposal itself, in the space
    of the map `m` (1: the proposal is the target).  The mean acceptance of an independence sampler hides what ruins
    it -- a few states far heavier than the proposal, where a chain stays for thousands of attempts -- while the ESS
    fraction is about the mean staying time: E_q[w^2] / E_q[w].  Costs n density evaluations."""
    rng = np.random.default_rng([seed, 11])
    w = np.exp(prop["logw"] - T.logaddexp_np(prop["logw"]))
    j = np.minimum(np.searchsorted(np.cumsum(w), rng.random(n)), len(w) - 1)
    Zq = prop["mean"][j] + prop["sd"][j] * rng.standard_normal((n, m.d))
    lw = np.asarray(m.mapped_batch(row, Zq)[0], float) - T._log_mix(Zq, prop["logw"], prop["mean"], prop["sd"] ** -2.0)
    lw = np.where(np.isnan(lw), -np.inf, lw)
    if not np.any(np.isfinite(lw)):
        return 0.0
    wq = np.exp(lw - lw.max())
    return float(wq.sum() ** 2 / ((wq * wq).sum() * n))


def run_transport_nuts(metered_target, dim, seed=0, n_chains=None, n_warmup=None, n_samples=None) -> np.ndarray:
    """Returns draws of shape (n_chains, k, dim) in the target space: as many as the evaluation budget allows after
    the warm-up (the score is ESS per 1,000 gradients, so every evaluation left should become a draw)."""
    t0 = time.perf_counter()
    row = _Counted(metered_target)
    max_evals = int(metered_target.max_evals or 0) or 10 ** 9
    eval_cap = PLAN["eval_share"] * max_evals
    n_chains = int(n_chains or PLAN["chains"])
    ib = max(PLAN["init"], min(PLAN["init_max"], dim))            # the initial buffer
    W = int(n_warmup or PLAN["warmup"] + 2 * (ib - int(PLAN["init"])))    # a larger initial buffer gets longer windows
    T.TF["geom_probe_points"] = max(3, min(8, PLAN["geom_budget"] // max(dim, 1)))
    density = T.RowDensity(row)
    state = np.random.default_rng(seed).normal(0.0, 0.5, size=(n_chains, dim))
    kernels = [NutsChain(row, state[c], np.random.default_rng([seed, 0, c])) for c in range(n_chains)]
    sched = window_schedule(W, ib, PLAN["term"], PLAN["first_window"])
    ends = np.flatnonzero(sched & 2)                              # iterations that end a window
    term_from = int(ends[-1]) + 1 if len(ends) else W             # the terminal buffer starts after this iteration
    keep_from = ib // int(PLAN["keep_from"])
    cur = {"m": T.Map(None)}                     # the map the chains live in (the identity until the first window end)
    hist = [[] for _ in range(n_chains)]         # every chain's kept draws, in the target space ...
    hgrad = [[] for _ in range(n_chains)]        # ... with their target-space gradients
    index = {id(k): c for c, k in enumerate(kernels)}
    st = {"ends": 0, "fit_from": 0, "fit_evals": 0, "maps": [], "cache": None, "layers": [], "exact_at": None,
          "tf": None,               # the previous fit
          "chain": set(),           # ... its coordinates with a predecessor model
          "affine": None,           # ... the mean and spread of its fit draws, per coordinate
          "dropped": set()}         # coordinates whose model did not earn its place (chain_earned)
    prop, pinfo, inds = None, {}, []

    def to_target(z):
        return cur["m"].forward(np.asarray(z, float)[None, :])[0]

    def keep(k, z, g):
        c = index[id(k)]
        z = np.asarray(z, float)
        hist[c].append(to_target(z))
        hgrad[c].append(cur["m"].grad_x(z, g))

    def at_window_end(window, chains):
        """A transport on the draws since the last fit (the first fit: on every kept draw); every chain moves into its
        space.  The structure comes from the first fit, but its coefficients see draws that were made before the map
        existed, so every later window refits on the draws made under the map -- as Stan's metric does.  False: no fit
        (over the fit cap), and `warmup_group` updates the metric as Stan would."""
        nonlocal prop, pinfo, inds
        st["ends"] += 1
        if st["ends"] > 1 and st["fit_evals"] > PLAN["fit_cap"] * max_evals:
            return False
        before = row.used
        f0 = st["fit_from"]
        X = np.stack([np.array(h[f0:]) for h in hist])                  # (chains, draws, dim)
        G = np.stack([np.array(h[f0:]) for h in hgrad])                 # their target-space gradients
        Xf, Gf = X.reshape(-1, dim), G.reshape(-1, dim)
        inner, linfo = (T.dense_layer(Xf, Gf) if PLAN["dense"] else (None, {}))
        if inner is not None and linfo.get("lam") == 0.0:
            # The raw target score is already linear to R^2 >= 0.995: the dense affine layer whitens it in 0 evals.
            tf, info = None, {"hetero_coords": 0, "fit_grad": 0, "cache": st["cache"]}
            st["tf"], st["chain"], st["fit_from"] = None, set(), len(hist[0])
            st["affine"] = (Xf.mean(axis=0), np.maximum(Xf.std(axis=0), 1e-300))
        else:
            if st["chain"]:                     # a refit: every predecessor model must earn its place on these draws
                st["dropped"] |= st["chain"] - T.chain_earned(st["tf"], Xf, *st["affine"])
            tf, info = T.fit_transform(X.reshape(-1, dim), spec=1, cand=density, seed=seed + 7919 * st["ends"],
                                       shape=X.shape[:2], cache=st["cache"],
                                       chain_cols=(sorted(set(range(1, dim)) - st["dropped"]) if st["dropped"] else None))
            st["tf"] = tf
            st["chain"] = set(int(i) for i in T.Map(tf).chain)
            st["affine"] = (Xf.mean(axis=0), np.maximum(Xf.std(axis=0), 1e-300))
            st["cache"], st["fit_from"] = info.get("cache"), len(hist[0])
            m_t = T.Map(tf)                                             # the transport alone ...
            inner, linfo = None, {}
            if PLAN["dense"]:
                Zw = m_t.inverse(Xf)
                inner, linfo = T.dense_layer(Zw, m_t.grad_z(Zw, Xf, Gf))    # ... and its dense layer, from the draws' gradients
        m, m_old = T.Map(tf, inner=inner), cur["m"]
        st["layers"].append(linfo)
        for c, k in enumerate(chains):
            x = m_old.forward(k.q[None, :])[0]                   # the chain's state: old z-space -> target space ...
            k.rebind(m.mapped(row), m.inverse(x[None, :])[0])    # ... -> the z-space of the new map
            xw = np.array([x for cc, x in window if cc == c])       # this chain's draws of the window, in the new space
            if len(xw) > 3:
                v = (len(xw) * np.var(m.inverse(xw), axis=0, ddof=1) + 5.0) / (len(xw) + 5.0)   # shrunk to the unit
                k.minv, k.msqrt = v, 1.0 / np.sqrt(v)              # variance the map promises
        cur["m"] = m
        st["fit_evals"] += row.used - before
        st["maps"].append({"hetero": int(info["hetero_coords"]), "chain": sorted(st["chain"]),
                           "layer": None if inner is None else (round(linfo["ell"], 5), round(linfo["lam"], 4)),
                           "fit_grad": int(info["fit_grad"]), "draws": int(X.shape[0] * X.shape[1]),
                           "evals": int(row.used - before)})
        # the independence proposal, at EVERY window end (about 800 evaluations): the last one is the one that runs,
        # and a warm-up cut short by the wall clock still has one
        p, pinfo_ = T.fit_proposal(density, m, X[:, -min(PLAN["prop_draws"], X.shape[1]):],
                                   var_known=(inner is not None and linfo.get("lam") == 0.0))
        prop, pinfo, inds = None, {}, []
        if p is not None:
            pinfo_["a_eff"] = _weight_quality(m, p, row, int(PLAN["weight_points"]), seed)
            prop, pinfo = p, pinfo_
            inds = [_Independence(prop, np.random.default_rng([seed, 7, c + 1000 * st["ends"]]), m.mapped(row))
                    for c in range(len(chains))]
            if inner is not None and linfo.get("lam") == 0.0 and pinfo_["a_eff"] >= 0.98 and st["exact_at"] is None:
                st["exact_at"] = len(hist[0])
        return True

    # the terminal buffer measures the independence step and the cost of a NUTS transition: counted, never applied
    seen, leap, ntr = [0] * n_chains, [0] * n_chains, [0] * n_chains

    def probe(c, k):
        seen[c] += 1
        if seen[c] > term_from and c < len(inds):      # in the terminal buffer, under the final map and proposal
            leap[c] += k.t_nleap
            ntr[c] += 1
            inds[c].lq_cur = None
            inds[c].attempt(k, apply=False)

    # the wall guard: stop warm-up once warm_until * wall has elapsed so sampling always gets time
    warm_deadline = t0 + float(PLAN["warm_until"]) * float(PLAN["wall"])
    samp_deadline = t0 + float(PLAN["wall"])

    def warm_budget():
        if time.perf_counter() >= warm_deadline:
            return 0.0
        if st["exact_at"] is not None and len(hist[0]) >= st["exact_at"] + 6:
            return 0.0
        return max(0.0, PLAN["warm_cap"] * max_evals - row.used)

    def stop():
        return time.perf_counter() > samp_deadline

    winfo = warmup_group(kernels, W, warm_depth=PLAN["warm_depth"], probe=probe, budget=warm_budget,
                         keep_from=keep_from, keep=keep, on_window_end=at_window_end, to_target=to_target, sched=sched)
    m = cur["m"]
    att, acc = sum(i.att for i in inds), sum(i.acc for i in inds)
    a_meas = acc / att if att else float("nan")                   # the acceptance the terminal buffer saw
    a_eff = float(pinfo.get("a_eff", 0.0))                        # what the weights at real proposals allow
    a = a_eff if not (a_meas == a_meas) else min(a_meas, a_eff)   # no probes (a warm-up cut short): the weights alone
    cbar = (sum(leap) / max(1, sum(ntr))) if sum(ntr) else 7.0     # leapfrog steps per NUTS transition (depth 3 default)
    n_att, rate = _schedule(a, cbar, PLAN["nuts_floor"], PLAN["max_attempts"]) if inds else (0, 1.0 / max(cbar, 2.0))
    multi = bool(inds) and int(pinfo.get("nclusters", 1)) >= 2
    on = bool(inds) and (n_att > 0 or (multi and a == a and a >= float(T.MH["amin_mm"])))
    if on and n_att == 0:
        n_att = 1                               # several regions: the step is what crosses them, whatever its rate
    if not on:
        n_att = 0
    cap = min(int(NUTS_HP["max_depth"]), 12)
    if on and float(pinfo.get("kurt", 0.0)) <= float(T.MH["kmax"]):
        cap = min(cap, int(T.MH["depth"]))       # the step carries the chain: NUTS moves stay short
    warm_evals = row.used
    # sampling: fresh random streams, nothing shared with the warm-up; every chain its own share of what is left
    share = (eval_cap - row.used) / n_chains          # every chain its own share of what is left ...
    base = [(k.n_leap, (inds[c].att if on else 0)) for c, k in enumerate(kernels)]
    for c, k in enumerate(kernels):                   # ... spent on its own leapfrog steps and independence attempts
        k.rng = np.random.default_rng([seed, 3, c])

    def left(c):
        spent = kernels[c].n_leap - base[c][0] + ((inds[c].att - base[c][1]) if on else 0)
        return min(share, float(PLAN["max_draws"])) - spent

    zs = _sample_group(kernels, inds if on else [], n_att if on else 0, cap, left, stop)
    k_draws = min(len(z) for z in zs)
    if k_draws == 0:
        return np.empty((n_chains, 0, dim))
    out = np.empty((n_chains, k_draws, dim))
    for c in range(n_chains):
        out[c] = m.forward(zs[c][:k_draws])
    s_att, s_acc = sum(i.att for i in inds) - att, sum(i.acc for i in inds) - acc
    LAST.clear()
    LAST.update(dict(
        chains=n_chains, warmup=W, init=ib, warmup_done=int(winfo["iterations"]), maps=st["maps"],
        fit_evals=int(st["fit_evals"]), warm_evals=int(warm_evals), evals=row.used, budget=max_evals,
        draws=int(k_draws), seconds=time.perf_counter() - t0,
        warm_leapfrog=[int(x) for x in winfo["nleap"]], warm_divergent=[int(x) for x in winfo["ndiv"]],
        step_size=[float(k.eps) for k in kernels],
        hetero_coords=(st["maps"][-1]["hetero"] if st["maps"] else 0),
        chain_coords=(len(st["maps"][-1]["chain"]) if st["maps"] else 0), chain_dropped=sorted(st["dropped"]),
        layers=st["layers"], stopped_early=bool(stop()),
        proposal=None if prop is None else {"K": int(pinfo["K"]), "cand": pinfo["cand"], "acc_pred": float(pinfo["acc_pred"]),
                                            "nclusters": int(pinfo["nclusters"]), "kurt": float(pinfo["kurt"])},
        measured_acceptance=a_meas, weight_quality=a_eff, probe_attempts=att, nuts_cost=cbar, on=on, attempts=n_att,
        rate=rate, depth_cap=cap,
        samp_leapfrog=[int(k.s_nleap) for k in kernels], samp_divergent=[int(k.s_div) for k in kernels],
        samp_accept=[float(k.s_acc / max(1, k.s_ntr)) for k in kernels],
        samp_attempts=int(s_att), samp_hops=int(s_acc),        # independence attempts and acceptances during sampling
        map=m, proposal_arrays=prop, warm_hist=[np.array(h) for h in hist],
    ))
    if VERBOSE:
        p = LAST["proposal"]
        print(f"[p11 transport] {n_chains} chains, warm-up {W} ({winfo['iterations']} run; initial buffer {ib}, window ends "
              f"{(ends + 1).tolist()}): fits on {[m_['draws'] for m_ in st['maps']]} draws for {[m_['evals'] for m_ in st['maps']]} "
              f"evaluations, chain coordinates {[len(m_['chain']) for m_ in st['maps']]} (dropped {sorted(st['dropped'])}), "
              f"dense layers {[(None if m_['layer'] is None else ('R2 %s, shrink %s' % m_['layer'])) for m_ in st['maps']]}; "
              f"{k_draws} draws each, the warm-up took {warm_evals} evaluations; evals {row.used} of {max_evals}; "
              f"map: {LAST['hetero_coords']} scale-dependent, {LAST['chain_coords']} chain coordinates; proposal "
              + ("none" if p is None else f"{p['cand']} K={p['K']} predicted acceptance {p['acc_pred']:.2f}")
              + f"; measured acceptance {a_meas:.2f} over {att} probes, weight quality {a_eff:.2f}, NUTS cost {cbar:.1f} -> "
              + (f"independence {n_att} per NUTS" if on else "NUTS only")
              + f", estimated rate {rate:.2f}, depth cap {cap}; step sizes {np.round(LAST['step_size'], 3).tolist()}; "
              f"sampling: NUTS acceptance {np.round(LAST['samp_accept'], 2).tolist()}, leapfrog {LAST['samp_leapfrog']}, "
              f"divergent {LAST['samp_divergent']}, independence accepted {s_acc} of {s_att}; {LAST['seconds']:.2f}s",
              flush=True)
    return out


def run_preconditioned_hmc(metered_target, dim, seed=0, n_chains=None, n_warmup=None, n_samples=None) -> np.ndarray:
    """The harness's entry point (the name and the arguments are the harness's; None leaves the choice to the method:
    the transport solver takes its chain count and warm-up from PLAN and as many draws as the budget allows)."""
    return run_transport_nuts(metered_target, dim, seed=seed, n_chains=n_chains, n_warmup=n_warmup, n_samples=n_samples)
