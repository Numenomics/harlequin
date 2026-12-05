"""NUTS in NumPy: Stan's `base_nuts` (multinomial sampling, generalised U-turn criterion) with Stan's windowed
diagonal-metric adaptation and dual-averaging step size.

A port of the C++ kernel of the notebook program `project_11_riemannian_metric` (one chain, plain arrays), so that a
sampler can run on any log density handed over as a callable instead of a density compiled into the engine.  The chain
lives in the space of its `logp_grad` callable; a caller working in the target space passes a mapped density
(`transport.py`).  Every density evaluation goes through the callable, so a `MeteredTarget` counts them all.

Exactness does not depend on the step size, the depth caps or the U-turn bookkeeping: a transition is a composition of
leapfrog steps with a multinomial draw from the states of the tree that was built, under a stopping rule that is
symmetric when the momentum is flipped; a divergent or U-turning subtree is discarded whole.  `invariance_check.py`
tests the kernel from exact draws.
"""
from __future__ import annotations

import math

import numpy as np

MAX_DEPTH_HARD = 12

HP = {
    "delta": 0.80,          # target Metropolis acceptance (Stan default)
    "max_depth": 10,        # Stan default
    "crit": 1,              # 1 = Stan's generalised U-turn criterion, 0 = endpoints only
    "init_buffer": 75, "term_buffer": 50, "base_window": 25,   # Stan defaults
    "max_dh": 1000.0,       # energy error that marks a divergence
    "da_gamma": 0.05, "da_t0": 10.0, "da_kappa": 0.75,          # dual averaging (Stan defaults)
}

INF = float("inf")


def _window_flags(W: int, ib: int, tb: int, bw: int) -> np.ndarray:
    s = np.zeros(max(W, 1), dtype=np.uint8)
    if bw <= 0:
        return s
    ends, start, size = [], ib, bw
    while True:
        end = start + size
        if end + 2 * size > W - tb:
            ends.append(W - tb)
            break
        ends.append(end)
        start, size = end, 2 * size
    for e in ends:
        s[max(ib, 0):min(e, W)] |= 1
        if 0 <= e - 1 < W:
            s[e - 1] |= 2
    return s


def build_schedule(W: int, hp: dict) -> np.ndarray:
    """Stan's warm-up schedule: per iteration a flag, bit 1 = inside an adaptation window (the draws feed the metric
    estimate), bit 2 = last iteration of a window (the metric is updated, the step size search restarts)."""
    if W <= 0:
        return np.zeros(1, dtype=np.uint8)
    ib, tb, bw = int(hp["init_buffer"]), int(hp["term_buffer"]), int(hp["base_window"])
    if ib + 2 * bw + tb > W:                            # Stan's rule for short warm-ups
        ib, tb, bw = int(0.15 * W), int(0.10 * W), W - int(0.15 * W) - int(0.10 * W)
    return _window_flags(W, ib, tb, bw)


def window_schedule(W: int, init_buffer: int, term_buffer: int, first_window: int) -> np.ndarray:
    """The same flags for a warm-up with a given initial buffer, a first window of `first_window` iterations after it,
    every following window twice as long, and the terminal buffer `term_buffer`: the last window ends right before it
    and takes the iterations a further doubling would have needed."""
    return _window_flags(W, int(init_buffer), int(term_buffer), int(first_window))


class NutsChain:
    """One chain in the space of `logp_grad(z) -> (log density, gradient)`.  `q0`: its initial state."""

    def __init__(self, logp_grad, q0, rng: np.random.Generator, hp: dict | None = None):
        self.f = logp_grad
        self.rng = rng
        self.hp = {**HP, **(hp or {})}
        self.q = np.array(q0, dtype=float)
        self.d = self.q.size
        self.minv = np.ones(self.d)                      # inverse metric = variances of the position
        self.msqrt = np.ones(self.d)                     # 1 / sd of the position = sd of the momentum
        self.eps = 1.0
        self.max_depth = min(int(self.hp["max_depth"]), MAX_DEPTH_HARD)
        self.crit = int(self.hp["crit"])
        self.lp, self.g = self.f(self.q)
        self.n_leap = 0                                  # leapfrog steps (density evaluations) of this chain so far
        self.s_nleap, self.s_acc, self.s_div = 0, 0.0, 0  # the same, summed over the last `sample` call
        # the last transition
        self.t_nleap, self.t_acc, self.t_div, self.t_depth, self.t_energy = 0, 0.0, 0, 0, 0.0

    def _uniform(self) -> float:
        u = float(self.rng.random())
        return u if u > 0.0 else 1e-300

    def _kinetic(self, p) -> float:
        with np.errstate(over="ignore", invalid="ignore"):
            return 0.5 * float(np.dot(self.minv, p * p))

    def _leapfrog(self, q, p, g, h):
        p = p + (0.5 * h) * g
        q = q + h * (self.minv * p)
        lp, g = self.f(q)
        p = p + (0.5 * h) * g
        self.n_leap += 1
        return q, p, g, lp

    # ---- Stan's init_stepsize heuristic ---------------------------------------------------------
    def init_stepsize(self, eps0: float) -> float:
        p = self.rng.standard_normal(self.d) * self.msqrt
        H0 = -self.lp + self._kinetic(p)
        l08, l2, l05 = math.log(0.8), math.log(2.0), math.log(0.5)

        def dh(h):
            _, pt, _, lpn = self._leapfrog(self.q, p, self.g, h)
            d = H0 - (-lpn + self._kinetic(pt))
            return -INF if math.isnan(d) else d

        h = dh(eps0)
        direction = 1 if h > l08 else -1
        for _ in range(100):
            h = dh(eps0)
            if direction == 1 and not h > l2:
                break
            if direction == -1 and not h < l05:
                break
            eps0 = 2.0 * eps0 if direction == 1 else 0.5 * eps0
            if not 1e-10 < eps0 < 1e7:
                break
        return eps0 if eps0 > 1e-10 else 1e-10

    # ---- U-turn bookkeeping (generalised criterion) ----------------------------------------------
    def _block_ok(self, P, pf, st, kl: int) -> bool:
        """A completed block of 2^kl steps may be part of a longer trajectory: `st` holds its bookkeeping (see nuts)."""
        if self.crit == 0:                               # endpoints only
            r = st["Pbeg"] + pf
            return float(np.dot(self.minv, st["Pbeg"] * r)) > 0.0 and float(np.dot(self.minv, pf * r)) > 0.0
        if kl == 1:                                    # two steps: the three sub-checks reduce to the endpoints test
            r = st["Pbeg"] + pf
            return float(np.dot(self.minv, st["Pbeg"] * r)) > 0.0 and float(np.dot(self.minv, pf * r)) > 0.0
        Ps, Pm, b, mp, e1 = st["Pstart"], st["Pmid"], st["Pbeg"], st["Pmidp"], st["Pend1"]
        r1 = P - Ps                                     # around the merged block ...
        r2 = (Pm - Ps) + mp                             # ... its first half up to the junction ...
        r3 = (P - Pm) + e1                              # ... and the junction to its end
        return (float(np.dot(self.minv, b * r1)) > 0.0 and float(np.dot(self.minv, pf * r1)) > 0.0
                and float(np.dot(self.minv, b * r2)) > 0.0 and float(np.dot(self.minv, mp * r2)) > 0.0
                and float(np.dot(self.minv, e1 * r3)) > 0.0 and float(np.dot(self.minv, pf * r3)) > 0.0)

    def _top_ok(self, P, pm, pp, p_near, p_first, rho_old, fwd: bool) -> bool:
        far_old, new_far = (pm, pp) if fwd else (pp, pm)
        if self.crit == 0:
            r = pm + pp
            return float(np.dot(self.minv, pm * r)) > 0.0 and float(np.dot(self.minv, pp * r)) > 0.0
        r1 = rho_old + P
        r2 = rho_old + p_first
        r3 = P + p_near
        return (float(np.dot(self.minv, pm * r1)) > 0.0 and float(np.dot(self.minv, pp * r1)) > 0.0
                and float(np.dot(self.minv, far_old * r2)) > 0.0 and float(np.dot(self.minv, p_first * r2)) > 0.0
                and float(np.dot(self.minv, p_near * r3)) > 0.0 and float(np.dot(self.minv, new_far * r3)) > 0.0)

    # ---- one transition (Stan base_nuts::transition) ---------------------------------------------
    def nuts(self, probe=None) -> None:
        """One NUTS transition from the current state.  `probe()`: an optional exact step that only counts (the
        independence step's warm-up measurement); it never moves the chain."""
        md, eps = self.max_depth, self.eps
        p = self.rng.standard_normal(self.d) * self.msqrt
        H0 = -self.lp + self._kinetic(p)
        qm, pm, gm = self.q, p, self.g
        qp, pp, gp = self.q, p, self.g
        rho_old = p
        qs, gs, lp_s, H_s = self.q, self.g, self.lp, H0
        lsw, sum_acc = 0.0, 0.0
        depth, nleap, divergent = 0, 0, False
        while depth < md:
            fwd = self._uniform() > 0.5
            if fwd:
                qf, pf, gf = qp, pp, gp
                p_near = pp
            else:
                qf, pf, gf = qm, pm, gm
                p_near = pm
            P = np.zeros(self.d)
            lsw_sub, lp_sub, H_sub = -INF, 0.0, 0.0
            qsub = gsub = None
            valid, first = True, True
            nsteps = 1 << depth
            hstep = eps if fwd else -eps
            st = {k: [None] * (depth + 1) for k in ("Pstart", "Pmid", "Pend1", "Pbeg", "Pmidp")}
            p_first = None
            for it in range(nsteps):
                if self.crit == 1:                       # bookkeeping of the blocks that start or turn here
                    for kl in range(1, depth + 1):
                        m = (1 << kl) - 1
                        if (it & m) == 0:
                            st["Pstart"][kl] = P
                        if (it & m) == (1 << (kl - 1)):
                            st["Pmid"][kl] = P
                            st["Pend1"][kl] = pf
                qf, pf, gf, lpn = self._leapfrog(qf, pf, gf, hstep)
                nleap += 1
                for kl in range(1, depth + 1):
                    m = (1 << kl) - 1
                    if (it & m) == 0:
                        st["Pbeg"][kl] = pf
                    if self.crit == 1 and (it & m) == (1 << (kl - 1)):
                        st["Pmidp"][kl] = pf
                if first:
                    p_first = pf
                    first = False
                dH = (-lpn + self._kinetic(pf)) - H0
                if math.isnan(dH):
                    dH = INF
                if dH > self.hp["max_dh"]:               # divergence: the subtree is discarded whole
                    divergent, valid = True, False
                    break
                P = P + pf
                sum_acc += math.exp(-dH) if dH > 0.0 else 1.0
                lw = -dH
                if lsw_sub == -INF:
                    qsub, gsub, lp_sub, H_sub, lsw_sub = qf, gf, lpn, (-lpn + self._kinetic(pf)), lw
                else:                                    # progressive multinomial sampling within the subtree
                    tot = float(np.logaddexp(lsw_sub, lw))
                    if math.log(self._uniform()) < lw - tot:
                        qsub, gsub, lp_sub, H_sub = qf, gf, lpn, (-lpn + self._kinetic(pf))
                    lsw_sub = tot
                for kl in range(1, depth + 1):           # every block of 2^kl steps that ends here
                    if ((it + 1) & ((1 << kl) - 1)) != 0:
                        break
                    if not self._block_ok(P, pf, {k: st[k][kl] for k in st}, kl):
                        valid = False
                        break
                if not valid:
                    break
            if fwd:                                     # the tree edge moves to the end of the new subtree
                qp, pp, gp = qf, pf, gf
            else:
                qm, pm, gm = qf, pf, gf
            if not valid:
                break
            depth += 1
            tot = float(np.logaddexp(lsw, lsw_sub))
            if lsw_sub > lsw or math.log(self._uniform()) < lsw_sub - lsw:
                qs, gs, lp_s, H_s = qsub, gsub, lp_sub, H_sub
            lsw = tot
            persist = self._top_ok(P, pm, pp, p_near, p_first, rho_old, fwd)
            rho_old = rho_old + P
            if not persist:
                break
        self.q, self.g, self.lp = qs, gs, lp_s
        self.t_nleap, self.t_acc, self.t_div, self.t_depth, self.t_energy = nleap, sum_acc / nleap, int(divergent), depth, H_s
        if probe is not None:                            # after the bookkeeping: the probe may read the transition's cost
            probe()

    # ---- changing the space the chain lives in --------------------------------------------------
    def rebind(self, logp_grad, q0) -> None:
        """Move the chain into the space of another density (a new transport): `q0` is its state there.  One
        density evaluation."""
        self.f = logp_grad
        self.q = np.array(q0, dtype=float)
        self.lp, self.g = self.f(self.q)

    # ---- warm-up with Stan's windowed adaptation (one chain; see warmup_group) ------------------
    def warmup(self, W: int, warm_depth: int = 0, probe=None, budget=None, keep_from=None):
        """`W` iterations.  `warm_depth` > 0 caps the tree depth during the warm-up only (adaptation needs short
        trajectories; the cap is lifted afterwards).  `probe`: see `nuts`.  `budget()`: the density evaluations this
        chain may still spend -- the warm-up stops when nothing is left.  Returns the states of the iterations from
        `keep_from` on (k, d)."""
        kept = []
        info = warmup_group([self], W, warm_depth=warm_depth,
                            probe=(None if probe is None else (lambda c, k: probe())), budget=budget,
                            keep_from=keep_from, keep=lambda k, z, g: kept.append(np.array(z)))
        return np.array(kept) if kept else np.empty((0, self.d))

    # ---- sampling with frozen hyper-parameters --------------------------------------------------
    def sample(self, S: int, depth_cap: int = 0, extras=None, budget=None, stop=None) -> np.ndarray:
        """At most `S` iterations; returns the states (<= S, d) in this chain's space.  `extras()`: exact steps
        applied after each transition (the independence step; two evaluations per iteration are reserved for it).
        `depth_cap` > 0 caps the tree depth.  `budget()`: as in `warmup`, with no fixed number of iterations left:
        a transition of depth D takes fewer than 2^D steps, so the cap floor(log2(left)) cannot overspend, and the
        chain stops when nothing is left.  `stop()`: the chain stops when this returns True."""
        full = min(int(self.hp["max_depth"]), MAX_DEPTH_HARD)
        if depth_cap >= 1:
            full = min(full, int(depth_cap))
        out = []                                  # grown as the chain runs: S may be far beyond what the budget allows
        self.s_nleap, self.s_acc, self.s_div = 0, 0.0, 0
        it = 0
        while it < S:
            left = None if budget is None else budget()
            if (left is not None and left <= 0.0) or (stop is not None and stop()):
                break
            cap = full
            if left is not None:
                cap = min(full, max(1, int(math.floor(math.log2(max(left - 2.0, 1.0))))))
            self.max_depth = cap
            self.nuts()
            self.s_nleap += self.t_nleap
            self.s_acc += self.t_acc
            self.s_div += self.t_div
            if extras is not None:
                extras()
            out.append(self.q.copy())
            it += 1
        self.max_depth = full
        self.s_ntr = it
        return np.array(out) if out else np.empty((0, self.d))


def warmup_group(chains, W: int, warm_depth: int = 0, probe=None, budget=None, keep_from=None, keep=None,
                on_window_end=None, to_target=None, sched=None) -> dict:
    """Stan's windowed adaptation for chains advanced in LOCKSTEP (`nuts()` chain 0, chain 1, ..., then the next
    iteration): every chain keeps its own step size (dual averaging) and diagonal metric (Welford), all under the same
    schedule (`build_schedule`).  At the end of a window each chain's metric becomes the variance of its draws of the
    window and its step-size search restarts (`init_stepsize`), as in Stan.

    `on_window_end(Xw, chains)`, if given, runs first at every window end with the target-space draws of the window
    (all chains, `to_target(z)` applied to every kept state): a caller may fit a transport on them and `rebind` every
    chain into its space.  It returns True when it has set the chains' metrics itself (the draws of the window,
    mapped into the new space).  `probe(c, k)`: an exact step that only counts, run after chain c's transition.
    `budget()`: the density evaluations the whole group may still spend; the tree depth is capped so that the
    iterations still to come cannot exceed it, and the warm-up stops when nothing is left.  `keep_from` / `keep(k, z)`:
    the states of the iterations from `keep_from` on, in the chain's current space, with their gradients.
    `sched`: the flags of
    `build_schedule` when the caller wants another window plan than Stan's.
    Returns per-chain lists: the final step sizes and the warm-up's leapfrog counts and divergences."""
    hp = {**HP}
    n = len(chains)
    d = chains[0].d
    full = min(int(hp["max_depth"]), MAX_DEPTH_HARD)
    if warm_depth >= 1:
        full = min(full, int(warm_depth))
    sched = build_schedule(W, hp) if sched is None else sched
    gamma, t0, kappa, delta = hp["da_gamma"], hp["da_t0"], hp["da_kappa"], hp["delta"]
    for k in chains:
        k.minv, k.msqrt, k.max_depth = np.ones(d), np.ones(d), full
    epsl = [k.init_stepsize(1.0) for k in chains]
    mu = [math.log(10.0 * e) for e in epsl]
    log_ebar, Hbar, cnt = [0.0] * n, [0.0] * n, [0] * n
    log_e = [math.log(e) for e in epsl]
    wmean = [np.zeros(d) for _ in range(n)]
    wm2 = [np.zeros(d) for _ in range(n)]
    nw = [0] * n
    window = []
    nleap, ndiv = [0] * n, [0] * n
    it = 0
    while it < W:
        left = None if budget is None else budget()
        if left is not None and left <= 0.0:
            break
        for c, k in enumerate(chains):
            k.max_depth = full if left is None else min(full, _depth_for(left / n, W - it, 2 if probe is not None else 0))
            k.eps = math.exp(log_e[c])
            k.nuts()
            nleap[c] += k.t_nleap
            ndiv[c] += k.t_div
            if probe is not None:
                probe(c, k)
            if keep_from is not None and it >= keep_from and keep is not None:
                keep(k, k.q, k.g)
            cnt[c] += 1
            eta = 1.0 / (cnt[c] + t0)
            Hbar[c] = (1.0 - eta) * Hbar[c] + eta * (delta - k.t_acc)
            log_e[c] = mu[c] - math.sqrt(cnt[c]) / gamma * Hbar[c]
            w = cnt[c] ** (-kappa)
            log_ebar[c] = w * log_e[c] + (1.0 - w) * log_ebar[c]
            fl = sched[it]
            if fl & 1:
                nw[c] += 1
                dl = k.q - wmean[c]
                wmean[c] = wmean[c] + dl / nw[c]
                wm2[c] = wm2[c] + dl * (k.q - wmean[c])
                if to_target is not None and on_window_end is not None:
                    window.append((c, to_target(k.q)))
        if sched[it] & 2:                              # end of a window: transport, metric, step-size restart
            metric_set = False
            if on_window_end is not None and window:
                metric_set = bool(on_window_end(window, chains))
            if not metric_set:
                for c, k in enumerate(chains):
                    if nw[c] > 3:
                        rn = float(nw[c])
                        v = wm2[c] / (rn - 1.0)
                        v = (rn / (rn + 5.0)) * v + 1e-3 * (5.0 / (rn + 5.0))
                        v = np.maximum(v, 1e-30)
                        k.minv, k.msqrt = v, 1.0 / np.sqrt(v)
            window = []
            for c, k in enumerate(chains):
                wmean[c], wm2[c], nw[c] = np.zeros(d), np.zeros(d), 0
                epsl[c] = k.init_stepsize(math.exp(log_e[c]))
                mu[c], cnt[c], Hbar[c], log_ebar[c], log_e[c] = math.log(10.0 * epsl[c]), 0, 0.0, 0.0, math.log(epsl[c])
        it += 1
    for c, k in enumerate(chains):
        k.eps = math.exp(log_ebar[c]) if cnt[c] > 0 else math.exp(log_e[c])
        if not 1e-10 < k.eps < 1e7:
            k.eps = 1e-3
        k.max_depth = min(int(hp["max_depth"]), MAX_DEPTH_HARD)
    return {"step_size": [k.eps for k in chains], "nleap": nleap, "ndiv": ndiv, "iterations": it}


def _depth_for(left: float, iterations: int, extra: int) -> int:
    """The largest tree depth at which the `iterations` still to come cannot spend more than `left` density
    evaluations (a depth-D transition takes fewer than 2^D leapfrog steps; `extra` evaluations per iteration are
    reserved for the exact steps).  At least 1: a depth-0 tree is the initial point alone and never moves."""
    if iterations <= 0:
        return 1
    room = left / iterations - extra
    return max(1, int(math.floor(math.log2(max(room, 1.0)))))
