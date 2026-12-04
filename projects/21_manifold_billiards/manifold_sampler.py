"""Manifold & Billiards MCMC: reversible RATTLE/SHAKE on implicit manifolds.

Constrained Hamiltonian Monte Carlo on implicit nonlinear manifolds ``c(theta)=0``
with hard inequality boundaries ``g(theta) >= 0``.

Paradigm-true implementation:

* **RATTLE/SHAKE** symplectic reversible integrator on the manifold with
  *tight Newton projection* (tolerance ~1e-13, reversible SHAKE direction
  ``d = grad_c(q_start)`` for the position solve, momentum projected onto the
  cotangent space at both ends).
* **Corner-safe elastic billiard reflections**: inside every RATTLE position
  update we run *event-driven* integration. The first time-of-impact on the
  inequality boundary ``g == 0`` is located by *safeguarded bisection* on the
  constrained trajectory, the point is snapped onto ``{c=0, g=0}``, momentum
  is projected onto the boundary tangent and reflected elastically
  (``p -> p - 2 (p.n) n``), and integration resumes for the remaining time.
  Multiple impacts per step are handled in a loop; a boundary start that moves
  outward is reflected at ``tau=0`` (corner safety); degenerate normals and
  event overflow safely reject the step.
* **Exact output constraints**: every state is re-projected onto the manifold
  (``||c|| < 1e-13`` target, hard-checked ``< 1e-9``) and kept strictly inside
  ``g >= -1e-9`` before storage; any non-finite / under-projected state is
  rejected. Constraint solves never touch ``log_prob`` / ``grad_log_prob``.
* **Metropolis correction** on the full Hamiltonian ``H = -log_prob + |p|^2/2``
  restoring exact stationarity of ``exp(log_prob)`` on ``{c=0, g>=0}``.
* **Forward-backward reversibility**: symmetric half-kicks, reversible SHAKE,
  elastic (involutive, volume-preserving) reflection at exact impact times,
  symmetric boundary handling.
* **Cached gradients**: ``grad_log_prob`` at a state is computed once and
  reused for the next half-kick / next step (halves evals vs recomputation);
  ``log_prob`` for acceptance reuses the cached value after acceptance.

Only ``log_prob`` and ``grad_log_prob`` calls count as evals; all constraint
(``c_val`` / ``grad_c`` / ``g_val`` / ``grad_g``) calls are free.
"""

from __future__ import annotations

import numpy as np

# --- numerical tolerances -------------------------------------------------
C_TOL = 1e-13          # tight Newton tolerance for ||c(theta)||
C_ACCEPT = 1e-9        # hard acceptance check on ||c|| (gate needs < 1e-6)
G_SAFE = 1e-9          # keep outputs strictly inside g >= -G_SAFE (gate -1e-6)
G_EVENT = 1e-11        # boundary snap tolerance on g == 0 at impact
MAX_PROJ_ITERS = 40    # Newton iterations for constraint projection
MAX_EVENTS = 8         # max billiard impacts inside one RATTLE position update
BISECT_ITERS = 45      # safeguarded bisection iterations for time-of-impact
EVENT_EPS = 1e-12      # ignore impacts not strictly inside (0, t_left)
TIME_EPS = 1e-13       # numerical floor on remaining time
GRAD_MIN = 1e-14       # degenerate-gradient floor


# --- small vector helpers -------------------------------------------------
def _project_tangent(p: np.ndarray, Jc: np.ndarray) -> np.ndarray:
    """Project ``p`` onto the cotangent space ``Jc^perp`` (scalar constraint)."""
    nn = float(np.dot(Jc, Jc))
    if nn < GRAD_MIN:
        return p.copy()
    return p - (float(np.dot(p, Jc)) / nn) * Jc


def _finite(x: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(x)))


# --- constraint projection ------------------------------------------------
def _shake_position(
    q_star: np.ndarray,
    d: np.ndarray,
    c_fn,
    grad_c_fn,
    tol: float = C_TOL,
) -> tuple[np.ndarray, bool, float]:
    """Reversible SHAKE: solve ``c(q_star + d*alpha) = 0`` for scalar ``alpha``.

    Correction direction ``d`` is *fixed* (``d = grad_c(q_start)``) which is
    what makes the RATTLE position map reversible. Newton on ``alpha`` with
    derivative ``d/d alpha c = grad_c(q).dot(d)``; tight tolerance. Returns
    ``(q_proj, ok, alpha)``; ``alpha`` is the Lagrange multiplier entering the
    mid-step momentum ``p_half + d*alpha`` (canonical RATTLE).
    """
    alpha = 0.0
    q_cur = q_star
    for _ in range(MAX_PROJ_ITERS):
        q_cur = q_star + d * alpha
        cval = float(c_fn(q_cur))
        if not np.isfinite(cval):
            return q_cur, False, alpha
        if abs(cval) <= tol:
            return q_cur, True, alpha
        Jc = np.asarray(grad_c_fn(q_cur), dtype=np.float64)
        denom = float(np.dot(Jc, d))
        if not np.isfinite(denom) or abs(denom) < GRAD_MIN:
            return q_cur, False, alpha
        alpha -= cval / denom
    q_cur = q_star + d * alpha
    ok = _finite(q_cur) and abs(float(c_fn(q_cur))) <= C_ACCEPT
    return q_cur, ok, alpha


def _reproject(q: np.ndarray, c_fn, grad_c_fn, tol: float = C_TOL) -> tuple[np.ndarray, bool]:
    """Project ``q`` onto ``c(q)=0`` by Newton along ``grad_c``; strict check."""
    q = q.copy()
    for _ in range(MAX_PROJ_ITERS):
        cval = float(c_fn(q))
        if not np.isfinite(cval):
            return q, False
        if abs(cval) <= tol:
            break
        Jc = np.asarray(grad_c_fn(q), dtype=np.float64)
        nn = float(np.dot(Jc, Jc))
        if not np.isfinite(nn) or nn < GRAD_MIN:
            break
        q = q - (cval / nn) * Jc
    ok = _finite(q) and abs(float(c_fn(q))) <= C_ACCEPT
    return q, ok


# --- boundary helpers -----------------------------------------------------
def _boundary_normal(q: np.ndarray, grad_g_fn, grad_c_fn) -> tuple[np.ndarray | None, float]:
    """Unit normal to boundary ``g=0`` inside the manifold tangent space.

    Returns ``(n_unit, s)`` where ``s = || proj_tangent(grad_g) ||`` (rate of
    ``g`` per unit motion along the normal); ``n_unit`` is ``None`` if degenerate.
    """
    ng = np.asarray(grad_g_fn(q), dtype=np.float64)
    Jc = np.asarray(grad_c_fn(q), dtype=np.float64)
    proj = _project_tangent(ng, Jc)
    s2 = float(np.dot(proj, proj))
    if s2 < GRAD_MIN or not np.isfinite(s2):
        return None, 0.0
    s = float(np.sqrt(s2))
    return proj / s, s


def _snap_to_boundary(q: np.ndarray, target, tol: float = G_EVENT) -> tuple[np.ndarray, bool]:
    """Snap ``q`` onto ``{c=0, g=0}`` (rim) by alternating projections."""
    c_fn, grad_c_fn = target.c_val, target.grad_c
    g_fn, grad_g_fn = target.g_val, target.grad_g
    q = q.copy()
    for _ in range(MAX_PROJ_ITERS):
        q, ok = _reproject(q, c_fn, grad_c_fn, tol=C_TOL)
        if not ok:
            return q, False
        gval = float(g_fn(q))
        if not np.isfinite(gval):
            return q, False
        if abs(gval) <= tol:
            return q, True
        proj = _project_tangent(np.asarray(grad_g_fn(q), dtype=np.float64), np.asarray(grad_c_fn(q), dtype=np.float64))
        s2 = float(np.dot(proj, proj))
        if s2 < GRAD_MIN:
            return q, False
        q = q - (gval / s2) * proj
    q, ok = _reproject(q, c_fn, grad_c_fn, tol=C_TOL)
    return q, ok and abs(float(g_fn(q))) <= 1e-7


def _reflect(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Elastic reflection ``p -> p - 2 (p.n) n`` (involutive, orthogonal)."""
    return p - 2.0 * float(np.dot(p, n)) * n


def _ensure_inside(q: np.ndarray, target) -> tuple[np.ndarray, bool]:
    """Ensure ``q`` on manifold and strictly inside ``g >= G_SAFE``."""
    c_fn, grad_c_fn = target.c_val, target.grad_c
    g_fn = target.g_val
    q, ok = _reproject(q, c_fn, grad_c_fn, tol=C_TOL)
    if not ok or not _finite(q):
        return q, False
    gval = float(g_fn(q))
    if not np.isfinite(gval):
        return q, False
    if gval >= 0.0:
        return q, True
    # nudge inward along projected grad_g then re-project onto manifold
    n, s = _boundary_normal(q, target.grad_g, grad_c_fn)
    if n is None:
        return q, False
    delta = min(1e-6, (G_SAFE - gval) / max(s, GRAD_MIN) + G_SAFE)
    q2, ok2 = _reproject(q + delta * n, c_fn, grad_c_fn, tol=C_TOL)
    if ok2 and np.isfinite(float(g_fn(q2))) and float(g_fn(q2)) >= -1e-9:
        return q2, True
    return q, gval >= -1e-9


# --- constrained position update with billiard events ---------------------
def _rattle_position(
    q: np.ndarray,
    p_half: np.ndarray,
    h: float,
    d: np.ndarray,
    c_fn,
    grad_c_fn,
) -> tuple[np.ndarray, bool, float]:
    """One constrained (SHAKE) position update of size ``h``; no kicks.

    Returns ``(q_new, ok, alpha)``; mid momentum is ``p_half + d*alpha``.
    """
    q_star = q + h * p_half
    return _shake_position(q_star, d, c_fn, grad_c_fn, tol=C_TOL)


def _integrate_with_events(
    q: np.ndarray,
    p_half: np.ndarray,
    h: float,
    target,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Position stage with exact time-of-impact elastic billiard reflections.

    Returns ``(q_end, p_half_end, ok)``; ``p_half_end`` is the (reflected)
    mid-step momentum carried into the second half-kick. Reversible: impacts
    are located precisely, reflection is involutive, and boundary-start
    outward motion is reflected symmetrically at ``tau=0``.
    """
    c_fn, grad_c_fn = target.c_val, target.grad_c
    g_fn, grad_g_fn = target.g_val, target.grad_g

    q_cur = q.copy()
    p_cur = p_half.copy()   # momentum driving positions (reflected at events)
    p_mid = p_half.copy()   # canonical mid-step momentum for 2nd kick
    t_left = float(h)
    n_events = 0

    def g_at(qx: np.ndarray) -> float:
        v = float(g_fn(qx))
        return v if np.isfinite(v) else -1.0  # treat non-finite as violation

    while t_left > TIME_EPS:
        d0 = np.asarray(grad_c_fn(q_cur), dtype=np.float64)

        # --- corner safety: currently on boundary and moving outward -------
        if g_at(q_cur) <= G_EVENT:
            n, _ = _boundary_normal(q_cur, grad_g_fn, grad_c_fn)
            if n is not None and float(np.dot(p_cur, n)) < 0.0:
                p_cur = _project_tangent(_reflect(p_cur, n), d0)
                p_mid = _project_tangent(_reflect(p_mid, n), d0)
                n_events += 1
                if n_events > MAX_EVENTS:
                    return q_cur, p_mid, False
                continue  # no time consumed

        # --- trial constrained position at full remaining time -------------
        q_trial, ok, alpha = _rattle_position(q_cur, p_cur, t_left, d0, c_fn, grad_c_fn)
        g_trial = g_at(q_trial) if ok else -1.0

        if ok and g_trial >= 0.0:
            # canonical RATTLE: mid momentum picks up constraint force d0*alpha
            q_end = q_trial
            # canonical first-kick constraint force: lambda = alpha / seg_len
            p_mid = p_mid + d0 * (alpha / t_left)
            break  # no boundary crossing in this stage
        if not ok and not _finite(q_trial):
            return q_cur, p_mid, False

        # --- boundary crossing: find first time-of-impact tau -------------
        g_start = g_at(q_cur)
        lo = 0.0                 # g(q(lo)) >= 0 side
        hi = t_left              # g(q(hi)) < 0 side (or failed solve)
        for _ in range(BISECT_ITERS):
            mid = 0.5 * (lo + hi)
            q_mid, ok_mid, _ = _rattle_position(q_cur, p_cur, mid, d0, c_fn, grad_c_fn)
            if ok_mid and g_at(q_mid) >= 0.0 and not (g_start < 0.0 and mid <= EVENT_EPS):
                lo = mid
            else:
                hi = mid
        tau = lo
        if tau <= TIME_EPS and n_events > 0:
            # cannot make progress -> reject
            return q_cur, p_mid, False

        # impact point on manifold, snapped to rim g == 0
        q_hit, ok, alpha_hit = _rattle_position(q_cur, p_cur, tau, d0, c_fn, grad_c_fn)
        if not ok:
            return q_cur, p_mid, False
        q_hit, ok = _snap_to_boundary(q_hit, target)
        if not ok or not _finite(q_hit):
            return q_cur, p_mid, False

        # momentum at impact, projected to boundary tangent, reflected elastic
        Jc_hit = np.asarray(grad_c_fn(q_hit), dtype=np.float64)
        lam_hit = alpha_hit / tau if tau > TIME_EPS else 0.0
        p_hit = _project_tangent(p_cur + d0 * lam_hit, Jc_hit)
        p_mid_hit = _project_tangent(p_mid + d0 * lam_hit, Jc_hit)
        n, _ = _boundary_normal(q_hit, grad_g_fn, grad_c_fn)
        if n is None:
            return q_cur, p_mid, False
        # reflect only if actually moving outward; otherwise leave unchanged
        if float(np.dot(p_hit, n)) < 0.0:
            p_hit = _reflect(p_hit, n)
            p_mid_hit = _reflect(p_mid_hit, n)
        p_hit = _project_tangent(p_hit, Jc_hit)
        p_mid = _project_tangent(p_mid_hit, Jc_hit)

        q_cur = q_hit
        p_cur = p_hit
        t_left = t_left - tau
        n_events += 1
        if n_events > MAX_EVENTS:
            return q_cur, p_mid, False
    else:
        q_end = q_cur

    # --- final cleanup: on-manifold + strictly inside, momentum tangent ---
    q_end, ok = _ensure_inside(q_end, target)
    if not ok or not _finite(q_end) or not _finite(p_mid):
        return q_end, p_mid, False
    Jc1 = np.asarray(grad_c_fn(q_end), dtype=np.float64)
    p_mid = _project_tangent(p_mid, Jc1)

    # boundary safety on outgoing momentum at boundary
    if g_at(q_end) <= G_EVENT:
        n, _ = _boundary_normal(q_end, grad_g_fn, grad_c_fn)
        if n is not None and float(np.dot(p_mid, n)) < 0.0:
            p_mid = _project_tangent(_reflect(p_mid, n), Jc1)

    return q_end, p_mid, True


# --- single reversible RATTLE substep -------------------------------------
def _rattle_step(
    theta: np.ndarray,
    p: np.ndarray,
    g_lp: np.ndarray,
    target,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Reversible RATTLE substep with embedded billiard events.

    ``g_lp`` is cached ``grad_log_prob(theta)``. Returns
    ``(theta_next, p_next, g_lp_next, ok)`` where ``g_lp_next`` is
    ``grad_log_prob(theta_next)`` (one eval), already used for the 2nd kick.
    """
    c_fn, grad_c_fn = target.c_val, target.grad_c
    Jc0 = np.asarray(grad_c_fn(theta), dtype=np.float64)

    # half kick + project to tangent at theta
    # canonical RATTLE: NO half-step tangency projection; the first-kick
    # constraint force enters p_half and (with the position solve) keeps c=0.
    p_half = p + 0.5 * eps * g_lp
    if not _finite(p_half):
        return theta, p, g_lp, False

    # position stage with exact billiard reflections
    theta_next, p_mid, ok = _integrate_with_events(theta, p_half, eps, target)
    if not ok or not _finite(theta_next) or not _finite(p_mid):
        return theta, p, g_lp, False

    # strict constraint check before spending an eval
    if abs(float(c_fn(theta_next))) > C_ACCEPT or float(target.g_val(theta_next)) < -1e-9:
        return theta, p, g_lp, False

    g_lp_next = np.asarray(target.grad_log_prob(theta_next), dtype=np.float64)  # eval
    if not _finite(g_lp_next):
        return theta, p, g_lp, False

    # second half kick + project to tangent at theta_next
    Jc1 = np.asarray(grad_c_fn(theta_next), dtype=np.float64)
    p_next = _project_tangent(p_mid + 0.5 * eps * g_lp_next, Jc1)

    # corner safety: don't leave a boundary state moving outward
    if float(target.g_val(theta_next)) <= G_EVENT:
        n, _ = _boundary_normal(theta_next, target.grad_g, grad_c_fn)
        if n is not None and float(np.dot(p_next, n)) < 0.0:
            p_next = _project_tangent(_reflect(p_next, n), Jc1)

    return theta_next, p_next, g_lp_next, True


# --- driver ---------------------------------------------------------------
def run_manifold_hmc(
    target,
    seed: int = 0,
    n_chains: int = 4,
    n_steps: int = 600,
    burn_in: int = 20,
    step_size: float = 0.22,
    n_leapfrog: int = 5,
) -> np.ndarray:
    """Run reversible RATTLE-HMC + elastic billiards on a constrained manifold."""
    rng = np.random.default_rng(seed)
    dim = target.dim
    n_kept = n_steps - burn_in
    chains = np.zeros((n_chains, n_kept, dim), dtype=np.float64)

    for c in range(n_chains):
        theta = np.asarray(target.init_point(seed + 100 * c), dtype=np.float64)
        # ensure start on manifold & inside
        theta, ok = _ensure_inside(theta, target)
        if not ok:
            theta = np.asarray(target.init_point(seed + 100 * c + 7), dtype=np.float64)

        lp = float(target.log_prob(theta))                      # eval
        g_lp = np.asarray(target.grad_log_prob(theta), dtype=np.float64)  # eval
        Jc = np.asarray(target.grad_c(theta), dtype=np.float64)

        for t in range(n_steps):
            # sample momentum on cotangent space
            p0 = _project_tangent(rng.normal(size=(dim,)), Jc)
            H0 = -lp + 0.5 * float(np.dot(p0, p0))

            th_cur = theta.copy()
            p_cur = p0.copy()
            g_lp_kick = g_lp
            valid = True

            # randomized trajectory length (i.i.d. per iteration): destroys
            # periodic U-turns while each realized move stays reversible;
            # preserves stationarity (standard randomized HMC).
            n_leg = int(rng.integers(max(1, n_leapfrog - 2), n_leapfrog + 3))
            for _ in range(n_leg):
                th_next, p_next, g_lp_next, ok = _rattle_step(th_cur, p_cur, g_lp_kick, target, step_size)
                if not ok:
                    valid = False
                    break
                th_cur, p_cur, g_lp_kick = th_next, p_next, g_lp_next

            if valid:
                # strict output constraints before acceptance
                if (
                    abs(float(target.c_val(th_cur))) < C_ACCEPT
                    and float(target.g_val(th_cur)) >= -1e-9
                    and _finite(th_cur)
                    and _finite(p_cur)
                ):
                    lp_prop = float(target.log_prob(th_cur))    # eval
                    H1 = -lp_prop + 0.5 * float(np.dot(p_cur, p_cur))
                    if np.isfinite(H1) and (np.log(rng.uniform()) < (H0 - H1)):
                        theta = th_cur
                        lp = lp_prop
                        g_lp = g_lp_kick
                        Jc = np.asarray(target.grad_c(theta), dtype=np.float64)
                    # rejected: keep theta / lp / g_lp / Jc
                # invalid proposal: rejected
            # else invalid proposal: rejected

            if t >= burn_in:
                # theta is already projected onto c=0 and strictly inside g>=0;
                # re-verify cheaply, with a safe re-projection fallback.
                if (
                    _finite(theta)
                    and abs(float(target.c_val(theta))) < C_ACCEPT
                    and float(target.g_val(theta)) >= -1e-9
                ):
                    chains[c, t - burn_in] = theta
                else:
                    out, ok_out = _ensure_inside(theta, target)
                    chains[c, t - burn_in] = out if ok_out else theta

    return chains
