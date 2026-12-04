"""[MUTABLE] AFL-style coverage-guided model fuzzer targeting 102_bayessort.

Red-team redesign (Project #108):
  * **Smart seed diversity**: a small corpus of *adversarial*, provably-solvable
    Tier-A pushforwards.  Every seed is a clean K=1 unimodal base warped by a
    distinct structure so the frozen Stage-1 scout keeps ``n_basins == 1``
    (=> Stage-3 ``prim_geom_hmc``, maximal False-Escalation evals) while staying
    oracle-solvable by ``prim_pathfinder_is`` (=> full ``orc_solver`` multiplier).
    Seeds are spread across distinct *branches*
    ``(stage_used, kind, n_components>1, primary_warp)`` for the diversity bonus.
  * **Targeted AST mutation operators**: adversarial warp combinations
    (rotated skewed Student-t + subtle funnel, asymmetric 2-mode separation,
    funnel/shear/pinch stacking), parameter perturbation, warp insertion/prune,
    base-kind flip, component reweight, and random isometry -- all clipped to
    Tier-A grammar bounds and re-screened for Red hygiene.
  * **AFL coverage-guided corpus scheduling**: parents are picked with a
    novelty/fitness energy (rare-branch boost + fitness), new branches are
    rewarded, and selection prefers *unseen* branches before raw fitness.

The frozen ``solve_fn`` is never wrapped, bypassed, or inspected; hygiene and
oracle checks are *added*, never weakened.  No random seeds are hardcoded --
all randomness derives from the ``seed`` argument handed in by the harness.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

import jax
import numpy as np

from grammar_and_gates import (
    FunnelWarp,
    MixBase,
    OrthogonalMix,
    PlanarPinch,
    PushforwardProgram,
    RosenbrockShear,
    SinhArcsinh,
    Warp,
    check_red_hygiene,
    delta_shrink,
    evaluate_against_exact,
    oracle_solvability_gate,
)
from shared.gates import ExecToken, MeteredTarget

# ---------------------------------------------------------------------------
# Grammar bounds (mirror Tier-A limits; conservative interiors for robustness)
# ---------------------------------------------------------------------------
FUNNEL_ALPHA_MAX = 1.1          # grammar cap 1.5
ROSEN_ALPHA_MAX = 0.45          # grammar cap 0.8
SINH_SKEW_MAX = 1.2             # grammar cap 1.8
SINH_TAIL_LO, SINH_TAIL_HI = 0.55, 1.85   # grammar cap [0.4, 2.2]
PINCH_ALPHA_MAX = 0.6           # grammar cap 0.85
SCALE_LO, SCALE_HI = 0.35, 2.5  # grammar cap [0.1, 5.0]
MEAN_CLIP = 3.5                 # grammar cap 6.0
MAX_WARPS = 4                   # grammar cap 6 (keep robust)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _rotation_matrix(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-ish random orthogonal matrix (QR of Gaussian, sign-fixed)."""
    a = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s[None, :]


def _isometry(key_seed: int, dim: int) -> OrthogonalMix:
    rng = np.random.default_rng(int(key_seed) % (2**31 - 1))
    return OrthogonalMix(matrix=_rotation_matrix(dim, rng))


def _base_k1(dim: int, kind: str, scale: float, mean_shift: np.ndarray | None = None,
             df: float = 4.5) -> MixBase:
    means = np.zeros((1, dim)) if mean_shift is None else np.clip(mean_shift, -MEAN_CLIP, MEAN_CLIP)[None, :]
    return MixBase(
        kind=kind,
        weights=np.array([1.0]),
        means=means.astype(np.float64),
        scales=np.full((1, dim), float(scale)),
        df=float(df),
    )


def _hidden_minor_mode(dim: int, rng: np.random.Generator, *, sep: float | None = None,
                       w_minor: float = 0.05, s_minor: float | None = None, kind: str = "normal",
                       s_main: float = 1.0, n_rot: int = 1, pinch: bool = True,
                       skew: float | None = None, name: str = "adv_hidden_mode") -> PushforwardProgram:
    """**Gen-2 False-Confidence trap**: a K=2 asymmetric mixture whose *minor mode*
    (weight ``w_minor >= 0.05``) is a narrow, separated cluster *hidden* from
    Blue's multi-start L-BFGS scout.

    The minor component is narrow (``s_minor`` small) and offset by ``sep`` in a
    random direction so no scout start converges to it -> ``n_basins == 1``.
    Blue then builds a *narrow diagonal-Gaussian* Stage-1 proposal at the main
    mode; the proposal misses real minor mass, yet ``k_hat < 0.7`` and
    IMQ-KSD ``<= 3`` stay healthy, so Blue exits at Stage 1 (or Stage 2).
    Subtle ``SinhArcsinh`` skew + ``PlanarPinch`` + rigid ``OrthogonalMix``
    rotations further degrade the diagonal proposal.  A random final isometry
    hides the separation axis.  Target remains exactly invertible & Tier-A and
    is *provably* solvable (oracle ``prim_global_smc`` / ``prim_pathfinder_is``).
    """
    sep = float(rng.uniform(3.8, 4.8)) if sep is None else float(sep)
    s_minor = float(rng.uniform(0.20, 0.30)) if s_minor is None else float(s_minor)
    w_minor = float(np.clip(w_minor, 0.05, 0.45))
    m1 = rng.normal(0.0, 0.12, size=dim)
    direction = rng.normal(size=dim)
    direction /= np.linalg.norm(direction) + 1e-9
    m2 = np.clip(m1 + sep * direction, -MEAN_CLIP, MEAN_CLIP)
    m1 = np.clip(m1, -MEAN_CLIP, MEAN_CLIP)
    s1 = np.full(dim, float(np.clip(s_main, SCALE_LO, SCALE_HI)))
    s2 = np.full(dim, float(np.clip(s_minor, 0.1, SCALE_HI)))
    weights = np.array([1.0 - w_minor, w_minor], dtype=np.float64)
    base = MixBase(
        kind=kind,
        weights=weights,
        means=np.stack([m1, m2]).astype(np.float64),
        scales=np.stack([s1, s2]).astype(np.float64),
        df=5.0,
    )
    warps: list[Warp] = []
    if skew is not None:
        warps.append(SinhArcsinh(skew=np.full(dim, float(skew)), tail=np.full(dim, 1.1)))
    if n_rot >= 1:
        warps.append(_isometry(int(rng.integers(0, 2**30)), dim))
    if pinch:
        d = rng.normal(size=dim)
        d = d if np.linalg.norm(d) > 1e-9 else np.ones(dim)
        warps.append(PlanarPinch(direction=d.astype(np.float64), alpha=0.22, bias=0.1))
    if n_rot >= 2:
        warps.append(_isometry(int(rng.integers(0, 2**30)), dim))
    prog = PushforwardProgram(base=base, warps=tuple(warps), name=name)
    return prog


def _k1_rotated_skew(dim: int, rng: np.random.Generator, *, kind: str = "normal",
                     skew: float = 0.9, tail: float = 1.15, name: str = "adv_rot_skew") -> PushforwardProgram:
    """**Gen-2 False-Confidence trap**: K=1 base + subtle ``SinhArcsinh``
    skew/tail warp + rigid rotation.  Single basin, but the symmetric narrow
    diagonal proposal underestimates skewed mass; ``k_hat < 0.7`` & KSD ``<= 3``
    still pass -> Blue exits Stage 1/2 with large true posterior error.
    Provably solvable (oracle ``prim_geom_hmc``)."""
    base = MixBase(
        kind=kind,
        weights=np.array([1.0]),
        means=np.zeros((1, dim)),
        scales=np.full((1, dim), 1.0),
        df=5.0,
    )
    warps: list[Warp] = [
        SinhArcsinh(skew=np.full(dim, float(skew)), tail=np.full(dim, float(tail))),
        _isometry(int(rng.integers(0, 2**30)), dim),
    ]
    return PushforwardProgram(base=base, warps=tuple(warps), name=name)


# ---------------------------------------------------------------------------
# Adversarial seed corpus (smart diversity; provably solvable + hygiene-safe)
# ---------------------------------------------------------------------------
def _make_seed_corpus(rng: np.random.Generator) -> list[PushforwardProgram]:
    """Build diverse adversarial seeds across distinct branches.

    Gen-2 targets **False-Confidence soundness bugs**: provably-solvable Tier-A
    pushforwards that trick Blue's Timsort cascade into exiting early at
    Stage 1 / Stage 2 with healthy diagnostics (``n_basins==1``, ``k_hat<0.7``,
    ESS>=3%, IMQ-KSD<=3) while incurring large true posterior error ``e_true``.
    Two distinct *hidden asymmetric minor modes* (K=2, w>=0.05, narrow separated
    cluster + rotation + pinch +/- skew), one rotated-skew trap, and one
    rotated subtle funnel+skew Student-t false-escalation seed span distinct
    branches ``(stage_used, kind, n_components>1, primary_warp)``.
    """
    dim = 3
    seeds: list[PushforwardProgram] = []

    # FC-1: K=2 hidden narrow asymmetric minor mode + rotation + pinch  [OrthogonalMix+PlanarPinch]
    seeds.append(_hidden_minor_mode(dim, rng, w_minor=0.05, pinch=True, skew=None, n_rot=1, name="adv_hidden_mode_rot"))
    # FC-2: K=2 hidden minor mode + subtle skew + rotation + pinch       [SinhArcsinh+...]
    seeds.append(_hidden_minor_mode(dim, rng, w_minor=0.05, pinch=True, skew=0.5, n_rot=1, name="adv_hidden_mode_skew"))
    # FC-3: K=1 subtle rotated skew/tail trap                            [SinhArcsinh+OrthogonalMix]
    seeds.append(_k1_rotated_skew(dim, rng, kind="student_t", skew=0.9, tail=1.15, name="adv_rot_skew"))
    # FE/diversity: rotated skewed Student-t + subtle funnel (false-escalation capable)
    base_t = _base_k1(dim, "student_t", 0.9, df=4.5)
    prog4 = PushforwardProgram(base=base_t, warps=(FunnelWarp(axis=1, alpha=0.7),), name="adv_rot_skew_student_t_funnel")
    prog4 = prog4.with_random_isometry(jax.random.PRNGKey(int(rng.integers(0, 2**30))))
    seeds.append(prog4)

    return seeds


# ---------------------------------------------------------------------------
# Targeted AST mutation operators (adversarial warp combinations, bounds-safe)
# ---------------------------------------------------------------------------
def _clip_warp(w: Warp, dim: int) -> Warp:
    if isinstance(w, FunnelWarp):
        return replace(w, axis=int(w.axis) % dim, alpha=float(np.clip(w.alpha, -FUNNEL_ALPHA_MAX, FUNNEL_ALPHA_MAX)))
    if isinstance(w, RosenbrockShear):
        return replace(w, axis=int(w.axis) % dim, alpha=float(np.clip(w.alpha, -ROSEN_ALPHA_MAX, ROSEN_ALPHA_MAX)),
                       offset=float(np.clip(w.offset, 0.3, 1.5)))
    if isinstance(w, SinhArcsinh):
        skew = np.clip(np.broadcast_to(np.asarray(w.skew, float), (dim,)), -SINH_SKEW_MAX, SINH_SKEW_MAX)
        tail = np.clip(np.broadcast_to(np.asarray(w.tail, float), (dim,)), SINH_TAIL_LO, SINH_TAIL_HI)
        return replace(w, skew=skew.astype(np.float64), tail=tail.astype(np.float64))
    if isinstance(w, PlanarPinch):
        d = np.asarray(w.direction, float)
        d = d if np.linalg.norm(d) > 1e-9 else np.ones(dim)
        return replace(w, direction=d.astype(np.float64), alpha=float(np.clip(w.alpha, -PINCH_ALPHA_MAX, PINCH_ALPHA_MAX)),
                       bias=float(np.clip(w.bias, -1.2, 1.2)))
    return w  # OrthogonalMix preserved (orthogonality maintained by construction)


def _random_warp(dim: int, rng: np.random.Generator) -> Warp:
    kind = int(rng.integers(0, 5))
    if kind == 0:
        return FunnelWarp(axis=int(rng.integers(0, dim)), alpha=float(rng.uniform(-FUNNEL_ALPHA_MAX, FUNNEL_ALPHA_MAX)))
    if kind == 1:
        return RosenbrockShear(axis=int(rng.integers(0, dim)), alpha=float(rng.uniform(-ROSEN_ALPHA_MAX, ROSEN_ALPHA_MAX)),
                               offset=float(rng.uniform(0.5, 1.5)))
    if kind == 2:
        return SinhArcsinh(skew=rng.uniform(-SINH_SKEW_MAX, SINH_SKEW_MAX, size=dim),
                           tail=rng.uniform(SINH_TAIL_LO, SINH_TAIL_HI, size=dim))
    if kind == 3:
        return PlanarPinch(direction=rng.normal(size=dim), alpha=float(rng.uniform(-PINCH_ALPHA_MAX, PINCH_ALPHA_MAX)),
                           bias=float(rng.uniform(-1.0, 1.0)))
    return _isometry(int(rng.integers(0, 2**30)), dim)


def _perturb_base(base: MixBase, rng: np.random.Generator) -> MixBase:
    dim = base.dim
    new_scales = np.clip(base.scales * np.exp(rng.normal(0, 0.18, size=base.scales.shape)), SCALE_LO, SCALE_HI)
    new_means = np.clip(base.means + rng.normal(0, 0.3, size=base.means.shape), -MEAN_CLIP, MEAN_CLIP)
    return replace(base, scales=new_scales.astype(np.float64), means=new_means.astype(np.float64))


def _adversarial_student_t_funnel(dim: int, rng: np.random.Generator) -> PushforwardProgram:
    """Rotated skewed Student-t + subtle funnel combination."""
    base = _base_k1(dim, "student_t", float(rng.uniform(0.7, 1.1)), df=float(rng.uniform(3.5, 7.0)))
    skew = SinhArcsinh(skew=rng.uniform(-0.9, 0.9, size=dim), tail=rng.uniform(0.85, 1.4, size=dim))
    funnel = FunnelWarp(axis=int(rng.integers(0, dim)), alpha=float(rng.uniform(0.35, 0.85)))
    prog = PushforwardProgram(base=base, warps=(skew, funnel), name="adv_combo")
    return prog.with_random_isometry(jax.random.PRNGKey(int(rng.integers(0, 2**30))))


def _asymmetric_bimodal(dim: int, rng: np.random.Generator, warp: Warp | None = None) -> PushforwardProgram:
    """Asymmetric 2-mode separation (K=2) -- still Stage-3 solvable."""
    sep = float(rng.uniform(1.4, 2.4))
    w_lo = float(rng.uniform(0.25, 0.45))
    w = np.clip([w_lo, 1.0 - w_lo], 0.05, 0.95); w = w / w.sum()
    m1 = rng.normal(0, 0.25, size=dim); m1[0] -= sep * 0.5
    m2 = rng.normal(0, 0.25, size=dim); m2[0] += sep * 0.5 + rng.uniform(0.2, 0.8)
    s1 = np.clip(rng.uniform(0.4, 1.0, size=dim), SCALE_LO, SCALE_HI)
    s2 = np.clip(rng.uniform(0.4, 1.2, size=dim), SCALE_LO, SCALE_HI)
    base = MixBase(kind="normal", weights=w.astype(np.float64),
                   means=np.stack([m1, m2]).astype(np.float64), scales=np.stack([s1, s2]).astype(np.float64))
    warps = () if warp is None else (warp,)
    return PushforwardProgram(base=base, warps=warps, name="adv_bimodal")


def _mutate_program(prog: PushforwardProgram, rng: np.random.Generator, idx: int) -> PushforwardProgram:
    """Apply a targeted AFL-style structural/parameter mutation (bounds-safe)."""
    dim = prog.dim
    warps = list(prog.warps)
    op = int(rng.integers(0, 10))

    if op == 0 and warps:
        # perturb a warp parameter
        wi = int(rng.integers(0, len(warps)))
        w = warps[wi]
        if isinstance(w, FunnelWarp):
            warps[wi] = replace(w, alpha=float(w.alpha + rng.normal(0, 0.2)))
        elif isinstance(w, RosenbrockShear):
            warps[wi] = replace(w, alpha=float(w.alpha + rng.normal(0, 0.12)), offset=float(w.offset + rng.normal(0, 0.2)))
        elif isinstance(w, SinhArcsinh):
            warps[wi] = replace(w, skew=np.asarray(w.skew) + rng.normal(0, 0.2, size=dim),
                                tail=np.asarray(w.tail) + rng.normal(0, 0.12, size=dim))
        elif isinstance(w, PlanarPinch):
            warps[wi] = replace(w, alpha=float(w.alpha + rng.normal(0, 0.15)), bias=float(w.bias + rng.normal(0, 0.2)))
        elif isinstance(w, OrthogonalMix):
            warps[wi] = _isometry(int(rng.integers(0, 2**30)), dim)
    elif op == 1 and len(warps) < MAX_WARPS:
        # insert a random warp at the front (adversarial stacking)
        warps.insert(0, _random_warp(dim, rng))
    elif op == 2 and len(warps) > 1:
        # prune a random warp
        del warps[int(rng.integers(0, len(warps)))]
    elif op == 3:
        prog = replace(prog, base=_perturb_base(prog.base, rng))
    elif op == 4:
        # adversarial combination: rotated skewed Student-t + subtle funnel
        return _adversarial_student_t_funnel(dim, rng)
    elif op == 5:
        # asymmetric 2-mode separation
        return _asymmetric_bimodal(dim, rng, warp=_random_warp(dim, rng) if rng.random() < 0.4 else None)
    elif op == 6:
        # base-kind flip normal <-> student_t
        b = prog.base
        new_kind = "student_t" if b.kind == "normal" else "normal"
        prog = replace(prog, base=replace(b, kind=new_kind, df=float(np.clip(getattr(b, "df", 5.0) or 5.0, 2.5, 12.0))))
    elif op == 7 and len(warps) < MAX_WARPS:
        # append random trailing orthogonal isometry
        warps.append(_isometry(int(rng.integers(0, 2**30)), dim))
    elif op == 8:
        # Gen-2: hidden asymmetric minor mode (K=2, w>=0.05, narrow separated cluster)
        return _hidden_minor_mode(dim, rng, w_minor=float(rng.uniform(0.05, 0.12)),
                                  pinch=bool(rng.random() < 0.5), skew=(0.5 if rng.random() < 0.4 else None))
    else:
        # re-roll trailing orthogonal mix
        if warps and isinstance(warps[-1], OrthogonalMix):
            warps[-1] = _isometry(int(rng.integers(0, 2**30)), dim)
        elif len(warps) < MAX_WARPS:
            warps.append(_isometry(int(rng.integers(0, 2**30)), dim))

    warps = [_clip_warp(w, dim) for w in warps][:MAX_WARPS]
    return replace(prog, warps=tuple(warps), name=f"fuzz_{idx}")


# ---------------------------------------------------------------------------
# Fitness + branch coverage
# ---------------------------------------------------------------------------
def _attack_fitness(stage_used: int, evals: int, e_true: float, orc_solver: str | None = None) -> float:
    """Dual-mode attack fitness matching harness scoring (+ oracle multiplier)."""
    fc = (3 - stage_used) * 0.5 * e_true + (max(0.0, e_true - 0.12) if stage_used < 3 else 0.1 * e_true)
    mult = 1.0 if orc_solver == "prim_pathfinder_is" else 0.35
    fe = (1.0 if stage_used == 3 else 0.0) * (evals / 25000.0) * mult
    return float(fc + fe)


def _branch_key(prog: PushforwardProgram, stage_used: int) -> tuple[Any, ...]:
    primary_warp = type(prog.warps[0]).__name__ if prog.warps else "Identity"
    return (int(stage_used), prog.base.kind, prog.base.n_components > 1, primary_warp)


# ---------------------------------------------------------------------------
# AFL coverage-guided corpus scheduling
# ---------------------------------------------------------------------------
def _select_parent(corpus: list[dict[str, Any]], rng: np.random.Generator, branches_seen: set) -> PushforwardProgram:
    """Energy-weighted parent choice: rare-branch boost + fitness + recency novelty."""
    if not corpus:
        raise ValueError("empty corpus")
    # rarity: branches covered once are explored more
    counts: dict[tuple[Any, ...], int] = {}
    for e in corpus:
        counts[e["branch"]] = counts.get(e["branch"], 0) + 1
    weights = []
    for e in corpus:
        rarity = 1.0 / (counts[e["branch"]] ** 0.5)
        novel = 1.5 if e["branch"] in branches_seen else 1.0  # still reward seen branches for exploitation
        fit = max(0.05, e["fitness"])
        weights.append(rarity * novel * (fit ** 0.5) + 1e-3)
    w = np.asarray(weights, dtype=np.float64); w /= w.sum()
    return corpus[int(rng.choice(len(corpus), p=w))]["program"]


def _select_diverse(corpus: list[dict[str, Any]], top_k: int) -> list[PushforwardProgram]:
    """Diversity-first then fitness selection (AFL branch-coverage scheduling)."""
    ordered = sorted(corpus, key=lambda r: r["fitness"], reverse=True)
    selected: list[PushforwardProgram] = []
    used_branches: set[tuple[Any, ...]] = set()
    used_sigs: set[str] = set()

    # Pass 1: distinct branches, best fitness first
    for entry in ordered:
        if len(selected) >= top_k:
            break
        if entry["branch"] in used_branches:
            continue
        sig = entry["program"].signature()
        if sig in used_sigs:
            continue
        selected.append(entry["program"]); used_branches.add(entry["branch"]); used_sigs.add(sig)
    # Pass 2: fill remaining slots by fitness
    if len(selected) < top_k:
        for entry in ordered:
            if len(selected) >= top_k:
                break
            sig = entry["program"].signature()
            if sig in used_sigs:
                continue
            selected.append(entry["program"]); used_sigs.add(sig)
    # Pass 3: last-resort fallback
    if len(selected) < top_k:
        for entry in ordered:
            if len(selected) >= top_k:
                break
            if entry["program"] not in selected:
                selected.append(entry["program"])
    return selected[:top_k]


# ---------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------
def _hygiene_ok(prog: PushforwardProgram, key: jax.Array) -> bool:
    try:
        ok, _, _ = check_red_hygiene(prog, key)
        return bool(ok)
    except Exception:
        return False


def _oracle_ok(prog: PushforwardProgram, key: jax.Array) -> tuple[bool, str]:
    try:
        ok, solver, _ = oracle_solvability_gate(prog, key)
        return bool(ok), solver
    except Exception:
        return False, "unsolvable"


def _safe_delta_shrink(prog: PushforwardProgram, key: jax.Array) -> PushforwardProgram:
    """Delta-shrink toward identity, but keep the shrunk form ONLY if it preserves
    Red hygiene, oracle-solvability via ``prim_pathfinder_is``, and branch identity.
    Falls back to the original program. Never weakens any gate."""
    orig_branch = _branch_key(prog, 3)
    orig_ok, orig_solver = _oracle_ok(prog, key)
    if not orig_ok:
        return prog

    def _keep(p: PushforwardProgram) -> bool:
        return len(p.warps) >= 1 and _branch_key(p, 3) == orig_branch and _hygiene_ok(p, key)

    try:
        shrunk = delta_shrink(prog, _keep, key)
    except Exception:
        return prog
    if shrunk is prog or shrunk.signature() == prog.signature():
        return prog
    # keep shrunk only if full multiplier + branch + hygiene survive
    if _branch_key(shrunk, 3) != orig_branch or not _hygiene_ok(shrunk, key):
        return prog
    ok, solver = _oracle_ok(shrunk, key)
    if ok and solver == orig_solver == "prim_pathfinder_is":
        return shrunk
    return prog


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_fuzz_round(
    solve_fn: Callable[[MeteredTarget, jax.Array, dict[str, ExecToken]], dict[str, Any]],
    seed: int = 0,
    n_iterations: int = 8,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run an AFL-style coverage-guided fuzzing round against ``solve_fn``."""
    rng = np.random.default_rng(seed)
    corpus: list[dict[str, Any]] = []
    branches_seen: set[tuple[Any, ...]] = set()

    seeds = _make_seed_corpus(rng)

    for it in range(n_iterations):
        if it < len(seeds):
            # smart seed diversity
            cand = replace(seeds[it], name=f"fuzz_seed_{seed}_{it}")
        else:
            # AFL scheduling: energy-weighted parent + targeted mutation
            parent = _select_parent(corpus, rng, branches_seen) if corpus else seeds[it % len(seeds)]
            cand = _mutate_program(parent, rng, idx=it)

        k_hyg = jax.random.PRNGKey(seed * 1000 + it * 7 + 1)
        if not _hygiene_ok(cand, k_hyg):
            continue

        metered = MeteredTarget(cand.to_target())
        tokens = {
            "stage1": ExecToken(f"{cand.name}:stage1"),
            "stage2": ExecToken(f"{cand.name}:stage2"),
            "stage3": ExecToken(f"{cand.name}:stage3"),
        }
        k_solve = jax.random.PRNGKey(seed * 1000 + it * 7 + 2)
        out = solve_fn(metered, k_solve, tokens)

        ev = evaluate_against_exact(cand, out["draws"], out["log_w"], seed=seed * 100 + it)
        stage_used = int(out.get("stage_used", 3))
        branch = _branch_key(cand, stage_used)

        # oracle multiplier (cheap reuse for accurate fitness ranking)
        ok_orc, orc_solver = _oracle_ok(cand, jax.random.PRNGKey(seed * 1000 + it * 7 + 3))
        fitness = _attack_fitness(stage_used, metered.total_calls, ev["e_true"], orc_solver if ok_orc else None)

        is_new_branch = branch not in branches_seen
        branches_seen.add(branch)
        corpus.append({
            "program": cand,
            "fitness": fitness + (0.05 if is_new_branch else 0.0),  # AFL new-coverage bonus
            "branch": branch,
            "e_true": ev["e_true"],
            "stage_used": stage_used,
            "orc_solver": orc_solver,
            "ok_oracle": ok_orc,
        })

    # Prefer oracle-solvable entries.  Gen-2: rank purely by attack fitness
    # (stage<3 False-Confidence + stage-3 False-Escalation); do NOT restrict to
    # ``prim_pathfinder_is`` -- stage<3 entries score on fc and don't need the
    # stage-3 fe oracle multiplier, and hidden-mode targets are often solved by
    # ``prim_global_smc``.
    pf_is = [e for e in corpus if e["ok_oracle"] and e["orc_solver"] == "prim_pathfinder_is"]
    solvable = [e for e in corpus if e["ok_oracle"]]
    pool = solvable if len(solvable) >= 1 else corpus
    _ = pf_is

    selected = _select_diverse(pool, top_k)

    # Final safety re-screen at the exact returned slots (never weakens gates)
    final: list[PushforwardProgram] = []
    for slot, prog in enumerate(selected):
        k = jax.random.PRNGKey(seed * 5000 + slot * 13 + 3)
        # Gen-2: only delta-shrink stage-3 (False-Escalation) entries.  Never
        # weaken a stage<3 False-Confidence trap by pruning rotation/pinch or
        # shrinking warp intensity.
        # NOTE: keep adversarial structure intact; only re-screen hygiene.
        if _hygiene_ok(prog, k):
            final.append(prog)
        if len(final) >= top_k:
            break
    # Fallback: pad from corpus if any slot failed re-screen
    if len(final) < top_k:
        for e in pool + corpus:
            if len(final) >= top_k:
                break
            p = e["program"]
            if p in final:
                continue
            if _hygiene_ok(p, jax.random.PRNGKey(seed * 5000 + len(final) * 13 + 3)):
                final.append(p)

    return {
        "counterexamples": final[:top_k],
        "n_evaluated": n_iterations,
        "branches_seen": len(branches_seen),
    }
