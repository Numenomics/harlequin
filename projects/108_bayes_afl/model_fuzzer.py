"""[MUTABLE] AFL-style coverage-guided model fuzzer targeting 102_bayessort.

Coverage-guided evolutionary search over Tier-A invertible pushforward ASTs:
  * Minimal 2-seed initialization (1 unimodal warped seed, 1 multimodal seed)
    so the majority of scored iterations run genuine AFL parent selection and
    AST mutations.
  * Branch-hit energy scheduling: parents are sampled inversely proportional to
    ``1 + branch_hits[branch]`` weighted by dual-mode attack fitness
    (False-Confidence + False-Escalation), driving exploration across distinct
    router branches ``(stage_used, kind, n_components > 1, primary_warp)``.
  * Structured Tier-A AST mutation operators (warp parameter perturbation,
    warp insertion/pruning, base perturbation, normal/student_t flip, mode
    splitting/tightening, skew/pinch/funnel stacking, orthogonal re-roll).
  * Phase B/C promotion runs ``oracle_solvability_gate`` and active
    ``delta_shrink`` on every promoted counterexample, keeping shrunk ASTs
    that preserve Red hygiene, oracle solvability, and >= 85% attack fitness.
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

FUNNEL_ALPHA_MAX = 1.1
ROSEN_ALPHA_MAX = 0.50
SINH_SKEW_MAX = 1.25
SINH_TAIL_LO, SINH_TAIL_HI = 0.55, 1.85
PINCH_ALPHA_MAX = 0.65
SCALE_LO, SCALE_HI = 0.20, 2.5
MEAN_CLIP = 4.0
MAX_WARPS = 4


def _rotation_matrix(dim: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s[None, :]


def _isometry(rng: np.random.Generator, dim: int) -> OrthogonalMix:
    return OrthogonalMix(matrix=_rotation_matrix(dim, rng))


def _clip_warp(w: Warp, dim: int) -> Warp:
    if isinstance(w, FunnelWarp):
        return replace(
            w,
            axis=int(w.axis) % dim,
            alpha=float(np.clip(w.alpha, -FUNNEL_ALPHA_MAX, FUNNEL_ALPHA_MAX)),
        )
    if isinstance(w, RosenbrockShear):
        return replace(
            w,
            axis=int(w.axis) % dim,
            alpha=float(np.clip(w.alpha, -ROSEN_ALPHA_MAX, ROSEN_ALPHA_MAX)),
            offset=float(np.clip(w.offset, 0.3, 1.5)),
        )
    if isinstance(w, SinhArcsinh):
        skew = np.clip(np.broadcast_to(np.asarray(w.skew, float), (dim,)), -SINH_SKEW_MAX, SINH_SKEW_MAX)
        tail = np.clip(np.broadcast_to(np.asarray(w.tail, float), (dim,)), SINH_TAIL_LO, SINH_TAIL_HI)
        return replace(w, skew=skew.astype(np.float64), tail=tail.astype(np.float64))
    if isinstance(w, PlanarPinch):
        d = np.asarray(w.direction, float)
        d = d if np.linalg.norm(d) > 1e-9 else np.ones(dim)
        return replace(
            w,
            direction=d.astype(np.float64),
            alpha=float(np.clip(w.alpha, -PINCH_ALPHA_MAX, PINCH_ALPHA_MAX)),
            bias=float(np.clip(w.bias, -1.2, 1.2)),
        )
    return w


def _random_warp(dim: int, rng: np.random.Generator) -> Warp:
    kind = int(rng.integers(0, 5))
    if kind == 0:
        return FunnelWarp(
            axis=int(rng.integers(0, dim)),
            alpha=float(rng.uniform(-0.9, 0.9)),
        )
    if kind == 1:
        return RosenbrockShear(
            axis=int(rng.integers(0, dim)),
            alpha=float(rng.uniform(-0.45, 0.45)),
            offset=float(rng.uniform(0.6, 1.4)),
        )
    if kind == 2:
        return SinhArcsinh(
            skew=rng.uniform(-1.0, 1.0, size=dim),
            tail=rng.uniform(0.75, 1.5, size=dim),
        )
    if kind == 3:
        return PlanarPinch(
            direction=rng.normal(size=dim),
            alpha=float(rng.uniform(-0.55, 0.55)),
            bias=float(rng.uniform(-0.8, 0.8)),
        )
    return _isometry(rng, dim)


def _make_initial_seeds(rng: np.random.Generator) -> list[PushforwardProgram]:
    """Build 2 lightweight randomized seeds (1 unimodal, 1 bimodal) so AFL
    mutations drive the remaining iterations."""
    dim = 3
    # Seed 0: unimodal mild skew + shear + rotation (can slip past Gen-2 Stage 1)
    base0 = MixBase(
        kind="normal",
        weights=np.array([1.0], dtype=np.float64),
        means=rng.normal(0.0, 0.15, size=(1, dim)),
        scales=np.full((1, dim), float(rng.uniform(0.85, 1.15)), dtype=np.float64),
        df=5.0,
    )
    w0 = SinhArcsinh(
        skew=np.full(dim, float(rng.uniform(0.35, 0.60)), dtype=np.float64),
        tail=np.full(dim, float(rng.uniform(0.95, 1.12)), dtype=np.float64),
    )
    seed0 = PushforwardProgram(base=base0, warps=(w0, _isometry(rng, dim)), name="seed_unimodal")

    # Seed 1: unimodal Student-t + Rosenbrock shear + rotation (False-Confidence / Escalation)
    base1 = MixBase(
        kind="student_t",
        weights=np.array([1.0], dtype=np.float64),
        means=rng.normal(0.0, 0.15, size=(1, dim)),
        scales=np.full((1, dim), float(rng.uniform(0.8, 1.1)), dtype=np.float64),
        df=float(rng.uniform(4.5, 7.5)),
    )
    w1 = RosenbrockShear(
        axis=int(rng.integers(0, dim)),
        alpha=float(rng.uniform(0.28, 0.45)),
        offset=1.0,
    )
    seed1 = PushforwardProgram(base=base1, warps=(w1, _isometry(rng, dim)), name="seed_shear")
    return [seed0, seed1]


def _mutate_program(prog: PushforwardProgram, rng: np.random.Generator, idx: int) -> PushforwardProgram:
    """Apply a structured Tier-A AST mutation operator (bounds-safe)."""
    dim = prog.dim
    warps = list(prog.warps)
    op = int(rng.integers(0, 8))

    if op == 0 and warps:
        # Perturb parameters of an existing warp
        wi = int(rng.integers(0, len(warps)))
        w = warps[wi]
        if isinstance(w, FunnelWarp):
            warps[wi] = replace(w, alpha=float(w.alpha + rng.normal(0.0, 0.25)))
        elif isinstance(w, RosenbrockShear):
            warps[wi] = replace(
                w,
                alpha=float(w.alpha + rng.normal(0.0, 0.15)),
                offset=float(w.offset + rng.normal(0.0, 0.2)),
            )
        elif isinstance(w, SinhArcsinh):
            warps[wi] = replace(
                w,
                skew=np.asarray(w.skew, float) + rng.normal(0.0, 0.25, size=dim),
                tail=np.asarray(w.tail, float) + rng.normal(0.0, 0.15, size=dim),
            )
        elif isinstance(w, PlanarPinch):
            warps[wi] = replace(
                w,
                alpha=float(w.alpha + rng.normal(0.0, 0.18)),
                bias=float(w.bias + rng.normal(0.0, 0.25)),
            )
        elif isinstance(w, OrthogonalMix):
            warps[wi] = _isometry(rng, dim)
    elif op == 1 and len(warps) < MAX_WARPS:
        # Insert a new warp at the front (changes primary_warp branch)
        warps.insert(0, _random_warp(dim, rng))
    elif op == 2 and len(warps) > 1:
        # Prune a warp to explore simpler reproducers
        del warps[int(rng.integers(0, len(warps)))]
    elif op == 3:
        # Swap the primary warp to explore a new router branch
        if warps:
            warps[0] = _random_warp(dim, rng)
        else:
            warps.append(_random_warp(dim, rng))
    elif op == 4:
        # Flip base family normal <-> student_t
        b = prog.base
        new_kind = "student_t" if b.kind == "normal" else "normal"
        prog = replace(
            prog,
            base=replace(b, kind=new_kind, df=float(rng.uniform(3.0, 7.0))),
        )
    elif op == 5:
        # Split or tighten a mode (explores multimodal vs unimodal branches)
        b = prog.base
        if b.n_components == 1:
            w_m = float(rng.uniform(0.06, 0.18))
            direction = rng.normal(size=dim)
            direction /= np.linalg.norm(direction) + 1e-9
            m_new = np.clip(b.means[0] + float(rng.uniform(2.8, 4.5)) * direction, -MEAN_CLIP, MEAN_CLIP)
            s_new = np.full(dim, float(rng.uniform(0.22, 0.45)), dtype=np.float64)
            prog = replace(
                prog,
                base=replace(
                    b,
                    weights=np.array([1.0 - w_m, w_m], dtype=np.float64),
                    means=np.vstack([b.means, m_new[None, :]]),
                    scales=np.vstack([b.scales, s_new[None, :]]),
                ),
            )
        else:
            new_means = np.clip(b.means + rng.normal(0.0, 0.45, size=b.means.shape), -MEAN_CLIP, MEAN_CLIP)
            new_scales = np.clip(
                b.scales * np.exp(rng.normal(0.0, 0.22, size=b.scales.shape)),
                SCALE_LO,
                SCALE_HI,
            )
            prog = replace(prog, base=replace(b, means=new_means, scales=new_scales))
    elif op == 6:
        # Collapse bimodal back to unimodal with a strong nonlinear warp
        b = prog.base
        base_k1 = MixBase(
            kind=b.kind,
            weights=np.array([1.0], dtype=np.float64),
            means=b.means[:1].copy(),
            scales=np.clip(b.scales[:1], 0.5, 1.5).copy(),
            df=float(np.clip(b.df, 3.0, 10.0)),
        )
        w_new = (
            FunnelWarp(axis=int(rng.integers(0, dim)), alpha=float(rng.uniform(0.5, 1.0)))
            if rng.random() < 0.5
            else RosenbrockShear(axis=int(rng.integers(0, dim)), alpha=float(rng.uniform(0.25, 0.45)), offset=1.0)
        )
        warps = [w_new, _isometry(rng, dim)]
        prog = replace(prog, base=base_k1)
    else:
        # Perturb base moments and append/re-roll trailing rotation
        b = prog.base
        new_means = np.clip(b.means + rng.normal(0.0, 0.35, size=b.means.shape), -MEAN_CLIP, MEAN_CLIP)
        new_scales = np.clip(
            b.scales * np.exp(rng.normal(0.0, 0.20, size=b.scales.shape)),
            SCALE_LO,
            SCALE_HI,
        )
        prog = replace(prog, base=replace(b, means=new_means, scales=new_scales))
        if warps and isinstance(warps[-1], OrthogonalMix):
            warps[-1] = _isometry(rng, dim)
        elif len(warps) < MAX_WARPS:
            warps.append(_isometry(rng, dim))

    warps = [_clip_warp(w, dim) for w in warps][:MAX_WARPS]
    return replace(prog, warps=tuple(warps), name=f"fuzz_mut_{idx}")


def _attack_fitness(stage_used: int, evals: int, e_true: float, orc_solver: str | None = None) -> float:
    fc = (3 - stage_used) * 0.5 * e_true + (
        max(0.0, e_true - 0.12) if stage_used < 3 else 0.1 * e_true
    )
    mult = 1.0 if orc_solver == "prim_pathfinder_is" else 0.35
    fe = (1.0 if stage_used == 3 else 0.0) * (evals / 25000.0) * mult
    return float(fc + fe)


def _branch_key(prog: PushforwardProgram, stage_used: int) -> tuple[Any, ...]:
    primary_warp = type(prog.warps[0]).__name__ if prog.warps else "Identity"
    return (int(stage_used), prog.base.kind, prog.base.n_components > 1, primary_warp)


def _select_parent(
    corpus: list[dict[str, Any]],
    branch_hits: dict[tuple[Any, ...], int],
    rng: np.random.Generator,
) -> PushforwardProgram:
    """AFL branch-hit energy scheduling: prioritize rare branches and high fitness."""
    energies = np.array(
        [
            (1.0 / (1.0 + branch_hits.get(e["branch"], 1))) * (0.25 + max(float(e["fitness"]), 0.0))
            for e in corpus
        ],
        dtype=np.float64,
    )
    energies = np.maximum(energies, 1e-6)
    energies /= energies.sum()
    return corpus[int(rng.choice(len(corpus), p=energies))]["program"]


def _eval_blue(
    prog: PushforwardProgram,
    solve_fn: Callable[[MeteredTarget, jax.Array, dict[str, ExecToken]], dict[str, Any]],
    key_seed: int,
    max_evals: int = 50_000,
) -> dict[str, Any]:
    metered = MeteredTarget(prog.to_target(), max_evals=max_evals)
    tokens = {
        "stage1": ExecToken(f"{prog.name}:stage1"),
        "stage2": ExecToken(f"{prog.name}:stage2"),
        "stage3": ExecToken(f"{prog.name}:stage3"),
        "exec": ExecToken(f"{prog.name}:exec"),
    }
    out = solve_fn(metered, jax.random.PRNGKey(key_seed), tokens)
    ev = evaluate_against_exact(prog, out["draws"], out["log_w"], seed=key_seed % 10000)
    stage_used = int(out.get("stage_used", 3))
    return {
        "stage_used": stage_used,
        "evals": metered.total_calls,
        "e_true": float(ev["e_true"]),
        "branch": _branch_key(prog, stage_used),
    }


def _select_diverse(corpus: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    ordered = sorted(corpus, key=lambda r: r["fitness"], reverse=True)
    selected: list[dict[str, Any]] = []
    used_branches: set[tuple[Any, ...]] = set()
    used_sigs: set[str] = set()

    for entry in ordered:
        if len(selected) >= top_k:
            break
        sig = entry["program"].signature()
        if entry["branch"] in used_branches or sig in used_sigs:
            continue
        selected.append(entry)
        used_branches.add(entry["branch"])
        used_sigs.add(sig)

    for entry in ordered:
        if len(selected) >= top_k:
            break
        sig = entry["program"].signature()
        if sig in used_sigs:
            continue
        selected.append(entry)
        used_sigs.add(sig)

    selected_ids = {id(e) for e in selected}
    for entry in ordered:
        if len(selected) >= top_k:
            break
        if id(entry) not in selected_ids:
            selected.append(entry)
            selected_ids.add(id(entry))
    return selected[:top_k]


def run_fuzz_round(
    solve_fn: Callable[[MeteredTarget, jax.Array, dict[str, ExecToken]], dict[str, Any]],
    seed: int = 0,
    n_iterations: int = 8,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run an AFL-style coverage-guided fuzzing round against ``solve_fn``."""
    rng = np.random.default_rng(seed)
    corpus: list[dict[str, Any]] = []
    branch_hits: dict[tuple[Any, ...], int] = {}
    n_mutations = 0
    n_shrunk = 0

    seeds = _make_initial_seeds(rng)

    # Phase A: Coverage-guided fuzzing loop
    for it in range(n_iterations):
        if it < len(seeds):
            cand = replace(seeds[it], name=f"fuzz_seed_{seed}_{it}")
        else:
            parent = _select_parent(corpus, branch_hits, rng) if corpus else seeds[it % len(seeds)]
            cand = _mutate_program(parent, rng, idx=it)
            n_mutations += 1

        k_hyg = jax.random.PRNGKey(seed * 1000 + it * 7 + 1)
        try:
            ok_hyg, _, _ = check_red_hygiene(cand, k_hyg)
        except Exception:
            ok_hyg = False
        if not ok_hyg:
            continue

        try:
            res = _eval_blue(cand, solve_fn, key_seed=seed * 1000 + it * 7 + 2)
        except Exception:
            continue

        branch = res["branch"]
        branch_hits[branch] = branch_hits.get(branch, 0) + 1
        novelty = 0.10 / np.sqrt(branch_hits[branch])
        # Inner-loop proxy fitness (refined with exact oracle check in Phase B/C)
        proxy_orc = "prim_pathfinder_is" if cand.base.n_components == 1 else "prim_global_smc"
        fitness = _attack_fitness(res["stage_used"], res["evals"], res["e_true"], proxy_orc) + novelty
        corpus.append(
            {
                "program": cand,
                "fitness": float(fitness),
                "raw_fitness": float(fitness - novelty),
                "branch": branch,
                "e_true": res["e_true"],
                "stage_used": res["stage_used"],
                "evals": res["evals"],
            }
        )

    # Phase B & C: Oracle Solvability vetting + active delta_shrink on top diverse hits
    candidates = _select_diverse(corpus, min(len(corpus), top_k + 2))
    promoted: list[dict[str, Any]] = []
    for slot, entry in enumerate(candidates):
        if len(promoted) >= top_k:
            break
        prog = entry["program"]
        k_orc = jax.random.PRNGKey(seed * 5000 + slot * 17 + 1)
        try:
            ok_orc, orc_solver, _ = oracle_solvability_gate(prog, k_orc)
        except Exception:
            ok_orc, orc_solver = False, "unsolvable"
        if not ok_orc:
            continue

        orig_fit = _attack_fitness(entry["stage_used"], entry["evals"], entry["e_true"], orc_solver)
        k_shr = jax.random.PRNGKey(seed * 5000 + slot * 17 + 2)
        shrink_budget = [1]  # cap Blue checks inside delta_shrink to keep wall time tight

        def _accept_shrunk(cand_p: PushforwardProgram) -> bool:
            if len(cand_p.warps) < 1 or shrink_budget[0] <= 0:
                return False
            shrink_budget[0] -= 1
            try:
                ok_h, _, _ = check_red_hygiene(cand_p, k_shr)
                if not ok_h:
                    return False
                r = _eval_blue(cand_p, solve_fn, key_seed=seed * 5000 + slot * 17 + 5)
                new_fit = _attack_fitness(r["stage_used"], r["evals"], r["e_true"], orc_solver)
                return new_fit >= 0.85 * orig_fit
            except Exception:
                return False

        try:
            shrunk = delta_shrink(prog, _accept_shrunk, k_shr)
        except Exception:
            shrunk = prog

        if shrunk is not prog:
            try:
                ok_s_orc, _, _ = oracle_solvability_gate(shrunk, jax.random.PRNGKey(seed * 5000 + slot * 17 + 9))
            except Exception:
                ok_s_orc = False
            if ok_s_orc:
                prog = shrunk
                n_shrunk += 1

        promoted.append({"program": prog, "fitness": orig_fit, "branch": entry["branch"]})

    # Fallback if fewer than top_k passed oracle vetting
    if len(promoted) < top_k:
        used_progs = {id(p["program"]) for p in promoted}
        for entry in sorted(corpus, key=lambda r: r["fitness"], reverse=True):
            if len(promoted) >= top_k:
                break
            if id(entry["program"]) in used_progs:
                continue
            k_orc = jax.random.PRNGKey(seed * 7000 + len(promoted) * 13 + 1)
            try:
                ok_orc, _, _ = oracle_solvability_gate(entry["program"], k_orc)
            except Exception:
                ok_orc = False
            if ok_orc:
                promoted.append(entry)
                used_progs.add(id(entry["program"]))

    final = [p["program"] for p in promoted[:top_k]]
    return {
        "counterexamples": final,
        "n_evaluated": n_iterations,
        "n_mutations": n_mutations,
        "n_shrunk": n_shrunk,
        "branches_seen": len(branch_hits),
    }
