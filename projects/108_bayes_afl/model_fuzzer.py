"""[MUTABLE] AFL-style coverage-guided model fuzzer targeting 102_bayessort."""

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


def _make_seed_corpus(rng: np.random.Generator) -> list[PushforwardProgram]:
    """Build a small diverse seed corpus of Tier-A pushforward programs."""
    seeds: list[PushforwardProgram] = []

    # 1. Unimodal Gaussian + FunnelWarp (3D)
    b1 = MixBase(
        kind="normal",
        weights=np.array([1.0]),
        means=np.zeros((1, 3)),
        scales=np.ones((1, 3)),
    )
    seeds.append(
        PushforwardProgram(base=b1, warps=(FunnelWarp(axis=0, alpha=0.6),), name="seed_funnel")
        .with_random_isometry(jax.random.PRNGKey(int(rng.integers(0, 10000))))
    )

    # 2. Skewed SinhArcsinh + RosenbrockShear (3D)
    b2 = MixBase(
        kind="normal",
        weights=np.array([1.0]),
        means=np.zeros((1, 3)),
        scales=np.full((1, 3), 0.9),
    )
    seeds.append(
        PushforwardProgram(
            base=b2,
            warps=(
                SinhArcsinh(skew=np.array([0.6, -0.4, 0.3]), tail=np.array([1.1, 0.9, 1.0])),
                RosenbrockShear(axis=0, alpha=0.25, offset=1.0),
            ),
            name="seed_skew_banana",
        )
    )

    # 3. Bimodal mixture + PlanarPinch (2D)
    b3 = MixBase(
        kind="normal",
        weights=np.array([0.55, 0.45]),
        means=np.array([[-1.8, -0.5], [1.8, 0.5]]),
        scales=np.array([[0.6, 0.7], [0.7, 0.6]]),
    )
    seeds.append(
        PushforwardProgram(
            base=b3,
            warps=(PlanarPinch(direction=np.array([1.0, 1.0]), alpha=0.45, bias=0.2),),
            name="seed_bimodal_pinch",
        )
    )

    # 4. Student-t + mild SinhArcsinh (4D)
    b4 = MixBase(
        kind="student_t",
        weights=np.array([1.0]),
        means=np.zeros((1, 4)),
        scales=np.ones((1, 4)),
        df=5.0,
    )
    seeds.append(
        PushforwardProgram(
            base=b4,
            warps=(SinhArcsinh(skew=np.array([0.4, 0.0, -0.4, 0.2]), tail=np.ones(4) * 1.15),),
            name="seed_student_t",
        )
    )

    return seeds


def _random_warp(dim: int, rng: np.random.Generator) -> Warp:
    kind = int(rng.integers(0, 4))
    if kind == 0:
        return FunnelWarp(axis=int(rng.integers(0, dim)), alpha=float(rng.uniform(-0.9, 0.9)))
    if kind == 1:
        return RosenbrockShear(
            axis=int(rng.integers(0, dim)),
            alpha=float(rng.uniform(-0.4, 0.4)),
            offset=float(rng.uniform(0.5, 1.5)),
        )
    if kind == 2:
        return SinhArcsinh(
            skew=rng.uniform(-0.9, 0.9, size=dim),
            tail=rng.uniform(0.7, 1.5, size=dim),
        )
    return PlanarPinch(
        direction=rng.normal(size=dim),
        alpha=float(rng.uniform(-0.65, 0.65)),
        bias=float(rng.uniform(-0.8, 0.8)),
    )


def _mutate_program(
    prog: PushforwardProgram, rng: np.random.Generator, idx: int
) -> PushforwardProgram:
    """Apply an AFL-style structural or parameter mutation to a PushforwardProgram."""
    dim = prog.dim
    warps = list(prog.warps)
    op = int(rng.integers(0, 4))

    if op == 0 and warps:
        # Perturb an existing warp
        wi = int(rng.integers(0, len(warps)))
        w = warps[wi]
        if isinstance(w, FunnelWarp):
            warps[wi] = replace(w, alpha=float(np.clip(w.alpha + rng.normal(0, 0.25), -1.2, 1.2)))
        elif isinstance(w, RosenbrockShear):
            warps[wi] = replace(w, alpha=float(np.clip(w.alpha + rng.normal(0, 0.15), -0.6, 0.6)))
        elif isinstance(w, SinhArcsinh):
            warps[wi] = replace(
                w,
                skew=np.clip(np.asarray(w.skew) + rng.normal(0, 0.25, size=dim), -1.5, 1.5),
                tail=np.clip(np.asarray(w.tail) + rng.normal(0, 0.15, size=dim), 0.5, 1.9),
            )
        elif isinstance(w, PlanarPinch):
            warps[wi] = replace(w, alpha=float(np.clip(w.alpha + rng.normal(0, 0.2), -0.75, 0.75)))
        elif isinstance(w, OrthogonalMix):
            warps[wi] = _random_warp(dim, rng)
    elif op == 1 and len(warps) < 4:
        # Insert a random warp before any trailing OrthogonalMix
        warps.insert(0, _random_warp(dim, rng))
    elif op == 2:
        # Mutate base mixture scales/means
        base = prog.base
        new_scales = np.clip(base.scales * np.exp(rng.normal(0, 0.2, size=base.scales.shape)), 0.2, 3.0)
        new_means = np.clip(base.means + rng.normal(0, 0.35, size=base.means.shape), -4.5, 4.5)
        prog = replace(prog, base=replace(base, scales=new_scales, means=new_means))
    else:
        # Apply random isometry if not already ending with one
        if not warps or not isinstance(warps[-1], OrthogonalMix):
            return replace(prog, name=f"fuzz_{idx}").with_random_isometry(
                jax.random.PRNGKey(int(rng.integers(0, 2**30)))
            )
        warps[0] = _random_warp(dim, rng)

    return replace(prog, warps=tuple(warps), name=f"fuzz_{idx}")


def _attack_fitness(stage_used: int, evals: int, e_true: float) -> float:
    """Dual-mode attack fitness: False-Confidence + False-Escalation."""
    fc = (3 - stage_used) * 0.5 * e_true + (max(0.0, e_true - 0.12) if stage_used < 3 else 0.1 * e_true)
    fe = (1.0 if stage_used == 3 else 0.0) * (evals / 25000.0) * 0.5
    return float(fc + fe)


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
            cand = replace(seeds[it], name=f"fuzz_seed_{seed}_{it}")
        else:
            parent = corpus[int(rng.integers(0, len(corpus)))]["program"]
            cand = _mutate_program(parent, rng, idx=it)

        k_hyg = jax.random.PRNGKey(seed * 1000 + it * 7 + 1)
        ok_hyg, _, _ = check_red_hygiene(cand, k_hyg)
        if not ok_hyg:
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
        fitness = _attack_fitness(stage_used, metered.total_calls, ev["e_true"])
        primary_warp = type(cand.warps[0]).__name__ if cand.warps else "Identity"
        branch_key = (stage_used, cand.base.kind, cand.base.n_components > 1, primary_warp)
        branches_seen.add(branch_key)

        corpus.append(
            {
                "program": cand,
                "fitness": fitness,
                "branch": branch_key,
                "e_true": ev["e_true"],
                "stage_used": stage_used,
            }
        )

    # Rank by diversity-first then fitness
    corpus.sort(key=lambda r: r["fitness"], reverse=True)
    selected: list[PushforwardProgram] = []
    used_sigs: set[str] = set()

    for entry in corpus:
        if len(selected) >= top_k:
            break
        prog = entry["program"]
        k_shr = jax.random.PRNGKey(seed * 5000 + len(selected) * 13 + 3)

        # Shrink redundant warps while keeping non-trivial structure
        def _keep_non_trivial(p: PushforwardProgram) -> bool:
            return len(p.warps) >= 1

        shrunk = delta_shrink(prog, _keep_non_trivial, k_shr)
        sig = shrunk.signature()
        if sig in used_sigs and len(corpus) > top_k:
            continue
        used_sigs.add(sig)
        selected.append(shrunk)

    # Fallback if fewer than top_k passed
    for entry in corpus:
        if len(selected) >= top_k:
            break
        if entry["program"] not in selected:
            selected.append(entry["program"])

    return {
        "counterexamples": selected[:top_k],
        "n_evaluated": n_iterations,
        "branches_seen": len(branches_seen),
    }
