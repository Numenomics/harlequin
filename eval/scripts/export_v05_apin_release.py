#!/usr/bin/env python3
"""Deterministic export of the apin v0.5 SOTA bake-off as release ``v05_sota``.

The dashboard reads schema-3 releases. This script builds one from the
``apin.run.v1`` bake-off documents (CPU lanes and the applied Friends split)
and the ``v3.2-colab-gpu-t4`` GPU lane documents in ``apin/data/colab_runs``.

What keeps it honest
--------------------
* Inputs are an explicit, ordered list. Nothing is globbed, so a superseded or
  drift-quarantined document can never be picked up by accident. The documents
  that are left out are listed in ``provenance.excluded`` with the evidence read
  from them, and the export refuses to run once that evidence no longer holds.
* Every ``cells`` row is decoded from its ``cell_id`` and cross-checked against
  the ``per_case`` aggregate it is supposed to summarise (seed statuses, rung
  counts, median wall time, evaluations and reliable draws).
* Unmeasured diagnostics stay unmeasured. ``apin.run.v1`` records no R-hat and
  no divergence count, so the CPU cells carry none and complete to ``null``
  (gate ``null``) in the viewer: neither a pass nor a fail.
* ``evals == 0`` is the schema's "not recorded" sentinel and is stored as null.

Encoding
--------
A full schema-3 cell repeats about 400 bytes of constants per cell (counts,
medians and null diagnostics), which would push 414 cells past the 150,000-byte
budget. A cell here stores what was observed (per-seed status and wall time,
recorded evaluations, the Referee v2 headline Bias-ESS and its context) plus
explicit nulls for the diagnostics ``apin.run.v1`` does not measure, so no
reader can take a missing R-hat or divergence count for a pass or a fail.
Everything else is implied by those values, and ``results.js``
``normalizeRelease()`` completes it in the browser (``source_format`` marks the
release). Every measured number is kept.

Usage:
  python3 eval/scripts/export_v05_apin_release.py            # write the release
  python3 eval/scripts/export_v05_apin_release.py --check    # verify, write nothing
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics
import sys
from collections.abc import Callable
from typing import Any

REV = "v05_sota"
DATE = "2026-12-12"
LABEL = "Numenomics v0.5 — apin SOTA bake-off (Referee v2)"
HARDWARE_BADGE = "apin bake-off · cpu-1/cpu-8/GPU-T4"
SOURCE_FORMAT = "apin_sota_bakeoff"
SCHEMA = 3
MAX_BYTES = 150_000

EVAL_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_APIN_DIR = pathlib.Path(__file__).resolve().parents[3] / "apin" / "data" / "colab_runs"
DEFAULT_OUT = EVAL_ROOT / "web" / "data" / "releases" / f"{REV}.json"

RUN_SCHEMA = "apin.run.v1"
GPU_SCHEMA = "v3.2-colab-gpu-t4"
CELLS_COLUMNS = ("cell_id", "status", "rung", "n_rel", "wall_s", "evals", "quarantined")
SEEDS = 2  # replicates per (case, method) in every bake-off document

# (suite, file). The suite is "<hardware_profile>/<split>" and is checked
# against the document's own fields. Never glob: order and membership are the
# release's provenance.
CPU_FILES = (
    ("cpu-1/dev", "sota_bakeoff_cpu1_dev.json"),
    ("cpu-1/val", "sota_bakeoff_cpu1_val.json"),
    ("cpu-1/holdout", "sota_bakeoff_cpu1_holdout.json"),
    ("cpu-8/dev", "sota_bakeoff_cpun_dev.json"),
    ("cpu-8/val", "sota_bakeoff_cpun_val.json"),
)
GPU_FILES = (
    ("gpu-T4/dev", "sota_bakeoff_gput4_dev.json"),
    ("gpu-T4/val", "sota_bakeoff_gput4_val.json"),
    ("gpu-T4/holdout", "sota_bakeoff_gput4_holdout.json"),
)
FRIENDS = ("cpu-8/applied", "sota_bakeoff_friends_applied.json")

NUMENOMICS_WORKER = "numenomics:/content/numenomics/target/release/numenomics-worker"
METHOD_ALIASES = {NUMENOMICS_WORKER: "numenomics"}
CPU_HERO, CPU_COMPARATOR = "numenomics", "nutpie"
GPU_HERO, GPU_COMPARATOR = "numenomics_gpu_t4", "blackjax_nuts_t4"
GPU_METHODS = (GPU_COMPARATOR, GPU_HERO)

CLASSICAL_FRIENDS = (
    "friends_few_group_j4", "friends_ordinal_j5_k4",
    "friends_hmetad_sdt", "friends_gp_lengthscale_funnel",
)
BNN_FRIENDS = ("friends_bnn_xor_moons", "friends_breast_cancer_bnn", "friends_digits_bnn")

RUNG_LADDER = ("none", "Exploratory", "Intermediate", "Standard", "Precision")
WALL_TOL = 5e-4
EVALS_TOL = 1.0
N_REL_TOL = 1.0

ATLAS_STUB: dict[str, Any] = {
    "n_targets": 0, "n_seeds": 0, "n_baseline_methods": 0, "oracle_methods": [],
    "methods": [], "baseline_methods": [], "targets": [], "per_target": {},
    "cells": {}, "wins": {},
}
HIGHD_STUB: dict[str, Any] = {
    "n_targets": 0, "n_seeds": 0, "vnext_converged": 0,
    "gate": {"vnext": 0, "v02": 0}, "targets": [],
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def finite(val: Any) -> float | None:
    """A finite float, or None. Booleans and non-numeric values are None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def r6(val: Any) -> float | None:
    """Round to six significant digits. None stays None and never becomes 0."""
    if val is None:
        return None
    f = finite(val)
    if f is None:
        return None
    out = float(f"{f:.6g}")
    return 0.0 if out == 0 else out  # never "-0.0"


def ratio(num: float | None, den: float | None) -> float | None:
    """num ÷ den, or None unless both are finite and the denominator is positive."""
    if num is None or den is None or den <= 0:
        return None
    return r6(num / den)


def compact_counts(counts: dict[str, Any], ladder: tuple[str, ...] = RUNG_LADDER) -> str:
    """``{"Exploratory": 1, "Precision": 1}`` -> ``"Exploratory×1+Precision×1"``.

    Rung names follow the ladder from ``none`` to ``Precision``; anything else
    (routing kernels) follows alphabetically.
    """
    def order(name: str) -> tuple[int, str]:
        return (ladder.index(name), "") if name in ladder else (len(ladder), name)

    return "+".join(f"{name}×{int(counts[name])}" for name in sorted(counts, key=order))


def dim_of(case_id: str) -> int | None:
    """Dimension encoded in a case id such as ``ill_cond_gaussian_100d``; None when absent."""
    match = re.search(r"_(\d+)d$", case_id)
    return int(match.group(1)) if match else None


def canonical_method(raw: str) -> str:
    method = METHOD_ALIASES.get(raw, raw)
    if not method or ":" in method or "/" in method:
        raise ValueError(f"method id {raw!r} has no canonical form")
    return method


def _read(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# apin.run.v1: load, decode and verify
# ---------------------------------------------------------------------------

def load_run(path: pathlib.Path, suite: str) -> dict[str, Any]:
    """Read one ``apin.run.v1`` document and check it is the suite it is listed as."""
    profile, split = suite.split("/", 1)
    doc = _read(path)
    if doc.get("schema") != RUN_SCHEMA:
        raise ValueError(f"{path.name}: schema {doc.get('schema')!r}, expected {RUN_SCHEMA!r}")
    if doc.get("hardware_profile") != profile or doc.get("split") != split:
        raise ValueError(
            f"{path.name}: hardware_profile/split is {doc.get('hardware_profile')!r}/{doc.get('split')!r}, "
            f"expected {profile!r}/{split!r}"
        )
    if doc.get("quarantined_shards") or doc.get("quarantine_policy") != "excluded":
        raise ValueError(
            f"{path.name}: quarantined shards {doc.get('quarantined_shards')!r}; "
            "a drift-quarantined document cannot be exported"
        )
    return doc


def decode_cell_id(cell_id: Any, n_cases: int, n_methods: int, name: str) -> tuple[int, int, int]:
    """``b%04d-m%d`` -> (seed, case index, method index).

    ``b`` counts (seed, case) blocks and ``m`` is the method slot, so
    ``seed = b // len(case_ids)`` and ``case = case_ids[b % len(case_ids)]``.
    """
    cid = str(cell_id)
    match = re.fullmatch(r"b(\d+)-m(\d+)", cid)
    if not match:
        raise ValueError(f"{name}: malformed cell_id {cid!r}")
    block, method = int(match.group(1)), int(match.group(2))
    if cid != "b%04d-m%d" % (block, method):
        raise ValueError(f"{name}: cell_id {cid!r} is not in canonical b%04d-m%d form")
    if block >= n_cases * SEEDS or method >= n_methods:
        raise ValueError(f"{name}: cell_id {cid!r} lies outside the plan")
    return block // n_cases, block % n_cases, method


def decode_cells(doc: dict[str, Any], name: str) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Decode the columnar ``cells`` rows into seed rows keyed by (case, method)."""
    case_ids, methods = doc["case_ids"], doc["methods"]
    if tuple(doc.get("cells_columns") or ()) != CELLS_COLUMNS:
        raise ValueError(f"{name}: unexpected cells_columns {doc.get('cells_columns')!r}")
    rows = doc.get("cells") or []
    expected = len(case_ids) * len(methods) * SEEDS
    if len(rows) != expected:
        raise ValueError(
            f"{name}: {len(rows)} cells, expected {len(case_ids)} cases × "
            f"{len(methods)} methods × {SEEDS} seeds = {expected}"
        )
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if len(row) != len(CELLS_COLUMNS):
            raise ValueError(f"{name}: cell row {row!r} does not match cells_columns")
        cell = dict(zip(CELLS_COLUMNS, row))
        seed, ci, mi = decode_cell_id(cell["cell_id"], len(case_ids), len(methods), name)
        if cell["quarantined"] != 0:
            raise ValueError(f"{name}: cell {cell['cell_id']} is marked quarantined")
        out.setdefault((case_ids[ci], methods[mi]), []).append({
            "seed": seed, "status": str(cell["status"]), "rung": cell["rung"],
            "n_rel": finite(cell["n_rel"]), "wall_s": finite(cell["wall_s"]),
            "evals": finite(cell["evals"]),
        })
    for (case, method), seeds in out.items():
        got = sorted(s["seed"] for s in seeds)
        if got != list(range(SEEDS)):
            raise ValueError(f"{name}: {case}/{method} has seeds {got}, expected 0..{SEEDS - 1}")
    return out


def cross_check(doc: dict[str, Any], cells: dict[tuple[str, str], list[dict[str, Any]]], name: str) -> None:
    """Every ``per_case`` aggregate must summarise exactly the decoded ``cells`` rows."""
    per_case = doc.get("per_case") or {}
    for case in doc["case_ids"]:
        for method in doc["methods"]:
            where = f"{name}: {case}/{method}"
            agg = per_case.get(case)
            agg = agg.get(method) if isinstance(agg, dict) else None
            if not isinstance(agg, dict):
                raise ValueError(f"{where}: per_case has no entry for these cells")
            rows = cells[(case, method)]
            decoded = sorted(str(r["status"]) for r in rows)
            recorded = sorted(str(k) for k, n in (agg.get("status") or {}).items() for _ in range(int(n)))
            if decoded != recorded:
                raise ValueError(f"{where}: seed statuses {decoded} disagree with per_case {agg.get('status')}")
            usable = [r for r in rows if r["status"] != "unavailable"]
            if not usable:
                continue
            rungs: dict[str, int] = {}
            for r in usable:
                rung = str(r["rung"] or "none")
                rungs[rung] = rungs.get(rung, 0) + 1
            if rungs != agg.get("rungs"):
                raise ValueError(f"{where}: rung counts {rungs} disagree with per_case {agg.get('rungs')}")
            for field, key, tol in (
                ("wall_s", "median_wall_s", WALL_TOL),
                ("evals", "median_evals", EVALS_TOL),
                ("n_rel", "median_n_rel", N_REL_TOL),
            ):
                if any(r[field] is None for r in usable) or finite(agg.get(key)) is None:
                    raise ValueError(f"{where}: the cells or per_case lack {field}")
                got = statistics.median(r[field] for r in usable)
                if abs(got - float(agg[key])) > tol:
                    raise ValueError(
                        f"{where}: median {field} over the cells is {got:.6g}, "
                        f"per_case reports {float(agg[key]):.6g} (tolerance {tol})"
                    )


# ---------------------------------------------------------------------------
# apin.run.v1: cells and targets
# ---------------------------------------------------------------------------

def apin_context(agg: dict[str, Any]) -> dict[str, Any]:
    """Referee v2 context of one (case, method): everything ``apin.run.v1`` measured."""
    bias = agg.get("bias_ess") or {}
    out: dict[str, Any] = {}
    if "bias_ess_median" in bias:
        out["bias_ess_median"] = r6(bias["bias_ess_median"])
    if bias.get("worst_group") is not None:
        out["worst_group"] = bias["worst_group"]
    if agg.get("reliability") is not None:
        out["reliability"] = agg["reliability"]
    if agg.get("rungs"):
        out["rungs"] = compact_counts(agg["rungs"])
    for key in ("median_n_rel", "rmst_s"):
        if agg.get(key) is not None:
            out[key] = r6(agg[key])
    if agg.get("median_compile_s") is not None:  # built before the clock starts; not in wall time
        out["compile_s"] = r6(agg["median_compile_s"])
    kernel = (agg.get("routing") or {}).get("kernel")
    if kernel:
        out["routing_kernel"] = compact_counts(kernel)
    return out


def unmeasured(n: int) -> dict[str, list[None]]:
    """Per-seed R-hat and divergences that ``apin.run.v1`` does not record.

    They are written out as null rather than left absent so that a reader of the
    raw file sees "unmeasured" where a schema-3 viewer expects a diagnostic.
    """
    return {"divs": [None] * n, "max_rhat": [None] * n}


def cpu_cell(agg: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[dict[str, Any], float | None]:
    """Lean cell for one (case, method), plus the raw headline Bias-ESS it came from.

    R-hat, divergences and the moment errors are not measured by
    ``apin.run.v1``. They stay null and the gate with them: unmeasured, not failed.
    """
    rows = sorted(rows, key=lambda r: r["seed"])
    seeds: dict[str, Any] = {
        "status": [str(r["status"]) for r in rows],
        "time_s": [r6(r["wall_s"]) for r in rows],
    }
    evals = [r6(r["evals"]) if r["evals"] else None for r in rows]  # 0 = not recorded
    if any(v is not None for v in evals):
        seeds["evals"] = evals
    seeds.update(unmeasured(len(rows)))
    cell: dict[str, Any] = {"seeds": seeds}
    raw = finite((agg.get("bias_ess") or {}).get("bias_ess"))
    if raw is not None:
        cell["min_ess"] = r6(raw)
    cell["gate"] = None
    if raw is not None:
        cell["min_ess"] = r6(raw)
    context = apin_context(agg)
    if context:
        cell["apin"] = context
    return cell, raw


def rel_block(bias: dict[str, float | None], hero: str, comparator: str) -> dict[str, Any]:
    """Hero ÷ comparator on the one metric both lanes share: headline Bias-ESS."""
    value = ratio(bias.get(hero), bias.get(comparator))
    return {comparator: {"min_ess": value}} if value is not None else {}


def cpu_targets(doc: dict[str, Any], suite: str, name: str) -> list[dict[str, Any]]:
    cells = decode_cells(doc, name)
    cross_check(doc, cells, name)
    methods = [canonical_method(m) for m in doc["methods"]]
    if len(set(methods)) != len(methods):
        raise ValueError(f"{name}: canonical method ids collide")
    targets = []
    for case in doc["case_ids"]:
        out: dict[str, Any] = {}
        bias: dict[str, float | None] = {}
        for raw_method, method in zip(doc["methods"], methods):
            out[method], bias[method] = cpu_cell(doc["per_case"][case][raw_method], cells[(case, raw_method)])
        targets.append({
            "suite": suite, "target": case, "dim": dim_of(case), "locked_ood": False,
            "methods": out, "rel": rel_block(bias, CPU_HERO, CPU_COMPARATOR),
        })
    return targets


# ---------------------------------------------------------------------------
# v3.2-colab-gpu-t4
# ---------------------------------------------------------------------------

def gpu_cell(rec: dict[str, Any], case: str) -> tuple[dict[str, Any], float | None]:
    """Lean cell for one GPU run record. Only case-level medians are on record."""
    scored = [c for c in rec["metrics"]["cases"] if c.get("case") == case]
    if len(scored) != 1:
        raise ValueError(f"{rec.get('method')!r}: expected one scored row for {case!r}")
    row = scored[0]
    parts = str(row.get("ok", "")).split("/")
    if len(parts) != 2 or int(parts[1]) != SEEDS or not 0 <= int(parts[0]) <= SEEDS:
        raise ValueError(f"{rec['method']!r}: cannot read {SEEDS} runs from ok={row.get('ok')!r}")
    n_ok = int(parts[0])
    wall = finite(row.get("wall_s"))
    if wall is None or abs(wall - float(rec["wall_s_median"])) > WALL_TOL:
        raise ValueError(f"{rec['method']!r}: case wall_s disagrees with wall_s_median {rec.get('wall_s_median')!r}")
    cell: dict[str, Any] = {
        "seeds": {"status": ["ok"] * n_ok + ["incomplete"] * (SEEDS - n_ok), "time_s": [None] * SEEDS},
        "time_s": r6(wall),
    }
    cell["seeds"].update(unmeasured(SEEDS))
    rhat = r6(row.get("max_split_rhat"))
    if rhat is not None:
        cell["max_rhat"] = rhat
    raw = finite(row.get("bias_ess"))
    cell["min_ess"] = r6(raw)
    cell["gate"] = None  # divergences are not on record, so the gate cannot be evaluated
    cell["apin"] = {
        "arena": rec.get("arena"),
        "output_contract": rec.get("output_contract"),
        "access_contract": rec.get("access_contract"),
        "workload": rec.get("workload"),
        "primary_score": r6(rec.get("primary_score")),
        "s_exploratory": r6(rec.get("s_exploratory")),
        "s_standard": r6(rec.get("s_standard")),
        "s_precision": r6(rec.get("s_precision")),
        "method_summary": rec.get("method_summary"),
        "min_ess_bulk": r6(row.get("min_ess_bulk")),
        "min_ess_tail": r6(row.get("min_ess_tail")),
        "max_split_rhat": rhat,
    }
    return cell, raw


def gpu_target(doc: dict[str, Any], suite: str, name: str) -> dict[str, Any]:
    profile = suite.split("/", 1)[0]
    if doc.get("schema_version") != GPU_SCHEMA:
        raise ValueError(f"{name}: schema_version {doc.get('schema_version')!r}, expected {GPU_SCHEMA!r}")
    records: dict[str, dict[str, Any]] = {}
    for rec in doc.get("runs") or []:
        if rec.get("hardware_profile") != profile:
            raise ValueError(f"{name}: hardware_profile {rec.get('hardware_profile')!r}, expected {profile!r}")
        if rec.get("method") in records:
            raise ValueError(f"{name}: duplicate run record for {rec.get('method')!r}")
        records[rec["method"]] = rec
    if sorted(records) != sorted(GPU_METHODS):
        raise ValueError(f"{name}: methods {sorted(records)}, expected {sorted(GPU_METHODS)}")
    cases = {str(c.get("case")) for rec in records.values() for c in rec["metrics"]["cases"]}
    if len(cases) != 1:
        raise ValueError(f"{name}: covers cases {sorted(cases)}; one case per GPU lane document is expected")
    case = cases.pop()
    methods: dict[str, Any] = {}
    bias: dict[str, float | None] = {}
    for method in GPU_METHODS:
        methods[method], bias[method] = gpu_cell(records[method], case)
    return {
        "suite": suite, "target": case, "dim": dim_of(case), "locked_ood": False,
        "methods": methods, "rel": rel_block(bias, GPU_HERO, GPU_COMPARATOR),
    }


# ---------------------------------------------------------------------------
# Friends
# ---------------------------------------------------------------------------

def nn_row(case: str, method: str, cell: dict[str, Any], agg: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    accuracy = finite(summary.get("accuracy"))
    evals = finite(agg.get("median_evals"))
    row: dict[str, Any] = {
        "dataset": case, "dim": None, "model": case, "method": method,
        "time_s": r6(agg.get("median_wall_s")),
        "acc_pct": r6(accuracy * 100) if accuracy is not None else None,
        "nll": r6(summary.get("mean_nll")),
        "elpd": r6(summary.get("elpd")),
        "ece": r6(summary.get("ece")),
        "brier": r6(summary.get("brier")),
        "timeout": int((agg.get("status") or {}).get("timeout") or 0) > 0,
        "status": list(cell["seeds"]["status"]),
    }
    if evals:  # 0 = not recorded
        row["evals"] = r6(evals)
    return row


def friends_block(doc: dict[str, Any], name: str) -> dict[str, Any]:
    """Split the applied Friends document into classical rows and BNN predictions."""
    cells = decode_cells(doc, name)
    cross_check(doc, cells, name)
    case_ids = doc["case_ids"]
    if sorted(case_ids) != sorted(CLASSICAL_FRIENDS + BNN_FRIENDS):
        raise ValueError(f"{name}: cases {case_ids} are not the seven Friends models")
    methods = [canonical_method(m) for m in doc["methods"]]
    classical: list[dict[str, Any]] = []
    nn: list[dict[str, Any]] = []
    for case in case_ids:  # file order
        built: dict[str, tuple[dict[str, Any], dict[str, Any], float | None]] = {}
        for raw_method, method in zip(doc["methods"], methods):
            agg = doc["per_case"][case][raw_method]
            cell, bias = cpu_cell(agg, cells[(case, raw_method)])
            built[method] = (cell, agg, bias)
        if case in BNN_FRIENDS:
            for method, (cell, agg, _) in built.items():
                if agg.get("predictive_summary"):
                    nn.append(nn_row(case, method, cell, agg, agg["predictive_summary"]))
            continue
        bias = {method: raw for method, (_, _, raw) in built.items()}
        for method, (cell, _, _) in built.items():
            row: dict[str, Any] = {"model": case, "method": method, **cell}
            if method == CPU_HERO:
                rel = rel_block(bias, CPU_HERO, CPU_COMPARATOR)
                if rel:  # no ratio against a comparator that produced no usable draws
                    row["rel"] = rel
            classical.append(row)
    return {
        "n_classical": sum(1 for c in case_ids if c in CLASSICAL_FRIENDS),
        "n_nn": sum(1 for c in case_ids if c in BNN_FRIENDS),
        "classical_models": [c for c in case_ids if c in CLASSICAL_FRIENDS],
        "nn_datasets": [c for c in case_ids if c in BNN_FRIENDS],
        "classical": classical,
        "nn_bnn": nn,
    }


# ---------------------------------------------------------------------------
# excluded documents
# ---------------------------------------------------------------------------

def _quarantine_evidence(path: pathlib.Path, apin_dir: pathlib.Path) -> dict[str, Any] | None:
    """Confirm the cpu-8 holdout document is still rightly left out."""
    if not path.exists():
        return None
    doc = _read(path)
    if doc.get("per_case"):
        raise ValueError(
            f"{path.name} now carries scored aggregates, so it no longer matches its documented "
            "exclusion. Add it to CPU_FILES and remove the exclusion, or record why it stays out."
        )
    shards = doc.get("shards") or []
    limit = float(doc.get("drift_limit", 0.0))
    quarantined = sorted(int(s) for s in doc.get("quarantined_shards") or [])
    drifted = sorted(int(s["shard"]) for s in shards if float(s["calibration"]["drift"]) > limit)
    if not quarantined or quarantined != drifted:
        raise ValueError(
            f"{path.name}: quarantined shards {quarantined} do not match the shards whose calibration "
            f"drift exceeded {limit}: {drifted}. The documented exclusion no longer holds."
        )
    return {
        "quarantined_shards": quarantined,
        "max_drift": r6(max((float(s["calibration"]["drift"]) for s in shards), default=None)),
        "drift_limit": r6(limit),
        "scored_cases": 0,
        "n_cells": len(doc.get("cells") or []),
    }


def _supersede_evidence(path: pathlib.Path, apin_dir: pathlib.Path) -> dict[str, Any] | None:
    """Record what the superseded first GPU holdout attempt measured."""
    kept = next(name for _, name in GPU_FILES if name == "sota_bakeoff_gput4_holdout.json")
    if not path.exists():
        return None
    old, new = _read(path), _read(apin_dir / kept)
    if str(old.get("generated_at", "")) >= str(new.get("generated_at", "")):
        raise ValueError(f"{path.name} is not older than {kept}, which is meant to supersede it")
    evidence: dict[str, Any] = {
        "generated_at": old.get("generated_at"),
        "superseded_by": kept,
        "superseded_generated_at": new.get("generated_at"),
    }
    for rec in old.get("runs") or []:
        row = rec["metrics"]["cases"][0]
        evidence[str(rec.get("method"))] = {
            "bias_ess": r6(row.get("bias_ess")),
            "max_split_rhat": r6(row.get("max_split_rhat")),
            "primary_score": r6(rec.get("primary_score")),
        }
    return evidence


# Documents that sit next to the inputs but are not exported.
EXCLUDED_FILES: tuple[dict[str, Any], ...] = (
    {
        "file": "sota_bakeoff_cpun_holdout.json",
        "suite": "cpu-8/holdout",
        "reason": "shard 0 is drift-quarantined and per_case is empty, so it has no scored aggregates",
        "evidence": _quarantine_evidence,
    },
    {
        "file": "sota_bakeoff_gput4_holdout_v1_pre_highd_fix.json",
        "suite": "gpu-T4/holdout",
        "reason": "first attempt, superseded by the post high-D fix rerun sota_bakeoff_gput4_holdout.json",
        "evidence": _supersede_evidence,
    },
)


def excluded_entries(apin_dir: pathlib.Path) -> list[dict[str, Any]]:
    inputs = {name for _, name in CPU_FILES + GPU_FILES + (FRIENDS,)}
    out = []
    for spec in EXCLUDED_FILES:
        if spec["file"] in inputs:
            raise ValueError(f"{spec['file']} is listed as both an input and an exclusion")
        check: Callable[[pathlib.Path, pathlib.Path], dict[str, Any] | None] = spec["evidence"]
        out.append({
            "file": spec["file"], "suite": spec["suite"], "reason": spec["reason"],
            "evidence": check(apin_dir / spec["file"], apin_dir),
        })
    return out


# ---------------------------------------------------------------------------
# release assembly
# ---------------------------------------------------------------------------

def _xfmt(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.2f}×" if value < 10 else f"{value:.0f}×"


def build_summary(targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Scoreboard in the legacy five-column shape. Nothing is pooled across estimators."""
    lanes = []
    for lane, hero in (("CPU", CPU_HERO), ("GPU-T4", GPU_HERO)):
        cells = [t["methods"][hero] for t in targets if hero in t["methods"]]
        if cells:
            lanes.append((
                lane,
                sum(status == "ok" for c in cells for status in c["seeds"]["status"]),
                sum(len(c["seeds"]["status"]) for c in cells),
            ))
    ok = sum(o for _, o, _ in lanes)
    total = sum(n for _, _, n in lanes)
    entries: list[dict[str, Any]] = [{
        "key": "complete", "tab": "paper", "label": "Completion",
        "shape": "runs that finished with status ok",
        "headline": f"{ok}/{total}", "wins": ok, "total": total,
        "sub": " · ".join(f"{lane} {o}/{n}" for lane, o, n in lanes),
        "criterion": "numenomics cells with status ok ÷ cells collected · 2 seeds per model",
    }, {
        "key": "conv", "tab": "paper", "label": "Convergence", "shape": "R̂ ≤ 1.01 · 0 div",
        "headline": "—", "wins": 0, "total": 0, "sub": "R̂ and divergences not recorded",
        "criterion": "median rank-normalised R̂ ≤ 1.01 ∧ divs = 0 · unmeasured in apin.run.v1",
    }]
    by_comparator: dict[str, list[float | None]] = {}
    for target in targets:
        for comparator, metrics in target["rel"].items():
            by_comparator.setdefault(comparator, []).append(metrics["min_ess"])
    for comparator, values in by_comparator.items():
        clean = [v for v in values if v is not None]
        median = r6(statistics.median(clean)) if clean else None
        wins = sum(1 for v in clean if v >= 1.0)
        entries.append({
            "key": f"rel_{comparator}", "tab": "paper", "label": f"Bias-ESS ÷ {comparator}",
            "shape": f"Numenomics ÷ {comparator}", "headline": _xfmt(median), "value": median,
            "wins": wins, "total": len(clean),
            "sub": f"≥1× on {wins}/{len(clean)} · worst functional group",
            "criterion": "median Referee v2 Bias-ESS ratio · " + ", ".join(
                dict.fromkeys(t["suite"] for t in targets if comparator in t["rel"])
            ),
        })
    entries += [{
        "key": "highd", "tab": "highd", "label": "High-D", "shape": "0 targets",
        "headline": "—", "wins": 0, "total": 0, "sub": "not run in this bake-off",
        "criterion": "CONVERGED (ε ≤ tol, R̂ gate) · Bulk/Tail ESS/s",
    }, {
        "key": "atlas", "tab": "atlas", "label": "2D ground truth", "shape": "0 targets",
        "headline": "—", "wins": 0, "total": 0, "sub": "no 2D grid targets in this bake-off",
        "criterion": "median TV ≤ best non-oracle sampler",
    }]
    return entries


def _max_drift(doc: dict[str, Any]) -> float | None:
    return r6(max((float(s["calibration"]["drift"]) for s in doc.get("shards") or []), default=None))


def _hardware(budgets: dict[str, dict[str, Any]], gpu: dict[str, Any] | None) -> str:
    parts = [f"{profile} ({b['threads']} thread{'s' if b['threads'] != 1 else ''} per cell)"
             for profile, b in sorted(budgets.items())]
    smi = [p.strip() for p in str((gpu or {}).get("nvidia_smi") or "").split(",")]
    if len(smi) >= 2 and smi[1].split()[0].isdigit():
        parts.append(f"{smi[0]} ({int(smi[1].split()[0]):,} {smi[1].split()[1]})")
    elif smi[0]:
        parts.append(smi[0])
    return "apin Colab bake-off · " + " · ".join(parts)


def build_release(apin_dir: pathlib.Path) -> dict[str, Any]:
    apin_dir = pathlib.Path(apin_dir)
    targets: list[dict[str, Any]] = []
    methods: list[str] = []
    suites: list[str] = []
    sources: list[dict[str, Any]] = []
    budgets: dict[str, dict[str, Any]] = {}
    cpu_methods: list[str] | None = None
    seen: set[tuple[str, str]] = set()

    def add(built: list[dict[str, Any]]) -> None:
        for target in built:
            key = (target["suite"], target["target"])
            if key in seen:
                raise ValueError(f"{target['suite']}: model {target['target']!r} appears twice")
            seen.add(key)
            if target["suite"] not in suites:
                suites.append(target["suite"])
            for method in target["methods"]:
                if method not in methods:
                    methods.append(method)
            targets.append(target)

    for suite, name in CPU_FILES:
        doc = load_run(apin_dir / name, suite)
        canonical = [canonical_method(m) for m in doc["methods"]]
        if cpu_methods is not None and canonical != cpu_methods:
            raise ValueError(f"{name}: methods {canonical} differ from the earlier documents {cpu_methods}")
        cpu_methods = canonical
        budgets.setdefault(str(doc["hardware_profile"]), {
            "threads": int(doc["budget"]["threads"]),
            "max_seconds": doc["budget"]["max_seconds"],
            "max_evaluations": doc["budget"]["max_evaluations"],
            "n_chains": doc["budget"]["n_chains"],
            "n_draws": doc["n_draws"],
        })
        sources.append({
            "file": name, "suite": suite, "schema": RUN_SCHEMA, "plan_id": doc.get("plan_id"),
            "n_cells": len(doc["cells"]), "max_drift": _max_drift(doc),
        })
        add(cpu_targets(doc, suite, name))

    gpu: dict[str, Any] | None = None
    for suite, name in GPU_FILES:
        doc = _read(apin_dir / name)
        gpu = gpu if gpu is not None else doc.get("gpu")
        sources.append({
            "file": name, "suite": suite, "schema": GPU_SCHEMA,
            "generated_at": doc.get("generated_at"), "n_runs": len(doc.get("runs") or []),
        })
        add([gpu_target(doc, suite, name)])

    suite, name = FRIENDS
    friends_doc = load_run(apin_dir / name, suite)
    friends = friends_block(friends_doc, name)
    sources.append({
        "file": name, "suite": suite, "schema": RUN_SCHEMA, "plan_id": friends_doc.get("plan_id"),
        "n_cells": len(friends_doc["cells"]), "max_drift": _max_drift(friends_doc),
    })

    present = {m: sum(1 for t in targets if m in t["methods"]) for m in methods}
    rel_summary: dict[str, Any] = {}
    for comparator in dict.fromkeys(k for t in targets for k in t["rel"]):
        values = [t["rel"][comparator]["min_ess"] for t in targets
                  if comparator in t["rel"] and t["rel"][comparator]["min_ess"] is not None]
        rel_summary[comparator] = {"min_ess": {
            "median": r6(statistics.median(values)) if values else None,
            "wins": sum(1 for v in values if v >= 1.0), "n": len(values),
        }}

    return {
        "schema": SCHEMA,
        "rev": REV,
        "label": LABEL,
        "date": DATE,
        "hardware": _hardware(budgets, gpu),
        "hardware_badge": HARDWARE_BADGE,
        "source_format": SOURCE_FORMAT,
        "summary": build_summary(targets),
        "provenance": {
            "scoring": "apin Referee v2: per-run iid@n rungs and cross-replicate secret-functional Bias-ESS",
            "sources": sources,
            "excluded": excluded_entries(apin_dir),
            "method_canonical": dict(METHOD_ALIASES),
            "budget": budgets,
            "dim": "parsed from the _<n>d suffix of a case id; null when the id carries none",
            "cell": "observed values plus explicit nulls for the unmeasured diagnostics (seeds.divs, "
                    "seeds.max_rhat, gate: unmeasured, not failed); results.js normalizeRelease() completes "
                    "the counts, medians and remaining schema-3 fields (divs, max_rhat, ess_per_s, "
                    "ess_per_kgrad, mean_err, sd_err, sliced_w1, rhat_ok, div_free)",
            "evals": "apin.run.v1 stores 0 when evaluations were not recorded; the release stores null",
        },
        "atlas": ATLAS_STUB,
        "highd": HIGHD_STUB,
        "friends": friends,
        "paper_evals": {
            "present": present,
            "rel_summary": rel_summary,
            "n_targets": len(targets),
            "n_paper": sum(1 for t in targets if not t["locked_ood"]),
            "n_ood_targets": sum(1 for t in targets if t["locked_ood"]),
            "n_seeds": SEEDS,
            "suites": suites,
            "suite_counts": {s: sum(1 for t in targets if t["suite"] == s) for s in suites},
            "methods": methods,
            "targets": targets,
        },
    }


def serialize(payload: dict[str, Any]) -> bytes:
    """Canonical bytes of a release: compact, UTF-8, no NaN or Infinity, under budget."""
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    data = (text + "\n").encode("utf-8")
    if len(data) >= MAX_BYTES:
        raise ValueError(f"{REV}.json is {len(data):,} bytes; it must stay below {MAX_BYTES:,}")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Export the apin SOTA bake-off as release {REV}.")
    parser.add_argument("--apin-dir", type=pathlib.Path, default=DEFAULT_APIN_DIR,
                        help=f"directory holding the sota_bakeoff_*.json documents (default: {DEFAULT_APIN_DIR})")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT,
                        help=f"release file to write (default: {DEFAULT_OUT})")
    parser.add_argument("--check", action="store_true",
                        help="build in memory and require --out to match byte for byte; write nothing")
    args = parser.parse_args(argv)
    if not args.apin_dir.is_dir():
        parser.error(f"--apin-dir {args.apin_dir} is not a directory")
    try:
        data = serialize(build_release(args.apin_dir))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"{REV}: export failed: {exc}", file=sys.stderr)
        return 1
    size = f"{len(data):,} bytes < {MAX_BYTES:,}"
    if args.check:
        if not args.out.is_file():
            print(f"{REV}: {args.out} is missing; run without --check to write it", file=sys.stderr)
            return 1
        current = args.out.read_bytes()
        if current != data:
            print(f"{REV}: {args.out} does not match the export "
                  f"(on disk {len(current):,} bytes, rebuilt {len(data):,} bytes)", file=sys.stderr)
            return 1
        print(f"OK {args.out} matches the export ({size})")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(f"Wrote {args.out} ({size}) from {args.apin_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
