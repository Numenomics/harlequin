#!/usr/bin/env python3
"""Deterministic parser that converts sota_bench_* raw outputs into
versioned JSON files for the Numenomics Eval Dashboard.

Usage:
  python3 harlequin/eval/scripts/build_release_json.py
  python3 harlequin/eval/scripts/build_release_json.py \
      --bench-dir /path/to/sota_bench_X --rev abc1234 --date 2026-12-11
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import statistics
from typing import Any

EVAL_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = EVAL_ROOT / "web" / "data"
RELEASES_DIR = DATA_DIR / "releases"

DEFAULT_SCRATCH = pathlib.Path(
    "/home/m0hawk/.t3/userdata/providers/antigravity/"
    "ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/"
    "antigravity-acp/brain/e3966f82-efb5-4b02-8e08-ed2e30fc0b1c/scratch"
)

ORACLE_METHODS = {"crown_os", "teleport"}

ATLAS_TARGET_ORDER = [
    "banana",
    "funnel",
    "eight_schools",
    "two_moons",
    "four_modes",
    "ring_of_eight",
    "spike_slab",
    "student_t",
    "donut",
    "stiff_gaussian",
    "logistic",
    "squiggle",
    "motorcycle",
    "bod",
    "mixture",
    "comb",
    "fuzzed",
]

METHOD_ALIASES_3C = {
    "cascade": "vnext",
    "cascade_v02": "cascade_v02",
}

METHOD_ALIASES_9 = {
    "cascade": "cascade_v02",
    "vnext": "vnext",
}


def _safe_float(val: str | float | int | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return None if (math.isnan(val) or math.isinf(val)) else float(val)
    s = str(val).strip()
    if not s or s.lower() in {"nan", "inf", "-inf", "—", "-", "na", "null"}:
        return None
    try:
        f = float(s)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


def _safe_int(val: str | int | None) -> int | None:
    if val is None:
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if not s or s in {"—", "-", "na"}:
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _agg_stats(values: list[float], ok_flags: list[bool], times: list[float]) -> dict[str, Any]:
    if not values:
        return {"median_tv": None, "mean_tv": None, "min_tv": None, "max_tv": None, "n": 0, "fail_count": 0, "median_time_s": None}
    return {
        "median_tv": round(statistics.median(values), 6),
        "mean_tv": round(statistics.mean(values), 6),
        "min_tv": round(min(values), 6),
        "max_tv": round(max(values), 6),
        "n": len(values),
        "fail_count": sum(1 for ok in ok_flags if not ok),
        "median_time_s": round(statistics.median(times), 4) if times else None,
    }


def parse_atlas(bench_dir: pathlib.Path, is_baseline_3c: bool = False) -> dict[str, Any]:
    raw_path = bench_dir / "atlas" / "atlas_raw.tsv"
    if not raw_path.exists():
        raw_path = bench_dir / "atlas_sota_results.tsv"
    eps004_path = bench_dir / "atlas" / "atlas_vnext_eps004_raw.tsv"

    aliases = METHOD_ALIASES_3C if is_baseline_3c else METHOD_ALIASES_9
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}

    with open(raw_path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            target = row["target"].strip()
            raw_method = row["method"].strip()
            method = aliases.get(raw_method, raw_method)
            tv = _safe_float(row.get("tv"))
            if tv is None:
                continue
            if "ok" in row:
                ok = row["ok"].strip().lower() == "true"
            else:
                ok = row.get("failed", "0").strip() == "0"
            if "time_s" in row:
                t_s = _safe_float(row.get("time_s")) or 0.0
            elif "wall_ms" in row:
                t_s = (_safe_float(row.get("wall_ms")) or 0.0) / 1000.0
            else:
                t_s = 0.0
            grouped.setdefault((target, method), []).append({"tv": tv, "ok": ok, "time_s": t_s})

    eps004_grouped: dict[str, list[dict[str, Any]]] = {}
    if eps004_path.exists():
        with open(eps004_path, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                target = row["target"].strip()
                tv = _safe_float(row.get("tv"))
                if tv is None:
                    continue
                ok = row.get("ok", "true").strip().lower() == "true"
                t_s = _safe_float(row.get("time_s")) or 0.0
                eps004_grouped.setdefault(target, []).append({"tv": tv, "ok": ok, "time_s": t_s})

    all_targets = [t for t in ATLAS_TARGET_ORDER if any(k[0] == t for k in grouped)]
    for t in sorted({k[0] for k in grouped}):
        if t not in all_targets:
            all_targets.append(t)

    all_methods = sorted({k[1] for k in grouped})
    baseline_methods = [m for m in all_methods if m != "vnext"]

    targets_out: list[dict[str, Any]] = []
    wins_eps010 = {"vs_v02": 0, "vs_general": 0, "vs_all": 0}
    wins_eps004 = {"vs_v02": 0, "vs_general": 0, "vs_all": 0}

    for target in all_targets:
        method_stats: dict[str, dict[str, Any]] = {}
        for m in all_methods:
            items = grouped.get((target, m), [])
            if items:
                method_stats[m] = _agg_stats(
                    [x["tv"] for x in items],
                    [x["ok"] for x in items],
                    [x["time_s"] for x in items],
                )

        eps004_stats = None
        if target in eps004_grouped:
            items = eps004_grouped[target]
            eps004_stats = _agg_stats(
                [x["tv"] for x in items],
                [x["ok"] for x in items],
                [x["time_s"] for x in items],
            )

        # Rank baseline methods by median TV
        ranked_base = sorted(
            [(m, method_stats[m]["median_tv"]) for m in baseline_methods if m in method_stats and method_stats[m]["median_tv"] is not None],
            key=lambda kv: kv[1],
        )
        best_all_m, best_all_tv = ranked_base[0]
        ranked_gen = [(m, tv) for m, tv in ranked_base if m not in ORACLE_METHODS]
        best_gen_m, best_gen_tv = ranked_gen[0]

        v02_tv = method_stats.get("cascade_v02", {}).get("median_tv")
        vnext_010_tv = method_stats.get("vnext", {}).get("median_tv")
        vnext_004_tv = eps004_stats["median_tv"] if eps004_stats else None

        if vnext_010_tv is not None:
            if v02_tv is not None and vnext_010_tv <= v02_tv:
                wins_eps010["vs_v02"] += 1
            if vnext_010_tv <= best_gen_tv:
                wins_eps010["vs_general"] += 1
            if vnext_010_tv <= best_all_tv:
                wins_eps010["vs_all"] += 1

        if vnext_004_tv is not None:
            if v02_tv is not None and vnext_004_tv <= v02_tv:
                wins_eps004["vs_v02"] += 1
            if vnext_004_tv <= best_gen_tv:
                wins_eps004["vs_general"] += 1
            if vnext_004_tv <= best_all_tv:
                wins_eps004["vs_all"] += 1

        targets_out.append({
            "target": target,
            "vnext_eps010": method_stats.get("vnext"),
            "vnext_eps004": eps004_stats,
            "cascade_v02": method_stats.get("cascade_v02"),
            "best_general": {"method": best_gen_m, "median_tv": best_gen_tv},
            "best_all": {"method": best_all_m, "median_tv": best_all_tv},
            "crown_os": method_stats.get("crown_os"),
            "methods": method_stats,
        })

    return {
        "n_targets": len(all_targets),
        "n_baseline_methods": len(baseline_methods),
        "oracle_methods": sorted(ORACLE_METHODS),
        "methods": (["vnext_eps004"] if eps004_grouped else []) + ["vnext"] + [m for m in baseline_methods],
        "baseline_methods": baseline_methods,
        "wins_eps010": wins_eps010,
        "wins_eps004": wins_eps004 if eps004_grouped else None,
        "targets": targets_out,
    }


def parse_highd(bench_dir: pathlib.Path) -> dict[str, Any]:
    path = bench_dir / "vnext_bakeoff" / "vnext_vs_v02.json"
    if not path.exists():
        path = bench_dir / "vnext_vs_v02.json"
    raw = json.loads(path.read_text())

    by_target: dict[str, dict[str, Any]] = {}
    target_order: list[str] = []
    for s in raw.get("summaries", []):
        t = s["target_name"]
        if t not in by_target:
            by_target[t] = {"target": t}
            target_order.append(t)
        key = "vnext" if s["method"] == "Cascade_vNext" else "v02"
        by_target[t][key] = {
            "method": s["method"],
            "route": s.get("route"),
            "n_seeds": s.get("n_seeds"),
            "censored_rate": s.get("censored_rate"),
            "converged_rate": s.get("converged_rate"),
            "median_worst_eps": _safe_float(s.get("median_worst_eps")),
            "median_bias_ess_per_s": _safe_float(s.get("median_bias_ess_per_s")),
            "median_time_to_eps_exec_s": _safe_float(s.get("median_time_to_eps_exec_s")),
            "median_time_to_eps_total_s": _safe_float(s.get("median_time_to_eps_total_s")),
            "median_total_time_s": _safe_float(s.get("median_total_time_s")),
            "median_gated_bulk_min_ess_per_s": _safe_float(s.get("median_gated_bulk_min_ess_per_s")),
            "median_gated_tail_min_ess_per_s": _safe_float(s.get("median_gated_tail_min_ess_per_s")),
            "total_divergences": s.get("total_divergences", 0),
            "certificates": s.get("claims_summary", []),
        }

    targets = [by_target[t] for t in target_order]
    vnext_converged = sum(1 for row in targets if (row.get("vnext", {}).get("converged_rate") or 0) > 0.5)
    vnext_wins_ess = sum(
        1 for row in targets
        if (row.get("vnext", {}).get("median_bias_ess_per_s") or 0) >= (row.get("v02", {}).get("median_bias_ess_per_s") or 0)
    )

    return {
        "hardware": raw.get("hardware", "8 CPU cores (x86_64)"),
        "n_targets": len(targets),
        "vnext_converged": vnext_converged,
        "vnext_wins_bias_ess": vnext_wins_ess,
        "targets": targets,
    }


def parse_friends(bench_dir: pathlib.Path) -> dict[str, Any]:
    path = bench_dir / "friends" / "friends_stdout.txt"
    if not path.exists():
        path = bench_dir / "friends_benchmark.txt"
    text = path.read_text()

    classical: list[dict[str, Any]] = []
    nn_bnn: list[dict[str, Any]] = []
    section = None

    for line in text.splitlines():
        s = line.strip()
        if "=== FRIENDS BENCHMARK SCOREBOARD ===" in s:
            section = "classical"
            continue
        if "=== REAL NEURAL NETWORK BENCHMARKS" in s:
            section = "nn"
            continue
        if not s or s.startswith("Model ") or s.startswith("---"):
            continue

        parts = s.split()
        if section == "classical" and len(parts) >= 8:
            model, method = parts[0], parts[1]
            if method not in {"Cascade_vNext", "Cascade_v02", "Plain_NUTS"}:
                continue
            details = " ".join(parts[8:])
            route_m = re.search(r"route=(\S+)", details)
            ok_m = re.search(r"ok=(\S+)", details)
            elpd_m = re.search(r"elpd=(\S+)", details)
            fn_ess_m = re.search(r"fn_ess=(\S+)", details)
            classical.append({
                "model": model,
                "method": method,
                "time_s": _safe_float(parts[2]),
                "evals": _safe_int(parts[3]),
                "divergences": _safe_int(parts[4]),
                "max_rhat": _safe_float(parts[5]),
                "min_ess": _safe_float(parts[6]),
                "ess_per_s": _safe_float(parts[7]),
                "route": route_m.group(1) if route_m else None,
                "ok": (ok_m.group(1) == "true") if ok_m else None,
                "elpd": _safe_float(elpd_m.group(1)) if elpd_m else None,
                "fn_ess": _safe_float(fn_ess_m.group(1)) if fn_ess_m else None,
                "details": details,
            })
        elif section == "nn" and len(parts) >= 11:
            model, method = parts[0], parts[1]
            dataset = "digits_bnn_64_8_10" if model.startswith("digits") else "breast_cancer_bnn"
            dim = 612 if dataset == "digits_bnn_64_8_10" else 259
            details = " ".join(parts[11:])
            nn_bnn.append({
                "dataset": dataset,
                "dim": dim,
                "model": model,
                "method": method,
                "time_s": _safe_float(parts[2]),
                "evals": _safe_int(parts[3]),
                "divergences": _safe_int(parts[4]),
                "acc_pct": _safe_float(parts[5]),
                "nll": _safe_float(parts[6]),
                "elpd": _safe_float(parts[7]),
                "ece": _safe_float(parts[8]),
                "fn_rhat": _safe_float(parts[9]),
                "fn_ess": _safe_float(parts[10]),
                "timeout": "TIMEOUT" in details,
                "details": details,
            })

    # Count classical targets where Cascade_vNext has highest MinESS
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for row in classical:
        by_model.setdefault(row["model"], {})[row["method"]] = row
    vnext_wins = 0
    for m_rows in by_model.values():
        vn = m_rows.get("Cascade_vNext", {}).get("min_ess") or 0
        others = [r.get("min_ess") or 0 for k, r in m_rows.items() if k != "Cascade_vNext"]
        if vn >= max(others, default=0):
            vnext_wins += 1

    return {
        "n_classical": len(by_model),
        "vnext_wins_min_ess": vnext_wins,
        "classical_models": list(by_model.keys()),
        "classical": classical,
        "nn_bnn": nn_bnn,
    }


PAPER_SUITE_ORDER = [
    "nuts_hmc",
    "nutpie",
    "pathfinder",
    "bayesflow_sbi",
    "ood_heldout",
]

PAPER_METHOD_ORDER = [
    "Cascade_vNext",
    "Plain_NUTS",
    "Nutpie",
    "MultiPathfinder",
    "TailFlow_SBI",
]


def _median_or_none(vals: list[float | None], digits: int = 4) -> float | None:
    clean = [v for v in vals if v is not None]
    if not clean:
        return None
    return round(statistics.median(clean), digits)


def parse_paper_evals(bench_dir: pathlib.Path) -> dict[str, Any] | None:
    path = bench_dir / "paper_evals" / "paper_evals.json"
    if not path.exists():
        path = bench_dir / "paper_evals.json"
    if not path.exists():
        return None

    raw = json.loads(path.read_text())
    if not isinstance(raw, list) or not raw:
        return None

    target_meta: dict[tuple[str, str], dict[str, Any]] = {}
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for row in raw:
        suite = str(row["suite"]).strip()
        target = str(row["target"]).strip()
        method = str(row["method"]).strip()
        st_key = (suite, target)
        if st_key not in target_meta:
            target_meta[st_key] = {
                "suite": suite,
                "target": target,
                "dim": _safe_int(row.get("dim")),
                "locked_ood": bool(row.get("locked_ood", False)),
            }
        grouped.setdefault((suite, target, method), []).append(row)

    suite_rank = {s: i for i, s in enumerate(PAPER_SUITE_ORDER)}
    ordered_keys = sorted(
        target_meta.keys(),
        key=lambda k: (suite_rank.get(k[0], 999), list(target_meta.keys()).index(k)),
    )

    present_suites = [s for s in PAPER_SUITE_ORDER if any(k[0] == s for k in ordered_keys)]
    for s in sorted({k[0] for k in ordered_keys}):
        if s not in present_suites:
            present_suites.append(s)

    present_methods = [m for m in PAPER_METHOD_ORDER if any(k[2] == m for k in grouped)]
    for m in sorted({k[2] for k in grouped}):
        if m not in present_methods:
            present_methods.append(m)

    targets_out: list[dict[str, Any]] = []
    for st_key in ordered_keys:
        meta = target_meta[st_key]
        suite, target = st_key
        methods_out: dict[str, Any] = {}
        for m in present_methods:
            items = grouped.get((suite, target, m), [])
            if not items:
                continue
            methods_out[m] = {
                "time_s": _median_or_none([_safe_float(r.get("time_s")) for r in items], 4),
                "max_rhat": _median_or_none([_safe_float(r.get("max_rhat")) for r in items], 4),
                "min_ess": _median_or_none([_safe_float(r.get("min_ess")) for r in items], 2),
                "ess_per_s": _median_or_none([_safe_float(r.get("ess_per_s")) for r in items], 2),
                "mean_err": _median_or_none([_safe_float(r.get("mean_err")) for r in items], 4),
                "sd_err": _median_or_none([_safe_float(r.get("sd_err")) for r in items], 4),
                "ok_count": sum(1 for r in items if r.get("status") == "ok"),
                "timeout_count": sum(1 for r in items if r.get("status") == "timeout"),
                "total_seeds": len(items),
            }
        targets_out.append({
            "suite": suite,
            "target": target,
            "dim": meta["dim"],
            "locked_ood": meta["locked_ood"],
            "methods": methods_out,
        })

    return {
        "n_targets": len(targets_out),
        "n_ood_targets": sum(1 for t in targets_out if t["locked_ood"]),
        "suites": present_suites,
        "methods": present_methods,
        "targets": targets_out,
    }


def build_paper_suites(atlas: dict[str, Any], highd: dict[str, Any]) -> dict[str, Any]:
    atlas_map = {t["target"]: t for t in atlas["targets"]}
    highd_map = {t["target"]: t for t in highd["targets"]}

    def _atlas_overlap(name: str, suite_tag: str, dim: int, ref_competitors: list[str]) -> dict[str, Any]:
        row = atlas_map.get(name, {})
        vnext_004 = (row.get("vnext_eps004") or {}).get("median_tv")
        vnext_010 = (row.get("vnext_eps010") or {}).get("median_tv")
        v02 = (row.get("cascade_v02") or {}).get("median_tv")
        nuts = (row.get("methods", {}).get("nuts") or {}).get("median_tv")
        hmc = (row.get("methods", {}).get("hmc") or {}).get("median_tv")
        return {
            "target": name,
            "suite": suite_tag,
            "dim": dim,
            "status": "benchmarked",
            "metric": "median_tv",
            "vnext_val": vnext_004 if vnext_004 is not None else vnext_010,
            "v02_val": v02,
            "nuts_val": nuts,
            "hmc_val": hmc,
            "competitors": ref_competitors,
        }

    def _highd_overlap(name: str, suite_tag: str, dim: int, ref_competitors: list[str]) -> dict[str, Any]:
        row = highd_map.get(name, {})
        vn = row.get("vnext", {})
        v02 = row.get("v02", {})
        return {
            "target": name,
            "suite": suite_tag,
            "dim": dim,
            "status": "benchmarked",
            "metric": "bias_ess_per_s",
            "vnext_val": vn.get("median_bias_ess_per_s"),
            "v02_val": v02.get("median_bias_ess_per_s"),
            "vnext_eps": vn.get("median_worst_eps"),
            "v02_eps": v02.get("median_worst_eps"),
            "vnext_route": vn.get("route"),
            "competitors": ref_competitors,
        }

    overlapping = [
        _atlas_overlap("eight_schools", "NUTS / Pathfinder / Nutpie", 10, ["nuts", "hmc", "nutpie", "pathfinder"]),
        _atlas_overlap("funnel", "NUTS / Nutpie", 11, ["nuts", "hmc", "nutpie"]),
        _atlas_overlap("two_moons", "BayesFlow / SBIBM", 2, ["bayesflow", "sbibm_snpe"]),
        _highd_overlap("rosenbrock_20d", "NUTS / Pathfinder", 20, ["nuts", "pathfinder"]),
        _highd_overlap("ill_cond_gauss_100d", "Nutpie / Pathfinder", 100, ["nutpie", "pathfinder"]),
        _highd_overlap("ddm_hierarchical_N30_M10", "Cognitive / HDDM", 63, ["nuts", "nutpie"]),
        _highd_overlap("motorcycle_hsgp", "Stan / HSGP", 66, ["nuts", "nutpie"]),
        _highd_overlap("birthdays_additive_gp", "Stan / GP", 142, ["nuts", "nutpie"]),
    ]

    upcoming_slots = [
        {"suite": "posteriordb", "competitors": ["Stan NUTS", "Nutpie", "Pathfinder"], "targets": ["diamonds", "surgical_ranef", "mesquite", "kilpisjarvi", "radon_hierarchical", "glmm_poisson"], "status": "schema_ready"},
        {"suite": "sbibm", "competitors": ["BayesFlow", "SNPE-C", "NPE", "SMC-ABC"], "targets": ["slcp", "lotka_volterra", "sir", "bernoulli_glm", "gaussian_linear_uniform"], "status": "schema_ready"},
        {"suite": "ood_heldout", "competitors": ["Cascade v0.2", "Nutpie", "Deep Ens"], "targets": ["mnist_bnn_lenet", "cox_ph_survival", "spatial_icar_scotland", "ode_lotka_stiff"], "status": "schema_ready"},
    ]

    return {
        "overlapping_benchmarked": overlapping,
        "upcoming_slots": upcoming_slots,
    }


def build_release(
    bench_dir: pathlib.Path,
    rev: str,
    label: str,
    date: str,
    lean_theorems: int,
    is_baseline_3c: bool = False,
) -> dict[str, Any]:
    atlas = parse_atlas(bench_dir, is_baseline_3c=is_baseline_3c)
    highd = parse_highd(bench_dir)
    friends = parse_friends(bench_dir)
    paper_evals = parse_paper_evals(bench_dir)
    paper_suites = build_paper_suites(atlas, highd)

    return {
        "rev": rev,
        "label": label,
        "date": date,
        "hardware": highd["hardware"],
        "hardware_badge": "Colab 8x x86_64 · 50 GiB",
        "lean_theorems": lean_theorems,
        "atlas": atlas,
        "highd": highd,
        "friends": friends,
        "paper_evals": paper_evals,
        "paper_suites": paper_suites,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Numenomics Eval Dashboard release JSONs.")
    parser.add_argument("--bench-dir", type=pathlib.Path, help="Optional single bench dir to add/update")
    parser.add_argument("--rev", type=str, help="Git rev for --bench-dir")
    parser.add_argument("--label", type=str, default="", help="Display label for --rev")
    parser.add_argument("--date", type=str, default="2026-12-11", help="Release date YYYY-MM-DD")
    parser.add_argument("--lean-theorems", type=int, default=281, help="Audited Lean 4 theorem count")
    parser.add_argument("--baseline-3c", action="store_true", help="Use sota_bench_3c column/method mapping")
    args = parser.parse_args()

    RELEASES_DIR.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[pathlib.Path, str, str, str, int, bool]] = []
    if args.bench_dir and args.rev:
        specs.append((args.bench_dir, args.rev, args.label or args.rev, args.date, args.lean_theorems, args.baseline_3c))
    else:
        specs = [
            (DEFAULT_SCRATCH / "sota_bench_13", "3c665b32", "3c665b32 (4-Suite + 24 Paper/OOD)", "2026-12-11", 295, False),
            (DEFAULT_SCRATCH / "sota_bench_9", "bcddd967", "bcddd967 (vNext RQMC + DoF)", "2026-12-11", 281, False),
            (DEFAULT_SCRATCH / "sota_bench_3c", "4527f33", "4527f33 (Baseline vNext)", "2026-12-10", 281, True),
        ]

    index_entries: list[dict[str, Any]] = []
    index_path = DATA_DIR / "releases.json"
    if args.bench_dir and index_path.exists():
        existing = json.loads(index_path.read_text())
        index_entries = [r for r in existing.get("releases", []) if r["rev"] != args.rev]

    for bench_dir, rev, label, date, lean_n, is_3c in specs:
        payload = build_release(bench_dir, rev, label, date, lean_n, is_baseline_3c=is_3c)
        out_file = RELEASES_DIR / f"{rev}.json"
        out_file.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {out_file} ({out_file.stat().st_size:,} bytes)")
        index_entries.insert(0 if args.bench_dir else len(index_entries), {
            "rev": rev,
            "label": label,
            "date": date,
            "hardware_badge": payload["hardware_badge"],
            "lean_theorems": lean_n,
        })

    manifest = {
        "default_rev": index_entries[0]["rev"],
        "baseline_rev": index_entries[-1]["rev"] if len(index_entries) > 1 else index_entries[0]["rev"],
        "releases": index_entries,
    }
    index_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {index_path}")


if __name__ == "__main__":
    main()
