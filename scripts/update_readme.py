#!/usr/bin/env python3
"""Regenerate README.md from orchestrator_manifest.json and projects/*/results.tsv."""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "orchestrator_manifest.json"
PROJECTS_DIR = ROOT / "projects"
README_PATH = ROOT / "README.md"

NON_POC_STATUSES = {
    "baseline",
    "baseline_check",
    "discard",
    "reject",
    "error",
    "gate_fail",
    "test",
}


@dataclass
class ResultRow:
    status: str
    held_in: float | None
    held_out: float | None
    gate_pass: bool
    wall_sec: float | None


@dataclass
class ProjectSummary:
    pid: int
    dir_name: str
    harness: str
    tier: str
    baseline: ResultRow | None
    best: ResultRow | None
    improved: bool


def _parse_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.lower() in {"nan", "none", "null", "na", "-"}:
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def _parse_bool(val: str | None) -> bool:
    if val is None:
        return False
    return val.strip().lower() in {"true", "1", "yes", "pass"}


def _get_field(row: dict[str, str], *names: str) -> str:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return ""


def parse_results_tsv(tsv_path: Path) -> tuple[ResultRow | None, ResultRow | None, bool]:
    """Parse a project's results.tsv, tolerating column layout variations."""
    if not tsv_path.exists():
        return None, None, False

    rows: list[ResultRow] = []
    with tsv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None:
            return None, None, False
        for raw in reader:
            norm = {
                k.strip().lower(): (v.strip() if v is not None else "")
                for k, v in raw.items()
                if k is not None
            }
            status = _get_field(norm, "status").lower()
            held_in = _parse_float(_get_field(norm, "held_in_score", "held_in", "hi_score"))
            held_out = _parse_float(_get_field(norm, "held_out_score", "held_out", "ho_score"))
            gate_pass = _parse_bool(_get_field(norm, "gate_pass", "gate", "passed"))
            wall_sec = _parse_float(_get_field(norm, "wall_sec", "wall_s", "wall_time"))
            rows.append(
                ResultRow(
                    status=status,
                    held_in=held_in,
                    held_out=held_out,
                    gate_pass=gate_pass,
                    wall_sec=wall_sec,
                )
            )

    if not rows:
        return None, None, False

    baseline_rows = [r for r in rows if r.status == "baseline" and r.held_in is not None]
    if not baseline_rows:
        baseline_rows = [r for r in rows if r.held_in is not None]
    baseline = baseline_rows[0] if baseline_rows else rows[0]

    candidates = [
        r
        for r in rows
        if r.gate_pass
        and r.status not in NON_POC_STATUSES
        and r.held_in is not None
    ]

    best: ResultRow | None = None
    if candidates:
        best = max(candidates, key=lambda r: r.held_in if r.held_in is not None else -math.inf)

    improved = (
        best is not None
        and baseline.held_in is not None
        and best.held_in is not None
        and best.held_in > baseline.held_in
    )

    if not improved:
        best = baseline

    return baseline, best, improved


def load_manifest_routing(manifest_path: Path) -> tuple[int, dict[int, tuple[str, str]]]:
    """Return (total_projects, {pid: (harness_short, tier)})."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    total = int(data.get("total_projects", 108))
    routing: dict[int, tuple[str, str]] = {}
    for harness_file, tiers in data.get("harnesses", {}).items():
        short_harness = re.sub(r"^harness_", "", harness_file)
        short_harness = re.sub(r"\.py$", "", short_harness)
        for tier, pids in tiers.items():
            for pid in pids:
                routing[int(pid)] = (short_harness, tier)
    return total, routing


def fmt_pair(row: ResultRow | None) -> str:
    if row is None or (row.held_in is None and row.held_out is None):
        return "—"
    hi = f"{row.held_in:.3f}" if row.held_in is not None else "—"
    ho = f"{row.held_out:.3f}" if row.held_out is not None else "—"
    return f"{hi} / {ho}"


def fmt_wall(row: ResultRow | None) -> str:
    if row is None or row.wall_sec is None:
        return "—"
    return f"{row.wall_sec:.2f}"


def collect_projects() -> tuple[int, list[ProjectSummary]]:
    total_manifest, routing = load_manifest_routing(MANIFEST_PATH)
    summaries: list[ProjectSummary] = []

    for d in sorted(PROJECTS_DIR.iterdir()):
        if not d.is_dir():
            continue
        m = re.match(r"^(\d+)_", d.name)
        if not m:
            continue
        pid = int(m.group(1))
        harness, tier = routing.get(pid, ("unknown", "?"))
        baseline, best, improved = parse_results_tsv(d / "results.tsv")
        summaries.append(
            ProjectSummary(
                pid=pid,
                dir_name=d.name,
                harness=harness,
                tier=tier,
                baseline=baseline,
                best=best,
                improved=improved,
            )
        )

    summaries.sort(key=lambda s: s.pid)
    return total_manifest, summaries


def build_readme(total_manifest: int, projects: list[ProjectSummary]) -> str:
    scaffolded = len(projects)
    poc_count = sum(1 for p in projects if p.improved)
    baseline_count = scaffolded - poc_count

    lines: list[str] = [
        "# Harlequin",
        "",
        "**Showcase / Showroom** — a completed 108-idea Bayesian inference paradigm catalog and conceptual taxonomy ([`ONTOLOGY.md`](ONTOLOGY.md)), built with JAX, BlackJAX, and `uv`.",
        "",
        "> **Scope & Status:** `harlequin/shared/` is **frozen** as the proof-of-concept prototype harness for this showroom catalog. Serious adversarial-grade evaluation, real-posterior & Frontier benchmarks, GPU (`T4`) arenas, and verified leaderboard competition live in [`Numenomics/apin`](https://github.com/Numenomics/apin).",
        "",
        "## Catalog Status",
        "",
        f"- **Total cataloged**: `{scaffolded} / {total_manifest}`",
        f"- **PoC-verified (`PoC ✅`)**: `{poc_count}` (projects with a gate-passing PoC run beating baseline)",
        f"- **Baseline-only (`Baseline`)**: `{baseline_count}`",
        "",
        "## Graduation to `apin`",
        "",
        "Harlequin explores breadth across inference paradigms on fast synthetic targets. Promising paradigms graduate from this showroom into [`Numenomics/apin`](https://github.com/Numenomics/apin), where they are evaluated under v3's `(Output, Access, Workload)` model on real Stan posteriors, exact-truth Frontier cases, and GPU (`T4`) workloads using per-run reliability scoring $S(b, r)$. As ideas graduate, entries here will link to their verified `apin` records.",
        "",
        "## Architecture",
        "",
        "```text",
        "harlequin/",
        "├── shared/                    # Frozen PoC prototype harness (serious eval lives in Numenomics/apin)",
        "│   ├── __init__.py            # Freeze notice, jax_enable_x64=True & shared cache resolution",
        "│   ├── targets.py             # Held-in & held-out synthetic benchmark log-densities",
        "│   ├── metrics.py             # SWD, Energy Distance, RBF MMD, split-ESS, PSIS k_hat, TVD",
        "│   ├── gates.py               # CountedTarget, BudgetExceededError, T0-T5 gate helpers",
        "│   └── cache/                 # Pre-computed reference posteriors (gitignored)",
        "├── templates/                 # 6 output-representation harness templates & program.md",
        "├── scripts/                   # build_cache.py, launch_worktree.sh, update_readme.py",
        "├── projects/                  # 108 Bayesian inference paradigm PoCs (01..108)",
        "├── ONTOLOGY.md                # 6-axis conceptual taxonomy & Polishability Bridge",
        "└── orchestrator_manifest.json # Complete 108-project harness & tier routing table",
        "```",
        "",
        "## Ontology Summary (`ONTOLOGY.md`)",
        "",
        "Every project is routed by **6 Output Representations** (`templates/`) and **6 Exactness Tiers** (`shared/gates.py`):",
        "",
        "| Axis | Categories |",
        "| :--- | :--- |",
        "| **Output Representations** | `mcmc_stream`, `weighted_particles`, `tractable_density`, `implicit_generator`, `functional`, `certified_audit` |",
        "| **Exactness Tiers** | `T0` Finite-Sample Unbiased · `T1` Certified Containment · `T2` Asymptotically Exact · `T3` Tunable Stability · `T4` Projection/Generalization · `T5` Frequentist Coverage |",
        "| **Polishability Bridge** | Connects fast approximate solvers (`T3`/`T4`) to exact/unbiased inference (`T2`/`T0`/`T1`) via IS/PSIS, MCMC warm-start/preconditioning, and certified audits. |",
        "",
        "## Quickstart",
        "",
        "```bash",
        "# Install dependencies",
        "uv sync",
        "",
        "# Build reference cache (CPU)",
        "uv run python scripts/build_cache.py",
        "",
        "# Verify a project harness",
        "(cd projects/01_auto_bounding_pdmp && uv run python harness.py --no-log)",
        "",
        "# Regenerate this README scoreboard",
        "uv run python scripts/update_readme.py",
        "```",
        "",
        f"## 108-Project Scoreboard ({poc_count} PoC ✅ / {baseline_count} Baseline)",
        "",
        "| # | Project | Harness / Tier | Baseline (hi / ho) | Best (hi / ho) | Wall (s) | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for p in projects:
        pid_str = f"#{p.pid:02d}"
        proj_link = f"[{p.dir_name}](projects/{p.dir_name}/)"
        harness_tier = f"`{p.harness}` / `{p.tier}`"
        base_str = fmt_pair(p.baseline)
        best_str = fmt_pair(p.best)
        wall_str = fmt_wall(p.best)
        status_str = "PoC ✅" if p.improved else "Baseline"
        lines.append(
            f"| {pid_str} | {proj_link} | {harness_tier} | {base_str} | {best_str} | {wall_str} | {status_str} |"
        )

    lines.extend(
        [
            "",
            "## License",
            "",
            "Licensed under the [Apache License, Version 2.0](LICENSE).",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    total_manifest, projects = collect_projects()
    content = build_readme(total_manifest, projects)
    README_PATH.write_text(content, encoding="utf-8")
    poc_count = sum(1 for p in projects if p.improved)
    print(
        f"Updated {README_PATH.name}: {len(projects)}/{total_manifest} projects "
        f"({poc_count} PoC, {len(projects) - poc_count} Baseline)."
    )


if __name__ == "__main__":
    main()
