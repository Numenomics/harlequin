#!/usr/bin/env python3
"""Regenerate README.md as a showroom catalog from orchestrator_manifest.json and projects/*/README.md."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "orchestrator_manifest.json"
PROJECTS_DIR = ROOT / "projects"
README_PATH = ROOT / "README.md"

REPRESENTATION_META: list[tuple[str, str, str]] = [
    (
        "mcmc_stream",
        "Correlated sample streams",
        "Markov chains and particle flows returning correlated posterior draws.",
    ),
    (
        "weighted_particles",
        "Weighted particle clouds",
        "Particle sets with importance or path weights and normalizing-constant estimates.",
    ),
    (
        "tractable_density",
        "Explicit tractable densities",
        "Normalized densities q(theta) supporting direct sampling, exact log_q evaluation, and importance polishing.",
    ),
    (
        "implicit_generator",
        "Implicit pushforward generators",
        "Direct sample generators without a tractable log_q density.",
    ),
    (
        "functional",
        "Sampling-free functionals",
        "Direct estimates of moments, marginals, quantiles, or log evidence without full posterior sampling.",
    ),
    (
        "certified_audit",
        "Certified sets and audits",
        "Deterministic enclosures, moment bounds, failure detectors, and adversarial fuzzers.",
    ),
]


@dataclass
class ProjectEntry:
    pid: int
    dir_name: str
    title: str
    summary: str
    representation: str
    tier: str


def load_manifest_routing(manifest_path: Path) -> tuple[int, dict[int, tuple[str, str]]]:
    """Return (total_projects, {pid: (representation_key, tier)})."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    total = int(data.get("total_projects", 108))
    routing: dict[int, tuple[str, str]] = {}
    for harness_file, tiers in data.get("harnesses", {}).items():
        rep = re.sub(r"^harness_", "", harness_file)
        rep = re.sub(r"\.py$", "", rep)
        for tier, pids in tiers.items():
            for pid in pids:
                routing[int(pid)] = (rep, tier)
    return total, routing


def parse_project_readme(readme_path: Path, fallback_name: str) -> tuple[str, str]:
    """Extract (title, first_sentence_summary) from a project's README.md."""
    if not readme_path.exists():
        return fallback_name, ""

    text = readme_path.read_text(encoding="utf-8").strip()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]

    title = fallback_name
    summary = ""
    for block in blocks:
        if block.startswith("# "):
            heading = block.splitlines()[0][2:].strip()
            heading = re.sub(r"^\d+\s*[·:.-]\s*", "", heading).strip()
            if heading:
                title = heading
            continue
        if block.startswith("|") or block.startswith("#") or block.startswith(">"):
            continue
        collapsed = " ".join(line.strip() for line in block.splitlines())
        # Take the first sentence for a crisp table cell; keep full paragraph if short.
        if len(collapsed) > 170:
            m = re.match(r"^(.+?\.)(?:\s+[A-Z`$\(]|$)", collapsed)
            if m and len(m.group(1)) >= 40:
                collapsed = m.group(1)
        summary = collapsed.replace("|", "\\|")
        break

    return title, summary


def collect_projects() -> tuple[int, list[ProjectEntry]]:
    total_manifest, routing = load_manifest_routing(MANIFEST_PATH)
    entries: list[ProjectEntry] = []

    for d in sorted(PROJECTS_DIR.iterdir()):
        if not d.is_dir():
            continue
        m = re.match(r"^(\d+)_", d.name)
        if not m:
            continue
        pid = int(m.group(1))
        rep, tier = routing.get(pid, ("unknown", "?"))
        title, summary = parse_project_readme(d / "README.md", d.name)
        entries.append(
            ProjectEntry(
                pid=pid,
                dir_name=d.name,
                title=title,
                summary=summary,
                representation=rep,
                tier=tier,
            )
        )

    entries.sort(key=lambda e: e.pid)
    return total_manifest, entries


def build_readme(total_manifest: int, projects: list[ProjectEntry]) -> str:
    by_rep: dict[str, list[ProjectEntry]] = {}
    for p in projects:
        by_rep.setdefault(p.representation, []).append(p)

    tier_counts: dict[str, int] = {}
    for p in projects:
        tier_counts[p.tier] = tier_counts.get(p.tier, 0) + 1
    tier_summary = ", ".join(
        f"`{t}`: {tier_counts[t]}" for t in sorted(tier_counts)
    )

    lines: list[str] = [
        "# Harlequin",
        "",
        f"A {total_manifest}-idea Bayesian inference showroom and taxonomy ([`ONTOLOGY.md`](ONTOLOGY.md)), built in JAX, BlackJAX, and `uv`. Each folder under `projects/` holds one self-contained prototype, a verification harness, and a README describing the math, guarantees, and failure modes.",
        "",
        "**Live sampler showroom: [Inference Atlas](https://numenomics-mcmc-viz.m0hawk.workers.dev)**. Every Numenomics paper sampler and the Cascade flagship, running in your browser on 12 posteriors, each beside NUTS.",
        "",
        "> **Scope:** `shared/` is frozen as a lightweight prototype verification harness for this catalog. Real-posterior benchmarks, Frontier cases, GPU workloads, and leaderboard evaluation live in [`Numenomics/apin`](https://github.com/Numenomics/apin).",
        "",
        "## Inference Atlas",
        "",
        "[`atlas/`](atlas/README.md) is the interactive showroom: samplers from the Numenomics papers and the Numenomics Cascade flagship, running the real `numenomics` engine compiled to WebAssembly on twelve 2D posteriors, each beside NUTS. Live at [numenomics-mcmc-viz.m0hawk.workers.dev](https://numenomics-mcmc-viz.m0hawk.workers.dev).",
        "",
        "## Catalog overview",
        "",
        f"- Total ideas cataloged: `{len(projects)} / {total_manifest}`",
        f"- Exactness tiers: {tier_summary}",
        "- Every project includes an executable `harness.py` that checks mathematical invariants, evaluation budgets, and synthetic target accuracy.",
        "",
        "## Graduation to `apin`",
        "",
        "Harlequin explores breadth across inference ideas on fast synthetic targets. Promising methods graduate from this showroom into [`Numenomics/apin`](https://github.com/Numenomics/apin), where they are tested under the `(Output, Access, Workload)` evaluation model on real Stan posteriors, exact-truth Frontier cases, and GPU workloads. As ideas graduate, entries here will link to their `apin` records.",
        "",
        "## Repository layout",
        "",
        "```text",
        "harlequin/",
        "├── atlas/                     # Inference Atlas: Rust/WASM sampler showroom on the numenomics engine",
        "├── shared/                    # Frozen prototype harness (serious benchmarks live in Numenomics/apin)",
        "│   ├── __init__.py            # Freeze notice, jax_enable_x64=True, shared cache resolution",
        "│   ├── targets.py             # Held-in and held-out synthetic benchmark log-densities",
        "│   ├── metrics.py             # SWD, Energy Distance, RBF MMD, split-ESS, PSIS k_hat, TVD",
        "│   ├── gates.py               # MeteredTarget, CountedTarget, ExecToken, T0-T5 gate helpers",
        "│   └── cache/                 # Pre-computed reference posteriors (gitignored)",
        "├── templates/                 # 6 output-representation harness templates and brief template",
        "├── scripts/                   # build_cache.py, update_readme.py",
        f"├── projects/                  # {total_manifest} Bayesian inference prototypes (01..{total_manifest})",
        "├── ONTOLOGY.md                # 6-axis taxonomy and Polishability Bridge",
        f"└── orchestrator_manifest.json # Complete {total_manifest}-project representation and tier routing table",
        "```",
        "",
        "## Ontology summary",
        "",
        "Every idea sits at one output representation (`templates/`) and one exactness tier (`shared/gates.py`). See [`ONTOLOGY.md`](ONTOLOGY.md) for definitions.",
        "",
        "| Axis | Categories |",
        "| :--- | :--- |",
        "| Output representations | `mcmc_stream`, `weighted_particles`, `tractable_density`, `implicit_generator`, `functional`, `certified_audit` |",
        "| Exactness tiers | `T0` Finite-sample unbiased, `T1` Certified containment, `T2` Asymptotically exact, `T3` Tunable stability, `T4` Structural projection, `T5` Frequentist coverage |",
        "| Polishability bridge | Promotes fast `T3`/`T4` approximations to `T2`/`T0`/`T1` via importance sampling, MCMC preconditioning, or certified audits. |",
        "",
        "## Quickstart",
        "",
        "```bash",
        "# Install dependencies",
        "uv sync",
        "",
        "# Enable the >200 KB pre-commit blob guard (once per clone)",
        "git config core.hooksPath .githooks",
        "",
        "# Build reference cache on CPU",
        "uv run python scripts/build_cache.py",
        "",
        "# Run a project verification harness",
        "(cd projects/01_auto_bounding_pdmp && uv run python harness.py --no-log)",
        "",
        "# Regenerate this catalog README",
        "uv run python scripts/update_readme.py",
        "```",
        "",
        f"## {total_manifest}-idea catalog",
        "",
    ]

    for rep_key, heading, blurb in REPRESENTATION_META:
        group = by_rep.get(rep_key, [])
        lines.append(f"### {heading} ({len(group)})")
        lines.append("")
        lines.append(blurb)
        lines.append("")
        lines.append("| # | Idea | Tier | Summary |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for p in group:
            pid_str = f"#{p.pid:02d}"
            link = f"[{p.title}](projects/{p.dir_name}/README.md)"
            lines.append(f"| {pid_str} | {link} | `{p.tier}` | {p.summary} |")
        lines.append("")

    lines.extend(
        [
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
    print(f"Updated {README_PATH.name}: {len(projects)}/{total_manifest} ideas indexed across 6 output representations.")


if __name__ == "__main__":
    main()
