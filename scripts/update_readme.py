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
    total = int(data["total_projects"])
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
        f"Harlequin holds {total_manifest} Bayesian inference prototypes in JAX, the browser-based [Inference Atlas](https://atlas.numenomics.com), and the [benchmark archive](https://eval.numenomics.com).",
        "",
        "- [Inference Atlas](https://atlas.numenomics.com) compiles the [Numenomics Rust engine](https://github.com/Numenomics/numenomics) ([numenomics.com](https://numenomics.com)) to WebAssembly and runs 26 samplers side by side with NUTS in the browser. See [`atlas/README.md`](atlas/README.md).",
        "- [Benchmark results](https://eval.numenomics.com) displays the frozen `apin` Referee v2 three-lane bake-off (`v05_sota`) alongside earlier Cascade development releases. See [`eval/README.md`](eval/README.md).",
        f"- The [prototype catalog](ONTOLOGY.md) organizes {total_manifest} executable JAX experiments (`projects/01..{total_manifest}`) across six output representations and six exactness tiers, linked to the [research papers](https://papers.numenomics.com).",
        "",
        "## Catalog overview",
        "",
        f"- Total ideas cataloged: `{len(projects)} / {total_manifest}`",
        f"- Exactness tiers: {tier_summary}",
        "- Every project includes an executable `harness.py` checking invariants, evaluation budgets, and synthetic target accuracy.",
        "- [Sixteen ways to spend 256 posterior queries](projects/planar_posterior.md) compares the planar experiments (`146`–`161`) and links to the Fermi Sea sheet in Atlas.",
        "",
        "## Prototype checks vs. independent evaluation (`apin`)",
        "",
        "The shared harness in `shared/` screens ideas quickly on small synthetic log-densities. Independent benchmarking and public leaderboards live in [`Numenomics/apin`](https://github.com/Numenomics/apin) ([apin.numenomics.com](https://apin.numenomics.com)), which scores submissions under fixed budgets and secret-salted affine transforms across `dev` / `val` / `holdout` Stan bundles, Frontier geometries, and GPU targets (using continuous single-run `open_score` on live boards and paired split-reference Bias-ESS in Referee v2 bake-offs).",
        "",
        "## Repository layout",
        "",
        "```text",
        "harlequin/",
        "├── atlas/                     # Inference Atlas: Rust/WASM 2D sampler visualizer (atlas.numenomics.com)",
        "├── eval/                      # Static benchmark viewer and archived releases (eval.numenomics.com)",
        "├── shared/                    # Synthetic prototype harness (independent benchmarks live in Numenomics/apin)",
        "│   ├── __init__.py            # Freeze notice, jax_enable_x64=True, shared cache resolution",
        "│   ├── targets.py             # Held-in and held-out synthetic benchmark log-densities",
        "│   ├── metrics.py             # SWD, Energy Distance, RBF MMD, split-ESS, PSIS k_hat, TVD",
        "│   ├── gates.py               # MeteredTarget, CountedTarget, ExecToken, T0-T5 gate helpers",
        "│   └── cache/                 # Pre-computed reference posteriors (gitignored)",
        "├── templates/                 # 6 output-representation harness templates, planar template, and brief template",
        "├── scripts/                   # build_cache.py, update_readme.py",
        f"├── projects/                  # {total_manifest} Bayesian inference prototypes (01..{total_manifest})",
        "├── ONTOLOGY.md                # Six output representations, six exactness tiers, and polishing assumptions",
        f"└── orchestrator_manifest.json # {total_manifest}-project primary representation and tier routing table",
        "```",
        "",
        "## Ontology summary",
        "",
        "Each project has one primary output representation (`templates/`) and one primary exactness tier (`shared/gates.py`). See [`ONTOLOGY.md`](ONTOLOGY.md) for gate definitions and assumptions.",
        "",
        "| Dimension | Categories |",
        "| :--- | :--- |",
        "| Output representations | `mcmc_stream`, `weighted_particles`, `tractable_density`, `implicit_generator`, `functional`, `certified_audit` |",
        "| Exactness tiers | `T0` Finite-sample unbiased, `T1` Certified containment, `T2` Asymptotically exact, `T3` Tunable stability, `T4` Structural projection, `T5` Frequentist coverage |",
        "| Polishing routes | Upgrade `T3`/`T4` approximations via importance weighting (given support coverage and tail control), Metropolis/SIR kernels, or interval audits. |",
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
        "# Build reference cache on CPU (needed for standard targets; planar projects 146..161 need no cache)",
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
