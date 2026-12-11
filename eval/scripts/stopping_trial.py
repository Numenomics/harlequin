#!/usr/bin/env python3
"""Compare the production and capped stationary stopping rules on development cases."""

import argparse
import json
import os
from pathlib import Path

from run_benchmarks import (
    PAPER,
    build,
    digest,
    metadata,
    run_worker,
    schedule,
    validate,
)

# Fixed before the paired run. Six near misses plus two reference checks.
# Count the funnel only once even though it appears in two suites.
TARGETS = (
    "hg14_logistic_german",
    "hg14_hier_logistic",
    "pf_earnings_reg",
    "pf_glm_binomial",
    "sbibm_bernoulli_glm",
    "sbibm_sir_epidemic",
    "nutpie_neals_funnel_10d",
    "sbibm_gaussian_mixture",
)
POLICIES = ("current", "capped")


def cases():
    jobs = [
        job
        for job in schedule("posterior-dev")
        if job[1] in TARGETS and job[2] == "Cascade_vNext"
    ]
    if len(jobs) != len(TARGETS) * 3 or {j[1] for j in jobs} != set(TARGETS):
        raise ValueError("Unexpected development cohort")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    jobs = cases()
    binary = build(
        PAPER, "stopping", "--features", "stopping-trial", "--example", "stopping"
    )
    meta = metadata("stopping-trial", {"stopping": binary})
    meta.update(
        targets=TARGETS, policies=POLICIES, seeds=[0, 1, 2], features=["stopping-trial"]
    )
    env = {**os.environ, "RAYON_NUM_THREADS": str(meta["threads"])}
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "chains").mkdir()
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    path = folder / "records.jsonl"
    groups = {p: [] for p in POLICIES}
    with path.open("x") as stream:
        for i, job in enumerate(jobs):
            _, target, _, seed = job
            # Alternate execution order to balance any first-run effect.
            for arm in POLICIES if i % 2 == 0 else POLICIES[::-1]:
                chains = folder / "chains" / f"{target}-{seed}-{arm}.json"
                row = run_worker(job, [binary, target, str(seed), arm, chains], env)
                if row["status"] in ("timeout", "worker_failed"):
                    chains.unlink(missing_ok=True)
                    row["policy"] = arm
                elif row["policy"] != arm:
                    raise ValueError("Worker returned wrong stopping policy")
                else:
                    row["chains_sha256"] = digest(chains)
                groups[arm].append(row)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    for arm, rows in groups.items():
        validate(rows, jobs)
        print(
            arm,
            len(rows),
            "runs,",
            sum(r["completed"] and r["diagnostics_pass"] is True for r in rows),
            "passes",
        )
    meta["records_sha256"] = digest(path)
    manifest.write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
