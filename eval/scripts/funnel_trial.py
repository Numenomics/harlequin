#!/usr/bin/env python3
"""Compare the hand-coded density, joint graph and marginalized graph."""

import argparse
import json
import os
from pathlib import Path

from run_benchmarks import PAPER, build, digest, metadata, run_worker, validate

ARMS = ("opaque", "joint", "marginal")
SEEDS = (0, 1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    binary = build(
        PAPER, "funnel", "--features", "stopping-trial", "--example", "funnel"
    )
    meta = metadata("funnel-trial", {"funnel": binary})
    meta.update(
        arms=ARMS, seeds=SEEDS, refinement=[True, False], features=["stopping-trial"]
    )
    env = {**os.environ, "RAYON_NUM_THREADS": str(meta["threads"])}
    folder.mkdir(parents=True, exist_ok=False)
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    path = folder / "records.jsonl"
    groups = {True: [], False: []}
    jobs = [
        ("nutpie", "nutpie_neals_funnel_10d", arm, seed)
        for seed in SEEDS
        for arm in ARMS
    ]
    with path.open("x") as stream:
        for i, job in enumerate(jobs):
            _, _, arm, seed = job
            for refine in (True, False) if i % 2 == 0 else (False, True):
                row = run_worker(
                    job, [binary, arm, str(seed), str(refine).lower()], env
                )
                if row["status"] in ("timeout", "worker_failed"):
                    row["refine"] = refine
                elif row["refine"] != refine or (not refine and row["polished"]):
                    raise ValueError("Worker returned wrong refinement policy")
                groups[refine].append(row)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    for rows in groups.values():
        validate(rows, jobs)
    meta["records_sha256"] = digest(path)
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Validated {2 * len(jobs)} runs in {folder}")


if __name__ == "__main__":
    main()
