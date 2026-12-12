#!/usr/bin/env python3
"""DEPRECATED / ARCHIVED: Run the pinned Atlas and posterior design, one process per seed.

Live benchmarking now runs exclusively through Numenomics/apin (`apin` Spine).
`harlequin/eval/` is retired as a live benchmark runner and remains only as a
static historical archive + web viewer for frozen legacy releases and `apin`
`run.json` records.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT.parents[1] / "numenomics"
BAKEOFF = ENGINE / "benchmarks/vnext_bakeoff"
FRIENDS = ENGINE / "benchmarks/friends_benchmark"
EXTRA = ("friends/friends_stdout.txt", "vnext_bakeoff/vnext_vs_v02.json")
PAPER = ENGINE / "benchmarks/paper_evals"
PROTOCOL = ROOT / "protocol.json"
DESIGN = json.loads(PROTOCOL.read_text())
KEYS = ("suite", "target", "method", "seed")
TIMEOUT = 30
MODES = ("atlas-check", "posterior-dev", "release")


def schedule(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown run mode {mode}")
    for suite, spec in DESIGN.items():
        if mode == "atlas-check" and suite != "atlas":
            continue
        if mode == "posterior-dev" and suite in ("atlas", "ood_heldout"):
            continue
        for target, method, seed in itertools.product(
            spec["targets"], spec["methods"], spec["seeds"]
        ):
            if mode == "atlas-check" and method not in ("vnext", "vnext_eps004"):
                continue
            yield suite, target, method, seed


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revision(root):
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root):
        raise ValueError(f"Commit changes before measuring {root.name}")
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()


def build(path, name, *options):
    args = [
        "cargo",
        "build",
        "--locked",
        "--release",
        "--message-format=json-render-diagnostics",
        *options,
    ]
    root = ROOT.parent if path == ROOT / "atlas-bench" else ENGINE
    before = revision(root)
    output = subprocess.check_output(args, cwd=path, text=True)
    if revision(root) != before:
        raise ValueError(f"Checkout changed while building {name}")
    for line in output.splitlines():
        obj = json.loads(line)
        if obj.get("executable") and obj["target"]["name"] == name:
            return Path(obj["executable"])
    raise ValueError(f"No executable for {name}")


def metadata(mode, programs):
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    threads = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )
    if not threads:
        raise ValueError("CPU count unavailable")
    # Both target registries embed their data or generate it deterministically.
    sources = [
        ROOT.parent / "atlas/rust/src/targets.rs",
        ROOT.parent / "atlas/rust/src/rng.rs",
        *sorted((PAPER / "src/suites").glob("*.rs")),
        PAPER / "src/math.rs",
    ]
    return {
        "version": 1,
        "mode": mode,
        "started_utc": datetime.now(UTC).isoformat(),
        "harness": revision(ROOT.parent),
        "engine": revision(ENGINE),
        "protocol_sha256": digest(PROTOCOL),
        "target_and_data_sha256": {
            str(p.relative_to(ENGINE.parent)): digest(p) for p in sources
        },
        "binary_sha256": {k: digest(v) for k, v in programs.items()},
        "device": "cpu",
        "cpu": cpu,
        "platform": platform.platform(),
        "threads": threads,
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True).strip(),
        "profile": "release",
        "rustflags": os.getenv("RUSTFLAGS", ""),
        "timeout_s": TIMEOUT,
        "cascade": {
            "warmup": "adaptive",
            "epsilon": 0.1,
            "atlas_tight_epsilon": 0.04,
            "budget_evals": 5_000_000,
            "posterior_seed_offset": 0x5EED0000,
        },
        "atlas": {
            "target_seed": 1,
            "score_limit": 1500,
            "bins": 20,
            "subdivisions": 6,
            "warmup": "method defaults",
        },
        "nuts": {"chains": 4, "warmup": 500, "draws": 500, "seed_offset": 0xA0750000},
    }


def classify(row):
    rhat, divs = row.get("max_rhat"), row.get("divs")
    diagnostics = (
        None if rhat is None or divs is None else 0 < rhat <= 1.01 and divs == 0
    )
    return {
        "completed": row["status"] == "ok",
        "has_draws": None if row.get("draws") is None else row["draws"] > 0,
        "diagnostics_pass": diagnostics,
        "reference_error": {
            k: row[k]
            for k in ("tv", "mean_err", "sd_err", "sliced_w1")
            if row.get(k) is not None
        },
    }


def execute(job, programs, env):
    suite, target, method, seed = job
    atlas = suite == "atlas"
    command = (
        [programs["atlas"], target, method, str(seed)]
        if atlas
        else [
            programs["posterior"],
            "--worker",
            "--suite",
            suite,
            "--target",
            target,
            "--method",
            method,
            "--seed",
            str(seed),
        ]
    )
    return run_worker(job, command, env)


def run_worker(job, command, env):
    suite, target, method, _seed = job
    atlas = suite == "atlas"
    identity = dict(zip(KEYS, job))
    if not atlas:
        identity.update(
            dim=DESIGN[suite]["targets"][target], locked_ood=suite == "ood_heldout"
        )
    start = time.monotonic()
    try:
        p = subprocess.run(
            command, env=env, timeout=TIMEOUT, capture_output=True, check=True
        )
        row = json.loads(p.stdout)
        if atlas:
            row["suite"] = "atlas"
        if (
            any(row.get(k) != v for k, v in identity.items())
            or not row.get("status")
            or "draws" not in row
        ):
            raise ValueError(f"Worker output does not match the protocol for {job}")
        if row["status"] == "unknown_method":
            raise ValueError(f"Unknown method {method}")
    except subprocess.TimeoutExpired as exc:
        row = {**identity, "status": "timeout"}
        for line in (exc.stderr or b"").splitlines():
            if line.startswith(b"benchmark_phase "):
                row["last_phase"] = line.split()[-1].decode()
    except (subprocess.CalledProcessError, OSError, json.JSONDecodeError) as exc:
        row = {**identity, "status": "worker_failed", "reason": type(exc).__name__}
        if isinstance(exc, subprocess.CalledProcessError):
            row["exit_code"] = exc.returncode
    row["wall_s"] = time.monotonic() - start
    row.setdefault("time_s", row["wall_s"])
    if row.get("draws") is None or method in ("MultiPathfinder", "TailFlow_SBI"):
        row["divs"] = None
    return {**row, **classify(row)}


def validate(rows, expected):
    pending = set(expected)
    if not pending:
        raise ValueError("Empty schedule")
    for row in rows:
        key = tuple(row[k] for k in KEYS)
        if type(key[-1]) is not int or key not in pending:
            raise ValueError(f"Duplicate or unexpected run {key}")
        pending.remove(key)
        suite, target, _method, _ = key
        if suite != "atlas" and (
            row.get("dim") != DESIGN[suite]["targets"][target]
            or row.get("locked_ood") is not (suite == "ood_heldout")
        ):
            raise ValueError(f"Target definition mismatch for {key}")
        if row.get("wall_s") is None or row.get("time_s") is None:
            raise ValueError(f"Missing timing for {key}")
        if any(
            row.get(k) is not None and type(row[k]) is not int
            for k in ("draws", "divs")
        ):
            raise ValueError(f"Noninteger count for {key}")
        if row.get("tv") is not None and row["tv"] > 1.0:
            raise ValueError(f"Out-of-range TV for {key}")
        if not row.get("status") or any(
            k not in row or row[k] != v for k, v in classify(row).items()
        ):
            raise ValueError(f"Invalid observations for {key}")
        for k in (
            "wall_s",
            "time_s",
            "tv",
            "draws",
            "max_rhat",
            "divs",
            "mean_err",
            "sd_err",
            "sliced_w1",
        ):
            v = row.get(k)
            if v is not None and (
                type(v) not in (int, float) or not math.isfinite(v) or v < 0
            ):
                raise ValueError(f"Invalid {k} for {key}")
        if row["completed"] and not row["has_draws"]:
            raise ValueError(f"No draws for completed run {key}")
    if pending:
        raise ValueError(f"{len(pending)} missing runs, including {min(pending)}")


def read_run(folder, mode, rev):
    meta = json.loads((folder / "manifest.json").read_text())
    path = folder / "records.jsonl"
    if (
        meta["version"] != 1
        or meta["mode"] != mode
        or not meta["engine"].startswith(rev)
        or meta["protocol_sha256"] != digest(PROTOCOL)
        or meta.get("records_sha256") != digest(path)
    ):
        raise ValueError("Run manifest mismatch")
    if mode == "release" and any(
        meta["auxiliary_sha256"][name] != digest(folder / name) for name in EXTRA
    ):
        raise ValueError("Auxiliary result hash mismatch")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    validate(rows, schedule(mode))
    return meta, rows


def auxiliary(folder, programs, env):
    """Keep the original high-dimensional and applied scoring contracts."""
    high = folder / "vnext_bakeoff"
    high.mkdir()
    (folder / "friends").mkdir()
    scorer = [sys.executable, BAKEOFF / "score_vnext_bakeoff.py"]
    inputs = high / "inputs.json"
    raw = high / "raw.json"
    subprocess.run(
        [*scorer, "prepare", "--repo-root", ENGINE, "--out", inputs],
        env=env,
        check=True,
    )
    subprocess.run([programs["highd"], inputs, raw], env=env, check=True)
    subprocess.run(
        [*scorer, "score", "--raw-json", raw, "--out-dir", high], env=env, check=True
    )
    with (folder / EXTRA[0]).open("x") as out:
        subprocess.run([programs["friends"]], stdout=out, env=env, check=True)
    return {
        name: digest(folder / name)
        for name in (*EXTRA, "vnext_bakeoff/inputs.json", "vnext_bakeoff/raw.json")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    programs = {}
    if args.mode != "posterior-dev":
        programs["atlas"] = build(ROOT / "atlas-bench", "atlas-bench")
    if args.mode != "atlas-check":
        programs["posterior"] = build(PAPER, "paper_evals")
    if args.mode == "release":
        from importlib.metadata import version

        versions = {
            dep: version(dep)
            for dep in ("jax", "jaxlib", "numpy", "scipy", "blackjax", "optax", "torch")
        }
        programs["highd"] = build(BAKEOFF / "rust_vnext_bakeoff", "vnext_rust_bakeoff")
        programs["friends"] = build(FRIENDS, "friends_benchmark")
    meta = metadata(args.mode, programs)
    if args.mode == "release":
        meta["packages"] = versions
        meta["friends"] = {"seed": 42, "classical_timeout_s": 45, "nn_timeout_s": 60}
        meta["highd"] = {
            "seeds": [0, 1, 2],
            "cascade_timeout_s": 90,
            "ddm_timeout_s": 180,
        }
    env = {**os.environ, "RAYON_NUM_THREADS": str(meta["threads"])}
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = args.output / "manifest.json"
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    path = args.output / "records.jsonl"
    rows = []
    with path.open("x") as out:
        for job in schedule(args.mode):
            row = execute(job, programs, env)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            rows.append(row)
    validate(rows, schedule(args.mode))
    if args.mode == "release":
        meta["auxiliary_sha256"] = auxiliary(args.output, programs, env)
    meta["records_sha256"] = digest(path)
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Validated {len(rows)} runs in {args.output}")


if __name__ == "__main__":
    main()
