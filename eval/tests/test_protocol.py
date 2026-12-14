import json
import re
import statistics
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_benchmarks as runs
import export_v05_apin_release as bakeoff
from build_release_json import atlas_summary, posterior_summary
from stopping_trial import cases

EVAL_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = EVAL_ROOT / "web" / "data"
ARCHIVED = ["9ed045a", "3c665b32", "bcddd967", "4527f33"]


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.jobs = [
            ("pathfinder", "pf_earnings_reg", method, seed)
            for method, seed in [
                ("Cascade_vNext", 0),
                ("Cascade_vNext", 1),
                ("Cascade_vNext", 2),
                ("MultiPathfinder", 0),
            ]
        ]
        self.rows = []
        for job, detail in zip(
            self.jobs,
            [
                {"status": "timeout"},
                {"status": "ok", "draws": 10},
                {
                    "status": "incomplete",
                    "draws": 25,
                    "max_rhat": 1.006,
                    "divs": 0,
                    "mean_err": 0.2,
                },
                {"status": "ok", "draws": 500, "min_ess": 42},
            ],
        ):
            row = dict(
                zip(runs.KEYS, job),
                dim=5,
                locked_ood=False,
                time_s=0.5,
                wall_s=0.6,
                **detail,
            )
            self.rows.append({**row, **runs.classify(row)})

    def test_schedule(self):
        self.assertEqual(len(set(runs.schedule("release"))), 3400 + 231)
        self.assertEqual(len(set(runs.schedule("atlas-check"))), 340)
        self.assertEqual(len(set(runs.schedule("posterior-dev"))), 159)
        self.assertFalse(
            any(job[0] == "ood_heldout" for job in runs.schedule("posterior-dev"))
        )

    def test_stopping_trial_excludes_locked_cases_and_duplicate_funnel(self):
        self.assertEqual(len(set(cases())), 24)
        self.assertFalse(any(job[0] == "ood_heldout" for job in cases()))
        self.assertEqual(sum("funnel" in job[1] for job in cases()), 3)

    def test_borderline_failure_survives_export(self):
        row = {**self.rows[1], "max_rhat": 1.0100001, "divs": 0}
        row.update(runs.classify(row))
        cell = posterior_summary([row])["targets"][0]["methods"]["Cascade_vNext"]
        self.assertFalse(cell["gate"])
        self.assertGreater(cell["seeds"]["max_rhat"][0], 1.01)

    def test_partial_draws_and_unsupported_metrics(self):
        runs.validate(self.rows, self.jobs)
        summary = posterior_summary(self.rows)["targets"][0]["methods"]
        seeds = summary["Cascade_vNext"]["seeds"]
        self.assertEqual(seeds["diagnostics_pass"], [None, None, True])
        self.assertEqual(seeds["has_draws"], [None, True, True])
        self.assertEqual(seeds["completed"], [False, True, False])
        self.assertEqual(seeds["mean_err"], [None, None, 0.2])
        self.assertIsNone(summary["MultiPathfinder"]["gate"])

    def test_invalid_schedules(self):
        for rows in [
            self.rows[1:],
            self.rows + [self.rows[0]],
            self.rows[:-1] + [self.rows[1]],
            [{**self.rows[0], "seed": 44}] + self.rows[1:],
        ]:
            with self.assertRaises(ValueError):
                runs.validate(rows, self.jobs)

    def test_timeout_and_crash(self):
        for error, status in [
            (subprocess.TimeoutExpired("worker", 30), "timeout"),
            (subprocess.CalledProcessError(-9, "worker"), "worker_failed"),
        ]:
            with patch("subprocess.run", side_effect=error):
                row = runs.execute(self.jobs[0], {"posterior": "paper_evals"}, {})
                self.assertEqual(row["status"], status)
                self.assertIsNone(row["diagnostics_pass"])
                self.assertIsNone(row["has_draws"])
                runs.validate([row], [self.jobs[0]])

    def test_incomplete_tv_is_retained_and_unranked(self):
        rows = [
            {
                "target": "banana",
                "method": "vnext",
                "seed": i,
                "tv": 0.01,
                "ok": i == 0,
                "completed": i == 0,
                "time_s": 1,
                "draws": 5,
                "ess": None,
                "evals": 100,
            }
            for i in [0, 1]
        ]
        cell = atlas_summary(rows, False)["cells"]["banana"]["vnext"]
        self.assertEqual(cell["seeds"]["tv"], [0.01, 0.01])
        self.assertIsNone(cell["rank"])

    def test_manifest(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            path = folder / "records.jsonl"
            path.write_text("\n".join(map(json.dumps, self.rows)))
            (folder / "manifest.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "engine": "a" * 40,
                        "mode": "posterior-dev",
                        "protocol_sha256": runs.digest(runs.PROTOCOL),
                        "records_sha256": runs.digest(path),
                    }
                )
            )
            with patch.object(runs, "schedule", return_value=self.jobs):
                runs.read_run(folder, "posterior-dev", "aaaaaaa")
                with self.assertRaises(ValueError):
                    runs.read_run(folder, "posterior-dev", "bbbbbbb")
                path.write_text("")
                with self.assertRaises(ValueError):
                    runs.read_run(folder, "posterior-dev", "aaaaaaa")


def _outcome(seed, case, method):
    """Deterministic runs; the models named after a failure mode exercise it."""
    failing = case in {"crash", "invalid", "abstain"}
    rung = None if failing else "Precision" if method == bakeoff.NUMENOMICS_WORKER else "Intermediate"
    return (
        case if failing else "ok",
        rung,
        {"Precision": 1000, "Intermediate": 62}.get(rung, 0),
        round(0.5 + 0.25 * seed + 0.01 * len(method), 4),
        0 if method == "walnutpie" else 1000 + 10 * seed,  # 0 = not recorded
    )


def _run_doc(profile, split, case_ids, methods, **override):
    """An ``apin.run.v1`` document whose ``per_case`` follows the source's ``collect()``."""
    cells, groups = [], {}
    for block in range(bakeoff.SEEDS * len(case_ids)):
        case = case_ids[block % len(case_ids)]
        for index, method in enumerate(methods):
            row = _outcome(block // len(case_ids), case, method)
            groups.setdefault((case, method), []).append(row)
            cells.append([f"b{block:04d}-m{index}", *row, 0])
    per_case = {}
    for (case, method), rows in sorted(groups.items()):
        usable = [r for r in rows if r[0] != "unavailable"]
        agg = {"n": len(rows), "status": dict(Counter(r[0] for r in rows))}
        if usable:
            pos_evals = [r[4] for r in usable if r[4] > 0]
            agg.update(
                reliability="ok",
                rungs=dict(Counter(r[1] or "none" for r in usable)),
                median_n_rel=statistics.median(r[2] for r in usable),
                median_wall_s=statistics.median(r[3] for r in usable),
                median_evals=statistics.median(pos_evals) if pos_evals else 0.0,
                rmst_s=statistics.median(r[3] for r in usable),
                bias_ess={"bias_ess": 500.0, "bias_ess_median": 700.0, "worst_group": "halfspace", "reliability": "ok"},
                median_compile_s=12.5,
            )
            if pos_evals:
                agg["evals_source"] = "worker_diagnostics" if method == bakeoff.NUMENOMICS_WORKER else "metered_logp_grad"
                agg["median_grad_evals"] = float(statistics.median(pos_evals))
        else:
            agg["reliability"] = None
        per_case.setdefault(case, {})[method] = agg
    doc = {
        "schema": bakeoff.RUN_SCHEMA, "plan_id": "test-plan", "split": split, "hardware_profile": profile,
        "budget": {
            "max_evaluations": 200000, "max_seconds": 60.0, "n_chains": 4,
            "threads": 1 if profile == "cpu-1" else 8,
            "warmup": 1000, "peer_max_evals": 0, "peer_timeout_seconds": 300.0,
        },
        "n_draws": 1000, "methods": list(methods), "case_ids": list(case_ids),
        "n_cells_planned": len(cells), "n_cells_collected": len(cells), "missing_cells": [], "n_missing": 0,
        "quarantined_shards": [], "quarantine_policy": "excluded", "drift_limit": 0.05,
        "shards": [{"shard": 0, "calibration": {"before_s": 0.09, "after_s": 0.09, "drift": 0.01, "limit": 0.05}}],
        "per_case": per_case, "rankings": {}, "cells": cells, "cells_columns": list(bakeoff.CELLS_COLUMNS),
    }
    doc.update(override)
    return doc


def _gpu_doc(case, minute):
    runs = []
    for method, bias_ess, rhat in ((bakeoff.GPU_COMPARATOR, 100.0, 1.02), (bakeoff.GPU_HERO, 150.0, 1.03)):
        runs.append({
            "id": f"snap:posterior:gpu-T4:gpu:{method}", "arena": "posterior", "output_contract": "distribution",
            "access_contract": "whitebox", "workload": "single", "hardware_profile": "gpu-T4", "suite": "gpu",
            "method": method, "primary_score": 0.5, "s_exploratory": 0.5, "s_standard": 0.5, "s_precision": None,
            "wall_s_median": 10.0, "state": "verified", "method_summary": f"{method} on the T4 lane.",
            "metrics": {"gpu": {"nvidia_smi": "Tesla T4, 15360 MiB, 580.82.07"}, "cases": [{
                "case": case, "bias_ess": bias_ess, "ok": "2/2", "wall_s": 10.0, "max_split_rhat": rhat,
                "min_ess_bulk": 40.0, "min_ess_tail": 50.0,
            }]},
        })
    return {
        "schema_version": bakeoff.GPU_SCHEMA, "generated_at": f"2026-12-12T00:{minute:02d}:00Z",
        "gpu": {"nvidia_smi": "Tesla T4, 15360 MiB, 580.82.07"}, "runs": runs, "stage_filter": {"cases": [case]},
    }


def _write(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")


def _status_totals(targets, method):
    """[ok, incomplete, timeout, other] over the per-seed statuses, as the viewer counts them."""
    totals = [0, 0, 0, 0]
    for target in targets:
        for status in target["methods"].get(method, {}).get("seeds", {}).get("status", []):
            totals[["ok", "incomplete", "timeout"].index(status) if status in {"ok", "incomplete", "timeout"} else 3] += 1
    return totals


class V05ExportTests(unittest.TestCase):
    """The v0.5 bake-off release: verified inputs, unmeasured diagnostics, fixed bytes."""

    METHODS = [bakeoff.NUMENOMICS_WORKER, "nutpie", "walnutpie"]
    EXCLUDED = ["sota_bakeoff_gput4_holdout_v1_pre_highd_fix.json"]

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        cases = ["toy_2d", "crash", "invalid", "abstain"]
        for suite, name in bakeoff.CPU_FILES:
            profile, split = suite.split("/")
            _write(self.dir / name, _run_doc(profile, split, cases, self.METHODS))
        for index, (suite, name) in enumerate(bakeoff.GPU_FILES):
            _write(self.dir / name, _gpu_doc(f"toy_gpu_{index}d", index + 1))
        friends = _run_doc("cpu-8", "applied", bakeoff.CLASSICAL_FRIENDS + bakeoff.BNN_FRIENDS, self.METHODS)
        for case in bakeoff.BNN_FRIENDS:
            for method in self.METHODS[1:]:
                friends["per_case"][case][method]["predictive_summary"] = {
                    "accuracy": 0.9, "mean_nll": 0.3, "elpd": -9.0, "ece": 0.05, "brier": 0.2,
                }
        _write(self.dir / bakeoff.FRIENDS[1], friends)
        _write(self.dir / self.EXCLUDED[0], _gpu_doc("toy_gpu_2d", 0))  # older than the rerun that replaced it

    def test_export_is_deterministic_compact_and_free_of_nan(self):
        first = bakeoff.serialize(bakeoff.build_release(self.dir))
        self.assertEqual(first, bakeoff.serialize(bakeoff.build_release(self.dir)))
        self.assertLess(len(first), bakeoff.MAX_BYTES)
        text = first.decode("utf-8")
        self.assertIsNone(re.search(r"\bNaN\b|Infinity", text))
        self.assertEqual(text, json.dumps(json.loads(text), separators=(",", ":"), ensure_ascii=False) + "\n")
        release = json.loads(text)
        self.assertEqual((release["rev"], release["date"], release["schema"]), ("v05_sota", "2026-12-14", 3))
        self.assertEqual(release["hardware_badge"], "apin bake-off · cpu-1/cpu-8/GPU")
        # completion counts every collected cell: three of the four toy models fail on both seeds
        self.assertEqual(release["summary"][0]["headline"], "18/54")
        self.assertEqual(release["summary"][0]["sub"], "CPU 12/48 · GPU 6/6")
        self.assertEqual(release["summary"][1]["headline"], "—")  # R̂ and divergences are unmeasured
        self.assertEqual(release["atlas"]["n_targets"], 0)
        self.assertEqual(release["highd"], {"n_targets": 0, "n_seeds": 0, "vnext_converged": 0, "gate": {"vnext": 0, "v02": 0}, "targets": []})

    def test_equivalence_ladder_and_capped_sizes(self):
        self.assertEqual(bakeoff.IID_SIZES, {
            "Precision": 1000, "Standard": 250, "Intermediate": 62, "Exploratory": 15, "none": 0
        })
        suite, filename = bakeoff.CPU_FILES[0]
        doc = _run_doc("cpu-1", "dev", ["toy_2d"], self.METHODS)
        agg = doc["per_case"]["toy_2d"][self.METHODS[0]]
        doc["cells"][0][3] = 804
        agg["median_n_rel"] = 902
        cell = bakeoff.cpu_targets(doc, suite, filename)[0]["methods"]["numenomics"]
        self.assertEqual(cell["apin"]["rungs"], "Precision×2")
        self.assertEqual(cell["seeds"]["n_rel"], [804, 1000])
        doc["cells"][0][3] = 1001
        with self.assertRaisesRegex(ValueError, "invalid n_rel"):
            bakeoff.cpu_targets(doc, suite, filename)

    def test_check_compares_exact_bytes_without_writing(self):
        out = self.dir / "export.json"
        args = [sys.executable, bakeoff.__file__, "--apin-dir", self.dir, "--out", out]
        subprocess.run(args, check=True, capture_output=True)
        subprocess.run([*args, "--check"], check=True, capture_output=True)
        out.write_bytes(b"{}")
        self.assertEqual(subprocess.run([*args, "--check"], capture_output=True).returncode, 1)
        self.assertEqual(out.read_bytes(), b"{}")

    @unittest.skipUnless(bakeoff.DEFAULT_APIN_DIR.is_dir(), "apin inputs unavailable")
    def test_unrounded_measures_across_all_lanes(self):
        payload = json.loads(bakeoff.DEFAULT_OUT.read_bytes())
        sources = {source["suite"]: json.loads((bakeoff.DEFAULT_APIN_DIR / source["file"]).read_bytes())
                   for source in payload["provenance"]["sources"]}
        friends = payload["friends"]
        self.assertEqual(len(friends["bnn_posterior"]), 27)
        rows = [(t["suite"], t["target"], k, v["apin"]) for t in payload["paper_evals"]["targets"]
                for k, v in t["methods"].items()]
        rows.extend(("cpu-8/applied", r["model"], r["method"], r["apin"])
                    for r in friends["classical"] + friends["bnn_posterior"])
        for suite, target, method, m in rows:
            doc = sources[suite]
            if suite.startswith("gpu"):
                run = next(r for r in doc["runs"] if r["method"] == method)
                for key in ["s_standard", "s_exploratory", "precision"]:
                    self.assertEqual(m[key], run[key])
                case = run["metrics"]["cases"][0]
                for key in ["bias_ess", "wall_s", "mean_err", "spread_err", "tail_err", "asinh_mmd",
                            "min_ess_bulk", "min_ess_tail", "max_split_rhat", "ok"]:
                    self.assertEqual(m[key], case[key])
            else:
                raw = method if method in doc["per_case"][target] else bakeoff.NUMENOMICS_WORKER
                case = doc["per_case"][target][raw]
                self.assertEqual(m["bias_ess"], case["bias_ess"]["bias_ess"])
                self.assertEqual(m["worst_group"], case["bias_ess"]["worst_group"])
                self.assertEqual(m["rungs"], bakeoff.compact_counts(case["rungs"]))
                for key in ["median_n_rel", "rmst_s", "reliability"]:
                    self.assertEqual(m[key], case[key])
                for key in ["wall_s", "compile_s", "evals"]:
                    raw_val = case["median_" + key]
                    self.assertEqual(m[key], raw_val if raw_val and raw_val > 0 else None)
                self.assertEqual(m.get("evals_source"), case.get("evals_source"))
                self.assertEqual(m.get("median_grad_evals"), case.get("median_grad_evals") or None)
                self.assertEqual(m.get("median_density_evals"), case.get("median_density_evals") or None)
                rate = m["bias_ess"] * 1000 / m["evals"] if m["evals"] else None
                self.assertEqual(m["bias_ess_per_1k_evals"], rate)
                if "routing" in case:
                    self.assertEqual(m["routing_kernel"], bakeoff.compact_counts(case["routing"]["kernel"]))
                if "predictive_summary" in case:
                    pred = next(r for r in friends["nn_bnn"] if r["model"] == target and r["method"] == method)
                    for key, value in case["predictive_summary"].items():
                        self.assertEqual(pred[key], value)
            self.assertEqual(m["bias_ess_per_s"], m["bias_ess"] / m["wall_s"])

    def test_committed_release_fits_the_budget(self):
        committed = bakeoff.DEFAULT_OUT.read_bytes()
        self.assertLess(len(committed), bakeoff.MAX_BYTES)
        self.assertIsNone(re.search(r"\bNaN\b|Infinity", committed.decode("utf-8")))

    def test_excluded_documents_are_listed_with_evidence_and_never_exported(self):
        provenance = bakeoff.build_release(self.dir)["provenance"]
        self.assertEqual(
            [s["file"] for s in provenance["sources"]],
            [name for _, name in bakeoff.CPU_FILES + bakeoff.GPU_FILES + (bakeoff.FRIENDS,)],
        )
        excluded = {entry["file"]: entry for entry in provenance["excluded"]}
        self.assertEqual(sorted(excluded), sorted(self.EXCLUDED))
        self.assertEqual(excluded[self.EXCLUDED[0]]["evidence"]["superseded_by"], "sota_bakeoff_gput4_holdout.json")

    def test_an_exclusion_that_no_longer_holds_stops_the_export(self):
        _write(self.dir / self.EXCLUDED[0], _gpu_doc("toy_gpu_2d", 9))
        with self.assertRaisesRegex(ValueError, "not older than"):
            bakeoff.build_release(self.dir)

    def test_a_drift_quarantined_document_cannot_be_an_input(self):
        path = self.dir / "sota_bakeoff_cpun_val.json"
        doc = _run_doc("cpu-8", "val", ["toy_2d"], self.METHODS, quarantined_shards=[0])
        _write(path, doc)
        with self.assertRaisesRegex(ValueError, "quarantined"):
            bakeoff.load_run(path, "cpu-8/val")

    def test_cells_must_agree_with_per_case(self):
        path = self.dir / "sota_bakeoff_cpu1_dev.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        bumps = {
            4: 0.01,  # median wall time moves by 0.005, more than the 5e-4 tolerance
            5: 5,  # median evaluations move by 2.5, more than the 1.0 tolerance
        }
        for column, bump in bumps.items():
            broken = json.loads(json.dumps(doc))
            broken["cells"][0][column] += bump
            _write(path, broken)
            with self.assertRaisesRegex(ValueError, f"median {'wall_s' if column == 4 else 'evals'}"):
                bakeoff.build_release(self.dir)
        for mutate, message in [
            (lambda d: d["cells"][0].__setitem__(1, "timeout"), "statuses"),
            (lambda d: d["cells"][0].__setitem__(3, 15), "rung counts|median n_rel|invalid n_rel"),
            (lambda d: d["cells"].pop(), "expected"),
            (lambda d: d["cells"][0].__setitem__(6, 1), "quarantined"),
            (lambda d: d["cells"][0].__setitem__(0, "b0000-m8"), "outside the plan"),
            (lambda d: d.pop("per_case"), "no entry"),
        ]:
            broken = json.loads(json.dumps(doc))
            mutate(broken)
            _write(path, broken)
            with self.assertRaisesRegex(ValueError, message):
                bakeoff.build_release(self.dir)

    def test_unmeasured_diagnostics_stay_null(self):
        targets = bakeoff.build_release(self.dir)["paper_evals"]["targets"]
        self.assertEqual(len(targets), 6 * 4 + 3)
        self.assertTrue(all(bakeoff.NUMENOMICS_WORKER not in t["methods"] for t in targets))
        cpu = [(method, c) for t in targets if t["suite"].startswith("cpu") for method, c in t["methods"].items()]
        for method, cell in cpu:
            self.assertEqual(cell["seeds"]["divs"], [None, None])
            self.assertEqual(cell["seeds"]["max_rhat"], [None, None])
            self.assertIsNone(cell["gate"])
            self.assertFalse({"divs", "max_rhat", "mean_err", "rhat_ok", "div_free"} & set(cell))
            # evals == 0 is the "not recorded" sentinel and leaves no per-seed evaluations
            self.assertEqual("evals" in cell["seeds"], method != "walnutpie")
        self.assertEqual(cpu[0][1]["seeds"]["evals"], [1000.0, 1010.0])
        self.assertEqual(cpu[0][1]["apin"]["rungs"], "Precision×2")
        gpu = [c for t in targets if t["suite"].startswith("gpu") for c in t["methods"].values()]
        for cell in gpu:
            self.assertEqual(cell["seeds"], {"status": ["ok", "ok"], "time_s": [None, None], "divs": [None, None], "max_rhat": [None, None]})
            self.assertEqual(cell["time_s"], 10.0)
            self.assertIn(cell["max_rhat"], (1.02, 1.03))
            self.assertIsNone(cell["gate"])
            self.assertEqual(cell["apin"]["arena"], "posterior")
        cpu_status = {(t["suite"], t["target"]): t["methods"]["nutpie"]["seeds"]["status"] for t in targets if t["suite"].startswith("cpu")}
        self.assertEqual(cpu_status[("cpu-1/dev", "toy_2d")], ["ok", "ok"])
        self.assertEqual(cpu_status[("cpu-1/dev", "crash")], ["crash", "crash"])
        self.assertEqual(cpu_status[("cpu-1/dev", "abstain")], ["abstain", "abstain"])

    def test_friends_split_into_classical_rows_and_predictions(self):
        friends = bakeoff.build_release(self.dir)["friends"]
        self.assertEqual(friends["classical_models"], list(bakeoff.CLASSICAL_FRIENDS))
        self.assertEqual(friends["nn_datasets"], list(bakeoff.BNN_FRIENDS))
        self.assertEqual(len(friends["classical"]), len(bakeoff.CLASSICAL_FRIENDS) * len(self.METHODS))
        self.assertEqual(len(friends["nn_bnn"]), len(bakeoff.BNN_FRIENDS) * (len(self.METHODS) - 1))
        for row in friends["nn_bnn"]:
            self.assertIsNone(row["dim"])
            self.assertEqual((row["acc_pct"], row["nll"], row["elpd"], row["ece"], row["brier"]), (90.0, 0.3, -9.0, 0.05, 0.2))
            self.assertIs(row["timeout"], False)
            self.assertNotIn("rel", row)
        self.assertEqual([r["method"] for r in friends["classical"] if "rel" in r], ["numenomics"] * len(bakeoff.CLASSICAL_FRIENDS))

    @unittest.skipUnless(bakeoff.DEFAULT_APIN_DIR.is_dir(), "apin bake-off inputs are not checked out")
    def test_committed_release_is_the_export_of_the_apin_inputs(self):
        self.assertEqual(bakeoff.DEFAULT_OUT.read_bytes(), bakeoff.serialize(bakeoff.build_release(bakeoff.DEFAULT_APIN_DIR)))

    @unittest.skipUnless(bakeoff.DEFAULT_OUT.is_file(), "v05_sota.json is not built")
    def test_measured_bakeoff_counts(self):
        release = json.loads(bakeoff.DEFAULT_OUT.read_text(encoding="utf-8"))
        targets = release["paper_evals"]["targets"]
        self.assertEqual(len(targets), 27)
        self.assertEqual(_status_totals(targets, "numenomics"), [48, 0, 0, 0])
        self.assertEqual(_status_totals(targets, "numenomics_gpu_t4"), [6, 0, 0, 0])
        self.assertEqual(_status_totals(targets, "nutpie"), [48, 0, 0, 0])
        self.assertEqual(_status_totals(targets, "numpyro"), [48, 0, 0, 0])
        friends = release["friends"]
        self.assertEqual((len(friends["classical"]), len(friends["nn_bnn"])), (36, 21))
        excluded = {entry["file"]: entry for entry in release["provenance"]["excluded"]}
        self.assertEqual(sorted(excluded), ["sota_bakeoff_gput4_holdout_v1_pre_highd_fix.json"])
        self.assertIn("cpu-8/holdout", {t["suite"] for t in targets})
        for profile in ("cpu-1", "cpu-8"):
            b = release["provenance"]["budget"][profile]
            self.assertEqual((b["warmup"], b["peer_max_evals"], b["peer_timeout_seconds"]), (1000, 0, 300.0))
        self.assertIn("blackjax_nuts_t4", release["provenance"]["gpu_protocol"])
        self.assertIn("numenomics_gpu_t4", release["provenance"]["gpu_protocol"])

    def test_partial_timeout_and_negative_eval_sentinels(self):
        doc = _run_doc("cpu-1", "dev", ["toy_2d"], self.METHODS)
        # Seed 0 times out with evals=0, seed 1 records 4321
        doc["cells"][0][1] = "timeout"
        doc["cells"][0][5] = 0
        doc["cells"][3][5] = 4321
        pc = doc["per_case"]["toy_2d"][self.METHODS[0]]
        pc["status"] = {"timeout": 1, "ok": 1}
        pc["median_evals"] = 4321.0
        pc["median_grad_evals"] = 4321.0
        cell = bakeoff.cpu_targets(doc, "cpu-1/dev", "partial.json")[0]["methods"]["numenomics"]
        self.assertEqual(cell["seeds"]["evals"], [None, 4321.0])
        self.assertEqual(cell["apin"]["evals"], 4321.0)
        # Negative sentinel -1 normalizes to None, never negative evals or negative rate
        doc["cells"][1][5] = -1
        doc["cells"][4][5] = -1
        pc_neg = doc["per_case"]["toy_2d"][self.METHODS[1]]
        pc_neg["median_evals"] = -1.0
        pc_neg.pop("median_grad_evals", None)
        neg_cell = bakeoff.cpu_targets(doc, "cpu-1/dev", "neg.json")[0]["methods"]["nutpie"]
        self.assertNotIn("evals", neg_cell["seeds"])
        self.assertIsNone(neg_cell["apin"]["evals"])
        self.assertIsNone(neg_cell["apin"]["bias_ess_per_1k_evals"])

    @unittest.skipUnless(
        (bakeoff.DEFAULT_APIN_DIR / bakeoff.PRISM_SBI_FILE).is_file(),
        "prism lighthouse artifact is not checked out",
    )
    def test_prism_sbi_lighthouse_export_integrity(self):
        release = json.loads(bakeoff.DEFAULT_OUT.read_text(encoding="utf-8"))
        self.assertEqual(release["prism_sbi_file"], bakeoff.PRISM_SBI_OUT_NAME)
        expected_bytes = bakeoff.serialize(
            bakeoff.build_prism_sbi(bakeoff.DEFAULT_APIN_DIR),
            max_bytes=bakeoff.MAX_SBI_BYTES,
            label=bakeoff.PRISM_SBI_OUT_NAME,
        )
        self.assertEqual(bakeoff.DEFAULT_SBI_OUT.read_bytes(), expected_bytes)
        sbi = json.loads(expected_bytes.decode("utf-8"))
        self.assertEqual(sbi["provenance"]["file"], bakeoff.PRISM_SBI_FILE)
        self.assertEqual(sbi["provenance"]["n_sim"], 2000)
        self.assertEqual(len(sbi["sbi_methods"]), 15)
        self.assertEqual(len(sbi["amortized_methods"]), 21)
        self.assertEqual(len(sbi["targets"]), 20)
        splits = Counter(t["split"] for t in sbi["targets"])
        self.assertEqual(dict(splits), {"dev": 8, "holdout": 5, "amortized": 3, "frontier": 4})
        for t in sbi["targets"]:
            expected = (
                sbi["amortized_methods"]
                if (t["split"] == "amortized" or t.get("track") == "amortized")
                else sbi["sbi_methods"]
            )
            self.assertEqual(list(t["methods"]), expected)
            self.assertEqual(t["methods"]["prism"]["status"], "ok")
            self.assertGreater(t["methods"]["prism"]["energy_score"], 0.0)

    @unittest.skipUnless(
        (bakeoff.DEFAULT_APIN_DIR / bakeoff.PFN_PPD_FILE).is_file(),
        "pfn ppd sota artifact is not checked out",
    )
    def test_pfn_ppd_sota_export_integrity(self):
        release = json.loads(bakeoff.DEFAULT_OUT.read_text(encoding="utf-8"))
        self.assertEqual(release["pfn_ppd_file"], bakeoff.PFN_PPD_OUT_NAME)
        expected_bytes = bakeoff.serialize(
            bakeoff.build_pfn_ppd(bakeoff.DEFAULT_APIN_DIR),
            max_bytes=bakeoff.MAX_PFN_BYTES,
            label=bakeoff.PFN_PPD_OUT_NAME,
        )
        self.assertEqual(bakeoff.DEFAULT_PFN_OUT.read_bytes(), expected_bytes)
        pfn = json.loads(expected_bytes.decode("utf-8"))
        self.assertEqual(pfn["provenance"]["file"], bakeoff.PFN_PPD_FILE)
        self.assertEqual(len(pfn["declared_methods"]), 9)
        self.assertEqual(len(pfn["blind_methods"]), 7)
        self.assertEqual(len(pfn["targets"]), 14)
        splits = Counter(t["split"] for t in pfn["targets"])
        self.assertEqual(dict(splits), {"dev": 7, "val": 1, "holdout": 2, "blind": 4})
        for t in pfn["targets"]:
            expected = pfn["blind_methods"] if t["track"] == "blind" else pfn["declared_methods"]
            self.assertEqual(list(t["methods"]), expected)
            hero = "NumenomicsPFNAuto" if t["track"] == "blind" else "NumenomicsPFN"
            self.assertEqual(t["methods"][hero]["status"], "ok")
            self.assertGreater(t["methods"][hero]["energy_score"], 0.0)


class ReleaseIndexTests(unittest.TestCase):
    def test_bakeoff_is_the_default_and_the_v03_releases_are_archived_intact(self):
        manifest = json.loads((DATA_DIR / "releases.json").read_text(encoding="utf-8"))
        self.assertEqual((manifest["default_rev"], manifest["baseline_rev"]), ("v05_sota", "9ed045a"))
        current, *archived = manifest["releases"]
        release = json.loads((DATA_DIR / "releases" / "v05_sota.json").read_text(encoding="utf-8"))
        self.assertEqual(current["summary"], release["summary"])
        self.assertEqual((current["label"], current["date"]), (release["label"], "2026-12-14"))
        self.assertEqual([entry["rev"] for entry in archived], ARCHIVED)
        for entry in archived:
            self.assertIs(entry["archived"], True)
            self.assertTrue(entry["label"].endswith(" — archived pre-v0.5 (v0.3 dev)"), entry["label"])
            frozen = json.loads((DATA_DIR / "releases" / f"{entry['rev']}.json").read_text(encoding="utf-8"))
            self.assertEqual(entry["summary"], frozen["summary"])
