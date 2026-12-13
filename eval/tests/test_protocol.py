import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_benchmarks as runs
from build_release_json import atlas_summary, posterior_summary
from stopping_trial import cases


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
