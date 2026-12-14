"""Small Lighthouse fixtures independent of sibling benchmark checkouts."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_v05_apin_release as bakeoff


class PrismExportTests(unittest.TestCase):
    def setUp(self):
        def cell(family, split):
            return {
                "family_id": family,
                "method_id": "prism",
                "split": split,
                "status": "ok",
                "mean_energy_score": 0.123456789,
            }

        self.lighthouse = {
            "sbi_families": ["original"],
            "sbi_methods": ["prism"],
            "track_a_sbi": [cell("new", "frontier"), cell("original", "holdout")],
            "track_c_amortized": [cell("oracle", "dev"), cell("new_oracle", "frontier")],
        }
        self.doc = {
            "schema_version": bakeoff.PRISM_SBI_SCHEMA,
            "n_sim": 1234,
            "timeout_policy": {"mode": "unconstrained"},
            "oracle_polisher": "adaptive",
            "tiers": ["holdout", "frontier"],
            "lighthouse": self.lighthouse,
        }

    def test_both_tracks_append_frontier_and_keep_protocol(self):
        block = bakeoff.prism_sbi_block(self.doc, "test.json")
        for key in ("n_sim", "timeout_policy", "oracle_polisher", "tiers"):
            self.assertEqual(block["provenance"][key], self.doc[key])
        self.assertEqual(
            [(t["target"], t["split"]) for t in block["targets"]],
            [("original", "holdout"), ("new", "frontier"), ("oracle", "amortized"), ("new_oracle", "frontier")],
        )
        self.assertEqual(block["targets"][-1]["track"], "amortized")
        self.assertEqual(block["targets"][0]["methods"]["prism"]["energy_score"], 0.123457)
        self.assertLess(len(bakeoff.serialize(block)), bakeoff.MAX_SBI_BYTES)
        self.assertLess(bakeoff.MAX_SBI_BYTES, 200_000)

    def test_rejects_missing_or_duplicate_cells(self):
        self.lighthouse["sbi_methods"].append("missing")
        with self.assertRaisesRegex(ValueError, "incomplete track_a_sbi"):
            bakeoff.prism_sbi_block(self.doc, "test.json")
        self.lighthouse["sbi_methods"].pop()
        records = self.lighthouse["track_a_sbi"]
        records.append(records[0])
        with self.assertRaisesRegex(ValueError, "duplicate track_a_sbi"):
            bakeoff.prism_sbi_block(self.doc, "test.json")
