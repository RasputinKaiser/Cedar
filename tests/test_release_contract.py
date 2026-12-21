"""Test the public evidence boundary without loading learned weights."""
import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestAggregateReceipt(unittest.TestCase):
    def test_exposure_accounting(self):
        p = ROOT / "docs/evidence/cedar-width-75m-aggregate.json"
        e = json.loads(p.read_text())
        a, b = e["run"], e["subsequent_continuation"]
        self.assertEqual(a["step"] * 4096, a["total_token_exposures"])
        self.assertEqual(b["step"] * 4096, b["total_token_exposures"])
        self.assertEqual((b["step"]-a["step"])*4096,
                         b["fresh_exposures_since_step_18311"])
        self.assertEqual(a["total_token_exposures"] + b["fresh_exposures_since_step_18311"],
                         b["total_token_exposures"])

    def test_development_panels(self):
        e = json.loads((ROOT/"docs/evidence/cedar-width-75m-aggregate.json").read_text())
        panels = e["development_evaluation"]["paired_panels"]
        self.assertEqual(len(panels), 7)
        self.assertEqual(sum(p["windows"] for p in panels), 672)
        self.assertEqual(sum(p["windows_improved"] for p in panels), 594)
        self.assertTrue(all(p["current_bpt"] < p["prior_bpt"] for p in panels))
        self.assertTrue(math.isclose(sum(p["current_bpt"] for p in panels)/7, 4.39356411266185))


class TestArchitecture(unittest.TestCase):
    def test_meta_count(self):
        from cedar_width.model import inspect
        self.assertEqual(inspect()["parameters"], [251781120, 517566976])


if __name__ == "__main__":
    unittest.main()
