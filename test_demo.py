"""Checks of the demo data and rule. Run from this folder:  python -m unittest"""
import json
import os
import unittest

from mapping import combine
from verdict import CONDITIONAL, GO, NO_GO, decide, deviation

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "samples.json"), encoding="utf-8"))
SAMPLES = {s["id"]: s for s in DATA["samples"]}


class DemoTests(unittest.TestCase):
    def test_default_verdicts(self):
        defaults = DATA["defaults"]
        expected = {"r1_masked": GO, "r1_synth": GO, "r2_masked": GO, "r2_gpt2": NO_GO, "r3_claude": NO_GO,
                    "tool_run": GO}
        for key, verdict in expected.items():
            s = SAMPLES[key]
            dev = deviation(s["original_f1"], s["candidate_f1"])
            self.assertEqual(decide(dev, defaults["go_below"], defaults["nogo_above"]), verdict, key)

    def test_thresholds_change_the_verdict(self):
        dev = deviation(84.7, 82.1)  # 3.1%
        self.assertEqual(decide(dev, 5, 10), GO)
        self.assertEqual(decide(dev, 2, 10), CONDITIONAL)
        self.assertEqual(decide(dev, 1, 3), NO_GO)

    def test_per_run_averages_match_the_headline(self):
        for s in DATA["samples"]:
            runs = s.get("per_run")
            if runs:
                self.assertAlmostEqual(sum(r["original"] for r in runs) / len(runs), s["original_f1"], delta=0.1)
                self.assertAlmostEqual(sum(r["candidate"] for r in runs) / len(runs), s["candidate_f1"], delta=0.1)

    def test_privacy_shares_add_up(self):
        for s in DATA["samples"]:
            if "privacy" in s:
                self.assertAlmostEqual(sum(s["privacy"]["share"].values()), 1.0, places=6)
                self.assertEqual(sum(s["privacy"]["rows_by_group"].values()),
                                 round(sum(s["privacy"]["rows_by_group"].values())))

    def test_combine_joins_in_the_order_picked_and_skips_blanks(self):
        row = {"a": "first", "b": "  ", "c": "third"}
        self.assertEqual(combine(row, ["c", "a"], " / "), "third / first")
        self.assertEqual(combine(row, ["a", "b", "c"]), "first | third")
        self.assertEqual(combine(row, ["b"]), "")

    def test_column_example_is_consistent(self):
        ex = DATA["column_mapping_example"]
        self.assertTrue(set(ex["default_text"]) <= set(ex["columns"]))
        self.assertIn(ex["default_label"], ex["columns"])
        self.assertNotIn(ex["default_label"], ex["default_text"])
        self.assertTrue(set(ex["example_row"]) <= set(ex["columns"]))

    def test_no_data_rows_or_file_hashes_are_stored(self):
        text = json.dumps(DATA).lower()
        for forbidden in ("sha256", ".csv", "val_original"):
            self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main()
