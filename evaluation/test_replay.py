"""Offline tests. No training frameworks, network access or external files."""

import unittest

from evaluation import STAGES, load_rows, summarize


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.rows = load_rows()

    def test_distinct_protocols_and_denominators(self):
        report = summarize(self.rows)
        for mode, counts in (("plain", [14, 8, 21]), ("masked", [7, 4, 7])):
            self.assertEqual([report[mode][s]["all_ok"]["n"] for s in STAGES], counts)
            for stats in report[mode].values():
                self.assertEqual(stats["routed"]["d"], 25)
                self.assertEqual(stats["calls"]["d"], 24)
                self.assertEqual(stats["service_ok"]["d"], 21)
                self.assertEqual(stats["dedup"]["d"], 18)
                self.assertEqual(stats["action"]["d"], 16)
        for stats in report["held"].values():
            self.assertEqual(stats["joint"], {"n": 0, "d": 22, "value": 0.0})
            self.assertNotIn("calls", stats)

    def test_plan_and_route_differ(self):
        g = summarize(self.rows)["masked"]["grpo"]
        self.assertEqual(g["action"]["n"], 10)
        self.assertEqual(g["action_final"]["n"], 13)
        self.assertEqual(g["routed"]["n"], 10)
        self.assertEqual(g["route_ok"]["n"], 9)

    def test_incomplete_or_inconsistent_copy(self):
        self.assertEqual(summarize(self.rows[::-1]), summarize(self.rows))
        with self.assertRaises(ValueError):
            summarize(self.rows[:-1])
        with self.assertRaises(ValueError):
            summarize([self.rows[1], *self.rows[1:]])
        self.rows[0]["all_ok"] = not self.rows[0]["all_ok"]
        with self.assertRaises(ValueError):
            summarize(self.rows)

    def test_no_model_actions_on_duplicate(self):
        duplicate = next(r for r in self.rows if not r["model"])
        duplicate["tools"] = ["metrics"]
        with self.assertRaises(ValueError):
            summarize(self.rows)
