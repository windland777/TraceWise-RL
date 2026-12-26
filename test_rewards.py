"""Offline invariants for the report and what-if analysis."""

import json
import unittest

import demo
from rewards import analyze, load, summary, validate


class Rewards(unittest.TestCase):
    def test_ranking_changes_without_retraining(self):
        data = load()
        g = data["groups"]["0379"]
        stored = analyze(g)
        self.assertEqual(stored["scores"], [2.3, 2, 3.95, 2.25])
        self.assertAlmostEqual(stored["advantages"][2], 1.484, places=3)
        self.assertEqual(stored["verdict"], "conflict")
        altered = analyze(g, 0.1)
        self.assertEqual(altered["leaders"], [3])
        self.assertEqual(altered["scores"][2:], [0.89, 0.99])
        self.assertEqual(data, load())

    def test_all_groups(self):
        data = load()
        self.assertEqual(
            summary(data),
            dict(conflict=19, mixed=0, aligned=40, varied=53, positive_changed=0),
        )
        self.assertEqual(summary(data, 0.1)["conflict"], 8)
        self.assertEqual(summary(data, 0.1)["mixed"], 1)

    def test_ties(self):
        row = dict(process=0, coverage=0, outcome=1.0, penalty=0)
        group = [row] * 4
        self.assertEqual(analyze(group)["advantages"], [0] * 4)
        self.assertEqual(analyze(group)["verdict"], "aligned")
        group[-1] = dict(row, outcome=0.5, coverage=0.5)
        self.assertEqual(analyze(group)["verdict"], "mixed")

    def test_corrupt_scores(self):
        data = load()
        data["groups"]["0379"][1]["coverage"] += 0.1
        with self.assertRaises(ValueError):
            validate(data)
        for w in [float("nan"), -1, 2]:
            with self.assertRaises(ValueError):
                analyze(data["groups"]["0379"], w)

    def test_matching_inputs(self):
        sample = json.loads((demo.ROOT / "bridge/sample.json").read_bytes())
        steps = demo.compare_third_step(sample)
        self.assertEqual(steps["sft"]["action"], "finish")
        self.assertEqual(steps["grpo"]["action"], "code")
        s = sample["grpo"]["steps"][2]
        s["prompt_sha256"] = "different"
        with self.assertRaises(ValueError):
            demo.compare_third_step(sample)
        s["prompt_sha256"] = sample["sft"]["steps"][2]["prompt_sha256"]
        s["probabilities"]["finish"] = 0.01
        with self.assertRaises(ValueError):
            demo.compare_third_step(sample)

    def test_page_is_current_and_offline(self):
        snapshot = demo.data()
        self.assertEqual(snapshot["pairs"]["plain"]["sft"]["to_review"], 6)
        self.assertEqual(
            snapshot["pairs"]["plain"]["grpo"],
            dict(won=13, lost=0, from_review=12, to_review=0, same_tools=8),
        )
        self.assertEqual(len(snapshot["rows"]), 216)
        self.assertEqual(
            snapshot["preview"]["metrics"]["columns"],
            ["memory_mib", "requests", "seen_ids"],
        )
        self.assertTrue(snapshot["preview"]["status"]["oom_killed"])
        page = demo.render(snapshot)
        self.assertEqual(
            (demo.ROOT / "index.html").read_text("utf8") == page,
            True,
            "重新执行 python demo.py --build",
        )
        self.assertNotIn("/*SNAPSHOT*/", page)
        self.assertNotIn("https://", page)
        self.assertNotIn("http://", page)
        self.assertNotIn("recommendation_server.py", page)
