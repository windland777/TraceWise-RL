"""Offline checks for the evidence boundary and exported decisions."""

import json
from pathlib import Path
import unittest

from . import handoff


def inspect(source, **result):
    return {
        "role": "diagnose",
        "event": "tool",
        "tool": "inspect",
        "args": {"source": source},
        "result": result,
    }


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.alert = dict(alertname="故障", labels={"service": "redacted"})
        self.events = [
            inspect("metrics", columns=["x"], samples=[[2], [7]], now="redacted"),
            dict(event="generation", role="diagnose", text="redacted"),
            inspect(
                "deploy",
                change="redacted\n+++ b/redacted\n+# redacted\n+x = 1 # redacted",
            ),
            inspect(
                "container",
                limit_mib=128,
                oom_killed=True,
                oom_events=1,
                exit_code=137,
                restarted=True,
                final="redacted",
            ),
            dict(event="sdk_result", role="diagnose", structured={"plan": "redacted"}),
        ]

    def test_selection(self):
        case = handoff(self.alert, self.events)
        self.assertEqual(case.tools(), ["metrics", "status", "code"])
        self.assertEqual(case.tools(("metrics", "status")), ["code"])
        self.assertEqual(json.loads(case.step((), "code")), ["+x = 1"])
        self.assertNotIn(
            "redacted", str([case.alert, *(case.step((), t) for t in case.tools())])
        )
        with self.assertRaises(ValueError):
            case.step(("metrics",), "metrics")

    def test_reject_post_action_backfill(self):
        for stop in [
            {"role": "repair", "event": "start"},
            {"role": "diagnose", "event": "sdk_result"},
            {"role": "diagnose", "event": "tool", "tool": "restart"},
        ]:
            with self.subTest(stop=stop), self.assertRaises(ValueError):
                handoff(self.alert, [*self.events[:2], stop, *self.events[2:]])

    def test_frozen_sample(self):
        data = json.loads(Path(__file__).with_name("sample.json").read_bytes())
        self.assertFalse(data["executed"])
        first = set()
        for stage in ("base", "sft", "grpo"):
            row = data[stage]
            first.add(row["steps"][0]["prompt_sha256"])
            for step in row["steps"]:
                probs = step["probabilities"]
                self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)
                self.assertEqual(step["action"], max(probs, key=probs.get))
        self.assertEqual(len(first), 1)
        a, b = (data[k]["steps"][2] for k in ("sft", "grpo"))
        self.assertEqual(a["prompt_sha256"], b["prompt_sha256"])
        self.assertEqual(set(a["probabilities"]), {"code", "finish"})
        self.assertEqual(set(b["probabilities"]), {"code", "finish"})
