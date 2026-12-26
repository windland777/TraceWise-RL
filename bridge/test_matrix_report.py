"""Recheck the saved study without starting the SDK, GPU or services."""

import csv
from pathlib import Path
import tempfile
import unittest

from . import advice
from .matrix_report import ROOT, aggregate, load, read, write_csv


class PortableResults(unittest.TestCase):
    def test_denominators_and_csv(self):
        snapshot = load()
        for stage, metrics in snapshot["metrics"]["all"].items():
            for name, expected in {
                "service_ok": 21,
                "kind_ok": 21,
                "route_ok": 25,
                "action_ok": 16,
                "repair_ok": 5,
                "calls": 24,
                "diagnosis_seconds": 24,
                "all_ok": 25,
            }.items():
                self.assertEqual(metrics[name]["d"], expected)
            for name, n in (("live", 10), ("bench", 8), ("logic", 7)):
                self.assertEqual(snapshot["metrics"][name][stage]["all_ok"]["d"], n)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matrix.csv"
            write_csv(snapshot, path)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 75)
            self.assertEqual(sum(int(r["模型参与"]) for r in rows), 72)
            self.assertEqual(sum(r["服务命中"] == "" for r in rows), 12)
            self.assertEqual(sum(r["执行环境"] == "现场故障" for r in rows), 30)

    def test_reject_mixed_or_broken_trials(self):
        data = load()
        for change in (
            dict(group="logic"),
            dict(first_input="mismatched"),
            dict(calls=5),
            dict(tools=[]),
            dict(checks={}),
        ):
            rows = [dict(data["rows"][0], **change), *data["rows"][1:]]
            with self.assertRaises(ValueError):
                aggregate(rows, data["specs"])

    def test_advice_is_paired_and_scored_separately(self):
        snapshot = read(ROOT / "reports/advice.json")
        self.assertEqual(snapshot["adapter"], load()["adapters"]["grpo"])
        rows = snapshot["rows"]
        self.assertEqual(len(rows), 27)
        self.assertEqual(len({r["evidence_sha256"] for r in rows}), 9)
        for i in range(0, 27, 3):
            trio = rows[i : i + 3]
            self.assertEqual([r["group"] for r in trio], list(advice.GROUPS))
            for r in trio:
                self.assertEqual(r["evidence_sha256"], trio[0]["evidence_sha256"])
                self.assertEqual(r["changed"], r["decisions"] != trio[0]["decisions"])
                if not r["injected"]:
                    self.assertEqual(r["request_sha256"], trio[0]["request_sha256"])
        for group, metrics in snapshot["groups"].items():
            subset = [r for r in rows if r["group"] == group]
            for key in (
                "service_ok",
                "kind_ok",
                "action_ok",
                "injected",
                "changed",
                "joint",
                "input_tokens",
            ):
                self.assertEqual(metrics[key], sum(r[key] for r in subset))
