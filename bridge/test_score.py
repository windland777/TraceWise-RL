"""Synthetic event streams only. No SDK, containers or models."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .score import score, STAGES


class ScoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        rules = self.root / "expected.json"
        rules.write_text(
            json.dumps(
                {
                    "s1": {
                        "services": ["product-catalog"],
                        "kinds": ["dependency", "config"],
                        "action": "online_op",
                    },
                    "s2": {
                        "services": ["ad"],
                        "kinds": ["resource", "config"],
                        "action": "online_op",
                    },
                    "s4": {
                        "services": ["recommendation"],
                        "kinds": ["deploy_regression"],
                    },
                }
            ),
            encoding="utf8",
        )
        mocked = patch("bridge.score.EXPECTED", rules)
        mocked.start()
        self.addCleanup(mocked.stop)

    def write(self, case, stage, *, deny=False, repair=False, **changes):
        folder = self.root / case / stage
        folder.mkdir(parents=True, exist_ok=True)
        cases = [p.name for p in self.root.iterdir() if p.is_dir()]
        schedule = dict(
            mode="live_sdk", memory="off", skills="off", cases=cases, stages=STAGES
        )
        (self.root / "schedule.json").write_text(json.dumps(schedule), encoding="utf-8")
        adapters = dict(base=None, sft="a", grpo="b")
        s4 = case == "s4"
        names = ["container", "deploy"] if s4 else ["status", "logs"]
        proposed = ["status", "code"] if s4 else names
        d = (
            dict(service="recommendation", kind="deploy_regression", plan="code_fix")
            if s4
            else dict(service="ad", kind="config", plan="hybrid")
        )
        report = dict(
            scenario=case,
            stage=stage,
            model=dict(ready="qwen17", model="Qwen3-1.7B", adapters=adapters),
            diagnosis=dict(evidence=names, remediation_type="online_op"),
            hooks=dict(diagnose=dict(dispatched=2, complete=True)),
            observed=names,
            original_route="ops",
            cleanup=True,
            verified=False,
            recovery_ok=True,
            memory=dict(mode="off"),
            notifications_sent=False,
        )
        report.update(changes)
        if repair:
            report["repair_model"] = dict(model="Qwen3.5-9B")
        if s4:
            report.setdefault(
                "oom",
                dict(
                    oom_killed=True,
                    exit_code=137,
                    oom_events=1,
                    restarted=True,
                    after=dict(healthy=report["recovery_ok"]),
                ),
            )
        else:
            window = dict(
                case=case,
                tools=names,
                fault_confirmed=True,
                before=dict(cpu_cores=dict(ad=0)),
                during=dict(cpu_cores=dict(ad=2), http_status={"product-catalog": 500}),
                readings={name: dict(observation="private") for name in names},
                recovery=dict(config_restored=True),
                recovery_ok=True,
            )
            (folder / "window.json").write_text(json.dumps(window), encoding="utf-8")
        (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
        events = []
        policy = dict(stage=stage, adapter=adapters[stage])
        for i, source in enumerate(names):
            events.extend(
                [
                    dict(
                        event="generation",
                        policy=dict(policy, source=proposed[i], decisions={}),
                    ),
                    dict(
                        event="pre_tool_use",
                        decision="deny" if deny else "allow",
                        tool_use_id=str(i),
                        tool_name="mcp__tracewise__inspect",
                    ),
                    dict(
                        event="tool",
                        tool="inspect",
                        args=dict(source=source),
                        result="private",
                        tool_use_id=str(i),
                    ),
                ]
            )
        events.append(
            dict(event="generation", policy=dict(policy, source=None, decisions=d))
        )
        events.append(dict(event="sdk_result", structured=dict(evidence=names)))
        if repair:
            events.extend(
                [
                    dict(
                        role="controller",
                        event="model_switch",
                        role_name="repair",
                        model="Qwen3.5-9B",
                    ),
                    dict(role="repair", event="generation", text="private"),
                    dict(
                        role="repair",
                        event="tool",
                        tool="test",
                        result=dict(verified=True),
                    ),
                    dict(
                        role="repair",
                        event="sdk_result",
                        structured=dict(verified=True),
                    ),
                ]
            )
        (folder / "events.jsonl").write_text(
            "".join(json.dumps({"role": "diagnose", **e}) + "\n" for e in events),
            encoding="utf-8",
        )

    def test_raw_selection_separate_from_controller_and_repair(self):
        for stage in STAGES:
            self.write("s1", stage)
            self.write("s2", stage)
            self.write("s4", stage)
        rows = score(self.root)
        self.assertEqual(len(rows), 9)
        self.assertNotIn("private", json.dumps(rows))
        self.assertTrue(all(r["complete"] and r["calls"] == 2 for r in rows))
        self.assertFalse(rows[0]["service_ok"])
        self.assertTrue(rows[3]["service_ok"] and rows[3]["kind_ok"])
        self.assertFalse(rows[3]["action_ok"])
        self.assertIsNone(rows[3]["verified"])
        self.assertIsNone(rows[6]["action_ok"])
        self.assertTrue(rows[6]["repair_selected"])
        self.assertFalse(rows[6]["verified"])

    def test_incomplete_pair_and_failed_audits(self):
        self.write("s4", "base", deny=True)
        self.write("s4", "grpo", observed=["container"])
        with self.assertRaisesRegex(ValueError, "s4/sft"):
            score(self.root)
        self.write("s4", "sft", recovery_ok=False)
        rows = score(self.root)
        self.assertEqual([r["complete"] for r in rows], [False, True, False])
        self.assertFalse(rows[1]["recovery_ok"])

    def test_incompatible_run(self):
        for stage in STAGES:
            self.write("s1", stage)
        for change in [
            dict(verified=True),
            dict(memory=dict(mode="eval")),
            dict(model=dict(ready="base", model="Qwen3.5-9B")),
            dict(scenario="s4"),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.write("s1", "sft", **change)
                score(self.root)

    def test_window_mismatch(self):
        for stage in STAGES:
            self.write("s2", stage)
        path = self.root / "s2/grpo/window.json"
        receipt = json.loads(path.read_bytes())
        receipt["readings"]["logs"]["observation"] = "tampered"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "tool readings"):
            score(self.root)

    def test_fix_requires_load_and_test_receipts(self):
        for stage in STAGES:
            self.write("s4", stage)
        self.write("s4", "base", verified=True, fix=dict(verified=True))
        with self.assertRaisesRegex(ValueError, "repair"):
            score(self.root)
        self.write(
            "s4",
            "base",
            verified=True,
            fix=dict(verified=True),
            fixed=dict(verified=True),
        )
        with self.assertRaisesRegex(ValueError, "9B"):
            score(self.root)
        self.write(
            "s4",
            "base",
            verified=True,
            fix=dict(verified=True),
            fixed=dict(verified=True),
            repair=True,
        )
        self.assertTrue(score(self.root)[0]["verified"])

    def test_incomplete_schedule(self):
        for stage in STAGES:
            self.write("s1", stage)
        path = self.root / "schedule.json"
        schedule = json.loads(path.read_bytes())
        schedule["cases"].append("s2")
        path.write_text(json.dumps(schedule), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "schedule"):
            score(self.root)
