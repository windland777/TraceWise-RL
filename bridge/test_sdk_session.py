"""No GPU or side effects. Requires the installed TraceWise Agent SDK for imports."""

import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

HOST = Path(__file__).resolve().parents[2] / "TraceWise-Agent/runtime/dual_agent.py"
AVAILABLE = HOST.is_file() and importlib.util.find_spec("claude_agent_sdk") is not None


@unittest.skipUnless(AVAILABLE, "需要本机 TraceWise-Agent 及 SDK")
class SessionTests(unittest.TestCase):
    def setUp(self):
        from . import sdk_session as sdk

        self.sdk = sdk
        self.row = dict(service="ad", kind="resource", plan="online_op")
        self.observed = {"metrics": {"cpu": 4.0}, "status": {"http": 200}}

    def test_explicit_routing(self):
        adapt = self.sdk.structured
        self.assertEqual(
            adapt(self.row, self.observed)["remediation_type"], "online_op"
        )
        for row in [
            dict(self.row, plan="escalate"),
            dict(self.row, service="unknown"),
            dict(self.row, plan="code_fix", patch="abstain"),
        ]:
            self.assertEqual(adapt(row, self.observed)["confidence"], 0)
        hybrid = adapt(
            dict(self.row, plan="hybrid", patch="bound_history"), self.observed
        )
        self.assertTrue(hybrid["also_code_fix"])
        self.assertEqual(hybrid["remediation_type"], "online_op")
        with self.assertRaises(ValueError):
            adapt(dict(self.row, plan="code_fix"), self.observed)
        with self.assertRaises(ValueError):
            adapt(self.row, {"metrics": {}})

    def test_transcript_is_the_only_evidence(self):
        s = self.sdk.PolicySession()
        s.alert = {"alertname": "高负载", "labels": {"hidden": "not-visible"}}
        s.scenario = "s2"
        worker = Mock(
            return_value=dict(
                source=None,
                decisions=self.row,
                seconds=0,
                input_tokens=10,
                output_tokens=3,
            )
        )
        s.attach(worker, "grpo", {"metrics": "指标", "status": "接口", "logs": "日志"})
        s.observed = self.observed
        messages = [{}, {}]
        for k, v in s.observed.items():
            messages.extend(
                [
                    dict(
                        role="assistant",
                        content=json.dumps({"tool": "inspect", "source": k}),
                    ),
                    dict(role="user", content="工具返回\n" + json.dumps(v)),
                ]
            )
        ans = s.diagnose_turn(messages)
        self.assertEqual(json.loads(ans["text"])["evidence"], ["metrics", "status"])
        packet = worker.call_args.args[0]
        self.assertEqual(set(packet), {"summary", "stage", "menu", "evidence"})
        self.assertEqual([k for k, _ in packet["evidence"]], list(s.observed))
        self.assertNotIn("not-visible", str(packet))
        with self.assertRaises(ValueError):
            s.diagnose_turn(messages[:-2])
        messages[-1]["content"] = '工具返回\n{"http":503}'
        with self.assertRaises(ValueError):
            s.diagnose_turn(messages)
        worker.assert_called_once()

    def test_writer_needs_explicit_handoff(self):
        import asyncio

        s = self.sdk.PolicySession()
        s.proposal = dict(self.row)
        with self.assertRaises(ValueError):
            asyncio.run(s.invoke("repair", ""))
