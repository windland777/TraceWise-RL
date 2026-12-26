"""Advice protocol checks without Milvus, embedding or language model execution."""

from contextlib import contextmanager
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from training.paths import ARCHIVE, WORKSPACE
from . import advice
from .worker import respond


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(str(messages).encode())


def choose_first(packet):
    stages = SimpleNamespace(
        select=lambda _: "adapter", model=SimpleNamespace(tok=Tokenizer())
    )
    return respond(stages, packet, lambda s: [1.0] + [0.0] * (len(s.options) - 1))


def record():
    return dict(
        scenario="s1",
        trial=1,
        alert={"summary": "示例告警", "severity": "warning"},
        observed={s: {"current": s} for s in advice.SOURCES},
        evidence_sha256="evidence",
        skill={"参考": "历史排查"},
        memory=None,
    )


class AdviceTests(unittest.TestCase):
    def test_unchanged_evidence_and_no_tool_decision(self):
        row = record()
        off, skill, memory = (advice.request(row, g) for g in advice.GROUPS)
        self.assertEqual(off, memory)
        self.assertEqual(off["evidence"], skill["evidence"])
        self.assertIn("历史排查", skill["summary"])
        self.assertNotIn("历史排查", off["summary"])
        self.assertNotIn("s1", str(off))
        results = advice.predict(row, choose_first)
        self.assertEqual([r["injected"] for r in results], [False, True, False])
        for r in results:
            self.assertEqual(
                list(r["answer"]["decisions"]), ["service", "kind", "plan"]
            )
        spec = {"s1": dict(services=["ad"], kinds=["resource"], action="info_only")}
        summary = advice.score(results, spec)
        self.assertEqual(summary["skill"]["injected"], 1)
        self.assertEqual(summary["memory"]["joint"], 1)
        self.assertEqual(summary["memory"]["changed"], 0)

    def test_unavailable_is_not_a_miss_and_foreign_hits_are_blocked(self):
        gate = Mock()
        gate.select.return_value = None, {"status": "unavailable"}
        with self.assertRaises(ValueError):
            advice.add_skill(record(), gate)
        bank = Mock(seed="dev")
        bank.search.return_value = [dict(collection="local", id="dev_7")]
        with self.assertRaises(ValueError):
            advice.add_memory(record(), bank, lambda _: "fingerprint")
        bank.search.assert_called_once_with("示例告警", 1, "fingerprint")

    def test_missing_bank_cannot_create_or_insert(self):
        post = Mock()
        seed = "tw_bge_dev_123"
        library = SimpleNamespace(
            ARCHIVE="archive",
            digest=lambda _: "123",
            development=lambda: [],
            _post=post,
            _collection=Mock(),
        )

        @contextmanager
        def open_bank(mode):
            library._collection(library.ARCHIVE)
            library._collection(seed)
            yield SimpleNamespace(mode=mode, sources=[seed])

        library.open_bank = open_bank
        with advice.frozen_bank(library):
            for op in ("collections/create", "entities/insert", "entities/delete"):
                with self.assertRaises(PermissionError):
                    library._post(op, collectionName=seed)
            with self.assertRaises(PermissionError):
                library._post("entities/search", collectionName="archive")
            library._post("entities/search", collectionName=seed)
        library._collection.assert_called_once_with(seed)
        post.assert_called_once_with("entities/search", collectionName=seed)

    @unittest.skipUnless(
        find_spec("claude_agent_sdk")
        and (WORKSPACE / "TraceWise-Agent/runtime/dual_skills.py").is_file()
        and (ARCHIVE / "runs/orig-eval-01/inputs.json").is_file(),
        "需要本机历史观测及 SDK",
    )
    def test_real_snapshots_and_candidate_gate(self):
        rows = advice.captures()
        from dual_skills import SkillGate

        gate = SkillGate("candidate")
        for row in rows:
            advice.add_skill(row, gate)
        self.assertEqual(len(rows), 9)
        self.assertEqual(
            [(r["scenario"], r["trial"]) for r in rows if r["skill"]],
            [("s1", 1), ("s2", 1)],
        )
        self.assertEqual(gate.decision, "rejected")
