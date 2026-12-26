"""CPU-only tests of the worker protocol. No weights, SDK, tools or CUDA needed."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from .worker import Stages, respond


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.last = messages[1]["content"]
        return list(self.last.encode("utf8"))


class Model:
    def __init__(self):
        self.tok = Tokenizer()
        self.state = {"w": "untuned"}

    def weights(self):
        return self.state.copy()

    def restore(self, snapshot):
        self.state.update(snapshot)


def restore(model, folder):
    model.state["w"] = folder.name
    return folder.name + "_hash"


def stages(parent="sft_hash"):
    with patch("bridge.worker.read", return_value={"sft_sha256": parent}):
        return Stages(Model(), Path("run"), restore)


def request(*tools, stage="base"):
    return dict(
        stage=stage,
        summary="告警摘要",
        menu={k: "读取" + k for k in ("traces", "status", "logs", "metrics", "code")},
        evidence=[[k, "观测" + k] for k in tools],
    )


def scripted(*actions):
    choices = iter(actions)

    def pick(state):
        i = state.options.index(next(choices))
        return [float(j == i) for j in range(len(state.options))]

    return pick


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.stages = stages()

    def test_restore_complete_weights_on_every_stage_switch(self):
        with self.assertRaises(ValueError):
            stages("different_parent")
        for stage, value in [
            ("base", "untuned"),
            ("sft", "sft"),
            ("grpo", "rl"),
            ("base", "untuned"),
            ("grpo", "rl"),
            ("sft", "sft"),
        ]:
            result = respond(self.stages, request(stage=stage), scripted("status"))
            self.assertEqual(self.stages.model.state["w"], value)
            self.assertEqual(
                result["adapter"], None if stage == "base" else value + "_hash"
            )
            self.assertEqual(result["stage"], stage)
            self.assertEqual(result["source"], "status")
            self.assertEqual(result["decisions"], {})
            self.assertEqual(result["output_tokens"], 1)

    def test_await_inspect_and_use_only_real_return(self):
        first = respond(self.stages, request(), scripted("logs"))
        self.assertEqual(
            list(first["steps"][0]["probabilities"]), list(request()["menu"])
        )
        case = request("logs")
        case["evidence"][0][1] = "观测" * 180 + "结尾"
        second = respond(self.stages, case, scripted("status"))
        step = second["steps"][0]
        self.assertNotIn("finish", step["probabilities"])
        self.assertNotIn("logs", step["probabilities"])
        self.assertIn("结尾", self.stages.model.tok.last)
        self.assertNotEqual(first["steps"][0]["prompt_sha256"], step["prompt_sha256"])
        self.assertEqual(second["input_tokens"], step["tokens"])
        case["evidence"][0][1] += "变化"
        changed = respond(self.stages, case, scripted("status"))
        self.assertNotEqual(changed["steps"][0]["prompt_sha256"], step["prompt_sha256"])

    def test_finish_sends_full_diagnosis_and_no_tool(self):
        result = respond(
            self.stages,
            request("logs", "status"),
            scripted(
                "finish",
                "recommendation",
                "deploy_regression",
                "code_fix",
                "bound_history",
            ),
        )
        self.assertIsNone(result["source"])
        self.assertEqual(result["decisions"]["patch"], "bound_history")
        self.assertEqual(
            [s["field"] for s in result["steps"]],
            ["tool", "service", "kind", "plan", "patch"],
        )
        self.assertEqual(result["output_tokens"], 5)
        self.assertEqual(
            result["input_tokens"], sum(s["tokens"] for s in result["steps"])
        )
        json.dumps(result, allow_nan=False)

    def test_no_extra_decision_on_budget_or_exhausted_menu(self):
        exhausted = request("status", "logs")
        exhausted["menu"] = {"logs": "日志", "status": "状态"}
        for case in (exhausted, request("status", "logs", "metrics", "code")):
            result = respond(self.stages, case, scripted("ad", "resource", "online_op"))
            self.assertEqual(
                [s["field"] for s in result["steps"]], ["service", "kind", "plan"]
            )
            self.assertNotIn("patch", result["decisions"])
            self.assertIsNone(result["source"])

    def test_reject_bad_requests_and_invalid_model_distribution(self):
        for case in [
            request("logs", "logs"),
            request("missing"),
            request("traces", "status", "logs", "metrics", "code"),
            request(stage="unknown"),
            dict(request(), expected_service="frontend"),
            dict(request(), menu={"finish": "跳过", "code": "变更"}),
            dict(request(), menu={"code": "变更"}),
            dict(request(), evidence=[["logs", ""]]),
        ]:
            with self.subTest(case=case), self.assertRaises(ValueError):
                respond(self.stages, case, scripted())
        for value in (float("nan"), -1, 0, 1):
            with self.assertRaises(ValueError):
                respond(
                    self.stages, request(), lambda state: [value] * len(state.options)
                )


if __name__ == "__main__":
    unittest.main()
