"""Run a trained menu policy inside the existing Claude Agent SDK session."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import S4, s4_observation
from training.policy import FIELDS, PATCHES

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT.parent / "TraceWise-Agent/runtime"
sys.path.insert(0, str(RUNTIME))
import dual_agent  # noqa: E402
import dual_context  # noqa: E402
import s4_live  # noqa: E402
from dual_bridge import compact, qwen  # noqa: E402
from tw_paths import WSL_DISTRO  # noqa: E402

STAGES = ("base", "sft", "grpo")
S4_NAMES = {"metrics": "metrics", "status": "container", "code": "deploy"}


class Student:
    """One process per GPU. Release 1.7B before entering a separate 9B session."""

    def __init__(self):
        self.proc = self.meta = None

    def start(self):
        if self.proc is not None:
            return self.meta
        env = dict(os.environ)
        paths = [k + "/p" for k in ("TW_RL_ARCHIVE", "TW_RL_MODEL") if env.get(k)]
        env["WSLENV"] = ":".join(filter(None, [env.get("WSLENV"), *paths]))
        cmd = [
            "wsl.exe",
            "-d",
            WSL_DISTRO,
            "--exec",
            os.getenv("TW_RL_PYTHON", "../agentic-search-rl/.repro/train/bin/python"),
            "-B",
            "-u",
            "-m",
            "bridge.worker",
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf8",
        )
        ready = self.read()
        expected = json.loads((ROOT / "reports/rollouts.json").read_bytes())["training"]
        adapters = {
            "base": None,
            **{k: expected[k]["adapter_sha256"] for k in STAGES[1:]},
        }
        if (
            ready["ready"] != "qwen17"
            or ready["model"] != expected["model"]
            or ready["adapters"] != adapters
        ):
            raise ValueError("Worker is not using the evaluated 1.7B checkpoints")
        self.meta = ready
        return ready

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("1.7B worker closed unexpectedly")
        result = json.loads(line)
        if "error" in result:
            raise ValueError(result["error"])
        return result

    def __call__(self, request):
        self.proc.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        answer = self.read()
        if (
            answer["stage"] != request["stage"]
            or answer["adapter"] != self.meta["adapters"][request["stage"]]
        ):
            raise ValueError("Wrong policy stage")
        return answer

    def close(self):
        if self.proc is not None:
            proc, self.proc = self.proc, None
            proc.stdin.close()
            try:
                proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=10)
            finally:
                proc.stdout.close()


def structured(d, observed):
    """The SDK requires confidence and a three-way route. Keep raw choices separately."""
    if len(observed) < 2:
        raise ValueError("Need at least two actual observations")
    plan = d["plan"]
    expected = (
        set(FIELDS) if plan in ("code_fix", "hybrid") else set(FIELDS) - {"patch"}
    )
    if set(d) != expected or any(v not in FIELDS[k] for k, v in d.items()):
        raise ValueError("Illegal diagnosis")
    review = (
        plan == "escalate" or d["service"] == "unknown" or d.get("patch") == "abstain"
    )
    route = {"escalate": "info_only", "hybrid": "online_op"}.get(plan, plan)
    detail = FIELDS["plan"][plan]
    if "patch" in d:
        detail += "。修复建议为" + PATCHES[d["patch"]]
    return dict(
        tool="final",
        summary=f"{d['service']} / {d['kind']} / {plan}",
        suspect_service=d["service"],
        kind=d["kind"],
        remediation_type=route,
        also_code_fix=plan == "hybrid" and not review,
        remediation_detail=detail,
        # Fixed controller routing flags, not a calibrated policy probability.
        confidence=0.0 if review else 0.6,
        evidence=list(observed),
    )


class PolicySession:
    """The model can propose one inspect per turn. Only the SDK may execute it."""

    def attach(self, student, stage, menu, names=None):
        self.student, self.stage, self.menu = student, stage, menu
        self.names = names or {k: k for k in menu}
        self.model = student.start()
        self.generate = self.diagnose_turn
        self.repair_model = None
        self.proposal = None

    def diagnose_turn(self, messages):
        # Compare every tool result returned by the SDK to the paired MCP callback.
        evidence = []
        for i, (_, action, value) in enumerate(dual_context._pairs(messages)):
            source = action.get("source")
            if (
                action != {"tool": "inspect", "source": source}
                or i >= len(self.observed)
                or source != list(self.observed)[i]
                or value != self.observed[source]
                or "rejected" in value
            ):
                raise ValueError("Cannot attribute response to this session")
            if self.scenario == "s4":
                key, observation = s4_observation(source, value)
            else:
                key, observation = source, compact(value)
            evidence.append([key, observation])
        if len(evidence) != len(self.observed) or len(messages) != 2 + 2 * len(
            evidence
        ):
            raise ValueError("Incomplete SDK transcript")
        request = dict(
            stage=self.stage,
            summary=self.alert["alertname"],
            menu=self.menu,
            evidence=evidence,
        )
        result = self.student(request)
        source = result["source"]
        if source is None:
            action = structured(result["decisions"], self.observed)
            self.proposal = result["decisions"]
        else:
            if (
                source not in self.menu
                or self.names[source] in self.observed
                or result["decisions"]
            ):
                raise ValueError("Unknown, repeated or mixed action")
            action = {"tool": "inspect", "source": self.names[source]}
        return dict(
            text=compact(action),
            policy=result,
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            seconds=result["seconds"],
        )

    async def invoke(self, role, prompt, **kw):
        if role == "diagnose":
            started = time.perf_counter()
            result = await super().invoke(role, prompt, **kw)
            self.diagnosis_seconds = round(time.perf_counter() - started, 6)
            return result
        if (
            role != "repair"
            or not self.proposal
            or self.proposal["plan"] not in ("code_fix", "hybrid")
            or self.proposal.get("patch") in (None, "abstain")
            or self.proposal.get("service") != "recommendation"
            or self.scenario != "s4"
            or "deploy" not in self.observed
        ):
            raise ValueError("Repair session requires explicit policy handoff")
        self.student.close()
        self.log("controller", "model_switch", model="Qwen3.5-9B", role_name="repair")
        with qwen("base") as (ready, generate):
            self.repair_model = dict(**ready, model="Qwen3.5-9B")
            self.generate = generate
            self.context = dual_context.Context(dual_context.DEFAULT, "off", [])
            return await super().invoke(role, prompt, **kw)


class ServiceSession(PolicySession, dual_agent.Session):
    def __init__(self, student, stage, case, log, probe):
        alert, _ = dual_agent.load_case(case)
        super().__init__(case, None, log, None, None, case=(alert, {}))
        self.probe = probe
        self.attach(student, stage, probe.menu)

    def diagnosis_task(self):
        return compact({"告警": self.alert, "可用来源": self.menu})

    def tools(self, gate):
        if gate.role == "diagnose":
            gate.specs["inspect"] = ("读取当前隔离微服务的观测", {"source": str})
        return super().tools(gate)

    def check_source(self, source):
        if source not in self.menu or source in self.observed:
            raise ValueError("Unavailable source")

    def inspect(self, source):
        self.check_source(source)
        result = self.probe.inspect(source)
        self.observed[source] = result
        return result


class MemorySession(PolicySession, s4_live.S4Session):
    def __init__(self, student, stage, log, folder, live):
        super().__init__(None, log, folder, None, live)
        self.attach(student, stage, S4.descriptions, S4_NAMES)

    def tools(self, gate):
        # No model in this comparison may restart or alter the leaking container.
        if gate.role == "diagnose":
            gate.specs["inspect"] = ("查询本次 Docker 演练与部署差异", {"source": str})
        return dual_agent.Session.tools(self, gate)

    def diagnosis_task(self):
        return compact(dict(alert=self.alert, sources=self.sources))
