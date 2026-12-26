"""One offline Qwen3-1.7B policy for all diagnosis stages, one JSON line per turn."""

from contextlib import redirect_stdout
import json
import math
import sys
import time

from training import policy
from training.data import read
from training.paths import ARCHIVE


class Stages:
    """The GRPO file is a complete adapter. Restore by value, never stack adapters."""

    def __init__(self, model, run, restore_checked):
        self.model = model
        self.snapshots = {"base": model.weights()}
        self.adapters = {"base": None}
        for stage, folder in (("sft", "sft"), ("grpo", "rl")):
            fingerprint = restore_checked(model, run / folder)
            if (
                stage == "sft"
                and fingerprint != read(run / "rl/config.json")["sft_sha256"]
            ):
                raise ValueError("GRPO parent differs from the loaded SFT adapter")
            self.snapshots[stage] = model.weights()
            self.adapters[stage] = fingerprint
        self.current = "grpo"

    def select(self, stage):
        if not isinstance(stage, str) or stage not in self.adapters:
            raise ValueError("Unknown model stage")
        if self.current != stage:
            self.current = None
            self.model.restore(self.snapshots[stage])
            self.current = stage
        return self.adapters[stage]


class Incident:
    """Only the controller knows what the next inspect call will return."""

    def __init__(self, summary, menu, evidence):
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Missing alert summary")
        if (
            not isinstance(menu, dict)
            or len(menu) < 2
            or not set(menu) <= policy.TOOLS.keys() - {"finish"}
            or any(not isinstance(s, str) or not s.strip() for s in menu.values())
        ):
            raise ValueError("Invalid inspect menu")
        if not isinstance(evidence, list) or len(evidence) > policy.MAX_CALLS:
            raise ValueError("Invalid evidence or exceeded inspect budget")
        self.alert = {"summary": summary}
        self.descriptions = menu
        self.seen = {}
        for item in evidence:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("Expected [source, observation]")
            name, value = item
            if not isinstance(name, str) or name not in menu or name in self.seen:
                raise ValueError("Unknown or repeated evidence source")
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Missing observation")
            self.seen[name] = value

    def tools(self, prefix):
        return [k for k in self.descriptions if k not in prefix]

    def step(self, prefix, name):
        return self.seen[name]


def respond(stages, request, probabilities):
    """Return immediately for inspect. Only a terminal turn can select diagnosis fields."""
    start = time.monotonic()
    if not isinstance(request, dict) or set(request) != {
        "stage",
        "summary",
        "menu",
        "evidence",
    }:
        raise ValueError("Invalid diagnosis request")
    stage = request["stage"]
    case = Incident(request["summary"], request["menu"], request["evidence"])
    adapter = stages.select(stage)
    prefix = tuple(case.seen)
    row = policy.new_sample("", 0, 0)
    row["tools"] = list(prefix)
    source = None
    for field in policy.fields():
        if not policy.needed(row, field):
            continue
        if field == "tool" and (
            len(prefix) >= policy.MAX_CALLS or not case.tools(prefix)
        ):
            continue
        state = policy.encode(
            stages.model.tok,
            case,
            prefix,
            row["decisions"],
            field,
            set(case.descriptions),
        )
        values = probabilities(state)
        if (
            len(values) != len(state.options)
            or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
            or not math.isclose(sum(values), 1.0, abs_tol=1e-5)
        ):
            raise ValueError("Invalid action probabilities")
        action = state.options[values.index(max(values))]
        row["steps"].append(
            dict(
                field=field,
                action=action,
                prompt_sha256=policy.signature(state),
                probabilities=dict(zip(state.options, values, strict=True)),
                tokens=len(state.ids),
            )
        )
        policy.progress(row, field, action)
        if field == "tool" and action != "finish":
            source = action
            break
    return dict(
        stage=stage,
        adapter=adapter,
        source=source,
        decisions=row["decisions"],
        steps=row["steps"],
        input_tokens=sum(s["tokens"] for s in row["steps"]),
        output_tokens=len(row["steps"]),
        seconds=round(time.monotonic() - start, 4),
    )


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    with redirect_stdout(sys.stderr):
        from training.grpo import Policy, restore_checked, seed
        import torch

        seed()
        stages = Stages(Policy(), ARCHIVE / "runs/orig-train-02", restore_checked)

    @torch.inference_mode()
    def probabilities(state):
        logp = stages.model.logprobs([state], temperature=1.0)
        return logp[0, : len(state.options)].exp().tolist()

    emit(
        dict(
            ready="qwen17",
            model="Qwen3-1.7B",
            gpu=torch.cuda.get_device_name(),
            adapters=stages.adapters,
        )
    )
    for line in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                answer = respond(stages, json.loads(line), probabilities)
        except Exception as exc:
            answer = {"error": str(exc)[:240] or type(exc).__name__}
        emit(answer)


if __name__ == "__main__":
    main()
