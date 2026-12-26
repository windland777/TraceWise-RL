"""Run from TraceWise-RL with python -m bridge [--infer]."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from . import handoff
from training.environment import digest
from training.paths import ARCHIVE, WORKSPACE

HERE = Path(__file__).resolve().parent
RUN = WORKSPACE / "TraceWise-Agent/runs/s4-live-20261223-233227-402479"


def recommend(model, case):
    import torch
    from training import policy

    row = policy.new_sample(case.key, 0, 0)
    allowed = set(case.tools())
    for field in policy.fields():
        prefix = tuple(row["tools"])
        if not policy.needed(row, field) or (
            field == "tool" and not case.tools(prefix)
        ):
            continue
        state = policy.encode(model.tok, case, prefix, row["decisions"], field, allowed)
        with torch.inference_mode():
            probs = model.logprobs([state])[0, : len(state.options)].exp()
            if not torch.isfinite(probs).all():
                raise ValueError("Invalid action probabilities")
            action = state.options[probs.argmax().item()]
        row["steps"].append(
            {
                "field": field,
                "action": action,
                "prompt_sha256": policy.signature(state),
                "probabilities": {
                    k: round(p, 6)
                    for k, p in zip(state.options, probs.tolist(), strict=True)
                },
            }
        )
        policy.progress(row, field, action)
    return {k: row[k] for k in ("steps", "tools", "decisions")}


def source_case():
    """Extract the two shared observations without exposing any code or final decision."""
    report = json.loads((RUN / "report.json").read_bytes())
    with (RUN / "events.jsonl").open(encoding="utf8") as stream:
        case = handoff(report["alert"], map(json.loads, stream))
    evidence = {tool: case.step((), tool) for tool in case.tools()}
    return case, {
        "source": RUN.name,
        "model": "Qwen3-1.7B",
        "mode": "read_only_replay",
        "input_sha256": digest([case.alert, evidence]),
        "preview": {k: json.loads(evidence[k]) for k in ("metrics", "status")},
        "executed": False,
    }


def infer():
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled"
    )
    from training.grpo import Policy, restore_checked, seed

    case, result = source_case()
    seed()
    model = Policy()
    result["base"] = recommend(model, case)
    training = ARCHIVE / "runs/orig-train-02"
    result["sft_sha256"] = restore_checked(model, training / "sft")
    if (
        result["sft_sha256"]
        != json.loads((training / "rl/config.json").read_bytes())["sft_sha256"]
    ):
        raise ValueError("Unexpected SFT parent for this GRPO adapter")
    result["sft"] = recommend(model, case)
    result["adapter_sha256"] = restore_checked(model, training / "rl")
    result["grpo"] = recommend(model, case)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--infer", action="store_true", help="用本机 GPU 重新推理")
    options.add_argument(
        "--check", action="store_true", help="对照本机故障现场记录核验输入"
    )
    args = parser.parse_args()
    if args.infer and os.name == "nt":
        keys = [f"{k}/p" for k in ("TW_RL_ARCHIVE", "TW_RL_MODEL") if os.getenv(k)]
        env = dict(
            os.environ, WSLENV=":".join(x for x in [os.getenv("WSLENV"), *keys] if x)
        )
        py = "../agentic-search-rl/.repro/train/bin/python"
        cmd = [
            "wsl.exe",
            "-d",
            "Ubuntu-24.04",
            "--exec",
            py,
            "-B",
            "-m",
            "bridge",
            "--infer",
        ]
        raise SystemExit(subprocess.run(cmd, cwd=HERE.parent, env=env).returncode)
    if args.infer:
        data = infer()
        (HERE / "latest.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), "utf8"
        )
    else:
        data = json.loads((HERE / "sample.json").read_bytes())
        if args.check:
            _, expected = source_case()
            if any(data[k] != value for k, value in expected.items()):
                raise ValueError("故障证据和留存输入不匹配")
            print("本机事件流、输入指纹及两项观测核验通过。")
    print("本机重新推理" if args.infer else "离线读取预测", "·", data["source"])
    print("告警含服务名，仅供单例分析。下列动作均为建议，未执行处置。")
    for stage in ("base", "sft", "grpo"):
        r = data[stage]
        print(stage.upper(), " → ".join(r["tools"]), r["decisions"])
    a, b = (data[k]["steps"][2] for k in ("sft", "grpo"))
    if a["prompt_sha256"] == b["prompt_sha256"] and set(a["probabilities"]) == {
        "finish",
        "code",
    }:
        print("第 3 步，输入相同。合法菜单中选择查看代码的概率")
        for name, step in (("SFT", a), ("GRPO", b)):
            print(f"{name}  {step['probabilities']['code']:.2%}  选择 {step['action']}")


if __name__ == "__main__":
    main()
