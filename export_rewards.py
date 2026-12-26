"""从本地记录导出匿名决策和数值。默认只核验，不写入。"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from rewards import ARCHIVE, require, validate

LOCAL = Path(
    os.environ.get(
        "TW_RL_ARCHIVE", Path(__file__).resolve().parents[1] / "aiops-rca-agent"
    )
)


def read(path):
    return json.loads(path.read_text("utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(root):
    src = root / "orig-train-02"
    config = read(src / "config.json")
    opts = read(src / "rl/config.json")
    sft, rl = (read(src / part / "done.json") for part in ("sft", "rl"))
    require(
        config["model"] == "Qwen3-1.7B" and sft["mode"] == "filtered",
        "模型或数据集不符",
    )
    require(opts["sft_sha256"] == sft["adapter_sha256"], "适配器父级不符")
    evaluated = read(root / "orig-eval-01/checkpoints.json")
    for part, stage, meta in (("sft", "sft", sft), ("rl", "grpo", rl)):
        actual = digest(src / part / "adapter/adapter_model.safetensors")
        require(
            actual == meta["adapter_sha256"] == evaluated[stage]["adapter"],
            "评测权重不符",
        )
        updates = read(src / part / "updates.json")
        require(
            len(updates) == meta["updates"]
            and all(u["grad_before_clip"] > 0 for u in updates),
            "更新记录不完整",
        )
    targets = read(src / "sft/targets.json")
    ids = set(opts["training_ids"])
    require(
        Counter(x["trajectory"] for x in targets if x["type"] == "diagnosis")
        == Counter(ids),
        "每单应有唯一终局目标",
    )
    require(
        {x["trajectory"] for x in targets} == ids
        and not ids.intersection(config["removed"]),
        "训练集与隔离清单冲突",
    )
    require(
        len(targets) == len({t["index"] for t in targets}) == sft["records"], "重复前缀"
    )
    require(
        sum(t["target"] for t in targets) == sft["supervised_tokens"], "目标长度不符"
    )

    samples = src / "rl/samples.jsonl"
    groups = defaultdict(dict)
    for line in samples.read_text("utf8").splitlines():
        row = json.loads(line)
        require(row["id"] in ids, "未知告警")
        group, slot = row["id"].split("_")[1], row["sample"]
        require(group.isdecimal() and slot not in groups[group], "重复采样编号")
        tools = []
        decisions = {}
        for step in row["steps"]:
            field, action = step["field"], step["action"]
            require(action in step["options"], "动作越界")
            if field != "tool":
                decisions[field] = action
            elif action != "finish":
                tools.append(action)
        require(
            tools == row["tools"] and decisions == row["decisions"], "路径与提交不一致"
        )
        r = row["reward"]
        # Opening the incident description consumes a turn but adds no telemetry.
        evidence = [t for t in tools if t != "details"]
        require([ref["action"] for ref in r["refs"]] == evidence, "观测引用不匹配")
        groups[group][slot] = dict(
            tools=tools,
            service=decisions["service"],
            kind=decisions["kind"],
            plan=decisions["plan"],
            patch=decisions.get("patch"),
            process=round(sum(r["step_rewards"]), 8),
            coverage=round(sum(r["credit_rewards"]), 8),
            outcome=round(r["outcome_breakdown"]["total"], 8),
            penalty=round(sum(v for k, v in r.items() if k.endswith("_penalty")), 8),
            total=round(r["total_reward"], 8),
            advantage=row["advantage"],
        )
    require(
        all(set(g) == set(range(opts["group"])) for g in groups.values()),
        "同组采样缺失",
    )
    meta = {
        **{
            k: sft[k]
            for k in ("records", "trajectories", "tool_targets", "supervised_tokens")
        },
        **{k: rl[k] for k in ("rollouts", "calls", "evidence", "varied")},
        "model": config["model"],
        "trainable": config["trainable"],
        "sample_sha256": digest(samples),
    }
    for part, done in (("sft", sft), ("grpo", rl)):
        meta[part] = {
            k: done[k] for k in ("seconds", "peak_gib", "updates", "adapter_sha256")
        }
    return validate(
        dict(
            training=meta,
            groups={k: [g[i] for i in sorted(g)] for k, g in sorted(groups.items())},
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="重建当前项目的脱敏快照")
    args = parser.parse_args()
    data = extract(LOCAL / "runs")
    if args.write:
        ARCHIVE.parent.mkdir(exist_ok=True)
        ARCHIVE.write_text(
            json.dumps(data, ensure_ascii=False, indent=1) + "\n", "utf8"
        )
    require(read(ARCHIVE) == data, "快照与本地训练记录不符")
    print("训练目标、适配器、评测指纹、工具与回报核验通过。")
