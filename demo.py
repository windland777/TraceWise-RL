"""TraceWise-RL · 本地回放和奖励复算。无推理、训练或外部请求。"""

import argparse
import json
import math
from pathlib import Path

from evaluation import load_rows, summarize, transitions
from bridge.matrix_report import load as load_matrix
from rewards import load, show, summary, require

ROOT = Path(__file__).resolve().parent
STAGES = ("base", "sft", "grpo")


def matrix_view():
    """Only public labels and decisions go into the standalone page."""
    data = load_matrix()
    modules = {
        "recommendation_server.py": "推荐服务主模块",
        "stats.py": "并发统计模块",
        "ranking.py": "排序模块",
        "dedupe.py": "去重模块",
    }
    for spec in data["specs"].values():
        if spec.get("target"):
            spec["target"] = modules[spec["target"]]
    for r in data["rows"]:
        r["changed_files"] = [modules[name] for name in r["changed_files"]]
        for key in (
            "first_input",
            "ticket",
            "report_sha256",
            "events_sha256",
            "folder",
        ):
            r.pop(key, None)
    return data


def compare_third_step(handoff):
    """Compare conditional probabilities only at an identical decision state."""
    out = {}
    for stage in ("sft", "grpo"):
        step = handoff[stage]["steps"][2]
        p = step["probabilities"]
        require(
            step["field"] == "tool" and set(p) == {"code", "finish"},
            "第三步合法动作不一致",
        )
        require(
            all(0 <= x <= 1 for x in p.values())
            and math.isclose(sum(p.values()), 1, abs_tol=1e-6),
            "第三步分布异常",
        )
        require(step["action"] == max(p, key=p.get), "第三步与本次贪心策略不符")
        require(
            step["prompt_sha256"] == handoff["sft"]["steps"][2]["prompt_sha256"],
            "第三步输入不一致",
        )
        out[stage] = dict(code=p["code"], action=step["action"])
    return out


def data():
    saved = load()
    matrix = matrix_view()
    advice = json.loads((ROOT / "reports/advice.json").read_bytes())
    require(advice["adapter"] == matrix["adapters"]["grpo"], "消融权重不符")
    live = json.loads((ROOT / "reports/live.json").read_bytes())
    expected = [(c, s) for c in ("s1", "s2", "s4") for s in STAGES]
    require(
        [(r["scenario"], r["stage"]) for r in live["rows"]] == expected, "缺少现场配对"
    )
    require(
        all(
            live["adapters"][s] == saved["training"][s]["adapter_sha256"]
            for s in ("sft", "grpo")
        ),
        "实测权重不匹配",
    )
    rows = load_rows()
    metrics = summarize(rows)
    handoff = json.loads((ROOT / "bridge/sample.json").read_text("utf8"))
    require(handoff["executed"] is False, "只读回放不得包含已执行的操作")
    require(
        handoff["sft_sha256"] == saved["training"]["sft"]["adapter_sha256"],
        "SFT 适配器不一致",
    )
    require(
        handoff["adapter_sha256"] == saved["training"]["grpo"]["adapter_sha256"],
        "适配器不一致",
    )
    sample = {
        key: {field: handoff[key][field] for field in ("tools", "decisions")}
        for key in STAGES
    }
    return dict(
        **saved,
        matrix=matrix,
        advice={"groups": advice["groups"]},
        live=live,
        metrics=metrics,
        pairs={
            name: {
                "sft": transitions(rows, name, "base", "sft"),
                "grpo": transitions(rows, name, "sft", "grpo"),
            }
            for name in ("plain", "masked")
        },
        rows=rows,
        handoff=sample,
        step3=compare_third_step(handoff),
        preview=handoff["preview"],
    )


def render(snapshot):
    template = (ROOT / "view.html.in").read_text("utf8")
    require(template.count("/*SNAPSHOT*/") == 1, "模板缺少唯一数据入口")
    payload = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return template.replace("/*SNAPSHOT*/", payload)


def ratio(stat):
    return f"{stat['n']}/{stat['d']} ({stat['value']:.0%})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", action="store_true", help="从本地快照重建 index.html"
    )
    args = parser.parse_args()
    snap = data()
    meta = snap["training"]
    print(f"TraceWise-RL    {meta['model']}    本地实验记录")
    print(
        f"{meta['trajectories']} 条教师轨迹 → {meta['records']} 个监督目标 → "
        f"{meta['rollouts']} 条学生轨迹 → {meta['grpo']['updates']} 次 GRPO 更新\n"
    )
    print("SDK 实测记录 ·", snap["live"]["run"], "本命令只读，不触发故障")
    for r in snap["live"]["rows"]:
        print(
            r["scenario"],
            r["stage"].upper(),
            " → ".join(r["tools"]),
            r["kind"],
            r["plan"],
            r["patch"] or "",
            "9B 隔离修复通过" if r["verified"] else "",
        )
    print("\n另一单推荐服务 OOM · 历史证据只读推理，未执行修复。")
    for key, row in snap["handoff"].items():
        print(key.upper(), " → ".join(row["tools"]), row["decisions"])
    print("取证第三步，同一输入，选择继续查代码的条件概率")
    for key, row in snap["step3"].items():
        print(key.upper(), f"{row['code']:.2%}", "→", row["action"])
    print("\n再看评测工单 s1 / 1。相同告警，三个模型分别作出了什么决定？")
    for stage in STAGES:
        r = next(
            r
            for r in snap["rows"]
            if r["mode"] == "plain"
            and r["stage"] == stage
            and r["scenario"] == "s1"
            and r["trial"] == 1
        )
        print(
            stage.upper(),
            " → ".join(r["tools"]),
            r["kind"],
            r["plan"],
            "通过" if r["all_ok"] else "未通过",
        )
    print("\n评测                        Base          SFT           GRPO")
    for name, mode, key in [
        ("完整告警 · 整单", "plain", "all_ok"),
        ("遮蔽告警 · 整单", "masked", "all_ok"),
        ("留出工单 · 四字段", "held", "joint"),
    ]:
        print(
            name,
            "  ".join(f"{ratio(snap['metrics'][mode][s][key]):>12}" for s in STAGES),
        )
    print("回放各含一单程序去重。留出工单协议不同。以上均为探索性结果。\n")
    show(snap, "0379", 1)
    print(
        "覆盖系数 ×0.1 时，错开",
        summary(snap, 0.1)["conflict"],
        "组。只改变排序，不代表准确率提高。",
    )
    if args.build:
        (ROOT / "index.html").write_text(render(snap), encoding="utf8", newline="\n")
        print("\n已重建", ROOT / "index.html")


if __name__ == "__main__":
    main()
