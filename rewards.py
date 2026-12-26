"""只读复算组内优势。改系数只重排既有轨迹，绝不修改训练与评测。"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, stdev

ARCHIVE = Path(__file__).with_name("reports") / "rollouts.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def analyze(group, weight=1.0):
    """Group-relative scores with sample standard deviation, as used in training."""
    require(0 <= weight <= 1, "覆盖系数须在 [0, 1] 内")
    require(len(group) == 4, "每条告警需要四条轨迹")
    # Round the decimal rewards before detecting ties, not the advantages.
    scores = [
        round(r["process"] + weight * r["coverage"] + r["outcome"] + r["penalty"], 9)
        for r in group
    ]
    center, std = mean(scores), stdev(scores)
    leaders = [i for i, score in enumerate(scores) if score == max(scores)]
    best = max(r["outcome"] for r in group)
    matches = [group[i]["outcome"] == best for i in leaders]
    verdict = (
        "conflict" if not any(matches) else ("mixed" if not all(matches) else "aligned")
    )
    return dict(
        scores=scores,
        mean=center,
        std=std,
        leaders=leaders,
        advantages=[(s - center) / (std + 1e-6) for s in scores],
        verdict=verdict,
    )


def summary(data, weight=1.0):
    stats = Counter()
    for group in data["groups"].values():
        result = analyze(group, weight)
        stats["varied"] += result["std"] > 0
        stats[result["verdict"]] += 1
        stats["positive_changed"] += sum(
            (x > 1e-6) != (r["advantage"] > 1e-6)
            for x, r in zip(result["advantages"], group)
        )
    return {
        k: stats[k]
        for k in ("conflict", "mixed", "aligned", "varied", "positive_changed")
    }


def validate(data):
    groups, meta = data["groups"], data["training"]
    require(len(groups) == meta["trajectories"] == 59, "主实验告警数不一致")
    counts = Counter()
    for key, group in groups.items():
        result = analyze(group)
        for i, r in enumerate(group):
            require(
                len(set(r["tools"])) == len(r["tools"]) <= 4, f"{key} 工具重复或超预算"
            )
            require(abs(result["scores"][i] - r["total"]) < 1e-7, f"{key} 总奖励不匹配")
            require(
                abs(result["advantages"][i] - r["advantage"]) < 1e-5,
                f"{key} 优势不匹配",
            )
            counts.update(r["tools"])
    require(sum(counts.values()) == meta["calls"] == 733, "工具次数不一致")
    require(
        meta["evidence"] == meta["calls"] - counts["details"] == 619, "取证次数不一致"
    )
    require(
        meta["records"] == meta["tool_targets"] + len(groups) == 613, "前缀数不一致"
    )
    require(meta["rollouts"] == 4 * len(groups), "轨迹数不一致")
    require(summary(data)["varied"] == meta["varied"], "奖励有差异的组数不一致")
    return data


def load():
    return validate(json.loads(ARCHIVE.read_text("utf8")))


def show(data, case, weight):
    group = data["groups"][case]
    result = analyze(group, weight)
    print(
        f"训练告警 #{case} · 覆盖系数 {weight:g} · "
        + ("按训练记录复算" if weight == 1 else "固定轨迹重排，未更新参数")
    )
    print("编号    总分     优势    终局     工具顺序  →  处置")
    for i, r in enumerate(group):
        print(
            f" {i + 1}     {result['scores'][i]:5.2f}   {result['advantages'][i]:+6.3f}   "
            f"{r['outcome']:.2f}     {' → '.join(r['tools'])}  →  {r['plan']}"
        )
    stats = summary(data, weight)
    print(
        f"共 {len(data['groups'])} 组。总分最优与终局最优完全错开 {stats['conflict']} 组，"
        f"混合并列 {stats['mixed']} 组，有奖励差异 {stats['varied']} 组。"
    )


if __name__ == "__main__":
    data = load()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="0379", choices=sorted(data["groups"]))
    p.add_argument("--weight", type=float, default=1.0)
    args = p.parse_args()
    if not math.isfinite(args.weight) or not 0 <= args.weight <= 1:
        p.error("覆盖系数必须在 0 到 1 之间")
    show(data, args.case, args.weight)
