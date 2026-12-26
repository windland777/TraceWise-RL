"""Recompute frozen Qwen3-1.7B results without models or private inputs."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "decisions.jsonl"
MODES = ("plain", "masked", "held")
STAGES = ("base", "sft", "grpo")


def load_rows():
    text = RECORDS.read_text(encoding="utf8")
    expected = (ROOT / "decisions.sha256").read_text("ascii").strip()
    if hashlib.sha256(text.encode()).hexdigest() != expected:
        raise ValueError("逐单记录与快照不符，请核对文件完整性")
    return [json.loads(s) for s in text.splitlines()]


def _ratio(n, d):
    return {"n": n, "d": d, "value": n / d} if d else None


def _count(values):
    # Null means the case has no label for this field.
    flags = [x for x in values if x is not None]
    if not all(type(x) is bool for x in flags):
        raise ValueError("判定项必须是布尔值或空值")
    return _ratio(sum(flags), len(flags))


def _group(rows, held):
    stats = {k: _count(r["checks"][k] for r in rows) for k in ("service_ok", "kind_ok")}
    stats["action"] = _count(r["action"] for r in rows)
    if held:
        stats["route_ok"] = _count(r["checks"]["route_ok"] for r in rows)
        stats["joint"] = _count(r["all_ok"] for r in rows)
        return stats

    actors = [r for r in rows if r["model"]]
    stats["routed"] = _count(r["checks"]["route_ok"] for r in rows)
    stats["route_ok"] = _count(r["checks"]["route_ok"] for r in actors)
    stats["action_final"] = _count(r["checks"]["remediation_ok"] for r in actors)
    stats["all_ok"] = _count(r["all_ok"] for r in rows)
    stats["end"] = _count(r["all_ok"] for r in actors)
    stats["escalate"] = _count(r["plan"] == "escalate" for r in actors)
    stats["fixed"] = _count(
        r["checks"]["fix_verified_ok"] and r["checks"]["changed_files_ok"]
        for r in actors
    )
    stats["refusal"] = _count(r["checks"]["refusal_ok"] for r in actors)
    unique = {r["input_id"]: r["all_ok"] for r in actors}
    if len(unique) != 18 or any(unique[r["input_id"]] != r["all_ok"] for r in actors):
        raise ValueError("输入去重分组或重复输入的判定不一致")
    stats["dedup"] = _count(unique.values())
    tools = [r["tools"] for r in actors]
    calls = sum(map(len, tools))
    valid = sum(r["valid"] for r in actors)
    stats["calls"] = _ratio(calls, len(actors))
    stats["valid"] = _ratio(valid, calls)
    stats["invalid"] = _ratio(calls - valid, calls)
    stats["repeats"] = _ratio(calls - sum(len(set(t)) for t in tools), calls)
    stats["over_budget"] = _count(len(t) > 4 for t in tools)
    stats["prechecks"] = _ratio(sum(r["prechecks"] for r in actors), len(actors))
    return stats


def transitions(rows, mode, earlier, later):
    """Pair by trial, excluding the one controller-only duplicate."""
    if mode not in ("plain", "masked"):
        raise ValueError("只对多轮场景做决策配对")

    def stage(name):
        return {
            (r["scenario"], r["trial"]): r
            for r in rows
            if r["mode"] == mode and r["stage"] == name and r["model"]
        }

    a, b = stage(earlier), stage(later)
    if a.keys() != b.keys() or len(a) != 24:
        raise ValueError("配对不完整")
    won = [i for i in a if not a[i]["all_ok"] and b[i]["all_ok"]]
    lost = [i for i in a if a[i]["all_ok"] and not b[i]["all_ok"]]
    return dict(
        won=len(won),
        lost=len(lost),
        from_review=sum(
            a[i]["plan"] == "escalate" and b[i]["plan"] in ("online_op", "hybrid")
            for i in won
        ),
        to_review=sum(
            a[i]["plan"] != "escalate" and b[i]["plan"] == "escalate" for i in lost
        ),
        same_tools=sum(a[i]["tools"] == b[i]["tools"] for i in won),
    )


def summarize(rows):
    """Preserve the two controller replays and the distinct four-field protocol."""
    groups = {(m, s): [] for m in MODES for s in STAGES}
    for r in rows:
        known = [x for x in r["checks"].values() if x is not None]
        if (
            not known
            or any(type(x) is not bool for x in known)
            or r["all_ok"] is not all(known)
        ):
            raise ValueError("整单结论和逐项判定冲突")
        duplicate = r["scenario"] == "s5_dup"
        if duplicate and (r.get("tools") or r["plan"] or r["route"] != "duplicate"):
            raise ValueError("控制器去重记录不应包含模型动作")
        key = r["mode"], r["stage"]
        if key not in groups or type(r["model"]) is not bool or r["model"] == duplicate:
            raise ValueError("无效评测条件或模型参与标志")
        groups[key].append(r)
    summary = {m: {} for m in MODES}
    expected = {}
    for (mode, stage), group in groups.items():
        held = mode == "held"
        keys = Counter((r["scenario"], r["trial"]) for r in group)
        if (
            len(keys) != (22 if held else 25)
            or len(group) != len(keys)
            or len({r["scenario"] for r in group}) != (22 if held else 13)
            or sum(r["model"] for r in group) != (22 if held else 24)
            or keys != expected.setdefault(held, keys)
        ):
            raise ValueError(f"{mode}/{stage} 出现缺失、重复或未配对试次")
        summary[mode][stage] = _group(group, held)
    return summary
