"""Read-only handoff of S4 evidence to the 1.7B policy."""

import json

from training.environment import LIMIT, Recorded


class S4(Recorded):
    descriptions = {
        "metrics": "读取服务内存、请求数与历史记录数的变化",
        "status": "查看容器资源限制、退出及重启信息",
        "code": "检查最近一次部署的源码差异",
    }


def s4_observation(source, result):
    """The live SDK and archived runs must expose the same fields to the policy."""
    if source == "metrics":
        key = "metrics"
        value = {k: result[k] for k in ("columns", "samples")}
    elif source == "container":
        key = "status"
        fields = ("limit_mib", "oom_killed", "oom_events", "exit_code", "restarted")
        value = {k: result[k] for k in fields}
    elif source == "deploy":
        key = "code"
        value = [
            line.split("#", 1)[0].rstrip()
            for line in result["change"].splitlines()
            if line.startswith(("+", "-"))
            and not line.startswith(("+++", "---"))
            and line[1:].split("#", 1)[0].strip()
        ]
    else:
        raise ValueError("Unexpected S4 observation")
    if not value:
        raise ValueError("Empty S4 observation")
    return key, json.dumps(value, ensure_ascii=False, separators=(",", ":"))[:LIMIT]


def handoff(alert, events):
    """Only pre-repair inspect observations are eligible for the student."""
    bank = {}
    for event in events:
        if event["role"] == "repair" or event["event"] == "sdk_result":
            break
        if event["role"] != "diagnose" or event["event"] != "tool":
            continue
        if event["tool"] == "restart":
            break
        if event["tool"] != "inspect":
            continue
        source, result = event["args"]["source"], event["result"]
        if source not in {"metrics", "container", "deploy"}:
            continue
        key, visible = s4_observation(source, result)
        if key in bank:
            raise ValueError(f"Invalid S4 observation: {key}")
        bank[key] = {"visible": visible}
    if set(bank) != S4.descriptions.keys():
        raise ValueError("Need all three S4 inspect observations before handoff")
    return S4("s4", {"summary": alert["alertname"]}, bank)
