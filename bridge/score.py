"""Read paired live runs. Keep the policy, controller and repair verdicts separate."""

import argparse
import json
from pathlib import Path
import re

from training.policy import FIELDS, MAX_CALLS
from .otel import MENU, _confirmed

EXPECTED = Path(__file__).resolve().parents[2] / "TraceWise-Agent/eval/expected.json"
STAGES = ("base", "sft", "grpo")
CASES = ("s1", "s2", "s3", "s4")
S4_NAMES = {"status": "container", "code": "deploy", "metrics": "metrics"}


def _check_schedule(root):
    schedule = json.loads((root / "schedule.json").read_bytes())
    cases = {p.name for p in root.iterdir() if p.is_dir()}
    if not (
        schedule["mode"] == "live_sdk"
        and schedule["memory"] == schedule["skills"] == "off"
        and cases
        and cases <= set(CASES)
        and sorted(cases) == sorted(schedule["cases"])
        and sorted(STAGES) == sorted(schedule["stages"])
    ):
        raise ValueError("Unexpected or incomplete live SDK schedule")
    for case in cases:
        found = {p.name for p in (root / case).iterdir() if p.is_dir()}
        if found != set(STAGES):
            raise ValueError(
                f"Missing or unexpected trial: {case}/{sorted(found ^ set(STAGES))[0]}"
            )
    return sorted(cases)


def _check_repair(report, events, plan):
    repair = [e for e in events if e["role"] == "repair"]
    if not (
        plan in ("code_fix", "hybrid")
        and (report.get("repair_model") or {}).get("model") == "Qwen3.5-9B"
        and any(
            e["role"] == "controller"
            and e["event"] == "model_switch"
            and e.get("model") == "Qwen3.5-9B"
            and e.get("role_name") == "repair"
            for e in events
        )
        and any(e["event"] == "generation" and e.get("text") for e in repair)
        and any(
            e["event"] == "tool"
            and e["tool"] == "test"
            and e["result"].get("verified") is True
            for e in repair
        )
        and any(
            e["event"] == "sdk_result"
            and not e.get("degraded")
            and (e.get("structured") or {}).get("verified") is True
            for e in repair
        )
    ):
        raise ValueError("Missing 9B repair session or verification events")


def _verify_receipts(folder, report, calls):
    """Check the controller's independent receipts, without exposing them to the model."""
    case = report["scenario"]
    if case == "s4":
        oom = report["oom"]
        if not (
            oom["oom_killed"] is True
            and oom["exit_code"] == 137
            and oom["oom_events"] > 0
        ):
            raise ValueError("Missing OOM receipt")
        recovered = oom["restarted"] is True and oom["after"]["healthy"] is True
        verified = (report.get("fix") or {}).get("verified") is True and (
            report.get("fixed") or {}
        ).get("verified") is True
        if verified is not report["verified"] or recovered is not report["recovery_ok"]:
            raise ValueError("Conflicting S4 repair or recovery receipts")
        return
    window = json.loads((folder / "window.json").read_bytes())
    tools = [e["args"]["source"] for e in calls]
    if not (
        window["case"] == case
        and window["fault_confirmed"] is True
        and _confirmed(case, window["before"], window["during"])
        and window["recovery_ok"] is report["recovery_ok"] is True
        and window["recovery"]["config_restored"] is True
        and window["tools"] == tools == report["observed"]
        and set(window["readings"]) == set(tools)
        and all(
            window["readings"][k]["observation"] == e["result"]
            for k, e in zip(tools, calls)
        )
    ):
        raise ValueError("Inconsistent fault window, tool readings or recovery")


def _row(folder, report, events, spec, adapter):
    case, stage = report["scenario"], report["stage"]
    s4 = case == "s4"
    if report["notifications_sent"] is not False or report["memory"]["mode"] != "off":
        raise ValueError("Expected memory and notifications off")
    if not s4 and (
        report["verified"]
        or (report.get("fix") or {}).get("verified")
        or report.get("repair_model")
        or any(e["role"] == "repair" for e in events)
    ):
        raise ValueError("Only S4 can run the repair agent")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", report["original_route"]):
        raise ValueError("Expected controller route identifier")

    d, tools, calls, complete = audit_turns(
        report, events, adapter, S4_NAMES if s4 else None
    )
    if not set(tools) <= (set(S4_NAMES.values()) if s4 else set(MENU)):
        raise ValueError("Unknown inspect source")
    _verify_receipts(folder, report, calls)
    if report["verified"]:
        _check_repair(report, events, d["plan"])
    return dict(
        scenario=case,
        stage=stage,
        service=d["service"],
        kind=d["kind"],
        plan=d["plan"],
        patch=d.get("patch"),
        service_ok=d["service"] in spec["services"],
        kind_ok=d["kind"] in spec["kinds"],
        action_ok=d["plan"] == spec["action"] if "action" in spec else None,
        repair_selected=d["plan"] in ("code_fix", "hybrid") if s4 else None,
        tools=tools,
        calls=len(tools),
        complete=complete,
        original_route=report["original_route"],
        local_route=report.get("route"),
        repair_started=bool(report.get("repair_model")),
        verified=report["verified"] if s4 else None,
        recovery_ok=report["recovery_ok"],
        cleanup=report["cleanup"],
    )


def audit_turns(report, events, adapter, names=None):
    """Pair each policy action with its authorized MCP call, then check the final handoff."""
    stage = report["stage"]
    diag = [e for e in events if e["role"] == "diagnose"]
    turns = [e["policy"] for e in diag if e["event"] == "generation"]
    if not turns or any(t["stage"] != stage or t["adapter"] != adapter for t in turns):
        raise ValueError("Missing or mismatched policy turns")
    d = turns[-1]["decisions"]
    if report.get("policy_decisions", d) != d:
        raise ValueError("Inconsistent raw policy decision")
    if turns[-1]["source"] is not None or any(
        d.get(k) not in FIELDS[k] for k in ("service", "kind", "plan")
    ):
        raise ValueError("Missing terminal decision")
    chosen = [t["source"] for t in turns[:-1]]
    requested = [names[k] for k in chosen] if names else chosen
    hooks = [e for e in diag if e["event"] == "pre_tool_use"]
    calls = [e for e in diag if e["event"] == "tool"]
    if any(e["tool"] != "inspect" for e in calls):
        raise ValueError("Only inspect is permitted during diagnosis")
    tools = [e["args"]["source"] for e in calls]
    results = [e for e in diag if e["event"] == "sdk_result"]
    audit = report["hooks"]["diagnose"]
    n = len(tools)
    complete = (
        2 <= n <= MAX_CALLS
        and len(set(tools)) == n
        and [
            e["event"]
            for e in diag
            if e["event"] in {"generation", "pre_tool_use", "tool", "sdk_result"}
        ]
        == ["generation", "pre_tool_use", "tool"] * n + ["generation", "sdk_result"]
        and requested == tools == report["observed"]
        and len(hooks) == n == audit["dispatched"]
        and audit["complete"] is True
        and len({h["tool_use_id"] for h in hooks}) == n
        and all(
            h["decision"] == "allow"
            and h["tool_use_id"] == e["tool_use_id"]
            and h["tool_name"] == "mcp__tracewise__inspect"
            and e.get("result")
            for h, e in zip(hooks, calls)
        )
        and len(results) == 1
        and not results[0].get("degraded")
        and (results[0].get("structured") or {}).get("evidence") == tools
        and report["diagnosis"]["evidence"] == tools
    )
    return d, tools, calls, complete


def score(path):
    """Return sanitized per-run rows. Never silently drop a missing stage."""
    root = Path(path)
    expected = json.loads(EXPECTED.read_bytes())
    rows = []
    adapters = None
    for case in _check_schedule(root):
        for stage in STAGES:
            folder = root / case / stage
            if (
                not (folder / "report.json").is_file()
                or not (folder / "events.jsonl").is_file()
            ):
                raise ValueError(f"Missing report or events: {case}/{stage}")
            report = json.loads((folder / "report.json").read_bytes())
            model = report["model"]
            if (
                report["scenario"],
                report["stage"],
                model["ready"],
                model["model"],
            ) != (
                case,
                stage,
                "qwen17",
                "Qwen3-1.7B",
            ):
                raise ValueError(f"Wrong run identity: {case}/{stage}")
            if adapters is None:
                adapters = model["adapters"]
                if (
                    adapters["base"] is not None
                    or not adapters["sft"]
                    or not adapters["grpo"]
                    or adapters["sft"] == adapters["grpo"]
                ):
                    raise ValueError("Expected base and two separate adapters")
            if adapters != model["adapters"]:
                raise ValueError(f"Adapter mismatch: {case}/{stage}")
            with (folder / "events.jsonl").open(encoding="utf-8") as f:
                events = [json.loads(line) for line in f]
            rows.append(_row(folder, report, events, expected[case], adapters[stage]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        rows = score(args.path)
    except (ValueError, OSError, KeyError, TypeError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(
        "Case Stage  1.7B service / kind / plan / patch (+ matched, - missed, . N/A) | inspect and audit | local route | 9B fix | environment reset | cleanup"
    )
    for r in rows:

        def mark(key):
            return {True: "+", False: "-", None: "."}[r[key]]

        print(
            f"{r['scenario']}   {r['stage']:5}  {r['service']}{mark('service_ok')} / "
            f"{r['kind']}{mark('kind_ok')} / {r['plan']}{mark('action_ok')} / {r['patch'] or '.'} | "
            f"{r['calls']}{mark('complete')} {','.join(r['tools'])} | {r['local_route']} | "
            f"{mark('verified') if r['repair_started'] else '.'} | {mark('recovery_ok')} | {mark('cleanup')}"
        )


if __name__ == "__main__":
    main()
