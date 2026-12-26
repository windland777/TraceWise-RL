"""Recompute the 75-ticket comparison, with optional raw SDK and environment audit."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from evaluation.export import ROUTES
from .matrix_score import check_schedule, judge, summarize
from .score import EXPECTED, STAGES, _row, audit_turns

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "reports/matrix.json"
NORMALIZE = dict(
    ROUTES,
    feishu_fix_unverified="blocked",
    auto_remediated="recovered",
    auto_remediated_and_code_fix_pr="hybrid",
)
GROUPS = ("live", "bench", "logic")
LABELS = {
    "service_ok": "根因服务",
    "kind_ok": "故障分类",
    "route_ok": "控制器路由",
    "action_ok": "模型处置动作",
    "all_ok": "整单严格通过",
    "model_all_ok": "仅模型参与的整单",
    "repair_ok": "目标文件与修复验收",
    "calls": "平均取证次数",
    "diagnosis_seconds": "平均诊断秒数",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def adapters():
    training = read(ROOT / "reports/rollouts.json")["training"]
    return {s: None if s == "base" else training[s]["adapter_sha256"] for s in STAGES}


def duplicate(folder, stage):
    path = folder / "duplicate.json"
    r = read(path)
    require(
        r["scenario"] == "s5_dup"
        and r["stage"] == stage
        and r["duplicate_of"] == 1
        and r["alert"] == read(folder / "report.json")["alert"]
        and r["diagnosis"] is r["fix"] is None,
        "Unexpected duplicate processing",
    )
    return dict(
        stage=stage,
        scenario="s5_dup",
        trial=1,
        group="logic",
        model=False,
        ticket=r["meta"]["fingerprint"],
        duplicate_of=1,
        route=NORMALIZE[r["route"]],
        service=None,
        kind=None,
        plan=None,
        patch=None,
        remediation_type=None,
        confidence=None,
        verified=None,
        changed_files=[],
        tools=[],
        calls=0,
        diagnosis_seconds=None,
        decisions=0,
        folder=folder.name,
        report_sha256=digest(path),
    )


def verify_bench(folder, r, events, calls, group):
    available = {name: {"data": v} for name, v in read(folder / "notes.json").items()}
    if group == "bench":
        bench = read(folder / "bench.json")
        available.update(bench["readings"])
    for call in calls:
        require(
            call["result"] == available[call["args"]["source"]],
            "Evidence differs from receipt",
        )
    checks = [e for e in events if e["event"] == "template_test"]
    require(
        r["repair_model"] is None and not any(e["role"] == "repair" for e in events),
        "Template cannot be credited to another model",
    )
    if r["check"] is None:
        require(
            not checks and not (r["fix"] or {}).get("verified"), "Missing template test"
        )
        return
    require(group == "bench" and len(checks) == 1, "Unexpected repair")
    result = read(folder / "repair/report.json")
    require(
        result["source_digest"] == bench["source_digest"]
        and result["rolled_back"]
        and result["action"] == r["policy_decisions"]["patch"]
        and all(
            result[k] == r["check"][k] == checks[0][k]
            for k in ("action", "verified", "changed_files", "new_failures", "reason")
        )
        and result["verified"] == r["fix"]["verified"]
        and result["changed_files"] == r["fix"]["changed_files"],
        "Contradictory template receipts",
    )
    if result["verified"]:
        require(
            not result["new_failures"]
            and result["target_test"] in result["baseline_failed"]
            and result["target_test"] in result["after"]["passed_tests"]
            and (folder / "repair/change.patch").stat().st_size > 0,
            "No red-to-green evidence",
        )


def evidence(folder, r, case, group):
    if group != "live":
        if group == "bench":
            probe = read(folder / "bench.json")["probe"]
            return dict(
                passed=len(probe["passed_tests"]), failed=len(probe["failed_tests"])
            )
        return {}
    if case == "s4":
        o = r["oom"]
        data = dict(
            peak_mib=o["peak_mib"], oom_events=o["oom_events"], exit_code=o["exit_code"]
        )
        if r["verified"]:
            f = r["fixed"]
            before, after = [
                read(folder / f"pytest-{phase}.json") for phase in ("before", "after")
            ]
            require(
                before["target_exit"] == 1
                and after["target_exit"] == 0
                and not r["check"]["new_failures"]
                and f["oom_events"] == 0
                and f["after"]["healthy"]
                and f["after"]["requests"] >= f["target_requests"],
                "Missing isolated regression or load test",
            )
            data.update(
                fixed_requests=f["after"]["requests"],
                fixed_peak_mib=f["peak_mib"],
                fixed_oom=f["oom_events"],
                existing_failures=len(r["check"]["after_failed"]),
            )
        return data
    w = read(folder / "window.json")
    key, name, end = {
        "s1": ("http_status", "product-catalog", "product_status"),
        "s2": ("cpu_cores", "ad", "ad_cores"),
        "s3": ("orders_consumer_lag", None, "orders_consumer_lag"),
    }[case]
    values = [w[t][key][name] if name else w[t][key] for t in ("before", "during")]
    data = dict(metric=key, readings=values + [w["recovery"][end]])
    if "traces" in r["observed"]:
        j = w["readings"]["traces"]["observation"]["jaeger"]
        data.update(matched=j["matched"], queries=j["queries"])
    return data


def model_row(folder, case, t, stage, group, spec, weights):
    r = read(folder / "report.json")
    m = r["model"]
    require(
        r["stage"] == stage
        and r["scenario"] == case
        and m["model"] == "Qwen3-1.7B"
        and m["ready"] == "qwen17"
        and m["adapters"] == weights
        and r["cleanup"]
        and r["notifications_sent"] is False
        and r["memory"]["mode"] == "off"
        and not r["meta"].get("degraded"),
        f"Incorrect model or incomplete run {folder}",
    )
    events = [
        json.loads(line) for line in (folder / "events.jsonl").read_bytes().splitlines()
    ]
    if group == "live":
        audit = _row(folder, r, events, spec, weights[stage])
        require(
            audit["complete"] and audit["recovery_ok"], f"Live audit failed {folder}"
        )
        tools = audit["tools"]
    else:
        _, tools, calls, complete = audit_turns(r, events, weights[stage])
        require(complete, f"SDK audit failed {folder}")
        verify_bench(folder, r, events, calls, group)
    steps = [
        s
        for e in events
        if e["role"] == "diagnose" and e["event"] == "generation"
        for s in e["policy"]["steps"]
    ]
    for step in steps:
        p = step["probabilities"]
        require(
            step["action"] == max(p, key=p.get) and abs(sum(p.values()) - 1) < 1e-5,
            "Selected action does not match logits",
        )
    d, diag = r["policy_decisions"], r["diagnosis"]
    require(
        d == {s["field"]: s["action"] for s in steps if s["field"] != "tool"}
        and d["service"] == diag["suspect_service"]
        and d["kind"] == diag["kind"]
        and not diag["executed_actions"]
        and not (r["fix"] or {}).get("pr_url"),
        "Policy or execution mismatch",
    )
    fix = r["fix"] or {}
    return dict(
        stage=stage,
        scenario=case,
        trial=t,
        group=group,
        model=True,
        ticket=r["meta"]["fingerprint"],
        duplicate_of=None,
        service=d["service"],
        kind=d["kind"],
        plan=d["plan"],
        patch=d.get("patch"),
        confidence=diag["confidence"],
        remediation_type=diag["remediation_type"],
        route=NORMALIZE[r["original_route"]],
        verified=fix.get("verified"),
        changed_files=fix.get("changed_files", []),
        tools=tools,
        calls=len(tools),
        diagnosis_seconds=r["diagnosis_seconds"],
        decisions=len(steps),
        sdk=r["sdk"],
        first_input=steps[0]["prompt_sha256"],
        measurement=evidence(folder, r, case, group),
        report_sha256=digest(folder / "report.json"),
        events_sha256=digest(folder / "events.jsonl"),
        folder=folder.name,
    )


def aggregate(rows, specs):
    index = check_schedule(rows, specs)
    first = {}
    for row in rows:
        expected_group = (
            "live"
            if row["scenario"] in ("s1", "s2", "s3", "s4")
            else "logic"
            if row["scenario"] in ("s_lowconf", "s5_dup", "s6_info")
            else "bench"
        )
        require(row["group"] == expected_group, "Wrong execution environment")
        if row["model"]:
            require(
                2 <= row["calls"] <= 4
                and len(set(row["tools"])) == len(row["tools"]) == row["calls"]
                and row["diagnosis_seconds"] > 0,
                "Invalid diagnosis counters",
            )
            key = row["scenario"], row["trial"]
            require(
                first.setdefault(key, row["first_input"]) == row["first_input"],
                "Unpaired starting prompts",
            )
        result = judge(row, specs[row["scenario"]], index)
        require(row.setdefault("checks", result) == result, "Saved score differs")
    return {
        k: summarize(
            [r for r in rows if k == "all" or r["group"] == k], specs, records=index
        )
        for k in ("all", *GROUPS)
    }


def extract(root):
    from .matrix import GROUPS as batches, attempt, schedule

    config = read(root / "schedule.json")
    require(config == schedule(), "Scoring reference or schedule changed")
    rows, specs, weights = [], read(EXPECTED), adapters()
    for name, spec in specs.items():
        if name == "s5_dup":
            continue
        group = next(k for k, cases in batches.items() if name in cases)
        if group in ("docker", "otel"):
            group = "live"
        for t in range(1, spec["runs"] + 1):
            for stage in STAGES:
                folder = attempt(root, name, t, stage)
                rows.append(model_row(folder, name, t, stage, group, spec, weights))
                if name == "s2" and t == 1:
                    rows.append(duplicate(folder, stage))
    return dict(
        run=root.name,
        schedule=config,
        adapters=weights,
        specs=specs,
        metrics=aggregate(rows, specs),
        rows=rows,
    )


def load():
    obj = read(DEST)
    require(
        obj["adapters"] == adapters()
        and obj["metrics"] == aggregate(obj["rows"], obj["specs"]),
        "Inconsistent snapshot",
    )
    if EXPECTED.exists():
        require(
            read(EXPECTED) == obj["specs"]
            and digest(EXPECTED) == obj["schedule"]["expected_sha256"],
            "Unexpected reference",
        )
    return obj


def write_csv(obj, dest):
    """One row per scheduled trial. Leave inapplicable checks blank."""
    groups = dict(live="现场故障", bench="隔离代码", logic="告警流程")
    with dest.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "场景",
                "名称",
                "试次",
                "阶段",
                "执行环境",
                "模型参与",
                "工具顺序",
                "取证数",
                "诊断秒数",
                "服务",
                "类型",
                "模型动作",
                "控制器路由",
                "补丁建议",
                "改动文件",
                "服务命中",
                "类型命中",
                "动作命中",
                "路由命中",
                "验收及目标文件",
                "整单通过",
                "原始记录",
            ]
        )
        for r in obj["rows"]:
            c = r["checks"]
            path = (
                f"{r['scenario']}/{r['trial']}/{r['folder']}/report.json"
                if r["model"]
                else f"s2/1/{r['folder']}/duplicate.json"
            )
            flags = [c[k] for k in ("service_ok", "kind_ok", "action_ok", "route_ok")]
            flags += [c["fix_verified_ok"] and c["changed_files_ok"], c["all_ok"]]
            writer.writerow(
                [
                    r["scenario"],
                    obj["specs"][r["scenario"]]["name"],
                    r["trial"],
                    r["stage"],
                    groups[r["group"]],
                    int(r["model"]),
                    " → ".join(r["tools"]),
                    r["calls"],
                    r["diagnosis_seconds"],
                    r["service"],
                    r["kind"],
                    r["plan"],
                    r["route"],
                    r["patch"],
                    ", ".join(r["changed_files"]),
                    *[int(v) if v is not None else "" for v in flags],
                    f"runs/{obj['run']}/{path}",
                ]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="以验收结果替换演示快照")
    mode.add_argument(
        "--preview", action="store_true", help="单独查看新批次，不覆盖演示快照"
    )
    parser.add_argument("--csv", type=Path, help="导出逐单结果到指定 CSV")
    args = parser.parse_args()
    if args.root:
        snapshot = extract(args.root.resolve())
        if args.write:
            DEST.write_text(
                json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n",
                encoding="utf8",
            )
        if not args.preview:
            require(load() == snapshot, "Portable records differ from the SDK log")
        data = snapshot
    elif args.write or args.preview:
        parser.error("--write and --preview require raw records")
    else:
        data = load()
    if args.csv:
        write_csv(data, args.csv)
    print(data["run"], "Base / SFT / GRPO")
    for k, scores in data["metrics"].items():
        print("\n", k)
        for key, label in LABELS.items():

            def show(m):
                if not m["d"]:
                    return "—"
                if key in ("calls", "diagnosis_seconds"):
                    return f"{m['value']:.2f}"
                return f"{m['n']}/{m['d']} ({m['value']:.2%})"

            print(label, "  ".join(show(scores[s][key]) for s in STAGES))


if __name__ == "__main__":
    main()
