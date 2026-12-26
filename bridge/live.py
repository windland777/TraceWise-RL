"""Use the 1.7B diagnostician inside TraceWise Agent. No training or external delivery."""

import argparse
import asyncio
from contextlib import closing
from datetime import datetime
import json
import time

from . import otel
from .sdk_session import (
    ROOT,
    STAGES,
    MemorySession,
    ServiceSession,
    Student,
    dual_agent,
    s4_live,
    compact,
)

CASES = (*otel.CASES, "s4")


def save(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)


def trial(student, folder, case, stage):
    folder.mkdir(parents=True, exist_ok=False)
    print(case, stage, folder, flush=True)

    def log(role, event, **data):
        with (folder / "events.jsonl").open("a", encoding="utf8") as stream:
            print(compact(dict(role=role, event=event, **data)), file=stream)
        if event in (
            "tool",
            "sdk_result",
            "error",
            "model_switch",
            "oom",
            "begin_fixed_load",
        ):
            print(role, event, compact(data)[:165], flush=True)

    model = student.start()
    extra = {}
    start = time.monotonic()
    if case in otel.CASES:
        with otel.window(case, folder) as probe:
            session = ServiceSession(student, stage, case, log, probe)
            report = asyncio.run(session.run())
        audit = probe.audit
        recovered = (
            audit["recovery_ok"]
            and audit["fault_confirmed"]
            and audit["tools"] == list(session.observed)
        )
        verified = False
        extra.update(window="window.json", fault_confirmed=audit["fault_confirmed"])
    elif case == "s4":
        with s4_live.LiveService(s4_live.SERVICE, s4_live.BASE, folder) as live:
            crash = live.observe_oom()
            log("controller", "oom", peak=crash["peak_mib"], events=crash["oom_events"])
            session = MemorySession(student, stage, log, folder, live)
            report = asyncio.run(session.run())
            if session.bench and session.bench.diff():
                (folder / "candidate.diff").write_bytes(
                    session.bench.diff().encode("utf8")
                )
            verified = bool(
                (report.get("fix") or {}).get("verified")
                and session.fixed
                and session.fixed["verified"]
            )
            recovered = bool(crash["restarted"] and crash["after"]["healthy"])
            extra.update(
                oom=crash,
                fixed=session.fixed,
                check=session.check,
                agent_restart=session.restart_receipt,
                change_commit=session.revision,
                deployed=s4_live.BASE,
            )
    else:
        raise ValueError("Unsupported service")
    # Reach this point only after the independent guard or Docker context exits successfully.
    log("controller", "cleanup", case=case, recovery_ok=recovered)
    report.update(
        scenario=case,
        stage=stage,
        model=model,
        sdk=dual_agent.sdk.__version__,
        sdk_seconds_with_environment=round(time.monotonic() - start, 3),
        diagnosis_seconds=session.diagnosis_seconds,
        original_route=report["route"],
        route="local_fix_verified" if verified else "manual_review",
        verified=verified,
        cleanup=True,
        recovery_ok=recovered,
        observed=list(session.observed),
        hooks=session.hook_audit,
        memory={"mode": "off"},
        policy_decisions=session.proposal,
        repair_model=session.repair_model,
        confidence_source="controller_gate_only",
        **extra,
    )
    dual_agent.notify(folder, report, send=False)
    save(folder / "report.json", report)
    print(
        "decision",
        session.proposal,
        "repair",
        verified,
        "recovery",
        recovered,
        flush=True,
    )
    if (
        not recovered
        or not session.proposal
        or not session.hook_audit.get("diagnose", {}).get("complete")
    ):
        raise RuntimeError("Incomplete trial. Inspect events and recovery receipts.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=CASES,
        nargs="+",
        required=True,
        help="s1 商品接口、s2 广告 CPU、s3 Kafka 积压、s4 隔离容器 OOM。会触发本地受控故障",
    )
    parser.add_argument(
        "--stage",
        choices=STAGES,
        nargs="+",
        default=STAGES,
        help="默认以 Base、SFT、GRPO 顺序分别执行",
    )
    args = parser.parse_args(argv)
    if len(set(args.case)) != len(args.case) or len(set(args.stage)) != len(args.stage):
        parser.error("请勿重复填写场景或模型阶段")
    dual_agent.check_controller()
    if "s4" in args.case:
        dual_agent.lab_repair._source()
    root = ROOT / "runs" / datetime.now().strftime("sdk-%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True, exist_ok=False)
    save(
        root / "schedule.json",
        dict(
            cases=args.case,
            stages=args.stage,
            mode="live_sdk",
            memory="off",
            skills="off",
        ),
    )
    print(root, flush=True)
    with closing(Student()) as student:
        for case in args.case:
            for stage in args.stage:
                trial(student, root / case / stage, case, stage)
    if set(args.stage) == set(STAGES):
        from .score import score

        save(root / "comparison.json", score(root))
        print("三阶段事件与验收记录已核对", root / "comparison.json")


if __name__ == "__main__":
    main()
