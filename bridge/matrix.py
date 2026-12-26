"""Run the fixed 13-case schedule. Never retry a completed diagnosis for its score."""

import argparse
import asyncio
from contextlib import closing, contextmanager, nullcontext
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

from training.policy import TOOLS
from . import live
from .score import EXPECTED
from .sdk_session import ROOT, STAGES, ServiceSession, Student, dual_agent, compact

GROUPS = {
    "docker": ("s4",),
    "otel": ("s3", "s1", "s2"),
    "logic": ("s_lowconf", "s6_info"),
    "bench": (
        "s7_hybrid",
        "s8_fix_fail",
        "s9_adv",
        "s10_ranking",
        "s11_dedupe",
        "s12_race",
    ),
}


def schedule():
    payload = EXPECTED.read_bytes()
    return dict(
        mode="matrix_v1",
        stages=list(STAGES),
        cases={k: v["runs"] for k, v in json.loads(payload).items()},
        expected_sha256=sha256(payload).hexdigest(),
        memory="off",
        skills="off",
    )


def location(root, case, trial, stage):
    return root / case / str(trial) / stage


def attempt(root, case, trial, stage):
    """Incomplete runs are preserved, and cannot displace a completed trial."""
    first = location(root, case, trial, stage)
    dest = first
    i = 0
    while dest.exists() and not (dest / "report.json").exists():
        if (dest / "window.json").exists():
            audit = json.loads((dest / "window.json").read_bytes())
            if not audit.get("recovery_ok"):
                raise RuntimeError(f"Check environment recovery before retrying {dest}")
        i += 1
        dest = first.with_name(f"{stage}_retry{i}")
    return dest


class Evidence:
    """Ticket details are authored text. Only the isolated bench supplies test data."""

    def __init__(self, case, folder):
        _, inputs = dual_agent.load_case(case)
        self.notes = {"details": inputs["description"]}
        self.bench = None
        if case in GROUPS["bench"]:
            from .bench import Bench

            self.bench = Bench(folder)
        else:
            self.notes["runbook"] = inputs["runbook"]
        self.menu = {name: TOOLS[name] for name in self.notes}
        if self.bench:
            self.menu.update(self.bench.menu)
        live.save(folder / "notes.json", self.notes)

    def inspect(self, source):
        if source in self.notes:
            return {"data": self.notes[source]}
        if self.bench is None:
            raise ValueError("No fixture available")
        return self.bench.inspect(source)


class TicketSession(ServiceSession):
    """Only an authorized recommendation fixture can run a selected patch template."""

    def prepare_repair(self, rc):
        return bool(
            self.probe.bench
            and self.proposal
            and self.proposal.get("service")
            == rc.get("suspect_service")
            == "recommendation"
            and self.proposal.get("patch") not in (None, "abstain")
        )

    async def run(self):
        controller, _ = dual_agent.lab_routes.load_controller()
        from agent.agents import code_fix

        async def verify(rc, *, cwd):
            if not self.prepare_repair(rc):
                raise ValueError("No fixture repair grant")
            self.check = self.probe.bench.verify(self.proposal["patch"])
            self.log("controller", "template_test", **self.check)
            self.bench = SimpleNamespace(verified=self.check["verified"])
            return dict(
                fix=controller.FixResult(
                    verified=self.check["verified"],
                    changed_files=self.check["changed_files"],
                ),
                meta={"degraded": None, "executor": "local_template"},
            )

        with patch.object(code_fix, "code_fix", verify):
            return await super().run()


@contextmanager
def duplicate(folder, stage):
    """Submit the duplicate inside the first s2 call's real ingest cache and TTL."""
    controller, _ = dual_agent.lab_routes.load_controller()
    run = controller.run
    raw = json.loads((dual_agent.lab_routes.BASE / "alerts/s5_dup.json").read_bytes())
    repeated = dict(
        alertname=raw["annotations"]["summary"],
        labels={"severity": raw["labels"]["severity"]},
    )

    async def paired(alert):
        first = await run(alert)
        if repeated != alert or first["meta"].get("degraded"):
            raise ValueError("Cannot pair duplicate to a different or failed alert")

        async def unexpected(*args, **kwargs):
            raise ValueError("Duplicate was not intercepted by the controller")

        with patch.object(controller, "diagnose", unexpected):
            second = await run(repeated)
        live.save(
            folder / "duplicate.json",
            dict(
                scenario="s5_dup",
                stage=stage,
                duplicate_of=1,
                **{
                    k: second[k] for k in ("alert", "route", "meta", "diagnosis", "fix")
                },
            ),
        )
        return first

    with patch.object(controller, "run", paired):
        yield


def ticket_trial(student, folder, case, stage):
    folder.mkdir(parents=True, exist_ok=False)

    def log(role, event, **data):
        with (folder / "events.jsonl").open("a", encoding="utf8") as f:
            print(compact(dict(role=role, event=event, **data)), file=f)

    session = TicketSession(student, stage, case, log, Evidence(case, folder))
    started = time.perf_counter()
    report = asyncio.run(session.run())
    if (
        not session.proposal
        or report["meta"].get("degraded")
        or not session.hook_audit["diagnose"]["complete"]
    ):
        raise RuntimeError(f"Incomplete SDK session at {folder}")
    report.update(
        scenario=case,
        stage=stage,
        model=session.model,
        sdk=dual_agent.sdk.__version__,
        diagnosis_seconds=session.diagnosis_seconds,
        sdk_seconds_with_environment=round(time.perf_counter() - started, 3),
        original_route=report.pop("route"),
        observed=list(session.observed),
        policy_decisions=session.proposal,
        hooks=session.hook_audit,
        repair_model=None,
        check=session.check,
        notifications_sent=False,
        memory={"mode": "off"},
        cleanup=session.check is None or session.check["rolled_back"],
    )
    live.save(folder / "report.json", report)
    print(case, stage, session.proposal, report["original_route"], flush=True)


def run(root, groups):
    dual_agent.check_controller()
    config = schedule()
    if not root.exists():
        root.mkdir(parents=True)
        live.save(root / "schedule.json", config)
    if config != json.loads((root / "schedule.json").read_bytes()):
        raise ValueError("Schedule or reference checks changed")
    print(root, flush=True)
    with closing(Student()) as student:
        for group in groups:
            for case in GROUPS[group]:
                for trial in range(1, config["cases"][case] + 1):
                    # Rotate the starting checkpoint across the three repeats.
                    idx = (trial - 1) % len(STAGES)
                    for stage in STAGES[idx:] + STAGES[:idx]:
                        folder = attempt(root, case, trial, stage)
                        if folder.exists():
                            continue
                        print("begin", folder, flush=True)
                        if group in ("docker", "otel"):
                            pair = case == "s2" and trial == 1
                            with duplicate(folder, stage) if pair else nullcontext():
                                live.trial(student, folder, case, stage)
                        else:
                            ticket_trial(student, folder, case, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        nargs="?",
        default=ROOT / "runs" / datetime.now().strftime("matrix-%Y%m%d-%H%M%S-%f"),
    )
    parser.add_argument("--group", nargs="+", choices=GROUPS, default=list(GROUPS))
    args = parser.parse_args()
    run(args.root.resolve(), args.group)
