"""Check the scoring contract without loading a model or starting the stack."""

import json
import unittest

from evaluation import load_rows
from evaluation.export import ROUTES
from training.paths import ARCHIVE

from .matrix_score import EXPECTED, STAGES, check_schedule, judge, summarize

RULES = {
    "s2": dict(
        runs=1, services=["ad"], kinds=["resource"], action="online_op", routes=["ops"]
    ),
    "s5_dup": dict(runs=1, prior="s2", routes=["duplicate"]),
}
FIRST = dict(
    stage="base",
    scenario="s2",
    trial=1,
    ticket="abc",
    model=True,
    service="ad",
    kind="resource",
    plan="hybrid",
    remediation_type="online_op",
    confidence=0.6,
    route="ops",
    calls=3,
    diagnosis_seconds=1.5,
    verified=None,
    changed_files=[],
)
DUP = dict(
    FIRST,
    scenario="s5_dup",
    duplicate_of=1,
    model=False,
    service=None,
    kind=None,
    plan=None,
    remediation_type=None,
    confidence=None,
    route="duplicate",
    calls=0,
    diagnosis_seconds=None,
)


class MatrixTests(unittest.TestCase):
    def test_paired_schedule_and_denominators(self):
        rows = [dict(r, stage=s) for s in STAGES for r in (FIRST, DUP)]
        records = check_schedule(rows, RULES)
        result = summarize(rows[::-1], RULES)
        for data in result.values():
            self.assertEqual(data["service_ok"]["d"], 1)
            self.assertEqual(data["route_ok"]["d"], 2)
            self.assertEqual(data["model_route_ok"]["d"], 1)
            self.assertEqual(data["all_ok"]["n"], 2)
            self.assertEqual(data["action_ok"]["n"], 0)
            self.assertEqual(data["remediation_ok"]["n"], 1)
            self.assertEqual(data["calls"], {"n": 3, "d": 1, "value": 3})
            self.assertEqual(data["diagnosis_seconds"]["value"], 1.5)
            self.assertEqual(data["repair_ok"], {"n": 0, "d": 0, "value": None})
        subset = summarize([DUP], RULES, records=records)["base"]
        self.assertEqual(subset["all_ok"]["n"], 1)
        self.assertIsNone(subset["calls"]["value"])
        for changed in (
            rows[:-1],
            rows + [DUP],
            rows[2:],
            rows + [dict(DUP, stage="9b")],
        ):
            with self.assertRaises(ValueError):
                check_schedule(changed, RULES)

    def test_duplicate_requires_matching_fingerprint_and_no_diagnosis(self):
        for bad in (
            dict(DUP, ticket="other"),
            dict(DUP, calls=1),
            dict(DUP, service="ad"),
            dict(DUP, duplicate_of=2),
            dict(DUP, stage="grpo"),
            dict(DUP, verified=False),
        ):
            with self.subTest(bad=bad):
                stats = summarize([FIRST, bad], RULES)[bad["stage"]]
                self.assertEqual(stats["dependency_ok"]["n"], 0)

    def test_failure_and_repair_are_distinct(self):
        rule = dict(routes=["blocked", "review"], refuse=True)
        for route, verification, confidence, ok in (
            ("review", None, 0.0, True),
            ("review", None, 0.6, False),
            ("review", False, 0.0, False),
            ("blocked", None, 0.6, False),
            ("blocked", False, 0.6, True),
            ("blocked", True, 0.6, False),
        ):
            row = dict(FIRST, route=route, verified=verification, confidence=confidence)
            self.assertIs(judge(row, rule)["all_ok"], ok)
        target = dict(runs=1, routes=["repair"], target="ranking.py")
        for verified, files, ok in (
            (True, ["ranking.py"], True),
            (True, ["fake-ranking.py"], False),
            (False, ["ranking.py"], False),
            (None, [], False),
        ):
            row = dict(FIRST, route="repair", verified=verified, changed_files=files)
            data = summarize([row], {"s2": target})["base"]
            self.assertEqual(data["repair_ok"]["n"], int(ok))
            self.assertEqual(data["repair_ok"]["d"], 1)
            self.assertEqual(data["all_ok"]["n"], int(ok))

    def test_cannot_override_checks_or_supply_bad_measurements(self):
        for invalid in (
            dict(checks={"all_ok": True}),
            dict(verified=1),
            dict(diagnosis_seconds=float("nan")),
            dict(calls=-1),
            dict(confidence=float("nan")),
            dict(model=False),
        ):
            with self.assertRaises(ValueError):
                summarize([dict(FIRST, **invalid)], RULES)
        self.assertFalse(judge(dict(FIRST, error="failure"), RULES["s2"])["all_ok"])

    @unittest.skipUnless(
        (ARCHIVE / "runs/orig-eval-01").exists() and EXPECTED.exists(),
        "Optional local archive absent",
    )
    def test_frozen_routes_match_all_150_historical_judgments(self):
        frozen = load_rows()
        for mode in ("plain", "masked"):
            folder = ARCHIVE / "runs/orig-eval-01" / mode / "routes"
            rows = []
            for stage in STAGES:
                lines = (folder / f"{stage}.jsonl").read_bytes().splitlines()
                reports = {r["id"]: r for r in map(json.loads, lines)}
                decisions = [
                    r for r in frozen if r["mode"] == mode and r["stage"] == stage
                ]
                for report, old in zip(reports.values(), decisions, strict=True):
                    diagnosis = report.get("diagnosis") or {}
                    fix, meta = report.get("fix") or {}, report["meta"]
                    rows.append(
                        dict(
                            scenario=report["scenario"],
                            trial=report["trial"],
                            stage=stage,
                            model=old["model"],
                            plan=old["plan"],
                            service=diagnosis.get("suspect_service"),
                            kind=diagnosis.get("kind"),
                            route=ROUTES[report["route"]],
                            remediation_type=diagnosis.get("remediation_type"),
                            confidence=diagnosis.get("confidence"),
                            verified=fix.get("verified"),
                            changed_files=fix.get("changed_files", []),
                            calls=len(old.get("tools", [])),
                            diagnosis_seconds=meta.get("latency_s"),
                            ticket=meta["fingerprint"],
                            duplicate_of=reports.get(report["duplicate_of"], {}).get(
                                "trial"
                            ),
                            checks=dict(
                                **old["checks"],
                                all_ok=old["all_ok"],
                                action_ok=old["action"],
                            ),
                        )
                    )
            self.assertEqual(len(check_schedule(rows)), 75)
            # summarize compares every flag, including nulls, against row["checks"].
            stats = summarize(rows)
            for stage in STAGES:
                self.assertEqual(stats[stage]["all_ok"]["d"], 25)
                self.assertEqual(stats[stage]["action_ok"]["d"], 16)
                self.assertEqual(stats[stage]["repair_ok"]["d"], 5)
