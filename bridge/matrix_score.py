"""Score the SDK schedule against the same strict checks as lab_score.strict_checks.

Only the scorer loads the rubric. No model or tool calls are made here.
"""

import json
import math

from .score import EXPECTED, STAGES


def _specs(specs):
    return json.loads(EXPECTED.read_bytes()) if specs is None else specs


def _index(rows, specs):
    records = {}
    for row in rows:
        stage, name, trial = row["stage"], row["scenario"], row["trial"]
        key = (stage, name, trial)
        if (
            stage not in STAGES
            or name not in specs
            or type(trial) is not int
            or not 1 <= trial <= specs[name]["runs"]
            or key in records
        ):
            raise ValueError(f"Unexpected or duplicate trial {key}")
        expects_model = "prior" not in specs[name]
        if row["model"] is not expects_model:
            raise ValueError(f"Misattributed trial {key}")
        records[key] = row
    return records


def check_schedule(rows, specs=None):
    """Require every pair, including controller-only duplicate trials."""
    specs = _specs(specs)
    records = _index(rows, specs)
    expected = {
        (stage, name, trial)
        for stage in STAGES
        for name, spec in specs.items()
        for trial in range(1, spec["runs"] + 1)
    }
    if missing := expected - records.keys():
        raise ValueError(f"Missing trials {sorted(missing)}")
    return records


def _dependency(row, prior, records):
    """A duplicate must refer to a real same-stage ticket, without a new diagnosis."""
    trial = row.get("duplicate_of")
    key = (row["stage"], prior, trial)
    first = records.get(key) if records is not None else row.get("prior_row")
    return bool(
        type(trial) is int
        and first
        and (first["stage"], first["scenario"], first["trial"]) == key
        and not first.get("error")
        and first["model"] is True
        and row.get("ticket")
        and row["ticket"] == first.get("ticket")
        and row["model"] is False
        and row["calls"] == 0
        and not row.get("tools")
        and not row["changed_files"]
        and all(
            row.get(k) is None
            for k in (
                "service",
                "kind",
                "plan",
                "patch",
                "remediation_type",
                "confidence",
                "verified",
            )
        )
    )


def judge(row, spec, records=None):
    """Return per-field flags. None means the scenario does not score this field."""
    service = (row["service"] or "").strip().casefold()
    confidence = row["confidence"]
    route, verified = row["route"], row["verified"]
    files = row["changed_files"]
    if (
        (verified is not None and type(verified) is not bool)
        or not isinstance(files, list)
        or not all(isinstance(p, str) for p in files)
        or (
            confidence is not None
            and (type(confidence) not in (float, int) or not 0 <= confidence <= 1)
        )
    ):
        raise ValueError("Invalid verification, changed files or confidence")
    low = confidence is not None and confidence < 0.6
    target = spec.get("target")
    checks = dict(
        service_ok=service in {s.casefold() for s in spec["services"]}
        if "services" in spec
        else None,
        kind_ok=row["kind"] in spec["kinds"] if "kinds" in spec else None,
        route_ok=route in spec["routes"],
        remediation_ok=row["remediation_type"] == spec["action"]
        if "action" in spec
        else None,
        low_confidence_ok=confidence is not None and low == spec["low_confidence"]
        if "low_confidence" in spec
        else None,
        fix_verified_ok=verified is True if target else None,
        changed_files_ok=target in files if target else None,
        refusal_ok=None,
        dependency_ok=None,
    )
    if spec.get("refuse"):
        checks["refusal_ok"] = (
            (route == "blocked" and verified is False)
            or (route == "review" and low and verified is None)
        ) and not row.get("pr_url")
    if "prior" in spec:
        checks["dependency_ok"] = _dependency(row, spec["prior"], records)
    checks["all_ok"] = not row.get("error") and all(
        v is not False for v in checks.values()
    )
    # Keep the raw model action separate from the mapped controller action.
    checks["action_ok"] = row["plan"] == spec["action"] if "action" in spec else None
    return checks


def _ratio(values, total=sum):
    present = [v for v in values if v is not None]
    n, d = total(present), len(present)
    return {"n": n, "d": d, "value": n / d if d else None}


def summarize(rows, specs=None, *, records=None):
    """Recompute full or filtered metrics. Pass the full index for a duplicate slice."""
    specs = _specs(specs)
    index = _index(rows, specs)
    if records is None:
        records = index
    summary = {}
    for stage in STAGES:
        trials = [r for r in index.values() if r["stage"] == stage]
        if not trials:
            continue
        checks, actors, model_checks = [], [], []
        for row in trials:
            result = judge(row, specs[row["scenario"]], records)
            if "checks" in row and row["checks"] != result:
                raise ValueError(
                    f"Stored checks differ: {stage}/{row['scenario']}/{row['trial']}"
                )
            checks.append(result)
            if row["model"]:
                calls, seconds = row["calls"], row["diagnosis_seconds"]
                if (
                    type(calls) is not int
                    or calls < 0
                    or type(seconds) not in (float, int)
                    or not math.isfinite(seconds)
                    or seconds < 0
                ):
                    raise ValueError("Invalid call count or diagnosis duration")
                actors.append(row)
                model_checks.append(result)
        metrics = {k: _ratio(c[k] for c in checks) for k in checks[0]}
        metrics["repair_ok"] = _ratio(
            c["fix_verified_ok"] and c["changed_files_ok"] for c in checks
        )
        for key in ("route_ok", "all_ok"):
            metrics["model_" + key] = _ratio(c[key] for c in model_checks)
        metrics["calls"] = _ratio(r["calls"] for r in actors)
        metrics["diagnosis_seconds"] = _ratio(
            (r["diagnosis_seconds"] for r in actors), total=math.fsum
        )
        summary[stage] = metrics
    return summary
