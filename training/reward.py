"""Read-only bridge from policy-selected training observations to the AIOps reward router.

The agent chooses a service, a category, a plan and optionally a patch action.
Only the scorer reads external labels. The route here is the upstream optimistic
estimate, never proof of a verified fix, online action, PR, or recovered service.
"""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys

from .policy import KINDS, MAX_CALLS, PATCHES, PLANS, SERVICES
from .paths import UPSTREAM, COLD

for _root in (UPSTREAM, UPSTREAM / "AIops-agent", COLD):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from agent.core.schema import Diagnosis  # noqa: E402
from grpo.reward_router import compute_trajectory_reward  # noqa: E402
from grpo.to_verl_dataset import map_ground_truth  # noqa: E402
from grpo.verl_reward_adapter import infer_route_optimistic  # noqa: E402
from reward.anti_hacking import has_fabricated_evidence  # noqa: E402
from reward.credit_assignment import compute_credit_assignment_rewards  # noqa: E402
from reward.step_reward import compute_step_rewards  # noqa: E402
from reward.trajectory import Step, Trajectory  # noqa: E402
from signals import annotate_steps  # noqa: E402

SERVICE_MENU = tuple(SERVICES)


def require(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=1)
def environments():
    from .environment import load_envs

    return {env.key: env for env in load_envs()}


@lru_cache(maxsize=64)
def _record(seed_id):
    # No path interpolation until the split and ID have been checked.
    require(seed_id in environments(), "Not an eligible training incident")
    return json.loads(
        (COLD / "trajectories_v9_final" / (seed_id + ".json")).read_bytes()
    )


@lru_cache(maxsize=64)
def _truth(seed_id):
    require(seed_id in environments(), "Not an eligible training incident")
    raw = json.loads((COLD / "ground_truth" / (seed_id + ".json")).read_bytes())
    return map_ground_truth(raw)


def _observations(env, calls):
    """Reconstruct only this student's path. Recompute signal tags in the new order."""
    prefix, steps, refs = (), [], []
    for call in calls:
        action = call["action"]
        require(action in env.tools(prefix), "Action outside the current menu")
        require(
            call == env.source(prefix, action), "Source or visible observation changed"
        )
        prefix += (action,)
        if action == "details":
            # Opening the alert description is not a telemetry measurement.
            continue
        i = call["index"]
        archive = _record(env.key)["steps"]
        require(type(i) is int and 0 <= i < len(archive), "Invalid observation index")
        step = archive[i]
        require(
            step["hook_decision"] == "passthrough"
            and step["tool_name"] != "StructuredOutput",
            "No writes, denied calls or teacher answers",
        )
        require(
            all(step[f] == call[f] for f in ("tool_name", "tool_input", "observation")),
            "Observation is not from the specified recording",
        )
        visible = call["visible"]
        require(
            isinstance(visible, str)
            and visible.strip()
            and visible in step["observation"],
            "Evidence must be visible and verbatim",
        )
        steps.append(
            dict(
                tool_name=step["tool_name"],
                tool_input=step["tool_input"],
                hook_decision="passthrough",
                observation=visible,
            )
        )
        refs.append(
            dict(action=action, index=i, observation_sha256=call["observation_sha256"])
        )
    annotate_steps(steps)
    return [Step(**step) for step in steps], refs


def _diagnosis(alert, actions, steps):
    # Trusted wrapper creates evidence pointers. No model-supplied evidence,
    # confidence, ground truth, executed-action ledger or health claim is accepted.
    require(
        set(actions) <= {"service", "kind", "plan", "patch"},
        "Untrusted diagnosis fields",
    )
    service, kind, plan = actions["service"], actions["kind"], actions["plan"]
    require(
        service in SERVICE_MENU and kind in KINDS and plan in PLANS,
        "Invalid structured decision",
    )
    if actions.get("patch") is not None:
        require(
            plan in ("hybrid", "code_fix") and actions["patch"] in PATCHES,
            "Invalid patch action",
        )
    require(steps, "No recorded observation supports this diagnosis")
    low = plan == "escalate" or service == "unknown"
    return Diagnosis(
        summary=alert["summary"],
        kind=kind,
        suspect_service=service,
        remediation_type={"hybrid": "online_op", "escalate": "info_only"}.get(
            plan, plan
        ),
        remediation_detail=PLANS[plan],
        confidence=0.25 if low else 0.8,
        also_code_fix=plan == "hybrid",
        executed_actions=[],
        evidence=[step.observation.strip()[:120] for step in steps],
    ).model_dump(by_alias=True)


def score(seed_id, calls, diagnosis, route=None):
    """Score a complete training rollout. 'route' can check, never override the estimate."""
    env = environments().get(seed_id)
    require(env is not None, "Not an eligible training incident")
    require(len(calls) <= MAX_CALLS, "Too many tool calls")
    steps, refs = _observations(env, calls)
    return _grade(env.alert, steps, refs, diagnosis, route, _truth(seed_id))


def _grade(alert, steps, refs, diagnosis, route, truth):
    """Shared scoring only. Recorded and local sensor provenance are checked separately."""
    diag = _diagnosis(alert, diagnosis, steps)
    inferred = infer_route_optimistic(diag)
    require(
        route is None or route == inferred, "Route does not match the simulated ledger"
    )
    traj = Trajectory(
        alert=alert,
        steps=steps,
        final_diagnosis=diag,
        ground_truth=truth,
        route=inferred,
        post_action_health=None,
    )
    raw = compute_trajectory_reward(traj)
    # The upstream outcome function compares 'kind' but the original annotations
    # use an allowed set. Keep the unmodified score, then apply this one correction.
    kinds = truth.get("expect_kind_any_of")
    if kinds and "kind" not in truth:
        target = diag["kind"] if diag["kind"] in kinds else kinds[0]
        traj.ground_truth = dict(truth, kind=target)
    scored = compute_trajectory_reward(traj)
    require(not has_fabricated_evidence(traj), "Invalid citation")
    return dict(
        **scored,
        upstream_total_reward=raw["total_reward"],
        kind_adjustment=scored["total_reward"] - raw["total_reward"],
        step_rewards=compute_step_rewards(traj),
        credit_rewards=compute_credit_assignment_rewards(traj),
        signals=[s.signal_types_covered for s in steps],
        refs=refs,
        route=inferred,
        route_basis="offline_optimistic",
        diagnosis=diag,
    )


def _same(x, y):
    """JSON comparison, allowing rounding of sums over Python sets."""
    if isinstance(x, dict):
        return (
            isinstance(y, dict)
            and x.keys() == y.keys()
            and all(_same(x[k], y[k]) for k in x)
        )
    if isinstance(x, list):
        return (
            isinstance(y, list)
            and len(x) == len(y)
            and all(_same(a, b) for a, b in zip(x, y))
        )
    if isinstance(x, float):
        return type(y) in (float, int) and math.isclose(x, y, abs_tol=1e-10, rel_tol=0)
    return type(x) is type(y) and x == y


def _replay(row, env, scorer):
    """Reconstruct valid menus and evidence from the sampled actions, not the saved score."""
    require(
        env is not None and row["id"] == env.key, "Not an eligible training incident"
    )
    steps = iter(row["steps"])

    def action(field, options):
        item = next(steps, None)
        require(item and item["field"] == field, "Wrong decision order")
        require(
            item["action"] in options and item["options"] == list(options),
            "Invalid menu",
        )
        require(
            math.isfinite(item["logp"]) and item["logp"] <= 0,
            "Invalid action probability",
        )
        require(
            item["tokens"] > 0 and len(bytes.fromhex(item["prompt_sha256"])) == 32,
            "Invalid prompt metadata",
        )
        return item["action"]

    calls, tools, finished = [], [], False
    for t in range(MAX_CALLS):
        menu = env.tools(tools)
        if not menu:
            break
        selected = action("tool", menu + (["finish"] if t >= 2 else []))
        if selected == "finish":
            finished = True
            break
        calls.append(env.source(tools, selected))
        tools.append(selected)
    require(
        tools == row["tools"] and row.get("finished", finished) is finished,
        "Tool history mismatch",
    )
    decisions = dict(
        service=action("service", SERVICE_MENU),
        kind=action("kind", KINDS),
        plan=action("plan", PLANS),
    )
    if decisions["plan"] in ("code_fix", "hybrid"):
        decisions["patch"] = action("patch", PATCHES)
    require(
        next(steps, None) is None and row["decisions"] == decisions,
        "Submission mismatch",
    )
    if "calls" in row:
        require(row["calls"] == calls, "Calls mismatch")
    result = scorer(env.key, calls, decisions)
    require(_same(result, row["reward"]), "Reward replay mismatch")
    terms = [
        *result["step_rewards"],
        *result["credit_rewards"],
        result["outcome_breakdown"]["total"],
        result["turn_count_penalty"],
        result["max_turns_truncation_penalty"],
        result["dual_source_coverage_penalty"],
    ]
    require(
        math.isclose(sum(terms), result["total_reward"], abs_tol=1e-10),
        "Reward decomposition mismatch",
    )
    return result


def check_advantages(group, scores):
    sd = statistics.stdev(scores)
    for r, value in zip(group, scores, strict=True):
        advantage = (
            (value - statistics.mean(scores)) / (sd + 1e-6) if sd > 1e-6 else 0.0
        )
        require(
            abs(advantage - r["advantage"]) < 2e-4,
            "Unexpected within-group advantage",
        )
    return int(sd > 1e-6)


def verify_totals(folder, rows, totals, varied):
    """If the training run finished, bind its aggregate metrics to the individual trajectories."""
    done = folder / "done.json"
    if not done.exists():
        return {}
    summary = json.loads(done.read_bytes())
    config = json.loads((folder / "config.json").read_bytes())
    require(
        config["group"] == 4 and config["training_ids"] == [r["id"] for r in rows[::4]],
        "Training order or grouping differs from config",
    )
    require(
        summary["rollouts"] == len(totals) == 4 * summary["groups"]
        and summary["varied"] == varied
        and summary["calls"] == sum(len(r["tools"]) for r in rows)
        and math.isclose(
            summary["mean_reward"],
            statistics.mean(t["total_reward"] for t in totals),
            rel_tol=0,
            abs_tol=1e-9,
        ),
        "Training summary mismatch",
    )
    return summary


def audit(path, partial=False):
    raw = Path(path).read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    require(records and len(records) % 4 == 0, "Incomplete rollout group")
    seen = set()
    totals = []
    varied, conflicts = 0, 0
    for i in range(0, len(records), 4):
        group = records[i : i + 4]
        key = group[0]["id"]
        require(
            key not in seen
            and all(
                r["id"] == key and r["batch"] == group[0]["batch"] and r["sample"] == k
                for k, r in enumerate(group)
            ),
            "GRPO grouping mismatch",
        )
        seen.add(key)
        results = [_replay(row, environments().get(key), score) for row in group]
        totals.extend(results)
        scores = [x["total_reward"] for x in results]
        outcome = [x["outcome_breakdown"]["total"] for x in results]
        # Even the most accurate terminal choice among reward maximizers can
        # be worse than a sibling's, since coverage credit is also optimized.
        best = max(o for r, o in zip(scores, outcome) if abs(r - max(scores)) < 1e-6)
        conflicts += int(max(outcome) - best > 1e-6)
        varied += check_advantages(group, scores)
    if not partial:
        require(seen == set(environments()), "Unexpected training coverage")
    summary = verify_totals(Path(path).parent, records, totals, varied)
    if summary:
        require(
            summary["tools"] == Counter(a for row in records for a in row["tools"])
            and summary["evidence"] == sum(len(t["refs"]) for t in totals),
            "Tool summary mismatch",
        )

    def average(fn):
        return round(statistics.mean(fn(row) for row in totals), 8)

    return dict(
        ok=True,
        partial=partial,
        sha256=sha256(raw).hexdigest(),
        groups=len(seen),
        rollouts=len(totals),
        varied_groups=varied,
        recorded_calls=sum(len(x["refs"]) for x in totals),
        detail_reads=sum("details" in x["tools"] for x in records),
        actions=Counter(action for row in records for action in row["tools"]),
        route_proxies=Counter(x["route"] for x in totals),
        dual_source_penalties=sum(
            x["dual_source_coverage_penalty"] < 0 for x in totals
        ),
        kind_accepted=sum(x["kind_adjustment"] > 0 for x in totals),
        groups_best_total_worse_outcome=conflicts,
        mean_raw=average(lambda x: x["upstream_total_reward"]),
        mean_total=average(lambda x: x["total_reward"]),
        mean_outcome=average(lambda x: x["outcome_breakdown"]["total"]),
        mean_credit=average(lambda x: sum(x["credit_rewards"])),
        mean_step=average(lambda x: sum(x["step_rewards"])),
        mean_dual_source_penalty=average(lambda x: x["dual_source_coverage_penalty"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    report = json.dumps(
        audit(args.samples, args.partial), ensure_ascii=False, indent=2, allow_nan=False
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as f:
            f.write(report + "\n")
    print(report)
