"""Replay genuine v9 tool observations by semantic action, not free-form commands.

The student sees only the alert and selected observation slices. The original
call is retained for reward verification; never execute a recorded command.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import json
import re
from .data import LABEL_LEAK, read
from .paths import UPSTREAM, COLD, OVERLAP

ACTIONS = (
    "details",
    "runbook",
    "metrics",
    "traces",
    "logs",
    "status",
    "config",
    "code",
)
LIMIT = 240
RAG = "mcp__aiops_rag__search_past_incidents"
# These are recognition patterns for stored arguments, never execution permissions.
PATTERNS = (
    ("config", r"ofrep|/evaluate/flags|flagd.*\.json|demo\.flagd|:8016\b"),
    ("metrics", r":9090\b|prometheus|/api/v1/query|/metrics\b"),
    ("traces", r":16686\b|jaeger|/api/traces"),
    ("logs", r"(?:docker|kubectl)\s+logs\b|\.log\b"),
    (
        "status",
        r"docker\s+(?:ps|stats|inspect|port)\b|kubectl\s+(?:get|describe|top)\b",
    ),
    (
        "code",
        r"\bgit\s+|\.py\b|\.cs\b|workspace/|vendor/|(?:^|\s)(?:ls|rg|cat|grep|find)\s",
    ),
)
SENSITIVE = re.compile(
    r"ground_truth|trajectories_v9|prefix_subsamples|/data/clean/split|"
    r"final_diagnosis|PRIVATE KEY|password\s*[:=]|authorization\s*:|api[_-]?key\s*[:=]",
    re.I,
)
BLOCK = re.compile(
    r"(?:docker|kubectl)\s+(?:restart|update|delete|scale|kill|rm|stop|rollout)\b", re.I
)


def digest(value):
    raw = (
        value
        if isinstance(value, str)
        else json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
    )
    return sha256(raw.encode()).hexdigest()


def category(step):
    """Classify an observed step or an SFT tool-call target using its arguments only."""
    if step.get("hook_decision", "passthrough") != "passthrough":
        return None
    name, args = step.get("tool_name"), step.get("tool_input") or {}
    if name == RAG:
        return "runbook"
    if name in ("Read", "Glob", "Grep"):
        return "code"
    if name == "Bash":
        cmd = args.get("command", "")
        if not BLOCK.search(cmd):
            return next(
                (kind for kind, rule in PATTERNS if re.search(rule, cmd, re.I)), None
            )
    return None


@dataclass(frozen=True)
class Recorded:
    key: str
    alert: dict
    _bank: dict = field(repr=False)

    def tools(self, prefix=()):
        if len(set(prefix)) != len(prefix) or any(a not in self._bank for a in prefix):
            raise ValueError("History contains an unavailable or repeated action")
        return [a for a in ACTIONS if a in self._bank and a not in prefix]

    def source(self, prefix, action):
        if action not in self.tools(prefix):
            raise ValueError(f"Unavailable replay action: {action}")
        return deepcopy(self._bank[action])

    def step(self, prefix, action):
        return self.source(prefix, action)["visible"]


def record(key, idx, step, action, alert):
    if idx < 0:
        obs, name, args = alert["annotations"]["description"], "alert", {}
    else:
        obs, name, args = step["observation"], step["tool_name"], step["tool_input"]
    return dict(
        key=key,
        index=idx,
        action=action,
        tool_name=name,
        tool_input=args,
        observation=obs,
        visible=obs[:LIMIT],
        step_sha256=digest(step),
        input_sha256=digest(args),
        observation_sha256=digest(obs),
    )


def build(case, dropped):
    key, alert = case["alert_id"], case["alert"]
    if case["meta"]["source"] != "real" or case["meta"]["degraded"]:
        raise ValueError("Expected genuine undegraded observations")
    view = {k: alert["annotations"][k] for k in ("summary", "description")}
    if LABEL_LEAK.search(str(view)) or SENSITIVE.search(str(view)):
        raise ValueError("Metadata or sensitive text in original alert")
    bank = {"details": record(key, -1, alert, "details", alert)}
    mutated = False
    for i, step in enumerate(case["steps"]):
        # No post-remediation measurement may be presented as a pre-action result.
        mutated |= step["hook_decision"] == "allow"
        action = category(step)
        obs = step["observation"]
        raw = str(step["tool_input"]) + "\n" + obs
        if mutated:
            dropped["mutation_or_later"] += 1
        elif action is None:
            dropped["excluded_or_unmapped"] += 1
        elif (
            not obs.strip()
            or LABEL_LEAK.search(raw)
            or SENSITIVE.search(raw)
            or (action == "runbook" and not obs.startswith("没有检索到相似的历史工单"))
        ):
            dropped["filtered_observation"] += 1
        elif action in bank:
            dropped["later_same_action"] += 1
        else:
            bank[action] = record(key, i, step, action, alert)
    if len(bank) <= 1:
        raise ValueError(f"No usable measurement for {key}")
    return Recorded(key, view, bank)


def collect():
    mask = read(OVERLAP)
    excluded = set(mask["sft"]["excluded"]) | set(mask["seeds"]["excluded"])
    train = {p.stem: p for p in (UPSTREAM / "data/clean/split/train").glob("*.json")}
    safe = set(train) - excluded
    if len(train) != 74 or len(safe) != 67 or mask["sft"]["retained"] != 59:
        raise ValueError("Unexpected split; regenerate and check the overlap manifest")
    # Only the original SFT file is opened here. No holdout/evaluation input is read.
    alerts = {}
    for p in read(COLD / "prefix_subsamples_v9.json"):
        k = p["alert_id"]
        if k not in excluded and p["alert"] != alerts.setdefault(k, p["alert"]):
            raise ValueError("Inconsistent alert within SFT prefixes")
    if len(alerts) != 59:
        raise ValueError("Inconsistent eligible v9 alerts")
    reports, envs, dropped = {}, [], Counter()
    for key, alert in sorted(alerts.items()):
        if key in safe and read(train[key]) != alert:
            raise ValueError("Inconsistent original training split payload")
        path = COLD / "trajectories_v9_final" / (key + ".json")
        case = read(path)
        if case["alert_id"] != key or case["alert"] != alert:
            raise ValueError("Trajectory does not match prefix dataset")
        env = build(case, dropped)
        envs.append(env)
        # The generated seed directory differs from v9 for two supplemental alerts.
        gen = UPSTREAM / "data/seeds/generated" / path.name
        gen_status = (
            "absent"
            if not gen.exists()
            else ("same" if read(gen) == alert else "different")
        )
        reports[key] = dict(
            split="train" if key in safe else "supplemental_v9",
            generated=gen_status,
            alert_sha256=digest(alert),
            trajectory_sha256=sha256(path.read_bytes()).hexdigest(),
            actions={a: env._bank[a]["index"] for a in env.tools()},
        )
    return envs, dict(
        split_count=len(train),
        split_eligible=len(safe),
        missing_recordings=sorted(safe - set(alerts)),
        overlap_sha256=sha256(OVERLAP.read_bytes()).hexdigest(),
        counts=Counter(row["split"] for row in reports.values()),
        action_counts=Counter(a for env in envs for a in env.tools()),
        dropped=dropped,
        episodes=reports,
    )


def load_envs():
    return collect()[0]
