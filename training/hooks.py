"""Preflight only. Call the original permission hook; no command runners or RPC."""

import asyncio
from hashlib import sha256
import sys

from .environment import digest, load_envs
from .data import read
from .paths import UPSTREAM, HOOKS, OVERLAP

FILES = (
    "verl_adapter/rollout_worker.py",
    "AIops-agent/agent/core/hooks.py",
    "AIops-agent/agent/core/remediation.py",
    "AIops-agent/agent/config.py",
)


def fingerprints():
    return {path: sha256((UPSTREAM / path).read_bytes()).hexdigest() for path in FILES}


async def preflight(envs):
    sys.path.insert(0, str(UPSTREAM))
    try:
        from verl_adapter.rollout_worker import SampledToolCall, route_through_real_hook
    finally:
        sys.path.pop(0)
    rows = {}
    blocked = []
    for env in envs:
        checks = rows[env.key] = {}
        for name in env.tools(()):
            event = env.source((), name)
            if name == "details":
                # Local read of the ticket body. No upstream command to authorize.
                decision = "ticket"
            else:
                call = SampledToolCall(
                    f"{env.key}.{event['index']}",
                    event["tool_name"],
                    event["tool_input"],
                )
                verdict = await route_through_real_hook(call)
                decision = verdict["decision"]
                if decision != "passthrough":
                    blocked.append([env.key, name])
            checks[name] = {
                "index": event["index"],
                "decision": decision,
                "sha256": digest(event),
            }
    return dict(
        checked=sum(len(r) - 1 for r in rows.values()),
        blocked=blocked,
        episodes=rows,
        upstream=fingerprints(),
        overlap_sha256=sha256(OVERLAP.read_bytes()).hexdigest(),
    )


def verified_tools(envs, path=HOOKS):
    """Fail closed if any stored command, observation or guard source changed."""
    data = read(path)
    if (
        data["upstream"] != fingerprints()
        or data["overlap_sha256"] != sha256(OVERLAP.read_bytes()).hexdigest()
    ):
        raise ValueError("Recheck upstream hook and split")
    allowed = {}
    for env in envs:
        records = data["episodes"][env.key]
        if set(records) != set(env.tools(())):
            raise ValueError("Tool menu changed")
        allowed[env.key] = set()
        for action, item in records.items():
            event = env.source((), action)
            if digest(event) != item["sha256"] or item["index"] != event["index"]:
                raise ValueError("Changed recorded observation")
            if item["decision"] == ("ticket" if action == "details" else "passthrough"):
                allowed[env.key].add(action)
    return allowed


if __name__ == "__main__":
    envs = load_envs()
    fresh = asyncio.run(preflight(envs))
    if fresh != read(HOOKS) or fresh["blocked"]:
        raise ValueError("Fresh hook results disagree with stored authorizations")
    print("Hook preflight", fresh["checked"], "denied", len(fresh["blocked"]))
