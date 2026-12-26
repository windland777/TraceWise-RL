"""One fresh recommendation test suite per ticket, independent of scenario labels."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

from training.paths import ARCHIVE, UPSTREAM
from training.policy import PATCHES, TOOLS

PROBES = ("history", "ranking", "dedupe", "counter", "exclude", "failed_tests")
MENU = {
    **{key: TOOLS[key] for key in PROBES},
    "status": "查看本次隔离副本的测试通过数和失败数",
    "code": "读取推荐服务的历史记录、排序、去重和计数实现片段",
}


def _runner():
    # The SDK has its own module named lab_repair. Never replace that import.
    spec = spec_from_file_location("isolated_repair", ARCHIVE / "lab_repair.py")
    repair = module_from_spec(spec)
    spec.loader.exec_module(repair)
    repair.SOURCE = UPSTREAM / "AIops-agent/scripts/fixtures/recommendation-master"
    if set(repair.ACTIONS) != set(PATCHES):
        raise ValueError("Patch vocabulary disagrees with the fixture runner")
    return repair


def _readings(files, probe):
    # Expose all four implementations to every ticket, never the expected target.
    fragments = {
        "recommendation_server.py": ("_seen_product_ids",),
        "ranking.py": ("ordered =",),
        "dedupe.py": ("key =", "if key.", "seen.add("),
        "stats.py": ("current =", "_category_hits["),
    }
    code = {
        name: [
            s.strip() for s in files[name].splitlines() if s.strip().startswith(keys)
        ]
        for name, keys in fragments.items()
    }
    return {
        **{key: {"data": probe[key]} for key in PROBES},
        "status": {
            "passed": len(probe["passed_tests"]),
            "failed": len(probe["failed_tests"]),
        },
        "code": code,
    }


class Bench:
    """No service endpoint, code path or edit text can be supplied by the policy."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.menu = MENU.copy()
        self._repair = _runner()
        with self._repair._worktree() as (tree, files):
            probe = self._repair._check(tree)
        self.readings = _readings(files, probe)
        evidence = dict(
            source_digest=self._repair.SOURCE_DIGEST,
            probe=probe,
            readings=self.readings,
        )
        with (self.folder / "bench.json").open("x", encoding="utf8") as stream:
            json.dump(evidence, stream, ensure_ascii=False, indent=2)

    def inspect(self, source):
        if source not in MENU:
            raise ValueError("Unavailable fixture observation")
        return deepcopy(self.readings[source])

    def verify(self, patch):
        if not isinstance(patch, str) or patch not in PATCHES:
            raise ValueError("Unknown repair operation")
        # apply() tests a fresh copy before and after, restores it, then discards it.
        # Its verdict covers the selected operation, not relevance to the incident.
        result = self._repair.apply(patch, self.folder / "repair")
        tests = {
            "target": result["target_test"],
            "before_failed": result["baseline_failed"],
            "after_failed": result["after_failed"],
            "new_failures": result["new_failures"],
        }
        return dict(result, tests=tests)
