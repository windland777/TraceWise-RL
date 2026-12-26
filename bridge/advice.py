"""Paired GRPO terminal decisions on fixed evidence. No SDK or memory writes."""

import argparse
from contextlib import closing, contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from training.data import compact, read, sha
from training.paths import ARCHIVE
from training.policy import TOOLS
from .score import EXPECTED

CASES = ("s1", "s2", "s3")
SOURCES = ("traces", "metrics", "logs")
GROUPS = ("off", "skill", "memory")


def captures():
    """Use all nine distinct stored snapshots, not the first case repeated."""
    from .sdk_session import dual_agent as agent

    root = agent.REPLAY
    frozen = read(ARCHIVE / "runs/orig-eval-01/inputs.json")["plain"]
    rows = []
    for key, case in agent.lab_routes.manifest(root).items():
        if case["scenario"] not in CASES:
            continue
        rel = f"blind/{key}.json"
        blob = (root / rel).read_bytes()
        if sha(blob) != frozen[rel]:
            raise ValueError("Replay capture changed")
        data = json.loads(blob)
        observed = {k: agent.lab_policy.observe(data, k) for k in SOURCES}
        rows.append(
            dict(
                scenario=case["scenario"],
                trial=case["trial"],
                snapshot_sha256=frozen[rel],
                alert=data["alert"],
                observed=observed,
                evidence_sha256=sha(compact(observed).encode()),
            )
        )
    if (
        len(rows) != 9
        or {(r["scenario"], r["trial"]) for r in rows}
        != {(s, t) for s in CASES for t in (1, 2, 3)}
        or len({r["evidence_sha256"] for r in rows}) != 9
    ):
        raise ValueError("Expected three independent captures per case")
    return rows


@contextmanager
def frozen_bank(memory):
    """Guard even the library's implicit seed initialization. Never read the sink."""
    seed = "tw_bge_dev_" + memory.digest(memory.development())[:20]
    post, collection = memory._post, memory._collection

    def readonly(endpoint, **payload):
        if endpoint != "collections/list" and (
            endpoint not in {"collections/load", "entities/query", "entities/search"}
            or payload.get("collectionName") != seed
        ):
            raise PermissionError("Only the frozen development bank can be read")
        return post(endpoint, **payload)

    def load_seed(name):
        if name != memory.ARCHIVE:
            collection(name)

    with (
        patch.object(memory, "_post", readonly),
        patch.object(memory, "_collection", load_seed),
        memory.open_bank("eval") as bank,
    ):
        if bank is None or bank.mode != "eval" or bank.sources != [seed]:
            raise RuntimeError("需要既有且通过校验的 Milvus 开发集和 BGE 服务")
        yield bank


def add_skill(row, gate):
    hint, audit = gate.select(row["observed"], SOURCES)
    if audit["status"] not in ("eligible", "no_match") or (
        bool(hint) != (audit["status"] == "eligible")
    ):
        raise ValueError("Candidate skill unavailable or inconsistent")
    row.update(skill=hint, skill_audit=audit)


def add_memory(row, bank, fingerprint):
    # A fixed title-only query, not a policy-chosen search action.
    title = row["alert"]["summary"]
    alert = dict(alertname=title, labels={"severity": row["alert"]["severity"]})
    hits = bank.search(title, 1, fingerprint(alert))
    if len(hits) > 1 or any(
        h["collection"] != bank.seed or not h["id"].startswith("dev_") for h in hits
    ):
        raise ValueError("Unexpected retrieval source")
    row["memory_audit"] = dict(query=title, hits=hits)
    row["memory"] = (
        {k: hits[0][k] for k in ("summary", "remediation_detail")} if hits else None
    )


def request(row, group):
    if group not in GROUPS:
        raise ValueError("Unknown advice condition")
    title = row["alert"]["summary"]
    if group != "off" and row[group]:
        title += "\n历史参考，不作为本单证据\n" + compact(row[group])
    return dict(
        stage="grpo",
        summary=title,
        menu={s: TOOLS[s] for s in SOURCES},
        evidence=[[s, compact(row["observed"][s])] for s in SOURCES],
    )


def predict(row, student):
    results = []
    for group in GROUPS:
        packet = request(row, group)
        answer = student(packet)
        d = answer["decisions"]
        steps = answer["steps"]
        if (
            answer["source"] is not None
            or [s["field"] for s in steps] != list(d)
            or list(d)[:3] != ["service", "kind", "plan"]
            or any(not 0 < s["tokens"] <= 2048 for s in steps)
        ):
            raise ValueError("Expected only complete terminal decisions")
        injected = group != "off" and bool(row[group])
        if results and not injected:
            base_steps = results[0]["answer"]["steps"]
            if d != results[0]["answer"]["decisions"] or [
                s["prompt_sha256"] for s in steps
            ] != [s["prompt_sha256"] for s in base_steps]:
                raise ValueError("No-match input or decision differed from baseline")
        results.append(
            dict(
                scenario=row["scenario"],
                trial=row["trial"],
                evidence_sha256=row["evidence_sha256"],
                group=group,
                injected=injected,
                request_sha256=sha(compact(packet).encode()),
                changed=bool(results and d != results[0]["answer"]["decisions"]),
                answer=answer,
            )
        )
    return results


def score(predictions, specs):
    groups = {}
    for group in GROUPS:
        rows = [r for r in predictions if r["group"] == group]
        for r in rows:
            d, gold = r["answer"]["decisions"], specs[r["scenario"]]
            checks = dict(
                service_ok=d["service"] in gold["services"],
                kind_ok=d["kind"] in gold["kinds"],
                action_ok=d["plan"] == gold["action"],
            )
            r.update(checks, joint=all(checks.values()))
        counts = ("injected", "changed", "service_ok", "kind_ok", "action_ok", "joint")
        groups[group] = dict(
            n=len(rows),
            input_tokens=sum(r["answer"]["input_tokens"] for r in rows),
            max_prompt_tokens=max(
                s["tokens"] for r in rows for s in r["answer"]["steps"]
            ),
            **{k: sum(r[k] for r in rows) for k in counts},
        )
    return groups


def _save_rows(path, rows):
    with path.open("x", encoding="utf8") as f:
        for row in rows:
            print(compact(row), file=f)


def export(folder):
    """Verify all requests and scores without running either model again."""
    summary = read(folder / "summary.json")

    def records(name):
        return [json.loads(line) for line in (folder / name).read_bytes().splitlines()]

    inputs, results = records("inputs.jsonl"), records("decisions.jsonl")
    if (
        len(inputs) != 9
        or len(results) != 27
        or summary["adapter"]
        != read(Path(__file__).resolve().parents[1] / "reports/rollouts.json")[
            "training"
        ]["grpo"]["adapter_sha256"]
    ):
        raise ValueError("Wrong number of advice trials or checkpoint")
    compact_rows = []
    for i, (capture, record) in enumerate(zip(captures(), inputs, strict=True)):
        if any(capture[k] != record[k] for k in capture):
            raise ValueError("Changed evidence")
        baseline = results[3 * i]["answer"]["decisions"]
        for j, group in enumerate(GROUPS):
            r = results[3 * i + j]
            answer = r["answer"]
            if not (
                (r["scenario"], r["trial"], r["group"])
                == (capture["scenario"], capture["trial"], group)
                and r["request_sha256"] == sha(compact(request(record, group)).encode())
                and answer["adapter"] == summary["adapter"]
                and r["injected"] == (group != "off" and bool(record[group]))
                and r["changed"] == (answer["decisions"] != baseline)
                and r["evidence_sha256"] == capture["evidence_sha256"]
            ):
                raise ValueError("Unpaired terminal decision")
            compact_rows.append(
                dict(
                    **{k: v for k, v in r.items() if k != "answer"},
                    decisions=answer["decisions"],
                    input_tokens=answer["input_tokens"],
                )
            )
    if score(results, read(EXPECTED)) != summary["groups"] or results != records(
        "decisions.jsonl"
    ):
        raise ValueError("Advice scores changed")
    target = Path(__file__).resolve().parents[1] / "reports/advice.json"
    target.write_text(
        json.dumps(
            dict(run=folder.name, **summary, rows=compact_rows),
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf8",
    )
    print("已核对 9 组配对与 27 次终局推理", target)


def run(folder):
    from .sdk_session import Student
    import dual_memory
    from dual_skills import SkillGate

    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("请选择空目录")
    rows = captures()
    gate = SkillGate("candidate")
    for row in rows:
        add_skill(row, gate)
    ingest = dual_memory.load_controller()[1]
    with frozen_bank(dual_memory) as bank:
        for row in rows:
            add_memory(row, bank, ingest.alert_fingerprint)
    _save_rows(folder / "inputs.jsonl", rows)
    with closing(Student()) as student:
        model = student.start()
        predictions = [r for row in rows for r in predict(row, student)]
    # Join labels only after all 27 terminal samples are complete.
    summary = dict(
        scope="frozen_terminal_only",
        stage="grpo",
        model=model["model"],
        adapter=model["adapters"]["grpo"],
        evidence=list(SOURCES),
        skill_mode=gate.mode,
        skill_admission=gate.decision,
        skill_version=gate.version,
        memory_collection=bank.seed,
        memory_model=dual_memory.BGE,
        retrieval=dual_memory.RETRIEVAL,
        top_k=1,
        groups=score(predictions, read(EXPECTED)),
    )
    _save_rows(folder / "decisions.jsonl", predictions)
    with (folder / "summary.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--export", action="store_true", help="只读复核并写入脱敏结果")
    args = parser.parse_args()
    (export if args.export else run)(args.folder)
