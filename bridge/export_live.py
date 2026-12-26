"""Project verified SDK events into the portable demo. The default is read-only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .score import score
from rewards import load, require

DEST = Path(__file__).resolve().parents[1] / "reports/live.json"


def extract(root):
    rows = score(root)
    require({r["scenario"] for r in rows} == {"s1", "s2", "s4"}, "旧快照需原来的三类实测")
    training = load()["training"]
    expected = {k: training[k]["adapter_sha256"] for k in ("sft", "grpo")}
    first_inputs = {}
    for row in rows:
        folder = root / row["scenario"] / row["stage"]
        raw = (folder / "report.json").read_bytes()
        report = json.loads(raw)
        require(
            report["model"]["adapters"] == dict(base=None, **expected), "检查点不符"
        )
        require(
            row["complete"] and row["cleanup"] and row["recovery_ok"],
            "未通过执行链审计",
        )
        events = (folder / "events.jsonl").read_bytes()
        generations = [
            e["policy"]
            for e in map(json.loads, events.splitlines())
            if e["role"] == "diagnose" and e["event"] == "generation"
        ]
        first = generations[0]["steps"][0]["prompt_sha256"]
        require(
            first_inputs.setdefault(row["scenario"], first) == first,
            "场景首轮输入不一致",
        )
        row.update(
            first_input_sha256=first,
            decisions=sum(len(g["steps"]) for g in generations),
            report_sha256=sha256(raw).hexdigest(),
            events_sha256=sha256(events).hexdigest(),
            sdk=report["sdk"],
            repair_denied=report["hooks"].get("repair", {}).get("deny", 0),
            repair_tools=[
                e["tool"]
                for e in map(json.loads, events.splitlines())
                if e["event"] == "tool" and e["role"] == "repair"
            ],
        )
        if row["scenario"] == "s4":
            o = report["oom"]
            row.update(
                peak=o["peak_mib"],
                limit=o["limit_mib"],
                oom=o["oom_events"],
                exit_code=o["exit_code"],
            )
            if report.get("fixed"):
                f = report["fixed"]
                check = report["check"]
                before = json.loads((folder / "pytest-before.json").read_bytes())
                after = json.loads((folder / "pytest-after.json").read_bytes())
                require(after["history"] == check["history"], "回归记录不符")
                if row["verified"]:
                    require(
                        before["target_exit"] == 1
                        and after["target_exit"] == 0
                        and not check["new_failures"]
                        and f["after"]["requests"] >= f["target_requests"]
                        and f["after"]["healthy"]
                        and f["oom_events"] == 0,
                        "回归或容器复查未通过",
                    )
                row["load"] = dict(
                    before_growth=before["history"]["growth"],
                    requests=f["after"]["requests"],
                    peak=f["peak_mib"],
                    oom=f["oom_events"],
                    history=check["history"],
                    existing_failures=len(check["after_failed"]),
                    new_failures=len(check["new_failures"]),
                )
        else:
            audit = json.loads((folder / "window.json").read_bytes())
            key, service = (
                ("http_status", "product-catalog")
                if row["scenario"] == "s1"
                else ("cpu_cores", "ad")
            )
            last = "product_status" if key == "http_status" else "ad_cores"
            row["measurement"] = [
                audit[phase][key][service] for phase in ("before", "during")
            ]
            row["measurement"].append(audit["recovery"][last])
    return dict(run=root.name, adapters=expected, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--write", action="store_true", help="替换离线演示里的实测快照")
    args = p.parse_args()
    data = extract(args.path.resolve())
    if args.write:
        DEST.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf8",
            newline="\n",
        )
    require(data == json.loads(DEST.read_bytes()), "实机归档与演示快照不符")
    print("已复核", data["run"], "共", len(data["rows"]), "单。")


if __name__ == "__main__":
    main()
