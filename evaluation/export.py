"""Local-only check against the frozen scorer and all 1.7B prediction files."""

import argparse
import hashlib
import json
import sys

from training.paths import ARCHIVE, UPSTREAM

from . import MODES, RECORDS, ROOT, STAGES, load_rows, summarize

ROUTES = {
    "feishu_low_confidence": "review",
    "feishu_online_op": "ops",
    "info_only": "inform",
    "online_op_and_code_fix_pr": "hybrid",
    "code_fix_pr": "repair",
    "skipped_duplicate": "duplicate",
}


def _audit():
    # The verifier reads the historical tools at their archived revisions.
    sys.path.insert(0, str(ARCHIVE))
    import verify_rl
    import train_alerts

    verify_rl.UPSTREAM = train_alerts.ROOT = UPSTREAM
    verify_rl.COLD = UPSTREAM / "data/cold_start"
    verify_rl.REPORTS = UPSTREAM / "artifacts/eval_reports"
    import lab_repair

    lab_repair.SOURCE = UPSTREAM / "AIops-agent/scripts/fixtures/recommendation-master"
    import granular_eval

    audit = granular_eval.calculate()
    saved = json.loads((ARCHIVE / "runs/granular-01/audit.json").read_text("utf8"))
    if audit != saved or audit["model"] != "Qwen3-1.7B":
        raise ValueError("原始评测与归档不同")
    return audit, ARCHIVE / "runs/orig-eval-01"


def project(audit, folder):
    rows = []
    for mode in MODES:
        inputs = {}
        for stage in STAGES:
            held = mode == "held"
            if not held:
                score = folder / mode / "scores" / f"{stage}.json"
                judgments = {
                    r["id"]: r["strict"]
                    for r in json.loads(score.read_text("utf8"))["rows"]
                }
            for i, r in enumerate(audit["rows"][mode][stage], 1):
                if held:
                    checks = {
                        k: r[k] for k in ("service_ok", "kind_ok", "route_ok", "action")
                    }
                else:
                    checks = {
                        k: v for k, v in judgments[r["id"]].items() if k != "all_ok"
                    }
                row = {
                    "mode": mode,
                    "stage": stage,
                    "scenario": f"h{i:02}" if held else r["scenario"],
                    "trial": 1 if held else r["trial"],
                    "model": r["model"],
                    "service": r.get("service"),
                    "kind": r.get("kind"),
                    "plan": r.get("plan"),
                    "route": ROUTES[r["route"]],
                    "checks": checks,
                    "action": r.get("action"),
                    "all_ok": r["joint" if held else "all_ok"],
                }
                if not held and r["model"]:
                    row.update(
                        input_id=inputs.setdefault(r["input_hash"], len(inputs) + 1),
                        tools=r["tools"],
                        valid=r["valid"],
                        prechecks=r["prechecks"],
                    )
                rows.append(row)
    for mode, stages in summarize(rows).items():
        for stage, group in stages.items():
            for name, metric in group.items():
                if audit["metrics"][mode][stage][name] != metric:
                    raise ValueError(f"{mode}/{stage}/{name} 汇总与逐单结果不符")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="重新生成脱敏快照和摘要")
    args = parser.parse_args()
    rows = project(*_audit())
    if args.write:
        text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
        RECORDS.write_text(text, "utf8", newline="\n")
        (ROOT / "decisions.sha256").write_text(
            hashlib.sha256(text.encode()).hexdigest() + "\n", "ascii"
        )
    if load_rows() != rows:
        raise ValueError("离线快照与本机实测不符")
    print(f"已核对 {len(rows)} 行，模型、权重、预测、原评分器与脱敏统计一致。")


if __name__ == "__main__":
    main()
