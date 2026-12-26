"""只读复算 Qwen3-1.7B 的三阶段评测，或并排查看指定场景的取证行为。"""

import argparse
import json

from . import STAGES, load_rows, summarize

LABELS = {"plain": "完整告警", "masked": "遮蔽告警", "held": "留出正文"}


def show_stats(stats):
    for mode, label in LABELS.items():
        held = mode == "held"
        route = "route_ok" if held else "routed"
        end = "joint" if held else "all_ok"
        print(f"\n{label}  " + ("四字段联合命中" if held else "整单严格通过"))
        print(
            "阶段     服务    类别    路由    动作    总体      "
            + ("" if held else "平均取证")
        )
        for stage in STAGES:
            metrics = stats[mode][stage]
            fields = ("service_ok", "kind_ok", route, "action", end)
            cells = [f"{m['n']:2}/{m['d']}" for m in (metrics[k] for k in fields)]
            calls = "" if held else f"   {metrics['calls']['value']:.3f}"
            print(
                f"{stage.upper():6} "
                + "   ".join(cells)
                + f"  {metrics[end]['value']:3.0%}"
                + calls
            )
    print("\n每组 25 单含 1 单控制器去重。动作按模型原始选项计分，路由按系统结果计分。")
    print(
        "留出正文由模型直接预测四字段，不调用工具。三种条件分别报告，均为探索性复测。"
    )


def show_case(rows):
    for r in rows:
        print(
            f"{LABELS[r['mode']]} {r['stage'].upper()}  {r['scenario']} / {r['trial']}"
        )
        if r["model"]:
            if "tools" in r:
                print("  取证", " → ".join(r["tools"]))
            print("  决策", r["service"], r["kind"], r["plan"])
        else:
            print("  由控制器去重，未调用模型")
        failed = [k for k, v in r["checks"].items() if v is False]
        print(
            "  路由",
            r["route"],
            "  未通过项" if failed else "  通过",
            ", ".join(failed),
        )


def main():
    rows = load_rows()
    stats = summarize(rows)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="输出 JSON 汇总或指定场景的逐行结果"
    )
    parser.add_argument("--case", choices=sorted({r["scenario"] for r in rows}))
    args = parser.parse_args()
    if args.case:
        rows = [r for r in rows if r["scenario"] == args.case]
    if args.json:
        print(json.dumps(rows if args.case else stats, ensure_ascii=False, indent=2))
    elif args.case:
        show_case(rows)
    else:
        show_stats(stats)


if __name__ == "__main__":
    main()
