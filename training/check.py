"""Read-only checks for the main training set, with optional token-level replay."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .data import RAW, PREFIXES, lines, prepare, read, records, sha
from .environment import load_envs
from .hooks import verified_tools
from .paths import ARCHIVE, HOOKS, MODEL
from .policy import encode, fields, needed, new_sample, progress, signature


def verify_tokens(folder, envs, allowed):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    cfg = read(folder / "config.json")
    if cfg["source_sha256"] != sha(RAW.read_bytes()) or cfg["prefix_sha256"] != sha(
        PREFIXES.read_bytes()
    ):
        raise ValueError("SFT dataset changed")
    clean, _ = prepare(tokenizer)
    saved = sorted(read(folder / "sft/targets.json"), key=lambda m: m["index"])
    if [m for _, _, m in clean] != saved:
        raise ValueError("SFT alignment or tokenization changed")
    config = read(folder / "rl/config.json")
    if sha(HOOKS.read_bytes()) != config["hooks_sha256"]:
        raise ValueError("Authorization records changed")
    if set(config["training_ids"]) != set(envs):
        raise ValueError("GRPO coverage differs from filtered training set")
    samples = lines(folder / "rl/samples.jsonl")
    expected = [
        (key, j, i // config["task_batch"])
        for i, key in enumerate(config["training_ids"])
        for j in range(config["group"])
    ]
    if [(r["id"], r["sample"], r["batch"]) for r in samples] != expected:
        raise ValueError("Missing or shuffled group")
    count = 0
    for r in samples:
        key = r["id"]
        env = envs[key]
        row = new_sample(key, r["sample"], r["batch"])
        for field in fields():
            prefix = tuple(row["tools"])
            if not needed(row, field):
                continue
            if field == "tool" and not (set(env.tools(prefix)) & allowed[key]):
                continue
            state = encode(
                tokenizer, env, prefix, row["decisions"], field, allowed[key]
            )
            step = r["steps"][len(row["steps"])]
            if (
                step["prompt_sha256"] != signature(state)
                or step["tokens"] != len(state.ids)
                or step["field"] != field
                or step["action"] not in state.options
                or tuple(step["options"]) != state.options
            ):
                raise ValueError("Replayed decision diverges from stored prompt")
            progress(row, field, step["action"])
            row["steps"].append(step)
            count += 1
        if any(r[k] != row[k] for k in row):
            raise ValueError("Replayed trajectory diverges from recorded one")
    return dict(verified_targets=len(saved), verified_decisions=count)


def check(folder=None):
    prefixes, _, blocked = records()
    selected = [p for p in prefixes if p["alert_id"] not in blocked]
    counts = Counter(p["target_type"] for p in selected)
    envs = {e.key: e for e in load_envs()}
    allowed = verified_tools(envs.values())
    if set(envs) != {p["alert_id"] for p in selected} or len(selected) != 613:
        raise ValueError("Different SFT and GRPO training split")
    if any(allowed[k] != set(e.tools()) for k, e in envs.items()):
        raise ValueError("Some recorded calls failed hook checks")
    summary = dict(
        eligible=len(envs),
        excluded=len(blocked),
        targets=counts,
        checked_calls=sum(len(m - {"details"}) for m in allowed.values()),
    )
    if folder is not None:
        summary.update(verify_tokens(folder, envs, allowed))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens",
        action="store_true",
        help="Verify SFT and GRPO histories with the local tokenizer",
    )
    parser.add_argument("--run", type=Path, default=ARCHIVE / "runs/orig-train-02")
    args = parser.parse_args()
    print(json.dumps(check(args.run if args.tokens else None), indent=2))
