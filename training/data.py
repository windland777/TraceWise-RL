"""Build local Qwen training prefixes. Keep the entire target, never the seed metadata."""

import hashlib
import re
import json
import unicodedata
from .paths import COLD, UPSTREAM, OVERLAP

LABEL_LEAK = re.compile(
    r"scenario_hint|seed_\d+|expect_route|suspect_service|remediation_type|"
    r"feishu_|auto_remediated|online_op|info_only|code_fix|expect_kind_any_of",
    re.I,
)


def fingerprint(text):
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = re.sub(r"[\W_]+", "", re.sub(r"\d+", "0", normalized))
    return {normalized[i : i + 3] for i in range(max(1, len(normalized) - 2))}


def similar(a, b):
    return len(a & b) / len(a | b) >= 0.8


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


RAW = COLD / "aiops_cold_start_sft_v9.jsonl"
PREFIXES = COLD / "prefix_subsamples_v9.json"
INSTRUCTION = (
    "你是微服务故障诊断工程师。仅依据当前告警和已获得的观测，"
    "选择下一项排查工具及参数，或提交包含服务、类别、证据和处置方式的结构化诊断。"
    "输出一个 JSON 对象，不编造工具返回或执行记录。"
)
BUDGET = 640


def minibatches(rows, limit=2400):
    block, width = [], 0
    for item in rows:
        length = len(item[0]) + len(item[1]) - 1
        if block and max(width, length) * (len(block) + 1) > limit:
            yield block
            block, width = [], 0
        block.append(item)
        width = max(length, width)
    if block:
        yield block


def supervised(rows, pad):
    lengths = [len(p) + len(t) - 1 for p, t, _ in rows]
    width = max(lengths)
    inputs, positions, targets = [], [], []
    for i, (p, t, _) in enumerate(rows):
        if not p or not t:
            raise ValueError("Empty sequence")
        inputs.append(p + t[:-1] + [pad] * (width - lengths[i]))
        positions.extend(range(i * width + len(p) - 1, i * width + lengths[i]))
        targets.extend(t)
    return inputs, lengths, positions, targets


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def records():
    raw, prefixes = lines(RAW), read(PREFIXES)
    held = list((UPSTREAM / "data/clean/split/held_out").glob("*.json"))
    if len(held) != 22:
        raise ValueError("Expected 22 held-out alerts")
    held_ids = {path.stem for path in held}
    features = [
        fingerprint(read(path)["annotations"]["description"].strip()) for path in held
    ]
    blocked = set()
    for p, row in zip(prefixes, raw, strict=True):
        key = p["alert_id"]
        turn = row["conversations"][-1]
        action = p["target_type"] == "tool_call"
        target = p["target"]
        expected = (
            dict(name=target["tool_name"], arguments=target["tool_input"])
            if action
            else target
        )
        if (
            turn["from"] != ("function_call" if action else "gpt")
            or json.loads(turn["value"]) != expected
        ):
            raise ValueError("Unaligned supervised target")
        text = p["alert"]["annotations"]["description"]
        if (
            key in held_ids
            or LABEL_LEAK.search(text)
            or any(similar(fingerprint(text), x) for x in features)
        ):
            blocked.add(key)
    ids = {p["alert_id"] for p in prefixes}
    if len(raw) != 667 or len(ids) != 63 or len(blocked) != 4:
        raise ValueError("Re-audit the upstream split")
    return prefixes, raw, blocked


def render(prefix):
    alert = prefix["alert"]
    clean = {
        k: alert[k]
        for k in ("alertname", "service", "labels", "annotations")
        if k in alert
    }
    from .environment import SENSITIVE, RAG

    history = []
    for s in prefix["prefix_steps"]:
        step = compact([s["tool_name"], s["tool_input"], s["observation"]])
        if (
            s["tool_name"] in (RAG, "StructuredOutput")
            or LABEL_LEAK.search(step)
            or SENSITIVE.search(step)
        ):
            step = compact([s["tool_name"], "[历史记录已遮蔽]"])
        history.append(step)
    return compact(clean), "\n".join(history)


def encode(tok, prefix, target):
    alert, history = render(prefix)

    def ids(text):
        return tok.encode(text, add_special_tokens=False)

    alert_ids, hist_ids = ids(alert), ids(history)
    # Compact replay: same inputs, pin the incident head and keep the most recent observation suffix.
    prompt = tok.apply_chat_template(
        [
            {"role": "system", "content": INSTRUCTION},
            {
                "role": "user",
                "content": "告警："
                + tok.decode(alert_ids[:300])
                + "\n工具、参数与返回（保留最近片段）：\n"
                + tok.decode(hist_ids[-(BUDGET - min(len(alert_ids), 300)) :]),
            },
        ],
        enable_thinking=False,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )
    reply = ids(target)
    if tok.decode(reply) != target or not reply or len(prompt) + len(reply) > 4096:
        raise ValueError("Refuse target truncation or corrupted target")
    return prompt, reply + [tok.eos_token_id], len(alert_ids) + len(hist_ids)


def check_prompts(tok, clean):
    from .environment import SENSITIVE

    manifest = read(OVERLAP)
    blocked = set(manifest["sft"]["excluded"]) | set(manifest["seeds"]["excluded"])
    if any(m["trajectory"] in blocked for _, _, m in clean):
        raise ValueError("Conflict with evaluation or seed exclusions")
    history = re.compile(
        r"scenario_hint|当时走向|auto_remediated|code_fix_pr|feishu_|info_only|根因摘要|检索到以下历史相似"
    )
    for prompt, _, m in clean:
        text = tok.decode(prompt)
        if any(rule.search(text) for rule in (LABEL_LEAK, SENSITIVE, history)):
            raise ValueError(f"Unexpected label or sensitive field in row {m['index']}")


def prepare(tok):
    prefixes, raw, blocked = records()
    clean, extra = [], []
    for i, (p, row) in enumerate(zip(prefixes, raw, strict=True)):
        prompt, reply, before = encode(tok, p, row["conversations"][-1]["value"])
        meta = dict(
            index=i,
            trajectory=p["alert_id"],
            type=p["target_type"],
            raw_context=before,
            prompt=len(prompt),
            target=len(reply),
            token_hash=sha(compact([prompt, reply]).encode()),
        )
        (extra if p["alert_id"] in blocked else clean).append((prompt, reply, meta))
    if (len(clean), len(extra)) != (613, 54):
        raise ValueError("Unexpected split")
    check_prompts(tok, clean)
    return clean, extra
