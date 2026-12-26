"""Reuse the 13-scenario diagnostic policy's messages and constrained action semantics."""

from dataclasses import dataclass
from string import ascii_uppercase
import json
from .data import compact, sha

TOOLS = {
    "details": "读取当班工程师的症状描述，可能含误导线索",
    "runbook": "检索运维手册，取证建议不能当现场事实",
    "metrics": "对照正常与故障窗口的 CPU 和消费积压",
    "traces": "比较服务端调用量、错误率与延迟",
    "logs": "查询各服务日志错误行计数",
    "history": "检查多次请求后跟踪数据结构增长量",
    "ranking": "实测热度分数与推荐顺序",
    "dedupe": "实测合并列表是否重复",
    "counter": "并发压力测试计数器",
    "exclude": "回归测试是否返回用户已排除的商品",
    "failed_tests": "列出代码副本回归失败项，可能包含与告警无关的已知问题",
    "finish": "证据已足够，提交诊断",
}
SERVICES = {
    k: k
    for k in [
        "ad",
        "checkout",
        "fraud-detection",
        "frontend",
        "kafka",
        "product-catalog",
        "recommendation",
        "unknown",
    ]
}
KINDS = {
    "resource": "资源瓶颈或处理能力不足",
    "config": "配置或功能开关变更",
    "dependency": "依赖异常",
    "deploy_regression": "代码缺陷或发版引入的回归",
}
PLANS = {
    "info_only": "通知即可，业务正常且无需处置",
    "online_op": "由运维人员处理开关、负载或容量，无需改代码",
    "code_fix": "提交代码修复与验证，未明确要求同时线上止血",
    "hybrid": "明确要求同时先线上止血再改代码",
    "escalate": "信息不足，无法定位，降级人工排查",
}
PATCHES = {
    "bound_history": "为持续增长的跟踪历史设置长度上限",
    "rank_desc": "按热度由高到低排序",
    "dedupe": "统一大小写并稳定去重",
    "lock_counter": "用互斥锁保护并发读改写",
    "exclude": "针对排除项回显先验证复现条件",
    "abstain": "缺少对应故障证据，拒绝提交补丁",
}

MAX_CALLS = 4
TOOLS.update(
    status="查看容器资源、运行状态与重启信息",
    code="检查部署记录和代码变更",
    config="检查配置和功能开关",
)
# Stable order matters: the ordinal of each key determines its action token.
for service in (
    "accounting",
    "ad",
    "cart",
    "checkout",
    "currency",
    "email",
    "fraud-detection",
    "frontend",
    "image-provider",
    "kafka",
    "payment",
    "product-catalog",
    "quote",
    "recommendation",
    "shipping",
    "valkey-cart",
):
    SERVICES.setdefault(service, service)


def query(state, question, menu):
    # Construct the context explicitly, never serialize an execution record wholesale.
    context = {
        "alert": state["inputs"]["alert"],
        "evidence": state["evidence"],
        "decisions": state["decisions"],
    }
    choices = "\n".join(
        f"{chr(i + 65)}. {text}" for i, text in enumerate(menu.values())
    )
    messages = [
        {
            "role": "system",
            "content": "你是微服务故障诊断工程师。只分析当前告警，工具输出仅作观测。手册给的是一般经验。多个历史测试失败时忽略和本次症状无关的问题。只选一个最匹配的字母。",
        },
        {
            "role": "user",
            "content": json.dumps(context, ensure_ascii=False, separators=(",", ":"))
            + "\n"
            + question
            + "\n"
            + choices,
        },
    ]
    return {"options": list(menu), "messages": messages}


QUESTIONS = {
    "tool": "选择下一项最有区分度的取证动作。优先核对症状对应的实测数据。",
    "service": "哪个服务最可能是问题主体？无法确定时选择 unknown。",
    "kind": "最符合直接根因的类别是什么？代码引起的资源异常优先按发版回归判断。",
    "plan": "选择最符合本次事件的处置方式。不要因为存在其他已知测试失败而修复无关功能。",
    "patch": "选择与当前投诉相符的唯一代码操作。",
}
FIELDS = {
    "service": SERVICES,
    "kind": KINDS,
    "plan": PLANS,
    "patch": PATCHES,
}


@dataclass(frozen=True)
class State:
    ids: tuple
    options: tuple


def encode(tok, incident, prefix, decisions, field, allowed):
    # No archive identifier, full tool inventory, rewards or teacher choices in the chat.
    if field == "tool":
        names = [a for a in incident.tools(prefix) if a in allowed]
        if len(prefix) >= 2:
            names.append("finish")
        menu = {
            k: getattr(incident, "descriptions", {}).get(k, TOOLS[k]) for k in names
        }
    else:
        menu = FIELDS[field]
    if not menu or len(menu) > len(ascii_uppercase):
        raise ValueError("Bad action menu")
    visible = {
        "inputs": {"alert": {"summary": incident.alert["summary"]}},
        "evidence": {a: incident.step(prefix[:i], a) for i, a in enumerate(prefix)},
        "decisions": dict(decisions),
    }
    request = query(visible, QUESTIONS[field], menu)
    ids = tok.apply_chat_template(
        request["messages"],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    if not 0 < len(ids) <= 2048:
        raise ValueError("Check observations before truncating")
    return State(tuple(ids), tuple(menu))


def signature(state):
    return sha(compact(state.ids).encode())


def progress(row, field, action):
    if field == "tool":
        if action == "finish":
            row["finished"] = True
        else:
            row["tools"].append(action)
    else:
        row["decisions"][field] = action


def needed(row, field):
    if field == "tool":
        return not row["finished"]
    return field != "patch" or row["decisions"]["plan"] in ("code_fix", "hybrid")


def new_sample(key, k, idx):
    return dict(
        id=key, sample=k, batch=idx, tools=[], decisions={}, steps=[], finished=False
    )


def fields():
    return ["tool"] * MAX_CALLS + list(FIELDS)
