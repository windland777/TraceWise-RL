"""Local on-policy GRPO over recorded v9 tools. Full paths are scored only after submission."""

from collections import Counter, defaultdict
import argparse
from pathlib import Path
import random
import time
from string import ascii_uppercase

import torch
from .paths import HOOKS
from .data import sha, read, compact, dump
from .model import Qwen, WEIGHT, seed, SEED, update, delta
from .policy import (
    fields,
    needed,
    new_sample,
    encode,
    progress,
    signature,
    SERVICES,
)
from .environment import load_envs
from .hooks import verified_tools

TEMP = 1.35
GROUP = 4
BETA = 0.02
UPDATES = 2
RL_LR = 8e-6
TASKS = 4


@torch.no_grad()
def reference(model, states, ref):
    # Restore by value on the same parameter objects, preserving optimizer slots.
    current = model.weights()
    model.restore(ref)
    try:
        return torch.cat(
            [
                model.logprobs(states[i : i + model.micro], TEMP)
                for i in range(0, len(states), model.micro)
            ]
        )
    finally:
        model.restore(current)


class Policy(Qwen):
    def __init__(self):
        super().__init__(micro=3)
        ids = [
            self.tok.encode(k, add_special_tokens=False)
            for k in ascii_uppercase[: len(SERVICES)]
        ]
        if any(len(t) != 1 for t in ids):
            raise ValueError("Non-atomic action symbol")
        self.head = (
            self.model.get_base_model()
            .lm_head.weight.detach()[[t[0] for t in ids]]
            .float()
        )

    def logprobs(self, states, temperature=1.0):
        width = max(len(s.ids) for s in states)
        x = torch.tensor(
            [s.ids + (self.tok.pad_token_id,) * (width - len(s.ids)) for s in states],
            device="cuda",
        )
        lens = torch.tensor([len(s.ids) for s in states], device="cuda")
        attn = torch.arange(width, device="cuda")[None, :] < lens[:, None]
        h = (
            self.model.get_base_model()
            .model(input_ids=x, attention_mask=attn.long(), use_cache=False)
            .last_hidden_state
        )
        last = h[torch.arange(len(states), device="cuda"), lens - 1].float()
        scores = torch.nn.functional.linear(last, self.head) / temperature
        size = torch.tensor([len(s.options) for s in states], device="cuda")
        legal = torch.arange(scores.shape[1], device="cuda")[None, :] < size[:, None]
        return scores.masked_fill(~legal, -1e9).log_softmax(-1)

    @torch.no_grad()
    def draw(self, batch):
        ordered = sorted(dict.fromkeys(batch), key=lambda s: len(s.ids))
        maps = {}
        for i in range(0, len(ordered), self.micro):
            block = ordered[i : i + self.micro]
            maps.update(zip(block, self.logprobs(block, TEMP).unbind(), strict=True))
        dist = torch.stack([maps[s] for s in batch])
        picks = torch.multinomial(dist.exp(), 1)
        return list(
            zip(
                picks.flatten().tolist(),
                dist.gather(1, picks).flatten().tolist(),
                strict=True,
            )
        )


def collect(policy, envs, allowed, batch):
    from .objective import advantages as group_advantages
    from .reward import score

    env_by_key = {env.key: env for env in envs}
    rows = [new_sample(env.key, k, batch) for env in envs for k in range(GROUP)]
    paths = [[] for _ in rows]
    for field in fields():
        states, active = [], []
        for j, r in enumerate(rows):
            prefix = tuple(r["tools"])
            env = env_by_key[r["id"]]
            if not needed(r, field):
                continue
            if field == "tool" and not (set(env.tools(prefix)) & allowed[env.key]):
                continue
            states.append(
                encode(policy.tok, env, prefix, r["decisions"], field, allowed[env.key])
            )
            active.append(j)
        if not states:
            continue
        for j, state, (ix, lp) in zip(active, states, policy.draw(states), strict=True):
            row = rows[j]
            name = state.options[ix]
            paths[j].append((state, ix, lp))
            row["steps"].append(
                dict(
                    field=field,
                    action=name,
                    options=list(state.options),
                    logp=lp,
                    prompt_sha256=signature(state),
                    tokens=len(state.ids),
                )
            )
            progress(row, field, name)
    # No labels, calls from unchosen tools or precomputed teacher choices in the actor.
    for r in rows:
        env = env_by_key[r["id"]]
        prefix = tuple(r["tools"])
        calls = [env.source(prefix[:i], k) for i, k in enumerate(prefix)]
        r["reward"] = score(env.key, calls, r["decisions"])
    rewards = [r["reward"]["total_reward"] for r in rows]
    advantages = group_advantages(
        [r["id"] for r in rows], [len(p) for p in paths], rewards
    )
    indexed = defaultdict(list)
    for r, path, advs in zip(rows, paths, advantages, strict=True):
        r["advantage"] = advs[0]
        for (s, k, lp), a in zip(path, advs, strict=True):
            indexed[s].append((k, lp, a))
    return rows, indexed


def optimize(policy, opt, groups, ref):
    from .objective import pg_loss

    # One response token per decision. Neither prompt, result text nor padding enters the objective.
    if not any(abs(a) > 1e-6 for items in groups.values() for _, _, a in items):
        return []
    states = sorted(groups, key=lambda s: len(s.ids))
    reference_lp = reference(policy, states, ref)
    count = sum(len(items) for items in groups.values())
    updates = []
    for _ in range(UPDATES):
        total = dict(pg=0.0, kl=0.0, clipfrac=0.0)
        for i in range(0, len(states), policy.micro):
            seq = states[i : i + policy.micro]
            items = [(j, k, lp, a) for j, s in enumerate(seq) for k, lp, a in groups[s]]
            pos, action, old, adv = (
                torch.tensor(v, device="cuda") for v in zip(*items, strict=True)
            )
            lp = policy.logprobs(seq, TEMP)
            response = lp[pos, action][:, None]
            pg, clip, _ = pg_loss(
                response, old[:, None], adv[:, None], torch.ones_like(response)
            )
            kl = (lp.exp() * (lp - reference_lp[i : i + len(seq)])).sum(-1)[pos].mean()
            frac = len(items) / count
            ((pg + BETA * kl) * frac).backward()
            for key, x in (("pg", pg), ("kl", kl), ("clipfrac", clip)):
                total[key] += float(x.detach()) * frac
        updates.append(dict(**total, grad_before_clip=update(policy, opt)))
    return updates


def restore_checked(model, folder):
    info = read(folder / "done.json")
    if info["adapter_sha256"] != sha((folder / WEIGHT).read_bytes()):
        raise ValueError("Adapter checksum mismatch")
    model.restore(folder / "adapter")
    return info["adapter_sha256"]


def train(root, smoke=False):
    seed()
    envs = load_envs()
    allowed = verified_tools(envs)
    if any(allowed[env.key] != set(env.tools()) for env in envs):
        raise ValueError("Reconcile denied tools before training")
    if read(root / "config.json")["smoke"]:
        raise ValueError("Supply the full filtered adapter")
    expected = {r["trajectory"] for r in read(root / "sft/targets.json")}
    if expected != {e.key for e in envs}:
        raise ValueError("Mismatched environment split")
    random.Random(SEED + 1).shuffle(envs)
    if smoke:
        envs = envs[:TASKS]
    model = Policy()
    parent = restore_checked(model, root / "sft")
    ref = model.weights()
    folder = root / ("pilot" if smoke else "rl")
    folder.mkdir(exist_ok=False)
    dump(
        folder / "config.json",
        dict(
            seed=SEED,
            group=GROUP,
            task_batch=TASKS,
            temperature=TEMP,
            kl=BETA,
            lr=RL_LR,
            inner=UPDATES,
            clip=0.2,
            source="filtered",
            sft_sha256=parent,
            training_ids=[e.key for e in envs],
            hooks_sha256=sha(HOOKS.read_bytes()),
        ),
    )
    opt = torch.optim.AdamW(model.params, lr=RL_LR, weight_decay=0)
    torch.cuda.reset_peak_memory_stats()
    seed()
    start = time.monotonic()
    actions = Counter()
    rewards = []
    varied = 0
    updates = []
    with (folder / "samples.jsonl").open("x", encoding="utf8") as out:
        for ix, i in enumerate(range(0, len(envs), TASKS)):
            rows, groups = collect(model, envs[i : i + TASKS], allowed, ix)
            varied += len({x["id"] for x in rows if abs(x["advantage"]) > 1e-6})
            for r in rows:
                actions.update(r["tools"])
                rewards.append(r["reward"]["total_reward"])
                print(compact(r), file=out)
            out.flush()
            new = optimize(model, opt, groups, ref)
            updates.extend(dict(batch=ix, **u) for u in new)
            print(
                "batch",
                ix,
                "varied",
                varied,
                "last",
                new[-1:] or "-",
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    model.save(folder / "adapter")
    fingerprint = sha((folder / WEIGHT).read_bytes())
    model.restore(folder / "adapter")
    stats = dict(
        groups=len(envs),
        varied=varied,
        rollouts=len(rewards),
        updates=len(updates),
        mean_reward=sum(rewards) / len(rewards),
        tools=actions,
        calls=sum(actions.values()),
        evidence=sum(actions.values()) - actions["details"],
        seconds=round(time.monotonic() - start, 3),
        l2_from_sft=delta(model.weights(), ref),
        peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        adapter_sha256=fingerprint,
    )
    dump(folder / "updates.json", updates)
    dump(folder / "done.json", stats)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    train(args.root, args.smoke)
