"""1.7B LoRA, next-response SFT on the original v9 function calls and diagnoses."""

import argparse
from pathlib import Path
import random
import time
import torch
from .data import RAW, PREFIXES, prepare, dump, sha, minibatches, supervised
from .model import Qwen, WEIGHT, seed, delta, SEED, update

BATCH = 12
LR = 3e-5


def nll_sum(model, block):
    data, lengths, pos, targets = supervised(block, model.tok.pad_token_id)
    x = torch.tensor(data, device="cuda")
    mask = (
        torch.arange(x.shape[1], device="cuda")[None, :]
        < torch.tensor(lengths, device="cuda")[:, None]
    )
    base = model.model.get_base_model()
    h = base.model(
        input_ids=x, attention_mask=mask.long(), use_cache=False
    ).last_hidden_state
    ctx = h.flatten(0, 1).index_select(0, torch.tensor(pos, device="cuda"))
    y = torch.tensor(targets, device="cuda")

    def ce(a, b):
        return torch.nn.functional.cross_entropy(
            base.lm_head(a).float(), b, reduction="sum"
        )

    # Only project actual response positions. Checkpoint the large-vocabulary projection.
    from torch.utils.checkpoint import checkpoint

    if not torch.is_grad_enabled():
        return sum(ce(a, b) for a, b in zip(ctx.split(256), y.split(256), strict=True))
    return sum(
        checkpoint(ce, a, b, use_reentrant=False)
        for a, b in zip(ctx.split(256), y.split(256), strict=True)
    )


def loss_step(model, block, total):
    score = nll_sum(model, block) / total
    if not torch.isfinite(score):
        raise ValueError("Non-finite loss")
    score.backward()
    return score.item()


def phase(model, data, folder, mode, initial, opt):
    folder.mkdir(parents=True, exist_ok=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    rng = random.Random(SEED)
    rows = list(data)
    rng.shuffle(rows)
    rows.sort(key=lambda x: len(x[0]) + len(x[1]))
    batches = [rows[i : i + BATCH] for i in range(0, len(rows), BATCH)]
    rng.shuffle(batches)
    dump(folder / "targets.json", [m for b in batches for _, _, m in b])
    logs = []
    for i, batch in enumerate(batches):
        n = sum(len(t) for _, t, _ in batch)
        loss = sum(loss_step(model, block, n) for block in minibatches(batch))
        norm = update(model, opt)
        log = dict(
            update=i,
            rows=len(batch),
            target_tokens=n,
            nll=loss,
            grad_before_clip=norm,
            seconds=round(time.monotonic() - start, 2),
            peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        )
        logs.append(log)
        if not i % 5:
            print(mode, log, flush=True)
    model.save(folder / "adapter")
    model.restore(folder / "adapter")
    dump(folder / "updates.json", logs)
    info = dict(
        mode=mode,
        records=len(rows),
        trajectories=len({r[2]["trajectory"] for r in rows}),
        tool_targets=sum(r[2]["type"] == "tool_call" for r in rows),
        supervised_tokens=sum(x["target_tokens"] for x in logs),
        updates=len(logs),
        max_tokens=max(len(p) + len(t) for p, t, _ in rows),
        contexts_over_budget=sum(r[2]["raw_context"] > 640 for r in rows),
        mean_nll=sum(x["nll"] * x["target_tokens"] for x in logs)
        / sum(x["target_tokens"] for x in logs),
        l2_from_base=delta(model.weights(), initial),
        seconds=round(time.monotonic() - start, 3),
        peak_gib=logs[-1]["peak_gib"],
        adapter_sha256=sha((folder / WEIGHT).read_bytes()),
    )
    dump(folder / "done.json", info)
    print(info)
    return info


def fit(out, smoke):
    seed()
    model = Qwen(micro=2)
    clean, extra = prepare(model.tok)
    out.mkdir(exist_ok=False, parents=True)
    dump(
        out / "config.json",
        dict(
            seed=SEED,
            batch=BATCH,
            lr=LR,
            epochs=1,
            smoke=smoke,
            source_sha256=sha(RAW.read_bytes()),
            prefix_sha256=sha(PREFIXES.read_bytes()),
            model="Qwen3-1.7B",
            lora_rank=8,
            lora_alpha=16,
            targets=["q_proj", "v_proj"],
            trainable=sum(p.numel() for p in model.params),
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            budget=640,
            removed=sorted({m["trajectory"] for _, _, m in extra}),
        ),
    )
    if smoke:
        # Include the longest responses and several short tool targets.
        clean = sorted(clean, key=lambda x: len(x[1]))[-12:] + clean[:12]
    before = model.weights()
    opt = torch.optim.AdamW(model.params, lr=LR, weight_decay=0)
    # Quarantined examples never enter the optimizer.
    phase(model, clean, out / "sft", "filtered", before, opt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    fit(args.output, args.smoke)
