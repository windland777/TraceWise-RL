"""Read-only diagnostics inside one guarded OTel demo window. Windows + WSL only."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import secrets
import select
import subprocess
import sys
import time

MENU = {
    "metrics": "对比广告及商品服务的 CPU 核数和 Kafka 订单消费积压",
    "status": "对比正常和当前窗口广告及商品接口的 HTTP 状态码",
    "logs": "对比广告及商品服务两段各一秒的标准输出错误行数（最多 250 行）",
    "traces": "从 Jaeger 查询本次请求的服务端调用量、错误数、最大耗时（毫秒）",
    "config": "读取 flagd 的功能开关，比较正常和当前窗口的取值",
}
SERVICES = ("ad", "product-catalog")
CASES = ("s1", "s2", "s3")


def _start(case, first):
    env = os.environ.copy()
    if env.get("TW_RL_ARCHIVE"):
        env["WSLENV"] = ("TW_RL_ARCHIVE/p:" + env.get("WSLENV", "")).rstrip(":")
    return subprocess.Popen(
        [
            "wsl.exe",
            "-d",
            "Ubuntu-24.04",
            "-u",
            "root",
            "--exec",
            "python3",
            "-I",
            "-B",
            "bridge/otel.py",
            "--local-demo-only",
            case,
            first,
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
    )


class _Probe:
    def __init__(self, case):
        self.menu = MENU.copy()
        self.audit = dict(case=case, tools=[], recovery_ok=False, fault_confirmed=False)
        self.proc = None
        self.closed = False

    def inspect(self, source):
        if self.closed or source not in MENU or source in self.audit["tools"]:
            raise ValueError("Unknown, repeated or closed OTel tool")
        if self.proc is None:
            self.proc = _start(self.audit["case"], source)
        else:
            self.proc.stdin.write(source + "\n")
            self.proc.stdin.flush()
        packet = json.loads(self.proc.stdout.readline() or "{}")
        if packet.get("source") != source:
            self.audit.update(packet.get("audit", {}))
            raise RuntimeError(self.audit.get("error", "OTel window ended"))
        self.audit["tools"].append(source)
        return packet["observation"]

    def close(self):
        self.closed = True
        if self.proc is None:
            return
        # Closing stdin releases the worker when the model finishes early.
        output, _ = self.proc.communicate(timeout=105)
        for line in output.splitlines():
            self.audit.update(json.loads(line).get("audit", {}))
        if self.proc.returncode or not self.audit["recovery_ok"]:
            raise RuntimeError(self.audit.get("error", "OTel recovery unconfirmed"))
        if "error" in self.audit:
            raise RuntimeError(self.audit["error"])


@contextmanager
def window(case, folder):
    """Start only on inspect. An existing audit file can never be reused."""
    if case not in CASES:
        raise ValueError("Only s1, s2 and s3 are supported")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    probe = _Probe(case)
    with (folder / "window.json").open("x", encoding="utf8") as out:
        try:
            yield probe
        finally:
            try:
                probe.close()
            finally:
                json.dump(probe.audit, out, ensure_ascii=False, indent=2)
                out.write("\n")


# The WSL worker sees no SDK requests, incident text, output paths or model decisions.
def _snapshot(ids, sample):
    http, cpu = sample(ids)
    return dict(http_status=http, cpu_cores={k: cpu[k] for k in SERVICES})


def _confirmed(case, before, during):
    if case == "s1":
        return 500 <= during["http_status"]["product-catalog"] < 600
    if case == "s2":
        return during["cpu_cores"]["ad"] - before["cpu_cores"]["ad"] >= 1
    if case == "s3":
        # One ordinary in-flight order is permitted at baseline. A flag change
        # alone is never sufficient to confirm the induced backlog.
        return (
            0 <= before["orders_consumer_lag"] <= 1
            and during["orders_consumer_lag"] - before["orders_consumer_lag"] >= 10
        )
    raise ValueError("Unsupported scenario")


def _logs(ids, end, docker):
    result = {}
    for name in SERVICES:
        text = docker(
            "logs",
            "--since",
            (end - timedelta(seconds=1)).isoformat(),
            "--until",
            end.isoformat(),
            "--tail",
            "250",
            ids[name],
            timeout=1,
        )
        result[name] = sum(
            bool(re.search(r"\berror\b|\bexception\b", line, re.I))
            for line in text.splitlines()
        )
    return result


def _traffic(case, guard, live):
    """Only the controller generates traffic. Model choices cannot place orders."""
    traces = []

    def request(path, payload=None):
        tid = secrets.token_hex(16)
        status = guard.fetch(path, payload, trace=tid, timeout=2)[0]
        traces.append(tid)
        return status

    guard.require(request(guard.AD) == 200, "Warm-up failed")
    request(guard.CATALOG)
    if case == "s3":
        # Reuse the local load-generator's test order. No payloads are retained.
        live.checkout(request)
    return traces


def _jaeger(tids, guard, live, deadline):
    """Only aggregate spans matching this window. Never use a previous trace."""
    pending, found = set(tids), {}
    while pending and time.monotonic() < deadline:
        for tid in sorted(pending):
            if time.monotonic() >= deadline:
                break
            code, raw = guard.fetch("16686/jaeger/ui/api/traces/" + tid, timeout=1)
            if code == 404:
                continue  # Asynchronous exporter may still be flushing.
            guard.require(code == 200, "Jaeger unavailable")
            for trace in json.loads(raw)["data"] or []:
                guard.require(trace["traceID"] == tid, "Unexpected trace")
                spans = live.count_spans(trace)
                if spans:
                    found[tid] = spans
                    pending.discard(tid)
        if pending:
            time.sleep(0.2)
    stats = {}
    for spans in found.values():
        for name, error, ms in spans:
            row = stats.setdefault(name, dict(calls=0, errors=0, max_ms=0))
            row["calls"] += 1
            row["errors"] += int(error)
            row["max_ms"] = round(max(row["max_ms"], ms), 2)
    return dict(
        jaeger=dict(queries=len(tids), matched=len(found), services=stats or None)
    )


def _observe(source, before, baseline_end, ids, guard, live, tids, start):
    if source == "config":
        return {"flagd": {"before": before["flags"], "during": guard.read_flags()}}
    if source == "traces":
        # Bound polling independently of the guard, even if Jaeger is delayed.
        return _jaeger(tids, guard, live, min(start + 10, time.monotonic() + 4))
    if source == "logs":
        end = datetime.now(timezone.utc)
        return {
            "stdout_error_lines": {
                "before": _logs(ids, baseline_end, live.docker),
                "during": _logs(ids, end, live.docker),
            }
        }
    if source == "metrics":
        # Read lag again after tool selection, independently of the control probe.
        with ThreadPoolExecutor(max_workers=1) as pool:
            cpu_start = live.cpu(ids)
            t = time.monotonic()
            pending = pool.submit(live.lag, ids)
            time.sleep(1.2)
            cpu = live.cores(ids, cpu_start, time.monotonic() - t)
            lag = pending.result()
        return {
            "cpu_cores": {
                "before": before["cpu_cores"],
                "during": {k: cpu[k] for k in SERVICES},
            },
            "orders_consumer_lag": {
                "before": before["orders_consumer_lag"],
                "during": lag,
            },
        }
    if source == "status":
        return {
            "http_status": {
                "before": before["http_status"],
                "during": {
                    "ad": guard.fetch(guard.AD, timeout=1)[0],
                    "product-catalog": guard.fetch(guard.CATALOG, timeout=1)[0],
                },
            }
        }
    raise ValueError("Unknown source")


def _next(deadline):
    if select.select([sys.stdin], [], [], max(0, deadline - time.monotonic()))[0]:
        return sys.stdin.readline(32).strip()
    return ""


def _emit(packet):
    print(json.dumps(packet, allow_nan=False), flush=True)


def _collect(audit, source, guard, live, sample):
    case = audit["case"]
    ids = guard.preflight()
    original = guard.FLAGS.read_bytes()
    active = guard.changed(original, case)
    audit["initial"] = live.confirm_recovery(ids, original)
    before = audit["before"] = _snapshot(ids, sample)
    before["orders_consumer_lag"] = audit["initial"]["orders_consumer_lag"]
    before["flags"] = guard.read_flags()
    baseline_end = datetime.now(timezone.utc)
    guard.require(
        before["http_status"] == dict.fromkeys(SERVICES, 200)
        and before["cpu_cores"]["ad"] < 0.5,
        "Unhealthy OTel baseline",
    )
    guard.require(guard.FLAGS.read_bytes() == original, "Configuration changed")
    start = time.monotonic()
    try:
        with guard.fault(case):
            # GetAds starts the CPU worker. The control probe never enters the prompt.
            tids = audit["trace_ids"] = _traffic(case, guard, live)
            if case == "s3":
                with ThreadPoolExecutor(max_workers=1) as pool:
                    lag = pool.submit(live.lag, ids)
                    during = _snapshot(ids, sample)
                    during["orders_consumer_lag"] = lag.result()
            else:
                during = _snapshot(ids, sample)
            audit["during"] = during
            audit["fault_confirmed"] = _confirmed(case, before, during)
            guard.require(audit["fault_confirmed"], "Fault not observed")
            while source:
                guard.require(
                    source in MENU and source not in audit["tools"], "Invalid tool"
                )
                guard.require(time.monotonic() - start < 11, "Window expiring")
                value = _observe(
                    source, before, baseline_end, ids, guard, live, tids, start
                )
                elapsed = time.monotonic() - start
                guard.require(
                    elapsed < 15 and guard.FLAGS.read_bytes() == active,
                    "Changed or expired window",
                )
                audit["tools"].append(source)
                audit.setdefault("readings", {})[source] = dict(
                    seconds=round(elapsed, 3), observation=value
                )
                _emit(dict(source=source, observation=value))
                if len(audit["tools"]) == 4:
                    break
                source = _next(start + 11)
    finally:
        audit["guard_seconds"] = round(time.monotonic() - start, 3)
        audit["recovery"] = live.confirm_recovery(ids, original)
        audit["recovery_ok"] = audit["recovery"]["config_restored"] is True


def _main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--local-demo-only", required=True, action="store_true")
    parser.add_argument("case", choices=CASES)
    parser.add_argument("source", choices=MENU)
    args = parser.parse_args()
    archive = Path(__file__).resolve().parents[2] / "aiops-rca-agent"
    sys.path.insert(0, os.environ.get("TW_RL_ARCHIVE") or str(archive))
    import live
    import live_switch
    from live_feedback import sample

    audit = dict(case=args.case, tools=[], recovery_ok=False, fault_confirmed=False)
    try:
        _collect(audit, args.source, live_switch, live, sample)
    except Exception as exc:
        audit["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
    _emit(dict(audit=audit))


if __name__ == "__main__":
    _main()
