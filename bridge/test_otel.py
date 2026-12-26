"""Pure protocol and guard tests. No WSL, containers, inference, or live faults."""

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import otel


def _stub_worker(case, first):
    # Exercise real pipe EOF, including an exception inside the SDK session.
    code = """
import sys, json
case, source = sys.argv[1:]
seen = []
while source:
    seen.append(source)
    print(json.dumps(dict(source=source, observation=dict(value=1))), flush=True)
    source = sys.stdin.readline().strip()
print(json.dumps(dict(audit=dict(case=case, tools=seen, recovery_ok=True,
                                 fault_confirmed=True))))
"""
    return subprocess.Popen(
        [sys.executable, "-B", "-I", "-c", code, case, first],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
    )


class WindowTests(unittest.TestCase):
    def test_scope_and_lazy_start(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(otel, "_start") as start,
        ):
            with self.assertRaises(ValueError), otel.window("s4", folder):
                pass
            with otel.window("s1", folder) as probe:
                self.assertEqual(
                    list(probe.menu), ["metrics", "status", "logs", "traces", "config"]
                )
                with self.assertRaises(ValueError):
                    probe.inspect("other")
            start.assert_not_called()
            with self.assertRaises(FileExistsError), otel.window("s1", folder):
                pass

    def test_pipe_closed_and_receipt_saved_on_sdk_error(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(otel, "_start", _stub_worker),
        ):
            with self.assertRaisesRegex(RuntimeError, "SDK timeout"):
                with otel.window("s2", folder) as probe:
                    for key in ("status", "metrics"):
                        self.assertEqual(probe.inspect(key), {"value": 1})
                    with self.assertRaises(ValueError):
                        probe.inspect("status")
                    raise RuntimeError("SDK timeout")
            audit = json.loads((Path(folder) / "window.json").read_bytes())
            self.assertEqual(audit["tools"], ["status", "metrics"])
            self.assertTrue(audit["recovery_ok"])
            self.assertTrue(audit["fault_confirmed"])


class SensorTests(unittest.TestCase):
    def setUp(self):
        self.guard, self.live = Mock(), Mock()
        self.audit = dict(case="s1", tools=[], recovery_ok=False)
        self.live.confirm_recovery.return_value = dict(
            config_restored=True, orders_consumer_lag=0
        )
        self.live.lag.return_value = 0
        self.guard.read_flags.return_value = dict(setting=False)
        self.guard.preflight.return_value = dict(zip(otel.SERVICES, ("A", "B")))
        self.guard.fetch.return_value = (200, b"")
        self.guard.FLAGS.read_bytes.return_value = b"off"
        self.guard.changed.return_value = b"on"
        self.guard.require.side_effect = self.assertTrue
        self.guard.fault = self.fake_fault
        self.normal = (
            dict.fromkeys(otel.SERVICES, 200),
            dict.fromkeys(otel.SERVICES, 0.1),
        )
        self.failed = ({"ad": 200, "product-catalog": 500}, self.normal[1])

    @contextmanager
    def fake_fault(self, case):
        self.guard.FLAGS.read_bytes.return_value = b"on"
        try:
            yield
        finally:
            self.guard.FLAGS.read_bytes.return_value = b"off"

    def test_log_tool_cannot_see_audit_or_raw_text(self):
        sample = Mock(side_effect=[self.normal, self.failed])
        self.live.docker.return_value = "ERROR private\nprivate\nException private"
        with (
            patch.object(otel, "_next", return_value=""),
            patch.object(otel, "_emit") as emit,
        ):
            otel._collect(self.audit, "logs", self.guard, self.live, sample)
        self.assertEqual(self.audit["tools"], ["logs"])
        self.assertTrue(self.audit["fault_confirmed"])
        self.assertEqual(self.live.docker.call_count, 4)
        self.live.cpu.assert_not_called()
        packet = emit.call_args.args[0]
        counts = dict.fromkeys(otel.SERVICES, 2)
        self.assertEqual(
            packet["observation"],
            {"stdout_error_lines": dict(before=counts, during=counts)},
        )
        self.assertNotIn("private", str(self.audit))
        self.assertNotIn("500", str(packet))

    def test_probe_failure_still_waits_for_verified_recovery(self):
        self.audit["case"] = "s2"
        during = (self.normal[0], {"ad": 2.0, "product-catalog": 0.1})
        sample = Mock(side_effect=[self.normal, during])
        self.live.cpu.side_effect = OSError("cgroup read failed")
        with self.assertRaises(OSError):
            otel._collect(self.audit, "metrics", self.guard, self.live, sample)
        self.assertEqual(self.live.confirm_recovery.call_count, 2)
        self.assertEqual(self.guard.FLAGS.read_bytes(), b"off")
        self.assertTrue(self.audit["recovery_ok"])
        self.assertTrue(self.audit["fault_confirmed"])

    def test_tools_read_after_selection_and_stop_at_four(self):
        self.guard.fetch.side_effect = [(200, b"")] * 3 + [(503, b"")]
        self.guard.read_flags.side_effect = [dict(setting=False), dict(setting=True)]
        self.live.cores.return_value = {"ad": 0.2, "product-catalog": 0.3, "other": 1}
        self.live.docker.return_value = ""
        sample = Mock(side_effect=[self.normal, self.failed])
        with (
            patch.object(otel.time, "sleep"),
            patch.object(otel, "_next", side_effect=["metrics", "logs", "config"]),
            patch.object(otel, "_emit") as emit,
        ):
            otel._collect(self.audit, "status", self.guard, self.live, sample)
        self.assertEqual(self.audit["tools"], ["status", "metrics", "logs", "config"])
        self.assertEqual(emit.call_count, 4)
        first, second, _, flags = [
            call.args[0]["observation"] for call in emit.call_args_list
        ]
        self.assertEqual(
            flags, dict(flagd=dict(before=dict(setting=False), during=dict(setting=True)))
        )
        self.live.checkout.assert_not_called()
        self.assertEqual(first["http_status"]["during"]["product-catalog"], 503)
        self.assertNotIn("cpu_cores", first)
        self.assertEqual(
            second["cpu_cores"]["during"], {"ad": 0.2, "product-catalog": 0.3}
        )
        self.assertNotIn("http_status", second)
        self.assertEqual(self.audit["readings"]["metrics"]["observation"], second)

    def test_kafka_requires_confirmed_lag_and_separate_observation(self):
        self.audit["case"] = "s3"
        self.live.lag.side_effect = [101, 97]
        self.live.cores.return_value = self.normal[1]
        with (
            patch.object(otel.time, "sleep"),
            patch.object(otel, "_next", return_value=""),
            patch.object(otel, "_emit") as emit,
        ):
            otel._collect(
                self.audit, "metrics", self.guard, self.live, lambda ids: self.normal
            )
        self.live.checkout.assert_called_once()
        self.assertEqual(self.audit["during"]["orders_consumer_lag"], 101)
        self.assertEqual(
            emit.call_args.args[0]["observation"]["orders_consumer_lag"],
            dict(before=0, during=97),
        )
        self.assertTrue(self.audit["recovery_ok"])

    def test_kafka_background_order_does_not_constitute_backlog(self):
        self.audit["case"] = "s3"
        self.live.lag.return_value = 1
        with self.assertRaisesRegex(AssertionError, "Fault not observed"):
            otel._collect(
                self.audit, "config", self.guard, self.live, lambda ids: self.normal
            )
        self.assertTrue(self.audit["recovery_ok"])
        self.assertFalse(self.audit["fault_confirmed"])

    def test_jaeger_retries_pending_ids_and_aggregates_only_matching_spans(self):
        payload = json.dumps({"data": [{"traceID": "ABC", "private": "secret"}]})
        self.guard.fetch.side_effect = [(404, b""), (200, payload)]
        self.live.count_spans.return_value = [
            ("ad", False, 1.5),
            ("ad", True, 3.317),
        ]
        with patch.object(otel.time, "sleep"):
            value = otel._jaeger(
                ["ABC"], self.guard, self.live, otel.time.monotonic() + 2
            )
        self.assertEqual(
            value["jaeger"],
            dict(
                queries=1,
                matched=1,
                services={"ad": dict(calls=2, errors=1, max_ms=3.32)},
            ),
        )
        self.assertNotIn("secret", str(value))
        self.guard.fetch.side_effect = [(200, payload)]
        with self.assertRaisesRegex(AssertionError, "Unexpected trace"):
            otel._jaeger(["XYZ"], self.guard, self.live, otel.time.monotonic() + 2)

    def test_jaeger_no_evidence_distinct_from_no_errors(self):
        result = otel._jaeger(["ABC"], self.guard, self.live, 0)
        self.assertEqual(
            result["jaeger"], dict(queries=1, matched=0, services=None)
        )
        self.guard.fetch.assert_not_called()

    def test_missing_fault_disallows_evidence(self):
        with self.assertRaisesRegex(AssertionError, "Fault not observed"):
            otel._collect(
                self.audit, "status", self.guard, self.live, lambda ids: self.normal
            )
        self.assertTrue(self.audit["recovery_ok"])
        self.assertFalse(self.audit["fault_confirmed"])
        self.assertFalse(self.audit["tools"])
