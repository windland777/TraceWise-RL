"""Real local tests, no containers or model dependencies."""

import json
from pathlib import Path
import tempfile
import unittest

from training.paths import ARCHIVE, UPSTREAM
from training.policy import TOOLS
from .bench import Bench, _runner

AVAILABLE = (ARCHIVE / "lab_repair.py").is_file() and (
    UPSTREAM / "AIops-agent/scripts/fixtures/recommendation-master/test_stats.py"
).is_file()


@unittest.skipUnless(AVAILABLE, "需要本机验证器及指定版本的推荐服务测试代码")
class BenchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.files = _runner()._source()
        self.bench = Bench(self.root)

    def tearDown(self):
        self.assertEqual(_runner()._source(), self.files)

    def test_isolated_probe_and_receipts(self):
        receipt = json.loads((self.root / "bench.json").read_bytes())
        self.assertEqual(set(receipt["readings"]), set(self.bench.menu))
        self.assertLessEqual(self.bench.menu.keys(), TOOLS.keys())
        for source in self.bench.menu:
            reading = self.bench.inspect(source)
            self.assertEqual(reading, receipt["readings"][source])
            reading.clear()
            self.assertTrue(self.bench.inspect(source))
        self.assertEqual(sum(self.bench.inspect("status").values()), 11)
        self.assertTrue(all(self.bench.inspect("code").values()))
        self.assertEqual(self.bench.inspect("history")["data"]["growth"], 5000)
        self.assertEqual(
            self.bench.inspect("ranking")["data"]["ordered_scores"], [1, 5, 9]
        )
        self.assertEqual(self.bench.inspect("exclude")["data"]["violations"], 0)
        with self.assertRaises(ValueError):
            self.bench.inspect("expected")
        with self.assertRaises(ValueError):
            self.bench.verify("ranking.py")
        self.assertFalse((self.root / "repair").exists())

    def test_targeted_fix_real_regression_and_no_reuse(self):
        result = self.bench.verify("rank_desc")
        self.assertTrue(result["verified"], result)
        self.assertTrue(result["rolled_back"])
        self.assertEqual(result["changed_files"], ["ranking.py"])
        folder = self.root / "repair"
        regression = json.loads((folder / "report.json").read_bytes())
        target = result["tests"]["target"]
        self.assertIn(target, regression["baseline"]["failed_tests"])
        self.assertIn(target, regression["after"]["passed_tests"])
        self.assertEqual(result["tests"]["new_failures"], [])
        self.assertTrue((folder / "change.patch").is_file())
        with self.assertRaises(FileExistsError):
            self.bench.verify("lock_counter")

    def test_unreproduced_claim_never_generates_a_patch(self):
        result = self.bench.verify("exclude")
        self.assertEqual(result["reason"], "not_reproduced")
        self.assertFalse(result["verified"])
        self.assertFalse(result["changed_files"])
        self.assertIsNone(result["tests"]["after_failed"])
        self.assertFalse((self.root / "repair/change.patch").exists())
