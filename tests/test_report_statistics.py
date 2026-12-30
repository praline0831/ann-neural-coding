"""Check that the paired interval and its interpretation use the same reference."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_report


class ProbeReportTest(unittest.TestCase):
    def test_paired_difference_sign_and_zero_endpoints(self):
        read_json = build_report.load_json
        for interval, label in [
            ([-0.02, -0.03, -0.01], "区间完全低于 0"),
            ([0.02, 0.01, 0.03], "区间完全高于 0"),
            ([-0.01, -0.02, 0], "区间包含 0"),
            ([0.01, 0, 0.02], "区间包含 0"),
        ]:
            def load_fixture(path):
                data = read_json(path)
                if path.name == "decoding_results.json":
                    row = data["by_layer"]["pool"]["per_sigma"]["0.1"]
                    row["diff_vs_net_ci95"]["lr_clean_fixed"] = interval
                    row["acc"]["lr_clean_fixed"] = row["acc"]["net_logits"] + interval[0]
                return data

            with self.subTest(interval=interval), patch.object(build_report, "load_json", load_fixture):
                docs, _ = build_report.generate(ROOT, write_tables=False)
                expected = build_report.format_value(interval, "ppci:2")
                self.assertIn(f"{expected} 个百分点**，{label}", docs["报告.md"])

    def test_execution_note_stays_out_of_academic_report(self):
        read_json = build_report.load_json

        def with_note(path):
            data = read_json(path)
            if path.name == "sdt_results.json":
                data["protocol"]["representative_recompute"] = "EXECUTION_NOTE_SENTINEL"
            return data

        with patch.object(build_report, "load_json", with_note):
            docs, _ = build_report.generate(ROOT, write_tables=False)
        self.assertNotIn("EXECUTION_NOTE_SENTINEL", docs["报告.md"])
