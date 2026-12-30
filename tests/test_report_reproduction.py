"""Keep reference measurements independent of local training and runtime logs."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_report


class ReportReproductionTest(unittest.TestCase):
    def test_logs_written_after_report_do_not_change_reference_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            audit = repo / "audit"
            audit.mkdir()
            for name in (*build_report.AUDIT_JSON_SOURCES.values(), "m10d_train_log.jsonl"):
                shutil.copyfile(ROOT / "audit" / name, audit / name)
            before = build_report.build_context(ROOT / "activations", repo)
            logs = repo / "logs"
            logs.mkdir()
            for name, data in [
                ("run_all_summary.json", {"total_seconds": 9999}),
                ("m10d_train_done.json", {"total_seconds": 0, "epochs": 160}),
                ("m10d_train_log.jsonl", {"epoch": 1, "train_acc": 0.1}),
            ]:
                (logs / name).write_text(json.dumps(data), encoding="utf8")
            after = build_report.build_context(ROOT / "activations", repo)
            for key in ("runall", "traindone", "train_last"):
                self.assertEqual(before[key], after[key])

    def test_wrong_evaluated_epoch_is_rejected(self):
        read_json = build_report.load_json

        def mismatched_checkpoint(path):
            data = read_json(path)
            if path.name == "noise_aug_results.json":
                data["aug_model"]["final_ckpt_epoch_index"] = 10
            return data

        with patch.object(build_report, "load_json", mismatched_checkpoint):
            with self.assertRaisesRegex(ValueError, "epoch 160"):
                build_report.generate(ROOT, write_tables=False)

    def test_outdated_seed_summary_is_rejected(self):
        read_json = build_report.load_json

        def stale_summary(path):
            data = read_json(path)
            if path.name == "matched_seed_summary.json":
                data["by_sigma"]["0.1"]["gain"]["sd"] += 0.1
            return data

        with patch.object(build_report, "load_json", stale_summary):
            with self.assertRaisesRegex(ValueError, "summary is stale"):
                build_report.generate(ROOT, write_tables=False)
