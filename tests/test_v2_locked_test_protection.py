"""Tests for historical held-out source identity safeguards."""
import unittest
import subprocess
import sys
from pathlib import Path

from scripts.audit_v2_locked_test_protection import audit_locked_protection


def row(path, label):
    return {"relative_path": f"ffpp_c23/{path}", "dataset": "FFPP", "label": label}


class TestLockedProtection(unittest.TestCase):
    def setUp(self):
        self.inventory = [
            row("original/030.mp4", "Real"),
            row("original/049.mp4", "Real"),
            row("FaceSwap/030_049.mp4", "Fake"),
            row("original/100.mp4", "Real"),
            row("original/101.mp4", "Real"),
            row("FaceSwap/100_101.mp4", "Fake"),
        ]

    def test_locked_real_blocks_derivative_component(self):
        report = audit_locked_protection(
            self.inventory, [{"dataset": "FFPP", "video_name": "030", "label": "0"}]
        )
        self.assertEqual(report["protected_components"], 1)
        self.assertEqual(report["blocked_raw_ffpp_paths"], 3)
        self.assertEqual(report["remaining_candidate_components"], 1)
        self.assertFalse(report["new_splits_created"])

    def test_locked_fake_blocks_both_originals(self):
        report = audit_locked_protection(
            self.inventory, [{"dataset": "FFPP", "video_name": "030_049", "label": "1"}]
        )
        self.assertEqual(report["historical_identities_derived"], 2)
        self.assertEqual(report["blocked_raw_ffpp_paths"], 3)

    def test_fail_closed_missing_locked_source(self):
        with self.assertRaisesRegex(ValueError, "not present"):
            audit_locked_protection(
                self.inventory, [{"dataset": "FFPP", "video_name": "999", "label": "0"}]
            )

    def test_direct_cli_entrypoint(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "audit_v2_locked_test_protection.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=script.parent,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--locked-index", result.stdout)

    def test_non_ffpp_locked_source_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-FFPP"):
            audit_locked_protection(
                self.inventory, [{"dataset": "CelebDF", "video_name": "id0_0000", "label": "0"}]
            )


if __name__ == "__main__":
    unittest.main()
