"""Stage 8 inventory tests on fake video files; no video decode or model download."""
import tempfile
import unittest
from pathlib import Path

from scripts.inventory_v2_raw_videos import create_inventory, write_report


class TestV2Inventory(unittest.TestCase):
    def test_sampled_duplicate_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            full = root / "celebdf_v2/Celeb-real"
            sample = root / "celebdf_v2_sampled/Celeb-real"
            full.mkdir(parents=True)
            sample.mkdir(parents=True)
            (full / "id0_0000.mp4").write_bytes(b"same")
            (sample / "id0_0000.mp4").write_bytes(b"same")
            rows, report = create_inventory(root, hash_matching=True)
            self.assertEqual(len(rows), 1)
            self.assertEqual(report["sampled_overlap"][0]["matching_relative_paths"], 1)
            self.assertEqual(report["sampled_overlap"][0]["same_content_sha256"], 1)

    def test_same_name_different_content(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            full = root / "celebdf_v2/Celeb-synthesis"
            sample = root / "celebdf_v2_sampled/Celeb-synthesis"
            full.mkdir(parents=True)
            sample.mkdir(parents=True)
            (full / "id0_id1_0001.mp4").write_bytes(b"AAAA")
            (sample / "id0_id1_0001.mp4").write_bytes(b"BBBB")
            rows, report = create_inventory(root, hash_matching=True)
            self.assertEqual(report["sampled_overlap"][1]["content_mismatches"], 1)
            self.assertEqual(report["sampled_overlap"][1]["same_content_sha256"], 0)

    def test_non_hash_mode_does_not_claim_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            full = root / "celebdf_v2/Celeb-real"
            sample = root / "celebdf_v2_sampled/Celeb-real"
            full.mkdir(parents=True)
            sample.mkdir(parents=True)
            (full / "a.mp4").write_bytes(b"x")
            (sample / "a.mp4").write_bytes(b"x")
            _, report = create_inventory(root)
            self.assertIsNone(report["sampled_overlap"][0]["same_content_sha256"])
            self.assertFalse(report["identity_leakage_checked"])

    def test_exclusive_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows, report = create_inventory(root)
            csv_path, json_path = root / "report.csv", root / "report.json"
            write_report(rows, report, csv_path, json_path)
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())
            with self.assertRaises(FileExistsError):
                write_report(rows, report, csv_path, json_path)


if __name__ == "__main__":
    unittest.main()
