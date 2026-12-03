"""Identity grouping audit tests; synthetic metadata only."""
import unittest

from scripts.audit_v2_identity_groups import audit, ids_from_path


def row(path, dataset, label):
    return {"relative_path": path, "dataset": dataset, "label": label}


class TestV2IdentityAudit(unittest.TestCase):
    def test_ffpp_original_and_derived_ids(self):
        self.assertEqual(ids_from_path("ffpp_c23/original/030.mp4", "FFPP", "Real"), ("ffpp:030",))
        self.assertEqual(
            ids_from_path("ffpp_c23/FaceSwap/030_049.mp4", "FFPP", "Fake"),
            ("ffpp:030", "ffpp:049"),
        )

    def test_celeb_real_and_synthesis_ids(self):
        self.assertEqual(
            ids_from_path("celebdf_v2/Celeb-real/id0_0000.mp4", "CelebDF", "Real"),
            ("celeb:id0",),
        )
        self.assertEqual(
            ids_from_path("celebdf_v2/Celeb-synthesis/id0_id16_0003.mp4", "CelebDF", "Fake"),
            ("celeb:id0", "celeb:id16"),
        )

    def test_connected_components_protect_derivatives(self):
        rows = [
            row("ffpp_c23/original/030.mp4", "FFPP", "Real"),
            row("ffpp_c23/original/049.mp4", "FFPP", "Real"),
            row("ffpp_c23/Deepfakes/030_049.mp4", "FFPP", "Fake"),
            row("celebdf_v2/Celeb-real/id0_0000.mp4", "CelebDF", "Real"),
        ]
        report = audit(rows)
        self.assertEqual(report["candidate_connected_components"], 2)
        self.assertEqual(report["largest_component_videos"], 3)
        self.assertEqual(report["top_component_breakdown"][0]["label_counts"], {"Fake": 1, "Real": 2})
        self.assertEqual(report["top_component_breakdown"][0]["dataset_counts"], {"FFPP": 3})
        self.assertAlmostEqual(report["top_three_component_fraction"], 1.0)
        self.assertFalse(report["splits_created"])

    def test_unknown_names_flagged(self):
        report = audit([row("ffpp_c23/FaceSwap/weird_name.mp4", "FFPP", "Fake")])
        self.assertEqual(report["unresolved_files"], 1)
        self.assertEqual(report["parsed_files"], 0)
        self.assertFalse(report["identity_disjointness_proven"])

    def test_empty_audit_rejected(self):
        with self.assertRaisesRegex(ValueError, "No inventory"):
            audit([])


if __name__ == "__main__":
    unittest.main()
