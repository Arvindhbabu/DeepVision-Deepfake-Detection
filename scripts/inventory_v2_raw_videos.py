"""Stage 8: read-only source video inventory and sampled-folder duplicate audit.

This intentionally DOES NOT create train/validation/test splits, infer
actor-disjoint partitions, or modify raw data. File hashes are optional.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
FOLDERS = (
    ("ffpp_c23/original", "FFPP", "Real"),
    ("ffpp_c23/Deepfakes", "FFPP", "Fake"),
    ("ffpp_c23/FaceSwap", "FFPP", "Fake"),
    ("celebdf_v2/Celeb-real", "CelebDF", "Real"),
    ("celebdf_v2/Celeb-synthesis", "CelebDF", "Fake"),
)
SAMPLED_FOLDERS = (
    ("celebdf_v2_sampled/Celeb-real", "celebdf_v2/Celeb-real"),
    ("celebdf_v2_sampled/Celeb-synthesis", "celebdf_v2/Celeb-synthesis"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        (p for p in folder.rglob("*")
         if p.is_file() and p.suffix.lower() in EXTENSIONS),
        key=lambda p: p.as_posix().casefold(),
    )


def create_inventory(root: Path, hash_matching: bool = False) -> tuple[list[dict], dict]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    rows = []
    folders = []
    for folder, dataset, label in FOLDERS:
        paths = videos(root / folder)
        folders.append({"folder": folder, "count": len(paths),
                        "bytes": sum(p.stat().st_size for p in paths)})
        for path in paths:
            rows.append({
                "relative_path": path.relative_to(root).as_posix(),
                "dataset": dataset,
                "label": label,
                "bytes": path.stat().st_size,
                "status": "metadata_only_unverified",
            })
    dup_report = []
    for sample, full in SAMPLED_FOLDERS:
        sample_root, full_root = root / sample, root / full
        matching = 0
        identical = 0
        mismatched = 0
        bytes_different = 0
        sample_paths = videos(sample_root)
        for path in sample_paths:
            relative = path.relative_to(sample_root)
            counterpart = full_root / relative
            if not counterpart.is_file():
                continue
            matching += 1
            if counterpart.stat().st_size != path.stat().st_size:
                bytes_different += 1
                mismatched += 1
            elif hash_matching:
                if sha256_file(path) == sha256_file(counterpart):
                    identical += 1
                else:
                    mismatched += 1
        dup_report.append({
            "sampled_folder": sample,
            "full_folder": full,
            "sampled_files": len(sample_paths),
            "matching_relative_paths": matching,
            "same_content_sha256": identical if hash_matching else None,
            "content_mismatches": mismatched if hash_matching else None,
            "size_mismatches": bytes_different,
            "hashes_checked": hash_matching,
            "warning": "Matching filenames do not establish byte-identical content unless SHA256 checked.",
        })
    labels = Counter(row["label"] for row in rows)
    report = {
        "protocol": "stage8_read_only_inventory_v1",
        "primary_video_files": len(rows),
        "folder_counts": folders,
        "class_counts_from_directory_names_only": dict(labels),
        "sampled_overlap": dup_report,
        "raw_video_decoding_verified": False,
        "identity_leakage_checked": False,
        "train_val_test_splits_generated": False,
        "dataset_provenance_verified": False,
        "limitations": [
            "A source file may be corrupt even when it has a video extension.",
            "FFPP manipulated stems may link two actor identities; Celeb-DF source/target IDs require special handling.",
            "Do not make random file-level splits: original and manipulated derivatives or shared identities must remain grouped.",
            "The sampled Celeb-DF folder is excluded from the primary inventory to avoid double-counting.",
            "This inventory does not establish distinct source identities, valid labels, legal usage rights, or generalization.",
        ],
    }
    return rows, report


def write_report(rows: list[dict], report: dict, csv_path: Path, json_path: Path):
    for path in (csv_path, json_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing report: {path}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "relative_path", "dataset", "label", "bytes", "status"
        ])
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Read-only DeepVision Stage 8 dataset inventory")
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--hash-matching", action="store_true",
                        help="SHA256 verify matching Celeb-DF sampled/full file names (more disk IO)")
    parser.add_argument("--csv", type=Path,
                        default=Path("outputs/reports/stage8_raw_inventory.csv"))
    parser.add_argument("--json", type=Path,
                        default=Path("outputs/reports/stage8_raw_inventory.json"))
    args = parser.parse_args()
    for path in (args.csv, args.json):
        if path.exists():
            parser.error(f"Output already exists: {path}")
    rows, report = create_inventory(args.root, args.hash_matching)
    write_report(rows, report, args.csv, args.json)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
