"""Stage 8: protect historical held-out identities before Model V2 dataset design.

Diagnostic only. Reads historical cached test index to identify FF++ source
identities and checks connected components of raw FF++ filename metadata.
Does not split, train, delete, or open any feature arrays.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

# Direct script execution adds scripts/ to sys.path, not the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_v2_identity_groups import DSU, ids_from_path


def audit_locked_protection(inventory_rows: list[dict], locked_rows: list[dict]) -> dict:
    ffpp = [r for r in inventory_rows if r.get("dataset") == "FFPP"]
    if not ffpp:
        raise ValueError("No FFPP video inventory available")
    if not locked_rows:
        raise ValueError("Historical locked test index is empty")
    dsu = DSU()
    file_ids = {}
    for row in ffpp:
        path = row["relative_path"]
        ids = ids_from_path(path, "FFPP", row["label"])
        if not ids:
            raise ValueError(f"Unrecognized FFPP filename: {path}")
        for identity in ids:
            dsu.find(identity)
        for identity in ids[1:]:
            dsu.join(ids[0], identity)
        file_ids[path] = ids
    protected = set()
    for row in locked_rows:
        if str(row.get("dataset", "")).lower() not in {"ffpp", "ff++", "faceforensics++"}:
            raise ValueError("Historical test contains non-FFPP row; investigate manually")
        stem = Path(row.get("video_name", "")).stem
        label = str(row.get("label", ""))
        if label not in {"0", "1"}:
            raise ValueError(f"Historical label missing or invalid: {stem}")
        ids = ids_from_path(stem + ".mp4", "FFPP", "Real" if label == "0" else "Fake")
        if not ids or any(identity not in dsu.parent for identity in ids):
            raise ValueError(f"Historical source identity not present in raw inventory: {stem}")
        protected.update(ids)
    roots = {dsu.find(identity) for identity in protected}
    groups = defaultdict(list)
    for path, ids in file_ids.items():
        groups[dsu.find(ids[0])].append(path)
    blocked = [p for root in roots for p in groups[root]]
    available = [p for root, paths in groups.items() if root not in roots for p in paths]
    return {
        "protocol": "stage8_historical_ffpp_test_identity_protection_v1",
        "historical_test_rows": len(locked_rows),
        "historical_identities_derived": len(protected),
        "protected_components": len(roots),
        "blocked_raw_ffpp_paths": len(blocked),
        "remaining_candidate_raw_ffpp_paths": len(available),
        "remaining_candidate_components": len(groups) - len(roots),
        "raw_ffpp_video_count": len(ffpp),
        "locked_test_cache_read_only": True,
        "new_splits_created": False,
        "training_started": False,
        "identity_protection_proven": False,
        "status": "MANUAL_METADATA_REVIEW_REQUIRED",
        "warning": "Filename-only protection; verify identities/source lineage and historical split metadata independently before training.",
    }


def main():
    parser = argparse.ArgumentParser(description="Safeguard historical FF++ locked test identities")
    parser.add_argument("--inventory", type=Path,
                        default=Path("outputs/reports/stage8_raw_inventory.csv"))
    parser.add_argument("--locked-index", type=Path,
                        default=Path("outputs/feature_cache/efficientnet_b2_v2/test/index.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/reports/stage8_historical_test_protection.json"))
    args = parser.parse_args()
    for source in (args.inventory, args.locked_index):
        if not source.is_file():
            raise FileNotFoundError(f"Required existing source is missing: {source}")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite report: {args.output}")
    with args.inventory.open(newline="", encoding="utf-8") as stream:
        inventory_rows = list(csv.DictReader(stream))
    with args.locked_index.open(newline="", encoding="utf-8") as stream:
        locked_rows = list(csv.DictReader(stream))
    report = audit_locked_protection(inventory_rows, locked_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
