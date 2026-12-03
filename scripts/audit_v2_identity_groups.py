"""Stage 8 metadata-only identity risk audit; NO split generation or model training.

This parses filename conventions conservatively, groups videos connected by
possible shared identities, and emits a diagnostic report. It does not prove
that metadata IDs represent every human depicted in the videos.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

FFPP_REAL = re.compile(r"^([0-9]{3})$")
FFPP_FAKE = re.compile(r"^([0-9]{3})_([0-9]{3})$")
CELEB_REAL = re.compile(r"^(id[0-9]+)_[0-9]+$")
CELEB_FAKE = re.compile(r"^(id[0-9]+)_(id[0-9]+)_[0-9]+$")


class DSU:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def join(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def ids_from_path(path: str, dataset: str, label: str) -> tuple[str, ...]:
    stem = Path(path).stem
    if dataset == "FFPP":
        pattern = FFPP_REAL if label == "Real" else FFPP_FAKE
        match = pattern.fullmatch(stem)
        return tuple(f"ffpp:{i}" for i in match.groups()) if match else ()
    if dataset == "CelebDF":
        pattern = CELEB_REAL if label == "Real" else CELEB_FAKE
        match = pattern.fullmatch(stem)
        return tuple(f"celeb:{i}" for i in match.groups()) if match else ()
    return ()


def audit(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No inventory rows provided")
    dsu = DSU()
    parsed = []
    unresolved = []
    count_by_ds = Counter()
    for row in rows:
        path, dataset, label = row["relative_path"], row["dataset"], row["label"]
        count_by_ds[dataset] += 1
        identities = ids_from_path(path, dataset, label)
        if not identities:
            unresolved.append({
                "relative_path": path,
                "issue": "unrecognized_filename_identity_pattern",
            })
            continue
        for identity in identities:
            dsu.find(identity)
        for identity in identities[1:]:
            dsu.join(identities[0], identity)
        parsed.append((path, dataset, label, identities))
    clusters = defaultdict(list)
    for path, dataset, label, identities in parsed:
        root = dsu.find(identities[0])
        clusters[root].append((path, dataset, label))
    sizes = sorted((len(v) for v in clusters.values()), reverse=True)
    # Explain connected-component concentration without exporting file names.
    components = []
    for items in clusters.values():
        by_dataset = Counter(dataset for _, dataset, _ in items)
        by_label = Counter(label for _, _, label in items)
        components.append({
            "videos": len(items),
            "dataset_counts": dict(sorted(by_dataset.items())),
            "label_counts": dict(sorted(by_label.items())),
        })
    components.sort(key=lambda entry: (
        -entry["videos"],
        tuple(sorted(entry["dataset_counts"].items())),
        tuple(sorted(entry["label_counts"].items())),
    ))
    top = components[:10]
    by_dataset_component_sizes = {}
    for dataset in sorted(count_by_ds):
        ds_sizes = sorted(
            (sum(item_dataset == dataset for _, item_dataset, _ in items)
             for items in clusters.values()),
            reverse=True,
        )
        by_dataset_component_sizes[dataset] = [n for n in ds_sizes if n][:10]
    result = {
        "protocol": "stage8_filename_identity_risk_audit_v1",
        "total_primary_files": len(rows),
        "parsed_files": len(parsed),
        "unresolved_files": len(unresolved),
        "dataset_file_counts": dict(count_by_ds),
        "candidate_connected_components": len(clusters),
        "largest_component_videos": sizes[0] if sizes else 0,
        "top_component_sizes": sizes[:10],
        "top_component_breakdown": top,
        "top_component_sizes_by_dataset": by_dataset_component_sizes,
        "top_three_component_fraction": sum(sizes[:3]) / len(rows),
        "unresolved_examples": unresolved[:20],
        "splits_created": False,
        "identity_disjointness_proven": False,
        "status": "REVIEW_REQUIRED",
        "important_caveats": [
            "Connected components reflect filename-derived source/actor IDs only.",
            "Video names may not identify every face or celebrity appearing on screen.",
            "Some fake derivatives may create one very large component; do not split it across train/validation/test.",
            "Unresolved names must not silently receive unique singleton identities.",
            "No new train/test split can be called leakage-safe until provenance is independently confirmed.",
            "Previous FF++ held-out test identities must be protected before any Model V2 training.",
        ],
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Read-only identity risk audit for Stage 8")
    parser.add_argument("--inventory", type=Path,
                        default=Path("outputs/reports/stage8_raw_inventory.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/reports/stage8_identity_risk.json"))
    args = parser.parse_args()
    if not args.inventory.is_file():
        raise FileNotFoundError(args.inventory)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite audit: {args.output}")
    with args.inventory.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"relative_path", "dataset", "label"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Input CSV must contain {sorted(required)}")
    result = audit(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
