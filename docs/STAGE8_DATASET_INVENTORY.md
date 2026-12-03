# Stage 8 — Raw video provenance inventory (Model V2 preparation)

The local folder listing supplied by the developer/owner indicates:

| Folder | Real | Fake |
| --- | ---: | ---: |
| FF++ c23 original/Deepfakes/FaceSwap | 1000 | 2000 |
| Celeb-DF v2 full | 590 | 5639 |
| Celeb-DF v2 sampled copy | 590 | 1500 |

The full primary folder inventory contains **9,229 file paths** (1,590 Real
and 7,639 Fake by directory label), **not 11,319 independent videos**.
All 2,090 sampled file names match names in the full Celeb-DF dataset;
whether they are **byte-identical** remains to be established by hashes.

## Run

```powershell
git fetch origin
git switch --track origin/stage8/dataset-inventory-20261203
python -m unittest tests.test_v2_raw_inventory
python scripts/inventory_v2_raw_videos.py --hash-matching
```

The optional `--hash-matching` reads every sampled/full matching pair
and calculates SHA256. On the user laptop this hashes roughly 3 GiB of
sampled content plus corresponding full files, and will cause disk IO.
It only hashes paired Celeb-DF entries, not the entire dataset.

Outputs (locally, exclusively created; no source video is modified):

- `outputs/reports/stage8_raw_inventory.csv`: relative paths, dataset,
  folder-derived label, sizes, status **metadata_only_unverified**
- `outputs/reports/stage8_raw_inventory.json`: counts, overlap with and
  without hash evidence, and validity limitations.

If a report already exists, use a different `--csv` and `--json` path.
The script makes **no train/validation/test split** and does not decode
or validate video frames.

## Required before Model V2 training

1. Confirm the byte-identical Celeb-DF duplicates and exclude them
   from extra counts and all independent splits.
2. Verify FF++ manipulation naming and its source identity pairs, and
   Celeb-DF source/target actor metadata. A filename-derived ID is not
   automatically evidence of complete identity isolation.
3. Preserve the original FF++ locked test **22 videos** and ensure their
   underlying source identities and derivatives are not leaked into the
   new model's training data.
4. Define a **new, independently frozen final test set** by video source
   and actor identity, before training and feature inspection.
5. Select a **moderate balanced training subset** first to bound CPU costs.
   Processing 9,229 videos through MTCNN and EfficientNet on an 8 GiB
   laptop is expensive. Start with a predeclared small development split,
   then scale based on elapsed processing and validation.
6. Use exactly the same face extraction pipeline for both Model V2
   training and future inference, with recorded package versions,
   decoder choices, and candidate face size.
7. Only after verified splits and preprocessing should Stage 8
   prepare feature caches and train a new checkpoint. No existing
   checkpoints or evaluation reports should be overwritten.

The two previously inspected genuine-video false positives must not be
used as threshold-selection examples. Folder labels and matching file
names alone do not establish accuracy, provenance or legal usage rights.
