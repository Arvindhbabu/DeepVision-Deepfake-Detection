# Stage 8 — Filename identity risk inspection

The Stage 8 SHA256 run on the owner's Windows laptop confirmed that **all
590 Celeb-real plus 1,500 Celeb-synthesis files** under
`celebdf_v2_sampled` are byte-identical to matching entries under the
full Celeb-DF directory. No mismatches were observed. The primary
inventory still contains **9,229 file paths**, not 9,229 proven
independent sources.

## Run the second audit

```powershell
git pull --ff-only
python -m unittest tests.test_v2_raw_inventory tests.test_v2_identity_groups
python scripts/audit_v2_identity_groups.py
```

The script reads only `outputs/reports/stage8_raw_inventory.csv` and
writes `outputs/reports/stage8_identity_risk.json`. It does not decode
videos, train a model, access the locked test, or generate splits.

It parses conservative FF++ stems (`030`, `030_049`) and Celeb-DF
stems (`id0_0000`, `id0_id16_0003`) to build connected components
of *possible* source/actor identities. It reports unresolved names and
largest component sizes. A very large component can make actor-disjoint
splitting extremely difficult: do not break it apart to meet ratios.

**These are risk indicators, not certified identity metadata.** Before
creating new train/validation/test splits, compare naming assumptions
to authoritative dataset metadata, check original/derived source
relationships, and exclude the original FF++ locked-test identities
from all Model V2 training. The previous 22-item test evaluation cannot
be repurposed for hyperparameter optimization. New external data must
have independent, predeclared validation and held-out partitions.

There is no V2 checkpoint or improved accuracy claim at this stage.
