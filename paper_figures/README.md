# Paper figures

Scripts that draw the figures of the paper. Run everything from this folder.

## Setup

- Python with numpy, matplotlib and boto3 (the repo's core environment works).
- The evaluation figures read result files from the results bucket (read-only).
  Set `RECAL_BUCKET` to the bucket name and provide AWS credentials the usual way
  (environment or profile). The scaling figure also lists keys in the bucket (cached in
  `scale_pick_listing.json`). Objects are cached under `cache/obj` (override with
  `RECAL_CACHE`).
- The diagram figures need only matplotlib and numpy.

## Diagrams

| figure | command |
|---|---|
| recal_concept | `python concept_diagram_v2.py OUT.pdf [OUT.png]` |
| diagram-structure | `python diagram_structure_v2.py OUT.pdf [OUT.png]` |
| diagram-pipeline | `python diagram_pipeline_v2.py OUT.pdf [OUT.png]` |
| diagram-geometry | `python diagram_geometry_v2.py OUT.pdf [OUT.png]` |
| diagram-calibration_population_exchange | `python diagram_calpop_v3.py OUT.pdf [OUT.png]` |

## Evaluation figures

Each command writes `out/<name>.pdf` and prints the plotted values.

| figure | command |
|---|---|
| eval-hitrate | `python preview_a.py f1a` |
| eval-system | `python preview_a.py f2` |
| eval-robustness | `python preview_b.py rb` |
| eval-scaling | `python preview_b.py f6` |
| eval-ablation | `python preview_c.py f7a` |
| eval-tk | `python preview_c.py f8b` |

Alternative variants that the scripts draw are not written to `out/`. Side tables are written to `tables/`.
`data/laion_split.csv` holds the LAION split-run values read by `preview_b.py`.
