# Paper figures

Scripts for the figures of the paper. Run each command from this folder.

| figure | command | needs the data set |
|---|---|---|
| recal_concept | `python concept_diagram_v2.py OUT.pdf` | no |
| diagram-structure | `python diagram_structure_v2.py OUT.pdf` | no |
| diagram-pipeline | `python diagram_pipeline_v2.py OUT.pdf` | no |
| diagram-geometry | `python diagram_geometry_v2.py OUT.pdf` | no |
| diagram-calibration_population_exchange | `python diagram_calpop_v3.py OUT.pdf` | no |
| diagram-debt | `python diagram_debt_v1.py OUT.pdf` | no |
| eval-hitrate | `python preview_a.py f1a` | yes |
| eval-system | `python preview_a.py f2` | yes |
| eval-robustness | `python preview_b.py rb` | yes |
| eval-scaling | `python preview_b.py f6` | yes |
| eval-ablation | `python preview_c.py f7a` | yes |
| eval-tk | `python preview_c.py f8b` | yes |

The diagrams need only numpy and matplotlib. Each also accepts a second
argument `OUT.png`.

The six eval figures read the evaluation results stored in `data/`
(`results_<figure>.json`, plus `laion_split.csv`). They need only numpy and
matplotlib. Output goes to `out/` and the plotted values are printed.

To read the results bucket instead, set `RECAL_SOURCE=bucket`,
`RECAL_BUCKET=<bucket name>` and AWS credentials (boto3 also needed); objects are
cached under `cache/obj` (override with `RECAL_CACHE`). `make_data.py <figure>`
rewrites `data/results_<figure>.json` from the bucket.

## Tables

| table | command | needs |
|---|---|---|
| ablation | `python preview_c.py f7a` (printed shares) | data set |
| recall target and K | `python preview_c.py tc` and `python preview_c.py f8b` | data set |
| LanceDB | `python preview_c.py ta` | data set (`results_eval-lance.json`, `lance_baselines_final.csv`) |
| workloads | `python guarantee_table_v2.py` | results bucket |

Tables are written to `tables/`.
