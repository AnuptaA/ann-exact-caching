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
| eval-split | `python preview_b.py f3` | yes (`data/split_seed0.json`) |

The diagrams need only numpy and matplotlib. Each also accepts a second
argument `OUT.png`.

The six eval figures read the evaluation results stored in `data/`
(`results_<figure>.json`, plus `laion_split.csv`). They need only numpy and
matplotlib. Output goes to `out/` and the plotted values are printed.

To read the results bucket instead, set `RECAL_SOURCE=bucket`,
`RECAL_BUCKET=<bucket name>` and AWS credentials (boto3 also needed); objects are
cached under `cache/obj` (override with `RECAL_CACHE`). `make_data.py <figure>`
rewrites `data/results_<figure>.json` from the bucket.

`data/split_seed0.json` holds every memory-split point (hit rate, latency, speedup) of seed 0 with its source run and
status (final, old, waiting, marker); `make_split.py` rewrites it from the bucket. Misses are charged DiskANN's own
time from the p01e base run, one pair of times per workload.

`figures/` holds the PDFs drawn from the current snapshots (the command of each figure
writes `out/<name>.pdf`). `figures_old/` holds the previous PDFs and the previous snapshots of the
figures that changed, before the state-counted runs replaced the older ones.
Files with the suffix `_9cc862b` are the versions before the last latency, throughput and split updates.
A missing data file stops the figure scripts and the snapshot builder with an error that names the file. The only points left out
on purpose are listed in `ABSENT_ON_PURPOSE` in `data_v2.py` (QVCache at MedRAG 0.03%, where no setting meets the target); eval-main draws a cross
for them.

## Tables

`python tables_tex.py {ablation,tk,lance,workloads,all}` prints the LaTeX rows of
tab:eval-ablation, tab:eval-tk, tab:lance and tab:workloads. Ablation and tk read the
`data/results_eval-*.json` snapshots; lance and workloads read `data/table_lance.json` and
`data/table_workloads.json`, which hold every cell with its source run.
Each ablation, tk and lance row is followed by a `% raw` line with the unrounded ratios (3 decimals).
Cells are rounded once, half up, from the unrounded value. `--round twice` rounds in two steps (ratios to 2 decimals, then 1; shares to 1, then 0), as the earlier published cells were.
`make_tables.py` rewrites those two files from the bucket
(`RECAL_SOURCE=bucket`, `RECAL_BUCKET`, AWS credentials).

`workloads --set` picks the run set: `final` (default, state-counted runs), `early_state`
or `older`.

The Repeats column is the share of scored requests (after the first 20,000) that exactly repeat an
earlier request, warm-up included. It is stored in `data/table_workloads.json`. To recompute it,
download each workload's `streams.npz` (key `trace`) from its prep folder, and for MedRAG
`requests_100k.json`, into `DIR/<cell>/` and run
`python tables_tex.py workloads --streams DIR` (see `repeats.py`).

| table | command | needs |
|---|---|---|
| ablation | `python tables_tex.py ablation` | snapshots |
| recall target and K | `python tables_tex.py tk` | snapshots |
| LanceDB | `python tables_tex.py lance` | snapshots |
| workloads | `python tables_tex.py workloads` | snapshots |
| guarantee table (all runs) | `python guarantee_table_v2.py` | results bucket |

`guarantee_table_v2.py` writes `tables/guarantee_table.md`.
