# Calibrated approximate caching (ReCal): experiments

> **Final design.** The final evaluation uses `--preset final` (`simulations/approximate_hits/presets.py`): bytes memory
> accounting, native-precision pool, graph M 16, 30 shell balls, logistic model, `min_neff` 100, PQ shells (f 0.99), R = 100,
> K'max 50 and the miss-fetch rule. Rounds, publishing and the list of final rounds: `scripts/rounds/README.md` and
> `scripts/rounds/INDEX.md`. Text below that names v9 or `final_v9` describes the earlier handoff state and is kept as history.

This folder holds ReCal (the paper calls our cache ReCal; the code and older notes call it "ours" or `ogreedy`), its baselines,
and every experiment of the paper's evaluation.

Start here:

| File | Contents |
|---|---|
| `DESIGN.md` | the current design (v9): every parameter and default with the experiment behind it, the ablations, resolved and open design questions |
| `STATUS.md` | what has run, what is running and what is left; the result folders behind every paper figure; the backends |
| `docs/eval_plan.md` (repo root) | dated log of the evaluation, newest first, with every number |
| `docs/approximate_cache_hits_context.md` (repo root) | the full decision log since the start ("doc 9xx" refers to its sections) |

## What is measured

- **Recall of a hit.** A hit returns the cache's answer instead of the backend's. Its recall is the share of the backend's top-k
  (k = 10 unless stated) that the served answer contains. ReCal promises that the mean recall of its hits is at least T = 0.9 with
  confidence 1 - delta = 0.95, and it bounds the damage after changes (`DESIGN.md`). With an exact backend, this is recall against
  the true neighbors.
- **Baselines**, each from its authors' code and tuned per cell (best hit rate among settings with recall of hits >= T - 0.01):
  Aker (adaptive per-entry thresholds) and Proximity+ (its fixed global threshold, a compile option of Aker's code), through a C shim
  (`aker_real/`); QVCache (official code, patched for deterministic inserts, run in Docker: `qv_det_tune.py`, `qv_det_final.py`).
  Also shown at their papers' own settings in the hit-rate figure.
- **Workloads** (`workloads.py` is the registry): SPACEV-10M with Aker's Zipf 0.6 / 0.99 streams; TriviaQA over SPHERE-10M (Zipf
  0.6 / 0.99); LAION-Prompts (DiffusionDB prompts over LAION-10M, `rc-diffusiondb`); MedRAG-Zipf (PubMedQA rewordings over 23.9M
  PubMed abstracts, 100K queries, `medrag-ip-100k`). Cache sizes 0.3 / 1 / 3 / 10% of the database (MedRAG 0.01 to 0.3%).
- **Latency** is composed: every query's cache path is timed on pinned cores, and every miss is charged the backend's mean measured
  latency. **Throughput** replays the last 10000 queries of a stream in closed loop (16 clients) against the real backend.

## Setup

Virtual environments at the repository root (all gitignored):

| env | Python | contains | runs |
|---|---|---|---|
| `.venv` | 3.9 | numpy 2, torch, sentence-transformers, scikit-learn, matplotlib, pyflakes, PyMuPDF | data preparation, analysis scripts, linting |
| `.venv-ann` | 3.9 | faiss-cpu 1.8, diskannpy 0.7, numpy 1.25, matplotlib | DiskANN, real Aker, plots and `paper_figs.py` |
| `.venv-core` | 3.11 | the `.venv-ann` versions + hnswlib, pybind11 | `online_sim.py --cache-impl core` (every v9 run) and the C++ core |
| `.venv-pg` | | psycopg | pgvector scripts |
| `/dev/shm/venv-lance` | 3.11 | lancedb 0.42, pylance, pyarrow, boto3 | LanceDB scripts (on tmpfs so that it never reads the data disk during replays; recreate after a reboot with `python3.11 -m venv` + `pip install lancedb pylance pyarrow numpy boto3`) |

- C++ cache core: `sh simulations/approximate_hits/cachecore/build.sh` (builds `_cachecore` for `.venv-core`); tests:
  `.venv-core/bin/python -m pytest tests/test_cachecore.py`.
- Real Aker: build Boost and FAISS into `~/third_party/{boost-install,faiss-install}`, clone Aker to `~/third_party/aker`
  (commit 6bb326a) and a second copy to `~/third_party/aker_prox`, then `sh aker_real/build.sh` (Standard and Proximity builds).
  Jobs set `LD_LIBRARY_PATH` from `timing_jobs.AKER_LIB` / `AKER_PROX_LIB`.
- QVCache: `~/third_party/qvcache-det` (the deterministic build), run through Docker by `qv_real.py`.
- Run everything from the repository root with `PYTHONPATH=.`.

## Data (once)

```sh
cd datasets/aker && sh download.sh && cd -               # SPACEV-10M, SPHERE-10M, Aker's query streams
.venv/bin/python datasets/reembed_triviaqa_queries.py    # TriviaQA queries in SPHERE's DPR space
.venv/bin/python datasets/make_sphere_ip_transform.py    # inner product made Euclidean (one extra coordinate)
# MedRAG-Zipf: datasets/medrag/{download_medcpt.sh, medrag_pmids.py, paraphrase.py, build_workload.py}
# LAION-Prompts: datasets/realcand/ (not tracked; see the context doc)
```

Per workload, a prep folder with exact neighbors and the query stream:

```sh
.venv/bin/python simulations/approximate_hits/online_prepare.py --dataset trace --trace spacev-aker-0.6 --R 128 \
    --out simulations/approximate_hits/results/online/spacev-aker-0.6
```

## Backends

- **DiskANN:** `select_backend.py` picks per workload the setting with the lowest latency at recall@10 >= 0.95;
  `eval_real_backend.py --fixed` stores its answers (`results/backends/<w>/diskann.{json,npz}`); `eval_timing_backend.py` measures its
  latency on a quiet machine (`results/timing_v6/<w>/backend_s50_lat.npy`). k = 100: `k_backend.py`; scaling prefixes:
  `scale_backend.py`.
- **pgvector:** `pgvector/` (`pg_container.sh`, `pg_load.py`, `pg_answers.py`, `pg_latency.py`, `pg_jobs.py`, `pg_compose.py`,
  `pg_replay_jobs.py`).
- **LanceDB on S3:** `lance/` (`lance_bucket.py create|verify`, `lance_backend.py load|index|probe|answers|latency`,
  `lance_jobs.py timed|qv|replay`, `lance_compose.py`). Needs AWS credentials in the profile `lance` (they last 12 h; LanceDB reads
  them when a process starts).

## Runs

Every run writes a JSON with its full argument list (`args`). `rerun_cmd.py RESULT.json --set key=value ...` prints the
`online_sim.py` command that reproduces it with changes; the job generators below are built on it. Job lists have one shell line per
run and skip runs whose output folder has a `DONE` file.

| Experiment | Generator | Output |
|---|---|---|
| hit rate (exact backend) and timed DiskANN runs, every cell | `final_jobs.py headline|timed` (v6 layout), then `v7_jobs.py` and `v9_jobs.py untimed|timed` (rebuild each line with the newer defaults) | `results/final_v9/<w>/b<b>/{headline_s0,headline_s1,timed}` |
| Aker / Proximity+ timed runs | `aker_timed_jobs.py final|tsweep|varyk|drift` | `results/final_aker`, `tsweep_aker`, `varyk_aker`, `drift_base` |
| QVCache | `qv_det_tune.py` (grid on a prefix), `qv_det_final.py [--timed]`, `qv_fetch_runs.py` (vector fetches for replays) | `results/qvcache_det/<w>/b<b>/` |
| T sweep, vary k, scaling, data updates, drift, ablations | `v9_jobs.py untimed` from the v8 runs (`v7_jobs.py`, `vary_k_jobs.py`, `scale_jobs.py`, `data_baselines.py`) | `results/{tsweep,varyk,scale,data,drift,ablate}_v9*` |
| DiskANN replays | `final_replay_jobs.py final|drift|tsweep|varyk|scale`, run by `/tmp/mx/run_replays.sh` | `results/throughput/replay_*.json` |
| pgvector | `pgvector/pg_jobs.py`, `pgvector/pg_replay_jobs.py` | `results/pg_v9`, `pg_aker`, `throughput/replay_pg_*` |
| LanceDB | `lance/lance_jobs.py timed|qv|replay` | `results/lance_v9`, `lance_aker`, `qvcache_det_lance`, `throughput/replay_lance_*` |

## Paper figures

```sh
.venv-ann/bin/python simulations/approximate_hits/paper_figs.py [--only hitrate latency ...] [--out DIR]
```

writes `results/latest/paper/eval_<name>.pdf` (for LaTeX) and `.png` (a preview) for hitrate, latency, throughput, pgvector,
lance, backend_latency, drift, updates, update_cost, scaling, tsweep and varyk. The figures are drawn at the paper's text width (7 in;
update_cost at column width) with one legend above the panels, placed after layout so that it never covers a title, and log axes
that thin their tick labels so they never overlap. Look at every PNG before copying the PDFs to the paper's `figures/`. The internal
plot scripts (`plot_headline.py`, `plot_timing_v2.py`, `plot_throughput_v2.py`, `plot_backend_sweep.py`, `plot_drift_grid.py`,
`plot_data_v7.py`, `plot_update_cost.py`, `plot_scaling.py`, `plot_tsweep.py`, `plot_varyk.py`, `pgvector/plot_pg_compose.py`) draw
larger versions with more detail into `results/latest/`. Ablation table: `analyze_ablations.py --version v9`.

## Running many jobs

- `/tmp/mx` is a symlink to `~/mx-state` (chain scripts, job lists, logs, `*.DONE` flags). Chains wait on flags; start long chains
  with `setsid nohup bash /tmp/mx/<chain>.sh > /tmp/mx/<chain>.log 2>&1 &`.
- `/tmp/mx/run_ordered2.py LIST --blocks 16-19,20-23` pins timed jobs to disjoint 4-core blocks. Docker (QVCache) jobs are invisible
  to it: give them cores outside its blocks.
- Rules for timing: one timed runner per set of cores; nothing else reads the data disk during a DiskANN replay (each replay
  records its share of the disk traffic, `backend_share`); never SIGSTOP a DiskANN process.
- The older memory-aware queue (`mx_run_job.sh`, `mx_complete.sh`, `mx_watchdog4.sh`) still works for untimed grids.

## Tests

```sh
python -m pytest tests/approximate_hits/
.venv-core/bin/python -m pytest tests/test_cachecore.py
```
