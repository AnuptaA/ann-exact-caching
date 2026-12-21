# Evaluation plan (paper eval section)

> **Final design.** The final evaluation uses `--preset final` (`simulations/approximate_hits/presets.py`): bytes memory
> accounting, native-precision pool, graph M 16, 30 shell balls, logistic model, `min_neff` 100, PQ shells (f 0.99), R = 100,
> K'max 50 and the miss-fetch rule. Rounds, publishing and the list of final rounds: `scripts/rounds/README.md` and
> `scripts/rounds/INDEX.md`. Text below that names v9 or `final_v9` describes the earlier handoff state and is kept as history.

Living checklist of the experiments the paper needs, their status, and the decisions behind them. Update it when an experiment
starts, finishes, or a decision changes. Details and history: `docs/approximate_cache_hits_context.md`.

Last updated: 2026-12-02 19:30 UTC (handoff to Anupta: the design is in `simulations/approximate_hits/DESIGN.md`, the current state of
every experiment in `simulations/approximate_hits/STATUS.md`).

**12-01 / 12-02 (v9; LanceDB replaces S3 Vectors; handoff):**
- **v9 = v8 + the automatic serving search list** (decided 12-01; `v9_jobs.py` reran every v8 run with only that change). v9
  ablations (`analyze_ablations.py --version v9`, table in `DESIGN.md`): mini cache on -0.50, damage budget off +1.09 (v7 runs), no
  admission into free memory -0.18, no shell sample -1.19, entries of 20 vectors -2.79, no recalibration -0.91.
- **Amazon S3 Vectors dropped and deleted (12-02):** it has no recall or effort setting (CreateIndex: data type, dimension, metric,
  metadata, encryption, tags; QueryVectors: topK, filter, query mode), its recall@10 is 0.59 to 0.85, and its misses are in candidate
  generation (the true top 10 within its top 100 only 0.60 to 0.86 of the time). Total cost about $71.
- **LanceDB on S3 added** (`lance/`, private bucket, IVF_PQ with PQ bytes per vector matched to DiskANN's, tuned to recall@10 >= 0.95;
  settings and deep-list rule in `STATUS.md`). Deep list for ReCal's misses: option (a), agreed with Jialin (limit R, refine
  max(1, ceil(10 refine / R))). Timed runs nearly done; live replays pending.
- **DiskANN replays:** drift (D2) with v9 recordings and 8 cache workers done for all four streams (every arm's own share of disk
  traffic >= 0.975; MedRAG: none 71.4 QPS, ReCal 427.1); scaling replays done; QVCache's k = 100 cells re-timed on their own cores,
  then the k = 100 replays.
- **Paper:** Section 4 rewritten for v9 without constants (values in `DESIGN.md`); evaluation draft with 10 figures from
  `paper_figs.py` (drawn at paper size; replaces `paper_render.py`) and the update cost as a table.

Previous update: 2026-11-30 18:45 UTC (11-30 evening: automatic ef2 tested; parallel cache workers in the replay; T-sweep / vary-k /
scaling latency and throughput running).

## Scope (decided)

- **Workloads:** SPACEV Zipf 0.6 and 0.99, TriviaQA Zipf 0.6 and 0.99, MedRAG-Zipf **100K** requests (the 10K version only as a
  comparison: it was reworded by a different LLM, Qwen2.5-7B vs Claude Haiku, and is easier to cache), LAION-Prompts (DiffusionDB
  prompts over LAION-10M). Dropped: TripClick, Zipf 0.3, ESCI, NQ.
- **Cache sizes:** 0.3 / 1 / 3 / 10% of the dataset (MedRAG: 0.01 / 0.03 / 0.1 / 0.3%). k = 10, retention target T = 0.9.
- **Baselines:** official QVCache (deterministic patched build, `third_party/qvcache-det`), Aker (its adaptive thresholds, with the
  initial threshold exposed, `third_party/aker_init`) and Proximity+ (fixed global threshold, Aker's compile option) reported as
  **two separate baselines**, DiskANN alone, DiskANN with the cache's memory as extra node cache. LRU is not a baseline.
- **Backend:** DiskANN tuned to recall@10 >= 0.95 per workload for latency / throughput; exact backend for the hit-rate plot.
  MedRAG 100K uses the 10K workload's index (same corpus); its measured recall over the 100K requests is 0.966.
- **Data changes are always informed** (the cache sees every insert / delete). No "silent" experiments.

## Design as of 11-27 (ours)

**v7 default (Jialin, 11-27 afternoon; `v7_jobs.py`):** the v6 design (age-aware credit) with the **debt technique on** (budget 60,
aim up to 0.99) and the **mini cache off** (optional, described for workloads with bursty exact repeats). Informed data changes add
the known-change hold (>= 0.1% of the database in one batch). **Shell samples:** our own 4-bit codes in exact-backend runs
(headline, T sweep, vary k, data); DiskANN's in-memory PQ codes in every DiskANN-backed run (timed, drift, throughput) if the PQ check
keeps the hit rate (first cells: SPACEV 0.99 1% 56.4 -> 57.6%, MedRAG 0.1% 80.1 -> 83.0% with balls up to 99% of memory; re-reads
3-4x fewer). Audited-hit candidates: **dropped** (decided 11-27 17:05; v6 ablation neutral, -0.7 to +0.7 points, within seed noise):
v7 = `final_v7_noaudcand`, `tsweep_v7_noaudcand`, `data_v7_noaudcand`; `final_v7` (with them) is the ablation. The command-line
defaults of online_sim.py are unchanged (baseline runs share the simulator); the v7 settings are passed explicitly.
**Baselines on data changes (11-27):** Aker (tuned, Delta 0 and Delta 10 as in its update test) and Proximity+ on the same data-change
streams (`data_baselines.py` -> `data_base/`); QVCache has no update handling and stays out.
**Headline (11-27):** includes Aker at its paper defaults and QVCache at its paper's settings + D rule ("untuned", dashed;
`qv_untuned.py` -> `qvcache_det/<w>/b<b>/untuned.json`); the strips show the recall of hits itself.
**Why Proximity+ >= Aker here (11-27 analysis, `simulations/approximate_hits/aker_vs_prox.py`):** at their tuned settings both get most hits from exact
repeats (recall 1.0) and their approximate hits are poor (recall 0.59-0.87); Aker's per-entry thresholds follow the hit type (x1.1 on
an exact repeat, x alpha_T on any approximate hit), not the hits' accuracy, so at equal mean recall it serves fewer approximate hits,
and worse ones, than one tuned global threshold (SPACEV 0.99 1%: Aker 9.5% approximate + 5.5% linked at 0.72; Proximity+ 19.3% at
0.80). Aker's paper compares against an untuned Proximity+ (1st-percentile inter-query distance), where one fixed threshold fails.

**Reporting decisions (11-27):** update overhead as a separate small figure or table, like the Aker paper's Figure 15 (refresh
latency per update next to the search latency; their Figure 14 is recall and QPS vs deletion rate 5-25%). Benchmark order: PQ
decision, our T sweep, vary k, SPACEV scaling, pgvector, 100M. Later, if time: true end-to-end latency / throughput runs (the real
cache serving live queries in front of the real backend, maintenance included) instead of composed numbers.
- Continuous greedy (legacy exchange, split credit, audited-hit candidates) + calibrated hit test (7-feature model, threshold from a
  weighted 95% lower confidence bound on recent labels, recalibrated every batch of 1,000 queries over the last 20,000).
- Misses are admitted into free memory (default since 11-26). No eviction to admit when memory is full (utility-driven by design).
- Intruder feature = estimated intruder count (sample count / sampling rate p); the shell sample keeps its memory reserve.
- On inserts / deletes a ball keeps its vector count (its radius shrinks or grows); entries are updated in place.
- **Guarantees.** Steady state: with ~95% confidence the hits' mean retention is >= 0.9 (calibration). Under any conditions (being
  tested): debt technique, version 2 -- each audited hit adds (0.9 - retention) / audit rate, floored at 0; the cache gets stricter
  as the debt grows (aim 0.9 -> 0.99) and stops at the budget (serves nothing for a batch, recalibrates on fresh queries only,
  restarts with no debt). Promise: between two stops, total damage <= budget. Budget = smallest with rare needless stops (~60 at 10%
  audits). If adopted, it replaces the score / retention / hit-rate detectors, the size rule and the zero-risk hold.

## Experiments

**11-30 evening (Jialin approved: parallel cache workers in the replay, option (a); latency and throughput for the T sweep, vary k
and scaling; a test of an automatic serving search list):**
- **Correction:** ef1 / ef2 of the timed runs were never one fixed value: tune_core.py chose them per cell offline on the warm-up
  cache (ef2 32-2048). "512 stays" below refers to the fixed-value ef2 test of 11-28.
- **Automatic ef2 (`--core-ef2 2048 --core-ef2-auto 0.99`, tested; `ef2auto_jobs.py`, `analyze_ef2auto.py` ->
  `results/latest/ef2auto_table.md`):** the cache picks the smallest ef2 on a ladder (16 ... 2048) whose answers share >= 99% of
  their k results with an exact search over the cached vectors, in the warm-up (before any label) and every 10 batches. All 20
  timed cells side by side with the tuned default: hit rate -0.5 to +0.6 points (mean -0.06), recall of hits unchanged, speedup
  ratio geometric mean 1.012 (0.978-1.16; 17 of 20 within 3%; LAION 10% 1.63x -> 1.89x, MedRAG 0.3% 6.94x -> 7.63x, TriviaQA 0.6
  1% 1.35x -> 1.32x). TriviaQA 10% reaches only 0.975-0.981 overlap at 2048 and stays there. Used for every new timed run
  (T sweep, vary k, scaling: cells without a tuned value); adopting it as the default is Jialin's decision.
- **Parallel cache in the replay (`throughput_replay.py --cache-workers 8`):** validated (SPACEV 0.99 10%: identical QPS with the
  single thread, 1 and 8 workers; LAION 10% ours 100.5 -> 105.4 QPS, DiskANN saturated by misses + audits). E rerun as
  `replay_v8w8_*` with an extra arm `ours_auto` (the automatic-ef2 recordings of the test), then the T-sweep, vary-k and scaling
  replays, all with 8 cache workers. D2 and P with 8 workers: after these (P pending Jialin's choice of pgvector setting).
- **Vary k at k = 100:** DiskANN's k = 10 setting gives recall@100 below 0.95 (TriviaQA 0.915), so `k_backend.py` tunes a search
  list for recall@100 >= 0.95 (SPACEV 0.99: L 500, recall 0.959), answers the stream and measures the latency at it
  (`results/backends/<w>-k100`, `timing_v6/<w>-k100`; workloads `<w>@k100`). k = 1 / 5 reuse the k = 10 setting.
- **Scaling:** `scale_backend.py` builds each SPACEV prefix's DiskANN index (R 64, L 100, PQ 32 x N / 1e9 GB, as at 10M) on /dev/shm,
  tunes and answers there (1M: L 64, recall 0.953), then copies it to the data disk for the latency and the replays
  (`results/backends/spacev-n<N>`, per-stream answers in `backends/spacev-aker-<z>-n<N>`).
- Orchestration: `/tmp/mx/run_cpu_p2.sh` (timed: T sweep, vary k = 1 / 5, QVCache), `run_cpu_p3.sh` (scaling builds, k = 100 and
  scaling timed runs), `run_disk_p3.sh` (k = 100 answers and latency, T-sweep / vary-k / scaling replays). Pitfall found: never
  SIGSTOP a DiskANN process (its AIO aborts on resume); the disk guard no longer pauses them.

**11-29 morning (v8 runs; pgvector latency redone; agent, monitoring loop):**
- **v8 figures regenerated** (`results/latest/`: headline, tsweep, varyk (new, `plot_varyk.py`), drift (replays pending), data,
  update_cost). Headline v8 vs v7 (2 seeds each): mean +0.15 points over the 24 cells, range -0.5 to +2.2 (MedRAG 0.3% 93.1 ->
  95.4%); recall of hits 0.913-0.923. T sweep: ours highest at every T in all six cells, recall above T at every point. Vary k
  (k = 1 / 5 / 10 / 100): ours highest at every k (SPACEV 0.99 1% 58.6 / 57.8 / 55.9 / 44.2%; TriviaQA 0.6 1% 37.3 / 31.9 / 26.1 /
  11.3%; MedRAG 0.1% 95.6 / 87.4 / 78.2 / 43.8%); QVCache k = 100 still running. Data changes without the hold: each run's own
  budget 55-65, true damage stays far below it. Update cost (v8): ours 158-519 us per insert and 70-405 us per delete, 10-28% of
  DiskANN's own insert cost.
- **pgvector latency: measurement protocol fixed.** (1) An in-memory search is 2.1-2.2x slower with CPU jobs on OTHER cores
  (SPACEV, aker deployment, container on vCPUs 0-14: 33.5 / 42.8 ms vs 15.7 / 19.5 ms quiet; shared L3 / memory), so every timed
  part runs with all other jobs paused (`--quiet-after-warm`: warm-ups run under load). (2) Pages cached by an earlier container
  are charged to no memory limit (155 GB of MedRAG were still cached after its build), so each 16 GB-container cell first drops its
  table from the host page cache (`pg_evict.py`, `--evict`). (3) The data disk is an EBS volume (~0.6 ms per random read one at a
  time): TriviaQA in the 16 GB container needs 8,000-16,000 reads per search, 5-13 s; such cells use a parallel warm-up (8
  connections) until the container has read 32 GB (twice its memory), then 200 timed requests spread over the stream.
  pg25 (4 GB shared buffers): SPACEV 11.7 / 16.6 ms (Zipf 0.99 / 0.6), vs 15.7 / 19.5 ms at 128 kB. TriviaQA Zipf 0.6 had no pgvector
  answers (the container was restarted for the MedRAG build while they were computed, 11-28 23:48; the monitor hid the failure):
  recomputed in the host deployment (`pg_answers.py --ladder-from 1000`). Orchestrator: `/tmp/mx/run_late_stages5.sh`.
- **pgvector replays (stage P):** host deployment all 20 cells; aker / pg25 only SPACEV. The disk-bound cells (TriviaQA, LAION,
  MedRAG in the 16 GB container: seconds per search) cannot be replayed with 20,000 requests; decision for Jialin.

**11-30 (monitoring loop ends; every planned run done):**
- **E, DiskANN steady-state throughput** (v8, last 10,000 requests per stream; `results/latest/throughput.png`, `_table.md`): ours
  fastest in 14 of 15 cells (e.g. MedRAG 0.3% 5.76x vs 1.25x, LAION 10% 3.73x vs 1.47x, TriviaQA 0.99 10% 5.29x vs 2.98x, SPACEV 0.99
  10% 2.44x vs 1.96x). The exception, TriviaQA 0.99 1%: QVCache 2.79x vs ours 2.62x (QVCache's hits rise from 52.6% early in the
  stream to 64.5% late; ours 69.2%, but 7.2% of ours' requests are audits, full backend searches).
- **D2, drift throughput per batch:** done for all four streams (`results/latest/drift.png` row 3); ours highest except right after
  TriviaQA's shift. Whole-stream QPS, none / ours / Aker / Proximity+ / QVCache: SPACEV multishift 94.0 / 112.1 / 99.9 / 100.7 / 94.9;
  TriviaQA 14.1 / 22.3 / 17.3 / 17.4 / 16.3; LAION 27.0 / 44.2 / 33.2 / 33.3 / 31.0; MedRAG 71.2 / 394.9 / 72.3 / 72.1 / 78.3.
- **P, pgvector throughput** (one cache thread, 16 clients, 8 connections, last 10,000 requests; `throughput_pg_{aker,pg25,host}.png`):
  16 GB container (SPACEV only): ours fastest in 6 / 8 (aker) and 7 / 8 (pg25), ties at Zipf 0.99 1%. Host (data in memory): ours
  fastest in only 10 / 20: wherever it loses, its QPS equals 1,000 / (its mean cache-path ms), i.e. the replay's single cache thread is
  the bottleneck (cache path 0.8 ms per request on SPACEV 10%, 8.9-10.1 ms on LAION / TriviaQA 10%, mostly serving a hit over all
  cached vectors at ef2 512; pgvector alone does 170-1,190 QPS with 8 connections). Decision for Jialin: model a parallel cache (as
  many cache workers as backend connections) and / or a cheaper serving search for large caches. Aker's 128 kB shared buffers cannot
  serve 8 concurrent scans ("no unpinned buffers available"): the replay now retries such statements. MedRAG host was redone: its
  first no-cache arm ran on a still-warming cache (the 196 GB barely fit), so a second no-cache arm at the end is the one used.
- **pgvector host MedRAG latency redone in memory:** 8.4 ms (151 ms under memory pressure). Composed host speedups for MedRAG: ours
  1.59-5.41x, Aker / Proximity+ 1.00-1.02x.
- Paper: design.tex updated locally (no known-change hold; damage budget scaled with the spread of hits' recall), unpushed.

**11-29 afternoon:**
- **pgvector latency, all 18 cells** (`results/latest/pg_latency.md`, mean ms, aker / pg25 / host): SPACEV 0.99 15.7 / 11.7 / 6.6;
  SPACEV 0.6 19.5 / 16.6 / 8.2; TriviaQA 0.99 6,637 / 8,217 / 46.2; TriviaQA 0.6 8,267 / 9,705 / 45.7; LAION 1,036 / 1,595 / 25.0;
  MedRAG 826 / 1,406 / 151 (host MedRAG did not fit in memory beside the other jobs: redone before stage P). Disk-bound cells: the
  warm-up runs until reads per search stop falling (TriviaQA ~200 searches, MedRAG ~2,000; LAION until 96 GB read).
- **pgvector composed speedups** (`pg_compose.py` -> `results/latest/pg_compose.md`, `plot_pg_compose.py` -> `pg_speedup.png`; cache
  path measured, a miss costs pgvector's mean in that deployment): ours fastest in all 60 cells (20 cells x 3 deployments). Host
  (in memory): ours 1.12-2.15x on SPACEV, 1.26-3.04x on TriviaQA, 1.25-1.59x on LAION; Aker / Proximity+ 1.01-2.60x; QVCache
  0.88-1.98x (its cache path costs about as much as an in-memory pgvector search). 16 GB container: ours up to 6.0x (TriviaQA 0.99
  10%) and 13.9x (MedRAG 0.3%). Caveat: misses are charged LIMIT 10; ours' deeper admission list (LIMIT 128-500) costs one heap read
  per extra row in the disk-bound cells (not measured; ~+5% per miss for TriviaQA).
- **Dataset scaling to 100M** (`plot_scaling.py` -> `scaling.png`; ours v8 2 seeds / Aker / Proximity+, cache = fixed share):
  Zipf 0.99 1%: 30M 59.0 / 43.3 / 45.1, 100M 61.9 / 44.3 / 46.5; 10%: 30M 63.3 / 44.7 / 46.2, 100M 62.4 / 44.3 / 46.5; Zipf 0.6 1%:
  30M 23.7 / 10.1 / 11.8, 100M 35.8 / 12.0 / 14.8; 10%: 30M 41.4 / 12.5 / 13.9, 100M 37.2 / 12.0 / 14.8. At 100M both cache sizes
  are large in absolute terms and converge (the stream's near-repeats bound the hits); ours' 10% falls slightly after 10M because a
  denser database makes each query's top-10 more specific. QVCache scaling still queued.
- **Ablations, v8, 2 seeds** (`analyze_ablations.py` -> `results/latest/ablations.md`, mean change over six cells): mini cache on
  -0.24, debt technique off +1.09 (v7 runs, same configuration), no admission into free memory +0.02, no shell sample -1.22,
  entries of 20 vectors -2.50, no recalibration -1.35.
- **Replays:** E (DiskANN steady state) and P (pgvector) now replay the last 10,000 requests of each stream instead of 20,000
  (D2 alone runs ~14 h; 10,000 requests are >= 12 minutes per arm even at 14 QPS). D2: the SPACEV multishift line was disturbed by
  other disk reads (a pre-read of the QVCache bases) and is rerun at the end of D2; TriviaQA's no-cache arm had a 5-minute
  disturbance (its QPS 14.0 matches D1's 14.1; rerun queued after P, optional). Lesson: a DiskANN replay drives the EBS volume at
  ~15,000 reads/s, its limit, so nothing else may read the disk then.

**11-28 23:15: v8 = v7 + noise-scaled debt budget, adopted (Jialin approved testing; results below), no known-change hold, series
ball menu for vary k.** Budget rule (`--debt-auto --debt-auto-rule var --debt-ref-sd 0.163`): B = 9 + 51 x (sd / 0.163)^2, sd = the
spread of the would-be hits' retention in the calibration labels (after the warm-up and after each stop), 0.163 = the median k = 10
cell, so B = 60 there. The CUSUM-formula version (`auto_test/`) was rejected: it hinges on the labels' thin, noisy margin (0.007-
0.025 above T) and gave k = 10 budgets of 53-159. Test (`auto_var/`, 48 runs, analyze_tests_1128.py auto): k = 10 headline cells
B 40-83, hit rate within +-0.6 points of B = 60, no stops; drift B 47-73, data B 48-70, within +-0.8 points, true damage <= 48;
k = 1 B 142-168: MedRAG 0.1% 81.8 / 74.4 -> 94.7 / 94.5% (5 stops -> 0; series menu 77.6 / 66.9 -> 95.5 / 95.7), SPACEV 0.99 1%
55.2 / 54.9 -> 58.6 / 58.7 (true damage up to 71 < B 157), TriviaQA 0.6 1% series menu 30.5 / 29.5 -> 35.9 / 39.5; k = 5 +0.2-0.7;
k = 100 B 30-58, -0.7 to 0. Recall of hits >= 0.914 everywhere. With stops gone the series menu beats the scaled one at k = 1.
Serving search list (ef2, `ef2_test/`, timed, the three settings side by side on a loaded machine): 512 stays. A shorter list makes
serving cheaper but returns worse answers, so calibration serves fewer hits where serving needs accuracy: TriviaQA 0.6 10% hit
59.2 -> 26.8% at ef 128 (1.93x -> 1.26x), TriviaQA 0.99 10% 86.0 -> 78.7% (4.72x -> 3.88x), LAION 1% 40.7 -> 35.2 / 20.2% at
128 / 64; it helps where the cache is easy to search: MedRAG 0.3% 3.09x -> 4.93x at ef 64 (hit 95.0 -> 94.7%), SPACEV 0.6 10%
1.35x -> 1.48x, LAION 10% 1.65x -> 1.82x at 128 (hit 64.7 -> 54.8%). Option for later: tune ef2 per cache to a recall target.
Runs: `run_v8_runs.sh` (24 timed DiskANN runs first, then 198 untimed: headline, T sweep, data, drift seed 1 + oracle, vary k,
ablations, scaling) and `run_late_stages.sh` (pgvector latency in three deployments, pgvector cache runs for every workload,
then the DiskANN drift and steady-state replays pinned to physical cores 0-15 with CPU jobs elsewhere, then pgvector replays).

**11-28 evening decisions (Jialin):** the known-change hold is DROPPED (informed data changes: debt technique only; data_v7 `debt`
variant, 2 seeds, is the default). Audited-hit candidates stay dropped. Noise-scaled debt budget approved for testing
(`--debt-auto`, CUSUM stop level from the in-control mean and spread of hit retention; `auto_test/`, 48 untimed runs: vary k,
data changes, drift, six 1% cells). Serving: covering balls are rare (share of hits whose best ball covers the query, saved
states: SPACEV 10% 8.6%, TriviaQA 0.6 10% 4.8%, LAION 10% 5.2%; median rho / r 0.97-0.98 in high dimensions), so certified serving
(`--core-serve-cert`, built and tested) was not run; scanning the 3 / 10 best balls (11-27, `serve_test/serve_balls*`) lost 4-29
points of hit rate (LAION 10% 72.5 -> 43.5 / 48.1). Replays may run next to CPU-only jobs (interference test: replay on physical
cores 0-15, background on the rest at load 62: QPS identical, 94.7 / 106.2 in both), but not next to heavy disk writes (20 GB
direct writes stalled the replay's start for > 15 min): no pgvector loads / builds during replays. pgvector with the index in
shared buffers (8 GB, prewarmed): SPACEV 7.96 / 9.64 ms per search (Zipf 0.99 / 0.6) vs 15.7 / 19.5 ms in the Aker setting.

**11-28 results (v7 default; seeds 0 / 1 where both exist):**
- **Re-timing with the faster PQ core** (c2562ef, `run_newcore_timed.sh`; the 20 timed cells and 4 timed drift runs; old ones under
  `results/v7_oldcore/`): decide time -19% on average (TriviaQA 0.6 1% 7.16 -> 4.98 ms, LAION 1% 4.18 -> 2.80 ms), hit rates
  unchanged (mean -0.05 points). Ours now has the lowest mean latency in all 20 cells (it trailed Proximity+ in LAION 1 / 3 / 10% and
  SPACEV 0.99 3%). D1 (throughput, first 20K requests) used the old-core timings; D2 and E use the new ones. Serving a hit (stage 2:
  HNSW over all cached vectors at ef2 512) is now the largest cache-path cost on LAION and TriviaQA large caches (5.9-13.7 ms per
  hit vs decide 1.8-5.0 ms): an option for later (lower ef2, or rank only the covering balls' vectors).
- **Seed 1 of the T sweep, data changes and ablations: DONE** (`tsweep_v7_noaudcand_s1`, `data_v7_noaudcand/*/*_s1`,
  `ablate_v7_noaudcand_s1`). T sweep: seed 1 within 3.5 points of seed 0; recall meets every target in both seeds (lowest 0.825 at
  0.8, 0.870 at 0.85, 0.956 at 0.95). Data changes, seed 1 (hit % / max true damage): SPACEV burst hold + debt 18.3 / 1.5, debt only
  19.0 / 10.2, recalibration only 19.5 / 21.1, frozen 21.4 / 119; TriviaQA burst 27.4 / 1.2, 28.2 / 35.5, 29.1 / 96.7, 34.8 / 824;
  gradual debt only SPACEV 20.3 / 1.7, TriviaQA 30.6 / 2.1. So debt only stays under the budget (60) after a 22% burst in both seeds.
- **Hold rule (pending Jialin):** the burst changes 22% of the database in one batch, the gradual stream 0.28% per batch. Any
  threshold between them (e.g. 1%) gives exactly the existing runs: burst = hold + debt, gradual = debt only. Without the hold (debt
  only) the largest true damage is 35.5 (TriviaQA burst), at +0.6-0.8 points of hit rate.
- **Ablations (seed 0, six 1% cells, hit-rate change vs the default):** mini cache -0.2, no debt +1.2 (recall 0.908-0.918), no
  admission into free memory 0.0, no shell sample -1.3 (TriviaQA 0.6 -5.1, LAION -4.0, SPACEV 0.6 +0.8), entries of 20 vectors
  (no larger balls) -2.5, no recalibration -2.3.
- **Vary k, ball-size menu:** the 1-2-5 series from k to 500 (`--ball-k-series`, a superset of the k-scaled and the k = 10 menus):
  TriviaQA 0.6 1% k = 1 30.0% (scaled 26.6, k = 10 menu 29.8; Aker 27.1, Proximity+ 27.3), k = 5 32.4 (31.3, 32.9); MedRAG 0.1%
  k = 1 72.2 (scaled 78.1, k = 10 menu 59.2). MedRAG at k = 1 swings 7-11 points between seeds: 4-6 debt stops per run (measured
  debt 52-58 at the stop, true damage 7-13). At k = 1 a hit's retention is 0 or 1, so each audited bad hit adds 0.9 / audit rate to
  the debt: the budget sized for k = 10 is too small for k = 1 (decision needed: scale the budget with the spread of per-hit
  retention, or with k).
- **Dataset scaling (SPACEV prefixes, exact backend, hit % at retention >= 0.9; ours 2 seeds / Aker / Proximity+ tuned):**

  | | 1M | 3M | 10M |
  |---|---|---|---|
  | Zipf 0.99, 1% | 44.0 / 15.8 / 16.7 | 50.3 / 25.0 / 25.9 | 55.6 / 34.8 / 36.0 |
  | Zipf 0.99, 10% | 58.5 / 35.6 / 36.5 | 62.5 / 44.9 / 45.4 | 64.6 / 45.0 / 46.3 |
  | Zipf 0.6, 1% | 9.3 / 0.8 / 0.9 | 13.3 / 1.8 / 2.0 | 20.0 / 4.3 / 4.9 |
  | Zipf 0.6, 10% | 22.7 / 5.3 / 5.8 | 32.7 / 11.3 / 12.1 | 44.2 / 13.0 / 13.9 |

  30M and 100M: our 10M base is the first 10M vectors of SPACEV1B, so the larger points are SPACEV1B prefixes
  (`scale_big_prep.py`: base `datasets/aker/spacev1b/spacev-100m-f32.npy`, exact top-500 checked identical to the 10M prep's).
  RUNNING (preps), then ours / Aker / Proximity+ in W2. QVCache's scaling and vary-k tuning: vary k 6 of 9 cells, scaling queued.
- **Update overhead** (`plot_update_cost.py` -> `results/latest/update_cost.{png,md}`, CPU time per update): ours 115-412 us per
  insert (updating entries + the probe for affected entries) and 32-276 us per delete, Aker 25-94 / 1-2 us, Proximity+ 1-4 / 1-2 us,
  DiskANN's own index update 1,150-5,250 us per insert and 7.4-23 ms per delete (mark + consolidation; 200K-vector graph, a lower
  bound). Ours adds 7-18% to DiskANN's insert cost; one search costs 7.1 / 73.5 ms (SPACEV / TriviaQA).
- **pgvector (SPACEV Zipf 0.6 / 0.99, four cache sizes):** PostgreSQL 16 + pgvector 0.8.0 HNSW (m 16, ef_construction 128 as in the
  Aker paper; index 7.45 GB, table 4.55 GB, built in 8 min with 27 workers), private container (no network, Unix socket).
  hnsw.ef_search tuned to recall 0.95 over the requests: 320 (Zipf 0.99) / 400 (Zipf 0.6). Latency in the Aker paper's
  memory-constrained deployment (16 GB container, 128 kB shared buffers): 15.7 / 19.5 ms per search. Hit rate (vs pgvector's
  answers) and composed mean-latency speedup, ours / Aker / Proximity+ / QVCache: Zipf 0.6 1% 18.9% 1.19x / 4.4% 1.04x / 4.8%
  1.05x / 5.8% 1.00x; 10% 41.8% 1.61x / 12.7% 1.14x / 13.9% 1.16x / 15.5% 1.09x; Zipf 0.99 1% 54.2% 2.05x / 34.8% 1.53x / 35.9%
  1.56x / 42.9% 1.63x (QVCache recall 0.77); 10% 63.6% 2.41x / 45.2% 1.82x / 46.3% 1.86x / 43.9% 1.56x. Ours' recall of hits
  0.916-0.922; Aker / Proximity+ 0.887-0.897 (tuned on the exact backend). One seed-1 run (Zipf 0.99 10%) dipped to 32% for 20
  batches (measured debt 50, true 9.7; no stop): 56.3% vs 63.6%. Throughput replays with pgvector (stage P, DONE 19:02; last 20,000
  requests, 16 clients, 8 connections; `results/latest/throughput_pg.png`): pgvector alone 262 / 324 QPS (Zipf 0.6 / 0.99); speedup
  ours / QVCache / Aker / Proximity+: Zipf 0.6 0.3% 1.09 / 1.01 / 1.01 / 1.01x, 1% 1.15 / 1.06 / 1.04 / 1.05x, 3% 1.32 / 1.18 / 1.11 /
  1.12x, 10% 1.81 / 1.23 / 1.18 / 1.19x; Zipf 0.99 0.3% 1.70 / 1.48 / 1.30 / 1.33x, 1% 1.86 / 1.82 / 1.54 / 1.54x (QVCache recall
  0.77), 3% 2.05 / 1.71 / 1.69 / 1.72x, 10% 2.45 / 1.86 / 1.90 / 1.92x. Ours is fastest in all 8 cells.

**11-27 20:00 results of the v7 runs (exact backend):**
- Headline (`final_v7_noaudcand`, 2 seeds): within -1 to +0.5 points of v6 + debt everywhere except TriviaQA 0.6 10% (61.4 vs 64.2,
  seed 0 only so far); recall of hits 0.913-0.923 in every cell. Untuned baselines: Aker at its defaults recall 0.50-0.87 (SPACEV 0.99:
  0.92-0.95); QVCache at its paper's settings + D rule 57-87% hits at recall 0.06-0.78 on the text workloads, 0.74-0.99 on SPACEV.
- T sweep (ours, six cells, seed 0): recall meets every target (0.831-0.841 at 0.8, 0.871-0.885 at 0.85, 0.956-0.962 at 0.95); hit
  rate e.g. MedRAG 0.1% 91.1 / 86.4 / 78.4 / 68.1%, LAION 1% 55.9 / 49.2 / 41.3 / 30.5% at 0.8 / 0.85 / 0.9 / 0.95.
- Data changes (`data_v7_noaudcand`, hit % / max true damage): burst SPACEV hold + debt 20.3 / 4, debt 20.9 / 11, hold 20.8 / 2,
  recalibration only 21.5 / 37, frozen 23.4 / 280; TriviaQA 27.6 / 2, 28.4 / 34, 28.8 / 6, 29.7 / 105, 34.6 / 822. Baselines
  (`data_base`): Aker 4.2 / 20 and 10.6 / 99, Aker Delta 10 2.7 / 44 and 6.5 / 142, Proximity+ 4.6 / 10 and 10.7 / 126; gradual:
  TriviaQA Aker 129, Proximity+ 189 (no stops: damage only grows).
- **Problem found: the known-change hold under gradual updates.** The gradual shell stream changes ~0.28% of the database every batch,
  above the hold's 0.1% threshold, so the hold fires every batch and the cache serves nothing (hold + debt: 0.2-0.3% hits). Debt only:
  21.9 / 4 (SPACEV), 31.0 / 16 (TriviaQA). The hold rule needs a decision (e.g. a larger threshold, or bursts relative to the recent
  change rate); pending Jialin.
- Costs (CPU seconds, v7 SPACEV / TriviaQA 1%): maintenance (greedy exchange, Python) 4.6 / 14.7 s per 1,000 queries (the oracle
  diagnostic 0.05 s); applying the burst 31.7 / 263 us per event; the real search for affected entries (probe: distances from each
  insert to 4,066 / 2,948 centers, brute force) 83 / 92 us CPU per insert. Aker: 25-94 us per insert, 1-2 us per delete.

Status: DONE / RUNNING / TODO / LATER.

1. **Headline: hit rate at retention >= 0.9, exact backend, per cache size.**
   - Ours: DONE (`results/final/`, two seeds, admission-into-free-memory policy); TriviaQA 0.6 at 3% seed 1 still running.
   - Official QVCache: DONE (`results/qvcache_det/<w>/b<b>/final.json`, grid + refinement, full-stream confirmation).
   - Aker / Proximity+: DONE (`results/aker_v2/`, reserve 0, bisection to the 0.9 crossing, `aker_real/aker_tune.py`).
   - Figure: DONE 11-27 (`results/latest/headline.png`: six panels, the four workloads, Zipf 0.6 / 0.99, MedRAG 100K; lines ours,
     QVCache, Aker, Proximity+; older designs' lines behind `HEADLINE_LEGACY=1`). Ours wins every cell except TriviaQA 0.6 at 3%
     (22% vs 27-28%), which is a population collapse (see 14).
2. **Latency** (cache path timed per request; misses charged DiskANN's measured time; stage times knn / balls / shell / model /
   serve, split by hit / miss; maintenance time per batch).
   - Ours timed: DONE but on a loaded machine (`results/final/*/timed`). TODO: quiet re-times (one cell per workload, idle machine)
     to check the loaded numbers.
   - QVCache timed: DONE 11-27 05:10 (all 28 cells, `qvcache_det/*/runs/timed_*`; loaded machine, like ours).
   - Aker / Proximity+ timed at the new tuned settings: DONE 11-27 (`results/final_aker/<w>/b<b>/{aker,prox}_timed/aker.json`, 40
     runs, `aker_timed_jobs.py final`; reserve 0, our driver with per-query timing, loaded machine).
   - MedRAG 100K DiskANN timing: TODO (uses the 10K workload's backend timing for now).
3. **Throughput** (closed-loop replay, 16 clients, 8 DiskANN processes; audits as background searches; vector re-reads).
   - 11-27 RUNNING: first version, 20,000 queries per arm (`replay_v3short_*`, `*_tp5k` index folders), arms none, ours (v6), ours +
     debt (v6), QVCache, Aker, Proximity+. First cell SPACEV 0.6 1%: none 94.6 QPS, ours 96.4 (1.02x, 17% hits), QVCache / Aker /
     Proximity+ 99.0-99.4 (1.05x, 4.5-4.9% hits). The replay is SSD-bound (~150 reads per search); ours re-reads 18.7 vectors per
     query (15 of them new shell samples) plus 3% audits, which cancel most of the saved searches. Fix: PQ shells (see Design).
     The ours arms are redone with v7 + PQ; the baseline arms stay. Also check: the replay's single cache thread may cap QPS where
     serving a hit is slow (TriviaQA, LAION).
   - READY, not run (`final_replay_jobs.py final` -> `replay_v2_<w>_b<b>.json`; arms none, ours, QVCache, Aker, Proximity+; each line
     under `quiet_tp.sh`). Held until the population decision (14): ours' timed runs change if the credit changes.
     TODO: DiskANN with equal-memory node cache arm.
   - TODO: maintenance CPU (repopulation, calibration, update application) in the replay as background work.
4. **Workload drift** (SPACEV multishift, TriviaQA / LAION / MedRAG 100K shift; per-batch hit rate, latency, throughput, retention;
   oracle line = same policy on a stationary stream of each phase's mix).
   - Old alarm variants: DONE (`drift_v4_timed`, `drift_v4` oracle).
   - Debt technique vs per-batch recalibration only vs old zero-risk alarm, current core: DONE (`drift_v5_timed` seed 0, `drift_v5`
     seed 1; `debt_jobs.py`; tables: `analyze_debt.py drift`). "True debt" = the running total the technique estimates, computed
     from every hit's true retention: the largest value of (sum over hits of 0.9 - retention), floored at 0, reset at a stop.
     Seeds 0 / 1:

     | stream | true debt: none | debt | hold | hit %: none | debt | hold |
     |---|---|---|---|---|---|---|
     | LAION shift | 108 / 124 | 37 / 40 | 14 / 23 | 35.2 / 36.0 | 33.4 / 34.0 | 35.0 / 35.1 |
     | MedRAG 100K shift | 26 / 69 | 13 / 13 | 5 / 9 | 79.1 / 79.2 | 77.1 / 77.9 | 81.9 / 82.2 |
     | TriviaQA shift | 10 / 12 | 6 / 6 | 1 / 4 | 23.0 / 23.0 | 22.5 / 22.8 | 20.9 / 22.7 |
     | SPACEV multishift | 4 / 8 | 3 / 2 | 3 / 3 | 16.4 / 16.7 | 16.3 / 16.3 | 13.4 / 11.4 |

     The debt technique never stopped (largest measured debt 16-44 of 60); all its effect came from the rising aim. It kept the
     true damage under the budget in every run (max 40), where recalibration alone reached 108-124 on LAION and 69 on MedRAG. The
     old hold has lower damage but no worst-case promise and costs 3-5 points on SPACEV (9 holds, mostly needless); on MedRAG it
     gains 3 points (after its hold, calibration and repopulation use post-shift queries only). TriviaQA's phase B is confounded by
     the population collapse (14): entries 1,900 -> 727 after the shift, hit rate ~17% vs 35% for the phase-B oracle. Ablation of the rising aim (target fixed at 0.9,
     stop only, `debt_jobs.py flat`): QUEUED after the debt runs.
   - Baselines on the same drift streams (same cache size, warm-up, DiskANN answers; settings tuned on the stationary trace, whose
     whole-stream retention on the drift streams is 0.897-0.906): DONE 11-27 for Aker, Proximity+ (authors' harness
     `drift_base/<w>/<stream>/{aker,prox}.json`; timed in our driver `{aker,prox}_timed/`) and QVCache (`qvcache/runs/qv.json`,
     timed); `drift_baselines.py`, `aker_timed_jobs.py drift`.
   - Oracle line with the current core: RUNNING (`drift_v5/<w>/oracle`, `debt_jobs.py oracle`).
   - Figure: `plot_drift_grid.py` now reads drift_v5_timed (none / debt / hold) + baselines + oracle. Per-batch throughput replays:
     READY (`final_replay_jobs.py drift`), held with 3.
5. **Data updates** (informed; burst and gradual; SPACEV and TriviaQA Zipf 0.6 at 1%).
   - Harmful case found: "shell" burst (ranks 11-100 of every warm-up query inserted, 11% of the DB): retention 0.89 with a frozen
     threshold, ~3 bad batches with per-batch recalibration, none with a known-change hold. Benign: targeted, outside.
   - Debt technique on burst + gradual (+ benign checks): DONE (`data_v5`, `analyze_debt.py data`). Shell
     burst, true debt / hit %: TriviaQA frozen threshold 68 / 25.6, recalibration only 32 / 24.1, debt 9 / 23.3, known-change hold
     2 / 23.1; SPACEV frozen 16 / 19.5, none 5 / 19.0, debt 3 / 18.6, known hold 4 / 18.5. Benign changes (targeted, outside):
     debt costs 0.2-0.3 points, no stop. No stop in any data run. TriviaQA shell gradual: frozen 2 / 17.3, none 7 / 22.3, debt
     6 / 20.3.
   - With the age-aware credit (`data_v6`, shell burst, true damage / hit %): SPACEV frozen 218 / 23.2, none 34 / 21.3, debt
     11 / 20.8, known-change hold 2 / 20.9; TriviaQA frozen 780 / 34.2, none 89 / 29.2, debt 35 / 28.2, known hold 4 / 28.3. The
     age-aware cache serves 2-5 points more but, after a burst, recalibration alone exceeds the budget on TriviaQA (89); the debt
     technique keeps it under (35), and the known-change hold (data changes are always informed) does best (2-4) at the same
     hit rate.
   - Update cost: measured (in-place updates: 2.2M events in 77 s; DiskANN in-memory insert 0.3-1.0 ms each). TODO: report per
     event and per batch for gradual updates.
   - 11-27: those timings are wall time on the loaded machine (quiet_tp.sh pauses count: the same 2.2M inserts took 26-108 s), and
     the simulator finds affected entries from precomputed rankings, which a real cache cannot. Now logged: CPU seconds
     (`cost.updates[].cpu_s`) and a probe timing the real search for affected entries (distance from every insert to every center,
     brute force: `probe_s`, `probe_cpu_s`). v7 data runs (`v7_jobs.py data`, burst + gradual) record both. TODO: DiskANN's own insert
     time per dataset on a quiet machine, then the overhead figure.
6. **Steady-state cost of the debt technique:** DONE 11-27 (`final_check_debt` vs `final_check`, six cells, seed 0, stationary
   streams): hit rate -0.2 to -2.3 points (mean -1.3), retention +0.006 to +0.008, one needless stop in 6 x 80 batches (TriviaQA
   0.99 1%). Cause: single low-retention audited hits push the debt up by 20-37 within a batch (max debt 13-38 with budget 60), and
   the rising aim tightens the next batch's threshold. Ablation without the rising aim (stop only, `debt_jobs.py flat`): DONE
   except TriviaQA drift. Stop-only stops needlessly in the cells with a thin retention margin (MedRAG 0.1%: 2 stops, 74.4% vs
   77.2% with the rising aim; SPACEV 0.99 1%: 3 stops, 53.4 vs 55.2; TriviaQA 0.99 1%: 4 stops, 57.2 vs 62.3) and is free elsewhere
   (LAION 1%, SPACEV 0.6 1% / 10%: = no debt). On LAION drift it lets the true damage reach 65 (> the budget of 60: the promise is on
   the audit-measured damage, max 44 there, and the true damage can exceed it by the sampling error) vs 37 with the rising aim.
   So the rising aim earns its cost: fewer needless stops and true damage kept well under the budget.
7. **MedRAG 100K vs 10K:** DONE (ours, QVCache, Aker; the difference is the rewording LLM, see Scope).
8. **Postgres / pgvector latency and throughput** (as in the Aker paper): TODO. Aker's repo has docker scaffolding (PG 16.2 +
   pgvector 0.8.0, Aker-integrated images); QVCache has a pgvector backend. Arms: vanilla pgvector, Aker and Proximity+ (server
   side), ours and QVCache (client side), equal-memory shared_buffers. DiskANN stays the backend of the microbenchmarks.
9. **Scaling with dataset size** (disk approved): TODO. SPACEV subsets 1M / 3M / 10M (cheap), then a 30-100M point (first N vectors
   of SPACEV1B). Fixed cache fraction and fixed absolute cache size.
10. **Vary k** (1, 5, 10, 20, 50, 100): TODO. SPACEV / TriviaQA at 1% and 10%, MedRAG 100K at 0.1%; DiskANN search list per k;
    baselines retuned per k (QVCache initializes thresholds only for k in {1, 5, 10, 100}).
11. **Sweep of the target T** (e.g. 0.8, 0.85, 0.9, 0.95): baselines first. Aker / Proximity+: RUNNING 11-27 (`aker_tune.py --target
    T`, T = 0.8 / 0.85 / 0.95, the six 1% cells (MedRAG 0.1%); runs shared across targets in `aker_v2`). QVCache: QUEUED after
    Aker on cores 44-47 (`qv_det_refine.py --target T --passes 2` adds bisection points along D at each target's crossing, then
    `qv_det_final.py --target T --top 2` -> `qvcache_det/<w>/b<b>/final_T<T>.json`; its grid was refined around 0.9 only: e.g.
    SPACEV 0.6 1% had nothing between retention 0.80 and 0.87). Ours: after the population decision (14).
    Aker tuning gap found and fixed 11-27: on SPACEV 0.99 the adaptive mode's grid topped out at an initial-threshold fraction of
    0.25 with retention 0.92-0.95; extending it (`aker_tune.py` now extends past either end of the grid) raises Aker's adaptive mode
    by 1-2 points (1%: 32.5 -> 34.3%; 10%: 43.1 -> 44.8%), still below Proximity+ (35.8 / 46.0%); its timed runs were redone.
12. **Ablations:** TODO. Mini cache, shell sample, number of best-fit balls, admission into free memory, intruder estimate vs raw
    count, continuous greedy vs fixed entry size, debt technique on / off.
13. **Measure the spread of served hits' retention** (for sizing the debt budget): logging added 11-27 (`served_ret_hist`,
    `audited_retention_sum` per batch, every run from now on). First look (MedRAG 0.1%, one batch of 777 hits): mean 0.907, sd
    0.145; 59% of hits at 1.0, 2.7% at 0.5 or below.
14. **Population collapse in small caches (found 11-27).** On stationary streams the hit rate of ours halves partway through the
    run in the smallest memory-full cells (final, both seeds): MedRAG 100K 0.01% 0.40 -> 0.23 (near query 62K), 0.03% 0.57 -> 0.40,
    LAION 0.3% 0.24 -> 0.10 (near 85K), TriviaQA 0.6 0.3% 0.14 -> 0.07, 1% 0.22 -> 0.10, 3% 0.28 -> 0.13. Each time the entry count
    drops by about 2/3 within a few batches while memory stays full (fewer, larger entries), and the cache's own oracle hit rate on
    new queries drops too, so maintenance makes the cache worse. Not the admission policy (final_noadmit collapses the same way).
    Older policies did not collapse in these cells: final_patch (marginal values on both sides), final_exchange (before split credit),
    final_R128 (balls of at most 100 vectors). First diagnosis (MedRAG 0.01%, current core): the warm-up cache left unchanged holds
    0.38-0.44 all run (the stream is stationary for the cache, maintenance adds nothing there); the maintained cache replaces 60-90
    of ~420 entries in EVERY batch of 1,000 queries before it collapses.
    Diagnosis rounds 1-2 (`diag_pop_jobs.py`, `results/diag_pop`, current core, whole-stream hit rate, seed 0 unless noted):

    | cell | split credit (default) | warm-up cache frozen | full credit | kcal | split ids | marginal both sides |
    |---|---|---|---|---|---|---|
    | MedRAG 0.01% (s0 / s1) | 35.9 / 39.2 (s0 collapses at 91K) | 40.6 / 39.7 | 40.4 / 39.7 | 40.4 | 40.9 | 37.9 / 37.4 |
    | MedRAG 0.03% (s0 / s1) | 58.2 / 57.5 | 57.9 / 57.0 | 58.4 / 57.6 | | | 52.4 / 53.1 |
    | LAION 0.3% | 24.6 (dip to 19 at 71-81K) | 21.7 | 25.3 | 25.7 | 24.1 | 21.9 |
    | TriviaQA 0.6 0.3% | 12.3 (entries 1,096 -> 684) | 12.5 | running | 14.9 | 14.8 | 12.9 |

    With the current core the collapse is rarer than in `final` (old core) but still happens (MedRAG 0.01% s0), and split credit
    is never better than full credit. Mechanism (hypothesis, consistent with the data): an incumbent's split credit undercounts what
    removing it loses when its vectors are shared (a hit served from 10 vectors of which 5 are shared with one other entry counts
    0.75, but removing the entry leaves 5 of the 10 and loses the whole hit; full credit counts 1.0). The eviction order is credit per
    owned vector, and each eviction raises the neighbours' owned-vector count, which lowers their credit per owned vector under
    either credit (a cascade is possible in both); split credit makes overlapping entries look ~25% cheaper, so the cascade starts
    more easily. Instrumented rerun (`--og-diag`, MedRAG 0.01% seed 0, `diag_pop/.../{base,credfull}_diag_s0`): with split credit
    the churn grows steadily before the collapse (entries evicted per batch: 5-8 at 22-30K, 20-30 at 50K, 55-70 at 70-80K, 100-150
    at 88K+; up to 44 per batch had no credit at all, mostly entries added a batch or two earlier, whose credit covers only their few
    batches in the cache while candidates are valued on the full 20K window); the share of vectors held by more than one entry falls
    from 0.87 to 0.55 as entries drop from ~490 to ~170. With full credit the churn stays at 2-13 per batch all run, entries ~520,
    shared share 0.88, hit rate 40.3% vs 35.4%. So a second, separate bias: newly added entries are judged on less evidence (an
    age bias, as in LFU); full credit hides it by valuing established entries ~7x higher than split credit does.
    Test of the age bias (`--og-credit-age`: an entry cached for less than the 20K window is valued by the credit it earned plus its
    admission-time predicted gain for the part of the window it was not yet cached; same MedRAG 0.01% seed 0): split credit + age
    40.9%, ~1 eviction per batch all run, no collapse; full credit + age 40.8%; full credit alone 40.3%; split credit alone 35.4%
    (evictions per batch by quarter of the run: 8 / 22 / 52 / 110). So the age bias is the root cause and split credit amplifies it.
    RUNNING round 3: the whole headline with the current core,
    split vs full credit vs age-aware split credit, seeds 0 and 1 (`final_split/`, `final_credfull/`, `final_agesplit/`; slowest
    cells first: TriviaQA 0.6 at 3% takes ~10 h). Both candidates also on the four drift streams (`drift_v5/<w>/<stream>/
    {credfull,agesplit}[_debt]_s0`, queued after the debt runs). Decision needed from Jialin.
    First round-3 results (08:40, seed 0, hit % / last-quarter hit %; `sweep_table.py`): age-aware split credit is the best variant
    in every finished cell and fixes the collapse: TriviaQA 0.6 0.3% 9.1 -> 16.8, 1% 15 -> 27.3, 3% 22.0 -> 38.3 (baselines
    27-28%), 10% unchanged (57); MedRAG 0.01% 32-34 -> 40.9, 0.03% 52.8 -> 58.4, 0.1% 78.4 -> 80.1; LAION 0.3% 20.7 -> 26.7;
    TriviaQA 0.99 3% 70.7 -> 73.5; all with retention >= 0.9. Full credit is close but below it everywhere. The fixed runs are
    also 4-8x faster (TriviaQA 0.6 3%: ~1.3 h instead of ~10 h: the collapse made every batch's maintenance slow).
    Queued 11-27 08:50 so they are ready if Jialin adopts it (separate folders, nothing overwritten; `v6_jobs.py`): timed headline
    cells (`final_agesplit/<w>/b<b>/timed`), drift timed seed 0 + untimed seed 1 without / with the debt technique
    (`drift_v6_timed`, `drift_v6`), oracle (`drift_v6/<w>/oracle`), steady-state debt cost (`final_check_agesplit[_debt]`), shell
    burst data runs (`data_v6`).
    v6 results so far (seed 0): drift, hit % / true damage, current default -> age-aware, without / with the debt technique:
    TriviaQA shift 23.0/10 -> 33.2/15, with debt 32.0/4; LAION 35.2/108 -> 40.9/186, with debt 38.8/24; MedRAG 79.1/26 -> 82.8/22,
    with debt 81.0/8; SPACEV 16.4/4 -> 18.4/7, with debt 18.0/9. Steady state (six final_check cells), split / age / age + debt:
    MedRAG 0.1% 78.5 / 80.1 / 78.3; LAION 1% 38.9 / 43.4 / 40.5; SPACEV 0.6 1% 18.6 / 20.1 / 19.7, 10% 46.6 / 46.6 / 45.2;
    SPACEV 0.99 1% 56.0 / 56.4 / 55.4; TriviaQA 0.99 1% 64.6 / 66.9 / 65.6. So age-aware credit + the debt technique beats the
    current default's hit rate in most cells and adds the damage bound. Also queued: headline with age-aware credit + debt
    (`final_agesplit_debt`, seeds 0 / 1) and its timed runs (`final_agesplit/<w>/b<b>/timed_debt`).
    11:00: seed 1 of age-aware credit repeats seed 0 within 1 point in every finished cell (e.g. TriviaQA 0.6 1% 27.3 / 26.5, 3%
    38.3 / 38.1, MedRAG 0.01% 40.9 / 40.1, LAION 0.3% 26.7 / 26.1). With the debt technique added (seed 0, 10 cells so far) the
    headline costs 0-1.8 points, except MedRAG 0.3% (96.7 -> 93.5): one needless stop at query 92K (the measured debt crossed the
    stop line inside a batch while the true damage never exceeded 11), after which calibration restarts on few labels and serves
    less for the rest of the run (last quarter 89.9 vs 96.3). Served hits' retention there: mean 0.917, sd 0.161, 4.8% of hits at
    0.5 or below.

LATER: why LRU beats ours at TriviaQA 0.6 10% (memory full, entries 2.3x LRU's); audited hits in the score; a longer final phase in
the multishift stream; concurrent lookups (the replay has one cache thread).

## Key findings to keep (short)

- LRU beat ours at large caches because ours never admitted a miss without observed reuse, even into free memory; admitting into
  free memory closed the gap (SPACEV 0.6 10%: 32.8 -> 46.6%; LAION 10%: 58.3 -> 72.5%). Memory-full cells still favor LRU.
- Official QVCache cannot reach 0.9 with its default 16x8 regions in most cells; finer regions get there at low hit rates. Its first
  harness results (50-point PCA, async noise) are invalid.
- Aker's adaptive mode cannot reach 0.9 with its hard-coded initial threshold (min distance / 4); with it exposed it is about equal to
  or below Proximity+ (Proximity+ better in 19 of 28 cells). Reserve 0 matters (1-3 points).
- MedRAG 10K vs 100K hit rates differ because of the rewording LLM (top-10 overlap between rewordings 0.58 vs 0.36).
