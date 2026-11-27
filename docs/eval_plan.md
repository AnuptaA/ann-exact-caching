# Evaluation plan (paper eval section)

Living checklist of the experiments the paper needs, their status, and the decisions behind them. Update it when an experiment
starts, finishes, or a decision changes. Details and history: `docs/approximate_cache_hits_context.md`.

Last updated: 2026-11-27 05:20 UTC (overnight run).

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
   - Aker / Proximity+ timed at the new tuned settings: TODO.
   - MedRAG 100K DiskANN timing: TODO (uses the 10K workload's backend timing for now).
3. **Throughput** (closed-loop replay, 16 clients, 8 DiskANN processes; audits as background searches; vector re-reads).
   - TODO after 2 (`final_replay_jobs.py`; quiet machine; `quiet_tp.sh`). Arms: DiskANN alone, ours, QVCache, Aker, Proximity+,
     DiskANN with equal-memory node cache.
   - TODO: maintenance CPU (repopulation, calibration, update application) in the replay as background work.
4. **Workload drift** (SPACEV multishift, TriviaQA / LAION / MedRAG 100K shift; per-batch hit rate, latency, throughput, retention;
   oracle line = same policy on a stationary stream of each phase's mix).
   - Old alarm variants: DONE (`drift_v4_timed`, `drift_v4` oracle).
   - Debt technique vs per-batch recalibration only vs old zero-risk alarm, current core: RUNNING (`drift_v5_timed` seed 0,
     `drift_v5` seed 1; `debt_jobs.py`).
   - Baselines on the same drift streams (same cache size, warm-up, DiskANN answers; settings tuned on the stationary trace):
     Aker, Proximity+ (`drift_base/<w>/<stream>/{aker,prox}.json`) and QVCache (`drift_base/<w>/<stream>/qvcache/`): RUNNING 11-27
     (`drift_baselines.py`).
   - TODO: per-batch throughput replays (`chain_drift_replay.sh`), drift figure (`plot_drift_grid.py` -> `results/latest/drift.png`).
5. **Data updates** (informed; burst and gradual; SPACEV and TriviaQA Zipf 0.6 at 1%).
   - Harmful case found: "shell" burst (ranks 11-100 of every warm-up query inserted, 11% of the DB): retention 0.89 with a frozen
     threshold, ~3 bad batches with per-batch recalibration, none with a known-change hold. Benign: targeted, outside.
   - Debt technique on burst + gradual (+ benign checks): RUNNING (`data_v5`).
   - Update cost: measured (in-place updates: 2.2M events in 77 s; DiskANN in-memory insert 0.3-1.0 ms each). TODO: report per
     event and per batch for gradual updates.
6. **Steady-state cost of the debt technique:** RUNNING (`final_check_debt` vs `final_check`, six cells).
7. **MedRAG 100K vs 10K:** DONE (ours, QVCache, Aker; the difference is the rewording LLM, see Scope).
8. **Postgres / pgvector latency and throughput** (as in the Aker paper): TODO. Aker's repo has docker scaffolding (PG 16.2 +
   pgvector 0.8.0, Aker-integrated images); QVCache has a pgvector backend. Arms: vanilla pgvector, Aker and Proximity+ (server
   side), ours and QVCache (client side), equal-memory shared_buffers. DiskANN stays the backend of the microbenchmarks.
9. **Scaling with dataset size** (disk approved): TODO. SPACEV subsets 1M / 3M / 10M (cheap), then a 30-100M point (first N vectors
   of SPACEV1B). Fixed cache fraction and fixed absolute cache size.
10. **Vary k** (1, 5, 10, 20, 50, 100): TODO. SPACEV / TriviaQA at 1% and 10%, MedRAG 100K at 0.1%; DiskANN search list per k;
    baselines retuned per k (QVCache initializes thresholds only for k in {1, 5, 10, 100}).
11. **Sweep of the target T** (e.g. 0.8, 0.85, 0.9, 0.95): TODO; baselines retuned per T.
12. **Ablations:** TODO. Mini cache, shell sample, number of best-fit balls, admission into free memory, intruder estimate vs raw
    count, continuous greedy vs fixed entry size, debt technique on / off.
13. **Measure the spread of served hits' retention** (for sizing the debt budget; the logs only have all-query histograms): TODO.
14. **Population collapse in small caches (found 11-27).** On stationary streams the hit rate of ours halves partway through the
    run in the smallest memory-full cells (final, both seeds): MedRAG 100K 0.01% 0.40 -> 0.23 (near query 62K), 0.03% 0.57 -> 0.40,
    LAION 0.3% 0.24 -> 0.10 (near 85K), TriviaQA 0.6 0.3% 0.14 -> 0.07, 1% 0.22 -> 0.10, 3% 0.28 -> 0.13. Each time the entry count
    drops by about 2/3 within a few batches while memory stays full (fewer, larger entries), and the cache's own oracle hit rate on
    new queries drops too, so maintenance makes the cache worse. Not the admission policy (final_noadmit collapses the same way).
    Older policies did not collapse in these cells: final_patch (marginal values on both sides), final_exchange (before split credit),
    final_R128 (balls of at most 100 vectors). First diagnosis (MedRAG 0.01%, current core): the warm-up cache left unchanged holds
    0.38-0.44 all run (the stream is stationary for the cache, maintenance adds nothing there); the maintained cache replaces 60-90
    of ~420 entries in EVERY batch of 1,000 queries before it collapses. RUNNING: `diag_pop_jobs.py` rounds 1-2 (`results/diag_pop`):
    freeze, split, kcal, full credit, marginal (same measure both sides), threshold frozen; MedRAG 0.01 / 0.03%, LAION 0.3%,
    TriviaQA 0.6 0.3%; seeds 0-1 on MedRAG. Decision needed from Jialin once the diagnosis is in.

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
