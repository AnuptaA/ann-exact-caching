# Experiment status (12-02 19:30 UTC)

> **Final design.** The final evaluation uses `--preset final` (`simulations/approximate_hits/presets.py`): bytes memory
> accounting, native-precision pool, graph M 16, 30 shell balls, logistic model, `min_neff` 100, PQ shells (f 0.99), R = 100,
> K'max 50 and the miss-fetch rule. Rounds, publishing and the list of final rounds: `scripts/rounds/README.md` and
> `scripts/rounds/INDEX.md`. Text below that names v9 or `final_v9` describes the earlier handoff state and is kept as history.

What has run, what is running and what is left, with the result folders behind every paper figure. The design and its parameters
are in `DESIGN.md`; how to run things is in `README.md`; the dated history is `docs/eval_plan.md`.

All runs below use design v9 (`DESIGN.md`) unless noted. Paper figures: `paper_figs.py` (see `README.md`).

## Results behind the paper

In the paper (Overleaf), Section 8 (`sections/results.tex`, "Current Results") holds these figures and tables with the context
behind each; Section 7 (`sections/evaluation.tex`) is Anupta's evaluation plan. Figure files are `figures/eval_<name>.pdf`.

| Paper figure / table | What | Result folders (under `results/`) | Status |
|---|---|---|---|
| `eval_hitrate` | hit rate and recall of hits vs cache size, exact backend, T = 0.9, k = 10 | ours `final_v9/<w>/b<b>/headline_s{0,1}`; Aker / Proximity+ `final_aker` (tuned) and Aker's paper settings; QVCache `qvcache_det/<w>/b<b>/final.json` and `untuned.json` | done |
| `eval_latency` | composed mean latency in front of DiskANN (cache path timed, misses charged DiskANN's mean) | ours `final_v9/<w>/b<b>/timed` (links to `ef2auto_test/auto`); `final_aker/<w>/b<b>/{aker,prox}_timed`; QVCache `qvcache_det/<w>/b<b>/runs/timed_*`; DiskANN `timing_v6/<w>/backend_s50_lat.npy` | done |
| `eval_throughput` | closed-loop replay of the last 10000 queries, 16 clients, 8 DiskANN processes, 8 cache workers | `throughput/replay_v8w8_<w>_b<b>.json` (arm `ours_auto` = v9) | done; ReCal highest in 14 of 15 cells (exception TriviaQA 0.99 1%: ReCal's audits make it send more searches to DiskANN than QVCache) |
| `eval_pgvector` | composed latency in front of pgvector, 16 GB container (`aker` deployment) and data in memory (`host`) | `pg_v9`, `pgvector/` results, `pg_compose.py` | latency done (ReCal fastest in all 60 cells, incl. the `pg25` deployment); pgvector replays with 8 cache workers NOT run yet |
| `eval_lance` | composed latency in front of LanceDB on S3 (20 cells; ReCal's misses charged LanceDB's latency for its deeper query) | ours `lance_v9/<w>/<b>/timed`; `lance_aker`; `qvcache_det_lance`; LanceDB latency `timing_v6/<w>-lance` (`backend_s50_lat.npy`, `_k<R>.npy`); table `results/latest/lance_compose.md` | done; ReCal fastest in every SPACEV, LAION and MedRAG cell, but slower than LanceDB alone on TriviaQA 0.6 and behind the baselines on TriviaQA 0.99 (its 500-long miss query costs 2.7x a normal one; DESIGN.md open questions); live replays queued |
| `eval_backend_latency` | speedup vs backend latency per query, with markers for every measured backend | `plot_backend_sweep.py` inputs + `timing_v6/<w>-lance` (LanceDB) | done; LanceDB markers in |
| `eval_drift` | per batch hit rate, throughput, recall of hits through workload shifts | `drift_v9_timed/<w>/<stream>/` (+ `replay.json`, 8 workers), baselines `drift_base` | done (all four streams; in every arm's replay, at least 97.5% of the disk traffic was the replay's own) |
| `eval_updates` | informed data updates (burst at query 40000 / gradual): 11% of the database inserted next to the cold-start queries' answers, as many random vectors deleted | `data_v9/<w>/shell_{burst,gradual}`, baselines `data_base` | done |
| `tab:results-update-cost` | CPU time per insert / delete | `results/latest/update_cost.md` (`plot_update_cost.py`, `UPDATE_COST_VERSION=v9`) | done |
| `tab:results-shell-codes` | hit rate and vectors read per query, ReCal's own 4-bit shell codes vs DiskANN's PQ codes, six 1% cells | `pq_check/{pq85,pq99}` vs `final_agesplit/<w>/<b>/headline_s0` (the v6 design, exact backend, seed 0) | done on v6; not rerun on v9 |
| `eval_scaling` | hit rate vs database size (SPACEV prefixes 1M to 100M), cache 1% and 10% | `scale_v9`, `scale_aker`, `qvcache_det` scaling cells | hit rate done; timed runs (`scale_v8_timed_auto`) and replays (`throughput/replay_v8w8_scale_*`) done, latency / throughput figure not made |
| `eval_tsweep` | hit rate and recall vs T (0.8 to 0.95) | `tsweep_v9`, `tsweep_v9_s1`, `tsweep_aker` | hit rate done; timed (`tsweep_v8_timed_auto`) and replays (`replay_v8w8_tsweep_*`) done, figure not made |
| `eval_varyk` | hit rate and recall vs k (1, 5, 10, 100) | `varyk_v9`, `varyk_aker`, `qvcache_det_k100` | hit rate done; k = 1 / 5 replays done (`replay_v8w8_varyk15_*`); k = 100 replays wait for the QVCache re-time |
| (not in the paper) ablations | `DESIGN.md` table | `ablate_v9`, `ablate_v9_s1` | done (`results/latest/ablations_v9.md`) |

## Running now

On dev-dsk-jialind-1a; logs in `/tmp/mx/` (a symlink to `~/mx-state`) and `/dev/shm/lance-logs/`.

- `/tmp/mx/run_cpu_p6.sh`: re-times QVCache's three k = 100 cells on cores 28-31 (their first timed runs shared cores with other
  timed runs; old files kept as `*.shared_cores`). SPACEV and MedRAG done; TriviaQA was at 75000 of about 80000 queries at 18:40.
  Then its vector-fetch counts, then `K100_RETIMED.DONE`.
- `/tmp/mx/run_disk_p5.sh`: waits for `K100_RETIMED.DONE`, then the k = 100 DiskANN replays (`/tmp/mx/replay_p3k100.txt`).
- `/tmp/mx/run_lance_pipeline.sh`: the LanceDB timed runs (ours, Aker, Proximity+ done; QVCache 17 of 20 cells done at 19:10), then
  `LANCE_TIMED.DONE`, then `lance/lance_compose.py` -> `results/latest/lance_compose.md`.

- `/tmp/mx/run_lance_replays.sh` (started 19:55): waits for `LANCE_PIPELINE.DONE` and `DISK_P5.DONE` (no LanceDB replay while a
  DiskANN replay measures), then replays the 20 LanceDB cells one at a time (log `/tmp/mx/lance_replays.log`). Each LanceDB backend
  process first loads every IVF partition into its index cache, so all arms run on a warm cache. The AWS credentials it uses
  expire 12-03 07:22 UTC; it stops before a cell if less than 75 minutes remain (then re-vend and rerun it: finished cells are
  skipped).

## Left to do

1. LanceDB: when the replays are done, a LanceDB figure and the paper's LanceDB paragraph (now `[PENDING]`); composed latency
   table `results/latest/lance_compose.md` (written by the pipeline).
2. pgvector replays with 8 cache workers on a quiet machine (16 GB container and in memory, `pg_v9`).
3. Latency / throughput figures for the T sweep, vary k (after the k = 100 replays) and scaling (data exist, see the table).
4. The paper's introduction numbers ("up to 27x / 3.5x / 2.2x") are from older results.

## Backends

| Backend | Setup | Tuning | Notes |
|---|---|---|---|
| DiskANN (main) | diskannpy 0.7 disk index on the EBS data volume (~0.6 ms per random 4 KB read, <= ~15000 reads/s); PQ codes in memory | per workload, the search list / beam with the lowest latency at recall@10 >= 0.95 (`select_backend.py`, `results/backends/<w>/choice.json`); stored answers `backends/<w>/diskann.{json,npz}` | k = 100 has its own search list (`k_backend.py`, recall@100 >= 0.95); scaling prefixes `scale_backend.py` (R 64, L 100, PQ 32 x N / 1e9 GB) |
| pgvector | HNSW in PostgreSQL 16 in Docker; deployments `aker` (16 GB container, 128 kB shared buffers: the Aker paper's setting), `pg25` (4 GB shared buffers), `host` (data in memory) | ef_search ladder to recall@10 >= 0.95 (`pg_answers.py --ladder-from`) | mean latency (aker / host): SPACEV 0.99 15.7 / 6.6 ms, SPACEV 0.6 19.5 / 8.2, TriviaQA 0.99 6637 / 46.2, TriviaQA 0.6 8267 / 45.7, LAION 1036 / 25.0, MedRAG 826 / 8.4. Timed parts run with all other jobs paused (an in-memory search is 2.1 to 2.2x slower with CPU jobs on other cores); 16 GB cells drop their table from the host page cache first (`pg_evict.py`) |
| LanceDB on S3 | private bucket `s3://ann-cache-eval-lance-037323429501` (us-east-1; Block Public Access on, SSE-S3, no policy; anonymous access verified denied by `lance/lance_bucket.py verify`); IVF_PQ, vectors zero-padded to a multiple of 16 dimensions; PQ bytes per vector nearest our DiskANN PQ (SPACEV 28, LAION 256, MedRAG 196, TriviaQA 392); default partitions; 12 GiB index cache | lowest mean single-client latency with recall@10 >= 0.95 on a probe, laddered up if the full set falls below: SPACEV nprobes 256 / refine 10 (0.962), TriviaQA 256 / 2 (0.955), LAION 512 / 2 (0.962), MedRAG 128 / 5 (0.968) | ReCal's miss query: limit R with refine max(1, ceil(10 refine / R)); recall of these deep lists is lower than DiskANN's (SPACEV recall@100 0.63: IVF_PQ re-ranks only the top limit x refine of its PQ ranking). SPACEV latency 99 ms per query (p50 84). Scripts: `lance/` |
| Amazon S3 Vectors (dropped 12-02) | | no setting trades latency for recall: CreateIndex takes only data type, dimension, metric, metadata, encryption, tags; QueryVectors only topK, filter, query mode | recall@10 0.59 to 0.85 on our workloads, and its misses happen in candidate generation (the true top 10 is in its top 100 only 0.60 to 0.86 of the time). A cache that returns closer vectors would be counted wrong, so we replaced it with LanceDB. Bucket and indexes deleted (cost about $71) |

## Machine and scheduling rules

- Intel Xeon Platinum 8488C, 48 cores / 96 vCPUs (vCPU i and i+48 share a core), 371 GB RAM, EBS data volume.
- A DiskANN replay drives the EBS volume at its limit: nothing else may read the disk during one (each replay records the share of
  disk traffic that was its own, `backend_share`; rerun an arm if it is below 0.9). Never SIGSTOP a DiskANN process (its AIO
  aborts on resume).
- Timed runs: pinned to disjoint 4-core blocks (`/tmp/mx/run_ordered2.py --blocks`), one runner per core set, never during a
  `quiet_tp.sh` window. QVCache runs in Docker with `--cpuset-cpus` (invisible to the block runner: keep its cores outside the
  runner's blocks).
- Long jobs: `setsid nohup ... &`; chain scripts wait on `/tmp/mx/*.DONE` flags; job lists skip runs whose output has a `DONE` file.
