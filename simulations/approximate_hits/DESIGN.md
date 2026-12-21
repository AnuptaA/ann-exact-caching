# ReCal design (v9): every parameter, default, ablation and design decision

> **Final design.** The final evaluation uses `--preset final` (`simulations/approximate_hits/presets.py`): bytes memory
> accounting, native-precision pool, graph M 16, 30 shell balls, logistic model, `min_neff` 100, PQ shells (f 0.99), R = 100,
> K'max 50 and the miss-fetch rule. Rounds, publishing and the list of final rounds: `scripts/rounds/README.md` and
> `scripts/rounds/INDEX.md`. Text below that names v9 or `final_v9` describes the earlier handoff state and is kept as history.

This file is the companion of Section 4 ("ReCal Design") of the paper draft. Section 4 describes the mechanisms in general terms
and leaves out every constant; this file lists each value, what it does, and the experiment or reason behind it. It also records
which parts are on or off by default (with the ablation results), the design questions we resolved and how, and the open ones.

Current version: **v9 = v8 + the automatic serving search list** (adopted 12-01). Status of the experiments: `STATUS.md`.
Full history with every number: `docs/eval_plan.md` (newest first) and `docs/approximate_cache_hits_context.md` (the long log;
"doc 9xx" below refers to its sections).

## Where the code is

| Part | File |
|---|---|
| Simulator and the whole policy (cold start, calibration, audits, exchange, damage budget, data updates) | `online_sim.py` (`Sim`, `--method ogreedy --cache-impl core`) |
| Cache state in the C++ core: balls, shells, features, two HNSW indexes, exact-repeat hash | `core_cache.py` (`CoreCache`), `cachecore/cachecore.cpp` |
| Threshold selection (weighted normal bound, fixed order) | `threshold_selection.py` (`threshold_grid`, `select_weighted`) |
| Noise-scaled damage budget | `online_sim.py` (`debt_auto_budget`, rule `var`) |
| Deciding search list (ef1), chosen on the cold-start cache | `tune_core.py` (run per cell, outside the simulator; see "Implementation notes") |
| Job lines of the v9 runs | `final_jobs.py` (v6 layout), `v9_jobs.py` (reruns every v8 run with the v9 change), `rerun_cmd.py` |

Every result JSON records its full argument list under `args`; `rerun_cmd.py RESULT.json --set k=v ...` prints the command that
reproduces a run. The command-line defaults of `online_sim.py` are NOT the v9 defaults (baseline and old runs share the
simulator); the v9 values below are passed explicitly by the job generators.

## Parameters of v9

Values are those of the v9 runs (`results/final_v9/<workload>/b<budget>/headline_s<seed>/ogreedy.json`, key `args`).

### Targets

| Parameter | Flag | Value | Notes |
|---|---|---|---|
| top-K | `--k` | 10 | vary-k runs: 1, 5, 100 |
| recall target T | `--target` | 0.9 | T-sweep runs: 0.8, 0.85, 0.95 |
| confidence 1 - delta | `--delta` | 0.05 | one-sided |
| label | `--label served` | recall of the answer the cache would serve | with an exact backend this equals the share of the backend's top-K that is cached |

### Cold start

| Parameter | Flag | Value | Why |
|---|---|---|---|
| length | `--warmup` (default) | min(20000, stream length / 5), i.e. 19970 to 20000 | a fifth of every stream; 2000 to 5000 calibration labels already come within 0.5 points of 20000 |
| split | `warmup()` in `online_sim.py` | random 1/5 candidates, 2/5 scoring, 1/5 model fit, 1/5 calibration | disjoint parts: the entries are chosen to serve the scoring queries, so a model or threshold fit on them overestimates recall; candidates disjoint from scoring queries, else greedy picks balls that only serve themselves (pitfalls found in round 2) |
| search lists | see "Search lists" | chosen on the cold-start cache, before any label | labels must be measured on the answers that are served |

### Entries (balls)

| Parameter | Flag | Value | Why |
|---|---|---|---|
| deep list R (answer list requested on every miss) | `--R` | DiskANN's tuned search list L, capped: SPACEV 100, LAION 128, MedRAG 128, TriviaQA 500 | `final_jobs.py`: R = min(128, L), TriviaQA min(500, L). A graph index already ranks L candidates, so a list of length <= L costs no extra search. On SPACEV (L = 100), R = 128 forced L = 128 on every miss (1.17 searches' worth); R = 100 (balls up to 50) gave 32.9 instead of 37.5% hits in one cell but a higher speedup (disk model 1.42x vs 1.31x) |
| ball sizes K' | (fixed menu) | {10, 20, 50, 100, 200, 500} up to the largest size | geometric menu; at k = 1 and 5 the 1-2-5 series from k to 500 (`--ball-k-series`, vary-k runs): MedRAG 0.1% k = 1 77.6 / 66.9 -> 95.5 / 95.7% once the budget stopped needless stops |
| largest ball K'max | `--max-ball-k` | the largest menu size below R, so that a ball keeps a shell beyond it: SPACEV (R = 100) 50, LAION / MedRAG (R = 128) 100; with R >= 500 up to 500 (TriviaQA, whose largest balls then have no shell) | a fixed rule (`final_jobs.py`, `vary_k_jobs.py`), not ablated as a rule (an open question below). Large balls matter: entries of only 20 vectors lose 2.8 points (ablation) |
| vector storage | | float32, once per vector, shared by all entries | overlapping entries share memory |

### Shells

| Parameter | Flag | Value | Why |
|---|---|---|---|
| shell | | ranks K'+1 to R of the entry's answer list | describes what is missing just outside the ball |
| sample codes, exact-backend and pgvector runs | `--core-shell-code sq --bits 4 --shell-range robust` | own 4-bit scalar codes, range per dimension = 1st to 99th percentile | 8 and 4 bits equal uncompressed vectors; 2 bits lose 0 to 2 points (TriviaQA up to 6 at 1%) |
| sample codes, DiskANN-backed runs | `--core-shell-code pq --core-pq-dir ...` | DiskANN's in-memory PQ codes; a sample costs a 4-byte ID | PQ check (`pq_check_jobs.py` -> `results/pq_check`, the six 1% cells, exact backend, the v6 design, seed 0; paper `tab:results-shell-codes`): hit rate +1.2 to +5.0 points (TriviaQA 0.6 27.3 -> 32.3%), recall of hits unchanged, vectors read per query cut to about a quarter (SPACEV 0.6 15.4 -> 3.7), because new samples need no reads. With own codes p was only 0.26 to 0.35 on TriviaQA and MedRAG (769-d codes are large); with PQ codes p = 1 everywhere. Not rerun on v9 |
| balls' share of M | `--f` | 0.85 with own codes, 0.99 with PQ codes | budget-split study (`eval_shell_budget.py`): when the sample pays, the best split gives it 15 to 30% of memory, and a split chosen on held-out queries was within 0.3 points of the best. v9 uses a fixed 15% for every workload, the low end of that range |
| sampling rate p | (set by `set_p_to_fill`) | largest p <= 1 at which balls and samples fit in M | set at the cold start, after database changes when memory exceeds M, and after the post-update eviction; NOT after the per-batch exchange, which instead trims entries when memory exceeds the limit (`online_sim.py` `_ogreedy_step`); the intruder count divides by p |

### Features and model

| Parameter | Flag | Value | Why |
|---|---|---|---|
| ball finder | `--core-ball-mode fit-m --core-ball-m 64 --core-ball-ef 64` | the best-fitting balls among the 64 entries with the nearest centers (graph over the centers, search list 64) | speed: a fit is computed for 64 entries instead of all of them |
| ball features | (`N_BALLS` = 3) | offset d(q,c)/r and size nr/r of the 3 best-fitting balls: 6 features | more than 3 balls adds <= 1 point (`eval_core.py` grid) |
| intruder feature | `--shell-scope balls --shell-balls 10` | shell samples of the 10 best-fitting balls closer to q than nr and not cached, divided by p | the earlier model's 8 shell features add about 1 point over this one count; dropped for simplicity (Jialin) |
| model | | logistic regression with soft labels on the 7 features, fit once on the cold-start fit split | GBT, monotone GBT, ridge and logistic tie within noise; no evidence of interactions |
| small caches | `--core-ball-scan-below 1000` | scan all centers exactly when the cache has <= 1000 entries | speed only |

### Calibration and audits

| Parameter | Flag | Value | Why |
|---|---|---|---|
| batch | `--batch` | 1000 queries | lambda, cache and audit rate fixed within a batch; an arbitrary simulation choice |
| calibration window W | `--cal-span` | 20000 queries (labels measured at serve time, `--cal-labels serve`) | the same window values candidates and entries (`--og-span 0` = W) |
| threshold grid | `threshold_grid` | 100 quantiles of the calibration window's scores (rebuilt every batch), strict to lenient | the fit split only gives the walk's start |
| walk start | `--start fit` | the most certifiable threshold of the fit split; stricter ones are skipped | the fit split is disjoint from the calibration labels, so the order stays fixed before the labels are seen (doc 9p) |
| bound | `select_weighted` | weighted mean recall minus z(1 - delta) standard errors (ratio estimator, inverse-probability weights: misses 1, audited hits 1/a), fixed-sequence test, stop at the first failure | fixed-sequence testing needs no multiplicity correction |
| audit rate a | `--audit-rate 0.1 --audit-target 30` | a = clip(30 / hits of the previous batch, 0.1, 1) | the detector study found adaptive auditing the biggest lever (SPACEV, full shift: detection 2 -> 99% at 9 -> 17 audits per 1000 queries) |

### Damage budget

| Parameter | Flag | Value | Why |
|---|---|---|---|
| debt | `--debt-budget 60 --debt-auto` | each audited hit adds (T - recall)/a, floored at 0 | unbiased estimate of the shortfall of the 1/a hits it stands for |
| aim | `--debt-max-aim 0.99` | calibration target T + (0.99 - T) debt / B | the threshold tightens before damage accumulates |
| stop | | when debt >= B - T/a_min (a_min = 0.1, so T/a_min = 9): the rest of the batch is not served, then one batch with no hits, recalibration and repopulation on queries after the stop, debt 0, budget re-measured | no charge exceeds T/a_min, so the debt never exceeds B |
| budget rule | `--debt-auto-rule var --debt-ref-sd 0.163` | B = 9 + 51 (s / 0.163)^2, clamped to [18, 540] = [2, 60] x T/a_min; s = spread of the recall of the would-be hits in the calibration labels, measured once >= 200 of them exist, after the cold start and after each stop | 0.163 is the median s over the k = 10 headline cells, where B = 60. B = 60 was the smallest budget at which noise alone causes at most about 2 stops per 100000 queries in simulation while a drop of recall to 0.6 is stopped within 2 batches. At k = 1, s is 1.6 to 1.8 times larger and B comes out at 140 to 170; with B fixed at 60, MedRAG at k = 1 stopped 4 to 6 times per run although the true damage at each stop was only 7 to 13 |
| rejected budget rule | `--debt-auto-rule cusum` | Siegmund's CUSUM run-length formula | depends on the labels' thin, noisy margin above T (0.007 to 0.025) and gave k = 10 budgets of 53 to 159 |

### Population (exchange after every batch)

| Parameter | Flag | Value | Why |
|---|---|---|---|
| mode | `--og-repop exchange` | per-batch exchange of the batch's candidates against current entries | rebuilds from empty and windowed patches were tried and dropped (doc 9aw) |
| candidates | `--no-og-cand-audits` | the batch's misses (every ball size) and current entries grown to a larger size; kept as vector IDs | audited hits as candidates: -0.7 to +0.7 points, within seed noise, dropped 11-27 |
| candidate value | | hits added on the misses of the last W queries (prefix rule), scaled by served / servable hits, per vector added | |
| entry value | `--og-credit-mode split --og-credit-age` | hits served over the last W queries, each served vector 1/K split among its holders; entries younger than W also get their admission-time predicted value for the part of the window before they were cached | without the age credit, churn grew until small caches lost about half their hit rate (11-27) |
| eviction | `--og-evict utility` | lowest value per freed vector (vectors no other entry holds), only while below the candidate's value | |
| free memory | `--og-admit-all 20 --og-admit-noevict` | every unchosen miss enters as a ball of 2k vectors (20 at k = 10) while memory is free; never evicts for it | SPACEV 0.6 10% 32.8 -> 46.6%, LAION 10% 58.3 -> 72.5% (`results/lru_dive`) |

### Search lists and serving

| Parameter | Flag | Value | Why |
|---|---|---|---|
| deciding search (stage 1: kNN over the cached vectors for nr) | `--core-ef1` | per cell, from `tune_core.py`: halve from 512 while hit decisions agree with an exact search on >= 99% of the last cold-start queries and the hit rate moves <= 0.005 at every cutoff. Values: SPACEV 16 to 64, LAION 128 to 256, TriviaQA 64, MedRAG 16; the scaling runs 16 / 32 | the shortest list that does not change decisions |
| serving search (stage 2: kNN over the cached vectors for a hit's answer) | `--core-ef2 2048 --core-ef2-auto 0.99 --core-ef2-auto-n 200 --core-ef2-auto-every 10` | the shortest list on the ladder 16, 32, ..., 2048 whose answers share >= 99% of their results with an exact search over the cache, measured on 200 queries at the end of the cold start (before any label) and every 10 batches | v9 change. Against v8's per-cell offline ef2 on all 20 timed cells: hit rate -0.5 to +0.6 points, speedup ratio geometric mean 1.012 (17 of 20 within 3%; LAION 10% 1.63 -> 1.89x, MedRAG 0.3% 6.94 -> 7.63x). TriviaQA 10% reaches only 0.975 to 0.981 at 2048 and stays there |
| exact repeats | `--core-repeat-fast` | a query equal to a center gets the entry's first K vectors after a hash lookup; scored above every threshold | speed (doc 9ak) |
| graph inserts | `--core-insert-ef 200` | efConstruction of incremental inserts | |
| rejected: union serving | `--core-serve-balls N` | serve from the union of the 3 / 10 best balls | lost 4 to 29 points of hit rate (LAION 10% 72.5 -> 43.5 / 48.1) |
| rejected: certified serving | `--core-serve-cert` | serve exactly from a covering ball | covering balls are rare (4.8 to 8.6% of hits at 10% caches), so it was built and tested but not run |

### Optional parts

| Parameter | Flag | Value | Why |
|---|---|---|---|
| mini cache | `--mini-cache-share` | 0 (off); the ablation uses 0.02 of M | exact repeats of recent misses; helps bursty real logs, not our workloads (ablation -0.5 points) |

### Data updates (informed)

- Every insert and delete reaches the cache. Entries change in place: a ball keeps its K' nearest present vectors (an insert inside
  the ball shrinks its radius; a delete lets in the next vector of its answer list); shells and samples change the same way.
- After a batch of updates, least recently used entries are evicted until the balls fit their share of M again; p is re-set to fill.
- No known-change hold (dropped 11-28 evening): the damage budget alone covers data changes. Without the hold, the largest true
  damage was 35.5 (TriviaQA burst), below B, at +0.6 to 0.8 points of hit rate.

### Options beyond v9 (defaults reproduce v9)

| Flag | Values | What changes |
|---|---|---|
| `--preset` | `v9` | sets every flag that no job generator sets |
| `--model` | `logistic` (v9), `linear` | linear: least squares on the 7 features, prediction clipped to [0, 1]; timed lookups use the unclipped score |
| `--refit` | `none` (v9), `after-stop`, `every:N` | refit the model on the calibration window (features kept from serve time); not with timed runs |
| `--min-neff` | 0 (v9) | thresholds with n_eff below this are passed over, never failed; n_eff at the chosen lambda is logged every batch |
| `--memory-accounting` | `v9`, `bytes` | bytes: M in bytes; charges cached vectors at the pool dtype, shell samples, centers, member lists, radii and sizes, stored answer lists, both graphs (measured), the repeat hash and the model. Aux state stays outside M and is logged in bytes |
| `--pool-dtype`, `--graph-m`, `--center-graph-m` | float32, 32, 16 (v9) | pool dtype (native needs bytes accounting) and hnswlib M of the two graphs |
| `--delete-rule` | `oracle` (v9), `shrink`, `refill`, `requery` | what a delete does; non-oracle rules keep each entry's stored answer list and need the core. Reads and searches are in `cost` (`delete_reads`, `delete_searches`). A grown entry is re-created from the backend rank without a counted search |
| `--insert-check` | `linear` (v9), `center-hnsw` | how an insert finds its entries; center-hnsw needs a non-oracle delete rule and `fit-m`. Counts distance checks plus an estimate of the graph's (ef x 2 x M per insert) |
| `--exchange-read-cost`, `--exchange-read-weight` | 0, 1.0 (v9) | 1: a candidate joins only if its gain per backend read exceeds the weight |

Per batch the log also holds `n_eff`, `lambda_next`, `ex_added`, `ex_evicted`, `ex_vectors_read`, `ex_wall_s`, `aux_bytes` and, with
bytes accounting, `charged_bytes` by component.

## On or off by default: the ablations

Each row switches one part of the v9 default off (or on) on the six T-sweep cells (1% caches; MedRAG-Zipf 0.1%), exact backend,
k = 10, T = 0.9, mean of seeds 0 and 1 against the default's two seeds. Hit-rate change in points; in brackets the lower seed's
recall of hits. `analyze_ablations.py --version v9` -> `results/latest/ablations_v9.md` (v8: `results/latest/ablations.md`).

| Ablation | SPACEV 0.6 | SPACEV 0.99 | LAION | TriviaQA 0.6 | TriviaQA 0.99 | MedRAG 0.1% | Mean | Default |
|---|---|---|---|---|---|---|---|---|
| v9 default: hit % (recall) | 19.9 (0.917) | 55.9 (0.918) | 41.1 (0.920) | 26.3 (0.916) | 66.3 (0.919) | 77.8 (0.914) | | |
| mini cache on (2% of M) | -0.2 | -0.2 | -1.0 | -0.5 | -0.0 | -1.1 | -0.50 | off |
| damage budget off (v7 runs) | +0.2 (0.915) | +0.9 (0.911) | +2.1 (0.912) | +0.4 (0.911) | +1.0 (0.912) | +1.9 (0.907) | +1.09 | on: it costs about a point but gives the bounded-damage promise |
| no admission into free memory | +0.1 | -0.0 | -0.2 | -0.1 | +0.1 | -0.9 | -0.18 | on (large gains at 10% caches, above) |
| no shell sample | +0.8 | -0.0 | -3.5 | -4.3 | +0.8 | -0.8 | -1.19 | on |
| entries of 20 vectors only | -1.2 | -1.7 | -4.5 | -3.5 | -5.3 | -0.5 | -2.79 | larger balls on |
| no recalibration | -0.4 (0.919) | -0.7 (0.904) | -2.2 (0.928) | -0.1 (0.906) | -1.9 (0.906) | -0.2 (0.908) | -0.91 | on |

Notes: the damage budget is the only part whose removal raises the hit rate; it stays on because it is what bounds the harm after a
change (drift and data-update runs). Without recalibration the recall of hits stays above T on these stationary streams but falls
below it after shifts. The shell sample hurts slightly where hits are mostly repeats (SPACEV 0.6, TriviaQA 0.99) and helps most on
LAION and TriviaQA 0.6.

## Resolved design questions

| Question | Decision | Evidence |
|---|---|---|
| Recall model | logistic regression on 7 features (3 balls x offset, size + intruder count) | GBT and the 20-feature model tie within noise; the 20-feature model's extra features add about 1 point |
| Shell memory | fixed share (15% of M with own codes) | the held-out choice of split was within 0.3 points of the best; one rule for all workloads |
| Shell codes in DiskANN runs | DiskANN's PQ codes | higher hit rate and fewer re-reads (above) |
| Detecting drift | damage budget (debt) instead of the score / retention / hit-rate detectors, the size rule and the zero-risk hold (11-27) | the bound holds whatever the change; the detectors fired on harmless shifts or were sample-size limited (detector study, memory notes) |
| Budget size | noise-scaled (rule `var`), adopted 11-28 as v8 | fixed 60 stopped MedRAG at k = 1 4 to 6 times per run; the scaled budget removed every needless stop (k = 1: 142 to 168) with recall of hits >= 0.914 everywhere |
| Known-change hold for data updates | dropped (11-28) | debt alone kept the true damage below the budget in both seeds |
| Population | per-batch exchange, split credit, age-aware credit (11-27) | the age credit fixed the collapse of small caches |
| Candidates | misses only | audited-hit candidates gave -0.7 to +0.7 points |
| Free memory | admit every miss as a small ball, never evict for it | +13.8 points on SPACEV 0.6 10%, +14.2 on LAION 10% |
| Serving | stage-2 HNSW over all cached vectors, automatic search list (v9, 12-01) | union serving and certified serving rejected (above) |
| Mini cache | off by default, described as optional | -0.24 (v8) / -0.50 (v9) points |
| Replays | 8 cache workers per system (11-30) | identical QPS with 1 and 8 workers where the cache is not the bottleneck; with one thread the cache path capped QPS on pgvector in memory |
| Metric | ID overlap with the backend's top-K (recall relative to the backend) | a distance-based label was considered for S3 Vectors and rejected with it (12-02) |
| Backends | DiskANN (main), pgvector (16 GB container is the main setting; in memory is the hardest case), LanceDB on S3 | Amazon S3 Vectors dropped 12-02: no recall or effort setting, recall@10 0.59 to 0.85, misses in candidate generation (STATUS.md) |
| LanceDB deep list | limit R with refine max(1, ceil(10 refine / R)), so the re-ranked pool is max(10 refine, R) (12-02, option (a)) | the same effort as a client's query; the tuned refine at limit R gives recall@100 0.96 but 394 ms per miss |
| Baselines | Aker, Proximity+ and QVCache from the authors' code, tuned per cell (best hit rate with recall of hits >= T - 0.01); no LRU baseline; QVCache not run on data updates (it has no update handling) | |

## Open design questions

- **Transfer of the recall model.** The model is trained once per workload at cold start. Within a workload, a model fit on one
  cache with lambda recalibrated on another is within about 1 point of a native model, and the k = 10 model with lambda per k
  matches per-k models within about 1 point. Whether one model trained on one workload serves another is untested.
- **Mixed-k streams.** All streams have one K. A stream with several K (one cache, a lambda per K, which K' to cache) is untested.
  Calibrating per K needs no extra backend calls if the backend answers at the largest K.
- **Deciding search list inside the cold start.** `tune_core.py` applies the agreement rule per cell on the saved cold-start cache,
  outside the simulator; runs without a tuned cell reuse the value of a tuned cell of the same workload. The rule needs only
  cold-start data, so it can move into the cold start like the serving list (the paper describes it that way).
- **Largest ball and R, and the cost of a deep list.** The K'max rule (the largest menu size below R) and the caps on R (128; 500
  for TriviaQA) are fixed rules, not studied as rules. They assume that the backend returns its top R at little extra cost, which
  holds for graph indexes (R <= the search list) but not for LanceDB on S3: its deeper query re-ranks R full vectors read from S3,
  so on TriviaQA (R = 500) every miss of ReCal costs 2.7x a normal query (300 vs 111 ms) and ReCal is slower than LanceDB alone
  at Zipf 0.6 (0.50x / 0.90x) and behind the baselines at Zipf 0.99 (`results/latest/lance_compose.md`). Two options, neither run:
  (a) answer the miss with the backend's normal query and fetch the deep list in the background (it is only needed for candidates
  at the batch's end; recomposed from the same runs, ReCal would then beat every baseline in all four TriviaQA cells: 1.32x /
  2.17x / 2.69x / 4.67x, at the price of extra background S3 reads), or (b) choose R by the backend's cost of a deep list.
  LanceDB's deep lists are also less accurate (recall@100 0.63 on SPACEV), and LanceDB keeps PQ codes in memory that ReCal could
  reuse as shell samples (not done: the LanceDB runs use ReCal's own 4-bit codes).
- **Ball-overlap feature** (parked): heavy overlap among the best-fitting balls makes the model pessimistic.
- **An invariant score.** No feature variant made a frozen lambda transfer across sampling rates p; per-state recalibration stays
  necessary (it is cheap).

## Implementation notes

- The C++ core must be built for `.venv-core` (`sh cachecore/build.sh`); every `--cache-impl core` run uses `.venv-core` with
  `PYTHONPATH=.` (environments: `README.md`, "Setup").
- Timed runs (`--timing-every 1 --timing-compose <backend latency .npy>`) record every query's cache-path time; composed latency
  charges every miss the backend's mean measured latency. Cache paths are timed on pinned cores with no other job on them.
