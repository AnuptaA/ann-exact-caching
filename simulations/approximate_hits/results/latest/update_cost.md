Cost per database update (µs of CPU time; ours: summed over its threads; Aker, Proximity+ and DiskANN: one thread). Ours: updating the entries (per changed vector) + finding the entries an insert touches (per insert).

| | SPACEV insert | SPACEV delete | TriviaQA insert | TriviaQA delete |
|---|---|---|---|---|
| DiskANN index | 1,150 | 7,388 (7 mark + 7,381 consolidation) | 5,249 | 22,954 (8 mark + 22,946 consolidation) |
| Ours (burst) | 115 (32 + 83) | 32 | 355 (263 + 92) | 263 |
| Ours (gradual) | 212 (119 + 93) | 119 | 412 (276 + 135) | 276 |
| Aker (burst) | 25.4 | 1.1 | 75.8 | 1.1 |
| Aker Δ10 (burst) | 35.7 | 1.0 | 85.5 | 1.1 |
| Proximity+ (burst) | 0.8 | 1.0 | 4.1 | 1.7 |
| Aker (gradual) | 46.8 | 1.6 | 83.3 | 1.7 |
| Aker Δ10 (gradual) | 34.4 | 1.3 | 93.5 | 1.8 |
| Proximity+ (gradual) | 0.8 | 1.3 | 2.9 | 1.6 |
| DiskANN search, per query (reference) | 7,115 |  | 73,476 | |

SPACEV (Zipf 0.6): ours adds 10% (burst) / 18% (gradual) to DiskANN's own insert cost; probe over 4066 / 3863 entry centers. DiskANN measured on a 200,000-vector graph (the full index costs more per insert).

TriviaQA (Zipf 0.6): ours adds 7% (burst) / 8% (gradual) to DiskANN's own insert cost; probe over 2948 / 3717 entry centers. DiskANN measured on a 200,000-vector graph (the full index costs more per insert).
