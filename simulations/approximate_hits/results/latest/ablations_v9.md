Ablations of the v9 default: hit-rate change in points when one part is switched off (recall of hits in brackets, the lower seed), six cells, exact backend, T = 0.9, k = 10, mean of the available seeds against the default's two.

| ablation | SPACEV 0.6 | SPACEV 0.99 | LAION | TriviaQA 0.6 | TriviaQA 0.99 | MedRAG 0.1% | mean |
|---|---|---|---|---|---|---|---|
| default (v9): hit % (recall) | 19.9 (0.917) | 55.9 (0.918) | 41.1 (0.920) | 26.3 (0.916) | 66.3 (0.919) | 77.8 (0.914) | |
| mini cache on (2% of memory) (2 seeds) | -0.2 (0.918) | -0.2 (0.919) | -1.0 (0.922) | -0.5 (0.916) | -0.0 (0.918) | -1.1 (0.914) | -0.50 |
| debt technique off [v7 runs] (2 seeds) | +0.2 (0.915) | +0.9 (0.911) | +2.1 (0.912) | +0.4 (0.911) | +1.0 (0.912) | +1.9 (0.907) | +1.09 |
| misses not admitted into free memory (2 seeds) | +0.1 (0.918) | -0.0 (0.916) | -0.2 (0.921) | -0.1 (0.917) | +0.1 (0.917) | -0.9 (0.915) | -0.18 |
| no shell sample (2 seeds) | +0.8 (0.918) | -0.0 (0.917) | -3.5 (0.915) | -4.3 (0.914) | +0.8 (0.917) | -0.8 (0.915) | -1.19 |
| entries of 20 vectors (no larger balls) (2 seeds) | -1.2 (0.917) | -1.7 (0.914) | -4.5 (0.917) | -3.5 (0.918) | -5.3 (0.918) | -0.5 (0.914) | -2.79 |
| no recalibration (2 seeds) | -0.4 (0.919) | -0.7 (0.904) | -2.2 (0.928) | -0.1 (0.906) | -1.9 (0.906) | -0.2 (0.908) | -0.91 |
