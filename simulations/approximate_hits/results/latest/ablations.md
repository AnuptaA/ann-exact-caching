Ablations of the v8 default: hit-rate change in points when one part is switched off (recall of hits in brackets, the lower seed), six cells, exact backend, T = 0.9, k = 10, mean of the available seeds against the default's two.

| ablation | SPACEV 0.6 | SPACEV 0.99 | LAION | TriviaQA 0.6 | TriviaQA 0.99 | MedRAG 0.1% | mean |
|---|---|---|---|---|---|---|---|
| default (v8): hit % (recall) | 19.8 (0.917) | 55.9 (0.917) | 40.8 (0.921) | 26.1 (0.916) | 66.1 (0.919) | 78.2 (0.915) | |
| mini cache on (2% of memory) (2 seeds) | -0.0 (0.919) | -0.0 (0.918) | -0.8 (0.921) | -0.3 (0.916) | +0.1 (0.917) | -0.4 (0.914) | -0.24 |
| debt technique off [v7 runs] (2 seeds) | +0.2 (0.915) | +0.9 (0.911) | +2.1 (0.912) | +0.4 (0.911) | +1.0 (0.912) | +1.9 (0.907) | +1.09 |
| misses not admitted into free memory (2 seeds) | +0.0 (0.918) | +0.1 (0.917) | +0.0 (0.921) | -0.2 (0.916) | +0.2 (0.917) | -0.0 (0.915) | +0.02 |
| no shell sample (2 seeds) | +0.9 (0.918) | -0.1 (0.918) | -3.8 (0.916) | -4.5 (0.914) | +0.8 (0.917) | -0.6 (0.915) | -1.22 |
| entries of 20 vectors (no larger balls) (2 seeds) | -1.0 (0.917) | -1.7 (0.915) | -3.8 (0.918) | -3.4 (0.918) | -5.1 (0.918) | -0.1 (0.914) | -2.50 |
| no recalibration (2 seeds) | -0.3 (0.919) | -1.4 (0.903) | -2.0 (0.929) | +0.0 (0.908) | -4.5 (0.905) | +0.1 (0.910) | -1.35 |
