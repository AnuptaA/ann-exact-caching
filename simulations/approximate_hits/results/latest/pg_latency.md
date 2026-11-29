pgvector alone, one search at a time (LIMIT 10 at the tuned hnsw.ef_search), other jobs paused while timing.

| workload | ef_search | aker: mean / p50 / p99 ms (n) | pg25: mean / p50 / p99 ms (n) | host: mean / p50 / p99 ms (n) |
|---|---|---|---|---|
| spacev-aker-0.99 | 320 | 15.7 / 15.9 / 22.1 (1598) | 11.7 / 12.2 / 19.3 (1598) | 6.6 / 6.7 / 10.1 (1598) |
| spacev-aker-0.6 | 400 | 19.5 / 20.1 / 26.6 (1600) | 16.6 / 17.1 / 23.8 (1600) | 8.2 / 8.4 / 11.1 (1600) |
| triviaqa-ip-0.99 | 1000 | 6,637.1 / 6,432.2 / 14,636.2 (200) | 8,216.7 / 8,008.7 / 16,806.5 (200) | 46.2 / 47.0 / 67.6 (1599) |
| triviaqa-ip-0.6 | 1000 | 8,267.0 / 8,304.7 / 13,590.0 (200) | 9,705.1 / 9,707.9 / 15,749.1 (200) | 45.7 / 46.3 / 66.8 (1600) |
| rc-diffusiondb | 500 | 1,035.6 / 785.3 / 3,581.7 (200) | 1,595.5 / 1,182.4 / 5,392.7 (200) | 25.0 / 25.1 / 34.1 (1600) |
| medrag-ip-100k | 160 | 826.1 / 591.7 / 3,065.0 (200) | 1,405.6 / 1,092.3 / 4,273.9 (200) | 151.4 / 70.5 / 1,122.9 (1600) |

- aker triviaqa-ip-0.99: halves of the timed sample differ by more than 10% (6,291 vs 6,984 ms)
- pg25 triviaqa-ip-0.99: the container issued only 62% of the disk's reads while timing
- aker rc-diffusiondb: halves of the timed sample differ by more than 10% (1,143 vs 928 ms)
- pg25 rc-diffusiondb: halves of the timed sample differ by more than 10% (1,770 vs 1,421 ms)
- aker medrag-ip-100k: halves of the timed sample differ by more than 10% (777 vs 875 ms)
- host medrag-ip-100k: halves of the timed sample differ by more than 10% (168 vs 135 ms)
