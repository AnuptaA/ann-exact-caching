LanceDB on S3 (us-east-1, from a machine in the same region): composed single-client latency and S3 reads.

| cell | LanceDB ms (limit 10 / ours' miss) | system | hit % | recall of hits | mean ms | speedup | S3 GETs per 1K queries |
|---|---|---|---|---|---|---|---|
| medrag-ip-100k b0.0001 | 210.9 / 293.1 | LanceDB alone | 0.0 | - | 210.9 | 1.00x | 50000 |
| medrag-ip-100k b0.0001 | 210.9 / 293.1 | ours | 37.2 | 0.917 | 184.3 | 1.14x | 85227 |
| medrag-ip-100k b0.0001 | 210.9 / 293.1 | Aker | 0.0 | 0.900 | 210.8 | 1.00x | 49980 |
| medrag-ip-100k b0.0001 | 210.9 / 293.1 | Proximity+ | 0.0 | 0.903 | 210.8 | 1.00x | 49979 |
| medrag-ip-100k b0.0001 | 210.9 / 293.1 | QVCache | 0.0 | None | 211.6 | 1.00x | 49998 |
| medrag-ip-100k b0.0003 | 210.9 / 293.1 | LanceDB alone | 0.0 | - | 210.9 | 1.00x | 50000 |
| medrag-ip-100k b0.0003 | 210.9 / 293.1 | ours | 53.6 | 0.916 | 136.3 | 1.55x | 66419 |
| medrag-ip-100k b0.0003 | 210.9 / 293.1 | Aker | 0.1 | 0.893 | 210.7 | 1.00x | 49935 |
| medrag-ip-100k b0.0003 | 210.9 / 293.1 | Proximity+ | 0.1 | 0.899 | 210.7 | 1.00x | 49948 |
| medrag-ip-100k b0.0003 | 210.9 / 293.1 | QVCache | 0.0 | None | 212.6 | 0.99x | 49998 |
| medrag-ip-100k b0.001 | 210.9 / 293.1 | LanceDB alone | 0.0 | - | 210.9 | 1.00x | 50000 |
| medrag-ip-100k b0.001 | 210.9 / 293.1 | ours | 72.8 | 0.914 | 80.1 | 2.63x | 45366 |
| medrag-ip-100k b0.001 | 210.9 / 293.1 | Aker | 0.6 | 0.889 | 209.7 | 1.01x | 49694 |
| medrag-ip-100k b0.001 | 210.9 / 293.1 | Proximity+ | 0.4 | 0.894 | 210.1 | 1.00x | 49787 |
| medrag-ip-100k b0.001 | 210.9 / 293.1 | QVCache | 14.7 | None | 182.1 | 1.16x | 42663 |
| medrag-ip-100k b0.003 | 210.9 / 293.1 | LanceDB alone | 0.0 | - | 210.9 | 1.00x | 50000 |
| medrag-ip-100k b0.003 | 210.9 / 293.1 | ours | 91.0 | 0.916 | 27.1 | 7.79x | 23358 |
| medrag-ip-100k b0.003 | 210.9 / 293.1 | Aker | 2.6 | 0.890 | 205.5 | 1.03x | 48718 |
| medrag-ip-100k b0.003 | 210.9 / 293.1 | Proximity+ | 2.2 | 0.897 | 206.4 | 1.02x | 48916 |
| medrag-ip-100k b0.003 | 210.9 / 293.1 | QVCache | 18.7 | None | 174.2 | 1.21x | 40627 |
| rc-diffusiondb b0.003 | 213.9 / 256.2 | LanceDB alone | 0.0 | - | 213.9 | 1.00x | 20000 |
| rc-diffusiondb b0.003 | 213.9 / 256.2 | ours | 24.2 | 0.922 | 195.2 | 1.10x | 101010 |
| rc-diffusiondb b0.003 | 213.9 / 256.2 | Aker | 5.0 | 0.899 | 203.4 | 1.05x | 19009 |
| rc-diffusiondb b0.003 | 213.9 / 256.2 | Proximity+ | 5.0 | 0.899 | 203.3 | 1.05x | 19007 |
| rc-diffusiondb b0.003 | 213.9 / 256.2 | QVCache | 3.2 | None | 209.2 | 1.02x | 19365 |
| rc-diffusiondb b0.01 | 213.9 / 256.2 | LanceDB alone | 0.0 | - | 213.9 | 1.00x | 20000 |
| rc-diffusiondb b0.01 | 213.9 / 256.2 | ours | 39.6 | 0.919 | 157.7 | 1.36x | 82400 |
| rc-diffusiondb b0.01 | 213.9 / 256.2 | Aker | 13.4 | 0.895 | 185.3 | 1.15x | 17323 |
| rc-diffusiondb b0.01 | 213.9 / 256.2 | Proximity+ | 13.3 | 0.900 | 185.5 | 1.15x | 17335 |
| rc-diffusiondb b0.01 | 213.9 / 256.2 | QVCache | 12.9 | None | 189.7 | 1.13x | 17420 |
| rc-diffusiondb b0.03 | 213.9 / 256.2 | LanceDB alone | 0.0 | - | 213.9 | 1.00x | 20000 |
| rc-diffusiondb b0.03 | 213.9 / 256.2 | ours | 48.3 | 0.922 | 137.3 | 1.56x | 72605 |
| rc-diffusiondb b0.03 | 213.9 / 256.2 | Aker | 25.4 | 0.892 | 159.6 | 1.34x | 14921 |
| rc-diffusiondb b0.03 | 213.9 / 256.2 | Proximity+ | 25.5 | 0.896 | 159.5 | 1.34x | 14906 |
| rc-diffusiondb b0.03 | 213.9 / 256.2 | QVCache | 20.6 | None | 174.2 | 1.23x | 15889 |
| rc-diffusiondb b0.1 | 213.9 / 256.2 | LanceDB alone | 0.0 | - | 213.9 | 1.00x | 20000 |
| rc-diffusiondb b0.1 | 213.9 / 256.2 | ours | 65.5 | 0.921 | 93.5 | 2.29x | 52598 |
| rc-diffusiondb b0.1 | 213.9 / 256.2 | Aker | 25.4 | 0.892 | 159.6 | 1.34x | 14921 |
| rc-diffusiondb b0.1 | 213.9 / 256.2 | Proximity+ | 25.5 | 0.896 | 159.5 | 1.34x | 14906 |
| rc-diffusiondb b0.1 | 213.9 / 256.2 | QVCache | 20.6 | None | 175.5 | 1.22x | 15888 |
| spacev-aker-0.6 b0.003 | 95.7 / 101.3 | LanceDB alone | 0.0 | - | 95.7 | 1.00x | 100000 |
| spacev-aker-0.6 b0.003 | 95.7 / 101.3 | ours | 13.1 | 0.921 | 88.2 | 1.08x | 89973 |
| spacev-aker-0.6 b0.003 | 95.7 / 101.3 | Aker | 1.6 | 0.892 | 94.2 | 1.02x | 98387 |
| spacev-aker-0.6 b0.003 | 95.7 / 101.3 | Proximity+ | 2.0 | 0.893 | 93.8 | 1.02x | 98032 |
| spacev-aker-0.6 b0.003 | 95.7 / 101.3 | QVCache | 2.5 | None | 94.1 | 1.02x | 97503 |
| spacev-aker-0.6 b0.01 | 95.7 / 101.3 | LanceDB alone | 0.0 | - | 95.7 | 1.00x | 100000 |
| spacev-aker-0.6 b0.01 | 95.7 / 101.3 | ours | 18.8 | 0.918 | 82.6 | 1.16x | 84246 |
| spacev-aker-0.6 b0.01 | 95.7 / 101.3 | Aker | 4.4 | 0.893 | 91.5 | 1.05x | 95627 |
| spacev-aker-0.6 b0.01 | 95.7 / 101.3 | Proximity+ | 4.9 | 0.897 | 91.1 | 1.05x | 95138 |
| spacev-aker-0.6 b0.01 | 95.7 / 101.3 | QVCache | 5.8 | None | 90.9 | 1.05x | 94181 |
| spacev-aker-0.6 b0.03 | 95.7 / 101.3 | LanceDB alone | 0.0 | - | 95.7 | 1.00x | 100000 |
| spacev-aker-0.6 b0.03 | 95.7 / 101.3 | ours | 26.8 | 0.919 | 74.6 | 1.28x | 76216 |
| spacev-aker-0.6 b0.03 | 95.7 / 101.3 | Aker | 10.1 | 0.888 | 86.0 | 1.11x | 89862 |
| spacev-aker-0.6 b0.03 | 95.7 / 101.3 | Proximity+ | 11.5 | 0.893 | 84.7 | 1.13x | 88508 |
| spacev-aker-0.6 b0.03 | 95.7 / 101.3 | QVCache | 13.0 | None | 84.3 | 1.14x | 87021 |
| spacev-aker-0.6 b0.1 | 95.7 / 101.3 | LanceDB alone | 0.0 | - | 95.7 | 1.00x | 100000 |
| spacev-aker-0.6 b0.1 | 95.7 / 101.3 | ours | 42.2 | 0.914 | 59.3 | 1.61x | 62262 |
| spacev-aker-0.6 b0.1 | 95.7 / 101.3 | Aker | 12.7 | 0.892 | 83.5 | 1.15x | 87263 |
| spacev-aker-0.6 b0.1 | 95.7 / 101.3 | Proximity+ | 13.9 | 0.898 | 82.4 | 1.16x | 86063 |
| spacev-aker-0.6 b0.1 | 95.7 / 101.3 | QVCache | 15.5 | None | 82.1 | 1.17x | 84470 |
| spacev-aker-0.99 b0.003 | 99.4 / 95.2 | LanceDB alone | 0.0 | - | 99.4 | 1.00x | 100000 |
| spacev-aker-0.99 b0.003 | 99.4 / 95.2 | ours | 48.7 | 0.924 | 49.1 | 2.02x | 56217 |
| spacev-aker-0.99 b0.003 | 99.4 / 95.2 | Aker | 24.6 | 0.892 | 74.9 | 1.33x | 75372 |
| spacev-aker-0.99 b0.003 | 99.4 / 95.2 | Proximity+ | 26.2 | 0.891 | 73.3 | 1.35x | 73795 |
| spacev-aker-0.99 b0.003 | 99.4 / 95.2 | QVCache | 32.5 | None | 67.8 | 1.47x | 67511 |
| spacev-aker-0.99 b0.01 | 99.4 / 95.2 | LanceDB alone | 0.0 | - | 99.4 | 1.00x | 100000 |
| spacev-aker-0.99 b0.01 | 99.4 / 95.2 | ours | 53.8 | 0.922 | 44.3 | 2.24x | 51642 |
| spacev-aker-0.99 b0.01 | 99.4 / 95.2 | Aker | 34.7 | 0.894 | 64.9 | 1.53x | 65296 |
| spacev-aker-0.99 b0.01 | 99.4 / 95.2 | Proximity+ | 36.0 | 0.891 | 63.7 | 1.56x | 64047 |
| spacev-aker-0.99 b0.01 | 99.4 / 95.2 | QVCache | 42.9 | None | 57.4 | 1.73x | 57062 |
| spacev-aker-0.99 b0.03 | 99.4 / 95.2 | LanceDB alone | 0.0 | - | 99.4 | 1.00x | 100000 |
| spacev-aker-0.99 b0.03 | 99.4 / 95.2 | ours | 58.6 | 0.919 | 39.9 | 2.49x | 47305 |
| spacev-aker-0.99 b0.03 | 99.4 / 95.2 | Aker | 43.9 | 0.890 | 55.7 | 1.78x | 56078 |
| spacev-aker-0.99 b0.03 | 99.4 / 95.2 | Proximity+ | 45.0 | 0.892 | 54.7 | 1.82x | 54984 |
| spacev-aker-0.99 b0.03 | 99.4 / 95.2 | QVCache | 43.9 | None | 57.3 | 1.74x | 56058 |
| spacev-aker-0.99 b0.1 | 99.4 / 95.2 | LanceDB alone | 0.0 | - | 99.4 | 1.00x | 100000 |
| spacev-aker-0.99 b0.1 | 99.4 / 95.2 | ours | 62.9 | 0.918 | 35.9 | 2.77x | 43371 |
| spacev-aker-0.99 b0.1 | 99.4 / 95.2 | Aker | 45.1 | 0.897 | 54.6 | 1.82x | 54892 |
| spacev-aker-0.99 b0.1 | 99.4 / 95.2 | Proximity+ | 46.3 | 0.892 | 53.4 | 1.86x | 53679 |
| spacev-aker-0.99 b0.1 | 99.4 / 95.2 | QVCache | 43.9 | None | 56.9 | 1.75x | 56055 |
| triviaqa-ip-0.6 b0.01 | 111.3 / 300.4 | LanceDB alone | 0.0 | - | 111.3 | 1.00x | 20000 |
| triviaqa-ip-0.6 b0.01 | 111.3 / 300.4 | ours | 25.9 | 0.913 | 224.5 | 0.50x | 385851 |
| triviaqa-ip-0.6 b0.01 | 111.3 / 300.4 | Aker | 11.0 | 0.891 | 99.1 | 1.12x | 17795 |
| triviaqa-ip-0.6 b0.01 | 111.3 / 300.4 | Proximity+ | 11.3 | 0.885 | 98.7 | 1.13x | 17736 |
| triviaqa-ip-0.6 b0.01 | 111.3 / 300.4 | QVCache | 10.3 | None | 108.3 | 1.03x | 17932 |
| triviaqa-ip-0.6 b0.1 | 111.3 / 300.4 | LanceDB alone | 0.0 | - | 111.3 | 1.00x | 20000 |
| triviaqa-ip-0.6 b0.1 | 111.3 / 300.4 | ours | 61.3 | 0.915 | 124.3 | 0.90x | 224104 |
| triviaqa-ip-0.6 b0.1 | 111.3 / 300.4 | Aker | 27.5 | 0.899 | 80.7 | 1.38x | 14501 |
| triviaqa-ip-0.6 b0.1 | 111.3 / 300.4 | Proximity+ | 28.5 | 0.893 | 79.6 | 1.40x | 14302 |
| triviaqa-ip-0.6 b0.1 | 111.3 / 300.4 | QVCache | 27.5 | None | 96.1 | 1.16x | 14507 |
| triviaqa-ip-0.99 b0.01 | 110.4 / 295.0 | LanceDB alone | 0.0 | - | 110.4 | 1.00x | 20000 |
| triviaqa-ip-0.99 b0.01 | 110.4 / 295.0 | ours | 65.0 | 0.919 | 105.7 | 1.05x | 208174 |
| triviaqa-ip-0.99 b0.01 | 110.4 / 295.0 | Aker | 50.5 | 0.889 | 54.7 | 2.02x | 9895 |
| triviaqa-ip-0.99 b0.01 | 110.4 / 295.0 | Proximity+ | 50.9 | 0.892 | 54.3 | 2.03x | 9827 |
| triviaqa-ip-0.99 b0.01 | 110.4 / 295.0 | QVCache | 59.0 | None | 49.6 | 2.23x | 8204 |
| triviaqa-ip-0.99 b0.1 | 110.4 / 295.0 | LanceDB alone | 0.0 | - | 110.4 | 1.00x | 20000 |
| triviaqa-ip-0.99 b0.1 | 110.4 / 295.0 | ours | 85.5 | 0.917 | 50.3 | 2.19x | 115632 |
| triviaqa-ip-0.99 b0.1 | 110.4 / 295.0 | Aker | 60.2 | 0.891 | 44.0 | 2.51x | 7957 |
| triviaqa-ip-0.99 b0.1 | 110.4 / 295.0 | Proximity+ | 61.7 | 0.902 | 42.4 | 2.61x | 7665 |
| triviaqa-ip-0.99 b0.1 | 110.4 / 295.0 | QVCache | 59.2 | None | 51.9 | 2.13x | 8162 |
