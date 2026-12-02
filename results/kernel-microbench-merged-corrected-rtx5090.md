# D-031: the decode-attention kernel in isolation

Device cuda, bfloat16, one layer of decode attention. Copy bandwidth measured in this session: 1523 GB/s (specified 1792). GB/s is the minimum bytes a step must read over the cold median time. Figures are medians of cold-cache repetitions (L2 flushed first).

## Implementations

| name | gate | fp32 error | bf16 error | bf16 limit | note |
| --- | --- | ---: | ---: | ---: | --- |
| gather-sdpa | passed | 1.26e-06 | 7.66e-03 | 1.53e-02 |  |
| sdpa-contiguous | passed | 1.26e-06 | 7.66e-03 | 1.53e-02 |  |
| triton-split2-w2 | passed | 2.99e-07 | 7.66e-03 | 1.53e-02 |  |
| triton-split2-w4 | passed | 3.33e-07 | 7.66e-03 | 1.53e-02 |  |
| triton-split4-w2 | passed | 2.99e-07 | 7.66e-03 | 1.53e-02 |  |
| triton-split4-w4 | passed | 3.33e-07 | 7.66e-03 | 1.53e-02 |  |
| triton-split8-w2 | passed | 2.99e-07 | 7.66e-03 | 1.53e-02 |  |
| triton-split8-w4 | passed | 3.33e-07 | 7.66e-03 | 1.53e-02 |  |
| triton-w1 | passed | 4.21e-07 | 7.66e-03 | 1.53e-02 |  |
| triton-w2 | passed | 2.99e-07 | 7.66e-03 | 1.53e-02 |  |
| triton-w4 | passed | 3.33e-07 | 7.66e-03 | 1.53e-02 |  |
| triton-w8 | passed | 3.33e-07 | 7.66e-03 | 1.53e-02 |  |
| flash-attn-paged | FAILED | - | - | - | [kernel-microbench-vllm-env-rtx5090] AttributeError: module 'vllm.vllm_flash_attn' has no attribute 'flash_attn_with_kvcache' |
| flashinfer | not available | - | - | - | flashinfer is not installed in this environment |

## Uniform contexts

| case | implementation | cold p50 us | p10 to p90 us | warm p50 us | GB/s | of copy | of spec |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| uniform-b1-c128 | gather-sdpa | 26.1 | 24.2 to 26.6 | 20.5 | 10 | 0.01 | 0.01 |
| uniform-b1-c128 | sdpa-contiguous | 20.4 | 20.0 to 20.5 | 14.4 | 13 | 0.01 | 0.01 |
| uniform-b1-c128 | triton-w1 | 20.5 | 20.4 to 20.5 | 12.4 | 13 | 0.01 | 0.01 |
| uniform-b1-c128 | triton-w2 | 22.5 | 22.1 to 22.5 | 14.3 | 12 | 0.01 | 0.01 |
| uniform-b1-c128 | triton-w4 | 20.5 | 20.1 to 20.5 | 12.5 | 13 | 0.01 | 0.01 |
| uniform-b1-c128 | triton-w8 | 20.5 | 20.4 to 22.5 | 13.3 | 13 | 0.01 | 0.01 |
| uniform-b1-c128 | triton-split2-w2 | 14.3 | 13.9 to 14.3 | 8.6 | 19 | 0.01 | 0.01 |
| uniform-b1-c128 | triton-split4-w2 | 10.2 | 9.8 to 10.2 | 5.3 | 26 | 0.02 | 0.01 |
| uniform-b1-c128 | triton-split8-w2 | 8.2 | 7.8 to 8.2 | 3.9 | 33 | 0.02 | 0.02 |
| uniform-b1-c128 | triton-split2-w4 | 14.3 | 13.9 to 14.3 | 8.0 | 19 | 0.01 | 0.01 |
| uniform-b1-c128 | triton-split4-w4 | 10.2 | 9.9 to 10.2 | 5.1 | 26 | 0.02 | 0.01 |
| uniform-b1-c128 | triton-split8-w4 | 8.2 | 8.2 to 8.2 | 3.7 | 33 | 0.02 | 0.02 |
| uniform-b1-c512 | gather-sdpa | 49.2 | 49.1 to 49.2 | 41.1 | 21 | 0.01 | 0.01 |
| uniform-b1-c512 | sdpa-contiguous | 45.1 | 45.1 to 45.1 | 35.0 | 23 | 0.02 | 0.01 |
| uniform-b1-c512 | triton-w1 | 69.6 | 67.6 to 69.6 | 46.7 | 15 | 0.01 | 0.01 |
| uniform-b1-c512 | triton-w2 | 75.8 | 75.4 to 75.8 | 54.3 | 14 | 0.01 | 0.01 |
| uniform-b1-c512 | triton-w4 | 69.6 | 69.6 to 69.6 | 47.0 | 15 | 0.01 | 0.01 |
| uniform-b1-c512 | triton-w8 | 73.7 | 73.7 to 73.7 | 50.4 | 14 | 0.01 | 0.01 |
| uniform-b1-c512 | triton-split2-w2 | 42.4 | 41.0 to 43.0 | 28.6 | 25 | 0.02 | 0.01 |
| uniform-b1-c512 | triton-split4-w2 | 24.6 | 22.5 to 24.6 | 15.3 | 43 | 0.03 | 0.02 |
| uniform-b1-c512 | triton-split8-w2 | 16.2 | 14.3 to 16.4 | 8.8 | 65 | 0.04 | 0.04 |
| uniform-b1-c512 | triton-split2-w4 | 38.9 | 38.9 to 38.9 | 26.1 | 27 | 0.02 | 0.02 |
| uniform-b1-c512 | triton-split4-w4 | 22.5 | 22.0 to 22.5 | 14.1 | 47 | 0.03 | 0.03 |
| uniform-b1-c512 | triton-split8-w4 | 14.3 | 13.9 to 14.4 | 8.1 | 74 | 0.05 | 0.04 |
| uniform-b1-c1024 | gather-sdpa | 77.8 | 75.8 to 77.8 | 67.8 | 27 | 0.02 | 0.02 |
| uniform-b1-c1024 | sdpa-contiguous | 77.8 | 75.7 to 77.8 | 61.5 | 27 | 0.02 | 0.02 |
| uniform-b1-c1024 | triton-w1 | 129.0 | 128.5 to 129.0 | 92.3 | 16 | 0.01 | 0.01 |
| uniform-b1-c1024 | triton-w2 | 145.4 | 145.4 to 146.9 | 107.6 | 14 | 0.01 | 0.01 |
| uniform-b1-c1024 | triton-w4 | 131.1 | 130.7 to 131.1 | 93.0 | 16 | 0.01 | 0.01 |
| uniform-b1-c1024 | triton-w8 | 137.2 | 136.9 to 137.2 | 99.7 | 15 | 0.01 | 0.01 |
| uniform-b1-c1024 | triton-split2-w2 | 75.8 | 75.4 to 77.8 | 55.5 | 28 | 0.02 | 0.02 |
| uniform-b1-c1024 | triton-split4-w2 | 41.0 | 40.5 to 41.0 | 28.7 | 51 | 0.03 | 0.03 |
| uniform-b1-c1024 | triton-split8-w2 | 24.6 | 22.5 to 24.6 | 15.5 | 86 | 0.06 | 0.05 |
| uniform-b1-c1024 | triton-split2-w4 | 71.7 | 69.6 to 71.7 | 50.3 | 29 | 0.02 | 0.02 |
| uniform-b1-c1024 | triton-split4-w4 | 38.9 | 38.4 to 38.9 | 26.2 | 54 | 0.04 | 0.03 |
| uniform-b1-c1024 | triton-split8-w4 | 22.5 | 22.1 to 22.5 | 14.2 | 93 | 0.06 | 0.05 |
| uniform-b1-c2048 | gather-sdpa | 133.1 | 133.1 to 135.2 | 123.0 | 32 | 0.02 | 0.02 |
| uniform-b1-c2048 | sdpa-contiguous | 139.3 | 137.2 to 141.0 | 114.8 | 30 | 0.02 | 0.02 |
| uniform-b1-c2048 | triton-w1 | 258.0 | 258.0 to 258.1 | 183.5 | 16 | 0.01 | 0.01 |
| uniform-b1-c2048 | triton-w2 | 290.8 | 288.8 to 290.8 | 214.3 | 14 | 0.01 | 0.01 |
| uniform-b1-c2048 | triton-w4 | 260.1 | 260.1 to 262.1 | 185.0 | 16 | 0.01 | 0.01 |
| uniform-b1-c2048 | triton-w8 | 274.4 | 274.0 to 276.1 | 198.4 | 15 | 0.01 | 0.01 |
| uniform-b1-c2048 | triton-split2-w2 | 149.5 | 149.5 to 149.5 | 108.9 | 28 | 0.02 | 0.02 |
| uniform-b1-c2048 | triton-split4-w2 | 77.8 | 77.8 to 77.8 | 55.5 | 54 | 0.04 | 0.03 |
| uniform-b1-c2048 | triton-split8-w2 | 43.0 | 41.0 to 43.0 | 28.9 | 98 | 0.06 | 0.05 |
| uniform-b1-c2048 | triton-split2-w4 | 137.2 | 136.8 to 139.3 | 98.4 | 31 | 0.02 | 0.02 |
| uniform-b1-c2048 | triton-split4-w4 | 71.7 | 71.7 to 73.7 | 50.3 | 59 | 0.04 | 0.03 |
| uniform-b1-c2048 | triton-split8-w4 | 38.9 | 38.9 to 41.0 | 26.3 | 108 | 0.07 | 0.06 |
| uniform-b1-c4096 | gather-sdpa | 247.8 | 245.8 to 247.8 | 233.5 | 34 | 0.02 | 0.02 |
| uniform-b1-c4096 | sdpa-contiguous | 262.1 | 261.7 to 262.2 | 221.2 | 32 | 0.02 | 0.02 |
| uniform-b1-c4096 | triton-w1 | 524.3 | 524.2 to 526.3 | 366.1 | 16 | 0.01 | 0.01 |
| uniform-b1-c4096 | triton-w2 | 581.7 | 581.6 to 583.7 | 427.8 | 14 | 0.01 | 0.01 |
| uniform-b1-c4096 | triton-w4 | 528.4 | 526.3 to 528.4 | 369.3 | 16 | 0.01 | 0.01 |
| uniform-b1-c4096 | triton-w8 | 558.7 | 557.1 to 559.1 | 396.2 | 15 | 0.01 | 0.01 |
| uniform-b1-c4096 | triton-split2-w2 | 297.0 | 296.4 to 297.0 | 216.3 | 28 | 0.02 | 0.02 |
| uniform-b1-c4096 | triton-split4-w2 | 151.6 | 151.5 to 151.6 | 109.0 | 55 | 0.04 | 0.03 |
| uniform-b1-c4096 | triton-split8-w2 | 79.9 | 79.8 to 79.9 | 55.8 | 105 | 0.07 | 0.06 |
| uniform-b1-c4096 | triton-split2-w4 | 275.9 | 274.0 to 276.5 | 195.1 | 30 | 0.02 | 0.02 |
| uniform-b1-c4096 | triton-split4-w4 | 141.3 | 141.3 to 141.3 | 98.6 | 59 | 0.04 | 0.03 |
| uniform-b1-c4096 | triton-split8-w4 | 73.7 | 73.7 to 75.8 | 50.4 | 114 | 0.07 | 0.06 |
| uniform-b8-c128 | gather-sdpa | 37.6 | 36.8 to 38.9 | 26.9 | 58 | 0.04 | 0.03 |
| uniform-b8-c128 | sdpa-contiguous | 30.7 | 28.7 to 30.7 | 20.6 | 70 | 0.05 | 0.04 |
| uniform-b8-c128 | triton-w1 | 20.1 | 20.0 to 20.5 | 12.5 | 107 | 0.07 | 0.06 |
| uniform-b8-c128 | triton-w2 | 22.5 | 22.1 to 22.5 | 14.4 | 96 | 0.06 | 0.05 |
| uniform-b8-c128 | triton-w4 | 20.5 | 20.1 to 20.5 | 12.5 | 106 | 0.07 | 0.06 |
| uniform-b8-c128 | triton-w8 | 20.5 | 20.4 to 22.5 | 13.4 | 106 | 0.07 | 0.06 |
| uniform-b8-c128 | triton-split2-w2 | 14.3 | 13.9 to 16.4 | 8.7 | 151 | 0.10 | 0.08 |
| uniform-b8-c128 | triton-split4-w2 | 11.7 | 10.2 to 12.3 | 6.4 | 185 | 0.12 | 0.10 |
| uniform-b8-c128 | triton-split8-w2 | 10.2 | 9.8 to 10.3 | 6.0 | 211 | 0.14 | 0.12 |
| uniform-b8-c128 | triton-split2-w4 | 14.3 | 14.0 to 14.3 | 8.1 | 151 | 0.10 | 0.08 |
| uniform-b8-c128 | triton-split4-w4 | 11.9 | 10.2 to 12.3 | 6.5 | 182 | 0.12 | 0.10 |
| uniform-b8-c128 | triton-split8-w4 | 10.2 | 9.9 to 10.2 | 6.3 | 211 | 0.14 | 0.12 |
| uniform-b8-c512 | gather-sdpa | 73.7 | 73.3 to 73.8 | 60.3 | 115 | 0.08 | 0.06 |
| uniform-b8-c512 | sdpa-contiguous | 59.4 | 57.3 to 59.4 | 47.2 | 142 | 0.09 | 0.08 |
| uniform-b8-c512 | triton-w1 | 69.7 | 69.2 to 71.7 | 47.1 | 121 | 0.08 | 0.07 |
| uniform-b8-c512 | triton-w2 | 77.8 | 77.8 to 79.9 | 54.8 | 109 | 0.07 | 0.06 |
| uniform-b8-c512 | triton-w4 | 71.7 | 69.6 to 71.7 | 47.4 | 118 | 0.08 | 0.07 |
| uniform-b8-c512 | triton-w8 | 73.7 | 73.3 to 75.8 | 50.8 | 115 | 0.08 | 0.06 |
| uniform-b8-c512 | triton-split2-w2 | 45.1 | 43.0 to 45.1 | 29.0 | 188 | 0.12 | 0.10 |
| uniform-b8-c512 | triton-split4-w2 | 28.7 | 28.6 to 28.7 | 19.2 | 295 | 0.19 | 0.16 |
| uniform-b8-c512 | triton-split8-w2 | 22.5 | 20.5 to 22.5 | 15.9 | 375 | 0.25 | 0.21 |
| uniform-b8-c512 | triton-split2-w4 | 41.0 | 40.5 to 41.0 | 26.3 | 206 | 0.14 | 0.12 |
| uniform-b8-c512 | triton-split4-w4 | 28.7 | 28.3 to 28.7 | 18.1 | 295 | 0.19 | 0.16 |
| uniform-b8-c512 | triton-split8-w4 | 22.5 | 22.5 to 22.6 | 17.4 | 375 | 0.25 | 0.21 |
| uniform-b8-c1024 | gather-sdpa | 122.9 | 120.8 to 122.9 | 104.5 | 137 | 0.09 | 0.08 |
| uniform-b8-c1024 | sdpa-contiguous | 94.2 | 94.2 to 96.3 | 82.8 | 179 | 0.12 | 0.10 |
| uniform-b8-c1024 | triton-w1 | 135.2 | 135.2 to 135.2 | 93.0 | 125 | 0.08 | 0.07 |
| uniform-b8-c1024 | triton-w2 | 151.6 | 149.5 to 151.6 | 108.5 | 111 | 0.07 | 0.06 |
| uniform-b8-c1024 | triton-w4 | 137.2 | 135.2 to 137.2 | 93.4 | 123 | 0.08 | 0.07 |
| uniform-b8-c1024 | triton-w8 | 143.4 | 142.9 to 143.4 | 100.2 | 117 | 0.08 | 0.07 |
| uniform-b8-c1024 | triton-split2-w2 | 81.9 | 81.9 to 81.9 | 55.9 | 206 | 0.14 | 0.11 |
| uniform-b8-c1024 | triton-split4-w2 | 51.2 | 51.2 to 51.2 | 36.3 | 329 | 0.22 | 0.18 |
| uniform-b8-c1024 | triton-split8-w2 | 36.9 | 34.8 to 36.9 | 29.4 | 457 | 0.30 | 0.25 |
| uniform-b8-c1024 | triton-split2-w4 | 75.8 | 75.3 to 75.8 | 50.7 | 222 | 0.15 | 0.12 |
| uniform-b8-c1024 | triton-split4-w4 | 49.2 | 49.1 to 49.2 | 34.3 | 343 | 0.23 | 0.19 |
| uniform-b8-c1024 | triton-split8-w4 | 38.9 | 38.9 to 41.0 | 32.4 | 433 | 0.28 | 0.24 |
| uniform-b8-c2048 | gather-sdpa | 225.3 | 223.2 to 225.3 | 194.2 | 149 | 0.10 | 0.08 |
| uniform-b8-c2048 | sdpa-contiguous | 167.9 | 167.5 to 170.0 | 153.4 | 200 | 0.13 | 0.11 |
| uniform-b8-c2048 | triton-w1 | 260.1 | 258.0 to 260.1 | 184.2 | 129 | 0.08 | 0.07 |
| uniform-b8-c2048 | triton-w2 | 292.9 | 290.8 to 292.9 | 215.1 | 115 | 0.08 | 0.06 |
| uniform-b8-c2048 | triton-w4 | 262.1 | 262.1 to 264.2 | 185.9 | 128 | 0.08 | 0.07 |
| uniform-b8-c2048 | triton-w8 | 276.5 | 275.9 to 276.5 | 199.4 | 122 | 0.08 | 0.07 |
| uniform-b8-c2048 | triton-split2-w2 | 153.6 | 153.6 to 153.6 | 109.8 | 219 | 0.14 | 0.12 |
| uniform-b8-c2048 | triton-split4-w2 | 94.2 | 92.2 to 94.2 | 70.5 | 357 | 0.23 | 0.20 |
| uniform-b8-c2048 | triton-split8-w2 | 63.5 | 61.4 to 63.5 | 55.9 | 530 | 0.35 | 0.30 |
| uniform-b8-c2048 | triton-split2-w4 | 142.9 | 141.3 to 143.4 | 99.4 | 235 | 0.15 | 0.13 |
| uniform-b8-c2048 | triton-split4-w4 | 88.1 | 88.1 to 90.1 | 66.7 | 382 | 0.25 | 0.21 |
| uniform-b8-c2048 | triton-split8-w4 | 71.7 | 69.6 to 71.7 | 62.3 | 469 | 0.31 | 0.26 |
| uniform-b8-c4096 | gather-sdpa | 434.2 | 433.8 to 436.2 | 408.6 | 155 | 0.10 | 0.09 |
| uniform-b8-c4096 | sdpa-contiguous | 315.4 | 313.3 to 317.4 | 293.3 | 213 | 0.14 | 0.12 |
| uniform-b8-c4096 | triton-w1 | 507.9 | 505.9 to 510.0 | 369.4 | 132 | 0.09 | 0.07 |
| uniform-b8-c4096 | triton-w2 | 573.4 | 573.4 to 573.5 | 429.2 | 117 | 0.08 | 0.07 |
| uniform-b8-c4096 | triton-w4 | 514.0 | 514.0 to 516.1 | 372.7 | 131 | 0.09 | 0.07 |
| uniform-b8-c4096 | triton-w8 | 542.7 | 540.3 to 542.7 | 399.8 | 124 | 0.08 | 0.07 |
| uniform-b8-c4096 | triton-split2-w2 | 294.9 | 292.9 to 294.9 | 217.8 | 228 | 0.15 | 0.13 |
| uniform-b8-c4096 | triton-split4-w2 | 172.1 | 170.0 to 176.1 | 138.4 | 390 | 0.26 | 0.22 |
| uniform-b8-c4096 | triton-split8-w2 | 116.8 | 114.7 to 120.8 | 108.5 | 575 | 0.38 | 0.32 |
| uniform-b8-c4096 | triton-split2-w4 | 272.4 | 271.9 to 274.4 | 196.5 | 247 | 0.16 | 0.14 |
| uniform-b8-c4096 | triton-split4-w4 | 165.9 | 163.9 to 165.9 | 131.4 | 405 | 0.27 | 0.23 |
| uniform-b8-c4096 | triton-split8-w4 | 137.2 | 135.2 to 139.3 | 122.9 | 490 | 0.32 | 0.27 |
| uniform-b32-c128 | gather-sdpa | 73.7 | 71.7 to 73.8 | 56.3 | 117 | 0.08 | 0.07 |
| uniform-b32-c128 | sdpa-contiguous | 63.5 | 61.4 to 63.5 | 43.2 | 136 | 0.09 | 0.08 |
| uniform-b32-c128 | triton-w1 | 22.5 | 22.1 to 24.6 | 12.9 | 384 | 0.25 | 0.21 |
| uniform-b32-c128 | triton-w2 | 28.7 | 26.6 to 28.7 | 18.4 | 302 | 0.20 | 0.17 |
| uniform-b32-c128 | triton-w4 | 26.2 | 24.6 to 26.6 | 17.4 | 330 | 0.22 | 0.18 |
| uniform-b32-c128 | triton-w8 | 28.7 | 28.6 to 30.7 | 20.8 | 302 | 0.20 | 0.17 |
| uniform-b32-c128 | triton-split2-w2 | 20.5 | 20.1 to 22.5 | 15.7 | 422 | 0.28 | 0.24 |
| uniform-b32-c128 | triton-split4-w2 | 20.5 | 20.1 to 20.5 | 14.5 | 422 | 0.28 | 0.24 |
| uniform-b32-c128 | triton-split8-w2 | 18.4 | 18.0 to 18.5 | 13.4 | 469 | 0.31 | 0.26 |
| uniform-b32-c128 | triton-split2-w4 | 22.5 | 22.1 to 22.5 | 17.4 | 384 | 0.25 | 0.21 |
| uniform-b32-c128 | triton-split4-w4 | 20.5 | 20.4 to 22.5 | 15.5 | 422 | 0.28 | 0.24 |
| uniform-b32-c128 | triton-split8-w4 | 20.5 | 20.4 to 20.5 | 14.7 | 422 | 0.28 | 0.24 |
| uniform-b32-c512 | gather-sdpa | 188.4 | 186.4 to 190.5 | 162.7 | 179 | 0.12 | 0.10 |
| uniform-b32-c512 | sdpa-contiguous | 135.2 | 133.1 to 135.2 | 115.2 | 250 | 0.16 | 0.14 |
| uniform-b32-c512 | triton-w1 | 75.8 | 75.7 to 75.8 | 48.3 | 446 | 0.29 | 0.25 |
| uniform-b32-c512 | triton-w2 | 92.2 | 92.1 to 92.2 | 70.0 | 367 | 0.24 | 0.20 |
| uniform-b32-c512 | triton-w4 | 86.0 | 84.0 to 86.0 | 65.3 | 393 | 0.26 | 0.22 |
| uniform-b32-c512 | triton-w8 | 98.3 | 98.3 to 100.4 | 79.3 | 344 | 0.23 | 0.19 |
| uniform-b32-c512 | triton-split2-w2 | 63.1 | 61.1 to 63.5 | 55.7 | 536 | 0.35 | 0.30 |
| uniform-b32-c512 | triton-split4-w2 | 59.4 | 59.4 to 61.4 | 49.9 | 569 | 0.37 | 0.32 |
| uniform-b32-c512 | triton-split8-w2 | 51.2 | 51.2 to 53.2 | 45.2 | 660 | 0.43 | 0.37 |
| uniform-b32-c512 | triton-split2-w4 | 71.7 | 69.6 to 71.7 | 62.3 | 472 | 0.31 | 0.26 |
| uniform-b32-c512 | triton-split4-w4 | 61.4 | 61.1 to 63.5 | 53.8 | 550 | 0.36 | 0.31 |
| uniform-b32-c512 | triton-split8-w4 | 57.3 | 57.3 to 59.4 | 48.6 | 590 | 0.39 | 0.33 |
| uniform-b32-c1024 | gather-sdpa | 356.4 | 353.9 to 358.4 | 330.8 | 189 | 0.12 | 0.11 |
| uniform-b32-c1024 | sdpa-contiguous | 233.5 | 231.4 to 235.5 | 215.0 | 289 | 0.19 | 0.16 |
| uniform-b32-c1024 | triton-w1 | 139.3 | 138.8 to 139.3 | 95.2 | 484 | 0.32 | 0.27 |
| uniform-b32-c1024 | triton-w2 | 174.0 | 170.0 to 174.1 | 138.6 | 387 | 0.25 | 0.22 |
| uniform-b32-c1024 | triton-w4 | 161.3 | 159.3 to 161.8 | 129.4 | 418 | 0.27 | 0.23 |
| uniform-b32-c1024 | triton-w8 | 190.5 | 190.5 to 192.5 | 157.3 | 354 | 0.23 | 0.20 |
| uniform-b32-c1024 | triton-split2-w2 | 116.7 | 114.7 to 118.8 | 108.4 | 577 | 0.38 | 0.32 |
| uniform-b32-c1024 | triton-split4-w2 | 112.6 | 112.6 to 114.7 | 98.1 | 598 | 0.39 | 0.33 |
| uniform-b32-c1024 | triton-split8-w2 | 96.3 | 94.2 to 97.9 | 87.6 | 700 | 0.46 | 0.39 |
| uniform-b32-c1024 | triton-split2-w4 | 137.2 | 135.2 to 137.2 | 122.6 | 491 | 0.32 | 0.27 |
| uniform-b32-c1024 | triton-split4-w4 | 116.8 | 116.3 to 118.8 | 103.5 | 577 | 0.38 | 0.32 |
| uniform-b32-c1024 | triton-split8-w4 | 108.5 | 108.5 to 108.6 | 96.4 | 621 | 0.41 | 0.35 |
| uniform-b32-c2048 | gather-sdpa | 759.8 | 757.8 to 763.9 | 731.5 | 177 | 0.12 | 0.10 |
| uniform-b32-c2048 | sdpa-contiguous | 432.1 | 430.1 to 434.2 | 418.7 | 311 | 0.20 | 0.17 |
| uniform-b32-c2048 | triton-w1 | 276.5 | 276.5 to 278.5 | 251.8 | 486 | 0.32 | 0.27 |
| uniform-b32-c2048 | triton-w2 | 335.9 | 331.8 to 340.0 | 326.1 | 400 | 0.26 | 0.22 |
| uniform-b32-c2048 | triton-w4 | 317.4 | 315.4 to 319.5 | 300.1 | 424 | 0.28 | 0.24 |
| uniform-b32-c2048 | triton-w8 | 376.9 | 376.8 to 378.9 | 365.7 | 357 | 0.23 | 0.20 |
| uniform-b32-c2048 | triton-split2-w2 | 227.3 | 225.3 to 229.4 | 220.7 | 592 | 0.39 | 0.33 |
| uniform-b32-c2048 | triton-split4-w2 | 221.2 | 219.1 to 221.2 | 214.0 | 608 | 0.40 | 0.34 |
| uniform-b32-c2048 | triton-split8-w2 | 188.4 | 188.4 to 190.4 | 194.3 | 714 | 0.47 | 0.40 |
| uniform-b32-c2048 | triton-split2-w4 | 268.3 | 266.2 to 270.3 | 264.9 | 501 | 0.33 | 0.28 |
| uniform-b32-c2048 | triton-split4-w4 | 231.4 | 229.4 to 231.5 | 229.5 | 581 | 0.38 | 0.32 |
| uniform-b32-c2048 | triton-split8-w4 | 210.9 | 210.9 to 213.0 | 215.5 | 638 | 0.42 | 0.36 |
| uniform-b32-c4096 | gather-sdpa | 1534.0 | 1527.8 to 1538.0 | 1504.2 | 175 | 0.12 | 0.10 |
| uniform-b32-c4096 | sdpa-contiguous | 829.4 | 823.3 to 831.5 | 823.2 | 324 | 0.21 | 0.18 |
| uniform-b32-c4096 | triton-w1 | 526.3 | 526.3 to 528.4 | 500.7 | 511 | 0.34 | 0.28 |
| uniform-b32-c4096 | triton-w2 | 649.2 | 641.0 to 657.4 | 641.3 | 414 | 0.27 | 0.23 |
| uniform-b32-c4096 | triton-w4 | 614.4 | 612.4 to 616.4 | 597.5 | 437 | 0.29 | 0.24 |
| uniform-b32-c4096 | triton-w8 | 739.3 | 737.3 to 741.4 | 728.5 | 363 | 0.24 | 0.20 |
| uniform-b32-c4096 | triton-split2-w2 | 444.4 | 440.1 to 448.5 | 444.9 | 605 | 0.40 | 0.34 |
| uniform-b32-c4096 | triton-split4-w2 | 434.2 | 432.1 to 436.2 | 430.9 | 619 | 0.41 | 0.35 |
| uniform-b32-c4096 | triton-split8-w2 | 370.7 | 368.6 to 374.8 | 387.3 | 725 | 0.48 | 0.40 |
| uniform-b32-c4096 | triton-split2-w4 | 528.4 | 526.3 to 530.4 | 532.5 | 509 | 0.33 | 0.28 |
| uniform-b32-c4096 | triton-split4-w4 | 454.7 | 452.6 to 456.7 | 460.7 | 591 | 0.39 | 0.33 |
| uniform-b32-c4096 | triton-split8-w4 | 413.7 | 413.7 to 417.8 | 428.9 | 650 | 0.43 | 0.36 |
| uniform-b64-c128 | gather-sdpa | 110.6 | 110.6 to 112.6 | 90.5 | 156 | 0.10 | 0.09 |
| uniform-b64-c128 | sdpa-contiguous | 86.0 | 86.0 to 88.1 | 67.7 | 201 | 0.13 | 0.11 |
| uniform-b64-c128 | triton-w1 | 28.7 | 26.6 to 28.7 | 15.7 | 603 | 0.40 | 0.34 |
| uniform-b64-c128 | triton-w2 | 34.8 | 32.8 to 34.8 | 28.7 | 497 | 0.33 | 0.28 |
| uniform-b64-c128 | triton-w4 | 36.9 | 36.4 to 38.9 | 31.2 | 469 | 0.31 | 0.26 |
| uniform-b64-c128 | triton-w8 | 49.2 | 47.1 to 49.2 | 37.7 | 352 | 0.23 | 0.20 |
| uniform-b64-c128 | triton-split2-w2 | 32.8 | 32.3 to 34.8 | 26.6 | 528 | 0.35 | 0.29 |
| uniform-b64-c128 | triton-split4-w2 | 30.7 | 30.7 to 30.7 | 24.9 | 564 | 0.37 | 0.31 |
| uniform-b64-c128 | triton-split8-w2 | 28.7 | 28.3 to 30.7 | 23.5 | 603 | 0.40 | 0.34 |
| uniform-b64-c128 | triton-split2-w4 | 34.8 | 34.8 to 36.8 | 27.9 | 497 | 0.33 | 0.28 |
| uniform-b64-c128 | triton-split4-w4 | 32.8 | 32.3 to 32.8 | 26.2 | 528 | 0.35 | 0.29 |
| uniform-b64-c128 | triton-split8-w4 | 34.8 | 32.8 to 34.8 | 26.2 | 497 | 0.33 | 0.28 |
| uniform-b64-c512 | gather-sdpa | 337.9 | 335.9 to 340.0 | 323.6 | 200 | 0.13 | 0.11 |
| uniform-b64-c512 | sdpa-contiguous | 215.0 | 214.7 to 217.1 | 197.0 | 315 | 0.21 | 0.18 |
| uniform-b64-c512 | triton-w1 | 81.5 | 81.4 to 82.0 | 57.5 | 829 | 0.54 | 0.46 |
| uniform-b64-c512 | triton-w2 | 116.7 | 114.7 to 118.8 | 108.1 | 579 | 0.38 | 0.32 |
| uniform-b64-c512 | triton-w4 | 135.2 | 133.1 to 135.2 | 121.3 | 500 | 0.33 | 0.28 |
| uniform-b64-c512 | triton-w8 | 178.2 | 176.1 to 178.2 | 147.6 | 380 | 0.25 | 0.21 |
| uniform-b64-c512 | triton-split2-w2 | 112.3 | 112.0 to 114.0 | 99.2 | 602 | 0.40 | 0.34 |
| uniform-b64-c512 | triton-split4-w2 | 96.3 | 96.3 to 98.3 | 87.8 | 703 | 0.46 | 0.39 |
| uniform-b64-c512 | triton-split8-w2 | 90.1 | 89.6 to 90.1 | 84.1 | 751 | 0.49 | 0.42 |
| uniform-b64-c512 | triton-split2-w4 | 118.8 | 116.7 to 118.8 | 103.8 | 569 | 0.37 | 0.32 |
| uniform-b64-c512 | triton-split4-w4 | 108.5 | 108.0 to 108.5 | 96.7 | 623 | 0.41 | 0.35 |
| uniform-b64-c512 | triton-split8-w4 | 104.4 | 104.4 to 104.5 | 92.6 | 648 | 0.43 | 0.36 |
| uniform-b64-c1024 | gather-sdpa | 723.0 | 720.9 to 725.0 | 711.9 | 186 | 0.12 | 0.10 |
| uniform-b64-c1024 | sdpa-contiguous | 393.2 | 392.8 to 395.3 | 387.8 | 343 | 0.23 | 0.19 |
| uniform-b64-c1024 | triton-w1 | 159.7 | 157.7 to 159.8 | 137.4 | 843 | 0.55 | 0.47 |
| uniform-b64-c1024 | triton-w2 | 227.3 | 225.3 to 231.4 | 223.0 | 593 | 0.39 | 0.33 |
| uniform-b64-c1024 | triton-w4 | 266.2 | 264.2 to 268.3 | 264.7 | 506 | 0.33 | 0.28 |
| uniform-b64-c1024 | triton-w8 | 350.2 | 348.2 to 350.2 | 339.4 | 385 | 0.25 | 0.21 |
| uniform-b64-c1024 | triton-split2-w2 | 221.2 | 219.1 to 221.2 | 214.9 | 609 | 0.40 | 0.34 |
| uniform-b64-c1024 | triton-split4-w2 | 188.4 | 188.4 to 190.5 | 194.1 | 715 | 0.47 | 0.40 |
| uniform-b64-c1024 | triton-split8-w2 | 174.1 | 174.1 to 176.1 | 185.7 | 774 | 0.51 | 0.43 |
| uniform-b64-c1024 | triton-split2-w4 | 231.4 | 229.4 to 233.5 | 231.2 | 582 | 0.38 | 0.32 |
| uniform-b64-c1024 | triton-split4-w4 | 213.0 | 210.9 to 213.0 | 216.1 | 633 | 0.42 | 0.35 |
| uniform-b64-c1024 | triton-split8-w4 | 200.7 | 200.7 to 200.7 | 208.2 | 671 | 0.44 | 0.37 |
| uniform-b64-c2048 | gather-sdpa | 1462.2 | 1452.0 to 1468.4 | 1451.1 | 184 | 0.12 | 0.10 |
| uniform-b64-c2048 | sdpa-contiguous | 751.6 | 747.5 to 757.8 | 761.4 | 358 | 0.24 | 0.20 |
| uniform-b64-c2048 | triton-w1 | 292.9 | 290.8 to 296.4 | 276.7 | 918 | 0.60 | 0.51 |
| uniform-b64-c2048 | triton-w2 | 448.5 | 444.4 to 452.6 | 450.1 | 600 | 0.39 | 0.33 |
| uniform-b64-c2048 | triton-w4 | 526.3 | 524.3 to 528.4 | 532.6 | 511 | 0.34 | 0.29 |
| uniform-b64-c2048 | triton-w8 | 688.1 | 686.1 to 690.2 | 683.2 | 391 | 0.26 | 0.22 |
| uniform-b64-c2048 | triton-split2-w2 | 434.2 | 432.1 to 436.2 | 432.1 | 619 | 0.41 | 0.35 |
| uniform-b64-c2048 | triton-split4-w2 | 370.7 | 368.6 to 374.8 | 388.4 | 726 | 0.48 | 0.40 |
| uniform-b64-c2048 | triton-split8-w2 | 344.1 | 342.0 to 346.1 | 373.0 | 782 | 0.51 | 0.44 |
| uniform-b64-c2048 | triton-split2-w4 | 454.7 | 452.6 to 456.7 | 460.8 | 592 | 0.39 | 0.33 |
| uniform-b64-c2048 | triton-split4-w4 | 413.7 | 413.7 to 417.8 | 429.3 | 650 | 0.43 | 0.36 |
| uniform-b64-c2048 | triton-split8-w4 | 393.2 | 391.2 to 395.5 | 414.6 | 684 | 0.45 | 0.38 |
| uniform-b64-c4096 | gather-sdpa | 2914.8 | 2885.6 to 2926.6 | 2901.6 | 184 | 0.12 | 0.10 |
| uniform-b64-c4096 | sdpa-contiguous | 1488.9 | 1458.2 to 1497.1 | 1499.4 | 361 | 0.24 | 0.20 |
| uniform-b64-c4096 | triton-w1 | 559.1 | 557.1 to 563.2 | 552.4 | 961 | 0.63 | 0.54 |
| uniform-b64-c4096 | triton-w2 | 887.8 | 880.6 to 895.0 | 900.6 | 605 | 0.40 | 0.34 |
| uniform-b64-c4096 | triton-w4 | 1054.7 | 1050.6 to 1056.8 | 1066.4 | 510 | 0.33 | 0.28 |
| uniform-b64-c4096 | triton-w8 | 1361.9 | 1359.9 to 1366.0 | 1362.7 | 395 | 0.26 | 0.22 |
| uniform-b64-c4096 | triton-split2-w2 | 862.2 | 860.2 to 866.3 | 865.2 | 623 | 0.41 | 0.35 |
| uniform-b64-c4096 | triton-split4-w2 | 749.5 | 735.2 to 766.0 | 782.5 | 717 | 0.47 | 0.40 |
| uniform-b64-c4096 | triton-split8-w2 | 694.3 | 682.0 to 722.9 | 752.8 | 774 | 0.51 | 0.43 |
| uniform-b64-c4096 | triton-split2-w4 | 907.3 | 899.1 to 913.4 | 922.3 | 592 | 0.39 | 0.33 |
| uniform-b64-c4096 | triton-split4-w4 | 833.5 | 817.1 to 843.7 | 858.7 | 645 | 0.42 | 0.36 |
| uniform-b64-c4096 | triton-split8-w4 | 792.6 | 772.1 to 811.0 | 827.2 | 678 | 0.45 | 0.38 |

## The real length mix (batch 60)

| case | implementation | cold p50 us | p10 to p90 us | warm p50 us | GB/s | of copy | of spec |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| mix-s0 | gather-sdpa | 1005.5 | 995.3 to 1011.7 | 996.4 | 50 | 0.03 | 0.03 |
| mix-s0 | sdpa-contiguous | 577.5 | 575.5 to 581.6 | 582.2 | 87 | 0.06 | 0.05 |
| mix-s0 | triton-w1 | 213.0 | 210.9 to 213.0 | 150.3 | 235 | 0.15 | 0.13 |
| mix-s0 | triton-w2 | 248.8 | 247.8 to 251.9 | 194.7 | 201 | 0.13 | 0.11 |
| mix-s0 | triton-w4 | 233.5 | 231.4 to 235.5 | 183.7 | 215 | 0.14 | 0.12 |
| mix-s0 | triton-w8 | 262.1 | 260.1 to 264.2 | 209.6 | 191 | 0.13 | 0.11 |
| mix-s0 | triton-split2-w2 | 159.3 | 157.3 to 161.8 | 140.4 | 315 | 0.21 | 0.18 |
| mix-s0 | triton-split4-w2 | 112.6 | 108.5 to 119.0 | 101.2 | 445 | 0.29 | 0.25 |
| mix-s0 | triton-split8-w2 | 92.2 | 90.1 to 96.3 | 82.0 | 544 | 0.36 | 0.30 |
| mix-s0 | triton-split2-w4 | 159.7 | 153.6 to 172.0 | 132.6 | 314 | 0.21 | 0.18 |
| mix-s0 | triton-split4-w4 | 118.3 | 114.2 to 124.5 | 102.5 | 424 | 0.28 | 0.24 |
| mix-s0 | triton-split8-w4 | 98.3 | 96.3 to 102.4 | 86.1 | 510 | 0.33 | 0.28 |
| mix-s1 | gather-sdpa | 1306.6 | 1284.1 to 1314.8 | 1294.9 | 38 | 0.02 | 0.02 |
| mix-s1 | sdpa-contiguous | 742.4 | 739.3 to 747.5 | 751.6 | 67 | 0.04 | 0.04 |
| mix-s1 | triton-w1 | 274.4 | 272.4 to 274.4 | 196.1 | 180 | 0.12 | 0.10 |
| mix-s1 | triton-w2 | 317.4 | 315.4 to 319.5 | 246.3 | 156 | 0.10 | 0.09 |
| mix-s1 | triton-w4 | 292.9 | 290.8 to 292.9 | 224.7 | 169 | 0.11 | 0.09 |
| mix-s1 | triton-w8 | 315.4 | 315.4 to 317.4 | 247.0 | 157 | 0.10 | 0.09 |
| mix-s1 | triton-split2-w2 | 192.5 | 190.5 to 194.6 | 165.4 | 257 | 0.17 | 0.14 |
| mix-s1 | triton-split4-w2 | 127.0 | 122.9 to 133.1 | 109.5 | 390 | 0.26 | 0.22 |
| mix-s1 | triton-split8-w2 | 100.3 | 96.3 to 104.4 | 86.8 | 493 | 0.32 | 0.28 |
| mix-s1 | triton-split2-w4 | 191.5 | 182.3 to 204.8 | 165.0 | 258 | 0.17 | 0.14 |
| mix-s1 | triton-split4-w4 | 131.1 | 126.5 to 138.9 | 112.7 | 377 | 0.25 | 0.21 |
| mix-s1 | triton-split8-w4 | 106.5 | 102.4 to 108.6 | 90.9 | 465 | 0.31 | 0.26 |
| mix-s2 | gather-sdpa | 952.3 | 942.1 to 958.5 | 943.7 | 50 | 0.03 | 0.03 |
| mix-s2 | sdpa-contiguous | 553.0 | 550.9 to 555.0 | 554.7 | 85 | 0.06 | 0.05 |
| mix-s2 | triton-w1 | 200.7 | 200.7 to 202.8 | 143.1 | 235 | 0.15 | 0.13 |
| mix-s2 | triton-w2 | 239.6 | 239.6 to 243.7 | 197.8 | 197 | 0.13 | 0.11 |
| mix-s2 | triton-w4 | 223.2 | 223.2 to 225.3 | 180.2 | 211 | 0.14 | 0.12 |
| mix-s2 | triton-w8 | 256.0 | 254.0 to 258.0 | 207.8 | 184 | 0.12 | 0.10 |
| mix-s2 | triton-split2-w2 | 145.4 | 143.4 to 147.5 | 122.5 | 324 | 0.21 | 0.18 |
| mix-s2 | triton-split4-w2 | 106.5 | 102.4 to 110.6 | 93.6 | 443 | 0.29 | 0.25 |
| mix-s2 | triton-split8-w2 | 88.1 | 86.0 to 92.2 | 76.4 | 536 | 0.35 | 0.30 |
| mix-s2 | triton-split2-w4 | 155.6 | 145.4 to 167.9 | 129.5 | 303 | 0.20 | 0.17 |
| mix-s2 | triton-split4-w4 | 110.6 | 106.5 to 116.7 | 95.9 | 426 | 0.28 | 0.24 |
| mix-s2 | triton-split8-w4 | 92.2 | 92.1 to 96.3 | 80.2 | 512 | 0.34 | 0.29 |
| mix-s3 | gather-sdpa | 614.4 | 612.4 to 618.5 | 604.1 | 84 | 0.06 | 0.05 |
| mix-s3 | sdpa-contiguous | 370.7 | 368.6 to 370.7 | 364.0 | 139 | 0.09 | 0.08 |
| mix-s3 | triton-w1 | 137.2 | 135.2 to 137.2 | 96.3 | 376 | 0.25 | 0.21 |
| mix-s3 | triton-w2 | 170.0 | 167.9 to 172.0 | 142.9 | 303 | 0.20 | 0.17 |
| mix-s3 | triton-w4 | 165.9 | 165.5 to 167.9 | 142.1 | 311 | 0.20 | 0.17 |
| mix-s3 | triton-w8 | 194.6 | 192.5 to 194.6 | 169.8 | 265 | 0.17 | 0.15 |
| mix-s3 | triton-split2-w2 | 114.7 | 112.6 to 116.7 | 103.6 | 449 | 0.30 | 0.25 |
| mix-s3 | triton-split4-w2 | 96.3 | 92.2 to 100.4 | 86.7 | 535 | 0.35 | 0.30 |
| mix-s3 | triton-split8-w2 | 83.5 | 81.5 to 85.6 | 74.2 | 617 | 0.41 | 0.34 |
| mix-s3 | triton-split2-w4 | 127.0 | 122.9 to 133.1 | 114.5 | 406 | 0.27 | 0.23 |
| mix-s3 | triton-split4-w4 | 102.4 | 100.3 to 106.5 | 90.1 | 503 | 0.33 | 0.28 |
| mix-s3 | triton-split8-w4 | 92.2 | 90.1 to 94.2 | 80.4 | 559 | 0.37 | 0.31 |

## The lever test

- share_of_step: 0.491
- step_speedup_bound: 1.965
- best_variant: triton-split8-w2
- best_speedup_over_current: 2.680
- **candidate: triton-split8-w2 is 2.68 times faster than the current kernel; adopting it needs its own plan and the gates of D-025 and D-020 again**

## Predictions of D-031 (amendment 1), each held or missed

| prediction | written | measured | verdict |
| --- | --- | --- | --- |
| (1') current kernel, mix, microseconds per layer | 200 to 320 | 244 | **held** |
| (1') current kernel, share of measured copy bandwidth | 0.08 to 0.20 | 0.141 | **held** |
| (2) gather path over current kernel, mix | at least 3 | 3.97 | **held** |
| (3') best split-KV over current kernel, mix | at least 1.3 | 2.68 | **held** |
| (4) current kernel over best warp count, mix | at most 1.15 | 1.18 | **missed** |
| (6') attention's share of the decode step | 0.45 to 0.60 | 0.49 | **held** |
| (5) current kernel over FlashAttention, mix | 1.5 to 4 | not evaluable | **not evaluable** |

An implementation reached 63% of the measured copy bandwidth: close to what the card allows at these shapes.
