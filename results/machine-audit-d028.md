# Machine audit

Other users' CPU is in cores (1.0 = one core busy). Samples are those the monitor took between the run's start and finish (server start-up included). A run with no coverage is not known to be clean.

| sweep | run | samples | other CPU mean | other CPU peak | other GPU procs | power-capped samples | slowdown samples | peak temp C | min clock ratio | flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| d028-sat-rtx5090-seed0 | b64-w0-r32 | 44 | 0.09 | 0.14 | 0 | 1 | 0 | 51 | 0.93 | clean |
| d028-sat-rtx5090-seed0 | b64-w0-r48 | 58 | 0.08 | 0.29 | 0 | 1 | 0 | 53 | 0.93 | clean |
| d028-sat-rtx5090-seed1 | b64-w0-r32 | 42 | 0.08 | 0.16 | 0 | 1 | 0 | 53 | 0.93 | clean |
| d028-sat-rtx5090-seed1 | b64-w0-r48 | 58 | 0.09 | 0.14 | 0 | 1 | 0 | 55 | 0.93 | clean |
| d028-sat-rtx5090-seed2 | b64-w0-r32 | 44 | 0.10 | 0.16 | 0 | 1 | 0 | 54 | 0.93 | clean |
| d028-sat-rtx5090-seed2 | b64-w0-r48 | 58 | 0.10 | 0.16 | 0 | 0 | 0 | 57 | 0.93 | clean |
| d028-sat-rtx5090-seed3 | b64-w0-r32 | 43 | 0.09 | 0.18 | 0 | 0 | 0 | 56 | 0.93 | clean |
| d028-sat-rtx5090-seed3 | b64-w0-r48 | 57 | 0.07 | 0.13 | 0 | 0 | 0 | 56 | 0.93 | clean |

8 runs; 8 clean; 0 flagged.
