# Machine audit

Other users' CPU is in cores (1.0 = one core busy). Samples are those the monitor took between the run's start and finish (server start-up included). A run with no coverage is not known to be clean.

| sweep | run | samples | other CPU mean | other CPU peak | other GPU procs | power-capped samples | slowdown samples | peak temp C | min clock ratio | flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| d034-sat-splits1-rtx5090-seed0 | b64-w0-r48 | 63 | 0.00 | 0.01 | 0 | 0 | 0 | 49 | 0.93 | clean |
| d034-sat-splits8-rtx5090-seed0 | b64-w0-r48 | 56 | 0.00 | 0.01 | 0 | 0 | 0 | 53 | 0.93 | clean |
| d034-sat-splits1-rtx5090-seed1 | b64-w0-r48 | 61 | 0.00 | 0.01 | 0 | 0 | 0 | 53 | 0.93 | clean |
| d034-sat-splits8-rtx5090-seed1 | b64-w0-r48 | 55 | 0.00 | 0.01 | 0 | 1 | 0 | 54 | 0.93 | clean |
| d034-sat-splits1-rtx5090-seed2 | b64-w0-r48 | 60 | 0.00 | 0.01 | 0 | 1 | 0 | 54 | 0.93 | clean |
| d034-sat-splits8-rtx5090-seed2 | b64-w0-r48 | 58 | 0.00 | 0.02 | 0 | 0 | 0 | 54 | 0.93 | clean |
| d034-sat-splits1-rtx5090-seed3 | b64-w0-r48 | 61 | 0.00 | 0.01 | 0 | 0 | 0 | 55 | 0.93 | clean |
| d034-sat-splits8-rtx5090-seed3 | b64-w0-r48 | 54 | 0.00 | 0.01 | 0 | 1 | 0 | 55 | 0.93 | clean |

8 runs; 8 clean; 0 flagged.
