# Engine-thread phase report (D-028)

Shares of the scheduler-step time unless stated. `other` is the step time not inside the three timed phases.

| seed | req/s | decode | admission | other | ms per decode step | ms per prompt | prompts per decode step | tokens per prompt | route+inbox of thread | idle of thread |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 29.17 | 61% | 38% | 0.2% | 8.10 | 12.3 | 0.42 | 328 | 7.0% | 0.3% |
| 1 | 29.42 | 58% | 42% | 0.2% | 7.97 | 13.2 | 0.43 | 325 | 7.0% | 0.3% |
| 2 | 29.22 | 60% | 39% | 0.2% | 8.25 | 12.5 | 0.43 | 324 | 6.7% | 0.3% |
| 3 | 30.04 | 60% | 39% | 0.2% | 7.94 | 12.2 | 0.43 | 324 | 7.3% | 0.3% |

## Against the predictions fixed in D-028

| quantity | mean | range |
| --- | ---: | --- |
| admission share of step time | 0.397 | 0.2 to 0.35: OUTSIDE |
| decode share of step time | 0.598 | 0.5 to 0.7: inside |
| room and other share of step time | 0.002 | 0 to 0.05: inside |
| route plus inbox share of thread time | 0.070 | 0 to 0.05: OUTSIDE |
| ms per admitted prompt | 12.539 | 5 to 12: OUTSIDE |
