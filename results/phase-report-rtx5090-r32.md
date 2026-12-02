# Engine-thread phase report (D-028)

Shares of the scheduler-step time unless stated. `other` is the step time not inside the three timed phases.

| seed | req/s | decode | admission | other | ms per decode step | ms per prompt | prompts per decode step | tokens per prompt | route+inbox of thread | idle of thread |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 28.18 | 61% | 38% | 0.2% | 8.34 | 12.7 | 0.41 | 333 | 7.2% | 0.5% |
| 1 | 29.75 | 61% | 39% | 0.2% | 7.70 | 12.0 | 0.40 | 322 | 7.0% | 0.5% |
| 2 | 27.79 | 61% | 39% | 0.2% | 8.36 | 13.0 | 0.41 | 328 | 7.1% | 0.4% |
| 3 | 28.82 | 61% | 39% | 0.2% | 7.95 | 12.6 | 0.40 | 329 | 6.7% | 0.4% |

## Against the predictions fixed in D-028

| quantity | mean | range |
| --- | ---: | --- |
| admission share of step time | 0.387 | 0.2 to 0.35: OUTSIDE |
| decode share of step time | 0.609 | 0.5 to 0.7: inside |
| room and other share of step time | 0.002 | 0 to 0.05: inside |
| route plus inbox share of thread time | 0.070 | 0 to 0.05: OUTSIDE |
| ms per admitted prompt | 12.570 | 5 to 12: OUTSIDE |
