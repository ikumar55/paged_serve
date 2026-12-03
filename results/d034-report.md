# Paired comparison at saturation: splits8 against splits1

Primary metric: successful requests per second completed between 15 s and 50 s, paired by seed. A run that fails a validity rule is listed with its reasons and is not used.

## Every run

| arm | seed | offered | whole-run req/s | window req/s | tokens/s | ok / sent | peak in flight | valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| splits1 | 0 | 48 | 27.5 | 29.2 | 3984 | 2880/2880 | 1276 | yes |
| splits8 | 0 | 48 | 31.8 | 31.8 | 4608 | 2880/2880 | 1073 | yes |
| splits1 | 1 | 48 | 28.6 | 27.6 | 4105 | 2880/2880 | 1241 | yes |
| splits8 | 1 | 48 | 32.8 | 33.2 | 4707 | 2880/2880 | 993 | yes |
| splits1 | 2 | 48 | 28.7 | 28.0 | 4119 | 2880/2880 | 1291 | yes |
| splits8 | 2 | 48 | 30.2 | 29.8 | 4344 | 2880/2880 | 1221 | yes |
| splits1 | 3 | 48 | 28.7 | 28.4 | 4157 | 2880/2880 | 1196 | yes |
| splits8 | 3 | 48 | 32.6 | 32.7 | 4718 | 2880/2880 | 1036 | yes |

## Paired ratios

| seed | ratio |
| ---: | ---: |
| 0 | 1.089 |
| 1 | 1.202 |
| 2 | 1.064 |
| 3 | 1.149 |

Mean (min to max): 1.126 (1.064 to 1.202) over 4 valid pairs.

**Verdict by the plan's rule (met: mean at least 1.1 and no seed below 1.03; small: mean at least 1.03; failed: below; unresolved: under 3 pairs): met.**

## Phase shares of the engine thread's step (server counters, valid runs)

| arm | runs | decode | admission | ms per decode step |
| --- | ---: | ---: | ---: | ---: |
| splits1 | 4 | 0.594 (0.580 to 0.607) | 0.400 (0.389 to 0.415) | 8.26 (8.15 to 8.41) |
| splits8 | 4 | 0.511 (0.502 to 0.516) | 0.483 (0.478 to 0.491) | 6.24 (6.16 to 6.44) |

## Real-mix decode step with graphs (ms, median per seed)

| arm | per seed | mean |
| --- | --- | ---: |
| splits1 | 7.93, 9.10, 7.76, 6.57 | 7.84 |
| splits8 | 5.47, 5.64, 5.30, 5.16 | 5.39 |

## Predictions of D034, each held or missed

| prediction | written | measured | verdict |
| --- | --- | --- | --- |
| (2) real-mix decode step with graphs, split arm, ms | 5.2 to 6.2 | 5.39 | **held** |
| (3) saturated throughput, split over unsplit | 1.12 to 1.30 | 1.126 | **held** |
| (4) decode share of the thread's step, split arm | 0.48 to 0.55 | 0.511 | **held** |
