# D-031: the decode-attention kernel in isolation

Device cuda, bfloat16, one layer of decode attention. Copy bandwidth measured in this session: 1521 GB/s (specified 1792). GB/s is the minimum bytes a step must read over the cold median time. Figures are medians of cold-cache repetitions (L2 flushed first).

## Implementations

| name | gate | fp32 error | bf16 error | bf16 limit | note |
| --- | --- | ---: | ---: | ---: | --- |
| flash-attn-paged | FAILED | - | - | - | AttributeError: module 'vllm.vllm_flash_attn' has no attribute 'flash_attn_with_kvcache' |

## The lever test

- **not evaluable: the current kernel was not timed on the mix**

## Predictions of D-031 (amendment 1), each held or missed

| prediction | written | measured | verdict |
| --- | --- | --- | --- |
| (1') current kernel, mix, microseconds per layer | 200 to 320 | not evaluable | **not evaluable** |
| (1') current kernel, share of measured copy bandwidth | 0.08 to 0.20 | not evaluable | **not evaluable** |
| (2) gather path over current kernel, mix | at least 3 | not evaluable | **not evaluable** |
| (3') best split-KV over current kernel, mix | at least 1.3 | not evaluable | **not evaluable** |
| (4) current kernel over best warp count, mix | at most 1.15 | not evaluable | **not evaluable** |
| (6') attention's share of the decode step | 0.45 to 0.60 | not evaluable | **not evaluable** |
| (5) current kernel over FlashAttention, mix | 1.5 to 4 | not evaluable | **not evaluable** |
