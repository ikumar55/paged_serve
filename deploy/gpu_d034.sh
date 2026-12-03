#!/usr/bin/env bash
# D-034: adopt the split-KV decode kernel? The plan, criteria and predictions are in docs/decisions.md.
# In this order: self-test; the GPU tests of both kernels (A1); the D-033 accuracy test with the split-KV
# kernel (A3, and the graph replays, A4); fp32 greedy identity against Hugging Face with the split-KV
# kernel on the frozen prompts and the shared-prefix prompts (A2); the real-mix decode step with graphs,
# 1 split against 8 (prediction 2); then the speed test: engine at saturation, batch 64, 48 req/s offered,
# kernel and CUDA graphs on in both arms, the arms differing only in --decode-splits (1 against 8), four
# seeds, interleaved by seed with the order alternating, the sharded load generator, the open-file limit
# raised and recorded, self-test before every seed. About 35 minutes.
# Expects ~/pagedserve_work/tmp/d025-code.tgz (a `git archive` of the commit to measure) and tmp/COMMIT.
# Everything stays under ~/pagedserve_work. Result files are write-once.
. "$(dirname "$0")/gpu_d030_lib.sh"   # log, selftest, raise_fd_limit, shard_count, setup_session, end_session
TAG=d034
FROZEN=results/greedy-eval-rtx5090-bf16.json
refuse_if_exists "results/machine-monitor-$TAG.jsonl" results/kl-perplexity-rtx5090-d034.json \
    results/d034-gpu-tests.log results/d034-step-splits1-rtx5090.json results/d034-step-splits8-rtx5090.json

setup_session $TAG
selftest $TAG-start

# A1: the kernels' own GPU tests (the unsplit and split-KV kernels, the CUDA-graph decoder)
"$ENGINE_PY" -m pytest -m gpu tests/test_paged_attention_gpu.py tests/test_split_attention_gpu.py \
    tests/test_cuda_graph_gpu.py -q -s -p no:cacheprovider > results/d034-gpu-tests.log 2>&1
log "gpu tests exit $?"

# A3 and A4: KL and perplexity on real text with the split-KV kernel (eight splits, two warps), graphs included
"$ENGINE_PY" -m bench.kl_perplexity --model-dir "$MODEL" --out results --label rtx5090-d034 \
    --decode-splits 8 --decode-warps 2
log "kl-perplexity (8 splits) exit $?"

# A2: fp32 greedy identity to Hugging Face with the split-KV kernel, eager and with graphs
for spec in "frozen eager" "prefix eager" "frozen graphs"; do
  set -- $spec
  if [ "$1" = frozen ]; then
    extra=(--prompts-from "$FROZEN")
  else
    extra=(--prompts 50 --shared-prefix-groups 8 --shared-prefix-len 1024 --shared-prefix-suffix 64)
  fi
  graphs=()
  [ "$2" = graphs ] && graphs=(--cuda-graphs)
  "$ENGINE_PY" -m bench.scheduler_eval --model-dir "$MODEL" --out results \
      --label "rtx5090-fp32-$1-$2-d034" --device cuda --dtype float32 --tokens 64 \
      --paged-attention-kernel --decode-splits 8 --decode-warps 2 "${extra[@]}" "${graphs[@]}"
  log "scheduler-eval fp32 $1 $2 (8 splits) exit $?"
done

# the real-mix decode step with graphs, 1 split then 8 splits (the lever test's denominator, remeasured)
for splits in 1 8; do
  "$ENGINE_PY" -m bench.profile_decode --model-dir "$MODEL" --batch-sizes 64 --steps 40 \
      --mix-seeds 0,1,2,3 --mix-batch 60 --mix-attention triton-graphs --skip-profile \
      --decode-splits $splits --out results/d034-step-splits$splits-rtx5090.json
  log "step profile ($splits splits) exit $?"
done

# speed: paired, interleaved by seed, the arms differ only in --decode-splits
RATE=48
for seed in 0 1 2 3; do
  selftest "$TAG-s$seed"
  if [ $((seed % 2)) -eq 0 ]; then order="1 8"; else order="8 1"; fi
  for splits in $order; do
    extra=(--server-arg=--paged-attention-kernel --server-arg=--cuda-graphs)
    [ "$splits" != 1 ] && extra+=(--server-arg=--decode-splits="$splits")
    "$ENGINE_PY" -m bench.sweep --system engine --model "$MODEL" \
        --out "results/d034-sat-splits$splits-rtx5090-seed$seed" --server-env results/env-engine.json \
        --batch-sizes 64 --rates $RATE --kv-cache-gb 8 --seed "$seed" \
        --loadgen-arg=--shards="$SHARDS" "${extra[@]}" --resume
    log "saturation, $splits splits, seed $seed exit $?"
  done
done
selftest $TAG-end

end_session $TAG
log "D034-DONE"
