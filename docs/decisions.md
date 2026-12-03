# Design decisions

Each entry records what was decided, why, what else was considered, and the **measured** effect. The
measured-effect field stays "not yet measured" until a benchmark result file exists to cite; no
estimates are recorded here as if they were results.

## Summary of the entries (as of 2026-11-24; the entries below are the record)

| Entry | Subject | Where it stands |
| --- | --- | --- |
| D-001 | Model | Llama-3.2-1B-Instruct (TinyLlama as ungated fallback); decided |
| D-002 | Forward pass | plain PyTorch; bit-identical to Hugging Face in fp32 on CPU; the GPU contract was revised after measurement (D-019) |
| D-003 | Attention path | gather first, kernels only after profiling; profiled: launch-bound at small batches, GPU-bound on a real length mix |
| D-004 | Scheduler | built; equals Hugging Face on real weights, including forced preemptions (fp32) |
| D-005 | Prefix cache | built; 89 to 92% hit rate on the shared-prefix workload, median time to first token 17 to 22% lower |
| D-006 | Baselines | Hugging Face static batching and a pinned vLLM; measured on one RTX 5090 (D-019) |
| D-007 | Router policies | four policies built; compared only on a mock fleet; `/health` fixed on 2026-11-24 after a Kubernetes test |
| D-008 | Mock backend | built; placeholder timings, used for router, CI and deployment work |
| D-009 to D-014 | Tooling, tolerances, one extension chosen later, forward-pass notes, reference pitfalls, load generator | decided and built; the extension (D-011) became the simulator (D-024) |
| D-015 | Hugging Face baseline | measured on an RTX A6000 and again on the RTX 5090 |
| D-016 | Determinism self-test | before every GPU measurement; caught a faulty GPU once (its results were retracted) |
| D-017 | RTX 5060 Ti machine | the stack validated there; never benchmarked |
| D-018 | Rented GPU | draft; not used (the Capsule machine of D-019 was used) |
| D-019 | The benchmark machine and the three-way comparison | done: Hugging Face 9.0, this engine 14.2, vLLM 59.6 (32 sequences) and at least 82.6 (64 sequences) req/s at saturation |
| D-020 | CUDA graphs | built on the kernel path; **strict bf16 gate failed** (outputs not hash-identical to the eager kernel); diagnostic 1.40 times at saturation; not a claim |
| D-021 | Where the server loses capacity | the real length mix doubles the step cost, the cache costs under 1%, the server adds 19 to 31%; the gather arm hit a 997-request in-flight ceiling |
| D-022 | Router on real replicas | planned with an amendment; harness option `--backend llama` and the session script built and CPU-tested; nothing run |
| D-023 | What paging buys | planned; nothing run |
| D-024 | Calibrated simulator | planned; nothing run |
| D-025 | In-place decode-attention kernel | built; fp32 correct; **strict bf16 gate failed**; diagnostic 1.55 times at saturation (1.43 in a steady-state window); not a claim |
| D-026 | Kernel's bf16 accuracy against fp32 | all four criteria met; criteria chosen after the fact |
| D-027 | Graph path's bf16 accuracy against fp32 | all four criteria met; criteria chosen after the fact; rerun 2026-12-01 put the replay counts on record (63 replays, bucket 56, 378 padded rows) and reproduced the numbers |
| D-028 | Engine-thread time with kernel and graphs | **measured 2026-12-01:** admission 39.7% of the step (predicted 20 to 35%, missed), decode 59.8%; **D-029 (batched prefill) is triggered**; routing and inbox 7.0% (predicted under 5%, missed) |
| D-033 | A sensitive bf16 accuracy test on real text (KL and perplexity, Hugging Face fp32 as the independent truth) | **run 2026-12-01: all 11 criteria met**; kernel and graphs over gather: KL 1.0017 times, perplexity +0.037%; engine bf16 is 1.3 to 1.5% above Hugging Face bf16 in KL |
| D-030 | Matched same-session comparison with vLLM | planned 2026-11-25 with arms, validity rules, predictions and how the ratio may be stated; tools built and CPU-tested the same day (sharded generator, null server, report, two session scripts; 76 tests, 37 breakages caught); optional bucketed-gather arm not built; nothing run |
| D-031 | Is the decode-attention kernel the lever? (isolated GB/s, other implementations, split-KV) | **run 2026-12-01:** attention is 0.49 of the decode step; split-KV (8 splits) is **2.68 times faster than the current kernel** on the real mix in isolation (4.1 to 7.9 times at batch 8 or less); the split-KV kernel compiled and passed its gates first time; FlashAttention and FlashInfer not measured (adapter failed / import failed); adoption needs D-034 |
| D-029 | Batched prefill (admit several waiting prompts in one forward pass) | planned 2026-12-01 after D-028 triggered it: an offline cost-curve gate first (can stop the plan), then an admission policy that gathers slots; criteria and predictions fixed; nothing built or run |
| D-034 | Adopt the split-KV decode kernel in the engine | **run 2026-12-02: accuracy criteria all met** (fp32 50 of 50 identical to Hugging Face; KL 1.006 times, perplexity +0.016%) **and speed met: 1.126 times at saturation (1.064 to 1.202, four seeds paired)**; decode step 7.84 to 5.39 ms; admission is now 48% of the thread's step |

Not yet entries: generality on a second model (D-032); see
`docs/roadmap.md`.

## Principles

- **Correctness before speed.** Every optimization lands with a test showing that outputs did not
  change.
- **Profile before optimizing.** Each change and its measured effect is recorded in the change log
  at the bottom of this file.
- **Honest benchmarks.** Every result file records GPU model, driver, CUDA version, library versions,
  git commit and the exact command. Baselines run on the same model, dtype and maximum length, and
  results report where this engine is slower.
- **My own implementation.** Ideas come from public papers and documentation and are attributed
  below. No code is copied from vLLM, SGLang or other projects.
- **Public models and data only.** Weights and API tokens are never committed.

## Decisions

### D-001 Model: Llama-3.2-1B-Instruct, with TinyLlama as ungated fallback

- **Status:** decided; license accepted and the weights verified (see D-002 and D-010).
- **Decision:** Develop against Llama-3.2-1B-Instruct. Use TinyLlama-1.1B for bring-up if the
  Llama license is not yet accepted, and keep the model loader config-driven so a second
  architecture is cheap to add.
- **Why:** Llama 3.2 is widely recognized and small enough to benchmark on one GPU. It differs from
  older Llama checkpoints in two ways that silently break logit matching if missed: tied input and
  output embeddings, and Llama-3-style RoPE frequency scaling. The tiny test configs cover both.
- **Alternatives:** TinyLlama only (simpler, but less representative); Qwen3-0.6B (ungated, modern,
  but adds query/key normalization to the forward pass).
- **Measured effect:** n/a.

### D-002 Forward pass in plain PyTorch; Hugging Face only as a test reference

- **Status:** decided.
- **Decision:** Reimplement RoPE, grouped-query attention, RMSNorm and SwiGLU directly and load the
  public weights. Hugging Face model classes are used only in `tests/` and baselines.
- **Why:** The project is about the serving internals; wrapping a library model would hide them.
  Having a deterministic reference model in tests makes every later change checkable.
- **Measured effect:** On four tiny random-weight configurations (plain, tied embeddings,
  Llama-3 RoPE scaling, both), CPU, fp32, batch 3 by 21 tokens, the max absolute logit difference
  against the Hugging Face reference was 0.0 (bit-identical) in a local run. This is a
  tiny-model check only; the real-model comparison waits for the weights. The test enforces a
  bound of 1e-4, tighter than the 1e-3 target in D-010. As a sanity check that the tests can
  fail, deliberately breaking the model gave: RoPE scaling dropped 6.15, RoPE theta off by 1%
  0.043, RMSNorm epsilon 1e-5 to 1e-3 0.036 (max absolute logit difference).

  **Real model (Llama-3.2-1B-Instruct, fp32, CPU, local run, `make test-real`):** the max
  absolute logit difference against the Hugging Face reference was 0.0 (bit-identical) over 50
  prompts (10 sentences, 40 random token sequences of 4 to 32 tokens) and on one 2048-token
  prompt; greedy generation matched on 8 of 8 prompts over 24 tokens. The target in D-010 is
  1e-3. Exact equality reflects both implementations running the same operations in the same
  order on CPU in fp32; it should not be expected on a GPU, in bf16 or with custom kernels, where
  the 1e-3 bound is the contract. Sensitivity of these tests, measured by deliberately breaking
  the model: dropping RoPE scaling changes logits by 0.086 on a 32-token prompt and 0.78 on a
  2048-token prompt, and a 1% error in RoPE theta by 0.0054 and 0.028, all above 1e-3, which is
  why a long prompt is included. This is a small sample; the planned 200-prompt, 64-token
  evaluation is run by `bench/greedy_eval.py` (results below).

  **Correction: the GPU paragraph that follows is superseded and must not be cited.** The GPU
  it was measured on was later found to return different results for identical inputs. An
  elementwise `silu(x) * y` on unchanged inputs gave a different result in 1020 of 3000
  repeats, always in the same few rows; a whole-model forward pass differed by up to 0.45 in
  logit space between two identical calls; a float64 CPU reference put Hugging Face's own GPU
  output up to 0.9 away from the truth while its CPU output stayed within 3e-5. ECC counters
  were clean, so ECC did not catch it, and a single linear layer and the attention kernels
  passed in isolation. Whether the cause is that GPU or the CUDA 13.2 runtime on a driver that
  advertises CUDA 13.0 is not yet established. The figures below, the "noise floor" reading and
  the "bit-identical to Hugging Face" observation all assumed a GPU that computes the same thing
  twice, so none of them is evidence. They stay only so the record shows what was measured. The
  GPU checks will be re-run on a GPU that first passes a determinism self-test, and every GPU
  result file will record that self-test.

  **Superseded: real model on GPU (Llama-3.2-1B-Instruct, one NVIDIA RTX PRO 6000 Blackwell
  Workstation Edition with 96 GB, driver 580.178.04, torch 2.15.0+cu132, TF32 disabled,
  `make test-gpu`):**
  this is a workstation GPU, not a datacenter one, so nothing here transfers to an A100 or H100.
  In fp32 the max absolute logit difference against the Hugging Face fp32 CPU reference was
  2.0e-4 over the same 50 prompts and 9.2e-6 on the 2048-token prompt, inside the 1e-3 target.
  Hugging Face's own GPU output differs from its own CPU output by 2.0e-4 and 4.4e-5 on those
  prompts, so these differences are the GPU's numerical noise floor, not engine error. Against
  Hugging Face on the same GPU the engine's logits were bit-identical (max absolute difference
  0.0 over the 50 prompts). Both call the same kernels at these shapes, so that is an observation
  about this setup, not a guarantee, and the 1e-3 bound stays the contract. One run each; the
  prompts are the ones used for the CPU numbers above.

  **Real model on GPU, re-measured on a GPU that passed the self-test (D-016):** one NVIDIA RTX
  A6000 (48 GB, driver 580.126.20), torch 2.15.0+cu132, TF32 disabled. Again a workstation GPU,
  not a datacenter one. `make test-gpu` gave the same numbers on three runs. In fp32 the max
  absolute logit difference against the Hugging Face fp32 CPU reference was **7.9e-4** over the
  50 prompts (79% of the 1e-3 target) and 1.8e-5 on the 2048-token prompt; against Hugging Face on
  the same GPU it was exactly 0.0. The size of the first number is explained by a float64
  reference (`tests/fp64_truth_report.py`, largest logit 31.5): against it, Hugging Face fp32 on
  CPU is off by at most 3.7e-4 (median 2.6e-5), Hugging Face fp32 on this GPU by 4.2e-4 (median
  3.0e-5) and this engine on the GPU by 4.2e-4 (median 3.0e-5); on the 2048-token prompt 6.7e-6,
  1.8e-5 and 1.8e-5. So any fp32 implementation, CPU or GPU, is up to about 4e-4 from the truth,
  and two of them differ by up to about the sum, which is the 7.9e-4. This corrects the earlier
  reading of that difference as a property of the GPU. It also means the 1e-3 target leaves a
  margin of about 2.5 times the error of a single implementation, and that matching Hugging
  Face here means being as accurate as it is, not sharing its mistakes.

  **Greedy decoding, 200 prompts x 64 tokens** (`bench/greedy_eval.py`, commit d95f200, result files
  in `results/`): 80 prose and 60 code windows of this repository's own text plus 60 random-token
  sequences (the ids and a hash of the set are stored in each file), engine against Hugging Face
  `generate` on the same GPU and in the same dtype, EOS disabled so every output has 64 tokens.
  fp32: 200 of 200 outputs identical (95% interval 98.1% to 100%), the top-1 prediction agrees at
  all 12,800 teacher-forced steps, and the max logit difference over all of them is 0.0. bf16:
  200 of 200 identical, 12,800 of 12,800 steps agree, max logit difference 0.0. That is one
  model, one GPU and one prompt set, so it is a measurement and not a guarantee. Against the
  golden reference (Hugging Face fp32 on CPU, same prompts, engine in fp32 on the GPU): also 200
  of 200 identical and 12,800 of 12,800 steps in agreement; the max logit difference over all
  steps was 2.4e-4, consistent with the ~4e-4 fp32 error scale above, and only 2 of the 12,800
  steps had a top-2 gap small enough (at most twice that difference) for a flip to be possible,
  neither of which flipped. The GPU may be
  shared with other users (utilization of 12 to 23% appeared with no visible process of ours),
  which cannot affect these correctness results but would affect any latency measurement.

### D-003 Attention path: gather first, CUDA graphs before custom kernels

- **Status:** decided.
- **Decision:** Start with gather-based paged attention in PyTorch (correct, slow). Prefill stays
  gather/SDPA-based. Decode speed comes first from CUDA graphs and removing Python overhead. A
  Triton paged-attention decode kernel, tested against the gather version, is an optional stretch.
- **Why:** For a model this small at modest batch sizes, decode is dominated by kernel-launch and
  Python overhead, so CUDA graphs are expected to give the larger and lower-risk win. This is a
  hypothesis to confirm with profiling, not a result.
- **Measured effect:** the hypothesis was profiled (2026-11-23, RTX 5090, bf16, 16-token blocks,
  prompts of 256 tokens, `bench/profile_decode.py`, `results/profile-decode-rtx5090.json`, 40
  decode steps per batch size, machine monitor running and quiet); **no speed change has been made
  yet.** One decode step of the engine as it is:

  | Batch | Wall ms/step | GPU busy ms/step | GPU idle | Kernels/step | Attention | Gather/copy | Matmul |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 1 | 7.63 | 2.98 | 61% | 919 | 12% | 11% | 58% |
  | 8 | 9.57 | 4.13 | 57% | 935 | 12% | 12% | 59% |
  | 32 | 9.94 | 4.78 | 52% | 983 | 26% | 18% | 41% |
  | 64 | 10.20 | 6.24 | 39% | 983 | 35% | 21% | 32% |

  Reading it. (1) The step is launch-bound: about 920 to 980 kernels per step (57 to 61 per
  layer), each costing 8 to 10 microseconds of wall time, and the GPU sits idle for 52 to 61% of
  the step up to batch 32. The wall time of a step (7.6 to 10.2 ms) matches the inter-token
  latency measured through the server at low load (9 to 11 ms at 2 to 4 req/s), so the HTTP layer
  is not the main cost there. **At saturation the step is about 2.5 times slower than this
  profile:** at 16 req/s with batch 64 the server's median inter-token latency is 22 to 27 ms, and
  in the saturation runs one scheduler step takes 25 to 30 ms (batch 64) while the engine thread
  spends 97 to 98% of its time inside the step (D-021, pass 5), so the extra time is inside the
  scheduler step under the real workload (its length mix, the prefix-cache bookkeeping, the
  prefills), not in routing tokens or an idle thread. **A later profile on the real length mix
  (D-020) shows this table misleads for the saturated engine:** with sequences of mixed lengths
  the step is 14.6 to 25.4 ms, the GPU is busy 88 to 93% of it, and attention plus the gather are
  84% of GPU time, so the saturated step is GPU-bound, not launch-bound. This profile, with fixed
  256-token sequences, describes the step at low load and small batches only. If every launch gap were
  removed (CUDA graphs) the step could not fall below its GPU busy time: **4.8 ms at batch 32, 2.1
  times faster at most**, an upper bound that ignores graph replay cost and the dynamic shapes of
  the gather. (2) It is not only launch overhead. The GPU busy time alone (4.1 ms at batch 8, 4.8
  at batch 32) is already above vLLM's whole inter-token latency of 2 to 3 ms at 16 req/s (the
  batch sizes are not matched, so this is indicative), and attention plus the gather and copy
  kernels take 44% of the GPU time at batch 32 and 56% at batch 64, rising with batch and context:
  the cost of rebuilding contiguous keys and values every layer and every step, then a masked
  attention over the padding. Matmul time at batch 1 (about 1.7 ms) is near the time to read the
  2.5 GB of weights once at this GPU's memory bandwidth (about 1.4 ms), so the weights are not the
  problem at small batch. (3) So **both** levers matter: CUDA graphs or fewer, fused kernels for the
  launch overhead, and a fused paged-attention kernel (reading blocks in place) for the gather.
  Which is larger in end-to-end throughput is untested. One GPU, one prompt length, bf16.

### D-004 Scheduler: iteration-level batching, admission by free blocks, preemption by recompute

- **Status:** decided.
- **Decision:** Waiting and running queues, one scheduling decision per forward pass, admission
  gated on free blocks, and preemption by recomputing the evicted sequence when the pool runs out.
- **Why:** Recompute avoids a swap path and CPU memory pool, keeping the first version small.
- **Alternatives:** Swapping KV blocks to CPU memory (more code, more failure modes).
- **Implementation (`engine/scheduler.py`, `engine/paged_cache.py`):** each step first makes room
  for every running sequence's next token, preempting the newest running sequence by recompute
  when the pool is short (it has produced the least, so recomputing it wastes the least); then
  runs one batched decode over sequences of different lengths (block tables gathered into a
  padded tensor with an attention mask); then admits waiting requests that fit and prefills them
  one at a time. A step that preempted does not admit, to avoid evicting again at once. A request
  that could never fit in the pool alone is refused when submitted, so the oldest running
  sequence can always finish. Prefill is not chunked, so a long prompt delays the decode of the
  others for that step.
- **Measured effect on speed (2026-11-23, RTX 5090, D-019):** through the server with this
  scheduler the engine delivers 14.4 req/s at 16 req/s offered against 9.0 for Hugging Face static
  batching (1.6 times; four seeds, ranges 13.5 to 15.1 and 8.4 to 9.4), whose static batches wasted
  48 to 63% of their decode slots in pass 1; the engine keeps up to about 12 req/s. A decode step
  costs 7.6 to 10.2 ms from batch 1 to 64 (D-003), so a larger batch is almost free and the
  scheduler's job is to keep batches full; why the engine saturates near 14 req/s and not higher
  (one-at-a-time prefills, each launch-bound like a decode step, are a suspect) is not measured.
  **Caveat:** the sweeps count successful requests but do not compare the generated tokens with a
  reference, and the scheduler path has not been checked against Hugging Face on a GPU (below,
  only a CPU run); the speed numbers assume the engine served correct text.
- **Measured effect on correctness:** Llama-3.2-1B-Instruct, fp32, on a CPU (local run, `tests/test_real_llama_scheduler.py`): 16
  prompts (6 sentences and 10 random-token sequences from the shared 50) of 24 new tokens each,
  compared with Hugging Face `generate` on the same CPU. With a pool large enough for the whole
  batch (batch size 8, no preemption) all 16 outputs were identical to Hugging Face's, token for
  token. With a pool of 14 blocks of 16 tokens, which cannot hold eight requests, the scheduler
  preempted 9 times over 70 steps and all 16 outputs were still identical, with no blocks
  leaked. On a tiny random-weight model the same checks pass with deliberately broken variants
  failing (unmasked padding, a lost token history, a block leak). This is a small sample on one
  CPU in fp32: bf16 (where D-010 notes exact ties break differently) and GPUs have not been run
  through the scheduler, and the 200-prompt evaluation of `bench/greedy_eval.py` has not been
  repeated through it.

### D-005 Prefix cache: block hash chain, refcounts, LRU eviction

- **Status:** decided.
- **Decision:** Hash each full block together with its parent block's hash. Share blocks by
  reference count. Evict unreferenced blocks in LRU order. Only full blocks are cacheable.
- **Why:** A hash chain makes a block's identity depend on its entire prefix, so equal hashes mean
  equal prefixes. Refcounts make sharing safe across running sequences.
- **Alternatives:** A radix tree over tokens (more precise sharing of partial prefixes, more
  machinery).
- **Implementation (`engine/prefix_cache.py`, `engine/block_allocator.py`):** a block's hash is a
  128-bit BLAKE2 digest of its parent's hash and its tokens, so a collision that would silently
  reuse the wrong keys and values is not a practical concern. A full block is registered when it
  fills, during prefill or decode. When its last holder releases it, it stays on an evictable list
  (least recently released first) with its keys and values intact; a later prompt that hashes to
  it takes it back, and when the free list runs out the oldest evictable block is reused.
  A prompt may reuse at most all but one of its tokens, whole blocks only, because the model needs a
  forward pass over at least the last token to produce the next one. Preemption by recompute (D-004)
  benefits too, since the evicted sequence's own blocks are usually still cached when it comes back.
  Eviction is by release order, not by last use, so a block that is hit again moves to the end
  only when its holder releases it. Off with `--no-prefix-caching` on the server, so it can be
  switched off for a comparison with a system that has it off.
- **Measured effect:** correctness and bookkeeping only; no speed or memory has been measured. On
  a tiny random-weight model on a CPU, outputs with the cache on equal single-request greedy
  decoding for shared prefixes (sequential and in one batch), a fully cached prompt, and under a
  pool small enough to force both eviction and preemption, with no blocks leaked. A
  deliberately broken variant fails the tests in each of six ways tried, including a hash that
  ignores its parent: without it, the prompt `[A, A]` reuses the block cached for the first `A` of
  `[A, B]` at the wrong position. Tokens reused from cache come from keys and values computed
  earlier, possibly in a different batch shape, so equality with an uncached run is expected to
  hold to rounding and not bit for bit; this was exact on the tiny fp32 model and has not been
  checked in bf16 or on the real weights. The hit rate on real traffic depends on the workload and
  is unmeasured. **First GPU measurement (2026-11-23, RTX 5090, D-019):** on a shared-prefix
  workload (8 prefixes of 1024 tokens, unequal popularity, about 64-token suffixes) the engine
  reported a prefix hit rate of 89 to 92% with the cache on and 0 with it off; the median time to
  first token fell by 17 to 22% at 4 and 8 req/s (32 against 41 ms, 38 against 46 ms) and the
  delivered throughput at 16 req/s, where the engine is overloaded, rose by 11%. One workload
  setting, one GPU, three seeds: D-019 has the table and its limits.

### D-006 Baselines: Hugging Face static batching and pinned vLLM

- **Status:** decided.
- **Decision:** (1) Hugging Face `generate` behind a static-batching wrapper; (2) vLLM at a pinned
  version, reported both at defaults and with matching features.
- **Why:** The first shows the gain over naive serving; the second keeps the comparison honest.
- **Measured effect:** measured on one RTX 5090 on 2026-11-23: at 16 req/s offered Hugging Face
  static batching delivered 9.0 req/s, this engine 14.4 and vLLM 15.8 (four seeds each), but that
  metric is capped by the arrivals at 16 req/s (see D-019), so the capacity comparison is the
  saturated one: vLLM about 60 req/s, the engine about 14. Only vLLM's defaults were run; the
  "matching features" configuration this entry promises, and an eager-mode run that would isolate
  CUDA graphs, are not done. Table, spread, limits and the machine checks are in D-019.

### D-007 Router policies: round-robin, least-outstanding, approximate and precise prefix-aware

- **Status:** decided.
- **Decision:** Compare four policies. Approximate prefix-aware routing keeps a map from hashed
  prompt-prefix chunks to replicas (character chunks, so the router needs no tokenizer), picks the
  longest match, and falls back to the least-loaded replica above a load cap. Precise routing has
  each replica expose the block hashes it currently holds and scores replicas against that.
- **Why:** Approximate routing can drift from what replicas really cache (for example after
  eviction). Comparing both modes measures that drift directly.
- **Implementation (`router/policies.py`, `router/app.py`, `router/server.py`):** the router is a
  streaming proxy that relays a replica's response bytes unchanged, so the load generator drives it
  like one engine. Differences from the text above: the API takes token ids, so a "chunk" is a run
  of token ids (not characters) and is hashed with the engine's block hash chain, which is also what
  makes the precise policy's scores comparable to a replica's real block hashes; the precise policy
  polls each replica's `GET /cache` (default every 0.5 s), so what it knows is up to one poll old.
  Both prefix policies fall back to the least-loaded replica when the preferred one has `load_cap`
  requests in flight, and a block counts as a match only after the blocks before it. A replica that
  cannot be reached before its response starts is marked down for a cooldown and the request goes
  to another; a failure partway through a stream cannot be retried and reaches the client as a
  broken stream. A client that disconnects closes the upstream connection, so the engine aborts
  the request and frees its blocks. `GET /info?fleet=true` returns each replica's own `/info` and
  the fleet's prefix-cache hit rate.
- **Measured effect:** correctness only, against the mock backend of D-008 (so no number here says
  anything about a GPU). On twelve prompts in three shared-prefix groups over two replicas, the
  fleet's prefix-cache hit rate was 9 x 16 of 12 x 19 prompt tokens with the approximate policy,
  where every group stays on one replica, against 6 x 16 with round robin, which computes each
  group on both. That is the arithmetic of the example, checked by a test, not a benchmark of
  routing quality.

  **Policy comparison on a mock fleet** (`bench/router_compare.py`; three result files
  `results/router-compare-mock-*.json`, each with a `.md` report). This is the mock backend of D-008
  with placeholder timing, so it describes the routing policies and the plumbing and **says nothing
  about a GPU**. Setup common to the three runs: 4 mock replicas, with the replicas, the router and
  the load generator all on one Windows laptop; three workload seeds (0, 1, 2); 600 requests per
  run; shared prefixes of 512 tokens with unequal popularity (skew 1), unique suffix median 64
  tokens, output median 32; every variant gets the identical requests for a seed (checked by a
  digest stored per run) on a fresh fleet; no warm-up. Cells are the mean over the three seeds with
  the minimum to maximum in brackets, so the brackets are a spread and not a confidence interval.
  Three experiments, the third added after seeing the first two (below) to remove two problems found
  in them:
  - **A (ample cache):** 8 prefixes, 4 GB pool per replica, mock slowed 4x, 45 req/s, load cap 16.
    All four policies had the *same* fleet hit rate, 82.9%, and in every run exactly 290,816 hit
    tokens, which is 600 x 512 minus 32 x 512: each of the 8 prefixes computed once on each of the 4
    replicas, which is the worst case for a cache that never evicts (a policy that kept each prefix
    on one replica would compute each only once). Reason, from the policy counters: with the cap at 16 in flight the two prefix policies
    sent only about a tenth of their requests to the replica they believed held the prefix
    (approximate: 59 matched, 533 sent elsewhere because the holder was over the cap, 8 with no
    match, per 600), so they behaved like least-outstanding, and with a cache big enough for
    everything each policy then computed each prefix once on every replica. The fleet was also
    overloaded (about 34 req/s achieved of 45 offered), and the load generator sent late in one run.
    So this run says the cap, not the policy, decided; it does not say routing cannot help.
  - **B (tight cache):** 64 prefixes, 0.25 GB pool (about 512 blocks) per replica, otherwise as A.
    Hit rate: round-robin 43.9% (43.1 to 44.5), least-outstanding 43.9% (43.2 to 45.1), approximate
    46.3% (44.6 to 48.4), precise 43.6% (42.2 to 46.1). Only the approximate policy's range just
    clears round-robin's; the rest is within run spread. The fleet was badly overloaded (about 23.5 of
    45 req/s, 952 preemptions over all runs, TTFT p50 about 4 s for every policy), and the cap again
    sent about 84% of the approximate policy's requests elsewhere.
  - **C (tight cache, cap off, lighter load):** B's workload with the load cap at 1000 (never
    reached) and the mock slowed 2x at 30 req/s (about 28 req/s achieved, no preemptions). Hit rate:
    round-robin 42.2% (40.9 to 43.1), least-outstanding 43.7% (41.2 to 45.3), **approximate 70.9%
    (69.7 to 72.7), precise 67.8% (66.8 to 68.9)**. TTFT p50 78, 82, 64 and 66 ms, but TTFT p99 129,
    153, 143 and 140 ms (ranges overlap), so a lower median is shown and a better tail is not. The
    cost is concentration: computed-token imbalance (busiest replica against an even split) 1.06,
    1.11, 1.31 and 1.28, served-request imbalance 1.00, 1.02, 1.13 and 1.12, because requests follow
    the hot prefixes to the replicas that hold them.
  - **Memory limit of the approximate policy (in C):** unlimited 70.9%; limited to 1024 remembered
    chunks 64.2% (63.2 to 65.3); to 256 chunks 46.2% (44.0 to 48.4), no better than
    least-outstanding. The workload has about 2048 shared-prefix chunks plus unique suffix chunks.
  - **Drift of approximate from precise:** in C the approximate policy did not lag the precise one,
    it was about 3 points higher with non-overlapping ranges. A likely cause, **not tested**: the
    approximate policy records a prefix the moment it routes a request, while the precise policy
    learns of it at the next poll (every 0.5 s, about 15 requests at this rate), and the precise
    policy made 134 decisions with no match against the approximate policy's 61. Replica evictions
    (about 5,400 to 6,000 blocks per run in C) did not make the approximate policy worse than the
    precise one in these runs.
  - **Not established:** anything about a GPU, since all step times are placeholders; whether the
    TTFT differences (a few to a dozen milliseconds) are real; anything beyond this one workload
    shape and three seeds; behaviour on Linux. The result files record commit `1c8e080` with
    `dirty` true: the script was not yet committed when they were produced, and it is
    byte-identical to the version committed with them. (The load cap question is followed up
    below.)

  **Follow-up: load cap sweep and poll interval** (two more result files,
  `results/router-compare-mock-load-cap-sweep.*` and `results/router-compare-mock-poll-interval.*`).
  Same mock fleet as C (4 replicas, 64 prefixes of 512 tokens, 0.25 GB pool each, mock slowed 2x,
  30 req/s) with a longer horizon of 1200 requests and three seeds. Unlike A and B this load was
  not overloaded: 29.0 of 30 req/s achieved, no failed requests, no preemptions, the load generator
  never late. The cap is now a per-variant setting (`--load-caps`), applied to the two prefix
  policies; round-robin and least-outstanding have none. Hit rate, mean over seeds (range):
  - **The cap decides whether affinity happens, and the switch is sharp between 8 and 16.**
    Approximate / precise: cap 4 44.4% (43.7 to 45.7) / 44.5% (44.1 to 45.3), no better than
    least-outstanding's 44.1%, because 1125 of 1200 requests (approximate) went elsewhere; cap 8
    52.3% (52.1 to 52.6) / 54.9% (53.3 to 57.0); cap 16 71.5% (71.0 to 72.1) / 70.4% (69.3 to
    71.2); cap 32 71.8% / 70.6%; cap off 72.4% (71.1 to 73.9) / 70.4% (68.4 to 71.6). From 16
    upward nothing changed: at 16 the cap was reached for 9 of 1200 requests (approximate), so at
    this load the default of 16 is high enough. The A and B result was therefore a property of
    those overloaded runs, not of the cap value in general; the cap has to be set against the
    number of requests in flight, which depends on the load.
  - **No cap value gave both.** Computed-token imbalance was 1.07 (approximate) and 1.11 (precise)
    at cap 8, where hit rate was only 52 to 55%, and 1.32 to 1.44 (approximate) and 1.16 to 1.33
    (precise) at cap 16 and above, where it was 70 to 72%. The precise policy's 1.16 at cap 16
    looks lower than at 32 and off, but the ranges overlap (1.13 to 1.18, 1.23 to 1.46, 1.14 to
    1.48 for 16, 32, off) so that is not a finding. TTFT p50 was
    64 to 65 ms at cap 16 and above against 78 and 83 ms for round-robin and least-outstanding;
    p99 was 144 to 151 ms against 133 and 160 ms, overlapping, so again a better median is shown
    and a better tail is not.
  - **Precise polling every 0.05 s instead of 0.5 s** (cap off, same workloads, so the 0.5 s
    counterpart is the `cap=1000` row above): precise 71.9% (70.2 to 73.0) against 70.4% (68.4 to
    71.6), approximate 72.3% against 72.4%. The gap between approximate and precise narrowed from
    about 2.0 points to 0.4, but the precise policy's two ranges overlap, so with three seeds that
    is **not established**. The precise policy's no-match decisions barely moved (about 216
    against 232 per 1200, the approximate policy's being 64), so staleness of the poll does not
    explain most of them. Untested alternatives: the precise policy knows a prefix was evicted
    (the pool is tight) and then sends the request to the least-loaded replica, which can scatter
    a prefix, while the approximate policy stays loyal to the previous holder and recomputes there.
    Its TTFT p50 was also worse at the fast poll (73 ms, range 71 to 76, against 65 ms), possibly
    from the polling's own cost on a machine where everything shares the CPU; also untested.
  - **Still not established:** everything under "Not established" above, plus what the best cap is
    for another load or another number of replicas. These two files record commit `753130d` with
    `dirty` true, because the per-variant cap was not yet committed when they were produced; the
    script is byte-identical to the version committed with them.

- **Update 2026-11-24 (found by running the router on a Kubernetes cluster, D-007 follow-up).** The
  router's `/health` reported healthy for a replica until a request to it failed, and the `/cache`
  poll never marked a replica down, so a router started before its replicas (or with all of them
  missing) was Ready with nothing behind it and its first request returned 503. `/health` now
  probes the replicas' `/health` until some replica has answered once (a probe, a served request or
  a successful poll counts), returning 503 `no replica has answered yet` until then; afterwards it
  uses the cooldown flags exactly as before, so routing behavior and the pre-registered router
  experiments (D-022) are unchanged. Six tests; five deliberate breakages (three of which first
  survived and led to three more tests) are all caught.

### D-008 Mock backend for router, deployment and CI work

- **Status:** decided; implemented in `engine/mock.py` and `engine.server --backend mock`, with a
  timing model that is **not yet calibrated**.
- **Decision:** The engine gets a `--backend=mock` mode driven by a calibrated timing model.
- **Why:** Router, Kubernetes and CI work should never need a GPU. The timing model is also the
  starting point for the optional serving simulator.
- **Implementation:** the mock replaces only the model. The scheduler, block pool, prefix cache,
  preemption and HTTP server are the real ones, so a block is claimed, shared and evicted exactly
  as with a real model and tokens served from the prefix cache cost no prefill time. The mock
  sleeps for a prefill or decode duration from a `TimingModel` and returns a next token that is a
  pure function of the last token and its position, so output does not depend on batching,
  preemption or the replica, and a router that corrupts a stream is caught. The pool is sized as
  Llama-3.2-1B in bf16 would be for the given `--kv-cache-gb`, so memory pressure appears when
  it would on a real GPU of that size. The server also serves `/cache`, the content hashes of the
  blocks it holds, for the precise router policy of D-007.
- **Measured effect:** none, and the timing is a placeholder: only the 9 ms decode step is loosely
  based on the 9 to 11 ms inter-token latency recorded for the Hugging Face baseline on an A6000
  (D-015); the prefill figures are guesses. Anything measured against the mock describes the
  router and the plumbing, not a GPU, until the timing model is calibrated against real runs.

### D-009 Tooling and repository layout

- **Status:** decided.
- **Decision:** Top-level packages `engine/`, `router/` and `bench/` as laid out in the project
  skeleton. Python 3.12 for development. ruff (lint and format), mypy in strict mode for the
  packages, pytest for tests. CPU-only tests run in GitHub Actions; tests needing a GPU carry the
  `gpu` marker and are run by hand. Direct dependencies are pinned in `constraints.txt`; result
  files record the versions actually used.
- **Why:** One-command local checks (`make check`) that match CI keep every commit green.
- **Alternatives:** A `src/` layout with a single `pagedserve` package (cleaner imports, deviates
  from the planned directory structure).
- **Measured effect:** n/a.

### D-010 Correctness tolerances

- **Status:** decided; revisit after the first baselines.
- **Decision:** Check logits in fp32 against Hugging Face with a tight tolerance (target: max
  absolute difference within 1e-3). For bf16, report top-1 agreement and mean absolute difference
  instead of a tight absolute bound. For generation, report the greedy-token match rate over a
  fixed prompt set and the position of the first divergence.
- **Why:** bf16 has about three significant decimal digits, so representable values near magnitude
  8 to 16 are spaced roughly 0.06 apart. Different but equally valid accumulation orders will
  differ by more than a small absolute tolerance, so a tight bf16 bound would fail for reasons
  unrelated to bugs. One early token mismatch also cascades through the rest of a sequence, so the
  divergence position is more informative than a single match rate.
- **Measured effect:** fp32 on the real model is covered under D-002. For bf16 (this engine in
  bf16 against the Hugging Face fp32 reference, 50 prompts, CPU, local run): top-1 token
  agreement 0.9614 across all positions and mean absolute logit difference 0.0400. These
  describe how far bf16 drifts from fp32 and are reported, not bounded, as decided above.
  The same test on a Linux x86 CPU gave 0.9710 and 0.0384, so the figure moves by about 0.01
  with the hardware's math libraries alone. Superseded, see the correction under D-002 (the GPU
  below returned inconsistent results): on the GPU named there (same 50 prompts, one run): this
  engine in bf16 had top-1 agreement 0.9626 and mean absolute difference 0.0381, and
  Hugging Face in bf16 had 0.9602 and 0.0367. The gap between them is about two tokens' worth
  and smaller than the hardware-to-hardware movement above, so it is not evidence that either
  is better.

  Re-measured on the RTX A6000 (D-002, same 50 prompts): this engine in bf16 had top-1 agreement
  0.9602 and mean absolute difference 0.0402, and Hugging Face in bf16 had 0.9626 and 0.0421,
  again too close to rank. A bf16 effect that matters for comparisons shows up in greedy
  decoding: on 217 of 12,800 steps (1.7%) the two best logits were exactly equal, and at 112
  steps Hugging Face's own `generate` (KV cache) and its own full forward pass broke the tie
  differently, while this engine matched Hugging Face's forward pass at every step (max logit
  difference 0.0). So bf16 greedy output is not well defined at exact ties. Comparing systems in
  bf16 therefore has to break ties the same way or report them, and `bench/greedy_eval.py` now
  counts them. An earlier version of that tool charged Hugging Face's self-inconsistency to the
  engine (107 spurious "disagreements" on a different prompt set); that was a flaw in the metric,
  fixed before any result was published.

### D-011 One extension, chosen after the Phase 2 gate

- **Status:** open (decision point at the end of Week 4).
- **Decision:** Default candidate is a calibrated serving simulator validated against the real
  multi-replica results; the fallback is a speculative decoding study. Neither starts before the
  router gate is met.
- **Why:** Keeps the core scope intact and picks the extension with evidence about schedule risk.
- **Measured effect:** n/a.

### D-012 Forward-pass implementation notes

- **Status:** decided.
- **Decision:**
  - RoPE cos and sin tables are computed in float32 by a plain object, not an `nn.Module`, so
    casting the model to bf16 cannot downcast the rotary frequencies. A test checks this.
  - Prefill with cached tokens builds an explicit causal mask over (cached + new) positions;
    decode uses no mask, and a prompt with no cache uses SDPA's built-in causal flag.
  - Grouped-query attention uses SDPA's native grouped-query support, with no key/value copies.
  - The weight loader refuses partial loads (missing, unexpected or mis-shaped tensors) and
    accepts tied checkpoints that omit `lm_head.weight`.
- **Why:** Each of these is a way a Llama 3.x port can silently produce plausible but wrong
  output.
- **Measured effect:** n/a (correctness only).

### D-013 Reference-comparison pitfalls

- **Status:** decided; applies to all later correctness tests and baselines.
- **Decision:** When comparing generation with Hugging Face, always pass an explicit attention
  mask. Treat Hugging Face's own full-recompute greedy loop, not just `generate()`, as the ground
  truth when investigating a mismatch.
- **Why:** In a test run, `generate()` disagreed with both this engine and Hugging Face's own
  uncached logits on a 30-token prompt. Cause: without an attention mask, `generate()` infers one
  from `pad_token_id` and silently masks every prompt token equal to that id. A test harness
  bug, not an engine bug. With an explicit mask, all prompts match. This also confirms that
  mismatches should be investigated at the first diverging position (top-two logit gap, mask,
  dtype) before being counted as engine errors.
- **Measured effect:** n/a.

### D-014 Load generator design

- **Status:** decided.
- **Decision:**
  - **Open loop.** Requests are sent at their Poisson arrival times whether or not earlier ones
    finished. A slow server then shows queueing delay instead of silently throttling the load.
    Every result records how late it was sent; if p99 lag exceeds 50 ms the run is flagged as
    generator-limited, because its latencies are understated.
  - **Seeded, independent streams.** Arrivals, prompt lengths, output lengths and token contents
    use separate random streams from one seed, so changing one distribution does not reshuffle
    the others and any workload can be regenerated exactly.
  - **Token-id prompts, forced output length.** Prompts are lists of token ids (exact lengths, no
    tokenizer) and requests set `ignore_eos`, so the output-length distribution is what was asked
    for rather than whatever the model decides. Lengths are lognormal with a median, a sigma and
    clipping bounds.
  - **Optional shared prefixes.** With `--shared-prefix-groups` and `--shared-prefix-len`, every
    prompt is one of a fixed set of random prefixes followed by a unique suffix, and the
    `--prompt-*` options then describe the suffix. Which prefix a request gets is drawn with a
    popularity proportional to `1 / (rank + 1) ** skew` (`--shared-prefix-skew`, 0 for uniform).
    This exists because random-token prompts share nothing, so they cannot show what a prefix
    cache or prefix-aware routing does. The shapes (how many prefixes, how long, how unequal) are
    modelling choices, not measurements of real traffic. The two extra random streams leave the
    four original ones untouched, and a test pins the output of the old workloads to hashes taken
    before the change, so recorded results can still be regenerated from their stored
    configuration.
  - **OpenAI-style streaming completions.** The same client drives this engine, vLLM and, later,
    the router. Token counts come from the server's `usage` when present; otherwise stream events
    are counted and the result is marked as such.
  - **Results are write-once JSONL** (meta line, one line per request, summary line), with an
    explicit schema version. The writer refuses to overwrite an existing file.
  - **Publishable by construction.** The server address is redacted from the recorded command,
    the home directory is replaced with `~`, and client errors keep only the exception type. A run
    without `--server-env` (the environment capture from the GPU machine) prints a warning that
    the result must not be published, because the client machine's hardware is not the server's.
  - Latency statistics cover successful requests only; failures are counted by cause. Percentiles
    use linear interpolation and every distribution reports its sample count.
- **Why:** These are the usual ways a load test quietly flatters the system under test
  (coordinated omission, retries hidden in averages, unreproducible workloads) or leaks details
  that should not be published.
- **Measured effect:** Calibration of the tool itself, not of any engine. Against a local test
  server configured with a 50 ms first-token delay and 20 ms between tokens, one local run
  measured TTFT p50 53.8 ms and inter-token p50 20.6 ms (60 requests), so the client plus local
  socket overhead is on the order of a few milliseconds. Offered 20 and 40 req/s, it sent on
  schedule (no generator-saturation flag).

### D-015 Hugging Face baseline: static batching behind the same API

- **Status:** decided; real-model sweeps recorded below (batch sizes up to 64, one run per
  configuration except where noted). Repeated runs to measure run-to-run variation are the last
  step before these count as the final baseline numbers.
- **Decision:** Baseline (1) is `model.generate` behind a small FastAPI server
  (`bench.baselines.hf_server`) that speaks the same streaming `/v1/completions` as everything
  else. Requests queue FIFO; a worker takes up to `max_batch_size` of them (waiting at most a
  batch window after the first), left-pads the prompts, and runs the whole batch to completion.
  A request that arrives mid-batch waits for the next batch, and every sequence holds its slot
  until the longest in its batch ends. Tokens stream step by step through a `generate` streamer, so
  TTFT includes queueing, the batch window and prefill but not the rest of the batch.
- **Why:** This is what a competent person would build with the standard library, and its two
  costs (waiting for the next batch, wasted slots) are exactly what continuous batching removes.
  The server reports both: `/info` includes batch-size counts and the fraction of decode slots
  spent on already-finished sequences, and the load generator records it before and after a run.
- **Caveats to state wherever its numbers appear:**
  - Greedy decoding and token-id prompts only; token events carry the id rather than detokenized
    text, which slightly favors this baseline over servers that detokenize.
  - `max_batch_size` and the batch window are tuning knobs. Before any comparison they must be
    swept and the best setting reported alongside the others, not a single arbitrary choice.
  - Single GPU, one batch at a time, bf16 on the GPU box.
- **Bug found while building it:** passing `eos_token_id=None` in the generation config does not
  disable EOS stopping; `generate()` fills in the model's default, so requests that ask to ignore
  EOS still stopped early and fell short of their forced output length. Fixed by passing an id
  outside the vocabulary, which can never be generated. A test guards this, because the load
  generator's forced output lengths depend on it.
- **Measured effect:** a sweep of 60 runs, `results/hf-static/` (table and per-run files in
  `REPORT.md`, plot in `ttft-p50.png`). Setup: Llama-3.2-1B-Instruct in bf16 on one RTX A6000
  (a workstation GPU, not a datacenter one), server and load generator on the same machine over
  localhost, commit 99b2cf1, GPU self-test passed (D-016). Open-loop Poisson arrivals, seed 0,
  lognormal prompt lengths (median 256, at most 2048) and output lengths (median 128, at most
  512, EOS ignored), 60 s of arrivals per run, a 120 s per-request deadline, a fresh server for
  every run. Max batch size 1, 4, 8 and 16; batch window 0, 20 and 100 ms; 0.5, 1, 2, 4 and 8
  requests per second. All 60 runs completed, none was contended by another GPU user and the load
  generator never fell behind. **One run per configuration**, so each run has 30 to 480 requests
  (30 at the lowest rate, so its p99 rests on 30 samples) and run-to-run variation is unmeasured.
  - **A window of 0 ms turns off batching.** The mean batch size was exactly 1.0 at every max
    batch size, so throughput stayed at about 0.7 req/s (105 tokens/s), the same as max batch size
    1. A baseline configured that way would look about 5 times slower than a tuned one.
  - **With a window of 20 ms or more, throughput grows with batch size.** At the heaviest load
    where every request still completed: 0.73 req/s (110 tokens/s) at batch 1, 1.60 (236) at
    batch 4, 2.63 (387) at batch 8 and 3.76 (566) at batch 16. The largest load each setting kept
    up with (throughput at least 90% of the arrival rate) was 1, 2 and 4 req/s for batch 4, 8 and
    16. The best setting is at the edge of the grid, so batch sizes above 16 must be tried before
    this counts as a tuned baseline.
  - **Slots are wasted.** The fraction of decode slots spent on sequences that had already
    finished was 36% at batch 4, 44% at batch 8 and 53% at batch 16 at those loads, because every
    sequence waits for the longest in its batch. This is the cost continuous batching removes.
  - **Latency while keeping up.** Batch 16 with a 20 ms window had TTFT p50 / p99 of 0.32 / 2.3 s
    at 0.5 req/s, 0.72 / 3.3 s at 1, 1.5 / 4.0 s at 2 and 2.4 / 7.8 s at 4 req/s. Inter-token
    latency was 9 to 11 ms in every run. At 8 req/s every configuration was overloaded (best p99
    TTFT 65 s; at batch 1, 80% of requests hit the deadline).
  - **Windows of 20 and 100 ms were indistinguishable** at this sampling (for example capacity of
    3.76 and 3.77 req/s at batch 16), but with a single run each that is a statement about this
    sample, not a finding.
  The "sustained" label uses a 90% cutoff that is a convention: `b16-w20-r4` (90.3%) and
  `b16-w100-r4` (88%) are not meaningfully different.

  **Extension to batch sizes 32 and 64, and repeated runs.** The first sweep's best setting was
  at the edge of its grid, so batch sizes 32 and 64 were added (`results/hf-static-ext/`, 12 runs,
  windows of 20 and 100 ms, 2, 4 and 8 req/s). Batch 16, 32 and 64 at a 20 ms window were then
  repeated at 4 and 8 req/s with three more workload seeds (`results/hf-static-seed{1,2,3}/` and
  `results/hf-static-b64-seed{1,2,3}/`), giving four runs per cell; `results/variation.md` has
  the table. Same setup and method throughout, none of the runs was contended. The self-test
  report in the `hf-static-seed*` folders is the one from the extension run about 25 minutes
  earlier; the batch-64 repeats ran their own.

  **The repeats show a run-to-run spread of 10 to 19% of the mean throughput**, so a single-run
  difference of that size means nothing. They also correct a conclusion I drew from the
  single-run extension, that batch 64 is worse than batch 32 (4.66 against 4.95 req/s at 8 req/s):
  with four runs each it is not (5.31 against 5.26), and that first reading was the low end of
  batch 64's spread. At 8 req/s offered (mean, with minimum to maximum of the four runs):
  batch 16 reached 4.02 req/s (3.76 to 4.16, 579 tokens/s), batch 32 5.26 (4.95 to 5.67, 757) and
  batch 64 5.31 (4.66 to 5.65, 764). Going from batch 16 to 32 therefore raises saturated
  throughput by about 31% with non-overlapping ranges, and going from 32 to 64 adds nothing
  measurable. TTFT p99 at that load was 57, 30 and 30 s (the ranges for 32 and 64 overlap), and
  TTFT p50 was 14 s at batch 32 and 10 s at batch 64 (ranges 12.4 to 16.6 s and 9.2 to 12.9 s).
  At 4 req/s batches 16, 32 and 64 are tied on throughput (3.65, 3.78 and 3.73 req/s).

  **The baseline to compare against** is therefore a max batch size of 32 (64 is equivalent) with
  a 20 ms window (100 ms was indistinguishable): about 5.3 req/s (760 tokens/s) at saturation on
  this GPU and workload, with 57% of decode slots wasted in the single run that measured it. The
  continuous-batching engine should be compared with that figure, not with the 3.76 req/s of the
  first single-run grid. The single-run inter-token latency at batch 64 was 24 ms against 14 ms at
  batch 32; this was not repeated.

### D-016 Every GPU measurement is preceded by a determinism self-test

- **Status:** decided; implemented in `bench/gpu_selftest.py` and enforced by `bench.greedy_eval`
  and `make test-gpu`.
- **Decision:** Before measuring on a GPU, repeat elementwise operations and a matrix multiply on
  identical inputs and require bit-identical results, and check `silu` and a matrix multiply
  against a float64 CPU result. The check fails closed (an explicit `--skip-selftest` exists and is
  recorded), and the report is stored in every result file.
- **Why:** The first GPU used returned different results for identical inputs and nothing in the
  usual checks said so (see the correction under D-002). The only symptom was unexplained logit
  differences between this engine and Hugging Face of up to 1.8, while greedy decoding agreed on
  200 of 200 prompts, so token agreement alone would have passed it.
- **Measured effect (a finding about one machine, not a benchmark):** on one NVIDIA RTX PRO 6000
  Blackwell Workstation Edition (driver 580.178.04), with torch 2.15.0+cu132 and again with torch
  2.14.1+cu130, repeating an operation on identical input gave different results: `silu` on
  3000 of 3000 repeats (about 6 wrong elements each, always within the same 8 of 189 rows),
  `sigmoid` on 300 of 3000, `exp` on 5 of 3000, while multiply, add, divide, `tanh`, `rsqrt`,
  `sin`, `log` and a mean never differed. ECC counters were zero, a 24 GB memory pattern test
  (3 passes) found no errors, and a single matrix multiply and the attention kernels passed in
  isolation. `silu` was off from the float64 result by a relative 0.21 in one run. Bisecting a
  whole-model forward pass with module hooks found the first differing output in the MLP of layer
  0, in 4 of 189 token rows. The pattern (the exponential/reciprocal path, the same rows,
  different values on every repeat, two software builds) points at a hardware fault, not at this
  engine or PyTorch, but that is an inference: it has not yet been reproduced on a second GPU
  or ruled out for that GPU with a different driver. Results from that machine are discarded.
  The same software (torch 2.15.0+cu132) on an RTX A6000 passed every check in three runs: 0 of
  300 differing repeats for each operation and a `silu` error against float64 of 1.0e-7, which
  makes a software cause much less likely.

### D-017 One benchmark machine for all three systems: an RTX 5060 Ti (16 GB)

- **Status:** decided; the stack is validated on it (below). No benchmark has been run on it yet.
- **Decision:** The Hugging Face baseline, this engine and vLLM are all measured on one machine,
  one NVIDIA GeForce RTX 5060 Ti (16 GB, Blackwell consumer, driver 580.126.20, 32 CPU cores,
  503 GB RAM, Ubuntu 24.04). The tuned Hugging Face baseline of D-015, measured on an RTX A6000,
  is re-run there; the A6000 numbers stay as a record but are not compared with anything measured
  on this GPU.
- **Why this machine:** five NVIDIA machines were surveyed (GPU memory and utilization sampled six
  times, other users' processes, free disk, cores, network, then the D-016 self-test, 3 runs each).
  Only this one met every hard criterion: it passed the self-test (0 of 300 differing repeats for
  every operation), its GPU was empty and idle, it had a terabyte of free disk and fast uploads
  from the workstation (about 19 MB/s for the weights, against about 1 MB/s to two others). The
  others failed on a resource, not on health (one also failed the self-test, see D-016):
  - The A6000 machine: 8.9 GB free disk on a full filesystem. vLLM 0.34.0 cannot share the engine's
    environment (a dry run shows it replaces torch 2.15.0 with 2.14.0 and CUDA 13.2 with 13.0), so
    it needs its own environment (measured here at 8.1 GB, next to 5.5 GB for ours).
  - An RTX PRO 4500 machine (32 GB): another user's idle vLLM server held 23.3 GB of the GPU's
    memory, leaving 8.8 GB, less than the tuned Hugging Face batch of 32 needs (about 10 GB), and
    it could become active at any time.
  - An RTX 5090 machine (32 GB): idle GPU, but a 99% full disk that shrank from 18 to 12 GB during
    the survey (other users writing), which cannot hold both environments plus the weights.
  - Not considered: Turing GPUs and T4s (no bf16), an 8 GB card (too small), ARM unified-memory
    machines (unrepresentative).
- **Caveats to state wherever its numbers appear:**
  - Consumer GPU with 448 GB/s of memory bandwidth, the lowest of the machines surveyed (the A6000
    has 768 GB/s, the 5090 about 1.8 TB/s; published specifications, not measured here), so absolute throughput is lower than on the A6000.
    All systems share the GPU, so comparisons between them hold; absolute numbers do not transfer.
  - A slower GPU hides CPU overhead: this engine is Python, and on a faster GPU its per-step
    scheduling cost would be a larger share of each step. A headline comparison should therefore be
    repeated on a second GPU class before it is called general.
  - 16 GB rules out Hugging Face batch 64 (about 20 GB), which D-015 found equivalent to batch 32.
  - The fleet is shared (about 20 login sessions were open); the load generator flags GPU contention
    and the GPU is checked before every batch of runs.
- **Validation on this machine (commit 7f2de3c, clean tree):** torch 2.15.0+cu132 and transformers
  5.23.0 in the engine environment; vLLM 0.34.0 with torch 2.14.0+cu130 in its own. The 176 CPU
  tests and the 3 GPU tests against the real weights passed. `bench/greedy_eval.py` in bf16 (engine
  against Hugging Face, same GPU, 200 prompts x 64 tokens, result in
  `results/greedy-eval-5060ti-bf16.json`): 200 of 200 identical, teacher-forced top-1 agreement
  12800 of 12800, max logit difference 0.0. This is the same agreement the A6000 gave. vLLM served
  the model (bf16, max model length 4096, 85% GPU memory use, about 13 GB in use) and accepted
  token-id prompts; one 8-token greedy completion was a smoke test only, not a measurement.
- **Correction recorded:** my earlier note that vLLM 0.34.0 resolves to torch 2.15.0 was wrong; it
  pins torch 2.14.0, which is why it needs a separate environment. A first run of the greedy
  evaluation on this machine was labelled with the machine's id, which ended up inside the result
  file; it was discarded and re-run under a hardware label (the leak scan caught it).

### D-018 One benchmark machine, rented: a dedicated single GPU (DRAFT)

- **Status:** **draft, nothing is decided.** Provider, instance, price and driver are blank on
  purpose; fill every `TO FILL` when the instance is rented (planned from Monday 2026-11-23), then
  change this status to "decided". When decided, this supersedes the *machine choice* of D-017.
  D-017 itself stays as written: its validation of the software stack on the RTX 5060 Ti is still a
  true record.
- **Decision:** The Hugging Face baseline, this engine and vLLM are all measured on one rented,
  dedicated GPU, with one GPU model for all three systems.
  - Provider: `TO FILL`
  - Instance type and GPU model (the hardware name used in result labels, for example `h100`, never
    the provider's instance id): `TO FILL`
  - Price per hour, billing granularity, and the price of attached storage: `TO FILL`
  - Driver version and the CUDA version it advertises (must be 13.2 or newer): `TO FILL`
  - Budget cap in dollars and in hours: `TO FILL`
  - Rented at, released at (UTC): `TO FILL`
- **Why (reasons already in D-017 and D-015; nothing new has been measured for this draft):**
  D-017's machine is on a shared fleet (about 20 login sessions were open, so every batch of runs
  needs a contention check), and no benchmark has run on it, so switching discards no result. A
  dedicated instance takes other users off the GPU, the disk and the memory, which were the reasons
  the other four surveyed machines were rejected.
- **Requirements,** checked in this order, stopping at the first failure (procedure in
  `docs/gpu-runbook.md`):
  1. Exactly one GPU visible, with bf16 support and memory for the tuned Hugging Face batch
     (D-017 puts batch 64 at about 20 GB).
  2. The driver advertises CUDA 13.2 or newer, because the pinned torch is `+cu132`
     (`deploy/setup_gpu_box.sh` refuses otherwise; D-016 explains why a runtime newer than the
     driver is not acceptable). vLLM 0.34.0 has its own environment with torch 2.14.0+cu130.
  3. The D-016 determinism self-test passes on this instance (0 differing repeats), and its report is
     stored in every result file.
  4. At least 60 GB free disk, Python 3.12, Linux.
  5. Providers that hand out containers usually fix the driver on the host, so read the advertised
     CUDA version before paying for a whole session. (General knowledge about such providers, not
     checked for the candidates below.)
  If the instance is lost partway and replaced by a different GPU model, the comparison starts over
  or the two halves are labelled as different machines; they are never mixed.
- **Candidates.** Prices were recorded in `STATUS.md` on 2026-11-20 from the providers' own pages by
  an earlier session; **they have not been re-checked in this one, so look again on the day**.

  | Provider | Offer | Price per hour (recorded 2026-11-20) | To check before choosing |
  | --- | --- | --- | --- |
  | RunPod | H100 PCIe | $2.89 | Which driver and CUDA the host advertises; disk size and its price |
  | Lambda | H100 PCIe | $3.79 | Whether it is a full VM with a driver that meets requirement 2 |
  | AWS | H100 only in 8-GPU sizes (earlier session's finding) | not applicable | A single-GPU size would have to exist for this to be a candidate |
  | An Oxmiq Capsule machine (internal; raised by the user on 2026-11-20, nothing about it is known here) | unknown | unknown | Everything in the requirements: GPU model, a driver that advertises CUDA 13.2 or newer, dedicated for the whole session (D-017's shared fleet is the cautionary example), 60 GB of free disk, whether the self-test passes. The hardware owner can say which machines exist and who else uses them |

- **What this changes in the plan (open items, not decisions):**
  - D-017 ruled out Hugging Face batch 64 because 16 GB is too small; on an 80 GB card that no
    longer holds. D-015 found its best setting at the edge of the grid, and the best batch size on a
    faster GPU need not be 32. The runbook's baseline commands run only batch 32, so before 32 is
    called "tuned" on this GPU, batches 16, 32 and 64 should be run there.
  - D-017's caveat about hiding CPU overhead runs the other way on a faster GPU: this engine's
    Python work per step is a larger share of each step, so the engine's number is likely to look
    worse relative to vLLM here than on the 5060 Ti. That is a prediction to check, not a result.
  - H100 numbers must not be placed next to the A6000 numbers of D-015, or next to any other GPU's.
- **Rough budget (an estimate from the runbook's steps, not a measurement).** The runbook's sweeps
  are 12 runs for each of three systems (four seeds, three rates) plus about 12 shared-prefix runs
  with the prefix cache on and off, about 48 runs. Assuming 3 to 5 minutes per run (60 s of arrivals,
  draining at saturation, a fresh server each time; vLLM starts slower) that is about 2.5 to 4 hours,
  and setup, the smoke test and reports plausibly add 2 to 3 hours: 5 to 7 hours in all. At the two
  recorded prices that is about $15 to $27. Because the engine has never run on CUDA, the first
  session may be spent mostly fixing things, so a cap near twice that leaves room for one redo.
  The budget itself is the user's decision and is left as `TO FILL` above.
- **Caveats to state wherever its numbers appear:** one GPU class, so a headline comparison is not
  called general until repeated on a second class; a rented instance is dedicated to the GPU but
  its host's CPU and disk can still be shared, which the self-test and the load generator's lag
  flag do not rule out; no hostnames, addresses or instance ids in result files.
- **After the session:** the instance is stopped or terminated and attached storage deleted, and
  the provider's console is checked afterwards (`docs/gpu-runbook.md`, section 6).
- **Measured effect:** none yet.

### D-019 Benchmark machine: an Oxmiq Capsule RTX 5090 machine, not a rental (IN PROGRESS)

- **Status:** in progress (started 2026-11-23). Supersedes D-018's plan to rent: nothing was
  rented, so D-018 stays a draft that records the rental option and its prices (recorded
  2026-11-20, never re-checked).
- **Decision:** The Hugging Face baseline, this engine and vLLM are measured on one machine from
  Oxmiq's Capsule fleet: one NVIDIA GeForce RTX 5090 (32 GB, Blackwell consumer), driver
  580.173.02, 24 CPU cores, 62 GB RAM, Ubuntu with Python 3.12, reached through the Capsule CLI.
  Hardware label for results: `rtx5090`. No machine names, addresses or user ids in result files.
- **Why this machine (a survey of the fleet on 2026-11-23, read-only commands, one snapshot):** about
  75 machines are listed, mostly Tenstorrent, Intel Arc, FPGA and CPU-only. Of the single-GPU
  NVIDIA machines able to hold the benchmark, one RTX 5090 machine was idle (no other sessions,
  load about 0, 2 MiB of GPU memory in use) with 73 GB free. The others failed on the same grounds as
  in D-017 or on new ones: a second RTX 5090 (4 sessions, CPU load about 17, 51 GB free); an
  RTX A6000 (disk 100% full, 5.5 GB free, partly from our own earlier files); an RTX PRO 4500
  (23 GB of its GPU memory in use by someone else); an RTX PRO 6000 Blackwell on the driver
  version of the one that failed D-016 (not used, and not confirmed to be the same unit); an RTX 5060
  Ti (17 sessions, 16 GB); one "RTX 5090" machine with no GPU driver visible.
- **Requirement relaxed, with the evidence:** D-018's "driver advertises CUDA 13.2 or newer" would
  have ruled out the whole fleet (every NVIDIA machine surveyed advertises CUDA 13.0, drivers
  580.x). D-017 had already run this torch build (2.15.0+cu132) on a 580.126.20 driver that also
  advertises 13.0, and it passed the self-test and the greedy evaluation there. The check is now an
  override in `deploy/setup_gpu_box.sh` (`ALLOW_OLDER_DRIVER=1`, which prints a warning) and the
  D-016 self-test is the gate. **On this machine the self-test passed** (300 repeats per
  operation, 0 differing elements, `silu` against float64 relative error 1.0e-7, torch 2.15.0+cu132,
  CUDA runtime 13.2 on a driver advertising 13.0). That is one machine and one driver; it does not
  show the mismatch is safe in general.
- **Caveats to state wherever its numbers appear:** a consumer GPU on a shared company fleet, so
  absolute numbers do not transfer and another user could start work on it at any time (the load
  generator's contention flag and a GPU check before each batch of runs apply); one GPU class, so
  a headline comparison is not general until repeated on a second class; the disk is 96 to 97% full
  and shared, with about 59 GB free after setup; the Capsule user, driver and image can be changed
  by the fleet's owners without notice.
- **Cleanup duty (the user's requirement):** everything this project puts on the machine lives in
  one directory, `~/pagedserve_work` (repo, virtual environments, weights, results, and every
  cache redirected there through its `env.sh`). At the end: delete that directory and confirm
  the home directory matches the baseline taken before setup (about 160 KB of Capsule-provisioned
  files). Files Capsule itself creates on first connect (the account home, `authorized_keys`
  with a `capsule-generated-key`, `.config/capsule`) are not ours and stay.
- **Earlier leftovers removed (2026-11-23, with the user's approval):** the 2026-11-18/19 runs had
  left `~/pagedserve_run` (2.7 to 14 GB), a pip/uv download cache (`~/.cache/uv`, 5 to 14 GB) and small
  GPU caches (`.nv`, `.triton`, `.tilelang`, `.cache/vllm`) in the user's home on five other
  machines, about 50 GB in all. All were deleted and each home was checked afterwards. This
  repeats the lesson of D-017: a shared fleet needs the cleanup written down before the work
  starts.
- **Measured so far on this machine (CPU and GPU tests, not benchmarks):**
  - The engine ran on CUDA for the first time. fp32 logits over 50 prompts: engine on the GPU is
    **bit-identical** to Hugging Face on the same GPU (max abs difference 0.0); against Hugging Face
    on the CPU the difference is 1.19e-3, which is exactly the difference between Hugging Face's own
    GPU and CPU outputs on this card. `test_gpu_fp32_logits_match_cpu_reference_on_fifty_prompts` has
    a target of 1e-3 and therefore **fails here** (1.19e-3), for a reason that is not the engine.
    The 2048-token prompt agreed to 1.18e-5. **Decided 2026-11-24:** the fixed 1e-3 bound against
    the CPU stays for the CPU tests (D-010) but is dropped for the GPU tests, because it measured
    the card and not the engine. The GPU contract is now two checks that do test the engine: the
    engine on the GPU must equal Hugging Face on the same GPU to within 1e-4 (0.0 here), and it
    must be no further from the CPU reference than Hugging Face's own GPU run is (within 5%). This
    is stricter in the first check and honest in the second. The float64 truth report on this card
    (`results/fp64-truth-rtx5090.txt`) is the evidence for how accurate each implementation is.
  - The CPU test suite passes on Linux: 323 passed, including the two load generator timing
    tests that fail intermittently on Windows (so that failure is the Windows clock); the 7
    real-weights CPU tests also pass.
- **Measured effect on speed (2026-11-23, RTX 5090, bf16, Llama-3.2-1B-Instruct, the standard
  workload):** each system was swept over arrival rates with a fresh server per run, workload
  seeds 0 to 3 (seed 0 is pass 1, seeds 1 to 3 pass 2, the three systems interleaved within each
  seed, a determinism self-test before every system), and the figures below are the mean of the
  runs not flagged as contended, with the minimum to maximum in brackets. Per-seed reports are in
  `results/*-rtx5090-p1/`, `results/*-rtx5090-seed{1,2,3}/` and `*-seed0-extra/`; the spreads are
  in `results/variation-{engine,hf-static,vllm}-rtx5090.md`.
  - **Delivered throughput, req/s (offered rate in the first column).** Engine and Hugging Face
    static are shown at batch 64 (batch 32 within the spread up to 12 req/s, lower at 16); vLLM at
    32 maximum sequences (pass 1 also ran 64, once per rate; pass 2 only 32, so only 32 has four
    seeds).

    | Offered | Engine | HF static, 20 ms window | vLLM |
    | ---: | --- | --- | --- |
    | 4 | 3.95 (3.78 to 4.11) | 3.84 (3.73 to 4.05) | 4.06 (3.94 to 4.20) |
    | 8 | 7.64 (7.50 to 7.85) | 7.20 (6.91 to 7.46) | 8.01 (7.83 to 8.25) |
    | 12 | 11.56 (11.33 to 11.81) | not run | not run |
    | 16 | 14.35 (13.52 to 15.13) | 9.03 (8.44 to 9.44) | 15.80 (15.50 to 16.24) |
    | 48 | not run | not run | 47.67 (47.30 to 48.30) |

  - **Where each system stops keeping up.** Hugging Face static is already queueing at 4 req/s
    (median time to first token 1.4 s) and is saturated by 16 req/s (median time to first token
    21 s at batch 64, 33 s at batch 32; throughput 7.6 to 9.0 req/s, with about half of its decode
    slots wasted on finished sequences in pass 1). The engine holds up through 8 req/s (median time
    to first token 37 ms, p99 under 90 ms), is at its edge at 12 req/s (p99 321 ms at batch 64 but
    509 to 3322 ms at batch 32) and is at or past its limit at 16 (11.8 to 15.1 req/s delivered;
    the mean of the median times to first token is 1.6 s at batch 64 and 6.7 s at batch 32, but
    at batch 64 that is one bad seed of 5.3 s and three of 0.07 to 0.5 s). vLLM keeps up at every rate
    up to 48 req/s (p99 time to first token 214 ms, 98 to 420), and its own ceiling was then
    measured separately (next bullet): about 60 req/s.
  - **vLLM's ceiling (one seed, `results/vllm-rtx5090-ceiling/`, machine audit clean).** With 32
    maximum sequences vLLM delivered 60.6, 58.8 and 59.9 req/s at 64, 96 and 128 req/s offered
    (8,500 to 8,700 tokens/s; median time to first token 2.2 s at 64 and 14 to 16 s above), so it
    saturates at **about 60 req/s**. With 64 maximum sequences it sustained 64 req/s (63.2, p99 time
    to first token 74 ms) and delivered 82.6 at both 96 and 128, but the sweep flagged those runs
    "load generator saturated", so 82.6 is a lower bound on capacity and not a measured ceiling.
    The load generator may also have limited the 32-sequence runs at 96 and 128.
  - **Why 16 req/s alone misleads (found by the independent review, `REVIEW.md`).** Delivered
    throughput is the number of completed requests divided by the time from the first send to the
    last completion. Each run sends a fixed 960 requests whose arrival span differs by seed (58 to
    61 s), so any server that keeps up reports about 960 divided by that span, a property of the
    seed. At 16 req/s that bound is 15.95 req/s on average over the four seeds; vLLM sits at 99% of
    it in every seed, and the engine at 82 to 96% (median time to first token only 71 ms in one
    seed). So the 16 req/s cell barely tells the engine and vLLM apart, and the engine is at the
    edge there, not clearly overloaded. Capacity has to be read from a rate above it.
  - **Reading it.** At 16 req/s offered the engine delivers 1.6 times (batch 64) to 1.7 times
    (batch 32) the Hugging Face static throughput, and the ranges do not overlap (13.5 to 15.1
    against 8.4 to 9.4). At that rate vLLM is only 1.10 times the engine, because vLLM is far from
    its limit there: **at saturation vLLM delivers at least 4 times what the engine does** (about
    60 against 14 req/s, 8,700 against 2,060 tokens/s), so the 16 req/s comparison understates the
    capacity gap and should not be quoted alone. In pass 1 the engine's median inter-token latency
    was 9 to 11 ms against 2 to 3 ms for vLLM at the same rates; the decode-step profile in D-003
    attributes about half of the engine's step time to launch overhead, the rest to GPU work that
    a fused attention kernel would reduce.
  - **Noise.** The relative range of delivered throughput across the four seeds is 2 to 8% for the
    engine and vLLM where they keep up, 8 to 16% for Hugging Face (9, 8, 13, 8, 16 and 11% at its
    six cells), and 11 to 16% for any overloaded cell (the earlier A6000 runs spread 10 to 19%).
    For vLLM the spread is arrival noise, not system noise (see above). Four runs were flagged contended (GPU busy before the load started) and are left out of
    the spreads: engine seed 1 at 8 req/s (both batch sizes, the same minutes), engine seed 2 at
    16 req/s batch 32, and Hugging Face pass 1 at batch 16, 8 req/s; the cause was not identified.
  - **Shared-prefix workload, prefix cache on and off (pass 3).** Eight shared prefixes of 1024
    tokens with unequal popularity (skew 1), unique suffixes of median 64 tokens, batch 32, three
    seeds, a fresh server per run. This is one modelling choice, not "representative". Mean with
    minimum to maximum; the engine reported a prefix hit rate of 89 to 92% with the cache on and 0
    with it off.

    | System, offered | Cache | Throughput req/s | TTFT p50 ms | TTFT p99 ms |
    | --- | --- | --- | --- | --- |
    | Engine, 4 | on / off | 3.94 / 3.93 | 32 (32 to 33) / 41 (41 to 41) | 67 / 78 |
    | Engine, 8 | on / off | 7.81 / 7.74 | 38 (37 to 39) / 46 (46 to 47) | 89 / 109 |
    | Engine, 16 (overloaded) | on / off | 12.17 (11.83 to 12.51) / 10.93 (10.74 to 11.16) | 8524 / 13143 | 16128 / 23940 |
    | vLLM, 4 | on / off | 4.05 / 4.04 | 25 (24 to 26) / 33 (32 to 33) | 41 / 51 |
    | vLLM, 8 | on / off | 8.08 / 8.07 | 24 (23 to 24) / 34 (33 to 34) | 43 / 60 |
    | vLLM, 16 | on / off | 15.78 / 15.76 | 22 (22 to 23) / 36 (36 to 36) | 42 / 71 |

    Reading it: the cache lowers the median time to first token by 18 to 21% for the engine and by
    23 to 37% for vLLM (from unrounded values; the rounded milliseconds in the table give a
    slightly wider range), which is 8 to 14 ms in both (a 1.1k-token prefill is short on this GPU,
    so the absolute saving is small). These runs measured speed only: no test has yet compared the
    generated text with prefix-cache hits against an uncached run on real weights. Where the engine is overloaded (16 req/s) the cache raises
    delivered throughput by 11% (the ranges do not overlap, but that cell has two cache-on runs
    because one was flagged contended). vLLM's throughput does not move because it is not
    saturated. Prefix-aware routing's benefit (D-007) is a different question and is unmeasured on
    real replicas. Seeds 0 and 1 and the first engine cache-on seed-2 sweep ran before the monitor
    below existed (27 of the 36 runs); their flags say "no coverage", not "disturbed".
  - **Is the machine consistent between runs? (monitor, audit, repeat).** The sweep's own check
    (GPU above 10% in five samples before the load) misses other users' CPU, anything that starts
    mid-run and GPU slowdown, so `bench/machine_monitor.py` and `bench/machine_audit.py` were
    added (`results/machine-monitor-p3.jsonl`, `results/machine-audit-p3-p4.md`). The monitor
    ran for 55 minutes (1,593 samples, from the last third of pass 3 to the end of pass 4):
    other users' CPU at most 0.015 cores (mean 0.0002; 24 cores on the machine), no GPU process
    that was not ours, temperature 27 to 66 C, power at most 456 W, and the only throttle reason
    the driver reported was the ordinary power cap (178 of 1,593 samples). All 29 runs inside that
    window audit clean. For the earlier, unmonitored passes, pass 4 repeated 20 configurations
    from pass 2 (seeds 1 and 2) under the monitor: over the 17 pairs neither run flagged,
    delivered throughput differed by 1.3% on average and 4.6% at most (engine 1.2% and 2.2%,
    Hugging Face 1.9% and 4.6% with the repeat slightly faster in 7 of 8, vLLM 0.0%); the three
    originally flagged runs repeated within 0.1, 0.1 and 3.2%. Below saturation delivered
    throughput equals the offered rate by construction, so the informative pairs are the
    saturated cells (rate 16): from -0.5 to +4.6%. That is evidence the earlier runs were not
    disturbed, not proof: two seeds, one afternoon. **The sweep's contention flag is weak:** all
    six runs it flagged (0 of 143 unflagged ones have the pattern) show one first sample of 12 to
    26% followed by four zeros, none was inside a monitored window, the cause is unknown, and
    their throughput matches their repeats; a one-sample blip should not by itself decide that a
    run is contended.
  - **Is the scheduler's text right? (`bench/scheduler_eval.py`, frozen prompts.)** Every speed
    number above comes through the scheduler (batched, padded, masked attention over a paged
    cache), and the plain-engine evaluation (50 of 50 identical to Hugging Face in bf16) does not
    test that path: the plain engine calls the same kernels as Hugging Face. So the same 50
    prompts as that evaluation (their exact ids, hash-checked) were served through the real
    scheduler in three configurations (as the server runs it; prefix cache off; a pool of 138
    blocks that forced 35 preemptions by recompute), 64 greedy tokens, free-running, against
    Hugging Face `generate` on the same GPU and dtype. **fp32: 50 of 50 identical in all three
    configurations** (`results/scheduler-eval-rtx5090-fp32-frozen.json`), which rules out a gross
    bug in the mask, the paging or the recompute. **bf16: 35 of 50 identical as served and with the
    cache off, 32 of 50 with preemption**, and exactly the same prompts diverge when the run is
    repeated (`...-bf16-frozen.json`, `...-repeat.json`), so it is deterministic. The 15 diverging
    prompts were then examined in Hugging Face's own logits at the step where the two first
    differ: the logit of the reference's token minus the logit of the scheduler's token is exactly
    0 in 5 cases, one bf16 step (0.125, logits of size 16 to 32) in 9, 0.031 in 1, **never more
    than 0.125**; in 10 of the 15 Hugging Face's own `generate` picked a token that its own
    forward pass does not rank first. The diverging prompts are also the tie-rich ones (2.1 exact
    tie steps per prompt in the plain evaluation, against 0.7 for the others). Reading: in bf16
    the batched, padded kernels round differently from Hugging Face's, and where two tokens are
    tied at bf16 resolution that flips the choice; the scheduler is not producing wrong text. This
    is evidence of rounding, not a proof: a bug that moved logits by less than one bf16 step would
    look the same. Two earlier bf16 runs (`results/scheduler-eval-rtx5090-bf16.json` 39 of 50 and
    `...-bf16-gaps.json` 34 of 50) used regenerated prompts, which change when this repository's
    files change (the prompt generator reads them), so they are different prompt sets and are
    kept only as the record of how that was found; the frozen runs supersede them.
  - **fp32 on this card (`results/fp64-truth-rtx5090.txt`).** Against float64 the worst logit
    error over the 50 prompts is 1.8e-4 for Hugging Face fp32 on the CPU and **1.0e-3 for both
    Hugging Face and this engine on the GPU** (identical, since they call the same kernels);
    the medians are equal (2.4e-5 and 2.6e-5). So the GPU's fp32 is about 5.6 times worse than
    the CPU's in the tail, and 2.4 times worse than the RTX A6000's 4.2e-4 (D-002). The cause is
    not established. `bench/fp32_probe.py` (`results/fp32-probe-rtx5090.json`) rules out the
    obvious suspect: with the precision settings the tests use (TF32 off, "highest"), the matmul,
    the output head, softmax attention and RMS norm are each as accurate as on the CPU (relative
    error about 1e-6 against float64), and the cuBLAS emulation variables are unset; TF32, if it
    were on, would show as 3e-4 in the matmul and the head, which it does not. The 5.6-fold
    tail error therefore comes from how the 16 layers accumulate small differences, which a
    layer-by-layer comparison against float64 would locate; not done. The engine matches
    Hugging Face exactly on the same GPU, which is what the GPU contract tests (D-019).
  - **Where the saturated time goes (`bench/profile_decode.py --offline-requests`).** The scheduler
    alone, with no server, 128 requests of 256-token prompts and 128 new tokens, all waiting at
    the start: 3,243 tokens/s (25.3 req/s) with a maximum batch of 32 and **5,344 tokens/s (41.8
    req/s) at 64**, spending 67 to 74% of its time in decode and 25 to 32% in admission, which is
    the one-at-a-time prefills. Pass 5 then measured the engine through the server at saturation:
    about 2,050 tokens/s at batch 64, so this offline run is 2.6 times faster. **The first
    reading, that the server layer loses the difference, is withdrawn:** the engine thread spends
    97 to 98% of its time inside the scheduler step, 2 to 3% routing tokens and 0.2 to 0.3% idle
    (D-021), and one step costs 0.43 to 0.51 ms per generated token against this run's 0.19. The
    offline run is not a like-for-like control: it had the prefix cache off and fixed 256 and 128
    token lengths, while the server had the cache on (34,000 evictions per run on random prompts
    that hit nothing) and a lognormal length mix that pads every step to the longest sequence.
    The controlled offline run that followed (D-021) put the real length mix back: 0.38 ms per
    token, twice this run's, and the cache costs under 1%; the server remains 19 to 31% above it.
  - **Capacity, measured above the arrival cap (pass 5, `results/saturation-rtx5090.md`,
    `bench/saturation_report.py`).** The engine and Hugging Face were offered 32 req/s and vLLM 64
    req/s (above what each serves), four seeds, the three systems interleaved within each seed so
    every ratio is paired; the machine audit is clean for all 20 runs (1,482 monitor samples).
    Delivered throughput, mean (minimum to maximum) over the four seeds:

    | System | req/s | tokens/s | Notes |
    | --- | --- | --- | --- |
    | Hugging Face static, batch 64 | 6.94 (6.03 to 8.48) | 740 to 1,210 | depressed by the client deadline (below) |
    | This engine, batch 32 | 11.61 (11.15 to 12.04) | 1,671 | |
    | This engine, batch 64 | **14.20 (13.22 to 15.99)** | 2,046 | the engine's capacity |
    | vLLM, 32 sequences | **59.63 (58.73 to 60.78)** | 8,630 | one seed flagged generator-saturated |
    | vLLM, 32 sequences, eager mode (two seeds) | 29.01 and 29.56 | 4,207 and 4,298 | no CUDA graphs |

    Paired per seed, **vLLM delivers 4.22 times the engine at batch 64 (3.71 to 4.51)** and 5.14
    times at batch 32 (4.93 to 5.27); this replaces the "at least 4 times" above with a measured
    figure. The engine's capacity is about 14 req/s: the 14.35 it delivered at 16 req/s offered
    (pass 2) was already at its limit. Hugging Face's number at 32 req/s is lower than the 9.03 it
    delivered at 16 because an overloaded static-batching server keeps computing requests the client
    has already abandoned at its 120 s deadline (1,085 to 1,407 of 1,920 completed), so its capacity
    is better read as its best rate, 9.0 at batch 64; the engine's lead over it is therefore about
    **1.6 times** (14.2 against 9.0), and the paired 2.1 times at 32 req/s overstates it.
  - **What CUDA graphs are worth in vLLM (control, `results/sat-vllm-eager-rtx5090-seed{0,1}`).**
    With `--enforce-eager`, vLLM's median inter-token latency rises from about 3 ms to 6.5 to 7.1
    ms and its capacity falls from 59.5 to 29.3 req/s: **graph capture is worth about a factor of
    2 of vLLM's capacity here.** Eager vLLM is still about 2.0 times the engine at batch 64 (2.2 and
    1.9 per seed), so the gap to the engine is not graphs alone: roughly a factor of 2 from graphs
    and a factor of 2 from everything else (fused kernels and attention that reads the blocks in
    place, scheduling, the Python in the step). This bounds what D-020 can be expected to deliver.
    Two seeds, one configuration.
  - **Prefix-cache correctness on real weights (`bench.scheduler_eval --shared-prefix-groups`,
    pass 5).** 50 prompts of 8 shared prefixes of 1024 tokens plus 64 random tokens, 64 greedy
    tokens, 43,008 prompt tokens served from the cache. **fp32: 50 of 50 identical to Hugging Face
    with the cache on and off, and the cache-on and cache-off outputs are identical to each other
    (50 of 50)**, so the cache returns the same text. bf16: 39 of 50 with the cache, 41 of 50
    without, every divergence within one bf16 logit step (maximum 0.125) in Hugging Face's own
    logits; cache on against off differ on 12 prompts, which is the rounding effect D-005
    predicted (cached blocks were computed in a different batch shape), not a wrong token. The
    third ("preempting") configuration did not preempt in this run (the pool was not small
    enough for these prompts), so preemption with cache hits is **not** covered here; the
    preemption evidence is the fp32 50 of 50 with 35 preemptions on the standard prompts.
  - **Limits.** One consumer GPU, one model, one workload shape, bf16 only; one shared-prefix
    setting; the Hugging Face best setting is at the edge of its grid
    (batch 64 is about the memory limit); the box's code was a `git archive` of commit b101006, so
    the environment captures record `git.commit: null`.

### D-020 Speed experiment: CUDA graphs for the decode step (PLANNED, criteria fixed in advance)

- **Status:** planned 2026-11-24; **PARKED the same day after its prerequisite measurement (see
  below): on the real length mix the step is GPU-bound and graphs can give at most 1.07 to 1.14
  times. Nothing was implemented; D-025 comes first and this is re-tested after it.** This entry
  was written before any code so that the success test cannot move after the result is seen.
- **Hypothesis:** D-003's profile found the decode step launch-bound (about 950 kernels per step,
  the GPU idle for 52% of a batch-32 step). Capturing the step in a CUDA graph per bucket of batch
  size and padded width removes the launch gaps, so the step should approach its GPU busy time
  (4.8 ms at batch 32 against 9.9 ms measured).
- **Design constraints:** an opt-in `--cuda-graphs` server flag; the default path is unchanged, so
  every recorded result stays reproducible from its commit. Static input buffers; padding rows must
  write only to a scratch block so they cannot corrupt a live sequence; buckets chosen up front.
- **Amendment, 2026-11-24, before any implementation (from the independent review).** The first
  version of this entry required, as its end-to-end criterion, a mean delivered throughput at 16
  req/s of at least 16.5 req/s. That was unreachable: delivered throughput is capped by the
  arrivals, which average 15.95 req/s at 16 offered for the four seeds (D-019), so even an
  infinitely fast engine fails it. It also compared against a stored number from another session
  and ignored prefill and the server path. The criteria below replace it; nothing had been built.
- **Success criteria (fixed now, version 2).** Every comparison is baseline (the default path)
  against `--cuda-graphs`, **interleaved by seed within one session**, with the machine monitor
  running and the audit clean; the baseline is re-measured then, never taken from an earlier day.
  (a) *Correctness gates, all required:* (i) `bench.scheduler_eval` in fp32 on the frozen prompts of
  the recorded greedy evaluation, 50 of 50 identical to Hugging Face in all three configurations;
  (ii) the same in bf16 with every divergence within one bf16 logit step (0.125) in Hugging Face's
  own logits, as the logit-gap record shows for the default path (D-019); (iii) a shared-prefix
  scheduler evaluation in which the cache is hit, fp32, 50 of 50; (iv) eager and graph logits
  bit-equal on identical inputs in fp32, and the real rows' logits unchanged when padding rows are
  added; (v) a server run with zero failed requests and the CPU test suite passing.
  (b) *Step time (diagnostic):* `bench.profile_decode` median wall time at batch 32, at least 30%
  below the baseline measured in the same session. (c) *End to end (the claim):* the engine's
  delivered throughput at **32 req/s offered**, above the engine's capacity, batch 64, four seeds,
  as the paired per-seed ratio graphs over baseline: mean at least 1.25 and every seed at least
  1.10. (Expected before implementing: the offline scheduler spends 67 to 74% of its time in
  decode and delivers 2.6 times what the server does at saturation (D-019), so halving the decode
  step can raise the server's saturated throughput by anywhere from 0 to about 50%; 25% is inside
  that range and is not a foregone conclusion.)
- **Note added after pass 5 (2026-11-24, still before any implementation; the criteria above are
  unchanged).** Two facts bound the expected end-to-end gain. vLLM's own eager-mode control shows
  graph capture is worth about a factor of 2 of its capacity (D-019), and the engine thread is
  busy inside `scheduler.step()` 97 to 98% of the time at saturation with a step about 2.5 times
  slower than the fixed-length profile (D-021), so only part of the step is launch overhead. The
  25% bar for (c) remains inside the plausible range but not a foregone conclusion, and the
  D-021 follow-up (the real length mix offline) should be read first.
- **Prerequisite measurement, added 2026-11-24 after the D-021 follow-up and before any
  implementation (criteria above unchanged).** The profile behind this entry used 32 sequences of
  exactly 256 tokens; the real mix doubles the step cost (D-021), and the independent review asked
  for the step to be measured on it. So before building graphs, profile the decode step on a
  batch whose context lengths are drawn from the standard workload at the mean batch the server
  sees at saturation (about 60). Predictions, written now: (1) the GPU is idle for less than 35%
  of that step (it was 39% at batch 64 with fixed lengths), which would cap what graphs can give
  at about 1.5 times for the step; (2) attention plus gather and copy are at least 60% of the GPU
  busy time (they were 56% at batch 64). Interpretation: if (1) and (2) hold, graphs alone cannot
  reach the 25% end-to-end bar and the larger lever is the attention and gather path, so D-020 is
  run as written only as a bounded, expected-partial experiment, with the fused-attention work
  ranked above it; if the GPU is still idle more than 45% of the step, graphs are worth running
  first.
- **Result of the prerequisite measurement (`results/profile-mix-rtx5090.json`, four seeds, a
  batch of 60, the same session as the fixed-length baseline, machine monitor quiet):**

  | | wall ms/step | GPU busy ms/step | GPU idle | attention + gather/copy | padded work |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | fixed 256 tokens, batch 64 (this session) | 7.81 | 6.23 | 20% | 56% | x1.0 |
  | real mix, seed 0 | 20.80 | 18.82 | 10% | 85% | x3.79 |
  | real mix, seed 1 | 25.40 | 23.63 | 7% | 88% | x4.95 |
  | real mix, seed 2 | 19.65 | 17.89 | 9% | 85% | x3.74 |
  | real mix, seed 3 | 14.61 | 12.80 | 12% | 78% | x2.30 |

  Prediction (1), GPU idle under 35%: **met by a wide margin** (7 to 12%, mean 9%). Prediction
  (2), attention plus gather at least 60% of GPU time: **met** (78 to 88%, mean 84%). So on the
  real length mix **the decode step is GPU-bound, not launch-bound**: it takes 2.6 times as long
  as the fixed-length step (20.1 against 7.8 ms), the extra time is almost entirely attention and
  the gather, and the padded batch handles 2.3 to 4.95 times (mean 3.7) the token positions it
  needs (mean context 443 tokens, longest 1,049 to 2,185). Eliminating every launch gap would
  speed the step by only **1.07 to 1.14 times**, so by the interpretation fixed above **CUDA
  graphs cannot reach this entry's 25% end-to-end bar and D-020 is parked**, not run; the
  attention and gather path is the larger lever (D-025). If attention and gather cost were
  proportional to the positions actually needed, the step could fall from about 18 ms of GPU time
  to about 7 (an estimate, not a measurement); once that is done the idle share will rise and
  graphs become worth re-testing. Two caveats from the same session: the GPU busy time of the
  fixed-length batch 64 reproduced (6.23 against 6.24 ms) but its wall time did not (7.81 against
  10.20 ms two sessions ago), so the CPU-bound part of a step varies by about a quarter between
  sessions on this shared host, which is why every baseline here is re-measured in the same
  session; and the profile is of one step in isolation, not of a running server.
- **Amendment 2: re-test on the kernel path (2026-11-24, written before any graph code exists;
  no graph result of any kind exists; this replaces the numbers of (b) and (c) and the baseline,
  for the reasons given, and nothing else).** D-025's kernel makes the real-mix step 52% shorter
  (diagnostic, D-025) and leaves the GPU idle 20 to 37% of it, so graphs are now worth testing,
  but the criteria above were written for the gather path and two of them can no longer be met
  even by a perfect implementation, which is the mistake the first amendment of this entry already
  corrected once:
  - *Baseline.* Baseline is the engine with `--paged-attention-kernel`; the variant is the same
    with `--cuda-graphs` added. Graphs on the gather path are not tested (D-020 stays parked
    there). Interleaved by seed within one session, monitor on, audit, self-test first, as before.
  - *(b), step time.* A step on the real mix at batch 60 is about 9.4 ms with the kernel, of which
    the GPU is busy about 6.9 ms (26% idle). Removing every launch gap cannot cut the wall time
    by more than that 26%, so the 30% bar cannot be met. New (b): median wall time of the real-mix
    step at batch 60 (`bench.profile_decode --mix-seeds 0,1,2,3 --mix-attention triton` with and
    without graphs) at least **15% lower** on average and at least 8% lower on every seed.
  - *(c), end to end.* Decode is 67 to 74% of the scheduler's time offline (D-021) and the engine
    thread is busy inside the step 97 to 98% of the time at saturation, so a step that is 26%
    faster gives at most about 1.2 times; 1.25 cannot be met. New (c): engine batch 64 at 32
    req/s offered, four seeds, paired per-seed ratio of delivered throughput, **mean at least 1.10
    and every seed at least 1.05**.
  - *(a), correctness.* (i) and (iii) as written (fp32, frozen and shared-prefix prompts, 50 of 50
    in all three configurations, with the kernel on). (ii) is replaced by something stricter that
    is also the right test: graph capture must not change a single number, so in fp32 **and** bf16
    the graph path's generated tokens are identical to the eager kernel path's (equal output
    hashes, all configurations, both prompt sets), which carries over D-025's and D-026's accuracy
    findings unchanged. (iv) as written (eager and graph logits bit-equal on identical inputs in
    fp32; the real rows' logits unchanged by padding rows). (v) as written.
  - *Predictions, written now:* (b) the step falls 15 to 25%; (c) the mean ratio is 1.10 to 1.20,
    so the new bar is inside the range but not a foregone conclusion; (a) holds because the same
    kernels run in the same order.
  - *Interpretation, fixed now:* (a) fails: revert, nothing claimed. (a) holds, (b) passes, (c)
    passes: report the gain as the bundle it is (graphs, static buffers, a scratch block for
    padding rows) and record the new profile. (b) passes and (c) fails: the rest of the server
    (prefill, scheduling) dominates, which is the next item. (b) fails: capture does not remove
    the launch overhead in this design (or the idle time is not launch gaps); record the profile.
- **Build and first GPU result of the re-test (2026-11-24; `engine/cuda_graph.py`, opt-in
  `--cuda-graphs` with `--paged-attention-kernel`; commit `0aa96e0`; results
  `results/d020-gates-gpu-tests.log`, `results/d020-gates-session.log`).** Built: static
  buffers, batch buckets (1, 2, 4, 8 and steps of 8 to the maximum batch), one captured graph per
  bucket, a scratch block reserved from the pool for padding rows, a fixed table width of 256
  blocks with eager fallback (counted) for wider steps, and the rotary frequency copy cached per
  device (a host-to-device copy cannot be captured; the numbers are unchanged). 13 CPU tests (the
  capture-off path) catch every deliberate breakage of the code (10 of 10 after one test was
  added for the survivor). **On the GPU, the real capture worked at the first attempt, and a
  captured step with no padding is bit-equal to the eager kernel path in fp32 (that test
  passed).** The second GPU test, which I had written to demand bit equality for padded steps,
  **failed**: over the eight steps (6, 6, 5, 4, 3, 3, 2, 1 real rows, buckets 2, 4, 8), seven were
  bit-equal to the eager run and the last, **one real row padded to a bucket of two, differed by
  1.8e-7** in the fp32 logits (a few ulps). That test aborted at that step, so the comparison of
  the live blocks did not run in that session. The session script stopped there by design and
  ran none of the scheduler evaluations.
  - *Reading.* A batch of one against a batch of two is a different matrix shape, and cuBLAS can
    choose a different kernel, hence a different accumulation order, for a different shape; so
    this looks like batch-shape dependence of eager PyTorch, not padding rows contaminating real
    rows. That is a hypothesis; the test added below checks it.
  - **Amendment 3, POST-HOC (written after seeing that result, before any further graph
    result).** Criterion (a)(iv) said the real rows' logits must be "unchanged when padding rows
    are added"; my test read that as bit-for-bit, and the one-row case shows that under that
    reading the criterion fails for a reason that is not contamination. The criterion is
    therefore split, and this split is a **post-hoc choice, labelled so**: (iv-a) a captured
    step without padding is bit-equal to the eager kernel path in fp32 (passed); (iv-b) with
    padding, real-row logits and every live block are within 1e-6 of the eager run at the real
    batch size (fp32 noise), and the number of bit-equal steps is reported; (iv-c) the padding
    rows cannot influence real rows at all: with the scratch block set to NaN in one run, the
    real rows' logits and all live blocks are bit-identical to a run with its natural contents;
    (iv-d) eager row 0 at batch 1 against batch 2, with no graph, differs by no more than the
    same noise (this documents the cause). Everything else in amendment 2 stands; in particular
    the end-to-end criterion (ii), the graph path's tokens identical to the eager kernel path's
    (equal output hashes), is **unchanged and still strict**, and, since the batch shape does
    reach the numerics, it may fail for the same reason; if it does, that is recorded as a
    failure of (a) and not explained away.
- **Gates result of the re-test (2026-11-24, same machine; self-test first, monitor on; commit
  `1dfe734` for the passing run; `results/d020-gates-{2,3}-*`,
  `results/scheduler-eval-rtx5090-{fp32,bf16}-{frozen,prefix}-d020graphs.json`).** Session 2
  (`d020-gates-2-*`) ran the revised GPU tests (4 of 4 pass) and then every scheduler evaluation
  stopped on a harness bug of mine: the evaluation's leak check counted the decoder's reserved
  scratch block as a leaked block (fixed, with a test that the check still catches a real leak).
  Session 3 (`d020-gates-3-*`) is the complete run.
  - **GPU tests, 4 of 4 pass:** (iv-a) a captured step without padding is bit-equal to the eager
    kernel path in fp32; (iv-b) over eight padded steps seven are bit-equal to eager and the
    worst difference is 1.8e-7, with the live blocks within 1e-6; (iv-c) with the scratch block
    set to NaN the real rows' logits and all live blocks are bit-identical to the unpoisoned run,
    so padding rows cannot influence real rows; (iv-d) eager row 0 at batch 1 against batch 2,
    with no graph, also differs by 1.8e-7, so **the hypothesis is confirmed: the difference is
    batch-shape dependence of the GEMMs, not padding and not capture.**
  - **(a)(i) and (iii), fp32: met.** With the kernel and graphs, 50 of 50 identical to Hugging
    Face in all three configurations on the frozen prompts (35 forced preemptions) and on the
    shared-prefix prompts (43,008 prompt tokens from the cache). **The fp32 outputs are
    hash-identical to the eager kernel path's in all six configurations.**
  - **(a)(ii) as fixed in amendment 2, NOT met:** in bf16 the graph path's outputs are **not**
    hash-identical to the eager kernel path's in any of the six configurations. Identical to
    Hugging Face, eager kernel against graphs: frozen 29, 33, 29 against 31, 32, 31 of 50
    (no-cache, preempting, served); shared-prefix 43, 41, 41 against 41, 40, 40. One graph-path
    divergence is above 0.125 (0.1875, shared-prefix set), as the eager kernel's was in D-025; the
    rest are at most 0.125. The cause is the confirmed one: padding to a bucket changes the batch
    shape the GEMMs see, so bf16 rounding differs on near-ties; no evidence points at the
    capture or the padding, but the criterion asked for identical tokens and the tokens are not
    identical. As written in advance, **this is recorded as a failure of (a); nothing is claimed
    about graphs.** The code stays in the repository, opt-in and off by default, unclaimed (the
    default path was never changed by it, so there is nothing else to revert).
- **Diagnostic speed measurement of graphs, planned 2026-11-24, written before it is run. NOT the
  amended (b) and (c) and NO claim: gate (a)(ii) failed in bf16, and that rule stands.** Purpose:
  to learn whether graphs are worth any further work (a D-027 on their bf16 accuracy, in the style
  of D-026). Design as in amendment 2 with the alternation added: (1) the real-mix step profile,
  four seeds, batch 60, kernel without and then with graphs, interleaved within each seed
  (`bench.profile_decode --mix-attention triton-graphs`); (2) the engine at saturation, batch 64,
  32 req/s offered, 60 s, four seeds, kernel and kernel plus graphs paired within each seed, in
  alternating order (eager first on seeds 0 and 2). Predictions, written now: the step is 15 to
  25% shorter (the GPU is idle at most 26% of it); the paired throughput ratio is 1.10 to 1.20; the
  graph server completes all requests. Reading, fixed now: mean ratio at least 1.10 and every
  seed at least 1.05: graphs would have met the amended (c) on the numbers, so a D-027 for their
  bf16 accuracy is worth writing; the step at least 15% shorter but the ratio under 1.05 on any
  seed: the rest of the server dominates and graphs stop here; the step less than 8% shorter:
  the idle time is not launch gaps, and graphs stop here. Reported as diagnostic whatever it
  shows.
- **Result of the graphs diagnostic (2026-11-24, same machine; commit `632be40`; self-test before
  the profile and each seed; monitor on and `results/machine-audit-d020-speed.md`: all 8
  saturation runs clean, other users' CPU at most 0.01 cores, no foreign GPU process;
  `deploy/gpu_d020_speed.sh`, `results/profile-mix-d020-rtx5090.json`,
  `results/d020-sat-{eager,graphs}-rtx5090-seed{0..3}/`). DIAGNOSTIC ONLY, NOT A CLAIM (gate
  (a)(ii) failed in bf16).**
  - *Real-mix step, batch 60, median wall ms, kernel eager then kernel plus graphs:* seed 0 8.77 to
    7.94, seed 1 10.26 to 9.08, seed 2 9.21 to 7.74, seed 3 9.08 to 6.52; **9.5, 11.6, 16.0 and
    28.1% shorter, mean 16.3%.** The GPU idle share falls from 21 to 37% to 12 to 14%.
  - *Engine at saturation, batch 64, 32 req/s offered, delivered req/s, kernel eager then kernel
    plus graphs:* seed 0 20.21 to 29.05, seed 1 20.96 to 29.72, seed 2 21.02 to 28.46, seed 3
    20.76 to 28.67; **paired ratios 1.437, 1.418, 1.354 and 1.381, mean 1.398, lowest 1.354.**
    Inter-token latency p50 fell from 16 to 17 ms to 9.6 to 10.4 ms. Every run completed all
    1,920 requests. The eager-kernel figures (mean 20.74) agree with the D-025 diagnostic's
    kernel runs (mean 21.59, same code) to 4%, so the sessions are consistent.
  - *Against the predictions and reading fixed beforehand:* the step is 16% shorter (predicted 15
    to 25%, met; every seed at least 8%, met). **The throughput prediction was wrong: the ratio
    was predicted at 1.10 to 1.20 and is 1.35 to 1.44.** The reading that applies is the first
    one: mean at least 1.10 and every seed at least 1.05, so graphs would have met the amended
    (c) on the numbers, and a D-027 on their bf16 accuracy is worth writing. Why throughput
    gains more than the isolated step does is not known; one untested explanation is that in the
    running server the engine thread's Python and launch work competes with the web server's
    threads for the interpreter lock, so removing about 950 launches per step helps more than
    the isolated step profile shows (the profile has no server around it).
  - *Together:* gather path 13.97 req/s (D-025 session), kernel 21.6, kernel plus graphs 29.0,
    about 2.1 times the gather path in total; against vLLM of an earlier session (not measured
    in these sessions, so only a rough comparison) the gap is about 2.1 times with vLLM at 32
    sequences (59.6 req/s, from 4.2 times) but **at least about 2.85 times with vLLM at 64
    sequences** (82.6 req/s, one seed, a lower bound, D-019), which is the engine's own setting and
    so the fairer comparison. (Correction, added the same evening after the second review: the
    first version of this paragraph quoted only the 32-sequence figure.)
  - *Why the gather arm lost requests, and how much it matters (2026-11-24, from the recorded results
    with `bench/inflight.py`).* In all four gather runs the number of requests in flight peaks at
    **exactly 997**, and the first `ConnectError` happens when that value is reached (54.0 to 59.2 s
    into the run); the kernel runs peak at 630 to 737, the eager-kernel runs at 680 to 737 and the
    graph runs at 147 to 246, with no failures. A ceiling that exact is what a limit of 1,024 open
    files per process (the Linux default) would produce with about 27 descriptors already in use;
    this is **strongly supported but not confirmed** (the limit was not read from the machine).
    *Update, 2026-12-01:* the limit was read on the machine: the shell that starts our jobs (a
    `capsule exec` session) has a soft open-file limit of 1,024 and a hard one of 1,048,576. That
    confirms the limit exists and that it is the default; it is still inferred, not measured, that the
    earlier server and generator processes ran with it (their own limits were not recorded then; the
    sweep manifest records them from 2026-11-25 on). Raised to 65,536 for the session of 2026-12-01.
    Consequence: only the gather path reached the ceiling, so its whole-run figures include the
    last seconds of failed arrivals and a drain. In a steady-state window before any failure (15
    to 50 s, completed requests per second) the arms deliver gather 15.05, kernel 21.38, eager
    21.24 and graphs 30.42 req/s, so the paired kernel over gather ratio is **1.43 (1.33 to 1.54)**
    against the whole-run 1.55 (1.42 to 1.68), and graphs over eager is 1.43 (1.36 to 1.50)
    against 1.40. The conclusions stand (the steady-window ratios also clear the D-025 (c) bars of
    mean 1.30 and every seed 1.15, lowest 1.33), but **the pre-registered whole-run figure flatters
    the kernel by about 0.1**, and any comparison at saturation must record the open-file limit and
    raise it (`ulimit -n`) for every system.
  - **Still not a claim:** gate (a)(ii) failed (bf16 outputs not hash-identical to the eager
    kernel path), each seed was run once per variant, one GPU, one model, one workload shape.
- **Pre-stated interpretation.** (b) passes and (c) fails: decode is not the bottleneck at
  saturation, the server path and prefill are (see D-021), which is a result. (b) fails: graphs
  do not remove the launch overhead in this design. (a) fails: revert. All pass: record the gain
  and the new profile. A positive result would bundle graphs with static buffers and a changed
  gather, so it is reported as that bundle, not as the effect of graphs alone. As a control, vLLM
  is also run with `--enforce-eager` to bound what graphs can be worth on this stack.
- **Stopping rule:** time-boxed to about a day and three GPU sessions. If (a) fails, revert and
  record why. If (a) holds but (b) or (c) does not, record it as a negative or partial result with
  the new profile; do not adjust the criteria afterwards. A fused paged-attention kernel and
  chunked prefill (D-003's stretch goals) are not part of this experiment.
- **Measured effect:** none yet.

### D-021 Where the server loses capacity: attribute it before changing anything (PLANNED, predictions fixed in advance)

- **Status:** planned 2026-11-24. The only code change is accounting: the engine thread now counts
  the seconds it spends in `scheduler.step()`, routing tokens to the HTTP side, taking requests
  from the inbox, and idle, reported in `/info` as `engine_thread_seconds` (the load generator
  records `/info` at the start and the end of every run). Server behaviour is unchanged.
- **Question:** the scheduler run offline delivers 5,344 tokens/s at batch 64 (D-019); the best
  the server has been measured to deliver is about 2,060. Where does the difference go: the engine
  thread running slower inside the server (it shares Python's global interpreter lock with the
  HTTP event loop, which also handles every streamed token), time spent routing tokens (one
  cross-thread call per token), the engine thread starved of work, or a difference in how
  arrivals fill the batch?
- **Predictions, written before the saturation data (pass 5, 32 req/s offered):** (1) the engine
  thread is almost never idle at saturation; (2) `step` is at least 70% of the thread's time and
  `route` under 10%; (3) the mean time of one scheduler step inside the server is at least 30%
  above the offline figure (about 10 ms decode plus admission per step), which would indicate
  contention for the interpreter lock.
- **Interpretation, fixed now:** if (1) fails, the engine is starved and the cause is upstream
  (arrival handling), not the scheduler. If `route` is 10% or more, batch the pushes to one per
  step. If the step time is at least 30% above offline, the candidate fixes are a shorter switch
  interval, one push per step, or moving the scheduler into its own process; each is a separate
  opt-in experiment with its own criteria written before it is run. If the step time matches
  offline and the thread is busy, the server is not the loss and the offline workload (fixed
  lengths, all requests waiting) is not representative; that would be reported as such.
- **Result (pass 5, four seeds, 32 req/s offered; `results/saturation-rtx5090.md`):**

  | Run | step | route | idle | ms per step | ms per token | mean decode batch |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | engine b64 (four seeds) | 97% | 2.4 to 2.8% | 0.2 to 0.3% | 25.0 to 30.1 | 0.43 to 0.51 | 57.6 to 58.5 |
  | engine b32 (four seeds) | 98% | 1.9 to 2.2% | 0.2% | 18.1 to 19.3 | 0.58 to 0.61 | 30.6 to 31.4 |
  | offline scheduler, b64 / b32 (D-019) | | | | | 0.19 / 0.31 | |

  Prediction (1), almost never idle: **met** (0.2 to 0.3%). Prediction (2), step at least 70%
  and route under 10%: **met** (97 to 98% and 2 to 3%). Prediction (3), a step inside the server at
  least 30% slower than offline: met numerically (2.3 to 2.7 times per token at batch 64, 1.9 to
  2.0 at batch 32), **but that comparison is confounded and does not support the interpretation
  "contention for the interpreter lock":** the offline run had the prefix cache off and fixed
  256 and 128 token lengths; the server had the cache on (about 34,000 block evictions per run on
  random prompts that hit nothing) and a lognormal length mix, so every step is padded to the
  longest sequence in the batch. Under the interpretation table fixed above the only conclusion
  that follows is the first: **the loss is inside `scheduler.step()` under the real workload, not
  in routing tokens, the inbox or an idle engine** (about 5% of thread time in total). Whether it is
  the workload and the cache or interpreter-lock contention is not yet decided.
- **Follow-up, written before it is run (2026-11-24):** run the scheduler offline with the
  server's own requests (the standard workload's lognormal lengths for seeds 0 to 3, all
  waiting at once) with the prefix cache on and with it off, batch 64. Predictions: (a) with the
  real length mix and the cache off, the cost per token is at least 1.5 times the fixed-length
  figure (0.19 ms), from padding alone; (b) turning the cache on adds at least 10% per token on
  this workload, where it never hits. Interpretation: if the offline run with the real lengths
  and the cache on reproduces the server's 0.43 to 0.51 ms per token within 20%, the server layer
  costs nothing measurable and the loss is the padded attention, the cache bookkeeping and the
  prefills (so a fused paged-attention kernel and cheaper cache bookkeeping come before any server
  change); if it is more than 20% below, the remainder is contention or event-loop cost and the
  candidate fixes above are tried next, each with its own criteria written first.
- **Result of the follow-up (2026-11-24, `results/offline-workload-rtx5090.json`, batch 64, the
  standard workload's own 1,920 requests per seed, machine monitor running).** Cost per generated
  token inside the scheduler step, offline, in ms:

  | Seed | cache off | cache on | server (pass 5) | server / offline (cache on) |
  | ---: | ---: | ---: | ---: | ---: |
  | 0 | 0.385 | 0.388 | 0.510 | 1.31 |
  | 1 | 0.359 | 0.361 | 0.428 | 1.19 |
  | 2 | 0.397 | 0.400 | 0.496 | 1.24 |
  | 3 | 0.376 | 0.379 | 0.488 | 1.29 |

  Prediction (a), at least 1.5 times the fixed-length cost from the length mix alone: **met**
  (mean 0.382 against 0.187, **2.04 times**). Prediction (b), the cache adding at least 10% per
  token on a workload where it never hits: **not met**: it adds **0.5 to 0.8%** even with 38,000
  to 40,000 block evictions per run, so the cache's bookkeeping is negligible. The interpretation
  rule fixed above gives a mixed answer: the server's cost is within 20% of the offline cost in 1
  of the 4 seeds (it is 19 to 31% higher, mean 26%), so neither clean outcome applies. What the
  data support: **about three quarters of the server's step cost is reproduced offline from the
  workload alone** (the real length mix doubles the cost relative to fixed 256-token sequences),
  and a remainder of about a fifth to a quarter of the server's cost per token (19 to 31%) is not
  explained by the workload or the cache; interpreter-lock contention or extra Python in the
  server process would fit but is untested. Offline the scheduler delivers 2,500 to 2,770 tokens/s
  (17.4 to 19.4 req/s) against the server's 2,050 (14.2): 1.27 times. Offline, decode is 82 to
  84% of the time and admission (the one-at-a-time prefills) 16 to 18%.
  **Consequences:** the lever with the most in it is whatever makes the step cost depend on the
  length mix, the padded gather and masked attention (not measured separately here: whether the
  doubling is padding to the longest sequence or longer contexts needs the paging experiment's
  length statistics, D-023); fixing the server layer could recover at most about 20 to 25%. A
  first attempt at this run failed after four runs with a GPU out-of-memory error from a harness
  bug (a reference cycle kept each run's KV pool alive); its four completed runs, seen only in
  the log, agree with this rerun to within 0.001 ms per token, and the bug is fixed and tested.
- **Measured effect:** the attribution above; no speed change has been made.

### D-022 Router on real engine replicas (PLANNED, criteria fixed in advance)

- **Status:** planned 2026-11-24; the harness change (a real-backend option in
  `bench/router_compare.py`) is written first and tested on CPU; nothing has been measured. This is
  the Phase 2 gate of D-011: until it passes on real replicas, every router result rests on the
  mock backend's placeholder timing (D-007) and the router is described as a prototype validated on
  a simulated fleet.
- **Hypothesis:** when each replica's cache is smaller than the workload's shared prefixes but the
  fleet's total cache is not, prefix-aware routing partitions the prefixes across replicas, so the
  fleet's prefix-cache hit rate is higher than under round-robin or least-outstanding, and median
  time to first token is lower. (On the mock fleet the approximate policy took the hit rate from
  42% to 71% in the one configuration where the cap did not override the policy, D-007.)
- **Design:** 3 real engine replicas (`engine.server`, bf16) on the **one** RTX 5090, behind the
  router; **the replicas share the GPU and the CPU, a confound stated in every result**. Workload:
  32 shared prefixes of 1024 tokens (about 32,000 prefix tokens) with unequal popularity (skew 1),
  unique suffix median 64, output median 32, 6 req/s fleet-wide (a rate the single engine keeps up
  with, so queueing does not decide the result). Per-replica KV pool 0.5 GB (about 16,000 tokens,
  below the 32,000-token working set) and so about 48,000 tokens across the fleet (above it). Four
  policies (round-robin, least-outstanding, approximate prefix, precise prefix), load cap high
  enough not to override the policy (the mock runs found the cap, not the policy, decided at 16),
  four workload seeds, the four policies interleaved within each seed, a fresh fleet per run, the
  determinism self-test before the session and the machine monitor throughout.
- **Success criteria (fixed now):** (a) *gate:* every run has zero failed requests and every
  request returns its requested number of tokens; (b) *the claim:* the better prefix policy's
  fleet prefix-cache hit rate is at least 15 percentage points above round-robin's, with its lowest
  seed above round-robin's highest; (c) *latency:* its median time to first token is at least 20%
  below round-robin's, paired by seed. p99, throughput and the computed-token imbalance are
  reported whatever they show (the mock runs showed concentration as the cost).
- **Interpretation, fixed now:** (b) passes and (c) fails: the cache saves compute that the GPU was
  not short of at this load and prefix length, a result to state plainly. (b) fails: the mock's
  result does not transfer to real replicas and the router is described as such. If the precise
  policy does not beat the approximate one, the mock's finding that approximate does not lag
  precise is confirmed or refuted, whichever it is.
- **Amendment 1 (2026-11-25, before the harness change is built and before any result exists; the
  hypothesis, criteria and readings are unchanged).** Two settings the plan left open are fixed.
  (a) *Run length and fleet settings:* 600 requests per run (100 s of arrivals at 6 req/s), a maximum
  batch of 32 per replica, a load cap of 1,000 (so that it cannot override a policy), 32 prefix
  groups of 1,024 tokens with skew 1, suffix median 64 (maximum 256), output median 32 (maximum 128),
  `--vocab-size 100000`, seeds 0 to 3, per-request timeout 120 s, startup timeout 300 s (three
  replicas load the weights at once). (b) *Warm-up:* every fresh replica receives two requests
  directly (not through the router) of 8 tokens each with 4 output tokens, before the router gets any
  traffic, so that the first real requests of a run do not pay for CUDA start-up and kernel
  selection. A prompt shorter than a block leaves nothing in the prefix cache; its 8 tokens are
  counted in that replica's prompt-token total (48 tokens against about 650,000 in a run, 0.007%) and
  are not subtracted. The warm-up is recorded in the result file (`warmup_requests`) and is the same
  for every variant. The harness change is a `--backend llama` option in `bench/router_compare.py`
  (real `engine.server` replicas from `--model-dir`, the result labelled as real replicas sharing one
  GPU and one CPU, the mock timing section absent); the mock path and every recorded mock result are
  unchanged.
- **Build log (2026-11-25, CPU only; nothing measured).** `bench/router_compare.py` has `--backend
  llama --model-dir <weights> [--dtype] [--warmup-requests N]`: real `engine.server` replicas are
  started with the fleet's batch size, block size and cache size (and no mock flags), each fresh
  replica gets the warm-up requests directly (`warm_up_replicas`, an 8-token prompt, shorter than a
  block) before the fleet is handed over, the request model name is the weights directory's name, and
  the result is labelled `REAL ENGINE REPLICAS SHARING ONE GPU AND ONE CPU` with
  `shared_gpu_confound` and `warmup_requests` recorded, no mock timing section and no `calibrated`
  flag. The recorded command line and the fleet section keep only the weights directory's name (a
  path can carry an account name). The mock path and its 20 existing tests are unchanged. 14 new
  tests (the config checks, the real replica command, the warm-up on thread replicas and on real
  replica processes, the labelling and the path redaction); 12 deliberate breakages of the new code,
  all caught after one survivor (the warm-up was never exercised by the fleet launcher) led to a test
  on real replica processes. `deploy/gpu_d022.sh` is the session script (16 runs, about one hour, the
  self-test before and after); it has **not been run**.
- **Measured effect:** none yet.

### D-023 What paging buys: concurrency at a fixed memory budget (PLANNED, criteria fixed in advance)

- **Status:** planned 2026-11-24; no code needed beyond the existing sweep tools.
- **Why:** the engine's headline feature, a paged KV cache, has had no experiment of its own: every
  speed result bundles it with batching and the gather. The independent review asked what paging
  buys. Paging's claim is memory efficiency: a sequence holds only the blocks it has used, so more
  sequences fit in the same memory than when each reserves room for the longest reply.
- **Design:** the same engine, the same workload (the standard one, maximum prompt 2048 and
  output 512 tokens), the same fixed KV budget that binds (1 GB, about 32,000 tokens), two block
  sizes: 16 (paged as served) and 2560 (the largest total length, so every sequence reserves a
  slab sized for the longest possible request, the contiguous design's reservation). Prefix caching
  off in both so it does not confound. Offered rates below, at and above capacity, four seeds
  interleaved. Reported: the most sequences ever decoded together (from `/info`), preemptions,
  tokens actually stored against tokens reserved, and delivered throughput at an offered rate above
  capacity. **Confound, stated in advance:** the gather pads each step to the longest sequence's
  blocks, so the 2560-token block also makes every step slower; the memory result (concurrency, waste)
  is not affected by that, the throughput result is, and is reported as the combined effect of the
  reservation policy.
- **Success criteria (fixed now):** with the budget binding, the paged cache sustains at least
  3 times the concurrent sequences of the slab reservation (predicted from the length distribution
  before the run: about 40 to 60 against about 12), and delivers higher saturated throughput with
  every seed's ratio above 1.0. With an ample budget (8 GB) the two differ little in concurrency;
  that is the control.
- **Interpretation:** a concurrency gain below 2 times would mean the workload's lengths are close
  to the maximum and paging buys little here, which would be reported with the length statistics.
- **Measured effect:** none yet.

### D-024 Extension: a calibrated serving simulator, validated against the real engine (PLANNED, criteria fixed in advance)

- **Status:** planned 2026-11-24 (D-011's default extension; speculative decoding is the declined
  alternative, recorded here). Chosen because the mock backend's step times are placeholders
  (D-008) and the measurements now exist to calibrate them: the decode step is about 8 to 10 ms
  almost independent of batch (D-003), prefill is launch-bound, and the real engine's saturated
  behaviour has been measured.
- **Design:** (1) measure, on the 5090, the engine's step time as a function of batch size and of
  context length, and its prefill time as a function of prompt length (extending
  `bench/profile_decode.py`); (2) fit the mock's `TimingModel` to those measurements (a model
  stated before fitting: decode step = a + b x batch + c x padded width; prefill = d + e x tokens);
  (3) run the **real scheduler** on the calibrated mock under the workloads and rates of the real
  sweeps; (4) compare the simulator's predictions with the real engine's measurements **that were
  not used to fit it**.
- **Success criteria (fixed now):** held out: the standard workload at 4, 8 and 12 req/s and the
  shared-prefix workload of D-019. The simulator predicts, for each held-out cell, delivered
  throughput within 10% and median time to first token within 25% of the real engine's four-seed
  mean (or inside its range), and reproduces the ordering (cache on faster than off). It must also
  say where it is wrong: the saturated rate is predicted separately, and a miss there is reported
  as a limit of the model.
- **Interpretation:** if it fails at saturation but holds below, the simulator is valid for
  capacity planning below the engine's limit only, which is stated. If it fails below saturation,
  the timing model is missing a term, and the entry records which.
- **Measured effect:** none yet.

### D-025 Decode attention that reads the blocks in place (BUILT; correctness gate (a) FAILED in bf16; no speed claim)

- **Status:** planned 2026-11-24 (**updated the same day: built and tested; see the build log and
  the measured effect below**); at the time of writing nothing was built. Follows from D-020's prerequisite
  measurement: on the real length mix the decode step is GPU-bound, attention plus the gather are
  84% of GPU time, and the padded batch does 3.7 times the work it needs.
- **Hypothesis:** a decode-attention kernel (Triton, the stretch goal of D-003) that, for each
  sequence, walks that sequence's own block table and reads its keys and values in place with an
  online softmax, so there is no gathered copy and no padding to the longest sequence, makes the
  cost of attention proportional to the positions actually needed. The real-mix step should then
  fall from about 20 ms (18 ms of GPU time) toward 8 ms.
- **Design constraints:** an opt-in `--paged-attention-kernel` server flag (the gather path stays
  the default, so every recorded result stays reproducible); GPU only, with the gather path as the
  CPU fallback; the decode step only (one new token per sequence), prefill unchanged; grouped-query
  attention as the model uses it (32 query heads over 8 key-value heads, head size 64), bf16 and
  fp32, block size 16; it reads the pool tensors directly and the same block tables and lengths the
  gather path builds, after the new token's key and value are written, so no cache code changes.
  Padded block-table entries (they point at block 0) must never be read as data. If the kernel
  proves infeasible in the time box, the fallback is splitting a decode batch into a few
  length-sorted groups, which is not part of this plan.
- **Success criteria (fixed now):** (a) *correctness gates, all required:* (i) against a float64
  reference on random data with ragged lengths (including 1, 16, 17 and 32 tokens, scrambled block
  tables, padded entries pointing at block 0): the kernel's error is at most twice the gather
  path's error, in fp32 and in bf16; (ii) `bench.scheduler_eval` with the flag, fp32 on the
  frozen prompts 50 of 50 identical in all three configurations, the shared-prefix evaluation
  (cache hits) fp32 50 of 50, and in bf16 every divergence within one bf16 logit step (0.125);
  (iii) the CPU suite passes and the GPU kernel tests pass on the box; (iv) a server run with zero
  failed requests. (b) *Step time:* on the real-mix profile (four seeds, batch 60), baseline and
  flag interleaved in one session, the median wall time at least 40% lower on average and at least
  30% lower on every seed. (c) *End to end (the claim):* engine batch 64 at 32 req/s offered, four
  seeds, baseline and flag interleaved within each seed in one session, as the paired per-seed
  ratio of delivered throughput: mean at least 1.30 and every seed at least 1.15.
- **Expected before building:** if attention and gather become proportional to the positions
  needed, GPU time per step falls from about 18 ms to 7 to 9 ms. End to end the gain is limited by
  what is not attention: the server's unexplained remainder (about a fifth to a quarter of the step
  cost, D-021) and the one-at-a-time prefills (16 to 18% of the offline time), so 1.3 to 1.8 times
  is predicted; the 1.30 bar is inside that range and is not a foregone conclusion.
- **Interpretation, fixed now:** (b) passes and (c) fails: the remaining time is prefill and the
  server, and D-021's remainder and the prefills are next. (b) fails: the kernel is inefficient (for
  example one program per sequence and head leaves the GPU underfilled); record the profile and
  the kernel's achieved memory bandwidth against the card's, and say so. (a) fails: fix it or
  revert; nothing is claimed. Whatever the outcome, D-020 (graphs) is re-tested afterwards, since a
  shorter attention step raises the launch-overhead share.
- **Time box:** about two working days and three GPU sessions.
- **Build log (2026-11-24; the criteria above are unchanged).** *Step 1, written on the CPU-only
  laptop, nothing run on a GPU yet:*
  - `engine/paged_attention.py`: the `DecodeAttention` signature, a float64 reference
    (`decode_attention_reference`, loops over the batch, indexes only each sequence's own blocks,
    runs on a CPU) and `resolve_kernel`, which refuses to fall back quietly when the flag is on
    but there is no GPU or no Triton.
  - `engine/triton_paged_attention.py`: the kernel. One program per (sequence, key-value head);
    the 4 query heads that share a key-value head are handled together; it walks the sequence's
    block table one block at a time with an online softmax. Float32 multiply-and-sum, not
    `tl.dot` (which may use TF32 on float32 inputs and would put the fp32 gate at risk; decode
    attention is memory-bound, so the dot's tile shape buys nothing). The loop stops at the last
    block the sequence really has, and the slots past the length in that block are masked on
    load, so a padded table entry (block 0) and stale slots are never read. First version, no
    split over the sequence length: if the step-time criterion (b) fails, an underfilled GPU
    (512 programs at batch 64) is the first suspect, as the interpretation above already says.
  - Plumbing, all opt-in and default off: `PagedBatchCache(caches, attention=fn)` writes the new
    key and value and calls `fn` on the pool (`attend_in_place`); the model calls it when the
    cache says `reads_in_place`; `Scheduler(decode_attention=fn)`; server flag
    `--paged-attention-kernel` (llama backend and a GPU only; `/info` reports it);
    `bench.scheduler_eval --paged-attention-kernel`; `bench.profile_decode --mix-attention
    {gather,triton,both}` (both = interleaved within each seed, the form criterion (b) needs).
    The gather path is untouched and stays the default.
  - Tests (CPU, run here): the reference agrees with the gather path in float64 (block sizes 4
    and 16, lengths 1, 16, 17, 32 included), cannot be affected by NaN in slots no sequence
    owns, and is right when padded entries point at a block another sequence owns; the in-place
    cache path gives the same logits as the gather path and never calls the gather; scheduler
    tokens are identical to the default with and without forced preemption, with prefix-cache
    hits (counted), and the function really is called once per layer per decode step; the flag's
    error messages. Seven deliberate breakages of the code were each caught except one, an
    equivalent mutant (reading one table entry too many is cut off by the later slice to the
    length). GPU tests, to be run by hand on the machine: `tests/test_paged_attention_gpu.py`
    (gate (a)(i): error at most twice the gather path's in fp32 and bf16 over five shapes and
    five seeds, NaN-poison, owned block 0, strided queries, rejected inputs).
  - Not yet known at that point: whether the kernel compiles, whether it meets the 2x error gate
    (its `exp` is the fast Triton one), and anything about speed.
- **GPU session 1 (2026-11-24, same Capsule RTX 5090 machine as every GPU result in this
  project; torch 2.15.0+cu132, Triton 3.9.0, nobody else on the machine; the determinism
  self-test passed first; machine monitor on; code = commit `6b3aeba`; `deploy/gpu_d025_kernel.sh`;
  `results/d025-kernel-gate.log`, `results/selftest-before-d025-kernel-gate.json`,
  `results/machine-monitor-d025-kernel-gate.jsonl`).** The kernel compiled at the first try.
  Gate (a)(i), error against the float64 reference, maximum over five random draws per shape,
  five shapes (boundaries 1, 16, 17, 32 tokens; a ragged batch of 10 up to 1,049 tokens; long
  sequences to 2,185 tokens; a single sequence; a batch of 60): **fp32** the kernel's error is
  0.39 to 0.57 times the gather path's (for example 2.4e-7 against 9.6e-7 at batch 60), and
  **bf16** it is 0.98 to 1.00 times (the same, since the output's rounding to bf16 dominates);
  all 10 shape and dtype cells are within the 2x limit. The NaN-poison test (every slot no
  sequence owns set to NaN, block 0 included) and the owned-block-0 test passed, and the input
  checks passed. **One of the 15 GPU tests failed, and it was a bug in the test, not in the
  kernel:** it built a "strided query" with a transpose of a size-1 dimension, which is still a
  packed tensor, and asserted that it was not. The log of that run is kept as it was (write-once);
  the test was fixed (a slice of a wider tensor, a genuinely strided query) and is re-run in
  session 2. The gate on the scheduler (a)(ii) is not run yet, and nothing is known about speed.
- **GPU session 2 (2026-11-24, same machine, self-test passed first, monitor on, nobody else on the
  GPU, other users' CPU at most 0.01 cores; code = commit `df84597`; `deploy/gpu_d025_eval.sh`;
  results `results/d025-kernel-gate-2.log`, `results/d025-eval-session.log` and
  `results/scheduler-eval-rtx5090-{fp32,bf16}-{frozen,prefix}-d025kernel.json`; the same 50 frozen
  prompts and the same shared-prefix settings as the recorded gather-path runs).**
  - **(a)(iii), the GPU kernel tests: 15 of 15 pass** (the test fixed after session 1).
  - **(a)(ii), fp32, the criterion is met.** Frozen prompts: 50 of 50 identical to Hugging Face in
    all three configurations (served, no prefix cache, preempting with 35 forced preemptions).
    Shared-prefix prompts: 50 of 50 in all three, with the cache hit (43,008 prompt tokens served
    from cached blocks) and the cache on against off identical 50 of 50.
  - **(a)(ii), bf16, the criterion as written is NOT met, by one divergence.** The criterion says
    every divergence must be within one bf16 logit step (0.125) in Hugging Face's own logits.
    Of 66 bf16 divergences (frozen: 21, 17, 21 in the three configurations; shared-prefix: 7, 9,
    9), 65 are at most 0.125 and **one is 0.1875**: shared-prefix prompt 10, config
    "no-prefix-cache", first divergence at generated token 3, where Hugging Face's own top-1 beat
    its top-2 by exactly 0.1875 and the scheduler (with the kernel) chose the second. Three
    facts for reading it, none of which changes the verdict: (1) the same prompt set on the
    gather path had a largest gap of 0.125; (2) at that logit size bf16 resolves 0.0625, so 0.1875
    is three resolution steps, a near tie; (3) with the kernel more prompts diverge in bf16 than
    on the gather path in the frozen run (identical: 29, 33 and 29 of 50 for no-cache,
    preempting and served, against 35, 32 and 35) and fewer in the shared-prefix run (43, 41 and
    41 against 41, 39 and 39), so the kernel's rounding differs from the gather path's without
    being clearly worse, but this is one run each and the run-to-run spread of divergences was
    not measured for the kernel. By the rule
    fixed above, "(a) fails: fix it or revert; nothing is claimed", so **no speed claim can be
    made yet**; the criterion has not been changed, because results exist.
  - Not yet run: (a)(iv) a server run with zero failed requests, and (b) and (c), the speed.
- **Kernel change after the session 2 result (2026-11-24, decided with the owner, written before
  the change is made or rerun). The success criteria are NOT changed; this is a code change under
  the rule "(a) fails: fix it or revert".** Hypothesis, untested: PyTorch's attention kernels
  (the flash and memory-efficient kinds Hugging Face and the gather path use) keep the running
  softmax sum in fp32 but round the softmax weights to the value dtype (bf16) before multiplying
  them with V; the kernel kept the weights in fp32, so it rounds differently from the reference
  and the gather path and the near-tie at 0.1875 went the other way. Change: round the weights to
  the pool's dtype before the weighted sum over V (a no-op in fp32, so the fp32 results should not
  change at all; the sum itself stays fp32, as in an mma with fp32 accumulation), and nothing
  else. Prediction, written now: fp32 stays 50 of 50 in every configuration and bit-identical
  tokens to the session 2 fp32 runs; in bf16 all divergences are within 0.125 (the gate), and the
  kernel's error against float64 stays within 2x the gather path's. If the bf16 gate still fails
  after this one change, the kernel is reverted to the session 2 version, the gate is recorded as
  failed, and no speed is claimed on it; no second tuning round. Because the bf16 outcome is
  decided by a handful of near-ties, a pass will be read with the run-to-run spread in mind (the
  same session also repeats the bf16 runs once, to see whether divergences are reproducible).
- **GPU session 3, result of that change (2026-11-24, same machine, self-test first, monitor quiet:
  other users' CPU at most 0.01 cores, no foreign GPU process; code = commit `e9f91e7`;
  `deploy/gpu_d025_eval_v2.sh`; `results/d025-kernel-gate-3.log`,
  `results/d025-eval-v2-session.log`, `results/scheduler-eval-rtx5090-*-d025kernelv2*.json`).**
  - Kernel tests 15 of 15. fp32 unchanged: 50 of 50 identical in all three configurations on
    both prompt sets, and the generated tokens are bit-identical to session 2's (outputs hashes
    equal), as predicted for a change that is a no-op in fp32.
  - **bf16: the gate still fails.** The same one divergence remains, shared-prefix prompt 10 at
    generated token 3, gap 0.1875 (Hugging Face's own top-1 minus top-2 is exactly 0.1875), now
    in two configurations (served and preempting) instead of one (no-prefix-cache); the
    no-prefix-cache configuration is now within 0.125. All other divergences, 36 and 33 of 50
    identical on the frozen prompts and 40, 38, 38 on the shared-prefix prompts, are at most
    0.125. The repeat of every bf16 run gave bit-identical outputs (same hashes), so the result is
    reproducible, not noise. The gather path, on the same prompt set (same hash), gets prompt 10
    right in all three configurations.
  - **Reading.** Rounding the weights moved the bf16 identical counts toward the gather path's
    (frozen 36, 36, 33 against 35, 35, 32) but did not remove this near-tie flip, so the
    hypothesis that this rounding explains it is **not supported**; what the data does show is
    that prompt 10's token 3 is a near-tie (0.1875) that the kernel resolves the other way
    depending on small numerical differences, while the gather path resolves it like Hugging
    Face. Why is not known.
  - **Following the rule written before the change:** the kernel is reverted to the session 2
    version (the rounding version stays in git as `e9f91e7`), criterion (a)(ii) for bf16 is
    **recorded as failed**, and **no speed is claimed**; there is no second tuning round. Speed
    (b) and (c) and (a)(iv) were never run. The kernel stays in the repository, opt-in and
    default off, as an unclaimed experiment with the fp32 correctness record above.
  - What the owner could decide next (not done, no plan written): (1) stop here and carry D-025
    as a partial negative result; (2) write a new, dated, pre-registered plan (a D-026) that
    says up front, as a post-hoc choice, what bf16 agreement is required (for example a count
    of divergences and a gap limit in terms of the logit resolution) and then runs it afresh,
    possibly with an investigation of why prompt 10 flips; (3) try the fallback named in the
    design constraints (length-sorted groups of the decode batch, which keeps PyTorch's own
    attention) as a separate pre-registered experiment.
- **Diagnostic speed measurement, planned 2026-11-24 with the owner, written before it is run.
  This is NOT the D-025 measurement (b) and (c) and produces NO claim: gate (a) failed, and the
  rule stands. Its purpose is to decide whether the kernel is worth the effort of a D-026 that
  would settle the bf16 question.** Kernel = the session 2 version (commit `94f1fe3`), the same
  machine, self-test before each pair, machine monitor throughout. Design (the same as (b) and
  (c) so the numbers mean something, with the alternation added): (1) the real-mix step profile,
  four seeds, batch 60, gather and kernel interleaved within each seed, as `bench.profile_decode
  --mix-seeds 0,1,2,3 --mix-batch 60 --mix-attention both`; (2) the engine at batch 64 and 32
  req/s offered (above its capacity), 60 s per run, four seeds, kv cache 8 GB, gather and
  kernel runs paired within each seed, in alternating order (gather first on seeds 0 and 2,
  kernel first on seeds 1 and 3, so that no variant always runs second). Predictions, written
  now: the median real-mix step is about 40 to 60% shorter with the kernel (about 8 to 12 ms
  against about 20); delivered throughput at saturation rises by 1.3 to 1.8 times (D-025's own
  expectation); zero failed requests. Reading, fixed now: if the step is less than 20% shorter,
  the kernel is inefficient (an underfilled GPU, one program per sequence and head) and not
  worth a D-026 in this form; if the step is shorter by 40% or more but throughput rises by
  under 1.15 times, the rest of the server (prefill, scheduling) dominates and the next work is
  there; if the mean paired ratio is at least 1.30 and every seed at least 1.15, the kernel would
  have met (c) on the numbers, which makes a D-026 for the bf16 question worth writing, still
  without any claim from this run. Whatever happens, the figures are reported as diagnostic and
  labelled so.
- **Result of the diagnostic (2026-11-24, same Capsule RTX 5090 machine; commit `00be5dc`, kernel =
  the session 2 version; self-test passed before the profile and before each seed; machine monitor
  on and `results/machine-audit-d025-speed.md`: all 8 saturation runs clean, other users' CPU at
  most 0.01 cores, no foreign GPU process; `deploy/gpu_d025_speed.sh`,
  `results/profile-mix-d025-rtx5090.json`, `results/d025-sat-{gather,kernel}-rtx5090-seed{0..3}/`).
  DIAGNOSTIC ONLY, NOT A CLAIM (gate (a) failed in bf16).**
  - *Real-mix decode step, batch 60, median wall ms per step, gather then kernel:* seed 0 20.67 to
    9.15, seed 1 25.41 to 10.10, seed 2 19.63 to 9.17, seed 3 14.60 to 9.03; **55.7, 60.3, 53.3
    and 38.2% shorter, mean 51.8%.** The gather path's step times reproduce the earlier profile
    (20.80, 25.40, 19.65, 14.61). With the kernel the gather and copy share of GPU time falls from
    32 to 39% to 4 to 5%, and the GPU is idle 20 to 37% of the step (it was 7 to 12%), so the step
    is no longer GPU-bound and launch overhead now matters: D-020 (CUDA graphs) is worth
    re-testing.
  - *Engine at saturation, batch 64, 32 req/s offered, delivered req/s, gather then kernel:* seed 0
    13.38 to 21.51, seed 1 15.17 to 21.56, seed 2 13.05 to 21.95, seed 3 14.30 to 21.35; **paired
    ratios 1.607, 1.421, 1.682 and 1.493, mean 1.551, lowest 1.421** (tokens per second give the
    same ratios). Inter-token latency p50 fell from 25 to 28.5 ms to 15.4 to 15.9 ms. The kernel
    runs completed all 1,920 requests every time; the gather runs completed 1,750, 1,913, 1,767
    and 1,838 (the rest did not finish: the load generator logged a `ConnectError` for 170, 7, 153 and 82 of
    them on seeds 0 to 3, found by the second review; the cause is in the bullet below). The gather runs' throughput
    (13.1 to 15.2) matches the earlier engine saturation figures (14.2, range 13.2 to 16.0), so
    this session was consistent with the earlier ones.
  - *Against the predictions and reading fixed beforehand:* the step is 38 to 60% shorter
    (predicted about 40 to 60%), throughput rises 1.42 to 1.68 times (predicted 1.3 to 1.8),
    zero failed requests with the kernel. The third reading applies: **mean paired ratio at least
    1.30 and every seed at least 1.15, so the kernel would have met (c) on the numbers, and a
    D-026 for the bf16 question is worth writing.** It is still not a claim: the correctness gate
    failed in bf16, the order of runs alternated but each seed was run once per variant, the
    sweep's own contention flag marked the seed 3 gather run (one 19% GPU reading in five before
    the run; the audit finds it clean) and the figures come from one GPU, one model and one
    workload shape. For scale, vLLM's saturated figure from an earlier session (59.6 req/s, not
    measured in this session, so only a rough comparison) is about 2.8 times this engine with the
    kernel, against 4.2 times without it.
- **Measured effect:** none claimed. The kernel is correct in fp32 (scheduler 50 of 50 identical to
  Hugging Face on both prompt sets, three configurations each, preemptions and cache hits
  included; error against float64 at most 0.57 times the gather path's) but **fails the fixed bf16
  gate by one divergence (0.1875 against 0.125)**, also after the one allowed fix; so by the
  pre-stated rule nothing is claimed and speed was not measured. See the build log above.
  **Update, same day:** the diagnostic speed run (1.55 times at saturation) and D-026 (the kernel
  is as accurate as the gather path in bf16 against fp32, by a post-hoc standard) allow the speed
  figures to be quoted with both facts stated: the literal D-025 bf16 gate was missed by one
  near-tie, and D-026's standard was chosen after the fact. The literal D-025 outcome is not
  changed.

### D-026 Is the kernel's bf16 accuracy as good as the gather path's? (DONE: all four criteria met; the criteria are POST-HOC)

- **Status:** planned 2026-11-24, built and run the same day (result at the end of this entry; the plan below is as it was written, with one wording clarification before any result existed). Follows from D-025: the kernel
  is correct in fp32 and 1.55 times faster at saturation in a diagnostic run, but it missed
  D-025's fixed bf16 gate by one near-tie (0.1875 against 0.125), and the single rounding fix
  allowed there did not remove it. **These criteria are written after seeing the D-025 results;
  they are a post-hoc choice and are labelled so. They do not change D-025's recorded outcome
  (its literal bf16 gate stays failed).**
- **Why D-025's gate was the wrong instrument:** it counts where the engine's bf16 text first
  differs from Hugging Face's own bf16 text, with Hugging Face's bf16 logits as the yardstick. Both
  are bf16 computations with their own rounding noise, so a flip at a near-tie says that two noisy
  computations disagreed, not which one is closer to the right answer. The better instrument
  measures each bf16 path against an fp32 reference (the engine's own fp32 path, which is 50 of
  50 identical to Hugging Face on every prompt set, so it is the truth here), position by
  position, on identical inputs.
- **Hypothesis:** the kernel is not less accurate than the gather path in bf16, measured against
  fp32. (The attention-level test already says so: its error is equal to the gather path's in
  bf16.) If the near-tie flips in D-025 were a property of the kernel's rounding being worse, the
  model-level error against fp32 would show it.
- **Design.** A new tool, `bench.bf16_logit_error`, runs four variants in lockstep on the same
  prompts and the same forced tokens (the fp32 gather path's own greedy tokens, so every variant
  sees the same context at every step): *truth* (fp32, gather path), *fp32-kernel* (fp32, Triton
  kernel), *bf16-gather* and *bf16-kernel* (the bf16 model, gather path and Triton kernel).
  Every prompt is prefilled, then 63 batched decode steps (the steps where the kernel is used)
  are run; at every position and for each non-truth variant it records the maximum absolute
  logit error against truth, whether its argmax differs from truth's ("a flip") and truth's
  top-1 minus top-2 margin. Prompts: the 50 frozen prompts of the recorded greedy evaluation plus
  the shared-prefix prompts of D-025 (8 groups, 1024-token prefix, 64-token suffix) for seeds 0, 1
  and 2: 200 prompts, about 12,600 positions per variant. One GPU session, the machine monitor
  on, the determinism self-test first. The tool is written with CPU tests first (a tiny model, the
  float64 reference as the in-place function, a deliberately broken attention must be detected).
- **Success criteria (all required, fixed now), kernel against gather on the same positions:**
  (i) bf16 mean of the per-position maximum absolute logit error: kernel at most 1.10 times
  the gather path's; (ii) its 99th percentile: kernel at most 1.25 times the gather path's;
  (iii) flips whose truth margin is at least 0.125 (not near-ties): kernel count at most 1.25
  times the gather path's plus 2; (iv) fp32 sanity: the fp32-kernel variant has 0 flips against truth
  and a mean per-position maximum logit error below 1e-4 (the size of fp32 noise on this model,
  D-019). (Wording clarified 2026-11-24, before any result existed; the numbers are as first
  written.)
- **Prediction, written now:** (i) ratio about 1.0 (0.9 to 1.1), (ii) about 1.0, (iii) the counts
  are equal within a few, (iv) holds. I expect the near-tie of D-025 (prompt 10, token 3 of the
  shared-prefix set) to show up as a flip of the kernel and not of the gather path in the
  tie bin (margin under 0.125 against fp32), if fp32 sides with Hugging Face's bf16.
- **Interpretation, fixed now:** all four hold: the kernel is as accurate as the gather path in
  bf16 against fp32, by this post-hoc standard; D-025's literal gate remains recorded as failed;
  the speed figures of the D-025 diagnostic may then be quoted **together with both facts** (the
  D-025 gate was missed by one near-tie; the D-026 standard is met, and was chosen after the
  fact). Any of (i) to (iii) fails: the kernel is measurably less accurate in bf16 than the
  gather path, nothing about speed is claimed, and the finding (which positions, which bin) is
  recorded. (iv) fails: a bug; stop.
- **Time box:** this session.
- **Measured effect (2026-11-24, same Capsule RTX 5090 machine; commit `f9ba939`; self-test first;
  monitor on, other users' CPU at most 0.005 cores, no foreign GPU process; the tool's 9 CPU
  tests pass and every deliberate breakage of it is caught; `deploy/gpu_d026.sh`;
  `results/bf16-logit-error-rtx5090-{frozen,prefix-s0,prefix-s1,prefix-s2}.json` and
  `results/bf16-logit-error-report-rtx5090.json`).** 200 prompts, 63 decode steps, **12,600
  positions per variant**, bf16 against the fp32 gather path:

  | | bf16 gather path | bf16 kernel | kernel / gather |
  | --- | ---: | ---: | ---: |
  | mean of the per-position maximum logit error | 0.1495 | 0.1497 | **1.001** (limit 1.10) |
  | 99th percentile of that error | 0.3959 | 0.3956 | **0.999** (limit 1.25) |
  | flips against fp32, all | 85 | 86 | |
  | flips against fp32 with truth margin at least 0.125 | 9 | 4 | **4 against a limit of 13.25** |

  **(i), (ii), (iii) hold, and (iv) holds:** the fp32 kernel has 0 flips against truth and a mean
  error of 1.7e-5 (limit 1e-4). The per-set figures agree (flips, gather and kernel: frozen 39 and
  30; shared-prefix seeds 0, 1, 2: 9 and 9, 23 and 28, 14 and 19). **By the interpretation fixed
  above: the kernel is as accurate as the gather path in bf16 against fp32, by this post-hoc
  standard; D-025's literal gate stays recorded as failed; the D-025 speed figures may be quoted
  with both facts stated.**
  - *Prediction check.* The ratios were predicted at about 1.0 and are 1.001 and 0.999; (iii)
    was predicted equal within a few and the kernel has fewer. The prediction that the D-025
    near-tie (shared-prefix prompt 10, token 3) would appear as a kernel flip against fp32 was
    **wrong**: neither the kernel nor the gather path flips there against fp32 in this lockstep
    (all 50 sequences decoded as one batch). The D-025 flip arose in the scheduler's own batch
    compositions (it moved between configurations and between sessions), so it looks like a
    batch-dependent near-tie in a comparison between two bf16 computations; that is a reading
    of this result, not something shown directly.
  - *Scale of bf16 noise, for context:* against fp32, the bf16 paths' own maximum logit error is
    about 0.15 on average and 0.40 at the 99th percentile, three times the 0.125 limit D-025
    fixed, for the gather path and the kernel alike. A limit of one logit step on a comparison of
    two bf16 computations was therefore tight; the gather path itself has 9 flips of margin 0.125
    or more here, against 4 for the kernel.
  - *Limits:* one GPU, one model, 200 prompts of two kinds; teacher-forced on fp32's own tokens,
    a single batch composition (the whole set decoded together); fp32 as the truth is the
    engine's own path (validated 50 of 50 against Hugging Face, D-019, D-025), not an independent
    float64 model; the criteria were chosen after the fact and the kernel was not changed to
    meet them.

### D-027 Is the CUDA-graph path's bf16 accuracy as good as the gather path's? (RUN and RERUN 2026-12-01: all four criteria met; the criteria are POST-HOC; graph replay now on record)

- **Status:** planned 2026-11-24, built and run the same day (result at the end of this entry; the plan is as written). Follows from
  D-020: with the kernel, CUDA graphs add 1.40 times at saturation in a diagnostic run, but the
  graph path's bf16 outputs are not hash-identical to the eager kernel path's (criterion (a)(ii)
  of D-020 amendment 2, recorded as failed), because padding the batch to a bucket changes the
  matrix shape the GEMMs see. **As in D-026, these criteria are written after seeing the D-020
  results, are a post-hoc choice, are labelled so, and do not change D-020's recorded outcome.**
- **Question and hypothesis:** the same one as D-026, for the graph path: against an fp32
  reference, is its bf16 logit error the gather path's? The D-020 evidence says the differences
  are batch-shape effects at the rounding level (an eager control shows the same 1.8e-7 in fp32
  between a batch of 1 and a batch of 2), so the hypothesis is that the graph path is exactly as
  accurate as the eager kernel and the gather path.
- **Design.** `bench.bf16_logit_error` gets a `--graphs` option that adds two variants to the
  four of D-026: *fp32-graphs* (fp32, Triton kernel, replayed through a `CudaGraphDecoder`) and
  *bf16-graphs* (the same for the bf16 model). The decoders are built for a maximum batch of 64,
  so the 50 sequences of a prompt set run in the 56-row bucket with 6 padding rows, which is the
  padded case that matters. Everything else is as in D-026: the same four prompt sets (the 50
  frozen prompts and the shared-prefix prompts, seeds 0, 1 and 2; 200 prompts, 63 decode steps,
  12,600 positions per variant), the fp32 gather path's own greedy tokens fed to every variant,
  self-test first, monitor on. CPU tests first (capture off, float64 reference in place of the
  kernel), then one GPU session.
- **Success criteria (all required, fixed now), the graph variants against the gather path, as in
  D-026:** (i) bf16 mean per-position maximum logit error at most 1.10 times the gather path's;
  (ii) its 99th percentile at most 1.25 times the gather path's; (iii) flips against fp32 whose
  truth margin is at least 0.125: at most 1.25 times the gather path's count plus 2; (iv) the
  fp32 graph variant has 0 flips against truth and a mean error below 1e-4. In the same run the
  eager kernel variants of D-026 are measured again, so the three bf16 paths are compared on the
  same positions.
- **Prediction, written now:** (i) and (ii) about 1.0 (0.95 to 1.05), (iii) the graph path's count
  within a few of both others, (iv) holds, and the graph path is within 0.5% of the eager kernel
  on (i).
- **Interpretation, fixed now:** all four hold: the graph path is as accurate as the gather path
  in bf16 against fp32 by this post-hoc standard; D-020's strict gate stays recorded as failed;
  the graphs' speed figures (D-020 diagnostic) may be quoted **together with both facts** (the
  strict gate failed; D-027's standard was chosen after the fact). Any of (i) to (iii) fails:
  the graph path is measurably less accurate in bf16, nothing about graph speed is claimed, and
  the finding is recorded. (iv) fails: a bug; stop.
- **Time box:** this session.
- **Measured effect (2026-11-24, same Capsule RTX 5090 machine; commit `a467bbb`; self-test first;
  monitor on; the tool's 14 CPU tests pass and every deliberate breakage is caught;
  `deploy/gpu_d027.sh`; `results/bf16-logit-error-graphs-rtx5090-{frozen,prefix-s0,prefix-s1,prefix-s2}.json`,
  `results/bf16-logit-error-report-graphs-rtx5090.json`).** 200 prompts, 12,600 positions per
  variant, the graph variants run in the 56-row bucket (50 sequences, 6 padding rows):

  | | bf16 gather | bf16 eager kernel | bf16 graphs |
  | --- | ---: | ---: | ---: |
  | mean of the per-position maximum logit error | 0.1495 | 0.1497 | 0.1497 |
  | 99th percentile | 0.3959 | 0.3956 | 0.3956 |
  | flips against fp32, all / not near-ties | 85 / 9 | 86 / 4 | 86 / 4 |

  **(i) to (iv) all hold for the graph variants:** error ratio to the gather path 1.0012 (limit
  1.10) and 0.9994 (limit 1.25), clear flips 4 against a limit of 13.25, and the fp32 graph
  variant has 0 flips and a mean error of 0. Prediction check: (i) and (ii) were predicted at 0.95
  to 1.05 and are 1.001 and 0.999; (iv) held; the graph path was predicted to be within 0.5% of
  the eager kernel on (i) and **is exactly equal to it: the per-position errors of the graph
  variants and the eager kernel variants are identical at all 12,600 positions, in bf16 and in
  fp32** (not one position differs).
  - **By the interpretation fixed above:** the graph path is as accurate as the gather path in bf16
    against fp32, by this post-hoc standard; D-020's strict gate stays recorded as failed; the
    graph speed figures of the D-020 diagnostic may be quoted with both facts stated.
  - **Open caveat, stated plainly:** exact equality with the eager kernel is what the earlier GPU
    test (7 of 8 padded steps bit-equal) makes plausible, but this result file does not record
    that the graphs were really replayed with padding rows (the tool did not log the decoder's
    statistics; the CPU tests check that it does use the decoder). The tool now records them
    (`graph_statistics` in the result file, with a test), and a rerun to put the counts on record
    was **started but not run**: the machine session was ended early at the owner's request, and
    the launch failed on an expired login. Until that rerun exists, read the equality with the
    eager kernel as unconfirmed for the question "were the graphs really replayed here".
  - *Limits:* as D-026 (one GPU, one model, 200 prompts, teacher-forced, one batch composition,
    fp32 gather path as the reference, post-hoc criteria), and the graph path in this run always
    sees one batch shape (50 rows in a bucket of 56), unlike a server whose batch changes every
    step.
- **Rerun, 2026-12-01 (the caveat above is closed).** `deploy/gpu_d027.sh` with `TAG=d027-2
  PREFIX=graphs2-rtx5090`, commit d26bcad, same machine, self-test and monitor as always. **The graphs
  were really replayed with padding rows:** in each of the four result files (frozen prompts and the
  three shared-prefix seeds), for both the bf16 and the fp32 graph variants, `graph_statistics` records 63
  replays, all in the 56-row bucket, 378 padded rows (63 x 6), 0 eager fallbacks. **The numbers
  reproduce the first run's:** bf16 mean per-position maximum logit error 0.1495 (gather) and 0.1497
  (kernel and graphs), ratio 1.0012 (limit 1.10), 99th-percentile ratio 0.9994 (limit 1.25), clear flips
  9 (gather) and 4 (kernel and graphs), the fp32 graph variant 0 flips and mean error 2e-05; all four
  criteria hold. The graph variants again equal the eager kernel variants position for position. Files:
  `results/bf16-logit-error-graphs2-rtx5090-*.json`, `results/bf16-logit-error-report-graphs2-rtx5090.json`,
  `results/d027-2.log`. D-020's strict gate stays recorded as failed; the criteria stay post-hoc.

### D-028 Where does the saturated engine thread's time go now, with the kernel and graphs? (PLANNED, predictions fixed in advance)

- **Status:** planned 2026-11-24; **nothing is built or measured yet** (the GPU machine is off
  limits for now, so only the accounting code, its tests and the report tool are written first;
  the measurement waits for the machine). Follows from D-025 and D-020: with the Triton kernel and
  CUDA graphs the engine saturates at about 29 req/s (diagnostics, not claims), against 14 req/s
  for the gather path, and vLLM's figure from an earlier session is 59.6 req/s.
- **Why this question, from numbers already in the repository (an estimate that combines runs
  of different sessions, so it is a pointer, not a measurement):** at 29 req/s and about 142
  generated tokens per request (3,078 tokens/s at 21.6 req/s in the D-025 kernel runs) the engine
  produces about 4,100 tokens/s; with the mean decode batch of about 58 that D-021 measured for
  the gather path (not measured with graphs), that is about 71 decode steps a second, about 14 ms
  per cycle, while the isolated real-mix decode step with graphs is 7.8 ms (D-020 diagnostic). So
  **about 40 to 45% of the engine thread's time is not the decode step.** D-021's offline run put
  admission (the one-at-a-time prefills) at 16 to 18% of the scheduler's time with the gather path
  and left 19 to 31% of the server's cost unexplained; routing and the inbox are 2 to 5% (D-021).
- **Hypothesis:** the non-decode time is mostly admission. Each admitted prompt is its own forward
  pass; for a prompt of a few hundred tokens that pass is launch-bound, about as expensive as a
  decode step (about 950 kernels, 7 to 9 ms), and about 0.4 prompts are admitted per decode step
  at saturation (29 req/s over 71 steps/s), which is about 3 to 4 ms of the 14 ms cycle. If so,
  prefill is now the largest single piece after decode, and the lever is to prefill several waiting
  prompts in one forward pass (and later to capture prefill too), not to touch decode again.
- **What is added (accounting only; behaviour unchanged, so a throughput check against the D-020
  graph runs shows it costs nothing):** `Scheduler` times its three phases (making room for the
  decode, the batched decode, admission with its prefills) and counts admitted prompts and
  prefilled tokens, reported in `stats()`, hence in `/info`, which the load generator already
  records at the start and end of every run; and `bench.phase_report`, which turns a sweep
  directory's start and end records into the table below.
- **Measurement (when the machine is available):** `bench.sweep --system engine` with
  `--server-arg=--paged-attention-kernel --server-arg=--cuda-graphs`, batch 64, 32 req/s offered,
  60 s, kv cache 8 GB, seeds 0 to 3, self-test before each seed, monitor and audit as always; no
  comparison arm is needed (the reference throughput is the D-020 graph arm, mean 28.98 req/s).
- **Predictions, written now:** (1) admission is 20 to 35% of the engine thread's `step` time;
  (2) the batched decode is 50 to 70%; (3) making room and the Python between phases is under 5%;
  (4) routing plus inbox stay under 5% of the thread's time; (5) the mean cost of one admitted
  prompt (admission seconds per prefill) is 5 to 12 ms; (6) throughput with the accounting on is
  within 3% of the D-020 graph arm (28.98 req/s) on the same seeds.
- **Interpretation, fixed now:** admission at least 20% of `step`: the next experiment is
  batched prefill (several waiting prompts in one forward pass, padded with a mask, their keys
  and values written to each sequence's blocks), pre-registered as D-029 with its own criteria
  before any code, and prefill under graphs after it. Admission under 10%: prefill is not the
  lever; the remainder is the server (routing, inbox, interpreter-lock contention with the HTTP
  event loop; D-021's candidates: a shorter switch interval, one push per step, the scheduler in
  its own process), each a separate experiment with criteria first. Admission 10 to 20%: both
  are modest; rank them by size and write the plan for the larger. Decode above 70% with
  admission under 20%: the 14 ms estimate was wrong (the mean batch or the token count differs
  with graphs) and the cycle is mostly decode; record it and go back to the profile. (6) fails:
  the accounting is not free and the figures are read with that in mind.
- **Build log (2026-11-24, CPU only; the GPU machine was off limits, so nothing is measured).**
  `Scheduler.phase_seconds` times the three phases of `step()` (making room, the batched decode,
  admission with its prefills), and `prefills` and `prefill_tokens` count admitted prompts (a
  preempted request that is admitted again counts again, since it is a forward pass) and the
  prompt tokens actually computed (cached prefix blocks excluded); all five are in `stats()`,
  so in `/info` and in the start and end records of every run. `bench/phase_report.py` turns
  those records of a sweep directory into the table of the plan and prints the predicted ranges
  beside the measured means. `deploy/gpu_d028.sh` is the session script (four seeds with the
  kernel and graphs, then the report); it has **not been run**. Tests: 9 in
  `tests/test_phase_report.py` (the counters on a tiny model with and without the prefix cache and
  with forced preemption, a fake clock that gives each phase its own interval, the arithmetic of
  the report on synthetic snapshots, the prediction ranges, the command line); eight deliberate
  breakages of the accounting and the report are all caught; the CPU suite is 441 passed.
- **Amendment 1 to the plan (2026-11-24, from the second review, before any D-028 result
  exists; predictions and readings above are unchanged).** The D-020 graph arm delivered 28.98 of
  32 req/s offered, only about 10% below the arrivals, so at 32 req/s the engine may not be far
  enough into saturation for the phase split to be the saturated one (the reviewer counted 115 to
  233 requests still in the system at 55 s). The measurement therefore runs **two offered rates
  per seed, 32 and 48 req/s** (48 is about 1.5 times the graph arm's capacity), batch 64, four
  seeds. Prediction (6) (accounting costs nothing: within 3% of 28.98 req/s) is checked on the
  32 req/s runs; predictions (1) to (5) are read on the **48 req/s** runs and also reported at 32.
  If the shares differ by more than 5 points between the two rates, the 48 req/s figures are the
  ones used for the decision rule, and the difference is itself reported.
- **Measured 2026-12-01 (machine clock 2026-12-02, 01:15 to 01:30 UTC), commit d26bcad, one RTX 5090.**
  Four seeds, two offered rates each (32 and 48 req/s, amendment 1), batch 64, kernel and CUDA graphs,
  8 GB cache, 60 s of arrivals, determinism self-test before every seed (all passed), machine monitor
  on, **audit clean for all 8 runs** (other users' CPU 0.07 to 0.10 cores on average, no foreign GPU
  process, no throttling; `results/machine-audit-d028.md`), every request of every run completed
  (1,920 of 1,920 at 32 req/s, 2,880 of 2,880 at 48). The open-file limit was raised to 65,536 for the
  session and the manifests record 65,536 for both the server and the generator. Files:
  `results/d028-sat-rtx5090-seed{0..3}/`, `results/phase-report-rtx5090-r32.md` and `-r48.md`,
  `results/d028.log`.
  - *Result, shares of the scheduler-step time, mean of four seeds (range over seeds), at the 48 req/s
    offered that the amendment names for the decision (32 req/s in brackets):* **decode 59.8% (61%),
    admission 39.7% (38.7%)**, making room and other 0.2%, **7.0% of the thread's time in routing and the
    inbox (7.0%)**, thread idle 0.3% (0.4%). Each admitted prompt costs **12.5 ms (12.6)** for a mean of
    about 326 prompt tokens, there are 0.43 admitted prompts per decode step (0.41), and a decode step
    costs 8.1 ms (8.1) of thread time. Delivered throughput at 48 req/s offered was 29.5 req/s (29.2,
    29.4, 29.2, 30.0) and at 32 req/s 28.6 req/s (28.2, 29.8, 27.8, 28.8).
  - *Predictions, as written, each held or missed:* (1) admission 20 to 35%: **MISSED** (39.7% at 48
    req/s, 38.7% at 32; higher than predicted). (2) decode 50 to 70%: held (59.8%). (3) making room and
    the Python between phases under 5%: held (0.2%). (4) routing plus inbox under 5% of the thread's
    time: **MISSED** (7.0%, every seed 6.7 to 7.3%). (5) 5 to 12 ms per admitted prompt: **MISSED, by
    a little** (12.5 ms). (6) throughput with the accounting on within 3% of the D-020 graph arm's
    28.98 req/s on the same seeds: held (28.64 req/s, 1.2% below). The two rates' shares differ by 1
    point, under the 5 points that would have made the choice of rate matter.
  - *Decision, by the interpretation fixed above:* admission is at least 20% of the step (about 40%),
    so **the next experiment is batched prefill, pre-registered as D-029 with its own criteria before
    any code, and prefill under CUDA graphs after it.** An upper bound for scale, from the shares alone:
    if admission cost nothing the thread would spend 60% of its present time per request, so at most
    about 1.7 times the present throughput; any real gain is smaller. Routing and the inbox, at 7%, are
    larger than predicted and are the next candidate after prefill, not before it.
  - *Caveats, stated plainly.* (a) **Two of the four 48 req/s runs are flagged generator-saturated**
    (send lag p99 53 ms in seed 0 and 66 ms in seed 2, against the 50 ms limit; seeds 1 and 3 were at 28
    and 37 ms): the single-process load generator was late at that rate, so the client-side latencies
    of those runs are understated and their arrivals are not exactly Poisson. The shares come from the
    server's own counters and agree within a point with the 32 req/s runs, in which the generator was
    never late (send lag p99 7 to 10 ms); the decision does not rest on the flagged runs. (b) With the
    open-file limit raised, the peak number of requests in flight at 48 req/s was 1,160 to 1,282, above
    1,024, and no request failed: consistent with D-021's explanation of the gather arm's ceiling (it
    would have been reached at the default limit), though not a test of it. (c) One GPU, one model, one
    synthetic workload with a mean prompt of about 326 tokens; the 12.5 ms per prompt is for that
    mix. (d) The phase times are wall-clock times in the engine thread; a phase that waits for the GPU
    includes the wait.
- **Measured effect:** see the run above (admission about 40% of the step: D-029 is triggered).

### D-033 A sensitive bf16 accuracy test on real text, against an independent reference (RUN 2026-12-01: all 11 criteria met)

- **Status:** planned 2026-11-24; the tool was built on 2026-11-25 (see the build log); **not run on the real model.** Follows from the second review
  (S2-7), which said that D-026 and D-027's metric has low power and uses the engine's own fp32 path
  as the truth.
- **What was wrong with the earlier instrument.** D-026 and D-027 compare the mean of the maximum
  absolute logit error. That number is dominated by the rounding of bf16 logits (they are spaced 0.0625
  to 0.125 apart at the sizes seen) and is the largest difference over 128,000 vocabulary entries, so a
  small systematic difference in attention would be invisible in it. The reference, the engine's own
  fp32 path, is validated against Hugging Face (50 of 50 prompts) but is not independent. And the text
  was random tokens or greedy continuations, not natural text.
- **Question.** On real text, how far is each bf16 decode path from fp32, measured by what matters for
  a language model (the whole next-token distribution and the likelihood of the real next token), with
  Hugging Face as the independent truth and Hugging Face's own bf16 run as the yardstick for "ordinary
  bf16 noise"?
- **Design.** A new tool, `bench.kl_perplexity`. Text: the project's own documents and source files
  (English prose and code, about 100 KB, fixed list, hashed), tokenised with the model's tokenizer,
  cut into 200 windows of 256 tokens at fixed seeded offsets. Each window is split into a 128-token
  prompt and 127 following tokens that are **teacher-forced with the real text** one decode step at
  a time, so every decode path (gather, Triton kernel, CUDA graphs) is exercised on real contexts;
  the prompts are prefilled normally. Seven variants: *HF fp32* (Hugging Face, full forward pass, TF32
  off: the truth), *HF bf16* (Hugging Face, full forward pass: the yardstick), *engine fp32 gather*,
  *engine bf16 gather*, *engine bf16 kernel*, *engine bf16 graphs* and *engine fp32 kernel*. Per decode
  position and variant: the KL divergence from the truth's next-token distribution, KL(truth || variant),
  in float32 over the whole vocabulary; the negative log-likelihood of the real next token (so
  perplexity per variant); and top-1 agreement with the truth. About 25,000 decode positions per
  variant. 95% confidence intervals by bootstrap over windows (the unit of independence). One GPU
  session, self-test first, monitor on; CPU tests first (a tiny model, the float64 reference in place of
  the kernel, deliberately broken variants must be detected).
- **Success criteria (all required, fixed now).** Gather means the engine's bf16 gather path.
  (i) Mean KL of the kernel variant and of the graph variant is at most 1.10 times the gather path's.
  (ii) Their perplexity differs from the gather path's by at most 0.2% (relative). (iii) The mean KL
  of each engine bf16 variant (gather, kernel, graphs) is at most 2 times Hugging Face bf16's: the
  engine is no noisier than an ordinary bf16 implementation. (iv) Sanity: engine fp32 gather and
  engine fp32 kernel have mean KL below 1e-6 from HF fp32 and perplexity within 0.01% of it. A criterion
  counts as met only if its point estimate is inside the limit **and** the upper end of its 95%
  bootstrap interval is inside 1.5 times the limit's margin (for the ratios: the upper end of the
  interval is at most 1.25); otherwise it is reported as inconclusive, not as met.
- **Prediction, written now:** (i) ratios 0.95 to 1.05; (ii) differences under 0.05%; (iii) the engine
  variants' mean KL within 0.8 to 1.5 times HF bf16's; (iv) holds. I expect the kernel to be slightly
  closer to fp32 than the gather path (its attention accumulates in fp32), but not by enough to matter.
- **Interpretation, fixed now:** all four met (not merely inconclusive): the earlier finding is
  confirmed on an independent reference and a metric sensitive to the whole distribution, and the
  accuracy claim can be stated as "indistinguishable from the original path on real text by KL and
  perplexity", together with the facts about the failed strict gates (D-025, D-020). Inconclusive:
  say so; widen the sample once (400 windows) before concluding, with the same limits. A criterion
  failed: the kernel or the graph path is measurably less accurate in bf16 than the gather path (or than
  Hugging Face) on real text; record which, and the speed figures carry that. (iv) failed: a bug; stop.
- **Limits stated now:** one model, one GPU, text from this repository (not a standard benchmark such as
  WikiText), 128 teacher-forced steps per window (the contexts are short compared with the 1,000-token
  contexts of the speed runs), a single batch composition per path.
- **Amendment 1 (2026-11-25, before any code or result exists; the criteria's limits, predictions and
  readings are unchanged).** Two points of the plan are made precise. (a) *Text volume.* 200 windows of
  256 tokens need 51,000 tokens, about 200 KB of English and code; "about 100 KB" could not give 200
  windows that do not overlap, and overlapping windows would make the bootstrap over windows too
  optimistic. The text is therefore about 270 KB from this fixed list, concatenated in this order with
  line endings normalised to LF: `docs/decisions.md`, `docs/STATUS.md`, `README.md`,
  `deploy/README.md`, `engine/scheduler.py`, `engine/model.py`, `router/app.py` (prose, tables and
  code); the tool records the hash of the normalised text. The token stream is cut into aligned slices
  of 255 tokens, 200 slices are sampled without replacement with a fixed seed (so no two windows
  overlap), and each window is the beginning-of-text token followed by its slice, 256 tokens. The first
  128 are the prompt; the 127 decode steps feed tokens 128 to 254 and predict tokens 129 to 255 (25,400
  positions per variant). The prediction of token 128 comes from the prompt's prefill and is not a
  decode-path position. (b) *Met, inconclusive, failed.* Each criterion has a limit L (the plan's number)
  and a confirmation bound B on the upper end of its 95% bootstrap interval (2,000 resamples of windows,
  fixed seed): (i) ratio of mean KL to the gather path's, L 1.10, B 1.25; (ii) absolute relative
  difference of perplexity from the gather path's, L 0.002, B 0.003; (iii) ratio of mean KL to Hugging
  Face bf16's, L 2.0, B 2.5; (iv) mean KL from Hugging Face fp32, L 1e-6, B 2e-6, and absolute relative
  perplexity difference, L 1e-4, B 2e-4. **Met:** the point estimate is at most L and the interval's
  upper end at most B. **Inconclusive:** the point estimate is at most L but the upper end exceeds B.
  **Failed:** the point estimate exceeds L. The inconclusive reading is the plan's: widen to 400
  windows once, with the same limits.
- **Amendment 2 (2026-11-25, before any result exists).** Measured with the real tokenizer, the 7
  files of amendment 1 are 275 KB and 73,476 tokens: 288 windows are available, enough for the 200 of
  the plan but **not for the 400-window widening** the interpretation allows (400 windows need 102,000
  tokens). So that the fallback exists, the widening run uses an extended text set, the 7 files
  plus `docs/independent-review-2026-11-24.md`, `docs/second-review-2026-11-24.md`,
  `docs/gpu-runbook.md`, `bench/loadgen.py`, `bench/sweep.py`, `bench/runner.py` and
  `bench/scheduler_eval.py` (390 KB, 103,229 tokens, 404 windows), selected with `--text-set
  extended`; its text hash is recorded like the other's. Nothing else changes: the same limits, bounds,
  seed and rules.
- **Build log (2026-11-25, CPU only).** `bench/kl_perplexity.py` is built: the fixed text and its
  hash, non-overlapping windows, Hugging Face fp32 (truth) and bf16 (yardstick) through
  `logits_to_keep` (confirmed present in the installed transformers 5.23), the engine variants reused
  from `bench/bf16_logit_error.py` (fp32 gather, fp32 kernel, bf16 gather, bf16 kernel, bf16 graphs,
  fp32 graphs, with 7 rows of padding in the graph bucket), teacher-forced decode steps on the real
  text, per-position KL, NLL and top-1, and the bootstrap evaluation with the three-state verdicts of
  amendment 1. 25 tests (a tiny model, the float64 reference in place of the kernel and a stand-in
  for Hugging Face; a deliberately broken attention is detected end to end); 13 deliberate
  breakages of the tool (KL direction, shifted targets, shifted reference positions, the model's own
  token fed instead of the text, overlapping windows, state left between chunks, the verdict
  rules, the wrong yardstick for (iii), skipped sanity check, and others), all caught after two
  survivors led to a simplification and a stronger test. **Not run on the real model:** this laptop
  has 15.7 GB of memory, short of the roughly 15 GB the four model copies need; the session script
  `deploy/gpu_d033.sh` is written and waits for the machine.
- **Run 2026-12-01 (machine clock 2026-12-02, 01:14 to 01:16 UTC), commit d26bcad, one RTX 5090; all
  11 criteria met (0 inconclusive, 0 failed).** The text is the 7 files of amendment 1, 82,176 tokens
  (SHA-256 `d098e922e816193a60f556e75176014cea5ac68f47c52583d9984d6febfda40f`), 200 windows of 256
  tokens, 127 teacher-forced decode steps each, 25,400 positions per variant, 2,000 bootstrap resamples
  of windows, seed 0; Hugging Face fp32 with TF32 off is the truth; the whole run took 57 s;
  determinism self-test passed first, machine monitor on. Files: `results/kl-perplexity-rtx5090.json`
  (with the per-window values), `results/d033.log`, `results/machine-monitor-d033.jsonl`.
  - *Measured (mean KL from Hugging Face fp32 in nats, perplexity, top-1 agreement):* Hugging Face bf16
    4.87e-4, 39.4962, 0.9757; engine bf16 gather 4.93e-4, 39.4969, 0.9744; engine bf16 kernel and engine
    bf16 graphs both 4.94e-4, 39.5116, 0.9743; the three engine fp32 paths 3.8e-10 to 8.4e-10, 39.4761,
    1.0000 (Hugging Face fp32 39.4761). *Criteria, each with its 95% interval:* (i) KL of the kernel
    and of the graph path over the gather path's **1.0017** (0.992 to 1.012; limit 1.10, bound 1.25).
    (ii) perplexity of the kernel and of the graph path against the gather path's **+0.037%** (-0.015% to
    +0.088%; limit 0.2%, bound 0.3%). (iii) KL of each engine bf16 variant over Hugging Face bf16's:
    gather **1.013** (1.0015 to 1.0245), kernel and graphs **1.015** (1.004 to 1.026); limit 2.0, bound
    2.5. (iv) engine fp32 gather and fp32 kernel: KL 3.8e-10 and 8.4e-10 (limit 1e-6), perplexity
    within 3e-8 relative (limit 1e-4).
  - *Predictions, as written:* (i) ratios 0.95 to 1.05: held (1.0017). (ii) differences under 0.05%:
    held (0.037%). (iii) 0.8 to 1.5 times Hugging Face bf16's KL: held (1.013 to 1.015). (iv) held. The
    side remark that the kernel would be **slightly closer to fp32 than the gather path was wrong in
    direction**: the kernel's KL and perplexity are very slightly higher than the gather path's (ratio
    1.0017, perplexity +0.037%), within the intervals, so not a measurable difference either way.
  - *Interpretation, fixed above:* all four criteria met, not merely inconclusive, so the accuracy
    claim may be stated as **indistinguishable from the original path on real text by KL and
    perplexity**, with D-025's and D-020's failed strict gates stated beside it. Two further facts:
    the engine's bf16 paths are about 1.3 to 1.5% *above* Hugging Face's own bf16 in KL, an interval
    that excludes 1 (the engine is not better than an ordinary bf16 implementation, only no worse by
    any amount that matters); and the **graph path's per-position results equal the eager kernel's**
    (identical KL and perplexity to every digit printed), with 1,016 replays in the 32-row bucket and 7
    padding rows each, no eager fallbacks (`graph_statistics`), which agrees with D-027's rerun.
  - *Limits, as stated in the plan and unchanged:* one model, one GPU, text from this repository (not
    a standard benchmark), contexts of 128 to 255 tokens (short next to the 1,000-token contexts of the
    speed runs), a single batch composition per path. The widening to 400 windows (`WIDE=1`) was not
    needed: no criterion was inconclusive.
- **Time box:** about half a day of work and one short GPU session (it can share the D-028 session).
- **Measured effect:** the kernel and the CUDA-graph path are not measurably less accurate in bf16 than
  the gather path on real text (KL ratio 1.0017, perplexity +0.037%); see the run above.

### D-030 The matched, same-session comparison with vLLM (PLANNED, criteria and predictions fixed before any code or run)

- **Status:** planned 2026-11-25; **nothing built or run.** Follows from the second review (S2-1, S2-2,
  S2-4, S2-5). It runs after D-028, and after D-029 if D-028 triggers it, so that it measures the final
  engine (the commit id is recorded in every result).
- **What is wrong with the figures we have.** The gap to vLLM is quoted from three different sessions
  and two different settings: vLLM with 32 sequences (59.6 req/s) against the engine with 64; at 64
  sequences vLLM delivered at least 82.6 req/s, but that run was flagged load-generator-saturated and
  has one seed (D-019). The 2.1 times over "the gather path" is against the engine's first, deliberately
  simple path, which pads every sequence to the longest in the batch. The load generator is one Python
  process and it is itself the limit near 60 to 80 req/s, so the fastest system may be measured at the
  generator's capacity and not its own. The gather arm hit a 997-request in-flight ceiling (D-021; an
  open-file limit is the probable cause, not confirmed), which can bite every system at an offered rate
  well above capacity.
- **Question.** In one session, on one machine, with one workload and one load generator that is not
  the bottleneck, how do the final engine and vLLM compare in capacity (requests and tokens per second
  at saturation) and in latency at a load both sustain, and how much of the difference is accounted
  for by vLLM's CUDA graphs and by the engine's own first gather path?
- **Arms (all bf16, the same model and workload, the sweep tool's standard workload, prompt median
  256, output median 128, `ignore_eos`, 60 s of arrivals, seeds 0 to 3):**
  E, the engine with the Triton kernel and CUDA graphs, batch 64, 8 GB cache (plus whatever D-029
  adds); G, the engine's gather path, batch 64 (the denominator of the old "2.1 times", now in the
  same session); V64, vLLM 0.34.0 with defaults and 64 sequences; V32, the same with 32 sequences;
  VE, vLLM with 64 sequences and `--enforce-eager` (the graphs-off control). vLLM's other defaults stay
  (chunked prefill and prefix caching on, `--max-model-len 4096`, memory fraction 0.85); the table of
  what is and is not matched (vLLM has chunked prefill, fused kernels and its own scheduler; the
  engine has none of these) is part of the result, so the comparison is "this engine against vLLM as it
  ships", not "the same features".
- **A length-bucketed gather arm (S2-2) is optional and the rule is fixed now:** it is built only if it
  takes at most one day (decode sequences grouped into at most three length buckets, one gather
  forward pass each, fp32 outputs identical to the unbucketed path, tests first). If it is not built,
  the README and STATUS say "2.1 times the engine's first gather path, which pads every sequence to
  the longest in the batch" wherever the 2.1 appears, and the missing arm is listed as a limit.
- **The load generator (S2-5).** `bench.loadgen` gains `--shards K`: K processes, shard `i` sends the
  requests whose index modulo K is `i`, each at the request's original absolute arrival time against
  a start time given by the parent, so the arrival process and the workload are exactly the ones of the
  single process; the results are merged into one file. Each process records its event-loop lag
  (a 10 ms timer, its lateness), alongside the existing send lag. The summary gains the **steady-state
  window** (completed requests per second by completion time between 15 s and 50 s, the window of
  D-021) and the in-flight peak. Default K is 8 or half the machine's cores, whichever is smaller.
  **Step 0 of the session, before any arm:** the sharded generator against the engine's mock backend
  (no GPU work) at 192 req/s for 30 s must show event-loop lag p99 at most 25 ms and send lag p99
  at most 50 ms in every shard; if not, K is raised once; if it still fails, the vLLM arms are reported
  as lower bounds and no ratio to vLLM is quoted.
- **Open-file limit (D-021).** The session raises the soft limit (`ulimit -n`) to the hard limit or
  65,536, whichever is smaller, **before** starting any server or generator, and records the soft and
  hard limits seen by the server and by the generator (the sweep manifest gets the field). A run whose
  in-flight peak exceeds 80% of the smaller limit is flagged ceiling-limited and excluded from
  the ratios.
- **Offered rate: at least 1.5 times each system's own capacity (S2-4).** Stage 1, one probe per arm
  with seed 0, offered at E 64, G 32, V64 192, V32 128, VE 96 req/s; if a probe's delivered rate is
  more than offered divided by 1.5, that probe was not saturating and is repeated once at twice the rate.
  Stage 2, the arms' offered rate is 1.5 times the probe's delivered rate, rounded up to a multiple of 4
  (the probe's seed-0 figure is not reused as a result). The rates are written in the result and are
  not changed afterwards.
- **Latency at a common load (part 2).** E, G and V64 at 8 req/s offered (all three keep up), seeds 0
  to 3: time to first token and inter-token latency, p50 and p99.
- **Order and hygiene.** Interleaved by seed (within a seed the arms run in a rotating order), a fresh
  server per run, the self-test before every seed, the machine monitor and audit throughout, a clean
  audit required. Session A: step 0, the probes, E, G and V64 (the headline); session B: V32, VE and
  part 2. If only one session is possible, session A alone is the result and the others are listed
  as not done. About 2.5 hours of machine time in total.
- **Valid run (all required, fixed now):** the generator's event-loop lag p99 at most 25 ms and send lag
  p99 at most 50 ms in every shard; not ceiling-limited; offered at least 1.4 times the run's delivered
  rate (the 1.5 target with a little room); the machine audit clean. An invalid run stays in the
  table, flagged, and is not used. An arm with fewer than three valid seeds is reported as unresolved.
- **Primary metric:** delivered requests per second in the steady-state window, paired by seed;
  reported beside it: the whole-run figure, tokens per second, ok over sent, the spread across
  seeds. The ratio vLLM64 over E is the headline, as the mean of the four per-seed ratios with the
  minimum and maximum.
- **Predictions, written now (I expect to be wrong somewhere):** (1) vLLM64 delivers 85 to 100 req/s in
  the window, V32 58 to 66, VE 40 to 60; (2) E delivers 28 to 33 (D-020 diagnostic, steady 30.4)
  without D-029, up to 38 with it; (3) G delivers 14 to 17; (4) so **the ratio V64 over E is 2.5 to
  3.5 without D-029 (2 to 3 with it) and E over G is 1.8 to 2.3**; (5) at 8 req/s the engine's inter-token
  latency p50 is 9 to 11 ms against vLLM's 2 to 4 ms and its time to first token p50 is within 3 times
  of vLLM's; (6) the sharded generator removes the saturation flag from every vLLM run.
- **How the ratio is stated, fixed now:** V64 over E at most 1.25 (every seed): "within 25% of vLLM";
  above 1.25 and at most 2.0: "within a factor of two"; above 2.0: "more than twice behind", and the
  README says so with the measured figure. No sentence may say "comparable", "close" or "matches"
  vLLM for any ratio above 1.25. The project's claim in that case is the rest: the engine's own
  progress (E over G), a gap that is measured, explained and bounded, and the engine's design.
- **Interpretation, fixed now:** a ratio above 2.5 after D-029 means the remaining gap is the per-step
  cost (vLLM's fused kernels, FlashAttention-style attention, a leaner Python loop and, for prefill,
  chunking), not paging or scheduling; the next experiment is D-031 (is the kernel the lever?) and
  D-028's decode share, and then **the speed work stops** (the cut line of the roadmap) and the gap
  is reported with its decomposition. A ratio of 2.0 to 2.5: one more lever may be worth a plan; ask
  the owner. A ratio below 2.0 changes the story and the README. If VE is within 20% of E, the gap is
  mostly vLLM's graphs, which the engine now has as well. If E over G is below 1.6, the "2.1 times" is
  withdrawn and replaced by the new figure.
- **Limits stated now:** one model, one GPU, one synthetic workload shape without shared prefixes (the
  prefix workload is D-005's and D-022's), random token ids as prompts, vLLM at defaults (not tuned for
  this workload; its own tuning guide may find more), a generator that shares the machine's cores
  with the server.
- **Build (after the plan, each with tests and deliberate breakages):** the sharded generator and its
  merge, the lag probe, the steady-window and in-flight metrics; the fd-limit field in the sweep
  manifest; `bench/matched_report.py` (validity rules, windows, paired ratios, the predictions beside
  the measurements); `deploy/gpu_d030_a.sh` and `gpu_d030_b.sh`; the optional bucketed gather.
- **Build log (2026-11-25, CPU only; nothing measured; the optional bucketed gather is not built).**
  Built and tested: `bench/sharded.py` and `--shards K` / `--shard-lead` in `bench.loadgen` (K spawned
  processes; each builds the whole seeded workload, keeps the ids whose remainder modulo K is its own
  and sends them at their own arrival times from one shared wall-clock start; the parent checks every
  request came back exactly once); in every summary: `steady_window` (15 to 50 s, by completion time),
  `peak_inflight` (timed-out requests count, refused connections do not; unlike `bench.inflight`),
  `event_loop_lag_s` per process and its worst p99, `shards`, `shard_stats`, and the generator's open-file
  limit in `request_params`; **the `generator_saturated` flag now also turns on when an event loop's lag p99
  exceeds 25 ms (new results only)**; `bench/fdlimits.py` and, in every sweep-manifest entry,
  `server_fd_limits` (read from `/proc` for the server's pid) and `generator_fd_limits`;
  `bench/null_server.py` (a server that answers at once; several workers share a port on Linux);
  `bench/matched_report.py` with `generator` (step 0), `rates` (probe to offered rate) and `report`
  (validity rules, steady-window capacity, paired ratios, the wording rule, latency cell, the six
  predictions each marked held, missed or not evaluable, the machine audit applied through
  `bench.machine_audit`); `deploy/gpu_d030_lib.sh`, `gpu_d030_a.sh` (step 0, probes and main runs of E, G
  and V64) and `gpu_d030_b.sh` (V32, VE and the latency cell). 76 new tests (CPU suite 619 passed); 37
  deliberate breakages of the new code, all caught after one survivor (a repeated probe that happened to
  sort first) led to a test with both orders. Also run on **Linux, in Docker, against the null server**
  (8 cores): at 192 req/s for 30 s the sharded generator passes step 0 with 2, 4 and 8 processes.
- **Interpretations made while building (the plan's numbers are unchanged; recorded so that they are not
  a surprise later).** (a) The wording rule for vLLM 64 over the engine is applied to the **worst seed**
  (the plan says "the ratio"); the mean is printed beside it. (b) "Delivered" in the offered-at-least-1.4-
  times rule is the larger of the whole-run and steady-window rates, the stricter test. (c) A repeated
  probe is the one offered at the higher rate. (d) The `rates` command is run with the audit waived (the
  probe only sets the rate); the final report requires the audit, and says loudly if it was waived. (e)
  A run with no recorded open-file limit for the server or the generator is invalid, not assumed fine.
- **Finding while building: step 0 as written is a weak test.** Against the null server on the 8-core
  container a **single** process also held 192 req/s (event-loop lag p99 15 ms, send lag p99 21 ms, both
  under the limits), so passing step 0 does not show that sharding was needed, only that the generator is
  not the limit at that load on that machine. The earlier flag (vLLM at 96 req/s in D-019) came from a
  real server on a machine whose cores the server shared; its cause was not examined. The per-run rules
  (lag in every counted run, in every process) are what protect each result; step 0 remains a
  precondition, not a proof. Not changed (no result exists yet, so it could be, but nothing calls for it).
- **Measured effect:** none yet.

### D-031 Is the decode-attention kernel the lever? Its efficiency in isolation and against other implementations (PLANNED, criteria and predictions fixed before any code or run)

- **Status:** planned 2026-11-25; **nothing built or run.** Follows from the second review (S2-12): the
  kernel (D-025) has end-to-end evidence only (the real-mix step 52% shorter, throughput 1.4 to 1.55
  times), no isolated figure of how well it uses the GPU, no comparison with another implementation,
  and it is a simple form (one program per sequence and key-value head, two warps, a serial walk
  along the blocks, plain multiply-and-sum instead of `tl.dot`). Optional: only if time remains after
  D-030 (the cut line of the roadmap).
- **Question.** (a) What fraction of the card's memory bandwidth does the kernel reach at the shapes the
  engine runs, and how much of a decode step is it now? (b) How does it compare with the gather path it
  replaced, with PyTorch's attention on contiguous keys and values, and with a production paged
  decode kernel? (c) Do the two simple levers, the warp count and splitting a long sequence across
  programs (split-KV, as in Flash-Decoding), change the time?
- **Design.** A new tool, `bench.kernel_microbench`, one GPU session of about 30 minutes, self-test
  and monitor as always. Shapes of Llama-3.2-1B: 32 query heads, 8 key-value heads (group 4), head
  size 64, block 16, bf16 pool; 16 layers. Cases: uniform contexts of 128, 512, 1,024, 2,048 and 4,096
  tokens at batch 1, 8, 32 and 64; and the **real mix**, the contexts of the D-021 mix seeds at batch
  60 (the lengths the saturated server really runs). Timing: CUDA graph replay of 50 launches (no
  launch overhead), CUDA events, the L2 cache flushed between repetitions with a 256 MB write (the
  RTX 5090's L2 is 96 MB), 20 warm-up and 200 timed repetitions, median and the 10th and 90th
  percentiles; the warm-L2 figure is also reported. Bytes: the minimum a decode step must read, the
  sum over sequences of context times 2 (keys and values) times 8 heads times 64 times 2 bytes;
  achieved GB/s is that over the time. Two rooflines: the card's specified bandwidth (1,792 GB/s) and the
  **measured** device-to-device copy bandwidth in the same session, which is the reachable one, and
  the fraction of each is reported.
- **Implementations compared (same inputs, same seeds):** the engine's current kernel; the gather path
  (gather into padded tensors, then PyTorch attention) which is what it replaced; PyTorch
  `scaled_dot_product_attention` on contiguous padded keys and values (an upper bound that skips the
  gather); the engine's kernel with 1, 2 (current), 4 and 8 warps; **a split-KV variant** (the blocks of
  a sequence divided over P programs, 1, 2, 4 or 8 of them, and a second small kernel that combines
  the partial softmax results), which is new code; and, if they install within 15 minutes each, the
  paged decode of **FlashAttention** (the copy bundled with the vLLM environment, whose
  `flash_attn_with_kvcache` takes a block table) and **FlashInfer**'s. Whatever does not install is
  listed as not available with the reason; it is not substituted.
- **Correctness gate for every variant (before it is timed):** against the float64 reference
  `decode_attention_reference` of `engine/paged_attention.py`, maximum absolute error in fp32 at most 1e-5 and, in bf16, at most 2
  times the engine kernel's own error on the same inputs. A variant that fails is reported as failed
  and not timed; the split-KV variant also has CPU tests (its partial results combined in float64 equal
  the unsplit result) and deliberate breakages before it ever runs on the GPU.
- **Predictions, written now:** (1) at batch 64 on the real mix the current kernel reaches 15 to 40%
  of the measured copy bandwidth (512 programs of a serial loop on 170 multiprocessors; fp32 multiply-
  and-sum), and less than 5% at batch 1 (8 programs); (2) in isolation it is at least 3 times faster than
  the gather path at batch 64 on the real mix; (3) split-KV is at least 2 times faster than the current
  kernel at batch 8 or less with contexts of 1,024 or more, and within 10% of it at batch 64; (4) the
  best warp count is within 15% of 2 at batch 64; (5) the FlashAttention paged decode, if available,
  is 1.5 to 4 times faster than the current kernel at batch 64; (6) at batch 64 on the real mix the kernel
  takes 0.7 to 2 ms a step (16 layers), 10 to 25% of the 7.8 ms graph step of D-020.
- **Interpretation and decision rules, fixed now.** The lever test: let `t` be the best variant's time
  for one layer on the real mix at batch 60 and `s` the engine's decode step with graphs on the same
  mix (D-020's 7.8 ms, remeasured in the session). If `16 t / s` for the current kernel is at most
  0.15, even an infinitely fast kernel gives at most 1.18 times on decode, so attention is **not** the
  lever and the result is reported as that; the step's remaining time is GEMMs, the rest of the
  layers and the loop. If it is above 0.15 and the best variant is at least 1.15 times faster than the current
  one at batch 64 on the real mix (every variant that passed its gate), the variant is a candidate:
  adopting it needs its own plan and the gates of D-025 and D-020 again (fp32 identity with Hugging
  Face, then the KL tool of D-033 for bf16), not a quiet switch. Predictions (1) to (6) are each
  recorded as held or missed. If the kernel reaches more than 60% of the measured bandwidth already,
  the result says the kernel is close to what the card allows at these shapes.
- **Limits stated now:** one card, one model's shapes, a microbenchmark (not the end-to-end speed), the
  copy bandwidth as the practical roofline (it is not a proof of what attention could reach), the
  production kernels' versions as installed that day (recorded), and no claim about other GPUs.
- **Amendment 1 (2026-11-25, before any D-031 code or result exists; nothing below is a new
  measurement, and the original predictions above stay on record).** When the tool was about to be
  built I read the existing profile of the real-mix decode step (`results/profile-mix-d020-rtx5090.json`,
  D-020 prerequisite, kernel without graphs, batch 60, mean context 448): the kernel
  `_decode_kernel` takes **4.07 ms per step (16 launches, 254 microseconds each), 58% of the GPU's busy
  time of 6.95 ms**. That contradicts prediction (6) (0.7 to 2 ms, 10 to 25% of the step) and makes the
  lever test's likely answer "attention is a lever". It also implies a bandwidth: about 55 MB must be
  read per layer (60 sequences x 448 tokens x 2 x 8 x 64 x 2 bytes), so 55 MB over 254 microseconds is
  **about 215 GB/s, 12% of the specified 1,792 GB/s**, below prediction (1)'s 15 to 40%. An occupancy
  count explains it: 60 x 8 = 480 programs of two warps on 170 multiprocessors is about three programs,
  six warps, per multiprocessor, far too few to hide memory latency in a serial walk along the blocks, so
  prediction (3) (split-KV within 10% at batch 64) is also unlikely. The revised predictions, written
  before any D-031 measurement: **(1') the current kernel on the real mix at batch 60 takes 200 to 320
  microseconds a layer and reaches 8 to 20% of the measured copy bandwidth; (3') the best split-KV
  variant (2, 4 or 8 splits) is at least 1.3 times faster than the current kernel on the real mix at
  batch 60 (and at least 2 times at batch 8 or less with contexts of 1,024 or more, unchanged); (6')
  `16 t / s` for the current kernel is 0.45 to 0.60 (the profile's 4.07 ms of a 7.8 ms graph step is
  0.52), so an infinitely fast kernel could give up to about 2 times on decode.** Predictions (2), (4)
  and (5) are unchanged. The lever test and the adoption rule of the interpretation stand as written. A
  consequence for the order of work: if (6') holds, the kernel is the largest single piece of the
  decode step and D-031 becomes the next speed experiment, not an optional extra after D-030.
- **Build log (2026-11-25, CPU only; nothing measured).** Built and tested: `bench/kernel_microbench.py`
  (cases: uniform contexts and the real mix; minimum bytes; CUDA-graph timing with a 256 MB L2 flush for
  the cold figure and a 50-launch graph for the warm one; the measured copy roofline; the registry of
  implementations with a correctness gate that fails any variant whose fp32 error exceeds 1e-5 or whose
  bf16 error exceeds twice the baseline's, or that raises; the lever test; the amended predictions each
  held or missed; the report; a merge of the vLLM environment's results; write-once output);
  `engine/triton_split_attention.py` (the split-KV kernels, **never compiled or run**) with the rule
  `split_blocks` and a float64 CPU reference of the whole algorithm in `engine/paged_attention.py`
  (equal to the unsplit reference for 1 to 16 splits, including more splits than blocks, one-block
  sequences, a dominant score in a late split, and slots no sequence owns); a `num_warps` option on the
  existing kernel (default unchanged); `tests/test_split_attention_gpu.py` (the GPU gate, skipped here);
  `deploy/gpu_d031.sh` (GPU tests, the real-mix step with graphs, the microbenchmark, FlashAttention in
  the vLLM environment, FlashInfer in a throwaway directory within 15 minutes, the merged report). 103
  new CPU tests (suite 722 passed); 31 deliberate breakages, all caught (one survivor, the step profile
  taking eager entries, led to a stronger test; three mutation patterns had to be re-aimed). **The
  FlashAttention and FlashInfer adapters were written from memory of their APIs without running them;
  they are expected to need fixing on the machine, and a failure is reported, not hidden.**
- **Order of work, changed by amendment 1:** D-031 now runs **before** D-030, because a better kernel
  would change what D-030 measures. Adopting a variant needs its own plan and the gates of D-025 and
  D-020 again.
- **Run 2026-12-01 (machine clock 2026-12-02, 01:32 to 01:37 UTC), commit d26bcad, one RTX 5090; the
  whole session script ran in 5 minutes with every step exit 0.** Determinism self-test before and after
  (both passed), machine monitor on. The GPU tests of both kernels passed first: **56 of 56 in 17.5 s**,
  including the split-KV kernel, which **had never been compiled before this run**, for 1, 2, 4 and 8
  splits, fp32 and bf16, five shapes (one-block sequences, ragged, long, a batch of 60) and a test that
  poisons the unused slots with NaN. Then `bench.kernel_microbench`: copy roofline **1,523 GB/s
  measured** (specified 1,792), 12 implementations passed the correctness gate (fp32 error 3.0e-7 to
  4.2e-7 for the Triton variants and 1.3e-6 for the gather paths, against 1e-5; bf16 error 7.7e-3 for all, the same as the gather path's, against the limit of
  1.5e-2), timed on 20 uniform cases and 4 mix cases (batch 60, the contexts of D-020's profile, seeds
  0 to 3), CUDA-graph timing with a 256 MB cache flush (`mode: graph` in every row). Files:
  `results/kernel-microbench-rtx5090.{json,md}`, `results/d031-step-rtx5090.json` (the real-mix
  decode step with graphs), `results/d031-gpu-tests.log`, `results/d031.log`,
  `results/machine-monitor-d031.jsonl`, the two other-environment runs below, and
  `results/kernel-microbench-merged-corrected-rtx5090.md` (the merged report re-rendered with the
  corrected tool, see the last bullet; the original `...-merged-rtx5090.md` is kept as it was written).
  - *The real mix, batch 60, mean over the four seeds, one layer, cold cache (microseconds; share of the
    measured copy bandwidth):* gather path 970; PyTorch attention on pre-gathered keys and values 561;
    the engine's current kernel (2 warps) **244 (0.14)**; the same kernel with 1 warp 206, 4 warps 229,
    8 warps 257; split-KV with 2 splits 153 (2 warps), 4 splits 111, **8 splits 91 (0.32 to 0.41 per
    seed)**; with 4 warps the split variants are 4 to 7% slower than with 2. **The best split-KV variant
    is 2.68 times faster than the engine's current kernel** (2.0 to 3.2 across the seeds) **and 10.7
    times faster than the gather path** in isolation.
  - *The lever test:* attention is **0.49 of the decode step** (0.50, 0.56, 0.50, 0.42 by seed; the
    real-mix step with graphs is 7.85 ms on average, 16 layers of the current kernel are 3.9 ms of it), so
    an infinitely fast kernel could shorten the step by at most 1.97 times. By the rule fixed in the plan
    the verdict is **candidate: `triton-split8-w2`** (the best variant is 2.68, at least 1.15, times
    faster). Projection, not a measurement: subtracting the measured per-layer saving of 16 layers from
    the measured graph step gives a decode step 1.45 times shorter (1.27 to 1.61 by seed); because
    admission is about 40% of the engine thread's time (D-028) the saturated throughput would rise less,
    about 1.2 times (1 / (0.6 / 1.45 + 0.4) = 1.23), **an estimate that the end-to-end run must
    replace.**
  - *Other shapes (uniform contexts, cold cache):* at batch 64 the unsplit kernel with one warp reaches
    0.40 (context 128) to **0.63 of the measured copy bandwidth (961 GB/s, context 4,096)**, the highest
    of any case, so the unsplit kernel is already close to what the card allows with many long
    sequences; at small batch it is far from it (batch 1, context 4,096: 582 microseconds, 0.9% of the
    copy bandwidth), and there split-KV is **6.5 to 7.9 times faster at batch 1 and 4.1 to 4.9 times at
    batch 8** for contexts of 1,024 to 4,096 (best variant 8 splits). At batch 32 and context 4,096 the
    best split variant reaches 0.48 of the copy bandwidth against 0.27 for the current kernel.
  - *Predictions of the amendment, each held or missed:* (1') current kernel on the mix 200 to 320
    microseconds: **held (244)**; its share of the copy bandwidth 0.08 to 0.20: **held (0.141)**. (2)
    gather path at least 3 times slower than the current kernel: **held (3.97)**. (3') best split-KV at least
    1.3 times faster on the mix: **held (2.68)**; and at least 2 times at batch 8 or less with contexts of
    1,024 or more: **held (4.1 to 7.9 times in all six cases; computed from the raw file, the tool's table
    leaves this clause out)**. (4) the current kernel within 1.15 of its best warp count: **MISSED**
    (1 warp is 1.18 times faster than 2 on the mix, and 1.2 to 1.6 times faster at batch 64 on
    uniform contexts of 128 to 4,096); the unsplit kernel runs best with one warp, so even without the
    new kernel a one-word change of the launch option (`num_warps=1`) would give about 1.2 times on
    the mix; not adopted, since the split-KV variant is the larger gain. (5) FlashAttention 1.5 to 4 times faster than the
    current kernel: **not evaluable**, see the next bullet. (6') attention's share of the step 0.45 to
    0.60: **held (0.49)**.
  - *FlashAttention and FlashInfer: neither was measured.* FlashAttention as bundled with vLLM 0.34.0
    (its own environment, PyTorch 2.14.0) **failed its gate**: `module 'vllm.vllm_flash_attn' has no
    attribute 'flash_attn_with_kvcache'`; the adapter assumed an API that module does not have (it exposes
    other entry points), so the comparison would need an adapter written against what it really offers.
    FlashInfer was installed into a throwaway directory (the install log shows only a warning that the
    target directory already existed), but **could not be imported**; the tool reported it as "not
    installed" and kept no error text (fixed below), so the cause is unknown. The two adapters were
    written without running them and are the part of this tool most likely to need work. The comparison
    with a production kernel that the plan asked for therefore **does not exist yet**; the claim is limited
    to "faster than the engine's own earlier kernel and than the PyTorch paths".
  - *Interpretation, fixed above:* the lever test says candidate, so **adopting `triton-split8-w2` (or the
    best variant by the end-to-end test) needs its own plan and the gates of D-025 and D-020 again** (fp32
    identity with Hugging Face on the 50 prompts, the strict bf16 gate, the KL tool of D-033), then a
    speed measurement; it is not a quiet switch. Planned as D-034, to be written before any code.
  - *Limits:* one card, one model's shapes, isolated layers (not the end-to-end speed); the copy
    bandwidth is the practical roofline, not a proof of what attention could reach; one kernel
    configuration per row (no autotuning beyond warps and splits); the mix is drawn from D-020's
    profile (contexts a few tokens shorter than the profile's, which adds its warm-up and steps); the
    isolated times are cold-cache medians over 200 repetitions with tight spreads (p10 to p90 within about
    5 to 10%), but they are medians of repetitions of one input per case.
  - *Tool defects found by running it, fixed afterwards with tests (the result files above are unchanged):*
    (a) the merge of another environment's results let "not available" in the main run hide a real
    outcome (FlashAttention's failed gate) in the first merged report, now corrected (the corrected
    report is `...-merged-corrected-...`); (b) an `ImportError` reported only "not installed", now it
    carries the error's own text; (c) the environment block recorded `bench.env_capture` as the
    command, now the microbenchmark's own command line; (d) the prediction table does not check the
    "batch 8 or less" clause of (3'), which was computed by hand above and should be added to the tool.
- **Time box:** about one day of work (the tool, the split-KV variant with its CPU tests) and one
  short session.
- **Measured effect:** see the run above (best split-KV variant 2.68 times the current kernel on the real mix; adoption needs D-034).

### D-034 Adopt the split-KV decode kernel in the engine (RUN 2026-12-02: accuracy criteria met, speed criterion met at 1.126 times)

- **Status:** planned 2026-12-01; **nothing is built or run.** Follows from D-031: in isolation, on the real
  length mix at batch 60, the split-KV kernel (8 splits, 2 warps) takes 91 microseconds a layer against
  the current kernel's 244 (2.68 times), attention is 0.49 of the decode step, and the projection from
  those two numbers is a decode step about 1.45 times shorter. A projection is not a result: nothing yet
  shows that the engine gets faster, or that its outputs are as accurate.
- **Question.** If the engine's opt-in decode attention is the split-KV kernel instead of the current
  one, (a) is the output as accurate, by the standards fixed below, and (b) how much does saturated
  throughput rise, with the kernel and CUDA graphs on in both arms?
- **Design.** A launch option `--decode-splits N` (1, 2, 4 or 8; 1 is the current kernel and stays the
  default) and `--decode-warps W` for `engine.server`, `bench.scheduler_eval`, `bench.profile_decode` and
  `bench.kl_perplexity`, resolved through `resolve_kernel`; the split-KV kernel's workspace tensors are
  allocated inside the function, so captured CUDA graphs reuse them (checked by the graph tests on the
  GPU). CPU tests first: the plumbing with the float64 split reference in place of the Triton kernel
  (outputs equal the unsplit path's for every option value, with the cache, preemption and graphs'
  padding), the option validation, and deliberate breakages. The primary variant is fixed now:
  **8 splits, 2 warps** (the best of D-031 on the real mix); 4 splits, 2 warps is a secondary arm run
  only if the session has time.
- **Accuracy criteria (all required; fixed now).** (A1) The GPU tests of the split-KV kernel pass
  (`tests/test_split_attention_gpu.py`, 56 passed in D-031) and the unsplit ones still pass. (A2) fp32: the
  engine with the split-KV kernel gives **identical greedy tokens to Hugging Face on the 50 frozen
  prompts and the shared-prefix prompts, preemptions and prefix-cache hits included** (D-025's gate
  (a)(i), strict). (A3) bf16, by the **D-033 standard, which replaces the strict "identical tokens"
  bf16 gate of D-025 and D-020**: those two gates were missed by any kernel that rounds differently and
  proved nothing about quality; this is a choice made now, before any run, not a post-hoc one. With the
  split-KV kernel in place of the kernel in `bench.kl_perplexity`: criterion (i) KL over the gather
  path's at most 1.10 (bound 1.25), (ii) perplexity within 0.2% of the gather path's (bound 0.3%), (iii)
  KL over Hugging Face bf16's at most 2.0 (bound 2.5), (iv) the fp32 variant's KL from Hugging Face fp32
  below 1e-6 and perplexity within 1e-4; the verdicts are met, inconclusive or failed exactly as in D-033
  amendment 1. (A4) The graph path with the split-KV kernel records its replays and no eager fallbacks
  (`graph_statistics`).
- **Speed criteria (fixed now).** Engine at saturation, batch 64, 8 GB cache, 48 req/s offered, kernel and
  CUDA graphs on in both arms, **the arms differing only in `--decode-splits` (1 against 8)**, four seeds,
  interleaved by seed within one session (alternating which runs first), self-test before each seed,
  machine monitor and audit, the sharded load generator and the open-file limit raised and recorded (the
  D-030 tooling), valid-run rules of D-030 (generator lag within its limits, no ceiling). Primary metric:
  successful requests per second completed in the 15 to 50 s window, paired by seed; the whole-run figure
  beside it. **Met:** mean paired ratio at least 1.10 and no seed below 1.03. **Small:** mean between
  1.03 and 1.10. **Failed:** mean below 1.03, or any accuracy criterion failed (the speed is then not a claim). Also
  recorded, not criteria: the real-mix decode step with graphs (`bench.profile_decode`), the D-028 phase
  shares (decode share should fall, admission share rise).
- **Predictions, written now:** (1) all accuracy criteria met; (i) 0.95 to 1.05, (ii) under 0.05%; (2)
  the real-mix decode step with graphs falls from 7.85 ms to 5.2 to 6.2 ms (the projection of D-031 is
  5.4); (3) saturated throughput rises by **1.12 to 1.30 times** (the projection is 1.2, and the thread
  also spends 40% of its time in admission, which this change does not touch); (4) the decode share of the
  thread's step falls from 60% to 48 to 55%.
- **Interpretation, fixed now:** accuracy and speed both met: the split-KV kernel becomes the recommended
  setting of the opt-in path (still opt-in, still reported with the history of the strict gates), and D-030
  is run with it. Speed small or failed with accuracy met: report the figure, keep the option, and the
  isolated 2.68 times is explained as the part of the step that is not attention (record the measured
  decode step to say how much of the projection survived). An accuracy criterion failed: record which,
  keep the kernel out, and say so beside D-031's number.
- **Limits stated now:** one GPU, one model, the standard synthetic workload; the arms differ only in
  the kernel option, so a gain says nothing about other models or longer contexts; FlashAttention and
  FlashInfer were not measured (D-031), so "faster than the engine's own earlier kernel" is all that
  can be said.
- **Build log (2026-12-02, CPU only before the session; nothing measured at this point).**
  `--decode-splits` (1, 2, 4, 8; default 1) and `--decode-warps` (1, 2, 4, 8; default 2) are options of
  `engine.server`, `bench.scheduler_eval`, `bench.profile_decode`, `bench.bf16_logit_error` and
  `bench.kl_perplexity`, through `add_kernel_options` and `resolve_kernel(name, splits, warps)` /
  `resolve_from_args` in `engine/paged_attention.py`. With the defaults `resolve_kernel` returns the
  original kernel function itself, unchanged; the split-KV module is imported only when `splits` is
  above 1; the float64 reference computes the split algorithm when asked, so the plumbing is tested
  on a CPU (the scheduler gives the unsplit scheduler's tokens for 2, 4 and 8 splits). The server and
  the scheduler evaluation refuse the options without the kernel flag; the server's `/info` and every
  result file record the splits and warps of the launch they measured (null where there is no
  kernel). `deploy/gpu_d034.sh` is the session script (GPU tests, KL test, fp32 identity eager and with
  graphs, the real-mix step at 1 and 8 splits, then four seeds of paired saturation runs at 48 req/s,
  1 split against 8, interleaved, alternating order, sharded generator, open-file limit raised).
  28 new tests; 21 deliberate breakages of the new code, all caught after one survivor (the warps
  option dropped on its way to the kernel) led to a test that observes the arguments.
- **Build notes, written before any D-034 result was read; the plan's numbers and rules are
  unchanged.** (a) The valid-run rules of D-030 are applied as the plan says, plus one that the plan did
  not spell out: a run whose offered rate is under 1.2 times its delivered rate is **arrival-limited**
  (the engine was not saturated, so the figure does not measure capacity); it is flagged and a ratio
  that rests on it is a lower bound. At 48 req/s offered this matters only if the split arm exceeds
  40 req/s. (b) The fp32 identity gate (A2) is run with the kernel eager on both prompt sets and with
  CUDA graphs on the frozen prompts, because the speed arms use graphs. (c) The report tool for the
  paired comparison (`bench/ab_report.py`) is written while the session runs and applies the plan's
  criteria as written; it is not tuned to any figure. (d) The 1-split arm is launched exactly as the
  engine's default (no `--decode-splits` option), so the two arms differ only in that option.
- **Run 2026-12-02 (machine clock 2026-12-03, 01:38 to 02:00 UTC), commit 247def6, one RTX 5090; the
  whole session script ran in 22 minutes with every step exit 0; accuracy criteria A1 to A4 all met and
  the speed criterion met.** Determinism self-test at the start, before every seed and at the end (all
  passed), machine monitor on, **audit clean for all 8 speed runs** (other users' CPU 0.00 cores on
  average, no foreign GPU process, no throttling; `results/machine-audit-d034.md`). The open-file limit
  was 65,536 for the server and for the generator (recorded in every manifest); the load generator
  was the sharded one (8 processes) and **was never late** (send lag p99 2 ms and event-loop lag p99 2.0
  to 2.1 ms in all 8 runs; D-028's single-process generator at the same rate was at 28 to 66 ms and was
  flagged in two of four runs); all 2,880 requests of every run completed. Each run's `/info` records
  its launch (`decode_splits` 1 or 8), 6,626 to 6,942 graph replays and no eager fallback. Files:
  `results/d034-sat-splits{1,8}-rtx5090-seed{0..3}/`, `results/d034-report.md` (the paired report,
  `bench/ab_report.py`), `results/d034-step-splits{1,8}-rtx5090.json`,
  `results/kl-perplexity-rtx5090-d034.json`, `results/scheduler-eval-rtx5090-fp32-*-d034.json`,
  `results/d034-gpu-tests.log`, `results/d034.log`, `results/machine-monitor-d034.jsonl`.
  - *Accuracy.* **(A1)** the GPU tests of the unsplit kernel, the split-KV kernel and the CUDA-graph
    decoder: 60 passed in 10 s. **(A2)** fp32 greedy decoding with the split-KV kernel (8 splits, 2
    warps) is **identical to Hugging Face on 50 of 50 prompts in every configuration**: the frozen
    prompts eager (served, without the prefix cache, with 35 forced preemptions, prefix cache on against
    off), the shared-prefix prompts eager (43,008 prompt tokens served from the prefix cache), and the
    frozen prompts with CUDA graphs (35 forced preemptions). **(A3)** the D-033 test with the split-KV
    kernel: **all 11 criteria met, none inconclusive or failed**: (i) KL of the kernel and of the graph
    path over the gather path's **1.0059** (0.994 to 1.018; limit 1.10, bound 1.25); (ii) perplexity
    **+0.016%** (-0.034% to +0.062%; limit 0.2%, bound 0.3%); (iii) KL over Hugging Face bf16's: gather
    1.021 (1.008 to 1.035), kernel and graphs 1.027 (1.015 to 1.041); limit 2.0, bound 2.5; (iv) the fp32
    gather and kernel paths 1.2e-10 and 7.4e-10 in KL (limit 1e-6), perplexity identical to Hugging Face
    fp32 to four decimals. **(A4)** 1,016 graph replays, all in the 32-row bucket with 7 padding rows,
    0 eager fallbacks. *The text of this run is not D-033's:* it is drawn from the repository's own
    documents, which were edited in between (93,540 tokens, SHA-256 `1d9d1707...f289a8`, against 82,176
    and `d098e922...fda40f`), so the absolute KL (5.1e-4 here, 4.9e-4 there) and perplexity (41.4 here,
    39.5 there) are not comparable across the two runs; the ratios within each run are.
  - *Speed, paired by seed, 48 req/s offered, steady-state window (15 to 50 s), requests per second
    completed, 1 split then 8 splits:* seed 0 29.2 to 31.8 (ratio 1.089), seed 1 27.6 to 33.2 (**1.202**),
    seed 2 28.0 to 29.8 (**1.064**), seed 3 28.4 to 32.7 (1.149); **mean ratio 1.126 (1.064 to 1.202),
    every seed above 1.03: MET** (the plan: mean at least 1.10 and no seed below 1.03). Whole-run rates:
    27.5, 28.6, 28.7, 28.7 against 31.8, 32.8, 30.2, 32.6. Output tokens per second at 8 splits 4,594
    against 4,091 (1.12). The offered rate was 1.45 to 1.61 times what the split arm delivered (29.8 to
    33.2 req/s), so no run was arrival-limited (D-034 build note (a)).
  - *Where the gain went.* The real-mix decode step with graphs fell from **7.84 ms to 5.39 ms (1.45
    times shorter; per seed 7.93, 9.10, 7.76, 6.57 to 5.47, 5.64, 5.30, 5.16)**, as D-031's projection
    said. The engine thread's own counters (valid runs, mean of four) show why the throughput rose
    less: decode 59.4% to **51.1%** of the step, admission 40.0% to **48.3%**, ms per decode step 8.26 to
    6.24; the thread spends 13.9 ms per decode step in the unsplit arm and 12.2 ms in the split arm, a
    ratio of 1.14, which is what the throughput ratio (1.126) is. **Admission, which this change does not
    touch, is now nearly half of the thread's time**, which raises D-029's upper bound from about 1.7 to
    about 1.9 times and makes it the largest remaining lever.
  - *Predictions, as written, each held or missed:* (1) accuracy criteria all met, (i) predicted 0.95 to
    1.05 and (ii) under 0.05%: **held** (1.006, 0.016%). (2) the real-mix decode step with graphs 5.2 to
    6.2 ms: **held** (5.39). (3) saturated throughput 1.12 to 1.30 times: **held, at the low edge** (1.126;
    the projection of about 1.2 in D-031 was optimistic, by the amount the extra admission share
    explains). (4) decode share of the thread's step 48 to 55%: **held** (51.1%).
  - *Interpretation, fixed above:* accuracy and speed both met, so **the split-KV kernel is the
    recommended setting of the opt-in path (`--paged-attention-kernel --cuda-graphs --decode-splits 8`),
    still opt-in and always reported with the history of the strict bf16 gates of D-025 and D-020**, and
    D-030 is to be run with it. The 2.68 times of D-031 (one layer, isolated) became 1.45 times on the
    decode step and **1.13 times** at the engine's saturated throughput; those three figures are the
    honest chain, and only the last is a claim about the engine.
  - *Limits:* one GPU, one model, the standard synthetic workload; only the primary variant (8 splits, 2
    warps) was measured (the secondary 4 splits, 2 warps arm of the plan was not run); four seeds, one
    run per cell (the per-seed ratios range from 1.064 to 1.202, so a single seed says little); the
    throughput ratio rests on the steady-state window, and the whole-run rates give a similar ratio
    (1.16, 1.15, 1.05, 1.14); the strict "identical tokens" gate in bf16 was not used, by the plan's
    choice made before the run.
- **Time box:** half a day of building and CPU tests; the speed run and accuracy runs are one short
  machine session (about 30 minutes with the tooling of D-030, D-033 and D-028).
- **Measured effect:** saturated throughput 1.126 times (1.064 to 1.202) with the split-KV kernel, accuracy criteria all met; see the run above.

### D-029 Batched prefill: admit several waiting prompts in one forward pass (PLANNED, criteria and predictions fixed before any code)

- **Status:** planned 2026-12-01; **nothing is built or run.** Triggered by D-028's decision rule: with the
  kernel and graphs the engine thread spends **39.7% of its step in admission** (the prompts prefilled
  one at a time) and 59.8% in decode, at 48 req/s offered (38.7% and 61% at 32); each admitted prompt
  costs 12.5 ms for about 325 prompt tokens, and 0.43 prompts are admitted per decode step. Admission
  is thus about 5.4 ms of the 13.5 ms the thread spends per decode step.
- **What the numbers say, and what they do not.** Eliminating admission entirely would raise the
  saturated throughput by at most 1.7 times; any real gain is smaller. Whether batching can recover a
  worthwhile part of it depends on what the 12.5 ms is made of. A 325-token prompt is roughly 0.6
  TFLOP (2 x about a billion non-embedding parameters x 325 tokens), which an RTX 5090 can do in a few
  milliseconds, so a good part of the 12.5 ms is probably launch and Python overhead rather than
  arithmetic; that is an estimate, not a finding, and it is the first thing to measure. **A second
  point the plan must respect:** at saturation the batch is full (64 sequences), so a prompt can only
  be admitted when a sequence finishes and frees a slot, about 0.43 times per decode step. "Prefill every
  waiting prompt together" would therefore batch about one prompt. Batching needs an admission
  policy that lets slots accumulate before prefilling.
- **Question.** Does prefilling several prompts in one padded forward pass lower the cost per prompt
  enough, and does a policy that groups admissions raise saturated throughput without hurting latency
  below saturation?
- **Step 0, an offline gate before any scheduler change (cheap; can stop the whole plan).** A new tool,
  `bench.prefill_curve`: on the engine's real model in bf16, time one prefill of `k` prompts, k = 1, 2, 4,
  8, as `k` separate single passes (what the scheduler does) and as one padded batched pass, for prompts
  of the D-028 mix (mean about 325 computed tokens, a lognormal spread; drawn from the same workload
  seeds), median of 20 repetitions after warm-up, cold prefix cache. **Rule fixed now: if the batched
  per-prompt time at k = 4 is at least 0.80 of the single-pass time, stop: prefill is arithmetic-bound,
  batching cannot give 1.10 times, and D-029 ends with that measurement and a new plan (for example
  prefill under CUDA graphs, or chunked prefill).** Prediction: the batched per-prompt time at k = 4 is
  0.45 to 0.70 of the single pass, and at k = 8 0.40 to 0.65. The group size K of the main experiment
  is **4**, unless k = 4 gives more than 0.70 of the single pass and k = 8 gives at most 0.60, in which
  case K is 8.
- **Design of the change (if step 0 passes).** (a) *The batched pass:* the model gets a prefill path for a
  list of `(tokens, cache)` rows of different lengths and different amounts already cached (prefix hits):
  the new tokens are padded to the longest row, each row has its own positions (its cached length plus
  0, 1, 2, ...), each row's keys and values are written only for its real tokens into its own blocks
  (never into padding or another sequence's block, block 0 included), attention reads each row's cached
  and new keys and values with an explicit mask that hides padding, and the logits are taken at each
  row's last real token (not the last column). (b) *The policy:* a group size `K` (default **1, which is
  exactly today's behaviour**). With `K > 1`, while the batch has room for fewer than `min(K, waiting)`
  more sequences, admission is deferred, but never longer than **4 decode steps** for the oldest waiting
  request, and never when fewer than `K` requests are waiting and a slot is free (so below saturation a
  request is admitted at once, as now). Memory admission, preemption and the prefix cache keep their
  rules; a preempted request is re-prefilled in a group like any other. (c) Accounting from D-028 stays;
  the number of prompts per prefill pass is added.
- **CPU tests first, with deliberate breakages:** with `K = 1` the scheduler's outputs and step
  records equal the present ones on every existing scheduler and server test; batched prefill outputs
  equal one-at-a-time prefill outputs (float64 and fp32 on the CPU) for ragged lengths, prefix hits with
  different cached lengths in one group, a row that needs one new token, forced preemption, and the
  policy's deadline; padding never reaches the pool (poisoned unused slots stay untouched, block 0
  included); a broken mask, wrong positions, a wrong last-token index and a write into padding are each
  detected.
- **Correctness criteria on the GPU (all required; fixed now).** (C1) fp32 with `K = 4`: identical greedy
  tokens to the `K = 1` scheduler, and to Hugging Face, on the 50 frozen prompts and the shared-prefix
  prompts, preemptions and prefix hits included (strict). **If C1 fails** (a near-tie flipped by
  a different matrix shape, as in D-025 and D-020), the failure is recorded as failed, as before, and C2
  becomes the standard. (C2) bf16 with `K = 4` through `bench.kl_perplexity` (it prefills its prompts with
  the batched pass when asked): criterion (i) KL over the `K = 1` path's at most 1.10 (bound 1.25) and
  (ii) perplexity within 0.2% (bound 0.3%), the verdicts as in D-033. (C3) with `K = 1` the engine's
  throughput and outputs are unchanged (the existing `K = 1` arm of the speed test is the check).
- **Speed criteria (fixed now).** Kernel and CUDA graphs on in both arms (the split-KV kernel too, if D-034
  has been adopted before this run; the arms then differ only in `K`), batch 64, 48 req/s offered,
  **`K = 1` against `K = 4` (and `K = 8` as a secondary arm if time allows)**, four seeds, interleaved by
  seed, the D-030 tooling and valid-run rules, audit clean. Primary metric: successful requests per
  second in the 15 to 50 s window, paired by seed. **Met:** mean paired ratio at least 1.10 and no seed
  below 1.03. **Small:** 1.03 to 1.10. **Failed:** below 1.03 or C2 failed. (S2) *No latency regression
  below saturation:* at 8 req/s offered, time to first token p50 and p99 with `K = 4` at most 1.10 times
  `K = 1`'s, four seeds (it should be identical by the policy's design). (S3) *The D-028 accounting on the
  `K = 4` arm:* admission at most 25% of the step (from 39.7%) and at most 8 ms per admitted prompt (from
  12.5).
- **Predictions, written now:** (1) step 0: k = 4 batched per-prompt time 0.45 to 0.70 of the single
  pass; (2) C1 holds in fp32 and C2 is met; (3) saturated throughput **1.12 to 1.30 times** with `K = 4`;
  (4) admission falls to 20 to 28% of the step and the cost per admitted prompt to 5 to 8 ms; (5) at
  8 req/s time to first token is within 5% of `K = 1`; (6) the secondary `K = 8` is no better than `K = 4`
  by more than 5%, because slots then wait longer.
- **Interpretation, fixed now:** step 0 stopping: prefill is arithmetic-bound, write that, and the next
  plan is not batching. Met: batched prefill is recommended for the saturated setting, opt-in
  (`--prefill-group`), the default stays 1, and D-030 is run with it only if the owner wants the
  headline to include it (the comparison is then labelled with the option). Small: report, keep the
  option, record how much of the admission share was recovered. Failed on speed with accuracy met: the
  12.5 ms per prompt is mostly arithmetic that batching does not remove, and the lever is prefill
  under CUDA graphs or a faster prefill kernel. A correctness criterion failed: record which and keep the
  option out.
- **Limits stated now:** one GPU, one model, a synthetic prompt mix of about 325 tokens (longer prompts
  shift the balance towards arithmetic, shorter towards overhead); the policy's deadline of 4 decode steps
  is a choice, not a tuned value; chunked prefill (Sarathi-Serve) is a different technique, not tried.
- **Time box:** about a day for the offered change with its CPU tests (the batched pass and the policy are the
  work), the offline curve is a half-hour session, the speed and latency runs one machine session of
  about an hour. **Order:** D-034 first (a small plumbing change with an expected 1.2 times), then step 0
  of this plan (cheap, can end it), then the build; D-030 waits for both.
- **Measured effect:** none yet.

## Open verification items

- ~~Confirm the `LlamaConfig.llama_3_2_1b()` hyperparameters against the real `config.json`.~~
  Done: the preset equals the published config (checked by `test_preset_matches_the_published_config`).
- Revisit the throughput and latency targets after the Week 1 baselines.

## Attributions

Design ideas taken from public papers and documentation; no code was copied.

- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention":
  block-based KV cache with per-sequence block tables.
- Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models":
  iteration-level scheduling.
- Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs"
  (RadixAttention): reuse of cached prefixes across requests.
- Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve":
  chunked prefill.
- vLLM's publicly documented automatic prefix caching: hashing each block together with its
  parent's hash.
- llm-d's public documentation on prefix-cache-aware routing: the distinction between approximate
  (traffic-based) and precise (replica-reported) cache awareness.

## Change log with measured effects

| Date | Change | Metric | Before | After | Result file and command |
| --- | --- | --- | --- | --- | --- |
| 2026-11-20 | Prefix-aware routing (approximate) against round-robin, mock fleet, tight cache, load cap off (D-007; **mock backend, uncalibrated timing, not GPU**) | Fleet prefix-cache hit rate, mean of 3 seeds | 42.2% (round-robin) | 70.9% (approximate) | `results/router-compare-mock-tight-cache-uncapped.json`, `python -m bench.router_compare ... --load-cap 1000 --mock-time-scale 2 --rate 30` (full command in the file) |
| 2026-11-20 | Load cap of the prefix policies, same mock fleet, 1200 requests at 30 req/s, not overloaded (D-007; **mock backend, uncalibrated timing, not GPU**) | Fleet prefix-cache hit rate of approx-prefix, mean of 3 seeds | 44.4% at cap 4 | 71.5% at cap 16 (unchanged, 71.8% at 32 and 72.4% with no cap) | `results/router-compare-mock-load-cap-sweep.json`, `python -m bench.router_compare ... --load-caps 4,8,16,32,1000` (full command in the file) |
| 2026-11-23 | Engine against Hugging Face static batching (20 ms window, batch 64), RTX 5090, bf16, 1B model, standard workload, 16 req/s offered (D-019) | Delivered throughput, req/s, mean of 4 workload seeds (min to max) | 9.03 (8.44 to 9.44) (Hugging Face static) | 14.35 (13.52 to 15.13) (engine, batch 64) | `results/variation-engine-rtx5090.md`, `results/variation-hf-static-rtx5090.md`; `python -m bench.sweep --system engine\|hf-static ... --seed N` (the exact sweep commands are in `deploy/gpu_pass1.sh` and `deploy/gpu_pass2.sh`, and each run's manifest) |
| 2026-11-23 | vLLM against the engine, same machine and workload, 16 req/s offered (D-019; vLLM not saturated even at 48 req/s, engine overloaded from 16) | Delivered throughput, req/s, mean of 4 workload seeds (min to max) | 14.35 (13.52 to 15.13) (engine, batch 64) | 15.80 (15.50 to 16.24) (vLLM) | `results/variation-engine-rtx5090.md`, `results/variation-vllm-rtx5090.md` |
| 2026-11-23 | Prefix cache on against off, engine, RTX 5090, shared-prefix workload (8 prefixes x 1024 tokens, skew 1, suffix median 64), batch 32, 8 req/s offered (D-005, D-019) | Median time to first token, ms, mean of 3 seeds (min to max) | 46 (46 to 47) (cache off) | 38 (37 to 39) (cache on) | `results/variation-prefix-engine-{on,off}-rtx5090.md`; `deploy/gpu_pass3.sh` |
| 2026-11-23 | Prefix cache on against off, engine, same workload, 16 req/s offered (engine overloaded) | Delivered throughput, req/s, mean of 3 seeds (min to max; 2 cache-on runs, 1 flagged contended) | 10.93 (10.74 to 11.16) (cache off) | 12.17 (11.83 to 12.51) (cache on) | same files |
| 2026-11-23 | Prefix cache on against off, vLLM, same workload, 16 req/s offered (not saturated) | Median time to first token, ms, mean of 3 seeds (min to max) | 36 (36 to 36) (cache off) | 22 (22 to 23) (cache on) | `results/variation-prefix-vllm-{on,off}-rtx5090.md`; `deploy/gpu_pass3.sh` |
| 2026-11-23 | Machine monitor and audit added for shared benchmark machines (D-019); pass 4 repeats 20 configurations of pass 2 under the monitor | Throughput difference between a repeat and its original, mean absolute, 17 pairs neither flagged contended | not measurable before (no monitor; the sweep's own check saw only 5 GPU samples before a run) | 1.3% (max 4.6%); 29 monitored runs audit clean | `results/repro-vs-original-rtx5090.md`, `results/machine-audit-p3-p4.md`, `python -m bench.repro_compare ...` |
| 2026-11-24 | vLLM against the engine at saturation, RTX 5090, standard workload, offered above capacity (engine 32 req/s batch 64, vLLM 64 req/s with 32 sequences), four seeds paired (D-019) | Delivered throughput, req/s, mean (min to max) | 14.20 (13.22 to 15.99) (engine) | 59.63 (58.73 to 60.78) (vLLM), 4.22 times the engine per seed (3.71 to 4.51) | `results/saturation-rtx5090.md`, `bench/saturation_report.py`, `deploy/gpu_pass5.sh` |
| 2026-11-24 | CUDA graphs disabled in vLLM (`--enforce-eager`), same workload and rate, two seeds (D-019) | Delivered throughput at 64 req/s offered, req/s | 59.5 (vLLM default, seeds 0 and 1) | 29.3 (eager: 29.01 and 29.56); inter-token latency 3 ms to 6.5 to 7.1 ms | `results/sat-vllm-eager-rtx5090-seed{0,1}/`, `deploy/gpu_pass5.sh` |
| 2026-11-24 | Scheduler cost per generated token offline on the server's own requests (real length mix) against fixed 256-token sequences, batch 64, prefix cache on (D-021) | ms per token, mean of 4 seeds | 0.187 (fixed lengths) | 0.382 (real mix), 2.04 times; the prefix cache adds 0.5 to 0.8% | `results/offline-workload-rtx5090.json`, `deploy/gpu_offline_workload.sh` |
| 2026-11-24 | Decode step on the real length mix against fixed 256-token sequences, batch 60 to 64, same session, RTX 5090 (D-020 prerequisite) | Wall ms per step and GPU idle share | 7.81 ms, 20% idle (fixed lengths, batch 64) | 20.1 ms mean (14.6 to 25.4), 9% idle (7 to 12%); attention plus gather 84% of GPU time; padded work x3.7 | `results/profile-mix-rtx5090.json`, `deploy/gpu_mix_profile.sh` |
| 2026-11-24 | **Diagnostic, not a claim (D-025, gate (a) failed in bf16):** Triton decode attention against the gather path, engine at 32 req/s offered, batch 64, four seeds paired, alternating order, RTX 5090; real-mix step at batch 60 | Delivered req/s, mean of 4 (min to max); median step ms | 13.97 req/s (13.05 to 15.17), step 20.1 ms mean (gather) | 21.59 req/s (21.35 to 21.95), paired ratio 1.55 (1.42 to 1.68), step 9.4 ms mean (52% shorter) | `results/d025-sat-{gather,kernel}-rtx5090-seed*/`, `results/profile-mix-d025-rtx5090.json`, `deploy/gpu_d025_speed.sh` |
| 2026-11-24 | bf16 logit error against an fp32 reference, Triton decode kernel against the gather path, 200 prompts x 63 decode steps (12,600 positions), RTX 5090 (D-026, post-hoc criteria written before the run) | Mean of the per-position maximum logit error; flips with truth margin at least 0.125 | 0.1495 (gather path), 9 flips | 0.1497 (kernel), ratio 1.001, 4 flips | `results/bf16-logit-error-*-rtx5090*.json`, `deploy/gpu_d026.sh` |
| 2026-11-24 | **Diagnostic, not a claim (D-020, gate (a)(ii) failed in bf16):** CUDA graphs on top of the Triton kernel, engine at 32 req/s offered, batch 64, four seeds paired, alternating order, RTX 5090; real-mix step at batch 60 | Delivered req/s, mean of 4 (min to max); median step ms | 20.74 req/s (20.21 to 21.02), step 9.33 ms mean (kernel eager) | 28.98 req/s (28.46 to 29.72), paired ratio 1.40 (1.35 to 1.44), step 7.82 ms mean (16% shorter) | `results/d020-sat-{eager,graphs}-rtx5090-seed*/`, `results/profile-mix-d020-rtx5090.json`, `deploy/gpu_d020_speed.sh` |
| 2026-12-01 | Where the saturated engine thread's time goes, kernel and CUDA graphs, batch 64, four seeds, 48 req/s offered (32 req/s beside it), RTX 5090, audit clean (D-028) | Share of the scheduler-step time: decode and admission | predicted: admission 20 to 35%, decode 50 to 70% | **admission 39.7% (missed), decode 59.8%**; 12.5 ms per admitted prompt, 7.0% of the thread in routing and inbox (missed); D-029, batched prefill, triggered | `results/d028-sat-rtx5090-seed*/`, `results/phase-report-rtx5090-r48.md`, `deploy/gpu_d028.sh` |
| 2026-12-01 | KL and perplexity of the bf16 paths against Hugging Face fp32 on real text, 200 windows, 25,400 positions per variant (D-033) | Mean KL ratio and perplexity difference, kernel and graphs against the gather path | gather path (KL 4.93e-4, perplexity 39.4969) | **kernel and graphs: KL ratio 1.0017 (0.992 to 1.012), perplexity +0.037% (-0.015% to +0.088%); all 11 criteria met**; engine bf16 KL 1.3 to 1.5% above Hugging Face bf16 | `results/kl-perplexity-rtx5090.json`, `deploy/gpu_d033.sh` |
| 2026-12-01 | Rerun of D-027 with the graph replay counts recorded (frozen prompts and three shared-prefix seeds, 63 decode steps) | Replays, padded rows; bf16 mean logit error ratio, graphs over gather | replays not recorded; ratio 1.0012 | 63 replays per file, all in the 56-row bucket, 378 padded rows, 0 eager fallbacks; ratio 1.0012 again, graph variants equal the eager kernel position for position | `results/bf16-logit-error-graphs2-rtx5090-*.json`, `deploy/gpu_d027.sh` |
| 2026-12-01 | Decode-attention kernel in isolation, real length mix at batch 60 (4 seeds), cold cache, one layer, RTX 5090 (D-031) | Microseconds per layer; share of the measured copy bandwidth (1,523 GB/s) | 244 microseconds, 0.14 (the engine's current kernel, 2 warps) | **91 microseconds with 8 splits, 2 warps (split-KV): 2.68 times faster**, 0.32 to 0.41 of the copy bandwidth; 4.1 to 7.9 times at batch 8 or less; attention is 0.49 of the decode step; **an isolated measurement, not end-to-end speed** | `results/kernel-microbench-rtx5090.json`, `results/d031-step-rtx5090.json`, `deploy/gpu_d031.sh` |
| 2026-12-01 | Open-file limit of the shell that starts jobs on the benchmark machine | `ulimit -n` soft and hard | not read (the 997-request ceiling of D-025 was inferred) | soft 1,024, hard 1,048,576; raised to 65,536 for the session, then 1,160 to 1,282 requests in flight at 48 req/s without a failure | `results/chain-20261201.log`, manifests of `results/d028-sat-rtx5090-seed*/` |
| 2026-12-02 | Split-KV decode kernel (8 splits, 2 warps) against the unsplit kernel, engine at saturation, 48 req/s offered, kernel and CUDA graphs on in both arms, four seeds paired and interleaved, RTX 5090, audit clean, sharded generator (D-034) | Requests per second completed in the 15 to 50 s window, mean of 4 (min to max) | 28.3 (27.6 to 29.2) | **31.9 (29.8 to 33.2); paired ratio 1.126 (1.064 to 1.202): met**; decode step with graphs 7.84 to 5.39 ms; decode share of the thread's step 59.4% to 51.1%, admission 40.0% to 48.3% | `results/d034-sat-splits{1,8}-rtx5090-seed*/`, `results/d034-report.md`, `deploy/gpu_d034.sh` |
| 2026-12-02 | Accuracy of the split-KV kernel: D-033 test (all 11 criteria) and fp32 greedy identity with Hugging Face (D-034 A2, A3) | KL ratio and perplexity difference over the gather path; prompts identical | gather path (KL 5.08e-4, perplexity 41.4186) | **KL ratio 1.0059 (0.994 to 1.018), perplexity +0.016% (-0.034% to +0.062%), 11 of 11 met; fp32 50 of 50 identical in three configurations (35 preemptions in two)** | `results/kl-perplexity-rtx5090-d034.json`, `results/scheduler-eval-rtx5090-fp32-*-d034.json` |
