# Roadmap: planned scope against what is done

The original project plan (a gitignored `PROJECT_PLAN*.md`) was lost in a laptop reset and could
not be recovered from the repository, its history, the owner's OneDrive or the earlier session
transcripts. This roadmap is **reconstructed** from `docs/STATUS.md`, `docs/decisions.md` (D-011
refers to a "Phase 2 gate" at the end of Week 4 and a six-week plan) and the owner's local notes.
Where the original plan had items this list does not, they are missing; add them. A living
document: update the status column as work lands.

Last updated: 2026-12-01.

## Outstanding machine runs (do not forget; update this list whenever a run is done or added)

Everything below is built, tested on the CPU and has a session script; **none has been run**, because the
GPU machine has not been available since 2026-11-24. They can share one session, in this order, after
the usual determinism self-test and with the machine monitor on. Ship the code with the docs:
`git archive --format=tar.gz -o d025-code.tgz HEAD engine bench tests router deploy docs README.md pyproject.toml`
(the D-033 text comes from `docs/` and `README.md`), plus `tmp/COMMIT`.

| # | Run | Script | About | What it settles |
| ---: | --- | --- | --- | --- |
| 1 | ~~**D-027 rerun** with the graphs' replay counts recorded~~ **Done 2026-12-01** | `TAG=d027-2 PREFIX=graphs2-rtx5090 bash deploy/gpu_d027.sh` | 3 min (took 2) | 63 replays, all in the 56-row bucket, 378 padded rows, 0 eager fallbacks, in all four files; the first run's numbers reproduced (D-027) |
| 2 | ~~**D-033 accuracy run, with four model copies**~~ **Done 2026-12-01: all 11 criteria met** | `bash deploy/gpu_d033.sh` (the `WIDE=1` widening was not needed) | 5 to 10 min (took 1.5) | kernel and graphs over gather: KL 1.0017 times, perplexity +0.037%; engine bf16 1.3 to 1.5% above Hugging Face bf16 in KL (D-033) |
| 3 | ~~**D-028 attribution**~~ **Done 2026-12-01** | `bash deploy/gpu_d028.sh` | 20 to 25 min (took 15) | admission is 39.7% of the step at 48 req/s (38.7% at 32), decode 59.8%: **D-029, batched prefill, is triggered** (D-028) |
| 4 | ~~**D-031, the decode-attention kernel in isolation**~~ **Done 2026-12-01 (5 minutes)** | `bash deploy/gpu_d031.sh` | about 40 min (took 5) | attention is 0.49 of the decode step; split-KV (8 splits) is 2.68 times faster than the current kernel on the real mix in isolation; FlashAttention and FlashInfer not measured; **adoption needs its own plan, D-034** (D-031) |
| 5 | ~~**Read the open-file limit** on the machine~~ **Done 2026-12-01:** soft 1,024, hard 1,048,576 in the shell that starts our jobs (`capsule exec`); the sweep manifest now records the server's and the generator's own limits in every run | one command | 1 min | the limit exists and is the Linux default; that the earlier processes ran with it is inferred (the 997 equals 1,024 minus about 27 open descriptors) |
| 6 | **D-030 session A, the matched comparison with vLLM, the headline**: step 0 (the sharded generator against a null server), a probe and then four seeds each of the engine with kernel and graphs, the engine's gather path and vLLM with 64 sequences, each offered 1.5 times its own capacity | `bash deploy/gpu_d030_a.sh` (`WITH_D029=1` if batched prefill is built); run it **after D-028 and D-029 (if triggered)** so it measures the final engine | about 1.5 hours | the ratio of vLLM to the engine in one session with a generator that is not the bottleneck, and the same-session engine over gather (D-030) |
| 7 | **D-030 session B, the controls and the latency cell**: vLLM with 32 sequences, vLLM eager, and the engine, gather path and vLLM at a common 8 req/s | `bash deploy/gpu_d030_b.sh` | about 1 hour | how much of the gap is vLLM's graphs, and latency at a load all of them sustain (D-030) |
| 8 | **D-022: the router policies on three real replicas** sharing the one GPU (16 runs: four policies, four seeds) | `bash deploy/gpu_d022.sh` | about 1 hour | whether prefix-aware routing raises the fleet hit rate and lowers time to first token on real replicas (the Phase 2 gate of D-011); a long session, so run it last |
| 9 | **Cleanup of the shared machine** (`~/pagedserve_work`) | roadmap item 10 | 5 min | the standing duty; only after the last GPU work, and the machine was not in the fleet listing on 2026-11-24 |

After these, phase 3 of "Plan from here" below (batched prefill if triggered, the matched same-session
vLLM comparison, D-023, the router on real replicas, the kernel microbenchmark) needs the machine too.
The D-030 and D-031 tools were built and CPU-tested on 2026-11-25. Order: D-031 before D-030, because a
better kernel would change what D-030 measures.

## How this roadmap is used (working rules)

1. **One item at a time.** Exactly one row is "current". Nothing else is built or measured until it
   is finished, recorded and committed, or explicitly parked here with a reason.
2. **Plan before building.** An item that needs an experiment gets its hypothesis, design,
   success criteria and interpretation written in `docs/decisions.md` first (the D-number is in the
   table). The plan can be amended only before any result exists, and the amendment is dated.
3. **Finish means recorded.** An item is done when its result is in `results/`, written up in the
   decision log and STATUS, its row below is updated, and it is committed. The review tracker
   (`docs/independent-review-2026-11-24.md`) is updated in the same step if a finding moves.
4. **Start every session by reading this file**, then work on the current item.
5. Where the data contradicts a claim, fix the claim first.

**Current item: 4 (speed work), step 5: D-028, where the saturated engine thread's time goes with
the kernel and graphs** (planned with predictions and reading fixed in advance; the accounting, the
report tool and the session script are built and tested on the CPU; **the measurement has not been
run: the GPU machine is off limits until later on 2026-11-24**). The same machine session will also
run the D-027 replay-count rerun (the graph path's accuracy result is in, but the result file does
not show that the graphs were really replayed with padding).

Done and recorded, in order: step 1 (pass 5: capacity, attribution, eager control, prefix-cache
correctness); step 2 (the D-021 follow-up: the real length mix doubles the step cost, the cache
costs under 1%, the server adds 19 to 31%); step 3 (the real-mix profile: the saturated gather
step was GPU-bound, attention and gather 84% of GPU time); **step 4, the speed levers:**
- **D-025, decode attention that reads the blocks in place** (Triton, opt-in
  `--paged-attention-kernel`): correct in fp32 (50 of 50 identical to Hugging Face, preemptions and
  cache hits included); **its fixed bf16 gate failed by one near-tie** (0.1875 against 0.125) and
  stayed failed after the one allowed fix. **D-026** (post-hoc criteria, written before the run)
  then showed it is as accurate as the gather path in bf16 against fp32. Labelled diagnostic: the
  real-mix step 52% shorter, saturated throughput **1.55 times** the gather path's.
- **D-020, CUDA graphs on the kernel path** (opt-in `--cuda-graphs`): capture works, fp32 outputs
  are hash-identical to the eager kernel's; **its strict bf16 gate (identical tokens) failed**
  (padding changes the GEMM shape). **D-027** (post-hoc, written first) showed the graph path's
  bf16 accuracy equals the eager kernel's. Labelled diagnostic: a further **1.40 times**.
- Together about 2.1 times the gather path (13.97 to 28.98 req/s); against vLLM of an
  earlier session (only a rough comparison) the gap is about 2.1 times with vLLM at 32 sequences
  (59.6 req/s) but **at least about 2.85 times with vLLM at 64 sequences, the engine's own setting**
  (82.6 req/s, a lower bound; found by the second review, D-019 already had the figure). Quote these
  figures only with both facts: the strict gates failed, and the accuracy standards were chosen
  after the fact (D-025, D-020 entries).

**D-028 was measured on 2026-12-01: admission is about 40% of the step, so batched prefill is
D-029 (plan first, then build and test on the CPU).** **D-031 (same day): attention is 0.49 of the
decode step and a split-KV kernel is 2.68 times faster than the current one on the real mix, in isolation;
adopting it is D-034 (plan first).** **D-034 was built and run on 2026-12-02: accuracy criteria met and speed met at 1.126 times (1.064 to
1.202, four seeds paired); the decode step fell from 7.84 to 5.39 ms and admission is now 48% of the thread's
step, so D-029 is next (step 0 first).** Planned as: the order is
**D-034 first** (a small plumbing change, expected about 1.2 times), then **step 0 of D-029** (an offline
prefill cost curve that can end that plan), then the batched-prefill build; both change what D-030 would
measure, so D-030 waits for them.
The remaining order is in **Plan from here** below (it replaces the older order "then items 5, 6, 8, 7,
2, 9, 10").

## Plan from here (proposed 2026-11-24 evening after the second review; the owner confirms or changes it)

Aim: good results across the original breadth (engine, baselines, speed, router, paging,
deployment), with Docker and Kubernetes included, **without dragging on**. The second review
(`docs/second-review-2026-11-24.md`, tracker S2-1 to S2-18) is folded in. One item at a time inside
each phase; every experiment keeps the rule of a written plan before any code or run. Time boxes
are estimates, not promises.

1. **Phase 1, one machine session (about 1 hour of machine time, when the machine is available):**
   D-028 (amended to also run at 48 req/s offered, S2-6) and the D-027 rerun that records the
   graphs' replay counts (S2-8). Finish with the usual write-up, then decide D-029 from the
   admission share.
2. **Phase 2, no machine needed (about 1.5 days):**
   - **Credibility sweep (item 12):** push and get CI green (**done 2026-11-25**, CI green on `c7e416c`); write the
     commit id into every result manifest and environment capture (S2-11); find the cause of the
     gather arm's ConnectErrors from the existing records (S2-3); cut the README to a short summary
     with one table and the three caveats (S2-9); a one-page summary table at the top of
     `decisions.md` (S2-16, **done 2026-11-24**); the README cut to a short summary (S2-9, **done
     2026-11-24**); build and CPU-test a sensitive bf16 accuracy tool, KL or perplexity on
     real text against fp32 and Hugging Face bf16 (S2-7; **planned 2026-11-24 as D-033, criteria and
     predictions fixed; the tool `bench/kl_perplexity.py` and `deploy/gpu_d033.sh` were built and
     CPU-tested 2026-11-25; the run waits for a machine session (it can share D-028's)**); make the router's `/health` verify that at
     least one replica answers (it was optimistic until a request failed, found on `kind`): **done 2026-11-24**,
     with six tests; commit ids in results (S2-11): **done 2026-11-24** (env var, `COMMIT` file, Docker build
     argument; seven tests); the gather arm's ConnectError cause (S2-3): **done 2026-11-24**, in-flight
     requests peak at exactly 997 (a 1,024 open-file limit, not confirmed), `bench/inflight.py`; the kernel's
     steady-window gain is 1.43, not 1.55.
   - **Deployment (item 7), done offline 2026-11-24:** Dockerfiles for the engine server, the router and the load generator,
     and Kubernetes manifests (a Deployment with a GPU resource request, a Service, a router
     Deployment with the replicas as endpoints, config, probes on `/health`); validated offline
     with a manifest linter and a dry run, **marked untested on a cluster** unless a Docker host or
     a cluster is found.
3. **Phase 3, machine sessions (about 3 or 4):** **batched prefill (D-029) first if D-028 triggers
   it**, so that the next comparison measures the final engine; then the **matched vLLM comparison
   (item 11, D-030)**: same session, vLLM at 32 and 64 sequences, every system offered at least 1.5
   times its capacity, a load generator that is not the bottleneck, interleaved by seed, and a
   length-bucketed gather arm as a fairer own-baseline (S2-1, S2-2, S2-4, S2-5); then **D-023 what
   paging buys (item 8)** (S2-13); then **the router on real replicas (item 5, D-022)** with the
   replicas as processes on the one GPU (S2-14); the sensitive bf16 accuracy run on the tool from
   phase 2; the **kernel microbenchmark (item 13, D-031)**, GB/s against the card's peak and a
   comparison with PyTorch's own attention (and FlashInfer or flash-attn if they install), with
   split-KV and autotuning tried, only if time remains (S2-12).
4. **Phase 4, stretch:** the calibrated simulator (item 6, D-024) and generality on a second model
   or GPU class with real text (item 14, D-032) (S2-15).

**Cut line: after phase 3 the project is complete enough to present.** Phase 4 is done only if time
remains. If the machine stays unavailable, phase 2 can be done first.

| # | Planned item | Where it is decided | Status | What remains |
| ---: | --- | --- | --- | --- |
| 1 | Engine: paged KV cache, continuous batching with preemption, prefix cache, OpenAI-style server | D-002 to D-005 | **Done**, measured on one RTX 5090 | Stretch goals: chunked prefill (the fused paged-attention kernel is built, D-025, opt-in and unclaimed) |
| 2 | Baselines: Hugging Face static batching and vLLM | D-006, D-015 | **Done** (vLLM at defaults) | A stronger baseline than static batching; vLLM matching-features run (the eager control is in pass 5); a second GPU class |
| 3 | Benchmark harness and honest results: load generator, write-once results, determinism self-test, machine monitor | D-014 to D-016, D-019 | **Done** | Keep it current |
| 4 | Speed work, only after profiling | D-003, D-020, D-021, D-025, D-026, D-027, D-028, D-031, D-033, D-034 | **Current.** Kernel (D-025) and CUDA graphs (D-020) built and tested; strict gates failed in bf16, accuracy standards D-026, D-027 and the sensitive test D-033 met; diagnostics 1.55 then 1.40 times, about 2.1 times the gather path in total. **2026-12-01:** admission about 40% of the engine thread's step (D-028), attention 0.49 of the decode step and split-KV 2.68 times faster in isolation (D-031). **2026-12-02 (D-034):** the split-KV kernel is as accurate and **1.126 times faster at saturation** (four seeds paired); admission is now 48% of the step | **D-029 (batched prefill):** step 0 (an offline prefill cost curve, can end it), then the build; then the matched vLLM comparison (D-030) with the split-KV kernel |
| 5 | Router with prefix-cache-aware policies, validated on **real replicas** (the Phase 2 gate) | D-007, D-011, **D-022** | Built; compared only on a mock fleet. **Pre-registered (D-022, amendment 1); the real-backend option and `deploy/gpu_d022.sh` built and CPU-tested 2026-11-25; nothing measured** | Run D-022 on the machine (about one hour; item 8 of the outstanding runs) |
| 6 | One extension: a calibrated serving simulator (chosen) or speculative decoding (declined) | D-011, **D-024** | **Pre-registered (D-024); not started** | Measure step and prefill times, fit the timing model, validate on held-out cells |
| 7 | Deployment: Dockerfiles and Kubernetes manifests | STATUS, `deploy/README.md` | **Done 2026-11-24 except the GPU path**: three Dockerfiles (a CPU build of the engine image via a build argument), a no-GPU compose stack, Kubernetes base plus `kernel-graphs`, `mock` and `single-gpu` overlays, tests and a validation script; the images build, the compose stack runs with failover checked, and the `mock` overlay runs on a real `kind` cluster (service discovery, probes, security settings, self-healing, GPU Pending behavior all checked) | The GPU path stays untested until a container is run on a GPU machine; the router `/health` finding is fixed (see item 12) |
| 8 | What paging buys (raised by the independent review) | review, **D-023** | **Pre-registered (D-023); no run yet** | Run the block-size experiment at a binding memory budget |
| 9 | Review findings | `docs/independent-review-2026-11-24.md`, `docs/second-review-2026-11-24.md` | Tracked there | Follow their status tables |
| 10 | Cleanup of the shared benchmark machine | STATUS section 6, item 13 | Pending | Delete `~/pagedserve_work` after the last GPU work, and confirm the home directory is back to baseline |
| 11 | Matched same-session vLLM comparison (second review S2-1, S2-2, S2-4, S2-5) | second review, **D-030** | **Planned 2026-11-25; tools built and CPU-tested the same day** (arms E, G, V64, V32, VE; probe then 1.5 times capacity; a sharded generator, steady-window and in-flight metrics, the open-file limits recorded, `bench/matched_report.py`, `deploy/gpu_d030_a.sh` and `_b.sh`); **nothing run**; the optional length-bucketed gather arm is not built | vLLM at 32 and 64 sequences, every system offered at least 1.5 times capacity, a load generator that is not the bottleneck, a length-bucketed gather arm, **the open-file limit recorded and raised (`ulimit -n`) for every system** (the gather arm hit a 997-request ceiling), a steady-state window reported next to the whole-run figure; interleaved by seed in one session; after D-029 if that is triggered |
| 12 | Credibility sweep (S2-3, S2-7, S2-9, S2-10, S2-11, S2-16, S2-18) | second review | Not started; phase 2, no machine needed | Push and CI, commit ids in results, ConnectError cause, README cut, decision-log summary table, a sensitive bf16 accuracy tool (KL or perplexity) |
| 13 | Kernel microbenchmark (S2-12) | second review, **D-031** | **Run 2026-12-01**: attention 0.49 of the decode step; best split-KV 2.68 times the current kernel on the real mix (isolated); the split-KV kernel compiled and passed its gates first time | A comparison with a production kernel is still missing (FlashAttention's adapter failed against vLLM's module, FlashInfer would not import); adoption is D-034 |
| 14 | Generality on a second model or GPU class with real text (S2-15) | second review, **D-032 (to plan)** | Not planned yet; stretch, phase 4 | Repeat the kernel-plus-graphs comparison on one more model, EOS-terminated lengths |
