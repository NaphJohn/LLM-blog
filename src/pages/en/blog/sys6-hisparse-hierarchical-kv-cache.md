---
title: 'Inference Systems Infrastructure Notes (6): HiSparse Selection and Production Landing — Memory Tiering, Decision Criteria and Upstream Contributions for Long-Context Sparse-Attention Inference'
description: 'Sparse attention cuts the compute of long-context decoding down to top-k, yet serving stacks still keep the entire KV cache resident in GPU HBM, so memory runs out long before FLOPs do. Building on Stanford MAST HiSparse (arXiv:2608.07009), this post adds our production-grade measurements and architecture evolution on GLM-5.2 native DSA over 8xH200 (NVLink): a four-quadrant selection model over input-output ratio R, concurrency and prefix reuse; benchmarks across five typical workloads; three structural defects in the open-source implementation; three deep optimizations (admission capacity fix, shared-layer Index-K elision, Host-tier Unified Radix Cache prefix reuse); and eight core PRs submitted to upstream SGLang.'
pubDate: 2026-09-07
series: Inference Systems Infrastructure Notes
lang: en
altLang: zh
altHref: /blog/sys6-hisparse-hierarchical-kv-cache
layout: ../../../layouts/BlogPost.astro
---

> **Update note (2026-12)**: This post is a major upgrade over the September paper-reading version. It adds our end-to-end engineering practice on GLM-5.2 (native DSA) over 8xH200, a four-quadrant selection model, the three structural defects we located in the open-source implementation, three deep optimizations, and eight core PRs submitted to upstream SGLang.

## 0. The One-Line Thread

> **The earlier posts (sys3 / sys5) asked "how do we make KV smaller and read less of it"; this one tackles the half that is still too big even after shrinking — demoting GPU HBM from "where KV lives" to "a cache over KV." Beyond the mechanism, this post answers: when is it worth turning on, how to tune it once on, and what pitfalls remain in the open-source implementation.**

HiSparse (*Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management*, Stanford MAST Lab, arXiv:2608.07009, Aug 2026) makes a single argument: **if top-k sparse attention reads only k KV entries per step, why should HBM hold L_ctx of them?** Move the full KV history to host DRAM, keep a small fixed-size hot cache on the GPU, and add one fused CUDA kernel that does hit detection, LRU replacement and host-to-device fetch in a single launch — and you raise long-context concurrency while keeping the output **bit-for-bit identical, token by token**.

It is **merged into upstream SGLang**. On top of the mechanism, this post uses 8xH200 measurements and three upstream contributions to answer a more practical question: **HiSparse's payoff has clear physical boundaries — it is not for every workload.** Only when the input-output ratio R is small enough, concurrency truly exceeds the HBM saturation threshold, and prefix reuse is properly enabled does it deliver the 2.7x concurrency and 2.2x throughput leap.

---

## 1. The Core Problem in LLM Inference Today

### 1.1 Problem One: Single-Card HBM Capacity Lags Behind

Look at the hardware trajectory first. Single-GPU HBM capacity growth lags far behind the expansion of context length and concurrency demand:

| Generation | Per-GPU HBM capacity | Bandwidth | Time / status |
|---|---|---|---|
| B300 (Blackwell Ultra) | 288 GB HBM3e | ~8 TB/s | In production |
| Rubin (VR200 / R100) | 288 GB HBM4 (capacity flat) | ≈22 TB/s (≈2.8x) | 2026 |
| Rubin Ultra (VR300) | 1 TB HBM4e (4 die per package) | — | Planned 2027 H2, ~600 kW per rack |
| Feynman | Undisclosed | — | Planned 2028 |

Over the next one to two years, mainstream accelerator memory will stay at **288GB** — no order-of-magnitude jump — while concurrent requests and sequence length keep multiplying. Even if model architecture compresses per-token compute several-fold, as long as concurrency keeps growing, **the memory-capacity bottleneck reappears**.

### 1.2 Problem Two: The Memory Bottleneck of Sparse Attention

GLM-5.x and DeepSeek-V3.2 / V4-class models widely adopt **native sparse attention** (e.g. DeepSeek Sparse Attention, DSA): at each Decode step, a lightweight indexer scans all historical index keys and picks the most relevant top-k tokens for dense attention (measured on-device: GLM-5.1 / 5.2 use k=2048, DSv4-Flash uses 512, supporting up to 1M context).

This creates an obvious **compute-memory asymmetry**: attention FLOPs shrink sharply with top-k, but HBM usage does not. Because the current step cannot predict which past positions will be hit later, traditional deployments must keep the full KV Cache of the entire sequence resident in GPU HBM.

Public production traces from hyperscale clusters confirm how pervasive this is:

| Source | Production scale | Key measured data |
|---|---|---|
| Alibaba Cloud ASI (OSDI '26) | 155,410 GPUs, 6-month open-source trace | "GenAI inference is memory-bound, consuming 94% of GPU memory but only 5% of SM"; GenAI inference: **94% memory / 5% SM** |
| Microsoft M365 (arXiv 2610.22863) | 121M model calls, 4 production traces | Only **5.6%** of KV residency time is actual inference; a single P99 Deep Research session exceeds one H100's 80 GB HBM |

The conclusion is consistent: **compute sits idle while memory is exhausted first.**

---

## 2. HiSparse Positioning: Host Memory Absorbs In-Flight Active KV

### 2.1 The Core Conflict: Historical Prefix vs In-Flight Active KV

Across the lifetime of an LLM service there are two kinds of KV cache with entirely different lifecycles and latency budgets:

1. **Historical prefix KV** — static, fixed once Prefill finishes, only reused by later requests sharing the same prefix.
2. **In-flight active KV** — the dynamic working set being autoregressively decoded; every new token requires the attention of the current step computed over the entire history, on the most latency-critical path.

Their **latency budgets** differ by orders of magnitude, which decides why slow media like SSD cannot be used:

- **Prefill phase**: context is long (tens to hundreds of thousands of tokens), compute takes hundreds of milliseconds to seconds, so prefix loading has an extremely generous window — hundred-microsecond or even sub-millisecond persistent pools (NVMe SSD, distributed storage) suffice, fully hidden behind the compute pipeline.
- **Decode phase**: autoregressive decoding steps token by token, each step only 20~50ms. A synchronous wait on the critical path makes even hundred-microsecond media delay double the step time, destroying TPOT.

**Conclusion**: among existing physical storage, **host pinned DRAM with microsecond-level latency** is the only medium with TB-scale capacity that also fits the millisecond-level Decode swap-in budget.

### 2.2 The Breakthrough: Trading Host Memory for Concurrency

HiSparse's core idea is to **decouple in-flight KV storage from per-step attention**: on the Decode node, host DRAM holds the full in-flight sequences, while the GPU reserves only a small fixed-slot physical hot buffer per request (`device_buffer_size`, e.g. 4K~8K); each step, after the lightweight indexer picks top-k, the missed KV blocks are swapped into the GPU over PCIe on demand.

As the paper notes, the payoff comes from the **batch-size effect**: one extra microsecond-level H2D scheduling adds 2–3ms to a single request's step time, but by compressing per-request memory several-fold, the same GPU hosts 2.67–2.73x more in-flight requests and finally saturates otherwise-idle Tensor Cores — a multi-fold steady-state throughput gain.

This route is not NVIDIA-only: Huawei adapts the same mechanism on Ascend (arXiv:2609.37538), continuing upstream SGLang hardware-backend integration. This confirms that "offloading in-flight active KV to host pinned memory" has become a general evolution direction for long-context inference.

---

## 3. Mechanism Recap: Two-Level Hierarchy and the RESOLVE Kernel

HiSparse never touches model logic — it only changes **where KV records live**:

<div class="arch-fig">
<svg viewBox="0 0 680 400" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="HiSparse hierarchical KV cache: authoritative full copy in host DRAM, B-slot hot cache in GPU HBM, RESOLVE kernel fetches misses">
  <defs>
    <marker id="arrowEn" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L8,3 L0,6 Z" fill="#8B4513"/>
    </marker>
    <style>
      .host{fill:#eff6ff;stroke:#1d4ed8;stroke-width:1.5}
      .gpu{fill:#fff7ed;stroke:#c2410c;stroke-width:1.5}
      .kern{fill:#fef9c3;stroke:#a16207;stroke-width:1.5}
      .lab{font:600 13px -apple-system,'PingFang SC',sans-serif;fill:#1f2937}
      .sub{font:11px -apple-system,'PingFang SC',sans-serif;fill:#475569}
      .tiny{font:10px -apple-system,'PingFang SC',sans-serif;fill:#6b7280}
      .warn{font:600 11px -apple-system,'PingFang SC',sans-serif;fill:#b91c1c}
    </style>
  </defs>

  <rect x="30" y="20" width="280" height="86" rx="8" class="host"/>
  <text x="46" y="44" class="lab">(1) Host KV pool (Host DRAM, pinned)</text>
  <text x="46" y="64" class="sub">Authoritative full KV history per request, written at prefill</text>
  <text x="46" y="82" class="sub">Capacity tracks host memory, on the order of L_ctx</text>
  <text x="46" y="99" class="tiny">GLM-5.1 128K single request is about 13.09 GB: trivial for host RAM</text>

  <rect x="370" y="20" width="280" height="86" rx="8" class="gpu"/>
  <text x="386" y="44" class="lab">(2) GPU hot cache (HBM, fixed B slots)</text>
  <text x="386" y="64" class="sub">One per request-layer pair, B >= k, holds recently selected KV</text>
  <text x="386" y="82" class="sub">HBM usage = N_l x B x W_KV x s, decoupled from L_ctx</text>
  <text x="386" y="99" class="tiny">Up to 30x HBM savings for GLM-5.1 at 128K</text>

  <rect x="175" y="160" width="330" height="72" rx="8" class="kern"/>
  <text x="191" y="184" class="lab">(3) RESOLVE fused CUDA kernel (inside decode graph)</text>
  <text x="191" y="204" class="sub">Stage, Mark, Scan, Fetch, Publish in one launch</text>
  <text x="191" y="222" class="tiny">GPU threads pull KV from pinned host memory via ld.global.nc.v2.b64</text>

  <line x1="150" y1="106" x2="230" y2="158" stroke="#8B4513" stroke-width="1.6" marker-end="url(#arrowEn)"/>
  <text x="140" y="140" class="sub">miss fetch</text>
  <line x1="500" y1="160" x2="500" y2="110" stroke="#8B4513" stroke-width="1.6" marker-end="url(#arrowEn)"/>
  <text x="510" y="140" class="sub">write back / page table</text>

  <rect x="175" y="268" width="330" height="52" rx="8" class="gpu"/>
  <text x="191" y="290" class="lab">(4) Sparse attention kernel</text>
  <text x="191" y="308" class="sub">Receives physical device offsets and computes as usual, reading exactly what full residency would</text>
  <line x1="340" y1="232" x2="340" y2="266" stroke="#8B4513" stroke-width="1.6" marker-end="url(#arrowEn)"/>

  <text x="30" y="352" class="lab">Key invariant</text>
  <text x="30" y="372" class="sub">Only physical placement changes: no model or math change, so output is unchanged (exact)</text>
  <text x="30" y="390" class="warn">The one and only price: host-to-device IO bandwidth</text>
</svg>
<p class="cap">Figure 1: The two-level hierarchy. Host DRAM holds the authoritative copy; GPU HBM degrades into a hot cache managed by RESOLVE.</p>
</div>

Three components, three jobs: the **host KV pool** (sole authority), the **GPU hot cache** (B slots per request-layer pair, B ≥ k), and **metadata** (compact page tables plus LRU recency bits). Per-request HBM consumption becomes `HBM usage = N_l x B x W_KV x s`, and **L_ctx disappears** — that is what "decoupling decoding throughput from GPU memory capacity" means.

RESOLVE does Stage / Mark / Scan / Fetch / Publish in one launch. Its real contribution is **GPU-assisted IO**: GPU threads use vectorized non-coherent loads (`ld.global.nc.v2.b64`) to pull KV directly from pinned host memory, bypassing the long "CPU notices a fault, notifies, then copies" path, all inside the decode CUDA Graph.

Caches live on locality: consecutive steps **re-select many of the same tokens** (temporal locality), and measured GLM-5.1 (k=2048) miss rates are 30% at B=k, 13.4% at B=2k, 6.7% at B=4k — **B only needs a few multiples of k**. An even sharper trick is **exact layer-wise prefetching**: models like GLM-5.2 share indexer output across layer groups, so once an anchor layer fixes its selection, the system deterministically prefetches the shared layers' miss plans and overlaps the transfer with the current layer's compute, hiding about half of the remaining IO.

---

## 4. The Selection Model: Where HiSparse's Payoff Boundary Lies

> This is the most important section. HiSparse is not "turn it on and win" — its payoff is tightly bounded by three dimensions.

### 4.1 Constraint One: Input-Output Ratio R Caps the Cluster-Wide Gain (R ≤ 8 is the threshold)

HiSparse only acts on the Decode phase. The cluster-wide cost reduction is capped by Decode's share of total cluster resources, which is determined by the **input-output ratio R = input length / output length**:

| Typical workload | Input / output | R | Decode cost share | Cluster drop at k=1.63 | Cluster drop at k=3.0 | Assessment |
|---|---|---|---|---|---|---|
| Reasoning-model long thinking | 4K / 16K | 0.25 | 97.0% | 37.5% | 64.6% | Decode dominates, large gain |
| High-concurrency chat | 1K / 1K | 1.00 | 88.9% | 34.4% | 59.2% | Constrained by total sequence length |
| Low-latency long chat | 40K / 20K | 2.00 | 80.0% | 30.9% | 53.3% | Decode dominates, large gain |
| Agent / code generation | 32K / 8K | 4.00 | 66.6% | 25.8% | 44.4% | Needs prefix-reuse optimization |
| Knowledge-base / RAG QA | 8K / 1K | 8.00 | 49.9% | 19.3% | 33.3% | Cluster cost break-even point |
| Long-document single QA | 32K / 1K | 32.00 | 20.0% | 7.7% | 13.3% | Prefill dominates, capacity only |
| Long-summary batching | 60K / 0.5K | 120.00 | 6.2% | 2.4% | 4.2% | Prefill is 94% of cost, negligible gain |

**Core conclusion: only when R ≤ 8 does Decode exceed half of total cluster cost.** All SGLang-officially-verified benchmark points satisfy R ≤ 10; DeepSeek's open-source-week real production traffic is **R = 3.62** (608B input / 168B output tokens per day), squarely in the high-gain region, corresponding to roughly 45% cluster cost reduction.

### 4.2 Constraint Two: Running Concurrency Must Exceed the HBM Saturation Threshold

When concurrency is low and HBM alone holds all in-flight requests, enabling HiSparse cannot grow the batch size and only adds per-step H2D swap-in latency, causing a **19%~34% throughput inversion**.

Only when concurrency exceeds the native HBM limit does the traditional deployment stall or crash on memory exhaustion, while HiSparse scales stably via host memory, with its throughput advantage growing with concurrency. Measurements show the **payoff inflection on an 8xH200 node lands in the 60~96 concurrency range** for long-sequence workloads.

### 4.3 Constraint Three: Prefix Reuse and an Open-Source Defect

Multi-turn chat and Agent scenarios have massive cross-request shared prefixes (system prompts, long background documents). However, the open-source native HiSparse does not support Unified Radix Cache (`--disable-radix-cache`), and under PD separation it even blocks local prefix reuse on the Decode node.

Disabling prefix caching causes two severe losses: hit prefixes cannot be reused locally, so every request re-transmits the full prefix KV across machines; and each concurrent request keeps its own full copy in host memory, inflating a shared prefix that should be stored once into N copies, quickly exhausting host memory and cross-node RDMA bandwidth.

### 4.4 Four-Quadrant Decision for Native HiSparse

Combining the three constraints, the applicability of open-source native HiSparse divides into four quadrants:

| Quadrant | Condition | Recommendation |
|---|---|---|
| Quadrant 1 | R ≤ 8 + low shared prefix | The only first-choice region for the native version; long-thinking and independent long generation, 33%~65% cluster TCO cut, proceed directly |
| Quadrant 2 | R > 30 + low shared prefix | Decode nodes shrink to ~one third, but Prefill cost dominates; only as capacity top-up on large clusters with ≥ 2 Decode nodes |
| Quadrant 3 | High shared prefix (Agent / multi-turn) | Native version not applicable; after the Host-tier Radix mixed prefix tree in Section 7, this becomes the core-gain region |
| Quadrant 4 | Large R + high shared prefix, or low concurrency | None of the three conditions hold; do not enable HiSparse |

---

## 5. NVIDIA H200 Benchmark and Physical Laws

To validate native HiSparse's production behavior, we deployed **GLM-5.2-FP8** (SGLang v0.5.23) on two 8-card NVIDIA H200 nodes (SM90, 141GB HBM3e per card, 900GB/s NVLink, InfiniBand between nodes, 1P1D separation) and benchmarked five typical workloads.

The Decode nodes use **data-parallel attention** (`--enable-dp-attention --dp-size 8 --ep-size 8`) to eliminate redundant MLA KV replicas under tensor parallelism; attention backends are `dsa` / `flashmla_kv`.

### 5.1 Five Typical Workloads

| Workload | Concurrency gain | Throughput gain | Input / output | R | Peak length L+O | DSA max running BS | HiSparse max running BS | DSA steady throughput (tok/s) | HiSparse steady throughput (tok/s) | Bottleneck attribution |
|---|---|---|---|---|---|---|---|---|---|---|
| Agent / code | 2.73x | 2.19x (+119%) | 32K / 8K | 4.0 | 40,960 | 88 | 240 | 2,034 | 4,452 | Memory-saturated, throughput doubles |
| Long-context chat | 2.67x | 2.21x (+121%) | 40K / 20K | 2.0 | 61,440 | 72 | 192 | 1,684 | 3,724 | Memory-saturated, throughput doubles |
| Knowledge-base RAG | 1.06x | 1.00x | 8K / 1K | 8.0 | 9,216 | 79 | 84 | 1,813 | 1,817 | Prefill compute bound |
| High-concurrency chat | 1.00x | 0.99x | 1K / 1K | 1.0 | 2,048 | 256 | 256 | 5,252 | 5,199 | Memory not saturated |
| Reasoning long thinking | 1.00x | 0.96x | 4K / 16K | 0.25 | 20,480 | 256 | 256 | 5,161 | 4,965 | Memory not saturated |

In memory-saturated long-sequence scenarios, HiSparse lifts in-flight concurrency **2.67–2.73x** and steady throughput **2.19–2.21x (+119%–+121%)**; with 900GB/s NVLink masking the swap-in latency, TPOT degrades by only 1–2ms.

### 5.2 Key Findings: Performance Regularities

1. **Steady throughput**: for short/medium sequences (1K/1K, 4K/16K) the DSA and HiSparse curves nearly overlap, rising to ~5,200 tok/s; for long sequences (32K/8K, 40K/20K) they diverge past 60 concurrency — DSA caps at 2,034 / 1,684 tok/s on HBM exhaustion, while HiSparse climbs to 4,452 / 3,724 tok/s.
2. **Running concurrency**: DSA is truncated at 88 / 72 in-flight requests on 32K/8K and 40K/20K, the rest queueing; HiSparse extends to 240 / 192, freeing Tensor Core compute.
3. **TPOT**: from 8 to 256 concurrency, TPOT stays in 22–52ms, HiSparse adding only 1–2ms — 900GB/s NVLink masks the dynamic top-k swap-in latency.
4. **TTFT**: on long-input (8K/1K) workloads, even with Decode memory unsaturated, TTFT rises from 0.2s to 81s with concurrency due to Prefill chunk-compute queueing. **For R ≥ 8 long-input workloads, the bottleneck is Prefill compute, not Decode storage** — scale Prefill instances (e.g. 2P1D / 4P1D) instead.

---

## 6. Three Structural Defects in Native HiSparse

The benchmark, while confirming long-sequence concurrency potential, also exposed three key engineering defects in the open-source implementation:

| Defect | Root cause | Consequence |
|---|---|---|
| **Admission capacity miscalculated** | The scheduler treats the GPU physical hot-buffer size as the per-request limit | With the logical pool fully available, requests over 147K tokens are outright rejected |
| **Shared-topk layer memory waste** | 57 of GLM-5.2's 78 attention layers share the anchor layer's top-k index, yet the code still reserves unused index-K memory for all 57 | Each token's KV cell is needlessly inflated, reducing the number of tokens the same memory can hold and lowering the feasible decode batch size |
| **No prefix reuse in the host pool** | Unified Radix Cache is unsupported | Concurrent requests each keep a full prefix copy in host memory, growing linearly with request count and re-transmitting across nodes |

---

## 7. Three Deep Optimizations and Architecture Improvements

Targeting the three defects, we reworked the SGLang v0.5.23 core and landed three key optimizations.

### 7.1 Optimization One: Fixing the Decode Admission Capacity

Fixed the available-capacity evaluation in `managers/tp_worker.py` and `mem_cache/allocator/hisparse.py`. On a HiSparse Decode node, the full in-flight KV lives in host memory and the GPU only holds a fixed hot buffer, so **the true admission bound is the host logical-pool capacity (`max_token_pool_size`), not the device-side physical slot count**.

The fix aligns admission checks and per-request `max-new-tokens` estimation to the same logical-pool gate — the former exposes admission capacity as `max(kv_capacity, max_token_pool_size)`, and the latter lifts token capacity to the logical pool before estimating remaining tokens, avoiding the split of "admitted by the logical pool, then re-blocked by the physical-pool estimate"; the prefill/null path keeps the original logic since each prompt token occupies one physical device row. **This eliminates the wrongful rejection of ultra-long prompts.**

### 7.2 Optimization Two: Shared-Layer Index-K Elision

In DSA's IndexShare mode, the indexer produces index-K for top-k selection per layer, but only the anchor layer in a group actually runs the indexer — the rest reuse the anchor's top-k and never touch their own index-K. In GLM-5.2, **only 21 of 78 layers carry an indexer; the other 57 shared layers' index-K is logically always empty**. The original code still reserves index-K for all 78 layers, inflating every token's KV cell.

We therefore elide index-K for shared layers when building the KV pool: only indexer-carrying layers get index-K, and skip-topk layer buffers shrink to zero rows, returning the freed memory to the KV pool. The elision is strictly limited to HiSparse's PD decode engine; the single-engine, prefill, draft-worker, and NPU/tiered-cache paths keep full index-K.

This change does not touch the PD/RDMA protocol: zero-byte buffers are not registered as RDMA regions and the sender skips those layers, so the cross-node RDMA path remains fully backward-compatible with the existing PD handshake. After elision, **per-token device cost drops from 112,944 B to 67,800 B (−40.0%)**.

### 7.3 Optimization Three: HiSparse Shared-Prefix Unified Radix Cache (L2 Host Tier)

Optimization two cut per-row device cost to 67,800 B, enlarging token capacity 1.67x. But in the native design, the host pool and device slots are bound by a fixed ratio, so a 1.67x token-capacity increase also inflates pinned host memory (58.4→97.3 GB per card, ~0.78 TB for 8 cards), easily exhausting the host's physical memory. The root cause is that the native decode engine does not support Unified Radix Cache: each request stores its full sequence independently on the host, so a shared long prefix is received and stored repeatedly.

We therefore extend **host-only cache nodes and mixed addressing** in the Decode-side radix tree, keeping only a single host copy of a shared prefix across requests:

1. **Host-only node addressing and incremental transfer**: a new request first matches the Decode-local prefix tree and directly reuses the hit host slots; the match length is returned to Prefill, which only computes and RDMA-sends the unmatched suffix; before the first decode step, only the hit prefix's index-K is restored to the GPU slots while the latent KV stays in host shared slots.
2. **Decoupled radix-tree update timing**: the prompt prefix is hung onto the tree as soon as transfer completes (off the critical path, async with the GPU forward); decode incremental KV is committed in one batch at request end (cutting per-request lock acquisitions from tens of thousands to one).
3. **Independent host-pool sizing and retraction safety**: a `host token capacity` decouples host pool from the GPU pool product-binding; a slot-keyed resource ledger keeps reference counts consistent and lossless under retraction.

### 7.4 End-to-End Validation

On the same two 8xH200 nodes running GLM-5.2-FP8, we compared native HiSparse against the all-three-optimizations build under identical parameters (warming up with one same-prefix request before each timed round so the host prefix tree is in steady state).

**Per-token memory and KV-pool capacity** (`host_to_device_ratio = 6`):

| Build | Layers with index-K | Per-token device cost (r=6) | Measured device rows S (per rank) | 8-rank logical pool | Host pool mechanism |
|---|---|---|---|---|---|
| Native HiSparse | 78 | 51,168 + 78x132x6 = **112,944 B** | 190,272 | 9.13M tokens | Fixed S x r binding (58.42 GB/rank) |
| Optimized | 21 | 51,168 + 21x132x6 = **67,800 B** (−40.0%) | 316,992 (1.67x) | 15.22M tokens (1.67x) | Independent host_token_capacity + single-copy prefix tree |

**Four typical end-to-end workloads**:

| Scenario | Build | BS | Client throughput (tok/s) | Decode throughput (tok/s) | TPOT p50/p99 (ms) | TTFT p50/p99 (s) | Host pool usage | Analysis |
|---|---|---|---|---|---|---|---|---|
| S1: 262K ultra-long, full hit | Native | Rejected (0) | — | — | — | — | — | Admission misuses physical slots; single request trips length gate |
| | Optimized | 56 / 56 / 56 | 1,057 | 1,148 | 48.6 / 55.2 | 0.98 / 55.46* | 77.3 GB/rank | Logical-pool admission, 0 defer / 0 retract |
| S2: 172K ultra-long, full hit | Native | 48 / 48 / 44 | 874 | 976 | 45.2 / 48.9 | 13.45 / 46.28 | 87.1 GB/rank | No reuse, repeated 172K transfer, queue backlog |
| | Optimized | 80 / 80 / 80 | 1,538 (+76%) | 1,559 (+60%) | 51.2 / 56.3 | 1.14 (−92%) / 2.68 | 83.7 GB/rank | Only suffix transferred, TTFT p50 −92% |
| S3: 40K/20K multi-turn | Native | 144 / 144 / 144 | 2,742 | 2,742 | 52.5 / 52.8 | — | 95.5 GB/rank (89%) | 75% shared prefix stored 144x |
| | Optimized | 240 / 240 / 240 (+67%) | 4,202 (+53%) | 4,202 (+53%) | 56.8 / 57.5 | — | 61.2 GB/rank (−36%) | Single-copy prefix, host memory −36% |

**Summary**:

1. **Ultra-long prompts stably admitted**: in S1 the native build rejected a 262K request because admission misused the physical slot count (cap 190,266); after the fix, the 8xH200 node runs 56 concurrent requests at 1,148 tok/s Decode throughput.
2. **Same memory budget, +67% concurrency, +53%–60% throughput**: after −40.0% per-token memory, the 172K scenario went 48→80 concurrent and 40K/20K went 144→240, with steady throughput +60% / +53%; TPOT rises only 8%–13% naturally with batch size.
3. **Single-copy shared prefix**: in the 40K/20K (75% shared prefix) saturation test, native consumed 95.5 GB/rank at 144 concurrent, while the optimized build reuses one prefix copy and drops to 61.2 GB/rank (−36%) at 240 concurrent; 172K full-hit TTFT p50 fell from 13.45s to 1.14s (−92%).
4. **Zero overhead under non-saturation, zero retraction under saturation**: at online-like load (median ~95 concurrent) TPOT is identical before and after (p50 47.8ms vs 47.9ms, p99 49.4ms); all three saturation tests completed with no deferrals or retractions.

### 7.5 Correctness, Accuracy and Retraction Stability

- **Unit and regression tests**: 1,117 sub-items over capacity bounds, addressing, retraction and reference counting, all passed (0 failures);
- **Greedy equivalence**: on 32 groups of 282K ultra-long prompts (temperature=0), output tokens match the dense baseline character-for-character (100%);
- **Standard accuracy**: GSM8K (200 questions, 5-shot, end-to-end PD) shows no degradation;
- **Extreme retraction**: 64 concurrent x (12K input + 8K output) filling host memory to trigger retraction, 64 requests 100% delivered (over 510K tokens generated);
- **Memory probe**: after ~10K LRU evictions, 80 client aborts and 1.05M buffer rows scanned — 0 byte inconsistency, 0 slot leaks, 0 double frees.

---

## 8. Upstream SGLang Contributions

We submitted 8 core PRs to upstream SGLang, several now in the official core-performance tracker (#51550) and cited by the Q4 roadmap (#43699 / #43098):

| PR | Module | Status | Core work | Verified gain |
|---|---|---|---|---|
| #33075 | dsa_backend | Merged (tracked #51550) | Unlock the DSA backend on SM120/SM121; admit flashinfer_sparse_mla | Unlocks FP8 HiSparse on SM120 (RTX PRO 6000/5500/5090) |
| #47221 | dsa_index_k | Maintainer approved | Elide shared-layer index-K; per-token 154KB to 78KB | Device pool 1.954x; concurrency 15→30, throughput +34.0% |
| #49326 | host_radix_cache | Roadmap #43098 | Share prompt prefix to the Decode Host-tier (L2) RadixCache | Full-hit concurrency 7→13 (+86%), throughput +64%, TTFT p50 −84% |
| #36331 | pipeline_parallel | Tracked #51550 | Fix pipeline-parallel layer-index overflow; local_layer_id | TP4/PP2 KV capacity 1.85x, throughput 1.58x |
| #51559 | nixl_host_transfer | Q4 roadmap #43699 | NIXL backend: Prefill writes directly to Decode host pinned memory | Cross-node RDMA direct write to Decode host pool + safe release |
| #37617 | jit/csrc/hisparse | In review | Fix non-64B-stride planned-copy collapse; 16B-aligned reads | Single planned-copy 1578us to 127.2us |
| #34847 | kernel_grid | In review | Fix fixed-grid prefetch replay bottleneck; grid=num_reqs | Eliminates high-concurrency prefetch inversion |
| #50075 | scheduler_admission | Open | Decode admission by host logical pool, not physical slots | Removes ultra-long scheduling mis-blocking |

---

## 9. Summary and Roadmap

### 9.1 Landing on a domestic platform (high-level results)

> One line: **the same idea — KV lives in host memory while the device keeps only a hot buffer — holds on a domestic accelerator too; the gain still comes from capacity, not from step time.**

We reproduced it on a domestic heterogeneous accelerator platform with the same sparse-decoding stack. Conclusions only, no implementation detail:

- **Throughput**: steady-state throughput improves **38%–106%** on long-context, high-concurrency workloads, and roughly **+60%** end to end with PD disaggregation.
- **Concurrency**: in-flight requests per card rise from **5–6 to 21–22** — that is the real multiplier behind the throughput gain.
- **Cost**: per-request TPOT rises about **83%–94%**. Every step pays one extra host-to-device swap-in sitting on the critical path; you are trading per-token latency for requests in flight.
- **The boundaries do not move**: right after enabling, before capacity is filled, it is a **net loss** (measured 22% below the baseline at one point), and it only overtakes once capacity and scheduling are fixed; when the context fits in HBM, it is not worth enabling either.

So the cross-platform conclusion is identical: **the ceiling is set by the HBM capacity constraint, not by the vendor**; what changes between platforms is only how the swap-in path is implemented and how much room it leaves for tuning.

### 9.2 Roadmap

Toward scaled production and heterogeneous hardware, the roadmap is:

| Dimension | Core work | Key actions | Timeline |
|---|---|---|---|
| Domestic platform deepening | Multi-generation domestic accelerator coverage | swap-in transfer averaging under chip topology and PCIe, hot-buffer tuning, transfer-operator and indexer pipelining; zero-intrusion integration via the Unified Radix Cache extension point | 2026 Q4 ~ 2027 Q1 |
| Upstream PR closure | Core optimizations merged to main | Merge #47221; close #37617 / #34847 / #50075; land #49326 and #51559 with #43098 / #43699 | 2026 Q4 ~ 2027 Q1 |
| Full-chain storage substrate | Prefill and Decode tiered-cache fusion | Prefill-tier prefix cache to cut TTFT recompute; Decode HiSparse + Host-tier Radix to carry in-flight context with incremental transfer | 2027 Q2 |
| Multi-node routing | Prefix-aware routing | Hash-based dispatch of same-prompt / long-background requests to fixed Decode nodes, maximizing per-node Radix-tree hit rate | 2027 Q3 |

---

## 10. The One-Line Thread, Completed

Stack sys3, sys5 and this post together and the KV story is whole:

> **MLA makes each token store smaller; NSA / DSA / Quest read only the important k entries; CSA compresses tokens first and then does sparse reads; HCA compresses very long history into a short summary and reads all of it — while HiCache and HiSparse answer a different question: once KV exists, which tier of the memory hierarchy should hold it?**

One more distinction: **HiCache** asks "should KV sit on GPU, CPU, or lower tiers" (a storage-tier question); **HiSparse** asks "under sparse decoding, how much must actually be resident on the GPU" (making the capacity bill scale with k rather than L_ctx). This post adds the landing criteria: **R ≤ 8 + concurrency past the threshold + prefix reuse enabled** — all three in place, and HiSparse is the right tool.

---

## 11. Links to Earlier Posts

- **Full KV compression landscape (MHA to HiCache)** — see [`sys5-attention-evolution-kvcache`](/blog/sys5-attention-evolution-kvcache)
- **MSA / CSA / HCA: three attention redesign routes** — see [`sys3-attention-evolution`](/blog/sys3-attention-evolution)
- **HiCache and the NUMA x PCIe x NIC data path** — see [`sys1-pcie-numa-nic-hicache`](/blog/sys1-pcie-numa-nic-hicache)
- **SGLang internals (prefix reuse and throughput optimization)** — see [`fw3-sglang-internals`](/blog/fw3-sglang-internals)
- **HiCache / Mooncake KV reuse and compositional correctness** — see [`tr2-vllm-sglang-20260807`](/blog/tr2-vllm-sglang-20260807)

---

## Appendix: Joint Team and References

The production practice in this post was jointly created by the following teams:

**Hybrid Cloud Dept. · High-Performance Interconnect R&D Group / Fundamental Product R&D Group**

- **Focus**: architecture evolution and engineering of distributed LLM inference systems — long-context tiered caching, PD-separation scheduling, cross-node communication protocol optimization.
- **Roles**: overall HiSparse pre-research and landing; the four-quadrant selection model over R, concurrency and prefix reuse; the NIXL Prefill-to-Decode host pinned memory direct-transfer design.

**Systems Dept. · Intelligent Interconnect Group**

- **Focus**: AI infrastructure hardware architecture and HPC cluster interconnect — NVLink / PCIe / RDMA topology analysis and communication optimization, operator micro-architecture tuning and memory-tier design around long-context sparse-attention (DSA) inference.
- **Roles**: 8xH200 end-to-end benchmark across five workloads; Shared-Prefix Unified Radix Cache (L2) and shared-layer Index-K elision; non-64B-stride access refactor and dynamic prefetch-grid optimization.

**Joint members**: Miao Mao, Bo Xueting, Zhou Xingjie, Xia Wei, Zhang Yuan, Zhai Anran, Peng Maokun. Reach out to Miao Mao and Zhang Yuan for discussion.

**Skill tags**: LLM inference optimization | Sparse attention (DSA) | HiSparse tiered cache | Unified Radix Cache prefix reuse (L2) | PD-separation scheduling | SGLang | NVLink / RDMA

### References

**Papers**: HiSparse (arXiv:2608.07009); Alibaba Cloud ASI cluster trace (OSDI '26, open source); Microsoft M365 production trace (arXiv:2610.22863); Huawei AVSG (arXiv:2609.37538).

**SGLang upstream**: HiSparse official docs and tech blog (2026-04-10); DeepSeek-V4 Day-0 blog (2026-04-25); tracker Issue #51550; Q4 PD-separation roadmap #43699; smart-cache-scheduling roadmap #43098.

**Hardware**: NVIDIA Rubin architecture summary (2026-11); Rubin Ultra 1TB HBM4e tray and official roadmap.

> The first half of this post is a close reading and engineering interpretation of the paper; the second half is the team's production landing practice on GLM-5.2 + H200. Data comes from the paper, its alphaxiv reading page and the team's measurements. This is not technical-selection or investment advice.
