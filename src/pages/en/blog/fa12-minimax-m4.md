---
title: "Frontier Architecture Decoding Notes (12): MiniMax M4 — MSA2 + MFlashKV in a 2.74T Trillion-MoE, Co-Designing Architecture and Systems to Cut HBM Dependence"
description: "Continuing from fa3 and fa10, another MiniMax teardown. M4 is not another parameter-stack; it binds model architecture (MSA2 four-part sparse attention), the KV cache system (MFlashKV offloading to SSD), RL training (MOPD multi-teacher distillation) and heterogeneous chips (Huawei Ascend 950DT) into one model-system co-design whose goal is cutting HBM dependence. Official figures: per-token KV cache down 4x, prefill up 4.48x, decode up 8x, and at 100 TPS output speed on the 950DT it delivers 3x the throughput of Kimi K3.1 on GB300 despite only 50 percent of the HBM and 13 percent of the compute. With three hand-drawn SVG diagrams, a comparison against HiCache and Mooncake, and the weight release status."
pubDate: 2026-12-04
series: Frontier Architecture Decoding Notes
lang: en
altLang: zh
altHref: /blog/fa12-minimax-m4
layout: ../../../layouts/BlogPost.astro
---

## 0. Why Watch M4

fa3 tore apart the M2.7 to M3 "leap of sparse attention," and fa10 tore apart M3 to M3.1-Flash "sparsified end to end, structure left alone." On 2026-12-03, MiniMax released the M4 technical report (a 78-page PDF, with the GitHub repo and the official blog going live together): **2.74T total parameters, 66B active per token, 1M context**, a natively multimodal MoE.

If you look only at the parameter count, M4 is just another scale-up from 428B to 2.74T. But the real effort this time is not in the parameters; it is in the sentence the report opens with:

> To mitigate HBM capacity constraints across diverse hardware, we introduce MiniMax Sparse Attention 2 (MSA2) alongside MFlashKV, enabling runtime KV caches to be offloaded directly to SSDs without compromising latency.

In plain terms: **HBM capacity is the number-one constraint on "fully utilizing compute"** (especially when domestic chips have relatively limited HBM), so the core move of M4 is pushing the KV cache onto SSDs without letting latency collapse. This is co-design — architecture and system shaped together — rather than "train the model first, then figure out deployment."

For anyone tracking SGLang HiCache / Mooncake / KV-cache tiering, this is the official answer to "what if a vendor itself ships KV offloading to SSD." That is why it earns its own post.

## 1. One Sentence

**The biggest technical value of M4 is not 2.74T parameters; it is folding four things into one optimization target: model architecture (MSA2), the KV cache (MFlashKV), reinforcement learning (MOPD), and heterogeneous chips (Ascend / T-Head).** All four lines point at one goal — **cut dependence on HBM capacity so a huge MoE can fully use non-NVIDIA silicon.**

<div class="fig">
<svg viewBox="0 0 680 320" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="The four technical threads of MiniMax M4 circling one shared goal of cutting HBM dependence">
  <defs>
    <marker id="m4a" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">Four technical threads of M4, circling one center: cutting HBM dependence</text>

  <rect x="250" y="120" width="180" height="76" rx="12" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.4"/>
  <text x="340" y="148" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#633806">Cut HBM dependence</text>
  <text x="340" y="168" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#854F0B">fully use non-NVIDIA compute</text>

  <rect x="40" y="40" width="220" height="56" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="150" y="60" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">Architecture · MSA2</text>
  <text x="150" y="80" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">sparse attention · KV down 4x per token</text>
  <line x1="150" y1="96" x2="280" y2="122" stroke="#185FA5" stroke-width="1.4" marker-end="url(#m4a)"/>

  <rect x="420" y="40" width="220" height="56" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="530" y="60" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">KV system · MFlashKV</text>
  <text x="530" y="80" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">KV to SSD · lookahead async load</text>
  <line x1="530" y1="96" x2="400" y2="122" stroke="#185FA5" stroke-width="1.4" marker-end="url(#m4a)"/>

  <rect x="40" y="224" width="220" height="56" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="150" y="244" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">Training · MOPD</text>
  <text x="150" y="264" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">28 domain experts · merged by distillation</text>
  <line x1="150" y1="224" x2="280" y2="196" stroke="#0F6E56" stroke-width="1.4" marker-end="url(#m4a)"/>

  <rect x="420" y="224" width="220" height="56" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="530" y="244" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">Hetero chips · Ascend 950DT</text>
  <text x="530" y="264" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">3x GB300 Kimi K3.1 at 100 TPS</text>
  <line x1="530" y1="224" x2="400" y2="196" stroke="#0F6E56" stroke-width="1.4" marker-end="url(#m4a)"/>
</svg>
<p class="cap">Fig. 1: The four threads of M4 — MSA2 (model), MFlashKV (KV system), MOPD (training), Ascend 950DT (chips) — all circle one center: cutting HBM dependence and pushing compute utilization to the power wall on non-NVIDIA silicon.</p>
</div>

The table below is a quick principle scan of the five optimizations — keep each one's one-line principle and what it saves in mind; sections 3-6 then unpack the mechanics one by one.

| Optimization | One-line principle | What it saves |
|---|---|---|
| **MSA2 sparse attention** | turn "each token attends to all history" into "only the index-selected critical blocks"; store, compute and index all shrink | KV footprint + attention compute |
| **MFlashKV tiered KV** | hot KV stays in HBM, cold KV goes to SSD; lookahead prediction hides the slow reads | HBM KV occupancy |
| **MOPD multi-teacher distillation** | train 28 domain specialists divide-and-conquer, then distill them into one | RL training compute + stability |
| **CISPO clip the IS weight** | clip the weight, not the token, keeping critical-turn-word gradients (full mechanism in <a href="/LLM-blog/blog/rl2-cispo">rl2</a>) | training efficiency (~2x) |
| **Heterogeneous chip adaptation** | model-side HBM savings compensate chip-side HBM / compute shortage | less reliance on NVIDIA |

These five land on the same point the report opens with — model-system co-design: **subtract the two scarce resources, HBM and compute, from four directions at once — model architecture, KV system, training algorithm, and chip adaptation** — to end up with a huge MoE that can fully use non-NVIDIA silicon.

## 2. Specs: Parameters Grew, but Active Parameters Grew 2.8x Too

The basics first, official figures:

| Item | MiniMax-M4 |
|---|---|
| Total parameters | **2.74T** |
| Active parameters per token | **66B** |
| Context length | **1M** |
| Architecture | natively multimodal MoE |
| Attention layers | **68 layers, all MSA2** |
| Attention mechanism | MSA2 (MiniMax Sparse Attention 2) |
| KV cache system | MFlashKV |
| RL expert domains | 28 |
| RL compute | ~20% of pre-training compute |

Against M3.1-Flash:

| Metric | M3.1-Flash | M4 |
|---|---|---|
| Total parameters | 428B | 2.74T |
| Active parameters | 23B | 66B |
| Context | 1M | 1M |

**An easy point to miss: M4 did not just multiply the expert count — the active parameters rose from 23B to 66B (about 2.8x).** So the "compute actually paid per token" also grew; you cannot read it as simply "bigger and sparser." The KV savings from MSA2 / MFlashKV now have to feed a thicker per-token computation.

The API pricing is worth noting too: $0.80 / M input, $3.10 / M output, $0.05 / M cached input — cache hits are dirt cheap, which is the commercial mirror of MFlashKV's "hot KV stays resident" design.

## 3. Innovation One: MSA2 Sparse Attention, Four Parts

All 68 attention layers of M4 use MSA2. This is the second generation after M3's MSA (Indexer block selection + block-sparse GQA). The official account splits it into four designs:

1. **KV-sharing Multi-Query Attention**: multiple query heads share KV, cutting KV cache storage at the source;
2. **Fine-grained Block-Sparse Attention**: sparse attention over finer-grained blocks;
3. **Compressed Multi-Head Indexing**: compressing the multi-head index to cut index storage and compute;
4. **Two-layer Lookahead Index Prediction**: predicting the KV blocks needed by the next two layers in advance.

<div class="fig">
<svg viewBox="0 0 680 340" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="The four technical parts of MSA2 chained into one closed loop">
  <defs>
    <marker id="m4b" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">MSA2 four parts: a closed loop from saving KV to fetching KV early</text>

  <rect x="40" y="60" width="130" height="92" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="105" y="82" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">1. KV-sharing MQA</text>
  <text x="105" y="104" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">many Q heads share KV</text>
  <text x="105" y="122" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">compress KV at source</text>
  <line x1="174" y1="106" x2="198" y2="106" stroke="#185FA5" stroke-width="1.5" marker-end="url(#m4b)"/>

  <rect x="202" y="60" width="130" height="92" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="267" y="82" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">2. Block-Sparse</text>
  <text x="267" y="104" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">fine-grained blocks</text>
  <text x="267" y="122" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">compute selected only</text>
  <line x1="336" y1="106" x2="360" y2="106" stroke="#185FA5" stroke-width="1.5" marker-end="url(#m4b)"/>

  <rect x="364" y="60" width="130" height="92" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="429" y="82" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">3. Compressed index</text>
  <text x="429" y="104" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">compress multi-head index</text>
  <text x="429" y="122" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">cut index storage</text>
  <line x1="498" y1="106" x2="522" y2="106" stroke="#185FA5" stroke-width="1.5" marker-end="url(#m4b)"/>

  <rect x="526" y="60" width="114" height="92" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="583" y="82" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">4. Lookahead</text>
  <text x="583" y="104" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">predict next two</text>
  <text x="583" y="122" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">layer KV blocks</text>

  <line x1="340" y1="156" x2="340" y2="190" stroke="#888780" stroke-width="1.5" marker-end="url(#m4b)"/>

  <rect x="40" y="196" width="600" height="56" rx="12" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="340" y="216" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#444441">Official: per-token KV cache down 4x · prefill up 4.48x · decode up 8x</text>
  <text x="340" y="238" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#5F5E5A">all "versus the previous sparse attention," not valid for every hardware and batch size</text>
</svg>
<p class="cap">Fig. 2: The four parts of MSA2 form a loop — 1 saves KV at the source (KV-sharing MQA), 2 computes only the important blocks (block-sparse), 3 cuts the index overhead, 4 predicts and pre-loads the blocks the next two layers need. The first three compress storage; the fourth hides fetching.</p>
</div>

### The first three "save KV"; the fourth "hides fetching KV"

- **KV-sharing MQA** is the base of 1: the KV head count is itself a multiplier on KV cache size, so compressing it is what makes the sparsity and the index worthwhile;
- **Block-Sparse + compressed indexing** decide "which positions attention computes" and "how much memory the metadata about those positions itself costs";
- **Lookahead** is the turning point — it saves no KV, but **hides "fetching KV" inside the previous layer's compute time**. This is exactly the premise that lets M4 push KV into SSD: once you can predict two layers ahead which block the next layer reads, SSD latency can be covered by computation.

Read the performance numbers carefully: **per-token KV cache down 4x, prefill throughput up 4.48x, decode throughput up 8x** are all "versus the previous generation of sparse attention (M3's MSA)," **not a blanket claim for every hardware and batch size.** Their meaning is directional — MSA2's KV overhead really did come down a lot — not an acceleration ratio you can paste anywhere.

### MSA2 vs MSA: the four changes, item by item

The four components above say *what* was done. What is worth memorizing is *which parameters changed* — because every bit of MSA2's gain over MSA can be reverse-engineered from four concrete numbers:

| Dimension | MSA (M3 era) | MSA2 (M4) | Multiplier |
|---|---|---|---|
| **KV structure** | conventional multi-head KV, each head cached separately | 128 Query Heads share **1** KV Head, single head at **256 dims** | per-token KV footprint **down 4x** |
| **Positional encoding** | RoPE applied to all dims | RoPE only on the **first 64 dims**; Value takes the **last 192 non-rotated dims** | KV footprint unchanged |
| **Block granularity** | 128 tokens per block, 16 blocks selected | **16 tokens per block**, **128** blocks selected | granularity **8x finer**, budget constant at 2048 tokens |
| **Index compression** | more index heads, index keys uncompressed | **16 Index Query Heads + 1 Index Key Head**; 4 consecutive index keys compressed into 1 representative vector | index compute / cache **down 4x** |
| **Index timing** | computed on the fly in the current layer | layer n's index is computed after the **n−2 layer's** attention, before its MoE | latency hidden |

**Item 1 hides a real fork in the road: why the Value carries no RoPE.**

In MSA2's cache, each token stores only **one 256-dim vector** $c_i$ per layer, serving simultaneously as key and value — that is where the shared-KV savings come from. But this creates a problem: if the value reuses the fully rotated key, the attention output ends up carrying absolute position information.

DeepSeek-V4 solves it by applying a **reverse rotation** (VO-RoPE) to the output to cancel it out. MiniMax points out that this does not hold at low precision: reverse rotation cancels exactly only in exact arithmetic, and when the intermediate representation is stored in BF16 / FP8, rotation produces **irreversible rounding error** on the outlier channels inside — the error is rounded first and cancelled second, so the information is already gone.

MSA2 therefore splits $c_i$ into a rotated segment and a non-rotated segment:

```text
c_i = [c_i^R ; c_i^N]          # split into two segments
k_i = [R_i · c_i^R ; c_i^N]    # key: first 64 dims rotated, last 192 as-is
v_i = c_i^N                    # value: takes only the last 192 (non-rotated)
```

where $d=256$ and $d_R=64$. **The key is still the full 256 dims**, so expressiveness does not drop and KV footprint does not grow; the price is that the value gives up those 64 dims, buying a clean escape from the numerical trap of reverse rotation. It is a textbook "trade a little expressiveness for numerical stability" call.

**The real driver behind item 2 is not precision — it is the SSD page size.** The block shrank from 128 tokens to 16, ostensibly because "finer blocks select more precisely," but the hard constraint comes from MFlashKV in the next section:

```text
16 tokens x 256 dims x 8 bit = 4096 Byte = 4 KiB
                                          ^
                                  exactly one SSD physical page
```

This is **model architecture changing to fit the physical spec of the storage medium**, not a pure algorithmic optimization — section 4 unpacks it.

**Item 4 is not just about saving compute either.** Computing the index two layers ahead manufactures a time window spanning "two MoE blocks plus one attention block" — and that window is the **only** place MFlashKV's asynchronous SSD reads can fit. Without lookahead, SSD read latency lands directly on the decode critical path.

The four official micro-benchmark numbers (sparse-attention core operator only):

| Scenario | MSA2 throughput vs MSA |
|---|---|
| BF16 forward | **3.98x** |
| BF16 backward | **1.54x** |
| FP8 prefill | **4.48x** |
| FP8 decode | **8x** |

Backward gaining only 1.54x is reasonable — what is saved is mostly KV reads and forward sparse compute, and the backward gradient path does not benefit proportionally. It also shows MSA2's gain structure is **clearly inference-biased** (decode at 8x is the highest), consistent with M4's overall design intent of "inference efficiency feeding RL rollout."

## 4. Innovation Two: MFlashKV, KV Cache Offloaded to SSD

Traditionally the KV cache lives entirely in HBM / GPU memory, so long context slams straight into the HBM capacity wall. MFlashKV tiers the runtime KV cache:

- **HBM**: keeps only hot KV blocks + the index;
- **SSD**: holds most of the historical KV cache (cold data);
- **Lookahead**: predicts the blocks the next layer reads and loads them asynchronously during the current layer's computation.

<div class="fig">
<svg viewBox="0 0 680 340" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Comparison of the traditional KV cache and the MFlashKV tiered KV cache">
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">Traditional KV cache vs MFlashKV tiered KV cache</text>

  <rect x="30" y="48" width="300" height="260" rx="12" fill="#FBEAF0" stroke="#993556" stroke-width="1.2"/>
  <text x="180" y="70" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#72243E">Traditional: all KV in HBM</text>
  <rect x="50" y="86" width="260" height="150" rx="10" fill="#F5CDDC" stroke="#993556" stroke-width="1.2"/>
  <text x="180" y="118" text-anchor="middle" dominant-baseline="central" font-size="12" font-weight="700" fill="#72243E">HBM / GPU memory</text>
  <text x="180" y="142" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">the entire KV cache</text>
  <text x="180" y="162" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">fills up under long context</text>
  <text x="180" y="182" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">capacity = hard ceiling</text>
  <rect x="50" y="250" width="260" height="44" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="180" y="272" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#444441">compute unit reads KV directly</text>

  <rect x="350" y="48" width="300" height="260" rx="12" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="500" y="70" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">MFlashKV: HBM + SSD tiering</text>
  <rect x="370" y="86" width="260" height="90" rx="10" fill="#9FE1CB" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="500" y="108" text-anchor="middle" dominant-baseline="central" font-size="12" font-weight="700" fill="#085041">HBM</text>
  <text x="500" y="128" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#085041">hot KV blocks + index</text>
  <text x="500" y="148" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#085041">lookahead predict + async load</text>
  <rect x="370" y="190" width="260" height="90" rx="10" fill="#C7B8F0" stroke="#534AB7" stroke-width="1.2"/>
  <text x="500" y="212" text-anchor="middle" dominant-baseline="central" font-size="12" font-weight="700" fill="#3C3489">SSD</text>
  <text x="500" y="232" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">most of the KV cache (cold)</text>
  <text x="500" y="252" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">read ahead when needed</text>
  <line x1="500" y1="176" x2="500" y2="190" stroke="#0F6E56" stroke-width="1.5" stroke-dasharray="4 3"/>
</svg>
<p class="cap">Fig. 3: The traditional setup stuffs all KV into HBM (capacity is a hard ceiling); MFlashKV offloads most KV to SSD, keeps only hot blocks + the index in HBM, and uses lookahead to pre-fetch the next layer's blocks during the previous layer's compute, hiding SSD latency.</p>
</div>

### Why it matters: it is not the same thing as HiCache or Mooncake

MFlashKV will immediately remind you of three things covered in the sys series, but their points of attack differ:

| Tech | Core idea | Relation to MFlashKV |
|---|---|---|
| SGLang HiCache (sys10 / sys11) | KV cache tiering and migration (HBM ↔ host) | same "tiered KV" family, different media and trigger |
| LMCache / Mooncake (sys12) | external storage, reuse, distributed transfer | geared to cross-request reuse; MFlashKV targets single-request long context |
| MFlashKV | SSD KV storage + prediction + async load for MSA2 | deeply coupled to the sparse access pattern |

The key conclusion: **MFlashKV is not "HiCache with the storage medium swapped to SSD."** Its core is not "how much can you store" but "predict which block you will read next and hide the load latency inside compute." That ability comes from MSA2's lookahead index prediction — the sparse-attention index is precisely the ready-made signal for "which KV the next layer should read." So MFlashKV and MSA2 are a **paired design**; if you strip MFlashKV out as an ordinary external KV backend, you lose the predict-prefetch synergy.

### Two engineering details behind "no extra overhead"

**① How read amplification is eliminated: aligning block size to the SSD physical page.**

Earlier we saw MSA2 cut blocks from 128 tokens to 16. The real reason is here:

```text
1 block = 16 tokens x 256 dims x 8 bit = 4096 Byte = 4 KiB
                                          ^
                                  exactly one SSD physical page
```

Keep MSA's 128-token blocks and one block is 32 KiB, spanning 8 physical pages; reading that block from SSD drags all 8 pages into memory, and most of those tokens are useless for the segment — that is **read amplification**. A 16-token block reads exactly one page, not a byte more.

It also explains why MSA2 raised the selected-block count from 16 to 128: blocks are 8x finer, so covering the same information needs more blocks, but **the per-attention budget stays 2048 tokens (128 x 16) and the compute is unchanged**. It is a "trade index overhead for storage friendliness" swap — and the 4x index compression on the index side (section 3, item 4) pushes that cost right back down.

**② Async I/O bypasses the CPU: the two-kernel design.**

Traditional offload runs "GPU misses a page → notify CPU → CPU issues I/O → CPU polls and waits → GPU resumes," occupying the CPU the whole way and polling repeatedly. MFlashKV splits it into two GPU-driven kernels:

| Kernel | Responsibility |
|---|---|
| **Submit kernel** | once the missing block ID is confirmed, fires a 4 KiB-aligned read request and exits without waiting |
| **Complete kernel** | checks whether the data is ready before the target layer starts |
| **Lookahead** | supplies two layers of compute time as the window for those two kernels to hand off |

The CPU never intervenes per operation and never polls residently. Disk latency is covered by the previous layer's matmuls (two MoE blocks plus one attention block), which is why the official claim of "substantially reducing HBM usage without introducing extra overhead" holds.

**③ A boundary that must be drawn: what is offloaded is KV, not weights.**

MFlashKV offloads the **runtime KV cache**, not model weights. The 2.74T parameters still have to sit in HBM, sharded by expert parallelism / tensor parallelism. It solves "KV gets too long at million-token context," not "the model is too big to fit" — two things that get conflated constantly.

One implicit cost worth recording: an 8-bit cache means dequantization on read-back, extra work inside the operator. But against the HBM capacity saved — and the **concurrent request count** that buys — the trade is worth it, especially on domestic chips with half the GB300's HBM, where capacity is itself the tightest constraint.

## 5. Innovation Three: MOPD, Scale-out Then Scale-in RL Training

M4's RL follows a "spread out, then pull back in" route:

- **Scale-out**: train across multiple clusters in parallel, collaborate with domain experts, and train **28 domain-specialized models**, each reinforced with RL;
- **Scale-in**: merge the 28 specialists into one unified M4 via **MOPD (Multi-Teacher On-Policy Distillation)**.

<div class="fig">
<svg viewBox="0 0 680 260" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MOPD training strategy from scale-out to scale-in">
  <defs>
    <marker id="m4c" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">MOPD: scale out to train 28 specialists, scale in to distill one</text>

  <rect x="40" y="52" width="600" height="66" rx="12" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.2"/>
  <text x="340" y="74" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#3C3489">Stage 1 · Scale-out: train 28 domain specialists in parallel across clusters</text>
  <text x="340" y="96" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">collaborate with domain experts · each reinforced with RL · CISPO keeps it stable</text>

  <line x1="340" y1="118" x2="340" y2="144" stroke="#888780" stroke-width="1.5" marker-end="url(#m4c)"/>

  <rect x="40" y="150" width="600" height="66" rx="12" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="340" y="172" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">Stage 2 · Scale-in: MOPD multi-teacher on-policy distillation</text>
  <text x="340" y="194" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">merge the 28 specialists into one unified M4</text>
</svg>
<p class="cap">Fig. 4: MOPD in two stages — scale out to train 28 domain specialists in parallel (CISPO for stability), scale in to merge their capabilities into one model via multi-teacher on-policy distillation.</p>
</div>

The official figures:

| Item | Number |
|---|---|
| RL compute | **20%** of pre-training compute |
| Specialist domains | **28** |
| Posttrain Bench v1.2 | **38.2** |
| RSI share of R&D compute | ~**15%** (and rising) |
| Planned future RL share | up to **50%** |

Two points worth pulling out:

1. **RL compute is 20%, planned to double to 50%.** This confirms the judgment that keeps showing up in fa4 / rl1: post-training (RL + distillation) is replacing pre-training as the main source of "intelligence." The report's line that "RL and evaluation account for 30–40% of total R&D compute" is even more direct — **inference efficiency and training efficiency matter equally, because during RL the model is being served and trained at the same time.** This explains why M4 spends so much on MSA2 / MFlashKV inference optimization: not just to serve users, but to feed its own RL rollouts.
2. **MOPD is "multi-teacher" distillation.** This extends the single-teacher knowledge distillation in sys4, but the 28 domain specialists themselves are multiple teachers, finally unified via on-policy distillation — the essential difference from ordinary "SFT then merge."

### RSI: the model took part in its own R&D

The "RSI share of R&D compute ~15%" cell in the table above is the easiest one to gloss over as a decorative number, but it is in fact the strongest single signal in the whole report.

**RSI = Recursive Self-Improvement.** Literally "the model improves the next model." The concrete form given in the M4 report is: **early versions of M4 actually participated in their own R&D pipeline**, covering —

| Stage | What the model concretely did |
|---|---|
| **RL data construction** | helped generate and filter RL training prompts and trajectories, widening rollout coverage |
| **RFT (rejection-sampling fine-tuning)** | produced candidate solutions and helped filter them, supplying data to the SFT stage |
| **Infra optimization** | participated in tuning training/serving infrastructure, including operator- and parallelism-level problem localization |
| **Training monitoring** | participated in anomaly detection and diagnosis during training, watching the loss curves so humans did not have to |

Together these account for roughly **15% of total R&D compute, still rising**.

Why this number matters more than "RL is 20%":

1. **It changes the marginal cost structure of R&D itself.** Traditionally each model generation is bought with more people, more cards, more data; RSI means one stretch of the R&D chain is paid for by the model. 15% is not "the model did some chores" — it is a substantial share of R&D compute already circulating inside the loop.
2. **It explains why the 28 specialists are distributed the way they are.** Among the 28: coding 9, terminal/agent 6, computer use 4 — exactly the directions where a model can do R&D work. The domain distribution of the specialist pool *is* RSI's infrastructure: the model has to be strong enough at coding / agent / computer use before infra optimization and training monitoring are on the table.
3. **It is the extreme form of the "post-training leads" trend.** Saying RL goes from 20% to 50% describes migration in **compute allocation**; RSI describes migration of **the R&D agent** — from "humans spend compute to train models" toward "models spend compute to improve models." The first is a change in quantity; the second is a change in structure.
4. **A boundary that must be drawn: RSI ≠ fully automated R&D.** 15% is "participated," not "led." Data filtering, design decisions and final acceptance stay with humans; the model takes the parts of the pipeline that are verifiable, batchable, and have clear feedback signals. Reading it as "M4 trained M4 itself" is over-interpretation.

Set against the distributed RL in rl1 and CISPO in rl2: RSI is progress at the **training-objective** layer (who produces the training signal), CISPO is progress at the **optimizer** layer (how the signal becomes a stable gradient). Stack the two and you have the full picture of M4's post-training stage.

## 6. Heterogeneous Chips: the Official Ascend 950DT Numbers

This is the most signal-rich part of M4 for non-NVIDIA silicon. The official position is explicit: **do not optimize a model only for NVIDIA GPUs; use model-system co-design so the model can fully use compute across chip platforms.**

The official Ascend 950DT statement (read the conditions precisely):

> At an output speed of 100 TPS, M4 deployed on Huawei's 950DT delivers **3x the throughput of Kimi K3.1 deployed on NVIDIA's most advanced GB300**, even though the 950DT has only **50% of the GB300's HBM capacity and 13% of its compute**.

Break it apart:

- the comparison condition is a fixed quality-of-service of **100 TPS output speed**;
- the reference is "Kimi K3.1 on GB300" (Kimi data cited from SemiAnalysis);
- the result: M4 on the 950DT delivers **3x** the throughput;
- the premise: the 950DT has only **50% of the HBM and 13% of the compute** of the GB300.

<strong>Do not extrapolate this into "Ascend beats NVIDIA."</strong> What it actually says is: **once the architecture itself suppresses HBM dependence, a domestic chip with small HBM and small compute can still deliver meaningful throughput on long-context serving.** In other words, M4 uses "model-side savings" to compensate "chip-side shortages." For the domestic compute ecosystem — especially the Kunlunxin P800/P900 you are tracking — this is a reusable methodological signal, not a "Ascend won" leaderboard entry.

## 7. What It Means for Kunlunxin P800 / P900

Tying back to sys11 (HiCache L2 tuning on Kunlunxin), sys12 (Mooncake) and sys6 (HiSparse), the borrowable ideas from M4, by priority:

| M4 tech | Kunlunxin adaptation direction | Priority |
|---|---|---|
| MFlashKV | SSD + HBM tiered KV, lookahead prefetch | **highest** |
| MSA2 block-sparse | sparse attention operator implementation | high |
| KV-sharing MQA | KV head sharing and memory optimization | high |
| Compressed indexing | index compression and index compute | high |
| Lookahead prediction | next-layer KV prefetch | high |
| MOPD | multi-teacher distillation and RL training | medium |
| CISPO | RL training algorithm | medium |

Three verifications most worth doing:

**First, can MSA2 be ported to SGLang-Kunlun?** The hard parts are the block-sparse attention operator, the data layout of KV-sharing MQA, the compute cost of index compression/prediction, and the memory-access efficiency of sparse attention on the P800. This is pure operator engineering and talks directly to the op series (especially the "quantization x sparsity joint" idea in op3 EagleQBSA).

**Second, can MFlashKV combine with the existing HiCache?** The focus is the SSD storage format of KV blocks, the SSD-to-host-to-P800 transfer path, the lookahead prefetch mechanism, the scheduling/eviction/hit-rate of KV blocks, and the overlap of prefetch bandwidth with attention compute. **But do not treat it as an ordinary storage backend of HiCache** — MSA2's sparse access, index prediction, and KV-block scheduling must be co-designed; forcing it in loses the latency-hiding payoff of lookahead.

**Third, is the 2.74T / 66B-active M4 friendly to the P800?** Large total parameters do not mean easy to run: expert distribution, cross-card communication (MoE all-to-all), KV capacity and bandwidth, prefill/decode disaggregation, and INT8/FP8 quantization each affect real performance. This line connects directly to the Dispatcher / DeepEP / EPLB material in sys13 (MoE expert-parallel communication).

## 8. Weight Status and Open Questions

As of 2026-12-04, **the weights are not yet open.** The official line is "We will release the weights soon" / "following the completion of internal and third-party safety evaluations, within the next few weeks." So what is available today is the technical report PDF, not a full local weight deployment or operator adaptation.

A few things to flag while verifying the figures:

| Question | Symptom | My read |
|---|---|---|
| "1589 tokens/s/chip" | a number floating around, absent from the official blog | defer to the technical report PDF; this post does not cite numbers the blog does not confirm |
| the 950DT "3x" | explicitly in the official blog | but strictly conditioned (100 TPS, Kimi K3.1 on GB300, Kimi data from SemiAnalysis); not generalizable to raw chip capability |
| MSA2's 4x / 4.48x / 8x | official report comparison | all "versus the previous sparse attention," not valid for every hardware and batch |
| 66B active vs 2.74T total | official figures | active parameters rose ~2.8x over M3.1-Flash, so "more sparse" does not hold |
| cybersecurity capability | official statement | the general release attenuates some cybersecurity ability, with a separate Cyber edition for compliant institutions — part of why weights are delayed |

## 9. Connections to the Series

- **fa3 / fa10 (MiniMax M2.7 to M3 to M3.1-Flash)**: M4 is the third post in this MiniMax sparse-attention line — MSA (Indexer block selection) to MSA2 (four parts + lookahead) to the paired MFlashKV offloading KV to SSD.
- **sys3 (MSA / CSA / HCA)**: MSA2 is still the "compress no KV, only pick important positions + cut KV heads" branch, readable next to DeepSeek's CSA compression and HCA hierarchy.
- **sys6 / sys10 / sys11 / sys12 (HiSparse / HiCache / Mooncake)**: MFlashKV is the official "a vendor itself offloads KV to SSD" answer, the industrial realization of the same tiered-KV / external-KV theme.
- **sys13 (MoE expert-parallel communication)**: the TP/EP slicing and all-to-all communication of a 2.74T MoE on domestic chips reuse this post's Dispatcher / DeepEP / EPLB frame directly.
- **fa4 / rl1 / rl2 (DeepSeek V4 / distributed RL / CISPO)**: MOPD's 28 specialists plus multi-teacher on-policy distillation, and "RL compute 20% planned to 50%," are the latest evidence of the training-side "post-training leads" trend; the CISPO algorithm M4 carries on (clip the IS weight, keep the critical-token gradient) now has its own post, rl2.
- **op1 / op3 (MLA operator / EagleQBSA)**: MSA2's KV-sharing MQA and index compression are another "save KV + save index" operator design after MLA, ready for an operator-level teardown next.

> Next, once the weights are open, fa13 can continue: turn MSA2's full attention flow, block index prediction and the MFlashKV dataflow into operator-level pseudocode (mirroring the MLA treatment in op1).
