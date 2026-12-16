---
title: "Inference Systems Notes (15): How DeepSeek Compressed KV Cache Across Four Generations — MLA Compresses Entries, DSA Compresses Reads, CSA/HCA Compresses Sequence, V4.1 Compresses Layers and Precision"
description: "Continuing fa4 and sys5, this is the first complete walkthrough of DeepSeek KV cache compression from V2 to V4.1: MLA low-rank latent KV plus matrix absorption and decoupled RoPE, DSA cutting O(L squared) reads to top-2048 while storage barely changes, V4 interleaving CSA 4x and HCA 128x with a 128-token uncompressed window, and V4.1 CSA2 with layer reuse and MXFP4. Includes the 1M-context 83.9 to 9.62 GiB breakdown, heterogeneous KV pools, disk KV and shared-prefix reuse, and a calibration table for which numbers need discounting."
pubDate: 2026-12-16
series: Inference Systems Infrastructure Notes
lang: en
altLang: zh
altHref: /blog/sys15-deepseek-kv-cache-compression
layout: ../../../layouts/BlogPost.astro
---

## 0. Why a Separate Post

sys5 already strung the MHA-to-HiCache compression landscape into one chain, but the DeepSeek branch stops at a summary: MLA stores less per token, DSA reads only important tokens, CSA/HCA compress before reading. fa4 covers V4 from the architecture side with CSA + HCA + Muon + OPD.

The problem is that **these four generations are not parallel alternatives but successive layers, each turning a different knob, and the effects multiply**. Read any single post and you miss the one sentence that matters most:

> DeepSeek never pushed a single dimension to its limit. It opened four knobs across generations - entry, read, sequence, and layer plus precision - and let them multiply.

This post closes that gap, from V2 MLA to the September 2026 V4.1-Flash, and settles the memory bill at 1M context.

## 1. One Figure: Which Knob Each Generation Turns

<div class="fig">
<svg viewBox="0 0 680 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Four generations of DeepSeek KV cache compression dimensions">
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">Four generations, four knobs, multiplying effects</text>

  <rect x="30" y="48" width="620" height="54" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.2"/>
  <text x="48" y="70" font-size="13" font-weight="700" fill="#0C447C">V2 / V3 · MLA</text>
  <text x="48" y="90" font-size="11.5" fill="#185FA5">Entry: how much each token stores, low-rank latent KV, 576 dims per layer</text>
  <text x="636" y="76" font-size="11" fill="#185FA5" text-anchor="end">about 1/50 to 1/70</text>

  <rect x="30" y="114" width="620" height="54" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="48" y="136" font-size="13" font-weight="700" fill="#085041">V3.2 · DSA</text>
  <text x="48" y="156" font-size="11.5" fill="#0F6E56">Read: how many positions each query scans, indexer picks top-2048, storage unchanged</text>
  <text x="636" y="142" font-size="11" fill="#0F6E56" text-anchor="end">reads about 1/8</text>

  <rect x="30" y="180" width="620" height="54" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.2"/>
  <text x="48" y="202" font-size="13" font-weight="700" fill="#633806">V4 · CSA + HCA</text>
  <text x="48" y="222" font-size="11.5" fill="#854F0B">Sequence: tokens per entry, CSA 4x sparse blocks, HCA 128x dense, plus 128-token window</text>
  <text x="636" y="208" font-size="11" fill="#854F0B" text-anchor="end">KV about 10 percent</text>

  <rect x="30" y="246" width="620" height="54" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.2"/>
  <text x="48" y="268" font-size="13" font-weight="700" fill="#3C3489">V4.1-Flash · CSA2</text>
  <text x="48" y="288" font-size="11.5" fill="#534AB7">Layer and precision: copies and bits, layer reuse plus MXFP4, global KV 890 B per token</text>
  <text x="636" y="274" font-size="11" fill="#534AB7" text-anchor="end">1/4</text>
</svg>
<p class="cap">Figure 1: each generation turns one dimension - entry (how small), read (how much), sequence (how coarse), and layer plus precision (how many copies and bits).</p>
</div>

## 2. Generation One: MLA Compresses How Much Each Token Stores

In standard MHA, every token at every layer stores K and V for all heads. With the V2/V3 configuration of 128 heads, qk_nope head dim 128, v head dim 128 and qk_rope head dim 64, this is tens of thousands of dimensions.

MLA applies **joint low-rank compression to K and V**:

```text
c_KV = h · W_DKV              # hidden to kv_lora_rank 512, compressed
k_C  = c_KV · W_UK            # content part restored to per-head Key
v    = c_KV · W_UV            # Value restored from the same latent
k_R  = h · W_KR               # position part, 64 dims, never compressed
```

The clever part is **matrix absorption**. Training and prefill use the compress-then-restore path, which is compute friendly. During decode, the up-projection W_UK is absorbed into the query projection:

```text
original:   attn = (q_nope · k_Cᵀ) / sqrt(d)
absorbed:   q_l   = einsum(q, W_UK)
            attn = (q_l · c_KVᵀ) / sqrt(d)
```

Decode therefore never restores K and V. Data movement approaches MQA while expressiveness stays near MHA.

### Why RoPE is decoupled

RoPE is position dependent, so the same token at a different position has a different rotated Key. That part cannot be folded into a position-independent latent. MLA splits K into a content segment that can be compressed and absorbed, and a 64-dim position segment k_R kept separately.

This content-compressible versus position-not-compressible split keeps recurring. V4 Shared-KV uses 64 RoPE dims plus 192 NoPE dims, which is the same tension solved a different way.

<div class="keybox">
<strong>Calibration note:</strong> about 1/50 to 1/70 is a rough ratio against standard MHA and depends on layer count (V2 60 layers, V3 61), whether RoPE dims are counted, and the comparison precision. The paper also gives narrower figures such as 96.9 percent compression of the content part. Do not mix figures from different conventions.
</div>

## 3. Generation Two: DSA Keeps Storage, Cuts Reads

DSA in V3.2 is often misread as another layer of KV compression. It is almost the opposite: **the one generation where KV cache storage slightly grows**.

MLA already made each token small, so the decode bottleneck became scanning every historical position. DSA adds a lightweight **Lightning Indexer**:

- 64 indexer heads of 128 dims, with q^I built from the MLA query latent;
- one shared indexer key k^I per token, 128 values cached in FP8;
- per-head weights w^I, scored with ReLU for throughput rather than precision;
- each query keeps top_k = 2048 positions, and main attention reads only those positions.

The score:

```text
I(t,s) = sum_j w(t,j) · ReLU(q(t,j) · k(s))
S_t    = TopK_s≤t I(t,s)
```

Main attention drops from O(L squared) to O(Lk), while the indexer itself stays O(L squared) with cheaper per-pair work. DSA saves bandwidth and time, not capacity, and the indexer key is new storage. During training a KL objective aligns the indexer distribution with the distribution main attention actually produces, otherwise selected positions drift away from the ones that matter.

The significance is a **change of objective**: from storing less to reading less. V4 continues along that direction.

## 4. Generation Three: CSA/HCA Change the Storage Granularity

V4 no longer settles for storing every token and selecting among them. It **compresses the history sequence itself into a shorter sequence of entries**.

- **CSA (Compressed Sparse Attention)** compresses every m=4 tokens into one entry, then runs sparse selection. V4-Flash uses 64 indexer heads and top-k 512. Each entry is a softmax-gated mix of neighboring 2m token projections with overlapping entries and learnable position bias.
- **HCA (Heavily Compressed Attention)** compresses every m'=128 tokens into one entry, without overlap, then runs dense attention over the compressed entries.
- **SWA window** keeps the most recent 128 tokens uncompressed at every layer. A query cannot see the unfinished block it sits in, and recent tokens matter more anyway.

CSA and HCA **alternate by layer**: the 61 layers of V4-Pro are 30 c4a layers plus 31 c128a layers.

<div class="fig">
<svg viewBox="0 0 680 230" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="V4 layered attention with near exact and far heavily compressed">
  <text x="20" y="26" font-size="14" font-weight="700" fill="#1a1a1a">Query position to historical KV, three treatments</text>

  <rect x="20" y="52" width="180" height="62" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="110" y="74" font-size="13" font-weight="700" fill="#085041" text-anchor="middle">Recent 128 tokens</text>
  <text x="110" y="96" font-size="11" fill="#0F6E56" text-anchor="middle">SWA, raw KV, uncompressed</text>

  <rect x="215" y="52" width="200" height="62" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.2"/>
  <text x="315" y="74" font-size="13" font-weight="700" fill="#0C447C" text-anchor="middle">Mid range, CSA</text>
  <text x="315" y="96" font-size="11" fill="#185FA5" text-anchor="middle">4 tokens to 1 entry, indexer selects</text>

  <rect x="430" y="52" width="230" height="62" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.2"/>
  <text x="545" y="74" font-size="13" font-weight="700" fill="#633806" text-anchor="middle">Far range, HCA</text>
  <text x="545" y="96" font-size="11" fill="#854F0B" text-anchor="middle">128 tokens to 1 entry, dense read</text>

  <line x1="200" y1="83" x2="213" y2="83" stroke="#6b7280" stroke-width="1.4"/>
  <line x1="415" y1="83" x2="428" y2="83" stroke="#6b7280" stroke-width="1.4"/>

  <rect x="20" y="140" width="640" height="66" rx="10" fill="#f8fafc" stroke="#e5e7eb" stroke-width="1.2"/>
  <text x="40" y="162" font-size="12.5" font-weight="700" fill="#1a1a1a">Official figures, relative to V3.2 at 1M:</text>
  <text x="40" y="184" font-size="12.5" fill="#1a1a1a">Pro per-token FLOPs about 27 percent, KV about 10 percent; Flash 10 and 7 percent</text>
  <text x="40" y="200" font-size="11" fill="#6b7280">precise near, compressed mid, heavily compressed far</text>
</svg>
<p class="cap">Figure 2: V4 layered attention, uncompressed near, compressed and sparsely selected mid, heavily compressed and densely read far. The first two layers are SWA only.</p>
</div>

## 5. Four Axes Multiply: The 1M Context Bill

Put the four knobs together and they multiply. Take the accounting published in the vLLM blog for 1M tokens with BF16:

| Saving factor | Contribution | Generation |
|---|---|---|
| Shared K = V, single cached vector | **2x** | from MLA, explicit in V4 |
| CSA compression, stride 4, 30 layers | **4x** | V4 |
| HCA compression, stride 128, 31 layers | **128x** | V4 |
| Low precision, FP8 attention, FP4 indexer | **about half again** | cross-cutting |

So:

```text
V3.2 style, 61 layers BF16: about 83.9 GiB
  per token per layer: MLA (512+64) x 2 = 1152 B + indexer 256 B
V4, 30 c4a + 31 c128a BF16 with shared K=V: about 9.62 GiB
  shared KV entry: 512 x 2 = 1024 B
  c4a layer: (128 + 1M/4) x 1024 B plus indexer, about 320 MiB per layer
  c128a layer: (128 + 1M/128) x 1024 B, about 8.1 MiB per layer
                                roughly 8.7x total saving
```

<div class="fig">
<svg viewBox="0 0 680 224" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Four multiplying compression axes and the 1M context result">
  <text x="20" y="26" font-size="14" font-weight="700" fill="#1a1a1a">Four axes multiply to make 1M context possible</text>

  <rect x="30" y="46" width="140" height="66" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.2"/>
  <text x="100" y="68" font-size="12.5" font-weight="700" fill="#0C447C" text-anchor="middle">Entry</text>
  <text x="100" y="90" font-size="11" fill="#185FA5" text-anchor="middle">512-dim latent, shared K=V</text>

  <text x="180" y="80" font-size="15" fill="#6b7280" text-anchor="middle">x</text>

  <rect x="190" y="46" width="140" height="66" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.2"/>
  <text x="260" y="68" font-size="12.5" font-weight="700" fill="#633806" text-anchor="middle">Sequence</text>
  <text x="260" y="90" font-size="11" fill="#854F0B" text-anchor="middle">CSA 4x, HCA 128x</text>

  <text x="340" y="80" font-size="15" fill="#6b7280" text-anchor="middle">x</text>

  <rect x="350" y="46" width="140" height="66" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.2"/>
  <text x="420" y="68" font-size="12.5" font-weight="700" fill="#3C3489" text-anchor="middle">Layer</text>
  <text x="420" y="90" font-size="11" fill="#534AB7" text-anchor="middle">alternating, V4.1 reuse</text>

  <text x="500" y="80" font-size="15" fill="#6b7280" text-anchor="middle">x</text>

  <rect x="510" y="46" width="140" height="66" rx="10" fill="#FBEAF0" stroke="#993556" stroke-width="1.2"/>
  <text x="580" y="68" font-size="12.5" font-weight="700" fill="#72243E" text-anchor="middle">Precision</text>
  <text x="580" y="90" font-size="11" fill="#993556" text-anchor="middle">FP8, MXFP4</text>

  <rect x="30" y="136" width="620" height="64" rx="10" fill="#f1efe8" stroke="#5f5e5a" stroke-width="1.2"/>
  <text x="340" y="160" font-size="13" font-weight="700" fill="#444441" text-anchor="middle">83.9 GiB to 9.62 GiB, about 8.7x</text>
  <text x="340" y="182" font-size="11" fill="#5f5e5a" text-anchor="middle">with FP8 and FP4 the real KV size drops by roughly half again</text>
</svg>
<p class="cap">Figure 3: entry times sequence times layer times precision takes 1M-context KV from about 84 GiB to about 10 GiB.</p>
</div>

### The storage structure changes too

An easy-to-miss consequence: **V4 KV is no longer one contiguous tensor**. Because SWA raw KV, CSA entries, HCA entries, indexer keys and unfinished tail states need separate handling, SGLang builds seven pools for it:

```text
kv / swa / c4 / c4_indexer / c128 / c4_state / c4_indexer_state
```

One token state is scattered across pools instead of living in one memory block. This directly affects KV cache manager design in inference engines, and it means the unified paging and prefix-reuse assumptions in sys10 and sys12 need revisiting on V4.

## 6. Generation Four: V4.1 Compresses Layers and Precision

V4.1-Flash from September 2026 pushes the line to its current endpoint, using layer reuse and lower precision:

- HCA is dropped in favor of pure **CSA2**. Forty layers split in two: the first 20 include 2 SWA-only layers plus 18 CSA2 layers with m=2, the last 20 use CSA2 m=1.
- Of 38 CSA2 layers, **only 8 do real work**: 4 Full layers produce main KV, 4 Reindex layers rescore, the other 30 reuse upstream results.
- Main KV uses **MXFP4**, bringing global KV to **890 B per token**, one quarter of V4-Flash. Persistent KV is one eighth.
- Pool structure becomes eight pools, with c1 and c2 plus their indexer and scale pools, while the whole V4 state-pool category disappears.

The point is not another 4x compression but a **different way to save**: instead of every layer storing its own copy and recomputing indices, many layers share one main KV and selection result. This is the second structural dimension after sequence compression.

## 7. Cross-Cutting: Low Precision, Disk KV, Shared Prefix

Three things run across all four generations.

**Low precision is the multiplier.** A V4 compressed entry is about 584 B, with 448 NoPE dims in FP8, 128 RoPE dims in BF16 and 8 B of scale. The indexer key uses FP8 at 132 B per token per layer, and indexer QK paths can use FP4. RoPE dims stay in BF16 because inverse rotation at low precision causes irreversible rounding error. This is the same tension as the 64 RoPE plus 192 NoPE split in fa13 about MiniMax MSA2.

**Disk KV cache and shared-prefix reuse.** The V4 report notes that compressed entries can be fully offloaded to disk. On a shared-prefix hit they are read back up to the last complete compressed block, while the incomplete tail must be recomputed. This pushes compressed KV onto cheaper media, the same class of problem as HiCache and Mooncake in sys10 and sys12, but at compressed-entry granularity.

**Division of labor with MFlashKV.** MiniMax M4 hides prefetch latency behind a 2-layer lookahead window, covered in fa12. DeepSeek instead makes entries shorter and reads shared prefixes straight from disk. Both solve HBM capacity, but one reshapes the architecture to create a timing window while the other reduces the bytes that must move.

## 8. Calibration Table: Which Numbers Need Discounting

Several figures come from different source classes and must be labeled to avoid misquotation:

| Figure | Source class | How to use it |
|---|---|---|
| FLOPs 27 percent, KV 10 percent for Pro; 10 and 7 for Flash | DeepSeek V4 official report | relative to V3.2 at 1M, safe to cite |
| 83.9 to 9.62 GiB, about 8.7x | vLLM blog plus community recalculation | label as vLLM convention, BF16 assumed |
| 584 B entry, seven KV pools | SGLang layout assertions plus community review | implementation detail, changes with engine version |
| 890 B per token, 8 active and 30 reused layers | V4.1 report via community summary | not independently page-checked, label as community |
| MLA 1/50 to 1/70 | community estimate from config | layer count, precision and RoPE conventions differ |

## 9. Summary and Series Navigation

**Four generations, four cuts, multiplied**: MLA compresses entry width, DSA compresses read length, CSA/HCA compress sequence density, and V4.1 compresses layer duplication and numeric precision. Low precision and KV tiering are multipliers across all generations.

One sentence for the division of labor: **DSA, CSA and HCA decide how attention reads and how coarse KV storage is, while HiCache, Mooncake and MFlashKV decide which tier holds those KV and how they move.** The first group reduces bytes on the architecture side, the second decides the path on the systems side, which is exactly how the sys and fa series pair with each other.

Series navigation:

- Architecture overview: [`fa4-deepseek-v4`](../fa4-deepseek-v4), CSA + HCA + Muon + OPD
- Compression landscape: [`sys5-attention-evolution-kvcache`](../sys5-attention-evolution-kvcache), MHA to HiCache
- Operator-level MLA: [`op1-mla-operator`](../op1-mla-operator), c_kv pseudocode and cache sizing
- KV pools in production: [`sys10-kv-cache-engineering-sglang-vllm-attentionstore`](../sys10-kv-cache-engineering-sglang-vllm-attentionstore)
- MoE communication: [`sys13-moe-expert-parallel-comms`](../sys13-moe-expert-parallel-comms)
- The other compress-and-offload route: [`fa12-minimax-m4`](../fa12-minimax-m4), MSA2 + MFlashKV
- Why low precision matters: [`fa13-msa2-hardware-codesign`](../fa13-msa2-hardware-codesign), 64 RoPE plus 192 NoPE stability

References:

- DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model
- DeepSeek-V3 Technical Report
- DeepSeek-V3.2 and V3.2-Exp technical notes
- DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence, 2026
- DeepSeek-V4.1-Flash, 2026
- vLLM official blog appendix on KV cache sizing
- SGLang deepseek_v4_memory_pool.py pool layout
