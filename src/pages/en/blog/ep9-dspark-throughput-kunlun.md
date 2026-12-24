---
title: "DSpark's Throughput Arithmetic and the GLM-5.2 Engineering Port: E[τ], a Confidence Payoff Table, and Three Kunlunxin P800 Practices"
description: "Turning DSpark from mechanism into arithmetic: the E[τ]=1+Σa_i derivation with two worked examples, the marginal-payoff table for verify length 0→8, the hardware-aware scheduling objective, a dissection of the GLM-5.2 Dspark config (78 layers, block 8, 2048 sliding window), and three engineering practices from the SGLang port on Kunlunxin P800 (a 34-page ring Draft KV, SIDECAR HiCache, and KV/hidden-state movement under PD disaggregation and CP)."
pubDate: 2026-12-24
series: Speculative Decoding Notes
lang: en
altLang: zh
altHref: /blog/ep9-dspark-throughput-kunlun
layout: ../../../layouts/BlogPost.astro
---

> The one-line thread: **ep4 explained how DSpark runs; this post does the arithmetic on whether it pays off. The numerator is not how many tokens the drafter produced — it is the expected number of tokens that actually commit after Target Verify, `E[τ]=1+Σa_i`; the denominator is Draft + Verify + Overhead. What makes this arithmetic work on a domestic accelerator is a 34-page ring buffer for Draft KV, a SIDECAR draft HiCache, and careful KV movement when MLA and MHA are mixed across nodes.**

This post is Ep9 of Speculative Decoding Notes, following ep4 (DSpark mechanics) / ep7 (confidence heads) / ep8 (the combine question). The first eight episodes cover mechanisms and routes; this one adds the two missing pieces — **the arithmetic and the engineering port**. The formula derivation, the numeric tables, the GLM-5.2 config dissection, and the Kunlunxin P800 details are all new here.

> On attribution first: the DSpark algorithm was open-sourced by DeepSeek + Peking University (see ep4). The example in this post is the **Dspark implementation on GLM-5.2** (Target 78 layers, MLA+DSA; Draft MHA+SWA). The two are the same algorithm on a different host model, not two algorithms.

## 1. What exactly is the numerator: E[τ]

### 1.1 Definition

One speculative iteration (one Draft round plus one Verify round) emits some number of tokens, call it `τ`. Averaged over many rounds, that is `E[τ]`.

Suppose one Draft produces `K` candidates, and the conditional accept probability at position `j` is `c_j` (conditional on the first `j-1` all being accepted). Define the prefix survival probability:

```text
a_i = Π_{j=1}^{i} c_j        (probability that the first i draft tokens are all accepted)
```

Then:

```text
E[τ] = 1 + Σ_{i=1}^{K} a_i
```

Where the **1** comes from: no matter how many candidates are accepted, the Target model always emits a correction token at the first rejected position; or, if all are accepted, it emits one extra token. So the output per round is accepted-prefix length plus one.

### 1.2 Worked example one: K=4, c=(0.9, 0.8, 0.7, 0.6)

```text
a_1 = 0.9
a_2 = 0.9 × 0.8 = 0.72
a_3 = 0.9 × 0.8 × 0.7 = 0.504
a_4 = 0.9 × 0.8 × 0.7 × 0.6 = 0.3024

E[τ] = 1 + 0.9 + 0.72 + 0.504 + 0.3024 = 3.4264
```

So each round emits about **3.43 tokens** on average.

### 1.3 Back to throughput

```text
Throughput_DS = E[τ] / (T_draft + T_verify + T_overhead)

              = expected tokens emitted per round / time per speculative round
```

The unit is tokens/s, which for a single request is the average generation speed.

In the batched case the denominator is the whole-batch time and the numerator becomes the sum of expected outputs across all requests in the batch:

```text
Throughput_DS,batch = Σ_{r=1}^{B} E[τ_r] / (T_draft,batch + T_verify,batch + T_overhead,batch)
```

**The key distinction: the numerator is not the number of draft candidates, but the expected number of tokens that actually commit after Target Verify.** Raising `K` from 4 to 8 does not double the numerator — it only climbs slowly along the decay curve of `a_i`, and the next section gives exact numbers for that curve.

<div class="fig">
<svg viewBox="0 0 680 250" width="100%" role="img" font-family="-apple-system,PingFang SC,Microsoft YaHei,sans-serif">
  <title>Composition of E[τ]: 1 plus the sum of prefix survival probabilities</title>
  <desc>Four candidate positions with prefix survival probabilities a1=0.9, a2=0.72, a3=0.504, a4=0.3024, plus the Target correction slot of 1, totalling 3.4264.</desc>
  <text x="20" y="22" font-size="15" font-weight="500" fill="#412402">E[τ] = 1 + 0.9 + 0.72 + 0.504 + 0.3024 = 3.4264</text>

  <line x1="60" y1="200" x2="620" y2="200" stroke="#888780" stroke-width="1"/>

  <rect x="80" y="60" width="80" height="140" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
  <text x="120" y="52" font-size="12" fill="#0C447C" text-anchor="middle">1.0000</text>
  <text x="120" y="220" font-size="12" fill="#444441" text-anchor="middle">Target slot</text>

  <rect x="180" y="74" width="80" height="126" fill="#FAC775" stroke="#BA7517" stroke-width="0.5"/>
  <text x="220" y="66" font-size="12" fill="#633806" text-anchor="middle">0.9000</text>
  <text x="220" y="220" font-size="12" fill="#444441" text-anchor="middle">a_1</text>

  <rect x="280" y="99" width="80" height="101" fill="#FAC775" stroke="#BA7517" stroke-width="0.5"/>
  <text x="320" y="91" font-size="12" fill="#633806" text-anchor="middle">0.7200</text>
  <text x="320" y="220" font-size="12" fill="#444441" text-anchor="middle">a_2</text>

  <rect x="380" y="129" width="80" height="71" fill="#FAC775" stroke="#BA7517" stroke-width="0.5"/>
  <text x="420" y="121" font-size="12" fill="#633806" text-anchor="middle">0.5040</text>
  <text x="420" y="220" font-size="12" fill="#444441" text-anchor="middle">a_3</text>

  <rect x="480" y="158" width="80" height="42" fill="#FAC775" stroke="#BA7517" stroke-width="0.5"/>
  <text x="520" y="150" font-size="12" fill="#633806" text-anchor="middle">0.3024</text>
  <text x="520" y="220" font-size="12" fill="#444441" text-anchor="middle">a_4</text>

  <text x="20" y="240" font-size="11" fill="#444441">Bar height = marginal contribution of that position; shorter toward the tail → diminishing returns on a longer draft</text>
</svg>
</div>

## 2. The confidence payoff table: how long should the verify be

### 2.1 Conditional probabilities and prefix survival for eight positions

The Confidence Head emits eight conditional accept probabilities:

```text
confidence = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40]
prefix_survival = torch.cumprod(confidence, dim=-1)
```

| Position | Conditional confidence c_i | Prefix survival a_i |
|---|---|---|
| 1 | 0.95 | 0.9500 |
| 2 | 0.90 | 0.8550 |
| 3 | 0.85 | 0.7268 |
| 4 | 0.80 | 0.5814 |
| 5 | 0.70 | 0.4070 |
| 6 | 0.60 | 0.2442 |
| 7 | 0.50 | 0.1221 |
| 8 | 0.40 | 0.0488 |

Expected accepted draft tokens:

```text
E[N_accepted] = Σ_{i=1}^{8} a_i
              = 0.9500 + 0.8550 + 0.7268 + 0.5814
              + 0.4070 + 0.2442 + 0.1221 + 0.0488
              ≈ 3.9353

E[τ] = 1 + 3.9353 = 4.9353
```

### 2.2 Expected payoff at each verify length

| Candidates verified k | Target Q Length (1+k) | Expected output E[τ] |
|---|---|---|
| 0 | 1 | 1.0000 |
| 1 | 2 | 1.9500 |
| 2 | 3 | 2.8050 |
| 3 | 4 | 3.5318 |
| 4 | 5 | 4.1132 |
| 5 | 6 | 4.5201 |
| 6 | 7 | 4.7643 |
| 7 | 8 | 4.8864 |
| 8 | 9 | 4.9353 |

**How to read it**: going from k=5 to k=8 raises the Target Verify query count from 6 to 9 (**+50%**) while expected output only rises from 4.5201 to 4.9353 (**+9.18%**).

That yields a hard criterion: **if verifying those three extra positions adds more than 9.18% to the round time, the extra verify is a net loss.** This is the entire reason the Confidence Scheduler exists — it is not a "smarter" heuristic, it is a cost-benefit problem with an explicit threshold.

<div class="fig">
<svg viewBox="0 0 680 300" width="100%" role="img" font-family="-apple-system,PingFang SC,Microsoft YaHei,sans-serif">
  <title>Diminishing marginal payoff as verify length goes 0→8</title>
  <desc>X axis is candidates verified k, Y axis is expected output E[τ], rising from 1.0 to 4.9353 and visibly flattening after k=5.</desc>
  <text x="20" y="22" font-size="15" font-weight="500" fill="#412402">E[τ] flattens as verify length k grows</text>

  <line x1="70" y1="240" x2="640" y2="240" stroke="#888780" stroke-width="1"/>
  <line x1="70" y1="60" x2="70" y2="240" stroke="#888780" stroke-width="1"/>

  <text x="70" y="256" font-size="11" fill="#444441" text-anchor="middle">k=0</text>
  <text x="140" y="256" font-size="11" fill="#444441" text-anchor="middle">1</text>
  <text x="210" y="256" font-size="11" fill="#444441" text-anchor="middle">2</text>
  <text x="280" y="256" font-size="11" fill="#444441" text-anchor="middle">3</text>
  <text x="350" y="256" font-size="11" fill="#444441" text-anchor="middle">4</text>
  <text x="420" y="256" font-size="11" fill="#444441" text-anchor="middle">5</text>
  <text x="490" y="256" font-size="11" fill="#444441" text-anchor="middle">6</text>
  <text x="560" y="256" font-size="11" fill="#444441" text-anchor="middle">7</text>
  <text x="630" y="256" font-size="11" fill="#444441" text-anchor="middle">8</text>

  <text x="62" y="243" font-size="10" fill="#888780" text-anchor="end">1.0</text>
  <text x="62" y="180" font-size="10" fill="#888780" text-anchor="end">2.5</text>
  <text x="62" y="120" font-size="10" fill="#888780" text-anchor="end">4.0</text>
  <text x="62" y="75" font-size="10" fill="#888780" text-anchor="end">4.9</text>

  <polyline points="70,240 140,204 210,157 280,115 350,88 420,70 490,59 560,52 630,48" fill="none" stroke="#185FA5" stroke-width="2"/>
  <circle cx="70" cy="240" r="3" fill="#185FA5"/>
  <circle cx="140" cy="204" r="3" fill="#185FA5"/>
  <circle cx="210" cy="157" r="3" fill="#185FA5"/>
  <circle cx="280" cy="115" r="3" fill="#185FA5"/>
  <circle cx="350" cy="88" r="3" fill="#185FA5"/>
  <circle cx="420" cy="70" r="3" fill="#185FA5"/>
  <circle cx="490" cy="59" r="3" fill="#185FA5"/>
  <circle cx="560" cy="52" r="3" fill="#185FA5"/>
  <circle cx="630" cy="48" r="3" fill="#185FA5"/>

  <rect x="420" y="30" width="220" height="44" rx="6" fill="#FAEEDA" stroke="#BA7517" stroke-width="0.5"/>
  <text x="530" y="49" font-size="11" fill="#633806" text-anchor="middle">k: 5→8 ｜ Q: 6→9 (+50%)</text>
  <text x="530" y="65" font-size="11" fill="#633806" text-anchor="middle">E[τ]: 4.52→4.94 (+9.18%)</text>

  <text x="20" y="284" font-size="11" fill="#444441">Threshold rule: if three more verified positions cost more than 9.18% round time, it is a net loss → exactly the tail confidence scheduling trims</text>
</svg>
</div>

> A note on conventions: `block_size=8` in the config means "one Anchor plus seven positions to predict", whereas the worked example above uses K=8 candidates (Q_len=9). The formula is unchanged; only the upper bound shifts from 8 to 7. Keep track of which convention a table uses.

## 3. Hardware-aware scheduling: one maximization problem

In a real system the optimal Verify Length depends not only on `a_i` but also on current load and the hardware compute curve.

With `B` requests, request `r` verifying `k_r` candidates, the total Target Verify query tokens are:

```text
Q_total = Σ_{r=1}^{B} (1 + k_r)        (each request carries one extra Anchor)
```

A single request expects `E[τ_r] = 1 + Σ_{i=1}^{k_r} a_{r,i}`, and the whole batch expects:

```text
E[τ_batch] = Σ_{r=1}^{B} (1 + Σ_{i=1}^{k_r} a_{r,i})
```

The scheduling objective:

```text
max_{k_r}   E[τ_batch] / (T_draft + T_verify(Q_total) + T_overhead)
```

This is a simplified model; a real scheduler fits the measured hardware curve. Two regime-level conclusions:

- **Low load**: the Target is still memory-bound, and adding a few verify tokens barely moves latency (weights are read once, extra queries are nearly free), so a longer verify is fine.
- **High load**: compute utilization is already high, and piling on low-accept-probability candidates consumes batch capacity, so Verify Length must be tightened.

That also explains why adaptive scheduling can backfire at high concurrency (ep8 §2.4): when load awareness is wrong, a too-large K directly loses throughput.

## 4. Dissecting the GLM-5.2 Dspark config

### 4.1 Config table

| Parameter | Value | Meaning |
|---|---|---|
| Target Layers | 78 | Target transformer layers |
| Target Attention | MLA + DSA | Target-side attention |
| Draft Attention | MHA | Draft-side attention |
| block_size | 8 | Block size per Draft |
| sliding_window | 2048 | Draft sliding window |
| aux_hidden_state_layer_ids | [2, 20, 39, 58, 75] | Target feature layers |
| Markov Head | Low-rank | Low-rank token transition modelling |

Module roles:

| Module | Role |
|---|---|
| Hidden States Fusion | Extract and fuse multi-layer Target features |
| Parallel Draft Backbone | Compute the whole block of hidden states in one forward |
| Markov Head | Correct current-position logits from the previous candidate token |
| Confidence Head | Predict conditional accept probability per position |
| Confidence Scheduler | Pick actual Verify length from confidence and cost |

The design in one sentence: **split a multi-step serial Draft Forward into one parallel Backbone Forward plus several lightweight Head computations.** Heavy work (transformer) parallel, light work (ordering) serial.

### 4.2 No context recompute: KV Injection

The key difference from a standalone draft model: the draft does **not** run a transformer over the full history; it consumes the intermediate hidden states the Target already computed (the KV Injection inherited from DFlash).

```text
H_concat = Concat(H^(2), H^(20), H^(39), H^(58), H^(75))    ∈ R^{T × 5H_t}
C        = RMSNorm(H_concat · W_f)                          ∈ R^{T × H_d}
```

`C` is not fed as ordinary tokens through every draft layer. Instead, in **each layer's attention**, that layer's own K/V projection turns it into context KV:

```text
K_ctx^(l) = C · W_K^(l)     V_ctx^(l) = C · W_V^(l)     ∈ R^{T × N_kv × D_h}
```

Same `C`, different per-layer weights → different context KV per layer.

**Target KV Cache is not Draft Context KV Cache**; this table matters:

| Dimension | Target KV Cache | Draft Context KV Cache |
|---|---|---|
| Source | Computed by Target layers | Fused multi-layer Target features |
| Attention type | MLA + DSA | MHA |
| Projection weights | Target attention weights | Draft attention weights |
| History scope | Target cache + sparse attention | Bounded by Draft Sliding Window |
| Directly reusable | No, not as Draft MHA KV | Draft-specific |

So although DSpark reuses Target hidden states, **it still maintains an independent Draft KV Cache** — which is the root cause of both the 34-page ring buffer and the "two KVs to move" under PD disaggregation later on.

<div class="fig">
<svg viewBox="0 0 680 330" width="100%" role="img" font-family="-apple-system,PingFang SC,Microsoft YaHei,sans-serif">
  <title>The five GLM-5.2 Dspark modules and their data flow</title>
  <desc>Five Target hidden states are fused into context features and injected into each draft attention layer as context KV; the draft block produces 8 hidden states in one forward; the Markov Head corrects logits serially; the Confidence Head emits c_i to the scheduler which picks verify length; after Target Verify the KV is written back.</desc>
  <defs>
    <marker id="a9e" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
    </marker>
  </defs>

  <rect x="20" y="18" width="150" height="46" rx="6" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
  <text x="95" y="38" font-size="12" font-weight="500" fill="#0C447C" text-anchor="middle">Target 78 layers</text>
  <text x="95" y="54" font-size="11" fill="#0C447C" text-anchor="middle">layers 2/20/39/58/75</text>

  <line x1="170" y1="41" x2="196" y2="41" stroke="#185FA5" stroke-width="1.4" marker-end="url(#a9e)"/>

  <rect x="200" y="18" width="150" height="46" rx="6" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
  <text x="275" y="38" font-size="12" font-weight="500" fill="#0C447C" text-anchor="middle">Hidden States Fusion</text>
  <text x="275" y="54" font-size="11" fill="#0C447C" text-anchor="middle">Concat → RMSNorm → C</text>

  <line x1="350" y1="41" x2="376" y2="41" stroke="#185FA5" stroke-width="1.4" marker-end="url(#a9e)"/>

  <rect x="380" y="18" width="150" height="46" rx="6" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/>
  <text x="455" y="38" font-size="12" font-weight="500" fill="#26215C" text-anchor="middle">Context KV (per layer)</text>
  <text x="455" y="54" font-size="11" fill="#3C3489" text-anchor="middle">K_ctx=C·W_K ｜ V_ctx=C·W_V</text>

  <line x1="455" y1="64" x2="455" y2="92" stroke="#534AB7" stroke-width="1.4" marker-end="url(#a9e)"/>

  <rect x="200" y="96" width="330" height="52" rx="6" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/>
  <text x="365" y="117" font-size="12" font-weight="500" fill="#26215C" text-anchor="middle">Parallel Draft Backbone (one forward, block=8, SWA=2048)</text>
  <text x="365" y="135" font-size="11" fill="#3C3489" text-anchor="middle">input [Anchor, MASK×7] → 8 hidden states + base logits</text>

  <line x1="365" y1="148" x2="365" y2="172" stroke="#534AB7" stroke-width="1.4" marker-end="url(#a9e)"/>

  <rect x="200" y="176" width="150" height="46" rx="6" fill="#EAF3DE" stroke="#639922" stroke-width="0.5"/>
  <text x="275" y="196" font-size="12" font-weight="500" fill="#27500A" text-anchor="middle">Markov Head (serial)</text>
  <text x="275" y="212" font-size="11" fill="#3B6D11" text-anchor="middle">z_i = LM(h_i) + Δ(x_{i-1})</text>

  <line x1="350" y1="199" x2="376" y2="199" stroke="#639922" stroke-width="1.4" marker-end="url(#a9e)"/>

  <rect x="380" y="176" width="150" height="46" rx="6" fill="#FAEEDA" stroke="#BA7517" stroke-width="0.5"/>
  <text x="455" y="196" font-size="12" font-weight="500" fill="#633806" text-anchor="middle">Confidence Head</text>
  <text x="455" y="212" font-size="11" fill="#854F0B" text-anchor="middle">c_i = σ([h_i, e_{i-1}]·W_c)</text>

  <line x1="455" y1="222" x2="455" y2="246" stroke="#BA7517" stroke-width="1.4" marker-end="url(#a9e)"/>

  <rect x="330" y="250" width="200" height="40" rx="6" fill="#FAEEDA" stroke="#BA7517" stroke-width="0.5"/>
  <text x="430" y="268" font-size="12" font-weight="500" fill="#633806" text-anchor="middle">Confidence Scheduler</text>
  <text x="430" y="283" font-size="11" fill="#854F0B" text-anchor="middle">picks k from a_i and HW cost</text>

  <line x1="330" y1="270" x2="180" y2="270" stroke="#BA7517" stroke-width="1.4" marker-end="url(#a9e)"/>
  <rect x="20" y="250" width="156" height="40" rx="6" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
  <text x="98" y="268" font-size="12" font-weight="500" fill="#0C447C" text-anchor="middle">Target Verify</text>
  <text x="98" y="283" font-size="11" fill="#0C447C" text-anchor="middle">Q_len = 1 + k</text>

  <text x="20" y="316" font-size="11" fill="#444441">After verify: keep only Anchor + accepted-prefix hidden states → rebuild Draft Context KV → next round</text>
</svg>
</div>

### 4.3 Draft Attention: queries from the current block, keys/values from history plus block

Block input (block_size=8): `[E, MASK, MASK, MASK, MASK, MASK, MASK, MASK]`, where `E` is the Anchor the Target just confirmed but which has not itself run a forward yet.

```text
Q_block = X·W_Q    K_block = X·W_K    V_block = X·W_V      X ∈ R^{8 × H_d}
K = Concat(K_ctx, K_block)
V = Concat(V_ctx, V_block)
O = Softmax(Q_block·K^T / √D_h + M)·V
```

Shapes with 2048 effective history plus 8 block tokens (batch omitted):

| Tensor | Shape |
|---|---|
| Q Block | [8, num_heads, head_dim] |
| K / V Context | [2048, num_kv_heads, head_dim] |
| K / V Block | [8, num_kv_heads, head_dim] |
| K / V Concat | [2056, num_kv_heads, head_dim] |
| Attention Score | [num_heads, 8, 2056] |
| Attention Output | [8, num_heads, head_dim] |

On long contexts the draft only visits recent context plus the current block under its 2048 sliding window, never the full history context KV.

## 5. Markov Head: the low-rank arithmetic

### 5.1 Computation

The problem with purely parallel prediction: position `i` cannot adjust its distribution from the token **actually sampled** at position `i-1`. The Markov Head adds a low-rank bias to the base LM Head logits:

```text
e_{i-1} = W_1[x_{i-1}]            e_{i-1} ∈ R^R     (previous token ID lookup → Markov embedding)
Δz_i    = e_{i-1}·W_2             Δz_i    ∈ R^V
z_i^final = z_base[i-1] + Δz_i
x_i     ~ Softmax(z_i^final)      i = 1..K
```

`W_1 ∈ R^{V×R}`, `W_2 ∈ R^{R×V}`. Variants add hidden-state gating or recurrent state. Note it **does not recompute transformer hidden states**; it only applies a lightweight correction to already-computed logits.

### 5.2 Why low-rank is mandatory

A direct token transition matrix `W_transition ∈ R^{V×V}` means a full vocabulary logits bias per token. With `vocab_size = 154880`, `markov_rank = 256`, FP16:

| Scheme | Parameters | Relative |
|---|---|---|
| Full transition matrix V² | 154880² = **23,987,814,400** (~24.0B) | 1× |
| Low-rank 2VR | 2 × 154880 × 256 = **79,298,560** (~79.3M) | **about 1/302** |

Low-rank factorization shrinks the vocabulary-level transition relation to the 79M range, which is what makes a "lightweight serial head" credible at all.

## 6. The lossless math on the verify side

### 6.1 Acceptance rule

Draft distribution `q`, Target distribution `p`, candidate `x_i` sampled from `q`:

```text
P_accept(x_i) = min(1, p_i(x_i) / q_i(x_i))
```

- `p ≥ q`: the Target agrees more, accept outright (probability 1);
- `p < q`: the draft over-sampled, accept with probability `p/q`.

Draw `u ~ U(0,1)`; accept if `u < P_accept`, otherwise reject and stop accepting further candidates.

### 6.2 Four-token worked example

| Token | Draft q | Target p | Accept prob | Direct accept prob |
|---|---|---|---|---|
| A | 0.50 | 0.30 | 0.60 | 0.30 |
| B | 0.30 | 0.20 | 0.6667 | 0.20 |
| C | 0.10 | 0.30 | 1.00 | 0.10 |
| D | 0.10 | 0.20 | 1.00 | 0.10 |
| Total | 1.00 | 1.00 | — | **0.70** |

A and B already match the Target probabilities; C is short by 0.20 and D by 0.10, and the remaining 0.30 rejection mass must be redistributed.

### 6.3 Residual distribution and the lossless proof

```text
p_residual(x) = max(p(x) - q(x), 0) / Σ_y max(p(y) - q(y), 0)
```

Plugging in: `p-q = [-0.20, -0.10, 0.20, 0.10]` → clamp to `[0, 0, 0.2, 0.1]` → normalise to `[0, 0, 0.6667, 0.3333]`.

| Token | Direct accept | Post-rejection | Final output | Target original |
|---|---|---|---|---|
| A | 0.30 | 0 | 0.30 | 0.30 |
| B | 0.20 | 0 | 0.20 | 0.20 |
| C | 0.10 | 0.30 × 0.6667 = 0.20 | 0.30 | 0.30 |
| D | 0.10 | 0.30 × 0.3333 = 0.10 | 0.20 | 0.20 |

The identity:

```text
P_output(x) = min(p(x), q(x)) + max(p(x) - q(x), 0) = p(x)
```

That is exactly what "lossless" means: **the output probability distribution is preserved**, not that each sampling draws an identical token sequence.

## 7. Ragged Verify: Static or Compact

Confidence scheduling gives each request a different Verify Length, forming a ragged batch. With candidate lengths 7 / 3 / 1, the Target Query Lengths including the Anchor are 8 / 4 / 2.

| Dimension | Static Ragged Verify | Compact Ragged Verify |
|---|---|---|
| Tensor shape | Fixed | Dynamic or bucket-aligned |
| Token layout | Fixed width per request | Valid tokens packed contiguously |
| Padding | Present | Little or none |
| Valid token density | Lower | Higher |
| Graph capture | Easier | Dynamic shape to handle |
| Attention metadata | Fixed width is simpler | Needs request boundaries and offsets |

<div class="fig">
<svg viewBox="0 0 680 240" width="100%" role="img" font-family="-apple-system,PingFang SC,Microsoft YaHei,sans-serif">
  <title>Static versus Compact Ragged Verify layouts</title>
  <desc>Top: Static gives each of three requests a fixed width of 8 columns with padding. Bottom: Compact packs valid tokens contiguously and separates requests by offset.</desc>
  <text x="20" y="20" font-size="13" font-weight="500" fill="#412402">Static Ragged Verify (fixed width 8, padded)</text>
  <g>
    <rect x="20" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="76" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="132" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="188" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="244" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="300" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="356" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="412" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
    <rect x="20" y="62" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="76" y="62" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="132" y="62" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="188" y="62" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="244" y="62" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="300" y="62" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="356" y="62" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="412" y="62" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/>
    <rect x="20" y="92" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="76" y="92" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="132" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="188" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="244" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="300" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="356" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="412" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/>
  </g>
  <text x="440" y="49" font-size="11" fill="#444441">Req0 ｜ valid 8</text>
  <text x="440" y="79" font-size="11" fill="#444441">Req1 ｜ valid 4</text>
  <text x="440" y="109" font-size="11" fill="#444441">Req2 ｜ valid 2</text>

  <text x="20" y="152" font-size="13" font-weight="500" fill="#412402">Compact Ragged Verify (valid tokens contiguous)</text>
  <g>
    <rect x="20" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="76" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="132" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="188" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="244" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="300" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="356" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="412" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
    <rect x="468" y="164" width="56" height="26" fill="#EAF3DE" stroke="#639922" stroke-width="0.5"/><rect x="524" y="164" width="56" height="26" fill="#EAF3DE" stroke="#639922" stroke-width="0.5"/><rect x="580" y="164" width="56" height="26" fill="#EAF3DE" stroke="#639922" stroke-width="0.5"/><rect x="636" y="164" width="20" height="26" fill="#EAF3DE" stroke="#639922" stroke-width="0.5"/>
  </g>
  <g>
    <rect x="20" y="196" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="76" y="196" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
    <rect x="132" y="196" width="56" height="26" fill="#FAEEDA" stroke="#BA7517" stroke-width="0.5"/><rect x="188" y="196" width="56" height="26" fill="#FAEEDA" stroke="#BA7517" stroke-width="0.5"/>
  </g>
  <text x="20" y="238" font-size="11" fill="#444441">Blue = Req0(8) ｜ Green = Req1(4) ｜ Orange = Req2(2) ｜ 14 valid tokens total, no padding; the cost is dynamic shape and offset metadata</text>
</svg>
</div>

## 8. State update: what gets written back after a round

Suppose this round verifies `[E, F, G, H, I, J, K, L, M]`, the first three candidates `F G H` are accepted, the fourth `I` is rejected and the Target corrects it to `I'`; the round then emits `[F, G, H, I']`.

- **Target KV Cache**: the verify forward computed KV for every input position, but only the **Anchor plus the accepted prefix** (`E F G H`) may be kept as valid history.
- **Draft Context KV Cache**: verify also extracts the designated layers' hidden states, `H_verify ∈ R^{8×5H_t}`; keep only the four rows `E F G H` → `H_accepted ∈ R^{4×5H_t}` → Feature Fusion gives `C_new ∈ R^{4×H_d}` → each layer produces new context KV, appended and managed by the sliding window.

**One trap worth remembering**: the temporary KV produced at MASK positions inside the current draft block must **not** become next round's confirmed-history context KV. Next round's context KV may only come from hidden states that the Target has confirmed and computed.

Next round: the Target has completed `[A..H]`, the Anchor becomes `I'`, the draft input is `[I', MASK×7]`, and the loop repeats.

## 9. The Kunlunxin P800 engineering port (GLM-5.2 Dspark / SGLang)

### 9.1 Background

| Item | Value |
|---|---|
| Hardware | Kunlunxin P800 |
| Target model | GLM-5.2 |
| Draft model | GLM-5.2 Dspark Speculator |
| Framework | SGLang (the Kunlun branch based on v0.5.8) |
| Deployment | PD disaggregation |
| Attention | Target MLA + DSA, Draft MHA + SWA |
| Goals | correctness, framework compatibility, performance |

This section is entirely new relative to the first eight episodes: **what blocks the algorithm on a domestic accelerator is not the math, it is where the KV lives, how the cache moves, and how it crosses nodes.**

### 9.2 Practice one: a 34-page ring buffer for Draft KV Cache

Every layer of the draft is sliding-window attention (SWA=2048), which means history KV only needs the most recent window. Therefore:

- Allocate a **fixed 34 pages** of KV per request (not pre-allocated by max context length);
- As generation advances, **overwrite pages that have slid out of the window** (ring buffer semantics).

The benefit is direct: Draft KV memory is **decoupled from request length** and becomes a constant; a long-context request does not pay a second linearly growing KV. The cost is ring pointer bookkeeping and checking whether a page is still in-window before writing.

### 9.3 Practice two: SIDECAR HiCache for the DSpark draft

SIDECAR is a **draft storage and movement path attached alongside the Target's existing HiCache path**:

- it has **its own buffer and controller**;
- it has **no independent radix tree** (prefix matching still walks the Target tree);
- it **does not own Host slot allocation** (Host slots are allocated by the Target side and borrowed by the draft).

In other words, the draft L2/host cache is a sidecar hanging off the Target HiCache rather than a second full cache system. The draft's context KV gets the benefit of tiered-cache hits without a second prefix tree and its metadata and consistency problems.

### 9.4 Practice three: PD disaggregation and parallel-strategy compatibility

Three concrete blockers:

1. **KV transfer under PD disaggregation**: the Target is MLA and the draft is MHA, so KV **shape, head count and page layout all differ**. One transfer path cannot serve both — buffer registration, source rank selection, head sharding and destination page addressing must be handled separately to get a correct cross-node transfer.
2. **Hidden-state organisation under Prefill CP**: CP (context parallel) splits computation along the token dimension, but draft KV injection needs **complete, ordered** token features. The aux hidden states computed by each rank must be reordered/aggregated into original token order before Feature Fusion.
3. **Multi-parallel compatibility**: under TP/DP/EP combinations the draft and Target may shard differently (for example draft head slicing or KV head sharding), and each must be aligned.

## 10. Summary: mechanism → objective → engineering concern

| Mechanism | Objective | Engineering concern |
|---|---|---|
| Context KV Injection | Cut repeated context compute | hidden-state capture, KV projection |
| Parallel Draft Backbone | Cut Draft latency | block attention, MHA backend |
| Sliding Window Attention | Bound history attention cost | window mask, KV cache management |
| Markov Head | Raise acceptance length | logits bias, sampling |
| Confidence Scheduling | Cut wasted verify cost | dynamic verify length |
| Ragged Verify | Raise effective compute ratio | compact layout, graph capture |
| State Update | Keep speculative decoding correct | KV slot, position, accept length |

Mapped onto the three performance terms from ep4: **Block Parallel Draft lowers `T_draft`, Markov Head raises `E[τ]`, Confidence Scheduling lowers `T_verify`**. The three Kunlun practices (ring pages, SIDECAR, PD/CP movement) are what stop memory, cache and communication from eating those gains on a real cluster.

## 11. Closing line

**`E[τ]=1+Σa_i` is the revenue of this system and `T_draft+T_verify+T_overhead` is the cost; the Confidence Scheduler is solving a marginal-return problem — going from k=5 to k=8 raises revenue by only 9.18%, so any verify that costs more than 9.18% in time is a net loss.** Making that arithmetic balance on a domestic accelerator takes a 34-page ring Draft KV, a SIDECAR attached to the Target HiCache, and KV movement that treats MLA and MHA separately.

> This post is Ep9 of Speculative Decoding Notes. Earlier: [ep4 DSpark deep dive](../ep4-dspark), [ep7 MTP and confidence heads](../ep7-mtp-dspark), [ep8 DFlash 2 and the combine question](../ep8-dflash2-and-combining); for scheduler-side deployment see also [fw10 DeepInfer](../fw10-deepinfer). Back to the series index: [Speculative Decoding Notes](../).
