---
title: "RL Training Notes (2): CISPO — Clipping Importance-Sampling Weights Instead of Tokens"
description: "CISPO (Clipped Importance Sampling Policy Optimization) is the RL algorithm MiniMax introduced in the M1 paper. It fixes a hidden flaw in PPO and GRPO: in long reasoning chains, low-probability but critical turn words (However, Wait, Recheck, Aha) make the policy ratio explode, get clipped away, and permanently lose gradient, so the model never learns to reflect. CISPO clips the importance-sampling weight itself (capping the scalar rho) instead of clipping the token update, preserving every token's gradient contribution. Official results: on Qwen2.5-32B it beats GRPO and DAPO with roughly 2x speedup, reaching DAPO-level performance in half the training time; M4 keeps CISPO for large-scale training stability. This post explains the changed quantity, the objective comparison, the critical-token mechanism, the FP32 repair, and ties it to the GRPO objective in rl1 and the MOPD training stack in fa12."
pubDate: 2026-12-04
series: RL Training Notes
lang: en
altLang: zh
altHref: /blog/rl2-cispo
layout: ../../../layouts/BlogPost.astro
---

## 0. One-Sentence Positioning

**CISPO (Clipped Importance Sampling Policy Optimization)** is the reinforcement-learning algorithm MiniMax introduced in the M1 paper (2025). It makes exactly one change, but it lands right on the soft spot of PPO / GRPO:

> PPO / GRPO clip the **policy-update magnitude**, and in doing so they wipe out the gradient of the **low-probability but critical** turn words in long reasoning chains (However, Wait, Recheck, Aha). CISPO clips the **importance-sampling weight itself**, preserving every token's gradient contribution while still capping how big the gradient can get.

In one line: **do not decide "should this token be learned" by clipping; only cap "how big is this token's gradient weight."**

It sits one grid square away from the GRPO of rl1 on the same map — GRPO deletes the Critic (using within-group relative ranking as the advantage), while CISPO fixes "whether to keep this token's gradient." The two can stack.

## 1. The Problem: PPO / GRPO Clipping Kills the Gradient of Critical Tokens

Recall the core of PPO from rl1. PPO's goal is to stop one update from moving too far, by clipping the policy ratio `r_t = pi_theta(a_t|s_t) / pi_old(a_t|s_t)`:

```text
L_CLIP = E[ min( r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t ) ]
```

GRPO keeps the same clip structure, only swapping the advantage `A_t` for within-group normalization (`A_i = (r_i - mean)/std`) and deleting the Critic. **But the clipped quantity does not change: it is still the policy ratio `r_t`.**

That is exactly where the trouble is. During RL (especially the R1-Zero / DAPO-style long-chain reasoning RL), MiniMax observed:

- the value of a long reasoning chain is heavily concentrated in a few **turn tokens** — `However`, `Wait`, `Recheck`, `Aha` — the words marking "reflect / correct / change approach";
- but these words are **low-probability** under the old policy `pi_old` (the model is not yet good at reflecting);
- when the new policy `pi_theta` tries to raise their probability, `r_t = pi_theta / pi_old` becomes **large**;
- so `clip(r_t, 1-eps, 1+eps)` cuts them, and `min(...)` picks the smaller clipped value → **these tokens' gradient contribution drops to zero**.

Worse: **once clipped, a token loses gradient "forever"** — its probability never rises, so `r_t` stays large, so it gets clipped again next round. A dead loop. The model never learns to say "However," which means it never learns real reasoning turns.

<div class="fig">
<svg viewBox="0 0 680 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="GRPO clips the policy ratio and kills critical-token gradient, while CISPO clips the importance-sampling weight and preserves it">
  <defs>
    <marker id="cispoa" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">The same turn words, two clip targets, two outcomes</text>

  <rect x="30" y="46" width="300" height="218" rx="12" fill="#FBEAF0" stroke="#993556" stroke-width="1.2"/>
  <text x="180" y="68" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#72243E">PPO / GRPO: clip the ratio r_t</text>
  <text x="180" y="92" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">clip(r_t, 1-eps, 1+eps) truncates the update</text>
  <text x="180" y="118" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">low-prob key words make r_t large, get cut</text>
  <rect x="60" y="136" width="240" height="54" rx="8" fill="#F5CDDC" stroke="#993556" stroke-width="1.2"/>
  <text x="180" y="156" text-anchor="middle" dominant-baseline="central" font-size="11" font-weight="700" fill="#72243E">However / Wait / Aha: gradient to zero</text>
  <text x="180" y="174" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">clipped again next round, never learns to turn</text>
  <rect x="60" y="202" width="240" height="44" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="180" y="224" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#444441">side effect: reflection never emerges</text>

  <rect x="350" y="46" width="300" height="218" rx="12" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="500" y="68" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">CISPO: clip the IS weight rho</text>
  <text x="500" y="92" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">only caps the scalar upper bound</text>
  <text x="500" y="118" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">the token update is no longer truncated</text>
  <rect x="380" y="136" width="240" height="54" rx="8" fill="#9FE1CB" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="500" y="156" text-anchor="middle" dominant-baseline="central" font-size="11" font-weight="700" fill="#085041">However / Wait / Aha: gradient kept</text>
  <text x="500" y="174" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">magnitude capped, contribution not zeroed</text>
  <rect x="380" y="202" width="240" height="44" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="500" y="224" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#444441">result: reflection learned, training faster</text>
</svg>
<p class="cap">Fig. 1: The same low-probability turn words — GRPO clips the policy ratio, zeroes the gradient, and reflection never emerges; CISPO clips the importance-sampling weight's upper bound, keeping the gradient and capping its magnitude.</p>
</div>

## 2. CISPO's Fix: Move the Clip onto the Importance-Sampling Weight

CISPO's change in one line: **move the clip target from "the policy update / policy ratio" to "the importance-sampling weight" scalar itself.**

The official account (the M2.1 technical share) puts it plainly — CISPO's objective "is very similar to REINFORCE," essentially a **REINFORCE with importance-sampling correction in the off-policy setting**:

```text
L_REINFORCE = -E[ rho_t * A_t ]                 # rho_t = pi_theta / pi_old, the IS weight (a scalar)
L_CISPO     = -E[ clip(rho_t, upper) * A_t ]    # clip only the upper bound of rho_t
```

The key difference is two-fold:

1. **PPO / GRPO wrap the clip inside `min` and apply it to the whole "policy ratio x advantage" product**, which effectively "truncates this token's update"; once it hits the upper bound, the token's gradient contribution goes to zero;
2. **CISPO's clip acts only on the scalar `rho_t`**, capping its **upper bound** (so the gradient cannot explode) but **not zeroing it** — a low-probability critical token keeps a (smaller) gradient, letting its probability rise slowly.

So the word "clip" targets different things in the two algorithms: PPO clips the update, CISPO clips the weight.

### The exact objective: put the clip inside a stop-gradient

Those two lines are a sketch of "which quantity changed." Writing out the exact form from the M1 paper makes the structural divergence much clearer:

```text
                     1          [                                                    ]
J_CISPO(theta) = E[ ───────── · Σ  sg[ min(r_{i,t}(theta), c) ] · A_{i,t} · log pi_theta(y_{i,t} | x, y_{i,<t}) ]
                    Σ_i |y_i|    i,t

  where  r_{i,t}(theta) = pi_theta(y_{i,t} | x, y_{i,<t}) / pi_old(y_{i,t} | x, y_{i,<t})   <- IS weight
         sg[·]          = stop-gradient (value forward, no gradient back)
         c              = clipping constant (upper bound)
         Σ_i |y_i|      = total effective tokens across the group
```

Split that expression into three design points, each corresponding to one difference from PPO / GRPO:

| Design point | PPO / GRPO | CISPO | Consequence |
|---|---|---|---|
| **What is clipped** | `min(r·A, clip(r, 1-eps, 1+eps)·A)` — the whole product | only `r` itself, with `sg` blocking the backward pass | gradient **not zeroed**, only capped |
| **Where the gradient comes from** | multiplies `r`; zeroed once clipped | multiplies `log pi_theta`; `r` degrades to a constant weight | critical tokens always have gradient |
| **Normalization denominator** | per token or per sequence | the group's **total effective token count** | removes short/long-trajectory bias |

**Point one: `sg` is the hinge of the whole thing.** Note that CISPO's gradient is taken with respect to `log pi_theta` — `sg[min(r, c)]` is treated as a **constant weight** in the backward pass and is not differentiated. So:

- when `r_{i,t} <= c` (a normal token): the weight is just `r_{i,t}`, equivalent to standard REINFORCE importance-sampling correction, unbiased;
- when `r_{i,t} > c` (a low-probability but critical turn word): the weight is cut down to `c`, so **the gradient shrinks but does not vanish**.

Contrast PPO: on hitting the upper bound, `min` picks the `clip(r)·A` term, and its derivative with respect to theta is identically zero in the region where `r` was truncated — **the gradient disappears entirely**. This is not a difference of "clipping more" versus "clipping less"; it is the difference between **having a gradient and having none**. That is why CISPO can learn "However" and GRPO cannot.

**Point two: why the token-count normalization is necessary.** Under "average per trajectory" weighting, each token's weight gets diluted in long trajectories and inflated in short ones — so while the length distribution is shifting violently during early RL (the model is still learning to write longer CoT), the gradient scale swings wildly. Dividing by the **total effective token count** in the group makes each token's contribution additive and comparable within a batch, independent of trajectory length. GRPO's per-sequence averaging lacks this.

**Point three: only an upper bound `c`, no lower bound `1-eps`.** PPO clips both sides (`1-eps` to `1+eps`) because it wants to limit "how far this step travels." CISPO only needs to cap the upper bound — **the lower-bound case corresponds to "the new policy sharply lowered some token's probability," which is exactly the legitimate case where the gradient should push the other way and needs no clipping.** This is also why it can be written in REINFORCE form: one-sided capping does not break the unbiased direction of importance sampling.

> A note on sourcing: the expression above is organized from the structure of the M1 paper's objective, with notation unified so it lines up against rl1's GRPO formula; the paper may also carry KL / entropy regularizers and specific length-normalization implementation details. What this post pins down is the **structural divergence** (what is clipped, where sg sits, what the denominator is), not a verbatim reproduction.

> A note on sourcing: the expression above is organized from the structure of the M1 paper's objective, with notation unified so it lines up against rl1's GRPO formula; the paper may also carry KL / entropy regularizers and specific length-normalization implementation details. What this post pins down is the **structural divergence** (what is clipped, where sg sits, what the denominator is), not a verbatim reproduction.

## 3. Why a Critical Token Loses Gradient "Forever"

This is the mechanism worth remembering, as a causal chain:

```text
"However" is low-probability under the old policy
        |
        v
the new policy wants to raise it, so r_t = pi_theta / pi_old is large
        |
        v
PPO/GRPO clip(r_t, 1-eps, 1+eps) truncates it, min() picks the clipped value
        |
        v
this token's gradient contribution = 0
        |
        v
probability never rises, so r_t stays large, so it is clipped again (dead loop)
        |
        v
the model never learns to turn / reflect; long-chain reasoning stalls
```

CISPO cuts this loop at the "clip the update" link: `rho_t` is capped, but the gradient is not zeroed, so the critical token slowly accumulates gradient and raises its probability.

## 4. The Companion Fix: FP32 Precision

Beyond CISPO, the M1 paper has an easy-to-miss but engineering-critical companion point: **the LM head must be upgraded to FP32.**

The reason is direct: CISPO keeps the gradient of those low-probability tokens, and those tokens sit exactly in the **extreme low tail of the probability distribution**. Low-probability regions have poor numerical precision (FP16/BF16 rounding errors blow up near zero probability), and once you importance-sample-correct and keep gradients there, the numerical error gets amplified and training destabilizes. Moving the LM head to FP32 gives "keeping low-probability-token gradients" its numerical foundation.

This is one piece with CISPO: **algorithmically "keep the gradient" and numerically "keep enough precision" must go together**, otherwise the gradient you preserved is just noise.

## 5. Measured Results (official)

| Item | Number |
|---|---|
| Baseline | Qwen2.5-32B; CISPO significantly beats GRPO / DAPO at the same training steps |
| Training speedup | roughly **2x** (DAPO-level performance in half its training time) |
| AIME convergence | about **2x** the convergence speed of DAPO |
| M1's whole RL stage | 512 x H800 for three weeks, **$534,700** (an order of magnitude below the initial estimate) |

The most telling line is the M1 one: **a better RL algorithm translated directly into fewer cards, a shorter cycle, and less money.** That is the training-side echo of the M4 report's "inference efficiency and training efficiency are equally important" — every step an RL algorithm saves is real compute.

## 6. How It Relates to M4: CISPO Is the Updater, MOPD Is the Merger

In the just-written fa12 (MiniMax M4), CISPO and MOPD are two different layers; they only make sense together:

- **CISPO** is the **per-model update algorithm** during training: it makes each step stable, correct, and non-destructive to critical-token gradients while the 28 domain specialists each do their own RL;
- **MOPD** is the **cross-model distillation/merging strategy**: it merges the 28 trained specialists into one unified M4 via multi-teacher on-policy distillation.

The M4 report says explicitly that it "continued using CISPO to ensure stability and correctness during large-scale training" — so M4's training stack is: **CISPO handles the single-point training of each specialist, MOPD handles the multi-point merging of 28 specialists, with RL compute at 20% of pre-training and planned up to 50%.**

<div class="fig">
<svg viewBox="0 0 680 240" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="CISPO and MOPD split roles in the M4 RL training stack">
  <defs>
    <marker id="cispob" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">M4 RL stack: CISPO handles the single point, MOPD handles the merge</text>

  <rect x="40" y="52" width="280" height="120" rx="12" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="180" y="76" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">CISPO · updater</text>
  <text x="180" y="98" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">while each domain specialist does RL</text>
  <text x="180" y="116" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">clip IS weight, keep critical-token gradient</text>
  <text x="180" y="134" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">stable, correct per-step update</text>
  <text x="180" y="152" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">across 28 domain specialists</text>

  <rect x="360" y="52" width="280" height="120" rx="12" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.2"/>
  <text x="500" y="76" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#3C3489">MOPD · merger</text>
  <text x="500" y="98" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">multi-teacher on-policy distillation</text>
  <text x="500" y="116" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">merge the 28 specialists into one</text>
  <text x="500" y="134" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">unified M4</text>

  <line x1="320" y1="112" x2="360" y2="112" stroke="#888780" stroke-width="1.5" marker-end="url(#cispob)"/>
  <text x="340" y="100" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#6b7280">trained -></text>

  <rect x="40" y="188" width="600" height="34" rx="8" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.2"/>
  <text x="340" y="206" text-anchor="middle" dominant-baseline="central" font-size="12" font-weight="700" fill="#633806">RL compute = 20% of pre-training (planned up to 50%), Posttrain Bench v1.2 = 38.2</text>
</svg>
<p class="cap">Fig. 2: In the M4 RL stack, CISPO is the per-point updater (used while each of the 28 specialists trains), and MOPD is the multi-point merger (distilling the 28 specialists into one).</p>
</div>

## 7. Connections to the Series

- **rl1 (distributed RL training)**: this post is its algorithm sequel — rl1 covers the engineering of splitting rollout from training, this one covers which quantity the clip should target in the training step. rl1's GRPO objective (group-normalized advantage + clipped policy ratio) is exactly CISPO's comparison baseline.
- **fa12 (MiniMax M4)**: CISPO is the RL algorithm M4 explicitly carries on, forming M4's training stack together with MOPD (multi-teacher distillation), the 28 domain specialists, and 20% RL compute.
- **fa4 (DeepSeek V4)**: V4's CANN-GRPO takes the engineering route of fusing KL correction and reward modeling into one forward pass — a different answer to the same problem (long-chain RL training) as CISPO's "clip the IS weight."
- **sys4 (knowledge distillation)**: MOPD's multi-teacher on-policy distillation has, as its "teachers," the 28 domain specialists trained with CISPO.

> Next, back on the training side: unpack MOPD's multi-teacher on-policy distillation — the on-policy vs off-policy distinction, why multiple teachers can merge, and how it differs from the single-teacher distillation in sys4 (rl3).
