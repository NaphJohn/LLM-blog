---
title: "Multimodal Decoding Notes (7): MiniMax H3 and Context IR — Turning Prompt Engineering into a Compiler Problem"
description: "Continuing from (6) on video-generation architecture, this post tears down the layer of MiniMax H3 that is easiest to skip and most decisive for output quality: H3-Context-IR. It compiles free-form multimodal input (text / images / video / audio) into a structured Context Intermediate Representation that H3-Base can execute directly. Its three fields — integrated_multimodal_description, overall_soundscape, non_diegetic_music — split apart exactly the three things that are physically different: shot-bound synchronous sound, persistent ambience, and score only the audience hears. The post covers what IR means as a compiler term, the three-module pipeline (Context-IR to H3-Base 768p to Regenerate-2K), the engineering details of the 33B dense single-stream Omni Transformer (f16t4d24 VAE / 40 Hz audio latents / MM-RoPE / 13B of prunable AdaLN), and why 2K is done by in-context regeneration rather than super-resolution."
pubDate: 2026-12-07
series: Multimodal Decoding Notes
lang: en
altLang: zh
altHref: /blog/mm7-minimax-h3-context-ir
layout: ../../../layouts/BlogPost.astro
---

## 0. Why H3 Gets Its Own Chapter

(6) took apart "how a video model is built" — MAGI-2's single stream versus Seedance 2.5's dual branch, with the focus on **the model itself**.

What is surprising about H3 is that its model proper is the simplest of this group. A 33B **dense** single-stream Transformer, with no modality-specific structure in the attention or FFN layers at all; modality-specific parameters appear only in the input/output layers and the AdaLN branch. In an era where everyone is stacking MoE and dual branches, this is almost contrarian minimalism.

So where does the capability come from? The official README splits the system into three modules, and the first one answers it:

> **H3-Context-IR**: as inputs grew more complex, we built a dedicated system to deeply understand and optimize the multimodal instruction and convert it into a form H3 can readily understand — the Context Intermediate Representation — for generation.

**H3's core engineering innovation is not inside the model. It is in front of the model.** It turns the gap between "a pile of images, video, audio and a sentence the user tossed in" and "a structured instruction the model can execute efficiently" into an explicit, standalone system. That gap used to be filled by human labor called "prompt engineering" — people writing prompts were effectively doing a compiler's job, nobody just called it that.

This chapter pries that layer open, and covers the engineering of H3-Base and Regenerate-2K along the way, since they extend the same design philosophy.

## 1. The Three-Module Pipeline

The official definition is very clean — one three-stage pipeline:

<div class="fig">
<svg viewBox="0 0 680 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="The MiniMax H3 three-module pipeline: Context-IR to H3-Base 768p to Regenerate-2K">
  <defs>
    <marker id="h3a" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="24" font-size="15" font-weight="700" fill="#1a1a1a">MiniMax H3: a three-stage pipeline whose first stage lives outside the model</text>

  <rect x="20" y="48" width="180" height="56" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="110" y="70" text-anchor="middle" dominant-baseline="central" font-size="12" font-weight="700" fill="#444441">free-form input</text>
  <text x="110" y="90" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#5F5E5A">text / up to 9 img / 3 vid / 3 aud</text>

  <line x1="204" y1="76" x2="228" y2="76" stroke="#888780" stroke-width="1.5" marker-end="url(#h3a)"/>

  <rect x="232" y="40" width="196" height="72" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.6"/>
  <text x="330" y="62" text-anchor="middle" dominant-baseline="central" font-size="12.5" font-weight="700" fill="#3C3489">1. H3-Context-IR</text>
  <text x="330" y="82" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#3C3489">hosted preprocessing (not open source)</text>
  <text x="330" y="100" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#534AB7">parse, correlate, serialize to IR</text>

  <line x1="432" y1="76" x2="456" y2="76" stroke="#888780" stroke-width="1.5" marker-end="url(#h3a)"/>

  <rect x="460" y="40" width="200" height="72" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.6"/>
  <text x="560" y="62" text-anchor="middle" dominant-baseline="central" font-size="12.5" font-weight="700" fill="#085041">2. H3-Base</text>
  <text x="560" y="82" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#0F6E56">33B dense single-stream Omni Transformer</text>
  <text x="560" y="100" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#0F6E56">joint audio + video at 768p</text>

  <path d="M560 116 L560 140" fill="none" stroke="#888780" stroke-width="1.5" marker-end="url(#h3a)"/>

  <rect x="460" y="144" width="200" height="72" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.6"/>
  <text x="560" y="166" text-anchor="middle" dominant-baseline="central" font-size="12.5" font-weight="700" fill="#0C447C">3. H3-Regenerate-2K</text>
  <text x="560" y="186" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#185FA5">768p result plus original context</text>
  <text x="560" y="204" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#185FA5">fed back for 2K regeneration, not super-res</text>

  <rect x="20" y="140" width="404" height="76" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.2"/>
  <text x="222" y="162" text-anchor="middle" dominant-baseline="central" font-size="11.5" font-weight="700" fill="#633806">Why a separate module at all?</text>
  <text x="222" y="182" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#854F0B">Context-IR relies on a multi-stage workflow and multiple hosted models</text>
  <text x="222" y="200" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#854F0B">so it is explicitly not part of the open-source release; API only</text>

  <rect x="20" y="236" width="640" height="48" rx="8" fill="#FBEAF0" stroke="#993556" stroke-width="1.2"/>
  <text x="340" y="252" text-anchor="middle" dominant-baseline="central" font-size="11" font-weight="700" fill="#72243E">Output: 4-15 s, short side 768 px by default (2K needs stage 3), 24 FPS, 32 kHz stereo, 11 dialogue languages</text>
  <text x="340" y="270" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#993556">What ships open is stage 2's weights (VisualVAE / AudioVAE / Encoder); stage 1 is API only; stage 3 rides on stage 2</text>
</svg>
<p class="cap">Fig. 1: H3's three-stage pipeline. Stage 1 handles understanding and orchestration, compiling free-form multimodal input into the Context Intermediate Representation. Stage 2 uses a 33B dense single-stream Omni Transformer to generate 768p audio and video jointly. Stage 3 sends the 768p result back into the model together with the original context and regenerates at 2K in-context. Stage 1 is unshipped because it depends on multiple hosted models and services.</p>
</div>

The division of labor reduces to one line: **stage 1 is the compiler, stage 2 is the executor, stage 3 is "run the same executor a second time, in a finer coordinate system."**

The counterintuitive part of that split is stage 3. The conventional industry approach to high resolution is to attach a separate super-resolution module — generate low-res first, then have another model "guess" the pixels up. H3 does not take that path, and the official reasoning is direct: letting the base model regenerate its own low-resolution result in-context maximizes reuse of the generative capability H3 already learned, while carrying the **original multimodal context** into the high-resolution pass — so the information super-resolution can only guess at (small text, fine texture) is **grounded** in regeneration.

In other words: **resolution upscaling has been absorbed as a form of task generalization, rather than bolted on as a dedicated model.**

## 2. Where the Word "IR" Comes From

"Context Intermediate Representation" is not a metaphor. It maps precisely onto a core role in compiler theory.

The problem a compiler solves: there is a structural gap between **the high-level language a human writes** (clear intent, but ambiguous to a machine) and **the instructions a machine executes efficiently** (precise, but unreadable to a human). The **IR (Intermediate Representation)** is the layer in between: it preserves enough semantics not to lose the source program's intent, while being regular enough for the optimizer and code generator to consume directly.

Lay the mapping table out and H3-Context-IR's position becomes obvious:

| Compiler | H3-Context-IR |
|---|---|
| source program (C / Python) | the user's multimodal input: text, images, reference video, audio |
| front end (lexer / parser) | instruction parsing, cross-modal correlation, temporal understanding, complex logical reasoning |
| **IR (intermediate representation)** | **Context Intermediate Representation** |
| optimizer (optional completion) | fills in missing or underspecified semantic details without drifting from the original intent |
| instructions the target can execute | the structured sequence H3-Base consumes directly |
| code generation | 768p audio-video generation |

The most valuable thing about the analogy is that **it explains why this layer has to exist separately.**

A compiler does not fold "optimization" and "code generation" into one giant function, because IR is a **stable interface** — the front end can swap languages, the back end can swap architectures, and as long as the IR's shape holds, the two evolve independently. H3's design is the same: the modality combinations users throw in will keep getting weirder (9 images + 3 videos + 3 audio clips + one sentence), and the base model's architecture will turn over, but the IR's shape is the stable contract between them.

And the reason prompt engineering is fragile is precisely that it is **compilation done by hand**: the prompt writer translates intent into a form the model can eat through experience and trial and error — no IR, no optimizer, no reusability. H3 systematizes it: the output of that step is a determinate structure, not "a reasonably well-written paragraph."

## 3. What the Context IR Looks Like: Three Fields

The official spec gives two shapes: **three fields** for pure-text / first-last-frame tasks, and **six fields** for the full-reference mode (Ref2VA). Start with the three, since they show the cut most clearly.

```text
integrated_multimodal_description: [Shot 1] ... [Shot 2] At 00:04.500, ...
overall_soundscape: ...
non_diegetic_music: ...
```

The field order is fixed and non-interchangeable. Where that cut falls is the highest-information-density part of the whole design:

| Field | What it holds | Physical nature |
|---|---|---|
| **integrated_multimodal_description** | the shots: composition, subject, environment, action, camera movement, plus "what you hear at a specific moment" (with timestamps) | **shot-bound synchronous sound** — the source is in the scene, at that frame |
| **overall_soundscape** | ambience and foley: room tone, rain, traffic, a fridge humming | **the scene's persistent sound floor** — no clear onset, holds throughout |
| **non_diegetic_music** | score: style, instrumentation, tempo, emotional arc | **outside the scene, inaudible to the characters** — exists only for the audience |

These three fields are not a formatting habit for a three-part prompt. They are cut **along the physical nature of the sound-image relationship**. That is exactly the property an IR should have: the split is grounded in the objective structure of meaning, not in writing convenience.

The most common mistake now has an explanation: **writing score into the soundscape field** tells the model there is literally a band playing in the room, and what comes out sounds like a speaker off-screen. Conversely, documentary-feeling material often needs `non_diegetic_music: none` — a perfectly legitimate instruction that almost nobody uses proactively.

Ref2VA's six fields extend the same idea, with three extra sections handling the "asset contract":

| Section | Responsibility |
|---|---|
| `subject_definitions` | define what is being referenced and its label: what `<Subject 1>` is, and which image its appearance comes from |
| `summary` | a bracketed task-type prefix summarizing the task, target video, and main reference relations |
| `retention_analysis` | declare retention strength item by item: `fully_preserved` / `weak_reference` / `partially_copy` / `reference` |
| `detailed_description` | describe picture, action, sound, dialogue shot by shot in playback order (the main body) |
| `overall_soundscape` | ambience and physical sound |
| `non_diegetic_music` | score only the audience hears (`N/A` when none) |

**`retention_analysis` is the most engineered field of the set.** Multi-reference is "the most powerful and most failure-prone" mode precisely because an asset's role is inherently ambiguous: a portrait can supply a face, a hairstyle, clothing, body proportions — or should supply only "who this person is"; a reference video can supply motion, camera path, editing rhythm, but its performer and background must not leak into the new piece at all. Left vague, the model can only guess.

`retention_analysis` turns that into an explicit declaration — **every asset, every piece of information, must have its retention strength pinned down.** This is the same thing as type annotations in a compiler: a type is not a comment for the programmer, it is a contract the compiler enforces.

## 4. H3-Base: Engineering Details of the 33B Dense Single Stream

The model's design philosophy compresses into one official line: **"for scalability and generalization, we adopted a relatively simple Transformer block design."**

The specs:

| Item | Value |
|---|---|
| parameters | **33B dense, single-stream** |
| of which AdaLN-related branches | ~**13B** |
| attention / FFN | **no modality-specific structure whatsoever** |
| modality-specific parameters | only in the input/output layers and AdaLN branch |
| positional encoding | **MM-RoPE**, three-dimensional (t, h, w) |
| visual tokenizer | H3-VisualVAE, **f16t4d24** (16x spatial / 4x temporal / 24 latent channels) |
| visual patchify | 1 x 2 x 2, giving an effective **32x spatial downsample**, temporal still 4x |
| audio tokenizer | H3-AudioVAE, per channel 32 kHz to **40 Hz** latent sequence; left and right share one encoder/decoder |
| text encoder | H3-Encoder, reusing Qwen3-VL-32B pre-trained weights |

Three engineering points worth separating out:

**1. 13B parameters sit in the AdaLN branch, and inference can skip loading them entirely.**

This is H3's neatest defusing of "33B sounds heavy." AdaLN (Adaptive Layer Norm) modulation outputs can be **precomputed and cached** — they depend only on the conditioning signal, not on the current token. So in an inference-only deployment, those 13B weights never need to enter memory.

The effect: **nominally 33B, with an inference-side burden closer to 20B.** Combined with AdaLN pruning and NVFP4/INT8 quantization, the community has already run H3-Base on a single 24 GB card. This is not "the model is small" — it is **re-sorting parameters by whether they must participate in every step of compute**, the same move as MSA2's "compress no KV, only select important positions" in fa12, applied at a different level: first see clearly which compute is necessary.

**2. Modality-specific structure appears only at the two ends; the middle is fully shared.**

There is no modality-specific structure in the attention and FFN layers. That means audio and video are processed **isomorphically** inside the Transformer — they are just tokens from different tokenizers in the same sequence, running through identical weights. Modality differences are compressed to the input end (each VAE) and the output end (each unpatchify / decode).

Compare Seedance's dual branch from (6): different modalities go through different networks and are fused at the end. H3 is the opposite: different modalities go through the same network and only fork at the two ends. The former can allocate capacity per modality; the latter generalizes better — **because any cross-modal regularity can be learned inside shared weights, with no fusion layer to design.**

The cost is clear too: a single stream means audio and video compete for attention budget in one sequence. H3 compensates with modality-specific AdaLN, which the official material calls "improving generation quality at relatively low additional training and inference cost." **Note it does not use a "fusion module" but "conditional modulation"** — a lighter move: change the per-layer scale and shift, not the network topology.

**3. Native sparse attention arrives in the final training stage, but the implementation is not open.**

Officially: the last training stage introduced native sparse attention to cut long-sequence compute cost, but the sparse attention implementation **is not included in the initial open-source release and will ship separately in a later update.**

That means the open version available today has no long-sequence optimization. Fold this into any local deployment assessment — **do not use current measured throughput to infer its capability ceiling.**

## 5. Regenerate-2K: Why Not Super-Resolution

This deserves its own section, because it is another demonstration of model-system co-design.

The mainstream high-resolution approach is a process of **one-way information loss**: details dropped during low-resolution generation (small text, fine texture, distant faces) can only be guessed from priors by the super-resolution module. How well it guesses depends on how many similar samples it has seen — **and has nothing to do with your original context.**

Regenerate-2K takes the other path:

```text
768p result  +  original multimodal context (user's reference images / video / audio)
                        |
                        v
              sent back into H3 itself
                        |
                        v
        regenerate the 2K output in-context
```

The key difference is that "+ original context." A super-resolution model's input is only the low-res image; regeneration's input is **the low-res image plus the original intent plus the original reference assets**. So what the small text should say, what the fabric texture should be, what that face should look like — the answers were in the original references all along, no guessing required.

**This is a design that redefines "raising resolution" as "regenerating under the full context."** It adds no model, only another inference pass — same weights, same interface, paying in compute and gaining in information fidelity.

It also has a clear cost structure: **the 2K tier costs roughly 2x-plus the 768p pass** (4x the pixels to generate), which is why the official workflow makes it an optional second step rather than the default path. It also explains why Seedance's native 4K in (6) is so expensive — high resolution, whether via super-resolution or regeneration, costs real money either way.

## 6. Reading It Against fa12 (MiniMax M4)

Two releases from the same company, not far apart, showing model-system co-design in two opposite directions:

| Dimension | M4 (fa12) | H3 (this post) |
|---|---|---|
| task | multimodal **understanding** + language generation | multimodal **generation** (audio-video) |
| where co-design bites | **back end**: MSA2 + MFlashKV, pushing KV to SSD | **front end**: Context-IR, compiling input into structured IR |
| assumed core bottleneck | HBM capacity | semantic fidelity of the input |
| mechanism | change model architecture to fit the storage medium (16 tokens = 4 KiB) | add a compilation layer to fit the model interface |
| open-source status | weights unreleased | Base weights open, Context-IR not |

The two directions are two faces of one judgment: **once the model's own capability gains start diminishing at the margin, the payoff moves outside the model — either down into storage and systems (M4) or up into input and interface (H3).**

There is also a neat symmetry: M4 trained 28 domain specialists and distilled them back into one model via MOPD (**scale-out then scale-in**), while H3 splits one complex system into three modules, two of which expose only an interface (**one model, three usages**). The first does divide-and-conquer-then-merge on the training side; the second does layered decoupling on the inference side. Both are practice of "do not expect one monolithic network to solve everything."

## 7. Open Questions and Sourcing Caveats

| Item | Symptom | My read |
|---|---|---|
| "the DeepSeek moment for video models" | community phrasing, not official | emotional framing; not a basis for technical judgment |
| "the kill line" (斩杀线) | media coinage | same. What is hard is the spec table, not the adjectives |
| Context-IR's internals | officially not open source | observable only through API behavior, or rebuilt per the prompt guide. **Any detail about "which models Context-IR uses internally" is speculation** |
| sparse attention | officially "shipping separately later" | absent from the current open release; leave headroom when assessing long-sequence performance |
| 33B vs real inference burden | 13B in AdaLN, precomputable and cacheable | "33B" is not the real memory threshold at inference; do not turn it into a selection conclusion |
| community benchmarks | "runs on Colab L4 / 24 GB" and similar | third-party; reproduce yourself. The official material does not give these figures |

## 8. Series Navigation

```text
(1) Foundations & alignment  -> multimodal = extending the generation space beyond text
(2) VLM evolution            -> ViT / CLIP / LLaVA: the see-and-say standard
(3) Generative models        -> diffusion / GAN: the principle layer of drawing
(4) VLA + world models       -> RT-2 -> pi0.7 -> HiF-VLA: act, and think before acting
(5) Efficiency + frontier    -> attention / inference optimization / on-device / RL
(6) Video-gen architecture   -> single stream vs dual branch: how a 30-second clip with sound is built
(7) Context IR               -> prompt engineering as a compiler: the layer before the model
```

(6) looks at "how the model is built inside"; (7) looks at "how input is prepared before the model." Together they form one complete video-generation chain — **from one sentence a user types, to one frame you can play.**

What comes next: an operator-level teardown of H3's sparse attention once that implementation ships (against the op series); or a comparison of Ref2VA's six-field contract with ControlNet-style multi-condition control — the former declares retention strength, the latter injects structural maps, two paradigms for the same problem (how to control precisely).

> Related posts: fa12 (MiniMax M4, model-system co-design from the same company), mm6 (the architectural fork in video generation), fw9 (Wan2.2 dual-expert MoE and the vllm-omni deployment side), op3 (EagleQBSA quantization x sparsity).
