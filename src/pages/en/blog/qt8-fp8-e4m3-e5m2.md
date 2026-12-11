---
title: "Quantization Notes (8): What Exactly Is FP8 — from 8-bit and INT8 to E4M3 and E5M2"
description: "Is 8-bit the same as FP8. Which is bigger among FP8, INT8, FP16 and BF16. What is the actual difference between E4M3 and E5M2. These three questions are three steps on one ladder. This post starts with the most basic distinction: 8-bit is a bit width while FP8 is a format, and they live on different levels. It then gives three different orderings of bigger (bit width, numeric range, precision), explaining why BF16 matches FP32 range while FP16 is the most precise. Finally it uses scientific notation and a ruler to make E4M3 and E5M2 concrete, landing on the engineering split of E4M3 for weights and E5M2 for gradients."
pubDate: 2026-12-11
series: Quantization Notes
lang: en
altLang: zh
altHref: /blog/qt8-fp8-e4m3-e5m2
layout: ../../../layouts/BlogPost.astro
---

## 0. The One-Line Thread

What trips people up in quantization discussions is rarely the algorithm. It is **concept layering**. The question Is 8-bit the same as FP8 looks elementary, but answer it wrong and every later judgment about bit width, range and precision shifts with it.

```text
Level one: what is 8-bit          -> bit width (how many binary digits)
Level two: what are FP8 / INT8     -> format (how those 8 bits are interpreted)
Level three: what are E4M3 / E5M2  -> two concrete splits inside FP8
```

The three questions map exactly onto those three steps. This post walks up the ladder: first separate bit width from format, then split bigger into three distinct comparison axes, and finally land on how the 8 slots inside FP8 get divided.

<div class="keybox">
<strong>The verdict up front:</strong> bit width is read from the number in the name, <strong>range is read from the exponent bits, and precision is read from the mantissa bits</strong> — the three orderings are completely different. FP8 is always 8-bit, but 8-bit is not always FP8. E4M3 and E5M2 are both 8 bit, with one spending slots on precision and the other on range. Hold those three sentences and terms like 8-bit quantization versus FP8 training will stop blending together.
</div>

## 1. Question One: Is 8-bit FP8?

**No. 8-bit is a bit width; FP8 is one format for 8-bit floating point. The first is the container, the second is one way to fill it.**

8-bit only says one thing: a number is stored in 8 binary digits (1 byte). It does not say how to interpret those 8 bits — as an integer, as floating point, or as fixed-point:

```text
8-bit (8 binary digits, 1 byte)
├── INT8        integer, uniform steps, range -128..127 or 0..255
├── FP8         floating point, non-uniform steps
│   ├── E4M3    4 exponent bits + 3 mantissa bits
│   └── E5M2    5 exponent bits + 2 mantissa bits
└── Fixed-point 8-bit  e.g. Q formats (Q2.6 and others), decimal point fixed by convention
```

<div class="fig">
<svg viewBox="0 0 680 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="8-bit is a bit-width concept branching into INT8, FP8 and fixed-point 8-bit, with FP8 further split into E4M3 and E5M2">
  <text x="20" y="24" font-size="14" font-weight="700" fill="#1a1a1a">8-bit is how many slots; FP8 is how the slots are interpreted</text>
  <text x="20" y="44" font-size="11" fill="#6b7280">Bit width is the upper concept, format is its concrete implementation; inclusion, not synonymy</text>

  <rect x="250" y="62" width="180" height="44" rx="8" fill="#f3f4f6" stroke="#9ca3af" stroke-width="1"/>
  <text x="340" y="80" font-size="13" font-weight="700" fill="#1a1a1a" text-anchor="middle">8-bit</text>
  <text x="340" y="96" font-size="10.5" fill="#6b7280" text-anchor="middle">one byte per value</text>

  <path d="M340 106 V132 H155 V152" fill="none" stroke="#9ca3af" stroke-width="1.4"/>
  <path d="M340 106 V132 H340 V152" fill="none" stroke="#9ca3af" stroke-width="1.4"/>
  <path d="M340 106 V132 H525 V152" fill="none" stroke="#9ca3af" stroke-width="1.4"/>
  <path d="M340 132 H155 M340 132 H525" fill="none" stroke="#9ca3af" stroke-width="1.4"/>

  <rect x="60" y="152" width="190" height="44" rx="8" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/>
  <text x="155" y="170" font-size="12.5" font-weight="700" fill="#0f766e" text-anchor="middle">INT8 · integer</text>
  <text x="155" y="186" font-size="10.5" fill="#0f766e" text-anchor="middle">uniform steps, most common</text>

  <rect x="255" y="152" width="170" height="44" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>
  <text x="340" y="170" font-size="12.5" font-weight="700" fill="#1e40af" text-anchor="middle">FP8 · float</text>
  <text x="340" y="186" font-size="10.5" fill="#1e40af" text-anchor="middle">non-uniform, native on new GPUs</text>

  <rect x="430" y="152" width="190" height="44" rx="8" fill="#f9fafb" stroke="#d1d5db" stroke-width="1"/>
  <text x="525" y="170" font-size="12.5" font-weight="700" fill="#374151" text-anchor="middle">Fixed-point 8-bit</text>
  <text x="525" y="186" font-size="10.5" fill="#6b7280" text-anchor="middle">e.g. Q2.6, fixed decimal</text>

  <path d="M310 196 V224 H225 V244" fill="none" stroke="#3b82f6" stroke-width="1.4"/>
  <path d="M370 196 V224 H455 V244" fill="none" stroke="#3b82f6" stroke-width="1.4"/>
  <path d="M310 224 H370" fill="none" stroke="#3b82f6" stroke-width="1.4"/>

  <rect x="140" y="244" width="170" height="42" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>
  <text x="225" y="262" font-size="12.5" font-weight="700" fill="#1e40af" text-anchor="middle">E4M3</text>
  <text x="225" y="278" font-size="10.5" fill="#1e40af" text-anchor="middle">precision first, weights and activations</text>

  <rect x="370" y="244" width="170" height="42" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>
  <text x="455" y="262" font-size="12.5" font-weight="700" fill="#1e40af" text-anchor="middle">E5M2</text>
  <text x="455" y="278" font-size="10.5" fill="#1e40af" text-anchor="middle">range first, gradients</text>
</svg>
<p class="cap">Fig 1. 8-bit is a bit-width concept; INT8 and FP8 are two concrete formats; E4M3 / E5M2 are two splits inside FP8. When someone says 8-bit quantization they usually mean INT8; FP8 training is the floating-point path.</p>
</div>

A terminology trap worth flagging: **in LLM contexts, "8-bit quantization" usually means INT8, not FP8.** bitsandbytes load_in_8bit, LLM.int8(), and the 8-bit versions of early GPTQ/AWQ all take the integer route. FP8 is a separate path that needs native Tensor Core support on Hopper (H100/H200) or newer hardware — DeepSeek-V3 was trained with FP8.

## 2. Question Two: How Many Bits in FP8, INT8, FP16 and BF16, and Which Is Bigger?

Start with bit width:

| Format | Bits | Bytes | Structure (sign + exponent + mantissa) |
|---|---|---|---|
| INT8 | 8 bit | 1 B | 1 + 7-bit integer (no exponent / mantissa split) |
| FP8 E4M3 | 8 bit | 1 B | 1 + 4 + 3 |
| FP8 E5M2 | 8 bit | 1 B | 1 + 5 + 2 |
| FP16 | 16 bit | 2 B | 1 + 5 + 10 |
| BF16 | 16 bit | 2 B | 1 + 8 + 7 |

The bit-width question is easy: **FP16 = BF16 (16 bit) > FP8 = INT8 (8 bit)**.

But if bigger means how large a number it can represent, the answer flips completely:

<div class="fig">
<svg viewBox="0 0 680 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Comparison of bit width, maximum representable value and mantissa precision across five formats">
  <text x="20" y="24" font-size="14" font-weight="700" fill="#1a1a1a">Same 8 or 16 bits, yet the representable numbers span 30+ orders of magnitude</text>
  <text x="20" y="43" font-size="11" fill="#6b7280">Bar length = bit width (8 or 16 bit); right side gives max finite value and mantissa bits</text>

  <text x="20" y="82" font-size="12" font-weight="700" fill="#1a1a1a">FP8 E4M3</text>
  <rect x="130" y="68" width="160" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/>
  <text x="210" y="86" font-size="10.5" fill="#0f766e" text-anchor="middle">1 + 4 + 3</text>
  <text x="310" y="86" font-size="11" fill="#374151">8 bit · max ~448 · 3 mantissa bits</text>

  <text x="20" y="122" font-size="12" font-weight="700" fill="#1a1a1a">FP8 E5M2</text>
  <rect x="130" y="108" width="160" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/>
  <text x="210" y="126" font-size="10.5" fill="#0f766e" text-anchor="middle">1 + 5 + 2</text>
  <text x="310" y="126" font-size="11" fill="#374151">8 bit · max ~57344 · 2 mantissa bits</text>

  <text x="20" y="162" font-size="12" font-weight="700" fill="#1a1a1a">INT8</text>
  <rect x="130" y="148" width="160" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/>
  <text x="210" y="166" font-size="10.5" fill="#0f766e" text-anchor="middle">sign + 7-bit integer</text>
  <text x="310" y="166" font-size="11" fill="#374151">8 bit · max 127 · uniform steps</text>

  <text x="20" y="212" font-size="12" font-weight="700" fill="#1a1a1a">FP16</text>
  <rect x="130" y="198" width="320" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/>
  <text x="290" y="216" font-size="10.5" fill="#1e40af" text-anchor="middle">1 + 5 + 10</text>
  <text x="470" y="216" font-size="11" fill="#374151">16 bit · max 65504 · 10 mantissa bits</text>

  <text x="20" y="252" font-size="12" font-weight="700" fill="#1a1a1a">BF16</text>
  <rect x="130" y="238" width="320" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/>
  <text x="290" y="256" font-size="10.5" fill="#1e40af" text-anchor="middle">1 + 8 + 7</text>
  <text x="470" y="256" font-size="11" fill="#374151">16 bit · max ~3.4e38 · 7 mantissa bits</text>

  <line x1="20" y1="284" x2="660" y2="284" stroke="#e5e7eb" stroke-width="1"/>
  <text x="20" y="304" font-size="11" fill="#b91c1c" font-weight="700">Range: BF16 &gt;&gt; FP16 &gt; E5M2 &gt; E4M3 &gt; INT8</text>
  <text x="20" y="322" font-size="11" fill="#1e40af" font-weight="700">Precision: FP16 &gt; BF16 &gt; E4M3 &gt; E5M2 &gt; INT8</text>
</svg>
<p class="cap">Fig 2. There are only two bit widths, but range and precision each have their own ordering. BF16 uses 8 exponent bits for FP32-class range; FP16 uses 10 mantissa bits for the highest precision of the five — two ways to spend the same 16-bit budget.</p>
</div>

Put all three meanings of bigger side by side:

```text
Bit width (memory)   : FP16 = BF16 (16 bit) > FP8 = INT8 (8 bit)
Numeric range (max)  : BF16 ~ 3.4e38 >> FP16 65504 > E5M2 57344 > E4M3 448 > INT8 127
Precision (mantissa) : FP16 (10 bits) > BF16 (7) > E4M3 (3) > E5M2 (2) > INT8
```

Two counter-intuitive points deserve their own space:

**First, BF16 and FP16 are both 16 bit but are almost different animals.** BF16 cuts mantissa and keeps exponent (8 bits, same as FP32), buying FP32-class dynamic range at the cost of only 7 significant bits — stable early in training, hard to overflow. FP16 keeps mantissa and cuts exponent (5 bits), so it is precise but overflows past 65504 — better for inference and fine-grained computation.

**Second, INT8 has the smallest range of the five (±127) yet is the most universal.** Uniform steps, the widest hardware support, and the most mature quantization methods. The small range is not a defect: weight distributions already cluster near small values, so one scale with uniform steps is enough.

<div class="keybox">
<strong>Mnemonic:</strong> read bit width from the number in the name (8 or 16), range from the exponent bits (BF16 has the largest at 8), and precision from the mantissa bits (FP16 is finest at 10). <strong>Under a fixed bit budget, more exponent means less mantissa</strong> — that is the key to reading any floating-point format.
</div>

## 3. Question Three: What Exactly Are E4M3 and E5M2?

Think of FP8 as **reporting a number in as few words as possible**. Take scientific notation, 1.25 x 10^3:

```text
1.25  ->  decides what the number actually is (how precise)  ->  M (mantissa)
10^3  ->  decides how big it is (how many zeros)              ->  E (exponent)
```

E4M3 is "4 bits for the magnitude, 3 bits for the remainder", and E5M2 is "5 bits for the magnitude, 2 bits for the remainder". Add one sign bit and that is exactly 8 bits:

<div class="fig">
<svg viewBox="0 0 680 230" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="How E4M3 and E5M2 allocate their 8 bits across sign, exponent and mantissa">
  <text x="20" y="24" font-size="14" font-weight="700" fill="#1a1a1a">FP8 has only 8 slots; whichever gets more slots gets stronger</text>
  <text x="20" y="43" font-size="11" fill="#6b7280">E = exponent (how big)　M = mantissa (how precise)　+/- = sign</text>

  <text x="20" y="96" font-size="12.5" font-weight="700" fill="#1a1a1a">E4M3</text>
  <rect x="100" y="79" width="28" height="28" rx="5" fill="#f3f4f6" stroke="#9ca3af" stroke-width="1"/>
  <text x="114" y="97" font-size="11" fill="#374151" text-anchor="middle">+/-</text>
  <rect x="134" y="79" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="148" y="97" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="168" y="79" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="182" y="97" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="202" y="79" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="216" y="97" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="236" y="79" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="250" y="97" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="270" y="79" width="28" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/><text x="284" y="97" font-size="11" fill="#0f766e" text-anchor="middle">M</text>
  <rect x="304" y="79" width="28" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/><text x="318" y="97" font-size="11" fill="#0f766e" text-anchor="middle">M</text>
  <rect x="338" y="79" width="28" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/><text x="352" y="97" font-size="11" fill="#0f766e" text-anchor="middle">M</text>
  <text x="390" y="97" font-size="11" fill="#0f766e">-> range to 448, dense steps</text>

  <text x="20" y="152" font-size="12.5" font-weight="700" fill="#1a1a1a">E5M2</text>
  <rect x="100" y="135" width="28" height="28" rx="5" fill="#f3f4f6" stroke="#9ca3af" stroke-width="1"/>
  <text x="114" y="153" font-size="11" fill="#374151" text-anchor="middle">+/-</text>
  <rect x="134" y="135" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="148" y="153" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="168" y="135" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="182" y="153" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="202" y="135" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="216" y="153" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="236" y="135" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="250" y="153" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="270" y="135" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="284" y="153" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="304" y="135" width="28" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/><text x="318" y="153" font-size="11" fill="#0f766e" text-anchor="middle">M</text>
  <rect x="338" y="135" width="28" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/><text x="352" y="153" font-size="11" fill="#0f766e" text-anchor="middle">M</text>
  <text x="390" y="153" font-size="11" fill="#1e40af">-> range to 57344, sparse steps</text>

  <line x1="20" y1="184" x2="660" y2="184" stroke="#e5e7eb" stroke-width="1"/>
  <text x="20" y="207" font-size="11" fill="#b91c1c" font-weight="700">The trade-off: one more exponent bit multiplies the max by 128; one fewer mantissa bit doubles the step and halves precision</text>
</svg>
<p class="cap">Fig 3. Two ways to split 8 slots. E4M3 gives one slot to mantissa, E5M2 gives that slot to exponent — one buys precision, the other buys range.</p>
</div>

Precision is clearest with a ruler. Look at the interval from 1 to 2:

<div class="fig">
<svg viewBox="0 0 680 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="E4M3 versus E5M2 tick density between 1 and 2">
  <text x="20" y="24" font-size="14" font-weight="700" fill="#1a1a1a">Between 1 and 2, how many values can you name?</text>
  <text x="20" y="43" font-size="11" fill="#6b7280">Denser ticks mean finer representable values</text>

  <text x="20" y="100" font-size="12.5" font-weight="700" fill="#0f766e">E4M3</text>
  <line x1="130" y1="100" x2="590" y2="100" stroke="#0d9488" stroke-width="2"/>
  <g fill="#0d9488">
    <circle cx="130" cy="100" r="4"/><circle cx="187.5" cy="100" r="4"/><circle cx="245" cy="100" r="4"/>
    <circle cx="302.5" cy="100" r="4"/><circle cx="360" cy="100" r="4"/><circle cx="417.5" cy="100" r="4"/>
    <circle cx="475" cy="100" r="4"/><circle cx="532.5" cy="100" r="4"/><circle cx="590" cy="100" r="4"/>
  </g>
  <g font-size="10.5" fill="#6b7280" text-anchor="middle">
    <text x="130" y="122">1.000</text><text x="245" y="122">1.250</text><text x="360" y="122">1.500</text>
    <text x="475" y="122">1.750</text><text x="590" y="122">2.000</text>
  </g>
  <text x="600" y="104" font-size="10.5" fill="#0f766e" font-weight="700">step 0.125</text>

  <text x="20" y="185" font-size="12.5" font-weight="700" fill="#1e40af">E5M2</text>
  <line x1="130" y1="185" x2="590" y2="185" stroke="#2563eb" stroke-width="2"/>
  <g fill="#2563eb">
    <circle cx="130" cy="185" r="4"/><circle cx="245" cy="185" r="4"/>
    <circle cx="360" cy="185" r="4"/><circle cx="475" cy="185" r="4"/><circle cx="590" cy="185" r="4"/>
  </g>
  <g font-size="10.5" fill="#6b7280" text-anchor="middle">
    <text x="130" y="207">1.00</text><text x="245" y="207">1.25</text><text x="360" y="207">1.50</text>
    <text x="475" y="207">1.75</text><text x="590" y="207">2.00</text>
  </g>
  <text x="600" y="189" font-size="10.5" fill="#1e40af" font-weight="700">step 0.25</text>

  <line x1="20" y1="226" x2="660" y2="226" stroke="#e5e7eb" stroke-width="1"/>
  <text x="20" y="244" font-size="11" fill="#374151">E4M3 can name 1.125 and 1.375; E5M2 only reaches 1.25 and 1.5 — exactly half the precision</text>
</svg>
<p class="cap">Fig 4. Mantissa bits show up directly as tick density. Three mantissa bits cut 1 to 2 into 8 steps; two bits give only 4.</p>
</div>

One table to close the two out:

| Format | Sign + exponent + mantissa | Max finite value | Step within 1 to 2 | Design goal |
|---|---|---|---|---|
| **E4M3** | 1 + 4 + 3 | 448 | 0.125 | Precision first, weights and activations |
| **E5M2** | 1 + 5 + 2 | 57,344 | 0.25 | Range first, gradients |

## 4. Why E4M3 for Weights and E5M2 for Gradients

The split is not arbitrary; it follows the distribution of the two tensor types.

**Weights and activations: narrow range, precision matters.** Model parameters mostly sit between -2 and 2. They do not need astronomical magnitudes, but they need to be right — a tiny error in each parameter accumulates over dozens of layers and moves the output. So mantissa gets 3 bits and the ticks stay dense.

**Gradients: enormous dynamic range, precision matters less.** During backpropagation gradients are often tiny (around 1e-6) and occasionally huge, spanning several orders of magnitude. Here "can be represented at all" matters far more than "represented precisely" — being off by a few percent does not change the optimization direction, but overflowing or underflowing to zero breaks training. So exponent gets 5 bits and mantissa can drop to 2.

<div class="keybox">
<strong>An analogy:</strong> E4M3 is a <strong>centimeter ruler</strong> — precise enough for body height, useless for a sports field. E5M2 is a <strong>tape measure</strong> — it spans hundreds of meters but only reads to about half a meter. During training, gradients are the field and weights are body height; each gets its own ruler.<br><br>
That is the core of the DeepSeek-V3 FP8 training setup: <strong>E4M3 for weights and activations, E5M2 for gradients</strong>, plus per-tensor or per-block scaling factors to compensate for dynamic range.
</div>

<div class="warnbox">
<strong>Connection to qt7: precision families must match, or the cost is not a small gap but zero.</strong> Section 1.2 of qt7 covered a measurement where an NVFP4 draft against an FP8 target dropped acceptance to <strong>0%</strong>, while an NVFP4 target gave about 62%. The reason is that speculative decoding's acceptance test, <code>u &lt; p_target/p_draft</code>, is a ratio: it assumes the difference between the two sides comes only from who understands language better, not from who rounded differently.<br><br>
E4M3 and E5M2 belong to the same FP8 family, but their <strong>error structures differ</strong> (one precise, one wide-ranging, with possibly opposite rounding directions). So train in FP8 then infer in FP8 is not precise enough — confirm that both sides use the same variant and the same scaling strategy. <strong>The most dangerous metric is PPL: when formats are mismatched it can still look perfectly acceptable.</strong>
</div>

## 5. Takeaways

Return to the three opening questions:

```text
Is 8-bit FP8?                       -> No. 8-bit is bit width; FP8 is one float format within it.
Which is bigger among the four?     -> Bit width from the name, range from exponent, precision from mantissa.
What is the difference E4M3 / E5M2? -> How the 8 slots split: 4+3 for precision, 5+2 for range.
```

Compressed to one line: **floating-point format design is a single trade-off between range and precision under a fixed bit budget**. Read the two digits after E and M and you can derive any FPx format's character yourself — no memorization needed.

## 6. Series Navigation

- Previous: **qt7, The Three Boundaries of Quantization** — speculative decoding, MLA and edge hardware. The precision-family matching in Section 4 here is that boundary expressed in FP8 terms.
- **qt5, KV Cache Quantization and the FP4 Frontier** — the KIVI split and the precision-allocation difference between INT4 and FP4. This post supplies the prerequisite concepts: separate bit width from format before discussing precision allocation.
- **qt3, SmoothQuant and AWQ** — allocating precision by importance; the slot allocation in Section 3 here is the same idea at the format level.
- **qt2, RTN and GPTQ** — packing formats and group size; the INT8 context in Section 1 comes mostly from this line.
- **qt1, The Basic Language of Quantization** — the four-route map and naming conventions. This post fills in the lowest layer of conceptual hierarchy.
- **op2, Model Quantization Overview** — the series guide and lineage table.

Related on this site: **fa4 (DeepSeek V4)** covers the MLA-to-NSA architecture evolution, and the FP8 training setup in Section 4 belongs to the same DeepSeek stack; the **fw series** on kernel selection in inference engines decides whether FP8 can actually reach the hardware — choosing the right format is only the first step.
