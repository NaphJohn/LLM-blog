---
title: "Quantization Notes (9): MXFP8, MXFP4 and HiF8 — Two Paths After FP8"
description: "After FP8, low-precision formats split into two paths: write the scale into the format and let hardware handle it natively (OCP MX formats, MXFP8 and MXFP4), or build dynamic range into the format itself and drop fine-grained scaling (Huawei HiF8 tapered precision). This post explains how all three relate to FP8: MX is element plus one E8M0 shared scale per 32 elements, HiF8 is variable-length encoding with mantissa width that tracks the exponent, why NVFP4 is not MXFP4, and why seeing these four formats together basically means Ascend 950."
pubDate: 2026-12-11
series: Quantization Notes
lang: en
altLang: zh
altHref: /blog/qt9-mxfp8-mxfp4-hif8
layout: ../../../layouts/BlogPost.astro
---

## 0. The One-Line Thread

qt8 explained FP8 itself (E4M3 / E5M2). But putting FP8 into training hits a wall immediately: **its dynamic range is small** (E4M3 maxes at 448), so scaling is mandatory. How coarse that scale is, and who manages it, becomes the fork in the road.

```text
Two paths after FP8:
Path A — write scale into the format, hardware handles block scaling  -> MXFP8 / MXFP4 (OCP MX)
Path B — build range into the format, drop fine-grained scaling        -> HiF8 (Huawei, tapered precision)
```

<strong>Remember:</strong> the MX family changes how scale is stored; HiF8 changes how the element itself is encoded. They are not competing on the same axis.

## 1. The Four Formats Are Not on One Axis

Lay them out first, or you will easily mistake MXFP8 for a new 8-bit float and HiF8 for a Huawei version of FP8. Neither is right.

<div class="fig">
<svg viewBox="0 0 680 400" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="FP8, MXFP8, MXFP4 and HiF8 compared by structure and scaling mechanism">
  <text x="30" y="26" font-size="14" font-weight="700" fill="#1a1a1a">Four paths: element encoding x scaling mechanism</text>
  <text x="30" y="46" font-size="11" fill="#6b7280">Blue = native hardware block scaling　Teal = no block scaling</text>
  <text x="30" y="80" font-size="13" font-weight="700" fill="#1a1a1a" dominant-baseline="central">FP8</text>
  <rect x="110" y="62" width="150" height="38" rx="8" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/><text x="185" y="81" font-size="11" fill="#0f766e" text-anchor="middle" dominant-baseline="central">1 + E4 + M3</text>
  <text x="275" y="81" font-size="11" fill="#6b7280" dominant-baseline="central">bare element, no scaling</text>
  <text x="450" y="81" font-size="11" fill="#374151" dominant-baseline="central">scale via software recipe</text>
  <text x="30" y="140" font-size="13" font-weight="700" fill="#1a1a1a" dominant-baseline="central">MXFP8</text>
  <rect x="110" y="121" width="150" height="38" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/><text x="185" y="140" font-size="11" fill="#1e40af" text-anchor="middle" dominant-baseline="central">FP8 x 32 + E8M0</text>
  <text x="275" y="140" font-size="11" fill="#6b7280" dominant-baseline="central">hardware block scale</text>
  <text x="450" y="140" font-size="11" fill="#374151" dominant-baseline="central">8.25 bit / element</text>
  <text x="30" y="200" font-size="13" font-weight="700" fill="#1a1a1a" dominant-baseline="central">MXFP4</text>
  <rect x="110" y="181" width="150" height="38" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/><text x="185" y="200" font-size="11" fill="#1e40af" text-anchor="middle" dominant-baseline="central">E2M1 x 32 + E8M0</text>
  <text x="275" y="200" font-size="11" fill="#6b7280" dominant-baseline="central">hardware block scale</text>
  <text x="450" y="200" font-size="11" fill="#374151" dominant-baseline="central">4.25 bit / element</text>
  <text x="30" y="260" font-size="13" font-weight="700" fill="#1a1a1a" dominant-baseline="central">HiF8</text>
  <rect x="110" y="241" width="150" height="38" rx="8" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/><text x="185" y="260" font-size="11" fill="#0f766e" text-anchor="middle" dominant-baseline="central">S + Dot + E + M</text>
  <text x="275" y="260" font-size="11" fill="#6b7280" dominant-baseline="central">no block scale</text>
  <text x="450" y="260" font-size="11" fill="#374151" dominant-baseline="central">tapered, FP16-class range</text>
  <line x1="30" y1="300" x2="650" y2="300" stroke="#e5e7eb" stroke-width="1"/>
  <text x="30" y="324" font-size="11" fill="#374151">MX family: 32 elements share one E8M0 scale (a power of two) — scaling is an exponent tweak, nearly free in hardware</text>
  <text x="30" y="348" font-size="11" fill="#374151">HiF8: a Dot field dynamically allocates exponent / mantissa bits, range [-22, 15], close to FP16's 40 binades</text>
  <text x="30" y="376" font-size="11" fill="#b91c1c" font-weight="700">Note: NVFP4 is not MXFP4 (16-element block plus E4M3 scale versus 32-element block plus E8M0) — incompatible</text>
</svg>
<p class="cap">Fig 1. FP8 is a bare element, MXFP8 / MXFP4 are element plus hardware block scaling, HiF8 is a different element encoding — four paths on two independent axes.</p>
</div>

## 2. Path A: MX Microscaling — Scale as Part of the Format

OCP's Microscaling Formats Specification v1.0 (2023, with contributions from AMD, Arm, Intel, Meta, Microsoft, NVIDIA and Qualcomm) defines a plain structure: **split the tensor into blocks of 32 consecutive elements, and give each block one shared 8-bit E8M0 scale.**

```text
One MX block = 32 elements + 1 E8M0 scale
E8M0: all 8 bits for exponent, unsigned, no mantissa, only 2^e (e in [-127,127])
Restore: value_i = element_i x 2^(e-127)
```

Why force the scale to be a power of two? Because multiplying by 2^k in hardware is just an **exponent adjustment** — no floating-point multiply, no extra rounding error. That near-free scale is exactly what lets tensor cores support MX natively.

<div class="fig">
<svg viewBox="0 0 680 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MX block scaling structure with 32 elements sharing one E8M0 scale">
  <text x="30" y="26" font-size="14" font-weight="700" fill="#1a1a1a">One MX block = 32 elements + 1 shared scale</text>
  <text x="30" y="45" font-size="11" fill="#6b7280">MXFP4 example: E2M1 elements (4 bit), E8M0 scale (8 bit)</text>
  <rect x="30" y="72" width="530" height="56" rx="6" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>
  <g fill="#dbeafe" stroke="#93c5fd" stroke-width="0.8">
    <rect x="40" y="82" width="28" height="36" rx="4"/><rect x="74" y="82" width="28" height="36" rx="4"/>
    <rect x="108" y="82" width="28" height="36" rx="4"/><rect x="142" y="82" width="28" height="36" rx="4"/>
    <rect x="192" y="82" width="28" height="36" rx="4"/><rect x="226" y="82" width="28" height="36" rx="4"/>
    <rect x="290" y="82" width="28" height="36" rx="4"/><rect x="324" y="82" width="28" height="36" rx="4"/>
    <rect x="390" y="82" width="28" height="36" rx="4"/><rect x="424" y="82" width="28" height="36" rx="4"/>
    <rect x="490" y="82" width="28" height="36" rx="4"/><rect x="524" y="82" width="28" height="36" rx="4"/>
  </g>
  <g font-size="10" fill="#1e40af" text-anchor="middle">
    <text x="54" y="104">E2M1</text><text x="88" y="104">E2M1</text><text x="122" y="104">E2M1</text><text x="156" y="104">E2M1</text>
    <text x="206" y="104">E2M1</text><text x="240" y="104">E2M1</text><text x="304" y="104">E2M1</text><text x="338" y="104">E2M1</text>
    <text x="404" y="104">E2M1</text><text x="438" y="104">E2M1</text><text x="504" y="104">E2M1</text><text x="538" y="104">E2M1</text>
  </g>
  <text x="170" y="96" font-size="14" fill="#6b7280">...</text>
  <text x="270" y="96" font-size="14" fill="#6b7280">...</text>
  <text x="368" y="96" font-size="14" fill="#6b7280">...</text>
  <text x="468" y="96" font-size="14" fill="#6b7280">...</text>
  <rect x="574" y="72" width="76" height="56" rx="6" fill="#fef3c7" stroke="#fcd34d" stroke-width="1"/>
  <text x="612" y="94" font-size="11" fill="#92400e" text-anchor="middle" font-weight="700">E8M0</text>
  <text x="612" y="112" font-size="10" fill="#92400e" text-anchor="middle">shared scale</text>
  <text x="30" y="160" font-size="11" fill="#374151">32 x 4-bit elements + 8-bit scale = 136 bit per block -> 4.25 bit per element amortized</text>
  <text x="30" y="186" font-size="11" fill="#374151">A single E2M1 element maxes at +/-6; the shared scale restores dynamic range</text>
  <line x1="30" y1="206" x2="650" y2="206" stroke="#e5e7eb" stroke-width="1"/>
  <text x="30" y="228" font-size="11" fill="#b91c1c" font-weight="700">MXFP8 swaps in E4M3 / E5M2 elements, same structure, 8.25 bit per element amortized</text>
</svg>
<p class="cap">Fig 2. The MX block. The scale costs only 8 bit per block, nearly free across 32 elements — the reason 4.25 bit/element can still hold dynamic range.</p>
</div>

The OCP spec defines four concrete formats with identical structure, differing only in element type:

| Format | Element type | Element bits | Block | Scale | Amortized |
|---|---|---|---|---|---|
| **MXFP8** | FP8 E4M3 or E5M2 | 8 | 32 | E8M0 | 8.25 bit |
| **MXFP6** | FP6 E2M3 or E3M2 | 6 | 32 | E8M0 | 6.25 bit |
| **MXFP4** | FP4 E2M1 | 4 | 32 | E8M0 | 4.25 bit |
| **MXINT8** | INT8 | 8 | 32 | E8M0 | 8.25 bit |

<div class="warnbox">
<strong>NVFP4 is not MXFP4 — the easiest compatibility trap.</strong> NVFP4 is NVIDIA's own variant: a block size of <strong>16</strong> rather than 32, an <strong>E4M3</strong> block scale (which can express non-powers-of-two like 1.25, so finer) plus a per-tensor FP32 secondary scale, amortizing to 4.5 bit/element. Both run natively on Blackwell but <strong>their encodings are not interchangeable</strong> — per qt7's lesson, a precision-family mismatch in speculative decoding is not a small accuracy drop, it is acceptance collapsing to zero. Whenever you see FP4, ask which one.
</div>

## 3. Path B: HiF8 — Range Built Into the Element

HiF8 (HiFloat8) is Huawei's 8-bit format, described in arXiv 2409.16626 and published in June 2026 as GCC团体标准 T/GCC 4002—2026. It takes the opposite route from MX: **no block scaling at all; the element itself covers enough range.**

It inserts a 2–4 bit **Dot field** after the sign bit, explicitly telling the decoder how many bits the exponent occupies in this value; the remaining bits are mantissa. Mantissa width therefore shrinks as the exponent grows — **tapered precision**.

<div class="fig">
<svg viewBox="0 0 680 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="HiF8 tapered precision with mantissa width shrinking as exponent grows">
  <text x="30" y="26" font-size="14" font-weight="700" fill="#1a1a1a">HiF8: larger exponent, fewer mantissa bits</text>
  <text x="30" y="45" font-size="11" fill="#6b7280">AI data clusters near zero, so precision is generous there; large values are rare and can be coarse</text>
  <text x="30" y="88" font-size="12" font-weight="700" fill="#374151" dominant-baseline="central">exp 0~+/-1</text>
  <rect x="130" y="72" width="420" height="32" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/><text x="340" y="88" font-size="11" fill="#0f766e" text-anchor="middle" dominant-baseline="central">3 mantissa bits · finest</text>
  <text x="30" y="132" font-size="12" font-weight="700" fill="#374151" dominant-baseline="central">exp +/-2~3</text>
  <rect x="130" y="116" width="350" height="32" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/><text x="305" y="132" font-size="11" fill="#0f766e" text-anchor="middle" dominant-baseline="central">3 mantissa bits</text>
  <text x="30" y="176" font-size="12" font-weight="700" fill="#374151" dominant-baseline="central">exp +/-4~7</text>
  <rect x="130" y="160" width="270" height="32" rx="6" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/><text x="265" y="176" font-size="11" fill="#1e40af" text-anchor="middle" dominant-baseline="central">2 mantissa bits</text>
  <text x="30" y="220" font-size="12" font-weight="700" fill="#374151" dominant-baseline="central">exp +/-8~15</text>
  <rect x="130" y="204" width="170" height="32" rx="6" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/><text x="215" y="220" font-size="11" fill="#1e40af" text-anchor="middle" dominant-baseline="central">1 mantissa bit · coarsest</text>
  <line x1="30" y1="252" x2="650" y2="252" stroke="#e5e7eb" stroke-width="1"/>
  <text x="30" y="274" font-size="11" fill="#374151">E4M3 has a fixed 3 mantissa bits and maxes at 448; HiF8 reaches +/-2^15 and 2^-22, 38 binades (FP16 has 40)</text>
</svg>
<p class="cap">Fig 3. HiF8 tapered precision: the tail shortens while exponent intervals stay continuous and non-overlapping, widening range via a variable-length prefix code.</p>
</div>

**Why can it drop the scale?** The numbers say it: E4M3 spans 2^-6 to 2^8 (about 15 binades), so scaling is unavoidable; HiF8, via Dot plus a DML (denormal) mode, covers [-22, 15] — 38 binades, nearly FP16's 40. With that much intrinsic range, per-tensor or nearly scale-free quantization suffices, removing scale storage, multiplies and the double-quantization problem — the hidden trap qt5 covered for merged KV-cache attention.

The cost is hardware: a variable-length prefix decoder is far more complex than a fixed-width E4M3 path, which is one reason only Ascend implements it today.

| Format | Bit layout | Dynamic range | Block scale | Origin / native hardware |
|---|---|---|---|---|
| FP8 E4M3 | fixed 1+4+3 | [-6, 8] | none | OCP · H100 / 4090 / MI300 / Ascend 950 |
| MXFP8 | FP8 element + E8M0 | extended by scale | shared per 32 | OCP MX · B200 / Ascend 950 |
| MXFP4 | E2M1 + E8M0 | element +/-6, extended by scale | shared per 32 | OCP MX · B200 / Ascend 950 |
| **HiF8** | variable S+Dot+E+M | **[-22, 15], 38 binades** | **none** | Huawei / GCC · **Ascend 950 only** |

## 4. Why These Four Appear Together

If a spec sheet lists FP8, MXFP8, MXFP4 and HiF8 together, it is almost certainly **Ascend 950** — HiF8 has only one implementer so far.

```text
Ascend 950PR (Q1 2026, HiBL 1.0, for prefill / recommendation)
  128 GB / 1.6 TB/s · FP8 / MXFP8 / HiF8 at 1 PFLOPS · MXFP4 at 2 PFLOPS
Ascend 950DT (Q4 2026, HiZQ 2.0, for decode / training)
  144 GB / 4 TB/s · all four formats supported
```

On the NVIDIA side: Hopper (H100/H200) has FP8 but no MX block-scaling hardware path; Blackwell (B200/GB200) makes MXFP8 / MXFP4 / NVFP4 native tensor-core types, with FP4 throughput about 2x FP8 on GB200 and 3x on GB300.

<div class="keybox">
<strong>Engineering meaning of the two paths.</strong> The MX family makes scaling a standard part — hardware handles the 32-element scale, software recipes stay simple, at the cost of managing scale storage and double quantization. HiF8 makes range the standard part — elements are wide enough that no scale is needed, at the cost of a complex decoder and a single-vendor ecosystem.<br><br>
By Huawei's CANN community guidance, the rough selection is: <strong>HiF8 is steadier for training and complex decoding attention</strong> (FP16-class range); <strong>MXFP8 does well in GQA and some GEMMs</strong> but has double-quantization issues in unified KV-cache attention; <strong>MXFP4 suits W4A8 with MXFP8</strong> in accuracy-redundant MoE expert layers. Such conclusions carry vendor bias — benchmark on your own model and hardware.
</div>

## 5. Takeaways

```text
FP8    -> bare 8-bit float, narrow range, scale is a software recipe
MXFP8  -> FP8 elements + one E8M0 scale per 32 elements, native in hardware
MXFP4  -> 4-bit E2M1 elements + the same block scale, 4.25 bit/element amortized
HiF8   -> variable tapered precision, FP16-class range, no block scaling
```

Compressed to one line: **the fork after FP8 is whether scale belongs to hardware or range belongs to the format.** The former is an open standard with multiple backers (OCP MX); the latter is a single-vendor proprietary route (HiF8). Once you see that fork, a spec table listing "natively supported low-precision formats" tells you the engineering trade-off behind each cell.

## 6. Series Navigation

- Previous: **qt8, What Exactly Is FP8** — bit width versus format, how the 8 slots split between E4M3 and E5M2; this post extends it into the engineering recipe layer.
- **qt7, The Three Boundaries of Quantization** — speculative decoding, MLA and edge hardware; the precision-family mismatch in section 2 is that boundary resurfacing in FP4.
- **qt5, KV Cache Quantization and the FP4 Frontier** — how NVFP4 micro-scaling rewrites selection; read section 2's MXFP4 against it to see NVIDIA's and OCP's two FP4 routes.
- **qt1, The Basic Language of Quantization** — the four-route map and naming conventions; this post fills in the low-precision standards ecosystem.
- **op2, Model Quantization Overview** — the series guide and lineage table.
