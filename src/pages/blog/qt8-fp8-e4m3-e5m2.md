---
title: '量化手记（八）：FP8 到底是个啥——从 8-bit、INT8 讲到 E4M3 / E5M2'
description: '「8-bit 是不是 FP8」「FP8、INT8、FP16、BF16 哪个更大」「E4M3 和 E5M2 到底差在哪」——这三个问题是同一条线上的三级台阶。本篇从最基础的概念分层讲起：8-bit 是位宽，FP8 是格式，两者不在同一层；再给出三种「更大」的不同排序（位宽、数值范围、精度），解释为什么 BF16 范围和 FP32 相当而 FP16 精度最高；最后用科学计数法和一把尺子把 E4M3 与 E5M2 讲透，并落到「权重用 E4M3、梯度用 E5M2」这个工程分工上。'
pubDate: 2026-12-11
series: 量化手记
lang: zh
altLang: en
altHref: /en/blog/qt8-fp8-e4m3-e5m2
layout: ../../layouts/BlogPost.astro
---

## 0. 一句话主线

量化讨论里最容易卡住人的，往往不是算法，而是**概念分层**。「8-bit 是不是 FP8」这个问题看起来很初级，但答错它，后面所有关于位宽、范围、精度的判断都会错位。

```text
第一层：8-bit 是什么       → 位宽（占几个二进制位）
第二层：FP8 / INT8 是什么   → 格式（这 8 位怎么解释）
第三层：E4M3 / E5M2 是什么  → FP8 内部的两种具体分法
```

这三个问题正好对应三级台阶。本篇就是顺着这条线往上走：先把「位宽」和「格式」分开，再把「更大」拆成三个不同的比较维度，最后落到 FP8 内部那 8 个格子怎么分。

<div class="keybox">
<strong>核心判断提前给：</strong>「位宽」看名字里的数字，<strong>「范围」看指数位，「精度」看尾数位</strong>——三种排序完全不同。FP8 一定是 8-bit，但 8-bit 不一定是 FP8；E4M3 和 E5M2 同为 8 bit，一个把格子分给精度，一个分给范围。把这三句话记住，再看到「8-bit 量化」「FP8 训练」这类说法就不会串。
</div>

## 1. 第一问：8-bit 是 FP8 吗？

**不是。8-bit 是位宽，FP8 是 8 位浮点数的一种格式。前者是容器，后者是里面的一种填法。**

8-bit 只说明一件事：用 8 个二进制位（1 字节）存一个数。它不限定这 8 位该怎么解释——可以当整数，可以当浮点，也可以当定点数：

```text
8-bit（位宽 8 位，占 1 字节）
├── INT8        整数，均匀刻度，值域 −128～127 或 0～255
├── FP8         浮点数，非均匀刻度
│   ├── E4M3    4 位指数 + 3 位尾数
│   └── E5M2    5 位指数 + 2 位尾数
└── 定点 8 位    如 Q 格式（Q2.6 等），小数点的位置预先约定
```

<div class="fig">
<svg viewBox="0 0 680 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="8-bit 是位宽概念，下分 INT8、FP8 和定点 8 位，FP8 再分 E4M3 与 E5M2">
  <text x="20" y="24" font-size="14" font-weight="700" fill="#1a1a1a">8-bit 是「占几位」，FP8 是「这 8 位怎么解释」</text>
  <text x="20" y="44" font-size="11" fill="#6b7280">位宽是上层概念，格式是它的具体实现；两者是包含关系，不是同义词</text>

  <rect x="250" y="62" width="180" height="44" rx="8" fill="#f3f4f6" stroke="#9ca3af" stroke-width="1"/>
  <text x="340" y="80" font-size="13" font-weight="700" fill="#1a1a1a" text-anchor="middle">8-bit（8 位）</text>
  <text x="340" y="96" font-size="10.5" fill="#6b7280" text-anchor="middle">每个数值占 1 字节</text>

  <path d="M340 106 V132 H155 V152" fill="none" stroke="#9ca3af" stroke-width="1.4"/>
  <path d="M340 106 V132 H340 V152" fill="none" stroke="#9ca3af" stroke-width="1.4"/>
  <path d="M340 106 V132 H525 V152" fill="none" stroke="#9ca3af" stroke-width="1.4"/>
  <path d="M340 132 H155 M340 132 H525" fill="none" stroke="#9ca3af" stroke-width="1.4"/>

  <rect x="60" y="152" width="190" height="44" rx="8" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/>
  <text x="155" y="170" font-size="12.5" font-weight="700" fill="#0f766e" text-anchor="middle">INT8 · 整数</text>
  <text x="155" y="186" font-size="10.5" fill="#0f766e" text-anchor="middle">均匀刻度，量化最常用</text>

  <rect x="255" y="152" width="170" height="44" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>
  <text x="340" y="170" font-size="12.5" font-weight="700" fill="#1e40af" text-anchor="middle">FP8 · 浮点</text>
  <text x="340" y="186" font-size="10.5" fill="#1e40af" text-anchor="middle">非均匀刻度，新卡原生支持</text>

  <rect x="430" y="152" width="190" height="44" rx="8" fill="#f9fafb" stroke="#d1d5db" stroke-width="1"/>
  <text x="525" y="170" font-size="12.5" font-weight="700" fill="#374151" text-anchor="middle">定点 8 位</text>
  <text x="525" y="186" font-size="10.5" fill="#6b7280" text-anchor="middle">如 Q2.6，小数点位置约定</text>

  <path d="M310 196 V224 H225 V244" fill="none" stroke="#3b82f6" stroke-width="1.4"/>
  <path d="M370 196 V224 H455 V244" fill="none" stroke="#3b82f6" stroke-width="1.4"/>
  <path d="M310 224 H370" fill="none" stroke="#3b82f6" stroke-width="1.4"/>

  <rect x="140" y="244" width="170" height="42" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>
  <text x="225" y="262" font-size="12.5" font-weight="700" fill="#1e40af" text-anchor="middle">E4M3</text>
  <text x="225" y="278" font-size="10.5" fill="#1e40af" text-anchor="middle">精度优先，权重 / 激活</text>

  <rect x="370" y="244" width="170" height="42" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>
  <text x="455" y="262" font-size="12.5" font-weight="700" fill="#1e40af" text-anchor="middle">E5M2</text>
  <text x="455" y="278" font-size="10.5" fill="#1e40af" text-anchor="middle">范围优先，梯度</text>
</svg>
<p class="cap">图 1：8-bit 是位宽层面的概念，INT8 与 FP8 是它的两种具体格式，E4M3 / E5M2 则是 FP8 内部的两种分法。说「8-bit 量化」时通常指 INT8，说「FP8 训练」时才是浮点那条路。</p>
</div>

一个容易踩的用词坑：**在大模型语境里，「8-bit 量化」多数时候指的是 INT8**，不是 FP8。bitsandbytes 的 `load_in_8bit`、LLM.int8()、早期 GPTQ/AWQ 的 8-bit 版本，走的都是整型这条路。FP8 是另一条路，需要 Hopper（H100/H200）或更新的硬件才有原生 Tensor Core 支持——DeepSeek-V3 的训练用的就是 FP8。

## 2. 第二问：FP8、INT8、FP16、BF16 分别多少 bit，哪个更大？

位宽先摆出来：

| 格式 | 位宽 | 字节 | 结构（符号 + 指数 + 尾数） |
|---|---|---|---|
| INT8 | 8 bit | 1 B | 1 + 7 位整数（无指数 / 尾数之分） |
| FP8 E4M3 | 8 bit | 1 B | 1 + 4 + 3 |
| FP8 E5M2 | 8 bit | 1 B | 1 + 5 + 2 |
| FP16 | 16 bit | 2 B | 1 + 5 + 10 |
| BF16 | 16 bit | 2 B | 1 + 8 + 7 |

位宽这一问很好答：**FP16 = BF16（16 bit）> FP8 = INT8（8 bit）**。

但「哪个更大」如果换成「能表示多大的数」，答案完全翻转：

<div class="fig">
<svg viewBox="0 0 680 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="五种格式的位宽、可表示最大值与尾数精度对比">
  <text x="20" y="24" font-size="14" font-weight="700" fill="#1a1a1a">同为 8 bit 或 16 bit，能表示的数可以差 30 多个数量级</text>
  <text x="20" y="43" font-size="11" fill="#6b7280">条形长度 = 位宽（8 bit 或 16 bit）；右侧给出可表示的最大有限值与尾数位数</text>

  <text x="20" y="82" font-size="12" font-weight="700" fill="#1a1a1a">FP8 E4M3</text>
  <rect x="130" y="68" width="160" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/>
  <text x="210" y="86" font-size="10.5" fill="#0f766e" text-anchor="middle">1 + 4 + 3</text>
  <text x="310" y="86" font-size="11" fill="#374151">8 bit · max ≈ 448 · 尾数 3 位</text>

  <text x="20" y="122" font-size="12" font-weight="700" fill="#1a1a1a">FP8 E5M2</text>
  <rect x="130" y="108" width="160" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/>
  <text x="210" y="126" font-size="10.5" fill="#0f766e" text-anchor="middle">1 + 5 + 2</text>
  <text x="310" y="126" font-size="11" fill="#374151">8 bit · max ≈ 57,344 · 尾数 2 位</text>

  <text x="20" y="162" font-size="12" font-weight="700" fill="#1a1a1a">INT8</text>
  <rect x="130" y="148" width="160" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/>
  <text x="210" y="166" font-size="10.5" fill="#0f766e" text-anchor="middle">符号 + 7 位整数</text>
  <text x="310" y="166" font-size="11" fill="#374151">8 bit · max 127 · 均匀刻度</text>

  <text x="20" y="212" font-size="12" font-weight="700" fill="#1a1a1a">FP16</text>
  <rect x="130" y="198" width="320" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/>
  <text x="290" y="216" font-size="10.5" fill="#1e40af" text-anchor="middle">1 + 5 + 10</text>
  <text x="470" y="216" font-size="11" fill="#374151">16 bit · max 65,504 · 尾数 10 位</text>

  <text x="20" y="252" font-size="12" font-weight="700" fill="#1a1a1a">BF16</text>
  <rect x="130" y="238" width="320" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/>
  <text x="290" y="256" font-size="10.5" fill="#1e40af" text-anchor="middle">1 + 8 + 7</text>
  <text x="470" y="256" font-size="11" fill="#374151">16 bit · max ≈ 3.4e38 · 尾数 7 位</text>

  <line x1="20" y1="284" x2="660" y2="284" stroke="#e5e7eb" stroke-width="1"/>
  <text x="20" y="304" font-size="11" fill="#b91c1c" font-weight="700">范围：BF16 ≫ FP16 &gt; E5M2 &gt; E4M3 &gt; INT8</text>
  <text x="20" y="322" font-size="11" fill="#1e40af" font-weight="700">精度：FP16 &gt; BF16 &gt; E4M3 &gt; E5M2 &gt; INT8</text>
</svg>
<p class="cap">图 2：位宽只有两档，但范围和精度各有各的排序。BF16 靠 8 位指数拿到与 FP32 相当的范围，FP16 靠 10 位尾数拿到五种格式里最高的精度——这是同一个 16 bit 预算的两种花法。</p>
</div>

三种「更大」放在一起看：

```text
位宽（显存占用）：FP16 = BF16 (16 bit) > FP8 = INT8 (8 bit)
数值范围（max） ：BF16 ≈ 3.4e38 >> FP16 65504 > E5M2 57344 > E4M3 448 > INT8 127
精度（有效尾数）：FP16 (10 位) > BF16 (7 位) > E4M3 (3 位) > E5M2 (2 位) > INT8
```

两个反直觉的点值得单独说：

**第一，BF16 和 FP16 同为 16 bit，但几乎是两种东西。** BF16 砍尾数保指数（8 位指数，和 FP32 一样），换来与 FP32 相当的动态范围，代价是有效数字只有 7 位——训练早期用它稳，不容易溢出。FP16 反过来保尾数砍指数（5 位指数），精度高但超过 65504 就溢出——推理或精细计算用它准。

**第二，INT8 是这五种里范围最小的（±127），却是最通用的。** 它的刻度均匀、硬件支持最广、量化方法最成熟。范围小不是缺点——权重的分布本来就集中在小数值附近，均匀刻度配一个 scale 就够用。

<div class="keybox">
<strong>速记口诀：</strong>位宽看名字里的数字（8 还是 16），范围看指数位（BF16 的 8 位指数最大），精度看尾数位（FP16 的 10 位最细）。<strong>同一个位宽预算下，指数多了尾数就少</strong>——这是理解所有浮点格式的钥匙。
</div>

## 3. 第三问：E4M3 和 E5M2 具体是啥？

把 FP8 想象成**用最短的话报一个数**。你熟悉的科学计数法 1.25 × 10³：

```text
1.25  →  决定这个数具体是啥（准不准）  →  M（尾数，Mantissa）
10³   →  决定这个数有多大（几个零）    →  E（指数，Exponent）
```

E4M3 就是「拿 4 位记量级、3 位记零头」，E5M2 是「拿 5 位记量级、2 位记零头」。加起来再加 1 位符号位，刚好 8 位：

<div class="fig">
<svg viewBox="0 0 680 230" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="E4M3 与 E5M2 的 8 个 bit 如何分配给符号位、指数位和尾数位">
  <text x="20" y="24" font-size="14" font-weight="700" fill="#1a1a1a">FP8 一共只有 8 个格子，分给谁多谁就强</text>
  <text x="20" y="43" font-size="11" fill="#6b7280">E = 指数（管数有多大）　M = 尾数（管数有多准）　± = 符号位</text>

  <text x="20" y="96" font-size="12.5" font-weight="700" fill="#1a1a1a">E4M3</text>
  <rect x="100" y="79" width="28" height="28" rx="5" fill="#f3f4f6" stroke="#9ca3af" stroke-width="1"/>
  <text x="114" y="97" font-size="11" fill="#374151" text-anchor="middle">±</text>
  <rect x="134" y="79" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="148" y="97" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="168" y="79" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="182" y="97" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="202" y="79" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="216" y="97" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="236" y="79" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="250" y="97" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="270" y="79" width="28" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/><text x="284" y="97" font-size="11" fill="#0f766e" text-anchor="middle">M</text>
  <rect x="304" y="79" width="28" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/><text x="318" y="97" font-size="11" fill="#0f766e" text-anchor="middle">M</text>
  <rect x="338" y="79" width="28" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/><text x="352" y="97" font-size="11" fill="#0f766e" text-anchor="middle">M</text>
  <text x="390" y="97" font-size="11" fill="#0f766e">→ 范围到 448，刻度密</text>

  <text x="20" y="152" font-size="12.5" font-weight="700" fill="#1a1a1a">E5M2</text>
  <rect x="100" y="135" width="28" height="28" rx="5" fill="#f3f4f6" stroke="#9ca3af" stroke-width="1"/>
  <text x="114" y="153" font-size="11" fill="#374151" text-anchor="middle">±</text>
  <rect x="134" y="135" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="148" y="153" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="168" y="135" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="182" y="153" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="202" y="135" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="216" y="153" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="236" y="135" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="250" y="153" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="270" y="135" width="28" height="28" rx="5" fill="#dbeafe" stroke="#93c5fd" stroke-width="1"/><text x="284" y="153" font-size="11" fill="#1e40af" text-anchor="middle">E</text>
  <rect x="304" y="135" width="28" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/><text x="318" y="153" font-size="11" fill="#0f766e" text-anchor="middle">M</text>
  <rect x="338" y="135" width="28" height="28" rx="5" fill="#ccfbf1" stroke="#5eead4" stroke-width="1"/><text x="352" y="153" font-size="11" fill="#0f766e" text-anchor="middle">M</text>
  <text x="390" y="153" font-size="11" fill="#1e40af">→ 范围到 57,344，刻度疏</text>

  <line x1="20" y1="184" x2="660" y2="184" stroke="#e5e7eb" stroke-width="1"/>
  <text x="20" y="207" font-size="11" fill="#b91c1c" font-weight="700">本质是取舍：指数多 1 位 → 最大可表示值变成 128 倍；尾数少 1 位 → 刻度间隔翻倍、精度减半</text>
</svg>
<p class="cap">图 3：8 个格子的两种分法。E4M3 把一格给了尾数，E5M2 把这一格给了指数——一个换精度，一个换范围。</p>
</div>

精度差多少，用尺子看最直观。同样在 1 到 2 之间：

<div class="fig">
<svg viewBox="0 0 680 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="E4M3 与 E5M2 在 1 到 2 区间的刻度密度对比">
  <text x="20" y="24" font-size="14" font-weight="700" fill="#1a1a1a">同样在 1～2 之间，能量出多少种数？</text>
  <text x="20" y="43" font-size="11" fill="#6b7280">刻度越密 → 能表示的数越精细</text>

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
  <text x="600" y="104" font-size="10.5" fill="#0f766e" font-weight="700">步长 0.125</text>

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
  <text x="600" y="189" font-size="10.5" fill="#1e40af" font-weight="700">步长 0.25</text>

  <line x1="20" y1="226" x2="660" y2="226" stroke="#e5e7eb" stroke-width="1"/>
  <text x="20" y="244" font-size="11" fill="#374151">E4M3 能量出 1.125、1.375 这种数；E5M2 只能取到 1.25、1.5 —— 精度差整一倍</text>
</svg>
<p class="cap">图 4：尾数位数的差别直接体现为刻度密度。3 位尾数在 1～2 之间切出 8 档，2 位尾数只有 4 档。</p>
</div>

一张表把两者收束：

| 格式 | 符号+指数+尾数 | 最大有限值 | 1～2 间步长 | 设计目标 |
|---|---|---|---|---|
| **E4M3** | 1 + 4 + 3 | 448 | 0.125 | 精度优先，权重与激活 |
| **E5M2** | 1 + 5 + 2 | 57,344 | 0.25 | 范围优先，梯度 |

## 4. 为什么权重用 E4M3、梯度用 E5M2

分工不是拍脑袋，是两类张量的分布特征决定的：

**权重和激活：范围集中，需要精度。** 模型参数大多落在 −2～2 的小范围里，不需要天文数字般的量级，但需要「准」——每个参数差一点点，几十层累积下来就影响输出。所以尾数给 3 位，刻度密一点。

**梯度：动态范围极大，精度没那么重要。** 反向传播时梯度经常暴小（1e-6 量级），偶尔又暴大，动辄跨好几个数量级。这里「能表示得下」比「表示得准」重要得多——差个百分之几不影响优化方向，但一旦溢出或下溢到零，训练就废了。所以指数给 5 位，尾数砍到 2 位无所谓。

<div class="keybox">
<strong>一个类比：</strong>E4M3 像一把<strong>厘米尺</strong>——量身高够准，但量不了操场；E5M2 像一把<strong>卷尺</strong>——能量几百米，但读数只能到「大概半米」。训练时梯度是操场，权重是身高，各用各的尺。<br><br>
这正是 DeepSeek-V3 那套 FP8 训练配置的核心：<strong>权重 / 激活走 E4M3，梯度走 E5M2</strong>，再配合 per-tensor 或 per-block 的 scaling factor 补偿动态范围。
</div>

<div class="warnbox">
<strong>和 qt7 的呼应：精度族必须匹配，否则代价不是「差一点」而是「归零」。</strong>qt7 §1.2 讲过一个实测：NVFP4 的 draft 配 FP8 的 target，接受率<strong>降到 0%</strong>；配 NVFP4 的 target 才有约 62%。原因在于投机解码的接受判据 <code>u &lt; p_target/p_draft</code> 是一个比值，它假设两侧的差异只来自「谁更懂语言」，不来自「谁用了不同的舍入方式」。<br><br>
E4M3 和 E5M2 虽同属 FP8 家族，但<strong>误差结构不同</strong>（一个精度高、一个范围大，舍入方向可能相反）。所以「FP8 训练完再用 FP8 推理」这句话还不够精确——要确认两侧用的是同一个变体和同一套 scale 策略。<strong>最危险的指标是 PPL：格式不匹配时它看起来完全可以接受。</strong>
</div>

## 5. 小结

回到开头的三个问题：

```text
8-bit 是 FP8 吗？        → 不是。8-bit 是位宽，FP8 是其中一种浮点格式。
FP8/INT8/FP16/BF16 谁大？→ 位宽看名字，范围看指数，精度看尾数——三种排序不同。
E4M3 和 E5M2 差在哪？    → 8 个格子怎么分：前者 4+3 保精度，后者 5+2 保范围。
```

再压缩成一句话：**浮点格式的设计，就是在固定位宽预算下，在「范围」和「精度」之间做一次取舍**。看懂 E 和 M 后面的两个数字，就能自己推导出任何 FPx 格式的性格——不需要死记。

## 6. 系列导航

- 上一篇 **qt7 · 量化的三个边界**：投机解码、MLA 结构与端侧硬件。本篇 §4 的「精度族匹配」正是那条边界在 FP8 上的具体表现。
- **qt5 · KV Cache 量化与 FP4 前沿**：KIVI 的二分法、INT4 与 FP4 的精度分配差异。本篇是它的前置概念——先分清位宽与格式，再谈精度分配。
- **qt3 · SmoothQuant 与 AWQ**：按其重要性分配精度，本篇 §3 的「格子分配」是同一思想在格式层面的体现。
- **qt2 · RTN 与 GPTQ**：打包格式与 group size，本篇 §1 的 INT8 语境主要来自这条线。
- **qt1 · 量化的基本语言**：四条路线地图与命名规范。本篇补的是最底层的概念分层。
- **op2 · 模型量化总览**：系列导读与谱系总表。

站内相关：**fa4（DeepSeek V4）** 讲到 MLA→NSA 的架构演进，本篇 §4 的 FP8 训练配置与之同属 DeepSeek 的技术栈；**fw 系列**的推理引擎侧 kernel 选择，决定了 FP8 能不能真正跑到硬件上——格式选对只是第一步。
