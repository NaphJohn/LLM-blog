---
title: '量化手记（九）：MXFP8 / MXFP4 / HiF8——FP8 之后，低精度格式的两条路'
description: 'FP8 之后，低精度格式分出两条路：一条是把 scale 写进格式、由硬件原生处理（OCP 的 MX 家族，MXFP8 / MXFP4），一条是把动态范围做进格式、摆脱对细粒度 scale 的依赖（华为 HiF8 的锥形精度）。本篇讲清三者与 FP8 的关系：MX 是「元素 + 每 32 个共享一个 E8M0 scale」，HiF8 是「尾数位数随指数变化的非固定编码」，以及为什么 NVFP4 ≠ MXFP4、为什么这四个格式一起出现基本就是在说昇腾 950。'
pubDate: 2026-12-11
series: 量化手记
lang: zh
altLang: en
altHref: /en/blog/qt9-mxfp8-mxfp4-hif8
layout: ../../layouts/BlogPost.astro
---

## 0. 一句话主线

qt8 讲清了 FP8（E4M3 / E5M2）本身。但把 FP8 落到训练里，马上会撞上一堵墙：**它的动态范围太小**（E4M3 最大 448），必须配缩放（scale）才能用。而 scale 存多大粒度、谁来管，成了不同格式的分水岭。

```text
FP8 之后的两条路：
路线 A —— 把 scale 写进格式，硬件原生读写块缩放  → MXFP8 / MXFP4（OCP 微缩放）
路线 B —— 把动态范围做进格式，不再依赖细粒度 scale → HiF8（华为，锥形精度）
```

<strong>一句话记：</strong>MX 家族动的是「scale 怎么放」，HiF8 动的是「元素本身怎么编码」——两者不是同一维度的竞争。

## 1. 四个格式不在同一维度

先把四者摆平，否则很容易把 MXFP8 当成"某种新的 8 位浮点"，把 HiF8 当成"华为版 FP8"——都不对。

<div class="fig">
<svg viewBox="0 0 680 400" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="FP8、MXFP8、MXFP4、HiF8 四种格式的结构与缩放机制对比">
  <text x="30" y="26" font-size="14" font-weight="700" fill="#1a1a1a">四条路线：元素编码 × 缩放机制</text>
  <text x="30" y="46" font-size="11" fill="#6b7280">蓝 = 硬件原生块缩放　青 = 无块缩放</text>
  <text x="30" y="80" font-size="13" font-weight="700" fill="#1a1a1a" dominant-baseline="central">FP8</text>
  <rect x="110" y="62" width="150" height="38" rx="8" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/><text x="185" y="81" font-size="11" fill="#0f766e" text-anchor="middle" dominant-baseline="central">1 + E4 + M3</text>
  <text x="275" y="81" font-size="11" fill="#6b7280" dominant-baseline="central">裸元素 · 无块缩放</text>
  <text x="450" y="81" font-size="11" fill="#374151" dominant-baseline="central">scale 靠软件 recipe</text>
  <text x="30" y="140" font-size="13" font-weight="700" fill="#1a1a1a" dominant-baseline="central">MXFP8</text>
  <rect x="110" y="121" width="150" height="38" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/><text x="185" y="140" font-size="11" fill="#1e40af" text-anchor="middle" dominant-baseline="central">FP8 × 32 + E8M0</text>
  <text x="275" y="140" font-size="11" fill="#6b7280" dominant-baseline="central">硬件块缩放</text>
  <text x="450" y="140" font-size="11" fill="#374151" dominant-baseline="central">8.25 bit / 元素</text>
  <text x="30" y="200" font-size="13" font-weight="700" fill="#1a1a1a" dominant-baseline="central">MXFP4</text>
  <rect x="110" y="181" width="150" height="38" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/><text x="185" y="200" font-size="11" fill="#1e40af" text-anchor="middle" dominant-baseline="central">E2M1 × 32 + E8M0</text>
  <text x="275" y="200" font-size="11" fill="#6b7280" dominant-baseline="central">硬件块缩放</text>
  <text x="450" y="200" font-size="11" fill="#374151" dominant-baseline="central">4.25 bit / 元素</text>
  <text x="30" y="260" font-size="13" font-weight="700" fill="#1a1a1a" dominant-baseline="central">HiF8</text>
  <rect x="110" y="241" width="150" height="38" rx="8" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/><text x="185" y="260" font-size="11" fill="#0f766e" text-anchor="middle" dominant-baseline="central">S + Dot + E + M</text>
  <text x="275" y="260" font-size="11" fill="#6b7280" dominant-baseline="central">无块缩放</text>
  <text x="450" y="260" font-size="11" fill="#374151" dominant-baseline="central">锥形精度 · 范围近 FP16</text>
  <line x1="30" y1="300" x2="650" y2="300" stroke="#e5e7eb" stroke-width="1"/>
  <text x="30" y="324" font-size="11" fill="#374151">MX 家族：每 32 个元素共用一个 E8M0 scale（2 的整数幂）——乘 scale 只是改指数，硬件几乎零成本</text>
  <text x="30" y="348" font-size="11" fill="#374151">HiF8：靠 Dot 域动态分配指数 / 尾数位，动态范围 [-22, 15]，接近 FP16 的 40 个 binade</text>
  <text x="30" y="376" font-size="11" fill="#b91c1c" font-weight="700">注意：NVFP4 ≠ MXFP4（前者 16 元素块 + E4M3 scale，后者 32 元素块 + E8M0），两者不兼容</text>
</svg>
<p class="cap">图 1：FP8 是裸元素，MXFP8 / MXFP4 是「元素 + 硬件块缩放」，HiF8 是另一套元素编码——四条路线分属两条独立的轴。</p>
</div>

## 2. 路线 A：MX 微缩放——把 scale 写进格式

OCP《Microscaling Formats Specification v1.0》（2023，AMD / Arm / Intel / Meta / Microsoft / NVIDIA / Qualcomm 共同贡献）定义了一个很朴素的结构：**把张量按连续 32 个元素切块，每块共用一个 8 位的 E8M0 scale**。

```text
一个 MX 块 = 32 个元素 + 1 个 E8M0 scale
E8M0：8 位全给指数，无符号、无尾数，只能表示 2^e（e ∈ [-127,127]）
还原： value_i = element_i × 2^(e-127)
```

为什么 scale 非要限定成 2 的整数幂？因为乘以 2^k 在硬件里只是**调整指数位**，不需要浮点乘法，也不引入额外舍入误差——scale 这一层近乎免费。这是 MX 能被张量核原生支持的前提。

<div class="fig">
<svg viewBox="0 0 680 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MX 块缩放结构：32 个元素共享一个 E8M0 scale">
  <text x="30" y="26" font-size="14" font-weight="700" fill="#1a1a1a">一个 MX 块 = 32 个元素 + 1 个共享 scale</text>
  <text x="30" y="45" font-size="11" fill="#6b7280">以 MXFP4 为例：元素 E2M1（4 bit），scale E8M0（8 bit）</text>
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
  <text x="170" y="96" font-size="14" fill="#6b7280">···</text>
  <text x="270" y="96" font-size="14" fill="#6b7280">···</text>
  <text x="368" y="96" font-size="14" fill="#6b7280">···</text>
  <text x="468" y="96" font-size="14" fill="#6b7280">···</text>
  <rect x="574" y="72" width="76" height="56" rx="6" fill="#fef3c7" stroke="#fcd34d" stroke-width="1"/>
  <text x="612" y="94" font-size="11" fill="#92400e" text-anchor="middle" font-weight="700">E8M0</text>
  <text x="612" y="112" font-size="10" fill="#92400e" text-anchor="middle">共享 scale</text>
  <text x="30" y="160" font-size="11" fill="#374151">32 × 4 bit 元素 + 8 bit scale = 136 bit / 块 → 摊薄后 4.25 bit / 元素</text>
  <text x="30" y="186" font-size="11" fill="#374151">E2M1 单元素最大只有 ±6，靠这个共享 scale 把动态范围补回来</text>
  <line x1="30" y1="206" x2="650" y2="206" stroke="#e5e7eb" stroke-width="1"/>
  <text x="30" y="228" font-size="11" fill="#b91c1c" font-weight="700">MXFP8 = 元素换成 E4M3 / E5M2，结构不变，摊薄后 8.25 bit / 元素</text>
</svg>
<p class="cap">图 2：MX 的块结构。scale 只占每块 8 bit，摊到 32 个元素上几乎免费——这就是它能做到 4.25 bit/元素还保住动态范围的原因。</p>
</div>

OCP 规范里一共定义了四种具体格式，结构完全相同，只换元素类型：

| 格式 | 元素类型 | 元素位宽 | 块大小 | scale | 每元素摊薄 |
|---|---|---|---|---|---|
| **MXFP8** | FP8 E4M3 或 E5M2 | 8 | 32 | E8M0 | 8.25 bit |
| **MXFP6** | FP6 E2M3 或 E3M2 | 6 | 32 | E8M0 | 6.25 bit |
| **MXFP4** | FP4 E2M1 | 4 | 32 | E8M0 | 4.25 bit |
| **MXINT8** | INT8 | 8 | 32 | E8M0 | 8.25 bit |

<div class="warnbox">
<strong>MXFP4 ≠ NVFP4，这是最容易踩的兼容坑。</strong>NVFP4 是 NVIDIA 自己的变体：块大小是 <strong>16</strong> 而非 32，块 scale 用 <strong>E4M3</strong>（能表示 1.25 这种非 2 的幂，精度更细）再加一个 per-tensor 的 FP32 二级 scale，摊薄后 4.5 bit/元素。两者都能在 Blackwell 上原生跑，但<strong>编码不互通</strong>——按 qt7 的教训，格式族不匹配在投机解码里不是掉点，是接受率归零。看到"FP4"三个字一定要问清楚是哪一个。
</div>

## 3. 路线 B：HiF8——把动态范围做进元素本身

HiF8（HiFloat8）是华为提出的 8 位格式，白皮书见于 arXiv 2409.16626，2026 年 6 月由全球计算联盟发布为团体标准 T/GCC 4002—2026。它走的是和 MX 完全相反的思路：**不搞块缩放，而是让元素自己覆盖足够大的范围**。

做法是在符号位后面插一个 2–4 位的 **Dot（点位）域**，显式告诉解码器"当前这个数的指数占几位"，剩下的位是尾数。于是尾数位数随指数绝对值增大而减少——这就是**锥形精度（tapered precision）**。

<div class="fig">
<svg viewBox="0 0 680 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="HiF8 锥形精度：尾数位数随指数绝对值增大而减少">
  <text x="30" y="26" font-size="14" font-weight="700" fill="#1a1a1a">HiF8：指数越大，尾数越少（锥形精度）</text>
  <text x="30" y="45" font-size="11" fill="#6b7280">AI 数据集中在 0 附近 → 那里给足精度；大值罕见 → 牺牲精度换范围</text>
  <text x="30" y="88" font-size="12" font-weight="700" fill="#374151" dominant-baseline="central">指数 0~±1</text>
  <rect x="130" y="72" width="420" height="32" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/><text x="340" y="88" font-size="11" fill="#0f766e" text-anchor="middle" dominant-baseline="central">尾数 3 位 · 最精细</text>
  <text x="30" y="132" font-size="12" font-weight="700" fill="#374151" dominant-baseline="central">指数 ±2~3</text>
  <rect x="130" y="116" width="350" height="32" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/><text x="305" y="132" font-size="11" fill="#0f766e" text-anchor="middle" dominant-baseline="central">尾数 3 位</text>
  <text x="30" y="176" font-size="12" font-weight="700" fill="#374151" dominant-baseline="central">指数 ±4~7</text>
  <rect x="130" y="160" width="270" height="32" rx="6" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/><text x="265" y="176" font-size="11" fill="#1e40af" text-anchor="middle" dominant-baseline="central">尾数 2 位</text>
  <text x="30" y="220" font-size="12" font-weight="700" fill="#374151" dominant-baseline="central">指数 ±8~15</text>
  <rect x="130" y="204" width="170" height="32" rx="6" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/><text x="215" y="220" font-size="11" fill="#1e40af" text-anchor="middle" dominant-baseline="central">尾数 1 位 · 最粗</text>
  <line x1="30" y1="252" x2="650" y2="252" stroke="#e5e7eb" stroke-width="1"/>
  <text x="30" y="274" font-size="11" fill="#374151">E4M3 尾数固定 3 位、最大 448；HiF8 范围到 ±2¹⁵、最小正规值 2⁻²²，共 38 个 binade（FP16 是 40 个）</text>
</svg>
<p class="cap">图 3：HiF8 的锥形精度。尾部越来越短，但指数区间连续无重叠——用变长前缀码在无冗余的前提下把范围撑开。</p>
</div>

**它凭什么能甩掉 scale？** 看数字就明白：E4M3 的可表示范围是 2⁻⁶ 到 2⁸（约 15 个 binade），所以非配 scale 不可；HiF8 靠 Dot + DML（非规格化）模式覆盖 [-22, 15] 共 38 个 binade，和 FP16 的 40 个几乎一样。范围够宽，就能用 per-tensor 甚至近乎免 scale 的量化，省掉 scale 的访存、乘法和二次量化问题——qt5 讲过的 KV cache 合并场景里，反复量化 / 反量化正是一个隐蔽的坑。

代价是硬件：变长前缀码的解码电路比固定位宽的 E4M3 复杂得多，这是它目前只有昇腾支持的原因之一。

| 格式 | 位宽分配 | 动态范围 | 块缩放 | 提出方 / 原生硬件 |
|---|---|---|---|---|
| FP8 E4M3 | 固定 1+4+3 | [-6, 8] | 无 | OCP · H100 / 4090 / MI300 / 昇腾 950 |
| MXFP8 | FP8 元素 + E8M0 | 靠 scale 扩展 | 32 元素共享 | OCP MX · B200 / 昇腾 950 |
| MXFP4 | E2M1 + E8M0 | 元素 ±6，靠 scale 扩展 | 32 元素共享 | OCP MX · B200 / 昇腾 950 |
| **HiF8** | 变长 S+Dot+E+M | **[-22, 15]，38 binade** | **无** | 华为 / GCC · **仅昇腾 950** |

## 4. 为什么这四个格式会一起出现

如果你在一份规格书里同时看到 FP8、MXFP8、MXFP4 和 HiF8，基本可以确定是**昇腾 950**——因为 HiF8 目前只有华为一家实现。

```text
昇腾 950PR（2026 Q1，HiBL 1.0，面向 Prefill / 推荐）
  128 GB / 1.6 TB/s · FP8 / MXFP8 / HiF8 算力 1 PFLOPS · MXFP4 2 PFLOPS
昇腾 950DT（2026 Q4，HiZQ 2.0，面向 Decode / 训练）
  144 GB / 4 TB/s · 同样支持四种格式
```

对比 NVIDIA 一侧：Hopper（H100/H200）只有 FP8，没有 MX 块缩放的硬件路径；Blackwell（B200/GB200）才把 MXFP8 / MXFP4 / NVFP4 做成张量核原生类型，FP4 吞吐在 GB200 上约为 FP8 的 2 倍、GB300 上约 3 倍。

<div class="keybox">
<strong>两条路线的工程含义：</strong>MX 家族是"把缩放做成标准件"——硬件负责 32 元素一块的 scale，软件 recipe 简单，代价是要管 scale 的存储和二次量化；HiF8 是"把范围做成标准件"——元素自己够宽，不需要 scale，代价是解码电路复杂、生态只有一家。<br><br>
从华为 CANN 社区的口径看，选型大致是：<strong>HiF8 在训练与复杂 decoding attention 上更稳</strong>（范围接近 FP16）；<strong>MXFP8 在 GQA 和部分 GEMM 上表现好</strong>，但 KV cache 合一场景有二次量化问题；<strong>MXFP4 适合和 MXFP8 组 W4A8</strong>，用在精度冗余大的 MoE expert 层。这类结论带厂商立场，要按自己的模型和硬件跑基准。
</div>

## 5. 小结

```text
FP8     → 裸 8 位浮点，动态范围小，scale 是软件 recipe
MXFP8   → FP8 元素 + 32 元素共享 E8M0 scale，硬件原生
MXFP4   → 4 位 E2M1 元素 + 同样的块缩放，摊薄 4.25 bit/元素
HiF8    → 变长锥形精度，范围近 FP16，不依赖块缩放
```

压缩成一句：**FP8 之后的分歧，是"scale 归硬件管"还是"范围归格式管"**。前者是开放标准、多家跟进（OCP MX），后者是单一厂商的自研路线（HiF8）。看懂这条分岔，再看到"原生支持 XX 低精度格式"的规格表，就知道每一格背后是不同的工程取舍。

## 6. 系列导航

- 上一篇 **qt8 · FP8 到底是个啥**：位宽 vs 格式、E4M3 / E5M2 的 8 个格子怎么分。本篇是它在工程 recipe 层的延伸。
- **qt7 · 量化的三个边界**：投机解码、MLA 与端侧硬件。本篇 §2 的"格式族不匹配"正是那条边界在 FP4 上的翻版。
- **qt5 · KV Cache 量化与 FP4 前沿**：NVFP4 微缩放如何改写选型。本篇 §2 的 MXFP4 对照着读，能看清 NVIDIA 与 OCP 两条 FP4 路线。
- **qt1 · 量化的基本语言**：四条路线地图与命名规范，本篇补的是低精度格式的标准生态。
- **op2 · 模型量化总览**：系列导读与谱系总表。
