---
title: DSpark 的吞吐账与 GLM-5.2 工程适配：E[τ]、置信度收益表与昆仑芯 P800 三条实践
description: 把 DSpark 从"机制"算成"账"：E[τ]=1+Σa_i 的推导与两个算例、验证长度 0→8 的边际收益表、硬件感知调度的最大化目标、GLM-5.2 Dspark 的 78 层/block=8/2048 滑窗配置解剖，以及昆仑芯 P800 上 SGLang 适配的三条工程实践（34 页环形 Draft KV、SIDECAR HiCache、PD 分离与 CP 的 KV/hidden 搬运）。
pubDate: 2026-12-24
series: 推测解码手记
lang: zh
altLang: en
altHref: /en/blog/ep9-dspark-throughput-kunlun
layout: ../../layouts/BlogPost.astro
---

> 一句话主线：**ep4 讲清了 DSpark "怎么跑"，这一篇算的是"值不值"——分子不是草稿生成了几个 token，而是 Target Verify 之后真正能提交的期望 token 数 `E[τ]=1+Σa_i`；分母是 Draft + Verify + Overhead 三段耗时；而真正让这套账在国产卡上跑起来的，是 Draft KV 的 34 页环形复用、SIDECAR 化的 draft HiCache，以及 MLA 与 MHA 混布下的跨节点搬运。**

本篇属于「推测解码手记」系列 Ep9，接 ep4（DSpark 机制）/ ep7（置信度头）/ ep8（组合之问）。前八篇讲机制与路线，这一篇补的是**算账 + 工程落地**两块：前八篇里没有的公式推导、数值表、GLM-5.2 配置解剖和昆仑芯 P800 适配细节，都在这里。

> 归属先对齐：DSpark 算法由 DeepSeek + 北京大学开源（见 ep4）。本文的例子是 **GLM-5.2 上的 Dspark 实现**（Target 78 层 MLA+DSA、Draft MHA+SWA），两者是"同一算法、不同宿主模型"的关系，不是两个算法。

## 1. 分子到底是什么：E[τ]

### 1.1 定义

一次投机迭代（一轮 Draft + 一轮 Verify）实际能输出多少个 Token，记作 `τ`。多轮平均就是 `E[τ]`。

假设一次 Draft 生成 `K` 个候选，第 `j` 个位置的条件接受概率为 `c_j`（在"前 j-1 个都被接受"的条件下），定义前缀存活概率：

```text
a_i = Π_{j=1}^{i} c_j        （前 i 个 Draft Token 全部被接受的概率）
```

那么：

```text
E[τ] = 1 + Σ_{i=1}^{K} a_i
```

那个 **1** 的来历：无论接受几个，Target Model 总会在"第一个被拒绝的位置"给出修正 token；或者全部接受时，额外再吐一个。所以每一轮的产出 = 被接受的前缀长度 + 1。

### 1.2 算例一：K=4，c=(0.9, 0.8, 0.7, 0.6)

```text
a_1 = 0.9
a_2 = 0.9 × 0.8 = 0.72
a_3 = 0.9 × 0.8 × 0.7 = 0.504
a_4 = 0.9 × 0.8 × 0.7 × 0.6 = 0.3024

E[τ] = 1 + 0.9 + 0.72 + 0.504 + 0.3024 = 3.4264
```

即每轮平均输出约 **3.43 个 Token**。

### 1.3 回到 Throughput

```text
Throughput_DS = E[τ] / (T_draft + T_verify + T_overhead)

            = 每轮平均输出 Token 数 / 每轮投机迭代耗时
```

单位 Token/s，单请求场景下就是平均生成速度。

Batch 场景分母是整批耗时，分子要改成批内所有请求的期望输出之和：

```text
Throughput_DS,batch = Σ_{r=1}^{B} E[τ_r] / (T_draft,batch + T_verify,batch + T_overhead,batch)
```

**核心区别：分子不是 Draft 生成的候选数，而是经过 Target Verify 后最终期望能提交并输出的 Token 数。** 把 `K` 从 4 加到 8，分子不会翻倍——它只按 `a_i` 的衰减速度缓慢爬升，下一节就是这条曲线的精确数值。

<div class="fig">
<svg viewBox="0 0 680 250" width="100%" role="img" font-family="-apple-system,PingFang SC,Microsoft YaHei,sans-serif">
  <title>E[τ] 的构成：1 + 前缀存活概率之和</title>
  <desc>四个候选位置的前缀存活概率 a1=0.9, a2=0.72, a3=0.504, a4=0.3024，加上 Target 修正位 1，合计 3.4264。</desc>
  <text x="20" y="22" font-size="15" font-weight="500" fill="#412402">E[τ] = 1 + 0.9 + 0.72 + 0.504 + 0.3024 = 3.4264</text>

  <line x1="60" y1="200" x2="620" y2="200" stroke="#888780" stroke-width="1"/>

  <rect x="80" y="60" width="80" height="140" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
  <text x="120" y="52" font-size="12" fill="#0C447C" text-anchor="middle">1.0000</text>
  <text x="120" y="220" font-size="12" fill="#444441" text-anchor="middle">Target 修正位</text>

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

  <text x="20" y="240" font-size="11" fill="#444441">柱高 = 该位置对期望输出的边际贡献；越往后越矮 → 加长草稿的收益递减</text>
</svg>
</div>

## 2. 置信度收益表：验证长度该取几

### 2.1 八个位置的条件概率与前缀存活

Confidence Head 输出 8 个位置的条件接受概率：

```text
confidence = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40]
prefix_survival = torch.cumprod(confidence, dim=-1)
```

| 位置 | 条件置信度 c_i | 前缀存活概率 a_i |
|---|---|---|
| 1 | 0.95 | 0.9500 |
| 2 | 0.90 | 0.8550 |
| 3 | 0.85 | 0.7268 |
| 4 | 0.80 | 0.5814 |
| 5 | 0.70 | 0.4070 |
| 6 | 0.60 | 0.2442 |
| 7 | 0.50 | 0.1221 |
| 8 | 0.40 | 0.0488 |

期望接受的 Draft 数：

```text
E[N_accepted] = Σ_{i=1}^{8} a_i
              = 0.9500 + 0.8550 + 0.7268 + 0.5814
              + 0.4070 + 0.2442 + 0.1221 + 0.0488
              ≈ 3.9353

E[τ] = 1 + 3.9353 = 4.9353
```

### 2.2 不同验证长度下的期望收益

| 验证候选数 k | Target Q Length (1+k) | 期望有效输出 E[τ] |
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

**读法**：从 k=5 加到 k=8，Target Verify 的 Query 从 6 涨到 9（**+50%**），期望有效输出只从 4.5201 涨到 4.9353（**+9.18%**）。

于是有一条很硬的判据：**如果多验证这 3 个位置带来的整轮耗时增幅超过 9.18%，继续验证就是净亏**。这就是 Confidence Scheduler 存在的全部理由——它不是一个"更聪明"的启发式，而是一道有明确阈值的成本收益题。

<div class="fig">
<svg viewBox="0 0 680 300" width="100%" role="img" font-family="-apple-system,PingFang SC,Microsoft YaHei,sans-serif">
  <title>验证长度 0→8 的边际收益递减</title>
  <desc>横轴为验证候选数 k，纵轴为期望有效输出 E[τ]，曲线从 1.0 升到 4.9353，k 大于 5 之后明显趋平。</desc>
  <text x="20" y="22" font-size="15" font-weight="500" fill="#412402">E[τ] 随验证长度 k 的边际递减</text>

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

  <text x="20" y="284" font-size="11" fill="#444441">阈值判据：多验证 3 个位置若让整轮耗时涨过 9.18%，就是净亏 → 这正是置信度调度要裁掉的后缀</text>
</svg>
</div>

> 口径提示：block_size=8 在配置里指「1 个 Anchor + 7 个待预测位置」，而上面这个算例用的是 K=8 个候选（Q_len=9）。公式不变，只是上界从 8 换成 7。读到具体表格时留意是哪一种口径。

## 3. 硬件感知调度：一个最大化问题

对于实际系统，最优 Verify Length 不只和 `a_i` 有关，还和当前负载、硬件算力曲线有关。

设当前有 `B` 个请求，第 `r` 个请求选择验证 `k_r` 个候选，则 Target Verify 的 Batch 总 Query Token 数为：

```text
Q_total = Σ_{r=1}^{B} (1 + k_r)        （每个请求多带 1 个 Anchor）
```

单个请求的期望输出为 `E[τ_r] = 1 + Σ_{i=1}^{k_r} a_{r,i}`，整批为：

```text
E[τ_batch] = Σ_{r=1}^{B} (1 + Σ_{i=1}^{k_r} a_{r,i})
```

调度的目标函数：

```text
max_{k_r}   E[τ_batch] / (T_draft + T_verify(Q_total) + T_overhead)
```

这是简化性能模型，真实 Scheduler 还要拟合硬件实测曲线。两条区域性的结论：

- **低负载**：Target 仍在 Memory Bound 区，多加几个 Verify Token 几乎不涨耗时（权重读一次，多算几个 query 是白送的），可以取较长验证长度；
- **高负载**：计算资源利用率已经上来，继续塞低接受概率的候选会占 Batch Capacity，必须严格收紧 Verify Length。

这也解释了为什么自适应调度在高并发下会"反噬"（ep8 §2.4 提过）：负载感知没做对时，K 选大了直接掉吞吐。

## 4. GLM-5.2 Dspark 的配置解剖

### 4.1 配置表

| 参数 | 配置 | 说明 |
|---|---|---|
| Target Layers | 78 | Target Transformer 层数 |
| Target Attention | MLA + DSA | Target 侧注意力 |
| Draft Attention | MHA | Draft 侧注意力 |
| block_size | 8 | 单次 Draft 的 Block 大小 |
| sliding_window | 2048 | Draft 滑动窗口 |
| aux_hidden_state_layer_ids | [2, 20, 39, 58, 75] | Target 特征提取层 |
| Markov Head | Low-rank | 低秩 Token 转移建模 |

五模块分工：

| 模块 | 作用 |
|---|---|
| Hidden States Fusion | 提取并融合 Target 多层中间特征 |
| Parallel Draft Backbone | 一次 Forward 并行算整个 Block 的 Hidden States |
| Markov Head | 按前一个候选 Token 修正当前位置 Logits |
| Confidence Head | 预测每个候选位置的条件接受概率 |
| Confidence Scheduler | 按置信度与验证成本决定实际 Verify 长度 |

设计要点一句话：**把原本要串行多次的 Draft Forward，拆成"一次并行 Backbone Forward + 多次轻量 Head 计算"。** 重活（Transformer）并行，轻活（顺序依赖）串行。

### 4.2 不重算上下文：KV Injection

DSpark 与独立 Draft Model 的关键区别：Draft **不对完整历史 Token 序列做 Transformer 计算**，而是直接吃 Target 已经算好的中间层 Hidden States（继承自 DFlash 的 KV Injection）。

```text
H_concat = Concat(H^(2), H^(20), H^(39), H^(58), H^(75))    ∈ R^{T × 5H_t}
C        = RMSNorm(H_concat · W_f)                          ∈ R^{T × H_d}
```

`C` 不是当普通 Token 输入逐层过 Draft Transformer，而是在**每一层 Attention 里**用该层自己的 K/V 投影权重转成 Context KV：

```text
K_ctx^(l) = C · W_K^(l)     V_ctx^(l) = C · W_V^(l)     ∈ R^{T × N_kv × D_h}
```

同一份 `C`，每层权重不同 → 各层 Context KV 也不同。

**Target KV Cache ≠ Draft Context KV Cache**，这张表必须记牢：

| 维度 | Target KV Cache | Draft Context KV Cache |
|---|---|---|
| 数据来源 | Target 各层自身计算 | Target 多层融合特征 |
| Attention 类型 | MLA + DSA | MHA |
| 投影权重 | Target Attention 权重 | Draft Attention 权重 |
| 历史范围 | Target Cache + 稀疏注意力管理 | Draft Sliding Window 约束 |
| 能否直接复用 | 不可以直接当 Draft MHA KV | Draft 专用 |

所以 DSpark 虽然复用了 Target 的 Hidden States，**仍然要维护一份独立的 Draft KV Cache**——这是后面昆仑适配里"34 页环形"和"PD 分离要搬两份 KV"的根源。

<div class="fig">
<svg viewBox="0 0 680 330" width="100%" role="img" font-family="-apple-system,PingFang SC,Microsoft YaHei,sans-serif">
  <title>GLM-5.2 Dspark 五模块与数据流</title>
  <desc>Target 的 5 层 hidden states 融合成 Context Features，注入 Draft 每层 Attention 生成 Context KV；Draft Block 一次前向出 8 个 hidden states；Markov Head 串行修正 Logits；Confidence Head 输出 c_i 交调度器决定验证长度；Target Verify 后再回写 KV。</desc>
  <defs>
    <marker id="a9" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
    </marker>
  </defs>

  <rect x="20" y="18" width="150" height="46" rx="6" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
  <text x="95" y="38" font-size="12" font-weight="500" fill="#0C447C" text-anchor="middle">Target 78 层</text>
  <text x="95" y="54" font-size="11" fill="#0C447C" text-anchor="middle">取第 2/20/39/58/75 层</text>

  <line x1="170" y1="41" x2="196" y2="41" stroke="#185FA5" stroke-width="1.4" marker-end="url(#a9)"/>

  <rect x="200" y="18" width="150" height="46" rx="6" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
  <text x="275" y="38" font-size="12" font-weight="500" fill="#0C447C" text-anchor="middle">Hidden States Fusion</text>
  <text x="275" y="54" font-size="11" fill="#0C447C" text-anchor="middle">Concat → RMSNorm → C</text>

  <line x1="350" y1="41" x2="376" y2="41" stroke="#185FA5" stroke-width="1.4" marker-end="url(#a9)"/>

  <rect x="380" y="18" width="150" height="46" rx="6" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/>
  <text x="455" y="38" font-size="12" font-weight="500" fill="#26215C" text-anchor="middle">Context KV（每层）</text>
  <text x="455" y="54" font-size="11" fill="#3C3489" text-anchor="middle">K_ctx=C·W_K ｜ V_ctx=C·W_V</text>

  <line x1="455" y1="64" x2="455" y2="92" stroke="#534AB7" stroke-width="1.4" marker-end="url(#a9)"/>

  <rect x="200" y="96" width="330" height="52" rx="6" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/>
  <text x="365" y="117" font-size="12" font-weight="500" fill="#26215C" text-anchor="middle">Parallel Draft Backbone（一次 Forward，block=8，SWA=2048）</text>
  <text x="365" y="135" font-size="11" fill="#3C3489" text-anchor="middle">输入 [Anchor, MASK×7] → 出 8 个 Hidden States + 基础 Logits</text>

  <line x1="365" y1="148" x2="365" y2="172" stroke="#534AB7" stroke-width="1.4" marker-end="url(#a9)"/>

  <rect x="200" y="176" width="150" height="46" rx="6" fill="#EAF3DE" stroke="#639922" stroke-width="0.5"/>
  <text x="275" y="196" font-size="12" font-weight="500" fill="#27500A" text-anchor="middle">Markov Head（串行）</text>
  <text x="275" y="212" font-size="11" fill="#3B6D11" text-anchor="middle">z_i = LM(h_i) + Δ(x_{i-1})</text>

  <line x1="350" y1="199" x2="376" y2="199" stroke="#639922" stroke-width="1.4" marker-end="url(#a9)"/>

  <rect x="380" y="176" width="150" height="46" rx="6" fill="#FAEEDA" stroke="#BA7517" stroke-width="0.5"/>
  <text x="455" y="196" font-size="12" font-weight="500" fill="#633806" text-anchor="middle">Confidence Head</text>
  <text x="455" y="212" font-size="11" fill="#854F0B" text-anchor="middle">c_i = σ([h_i, e_{i-1}]·W_c)</text>

  <line x1="455" y1="222" x2="455" y2="246" stroke="#BA7517" stroke-width="1.4" marker-end="url(#a9)"/>

  <rect x="330" y="250" width="200" height="40" rx="6" fill="#FAEEDA" stroke="#BA7517" stroke-width="0.5"/>
  <text x="430" y="268" font-size="12" font-weight="500" fill="#633806" text-anchor="middle">Confidence Scheduler</text>
  <text x="430" y="283" font-size="11" fill="#854F0B" text-anchor="middle">按 a_i 与硬件成本定 k</text>

  <line x1="330" y1="270" x2="180" y2="270" stroke="#BA7517" stroke-width="1.4" marker-end="url(#a9)"/>
  <rect x="20" y="250" width="156" height="40" rx="6" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
  <text x="98" y="268" font-size="12" font-weight="500" fill="#0C447C" text-anchor="middle">Target Verify</text>
  <text x="98" y="283" font-size="11" fill="#0C447C" text-anchor="middle">Q_len = 1 + k</text>

  <text x="20" y="316" font-size="11" fill="#444441">Verify 后：只保留 Anchor + 被接受前缀的 Hidden States → 重建 Draft Context KV → 下一轮</text>
</svg>
</div>

### 4.3 Draft Attention：Query 来自当前 Block，Key/Value 来自历史 + 当前

Block 输入（block_size=8）：`[E, MASK, MASK, MASK, MASK, MASK, MASK, MASK]`，其中 `E` 是 Target 刚确认、尚未自己跑过 Forward 的 Anchor。

```text
Q_block = X·W_Q    K_block = X·W_K    V_block = X·W_V      X ∈ R^{8 × H_d}
K = Concat(K_ctx, K_block)
V = Concat(V_ctx, V_block)
O = Softmax(Q_block·K^T / √D_h + M)·V
```

有效历史 2048 + 当前 Block 8 的 shape（省略 Batch）：

| 张量 | Shape |
|---|---|
| Q Block | [8, num_heads, head_dim] |
| K / V Context | [2048, num_kv_heads, head_dim] |
| K / V Block | [8, num_kv_heads, head_dim] |
| K / V Concat | [2056, num_kv_heads, head_dim] |
| Attention Score | [num_heads, 8, 2056] |
| Attention Output | [8, num_heads, head_dim] |

长上下文时，Draft 按 Sliding Window（2048）只访问最近上下文 + 当前 Block，不去碰完整历史 Context KV。

## 5. Markov Head：低秩账

### 5.1 计算

纯并行预测的问题：第 `i` 个位置的分布无法根据第 `i-1` 个位置**实际采样得到的 Token** 调整。Markov Head 在原始 LM Head 输出上加一个低秩 bias：

```text
e_{i-1} = W_1[x_{i-1}]            e_{i-1} ∈ R^R     （前一个 Token ID 查表 → Markov Embedding）
Δz_i    = e_{i-1}·W_2             Δz_i    ∈ R^V
z_i^final = z_base[i-1] + Δz_i
x_i     ~ Softmax(z_i^final)      i = 1..K
```

`W_1 ∈ R^{V×R}`、`W_2 ∈ R^{R×V}`。此外还支持 Hidden State 门控、循环状态等变体。注意它**不重算 Transformer Hidden States**，只对已算好的 Logits 做轻量修正。

### 5.2 为什么必须低秩

直接建 Token 转移矩阵 `W_transition ∈ R^{V×V}`，每个 Token 都要一份完整词表 Logits Bias。以 `vocab_size = 154880`、`markov_rank = 256`、FP16 为例：

| 方案 | 参数量 | 相对 |
|---|---|---|
| 完整转移矩阵 V² | 154880² = **23,987,814,400**（~24.0B） | 1× |
| 低秩分解 2VR | 2 × 154880 × 256 = **79,298,560**（~79.3M） | **约 1/302** |

低秩分解把"词表级的转移关系"压到 79M 量级，才谈得上"轻量级串行头"。

## 6. Verify 侧的无损数学

### 6.1 接受判据

Draft 分布 `q`、Target 分布 `p`，候选 `x_i` 从 `q` 采样得到：

```text
P_accept(x_i) = min(1, p_i(x_i) / q_i(x_i))
```

- `p ≥ q`：Target 更认可，直接接受（概率 1）；
- `p < q`：Draft 过度采样，按 `p/q` 的概率接受。

取 `u ~ U(0,1)`，`u < P_accept` 则接受，否则拒绝并停止接受后续候选。

### 6.2 四 Token 算例

| Token | Draft q | Target p | 接受概率 | 直接接受概率 |
|---|---|---|---|---|
| A | 0.50 | 0.30 | 0.60 | 0.30 |
| B | 0.30 | 0.20 | 0.6667 | 0.20 |
| C | 0.10 | 0.30 | 1.00 | 0.10 |
| D | 0.10 | 0.20 | 1.00 | 0.10 |
| 合计 | 1.00 | 1.00 | — | **0.70** |

A、B 已经对齐 Target 概率，C 还缺 0.20、D 缺 0.10，合计 0.30 的拒绝概率需要重新分配。

### 6.3 残差分布与无损证明

```text
p_residual(x) = max(p(x) - q(x), 0) / Σ_y max(p(y) - q(y), 0)
```

代入：`p-q = [-0.20, -0.10, 0.20, 0.10]` → 截断为 `[0, 0, 0.2, 0.1]` → 归一化 `[0, 0, 0.6667, 0.3333]`。

| Token | 直接接受 | 拒绝后补偿 | 最终输出 | Target 原始 |
|---|---|---|---|---|
| A | 0.30 | 0 | 0.30 | 0.30 |
| B | 0.20 | 0 | 0.20 | 0.20 |
| C | 0.10 | 0.30 × 0.6667 = 0.20 | 0.30 | 0.30 |
| D | 0.10 | 0.30 × 0.3333 = 0.10 | 0.20 | 0.20 |

恒等式：

```text
P_output(x) = min(p(x), q(x)) + max(p(x) - q(x), 0) = p(x)
```

这就是"无损"的精确含义：**保持输出概率分布一致**，不是每次采样出完全相同的 Token 序列。

## 7. Ragged Verify：Static 还是 Compact

置信度调度让不同请求的 Verify Length 不同，形成 Ragged Batch。三个请求候选长度 7 / 3 / 1，含 Anchor 的 Target Query Length 为 8 / 4 / 2。

| 维度 | Static Ragged Verify | Compact Ragged Verify |
|---|---|---|
| Tensor Shape | 固定 | 动态或按 Bucket 对齐 |
| Token Layout | 每请求保留固定宽度 | 有效 Token 连续排列 |
| Padding | 存在 | 较少或不存在 |
| 有效 Token 密度 | 较低 | 较高 |
| Graph Capture | 相对容易 | 需处理动态 Shape |
| Attention Metadata | 固定宽度好组织 | 需维护请求边界与 Offset |

<div class="fig">
<svg viewBox="0 0 680 240" width="100%" role="img" font-family="-apple-system,PingFang SC,Microsoft YaHei,sans-serif">
  <title>Static 与 Compact 两种 Ragged Verify 布局</title>
  <desc>上方 Static：三个请求各占 8 列固定宽度，有效 token 之外填 padding；下方 Compact：有效 token 连续排列，按 offset 区分请求边界。</desc>
  <text x="20" y="20" font-size="13" font-weight="500" fill="#412402">Static Ragged Verify（固定宽度 8，含 padding）</text>
  <g>
    <rect x="20" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="76" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="132" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="188" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="244" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="300" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="356" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="412" y="32" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
    <rect x="20" y="62" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="76" y="62" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="132" y="62" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="188" y="62" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="244" y="62" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="300" y="62" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="356" y="62" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="412" y="62" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/>
    <rect x="20" y="92" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="76" y="92" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="132" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="188" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="244" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="300" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="356" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/><rect x="412" y="92" width="56" height="26" fill="#EDEDEB" stroke="#B4B2A9" stroke-width="0.5"/>
  </g>
  <text x="440" y="49" font-size="11" fill="#444441">Req0 ｜ 有效 8</text>
  <text x="440" y="79" font-size="11" fill="#444441">Req1 ｜ 有效 4</text>
  <text x="440" y="109" font-size="11" fill="#444441">Req2 ｜ 有效 2</text>

  <text x="20" y="152" font-size="13" font-weight="500" fill="#412402">Compact Ragged Verify（有效 Token 连续排列）</text>
  <g>
    <rect x="20" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="76" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="132" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="188" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="244" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="300" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="356" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="412" y="164" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
    <rect x="468" y="164" width="56" height="26" fill="#EAF3DE" stroke="#639922" stroke-width="0.5"/><rect x="524" y="164" width="56" height="26" fill="#EAF3DE" stroke="#639922" stroke-width="0.5"/><rect x="580" y="164" width="56" height="26" fill="#EAF3DE" stroke="#639922" stroke-width="0.5"/><rect x="636" y="164" width="20" height="26" fill="#EAF3DE" stroke="#639922" stroke-width="0.5"/>
  </g>
  <g>
    <rect x="20" y="196" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><rect x="76" y="196" width="56" height="26" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
    <rect x="132" y="196" width="56" height="26" fill="#FAEEDA" stroke="#BA7517" stroke-width="0.5"/><rect x="188" y="196" width="56" height="26" fill="#FAEEDA" stroke="#BA7517" stroke-width="0.5"/>
  </g>
  <text x="20" y="238" font-size="11" fill="#444441">蓝色 = Req0(8) ｜ 绿色 = Req1(4) ｜ 橙色 = Req2(2) ｜ 总 14 个有效 Token，无 padding；代价是动态 shape 与 offset 元数据</text>
</svg>
</div>

## 8. 状态更新：这一轮结束后写回什么

假设本轮 Verify 输入 `[E, F, G, H, I, J, K, L, M]`，前三个候选 `F G H` 被接受、第四个 `I` 被拒绝、Target 修正为 `I'`，则本轮有效输出 `[F, G, H, I']`。

- **Target KV Cache**：Verify Forward 算出了全部输入位置的 KV，但只有 **Anchor + 被接受前缀**（`E F G H`）可以作为有效历史保留；
- **Draft Context KV Cache**：Verify 同时提取指定层的 Hidden States，`H_verify ∈ R^{8×5H_t}` 按接受结果只保留 `E F G H` 四行 → `H_accepted ∈ R^{4×5H_t}` → 过 Feature Fusion 得 `C_new ∈ R^{4×H_d}` → 每层生成新的 Context KV 并追加，按 Sliding Window 管理。

**一个必须记住的坑**：当前 Draft Block 里 MASK 位置产生的临时 KV **不能**当下一轮已确认历史 Token 的 Context KV。下一轮的 Context KV 只能来自"经过 Target 确认并完成计算的 Hidden States"。

下一轮：已完成 Target Forward 的是 `[A..H]`，Anchor 变成 `I'`，Draft 输入 `[I', MASK×7]`，循环。

## 9. 昆仑芯 P800 工程适配（GLM-5.2 Dspark / SGLang）

### 9.1 适配背景

| 项目 | 内容 |
|---|---|
| 硬件平台 | 昆仑芯 P800 |
| Target Model | GLM-5.2 |
| Draft Model | GLM-5.2 Dspark Speculator |
| 推理框架 | SGLang（原昆仑适配分支基于 v0.5.8） |
| 部署架构 | PD 分离 |
| Attention 架构 | Target MLA + DSA，Draft MHA + SWA |
| 适配目标 | 正确性、框架兼容性、推理性能 |

这一节是前八篇完全没覆盖的部分：**算法在国产卡上真正跑起来，卡的不是公式，是 KV 怎么放、缓存怎么搬、跨节点怎么传。**

### 9.2 实践一：Draft KV Cache 的 34 页环形复用

Draft 模型**全部层**都是滑动窗口注意力（SWA=2048），意味着历史 KV 只需要保留最近一个窗口。于是：

- 为每个请求分配**固定 34 页** KV（不是按最大上下文长度预分配）；
- 生成推进时，**循环覆盖已经滑出窗口的旧页**（ring buffer 语义）。

好处很直接：Draft KV 显存占用与请求长度**解耦**，变成常数；长上下文请求不会因为 Draft 而多占一份线性增长的 KV。代价是页寻址要维护 ring 指针、写入前要判断该页是否仍在窗口内。

### 9.3 实践二：DSpark Draft 的 SIDECAR HiCache

SIDECAR 是**在 Target 原有 HiCache 路径旁边附加的一条 draft 存储与搬运路径**：

- 有**自己的 buffer 和 controller**；
- **没有独立的 radix tree**（前缀匹配仍走 Target 那棵树）；
- **不拥有独立的 Host 槽位分配权**（Host 侧槽位由 Target 侧统一分配，draft 借用）。

换句话说，draft 的 L2/主机侧缓存是"挂靠"在 Target HiCache 上的旁路，而不是第二套完整的缓存系统。这样既能让 draft 的 Context KV 享受到分层缓存的命中收益，又不会引入第二棵前缀树带来的元数据与一致性问题。

### 9.4 实践三：PD 分离与多种并行策略兼容

三个具体卡点：

1. **PD 分离的 KV Transfer**：Target 是 MLA、Draft 是 MHA，KV 的**形状、head 数、页布局都不同**。不能拿一套搬运逻辑套两边——要分别处理 buffer 注册、源 rank 选择、head 分片和目的页寻址，才能完成正确的跨节点传输。
2. **Prefill CP 下的 Hidden States 组织**：CP（Context Parallel）按 token 维度切分计算，但 Draft 的 KV 注入需要**完整、有序**的 token 特征。各 rank 算完的 aux hidden states 必须按原始 token 顺序重排/聚合，才能喂给 Feature Fusion。
3. **多并行策略兼容**：TP/DP/EP 组合下，Draft 与 Target 的切分方式可能不一致（例如 draft head 的切片方式、KV 的 head 分片），需要逐项对齐。

## 10. 汇总：机制 → 优化目标 → 工程关注点

| 核心机制 | 优化目标 | 工程实现关注点 |
|---|---|---|
| Context KV Injection | 降低重复上下文计算 | Hidden States Capture、KV Projection |
| Parallel Draft Backbone | 降低 Draft Latency | Block Attention、MHA Backend |
| Sliding Window Attention | 限制历史 Attention 开销 | Window Mask、KV Cache 管理 |
| Markov Head | 提高 Acceptance Length | Logits Bias、Sampling |
| Confidence Scheduling | 降低无效验证成本 | 动态 Verify Length |
| Ragged Verify | 提高有效计算比例 | Compact Layout、Graph Capture |
| State Update | 保证投机解码正确性 | KV Slot、Position、Accept Length |

对应到三个性能项（ep4 给的三条主线）：**Block Parallel Draft 压 `T_draft`、Markov Head 抬 `E[τ]`、Confidence Scheduling 压 `T_verify`**；而昆仑适配的三条实践（环形页、SIDECAR、PD/CP 搬运）是让这三笔账在真实集群上不被显存、缓存和通信吃掉。

## 11. 一句话收尾

**`E[τ]=1+Σa_i` 是这套系统的"收入"，`T_draft+T_verify+T_overhead` 是"成本"；Confidence Scheduler 做的是一道边际收益题——k 从 5 加到 8，收入只涨 9.18%，所以任何让耗时涨过 9.18% 的验证都是净亏。** 而把这道题在国产卡上算平，靠的是 34 页环形 Draft KV、挂在 Target HiCache 旁的 SIDECAR，以及 MLA 与 MHA 混布时那份被单独对待的 KV 搬运。

> 本篇属于「推测解码手记」系列 Ep9。前情：[ep4 DSpark 深度解析](../ep4-dspark)、[ep7 MTP 与置信度头](../ep7-mtp-dspark)、[ep8 DFlash 2 与组合之问](../ep8-dflash2-and-combining)；调度侧落地另见 [fw10 DeepInfer 深度解析](../fw10-deepinfer)。回到系列首页见[推测解码手记](../)。
