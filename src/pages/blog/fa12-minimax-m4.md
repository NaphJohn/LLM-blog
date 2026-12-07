---
title: 前沿架构解码手记（十二）：MiniMax M4——2.74T 万亿 MoE 的 MSA2 + MFlashKV，把「减 HBM 依赖」做成架构与系统的协同设计
description: 顺着 fa3 / fa10 继续拆 MiniMax。M4 不是又一次参数堆叠，而是把模型架构（MSA2 四组件稀疏注意力）、KV Cache 系统（MFlashKV 下沉 SSD）、RL 训练（MOPD 多教师蒸馏）与异构芯片（昇腾 950DT）放在一起做 model–system co-design，核心目标是「降低对 HBM 容量的依赖」。官方口径：每 token KV Cache 降 4×、prefill 4.48×、decode 8×，950DT 上以 100 TPS 输出速度取得 GB300 上 Kimi K3.1 的 3× 吞吐（且只有其 50% HBM、13% 算力）。附 MSA2 / MFlashKV / MOPD 三张自绘 SVG，与 sys 系列 HiCache / Mooncake 的架构差异对照，及权重开源状态。
pubDate: 2026-12-04
series: 前沿架构解码手记
lang: zh
altLang: en
altHref: /en/blog/fa12-minimax-m4
layout: ../../layouts/BlogPost.astro
---

## 0. 为什么看 M4

fa3 拆过 M2.7 → M3 的「稀疏注意力跨越」，fa10 拆过 M3 → M3.1-Flash 的「全层稀疏化 + 不动结构」。2026-12-03，MiniMax 发布 M4 技术报告（78 页 PDF，GitHub 开源仓库 + 官方解读博客同步上线）：**2.74T 总参、每 token 激活 66B、1M 上下文**，原生多模态 MoE。

如果只看参数，M4 只是「从 428B 涨到 2.74T」的又一次 scale up。但这次升级真正的着力点不在参数，而在报告开篇就点破的一句话：

> To mitigate HBM capacity constraints across diverse hardware, we introduce MiniMax Sparse Attention 2 (MSA2) alongside MFlashKV, enabling runtime KV caches to be offloaded directly to SSDs without compromising latency.

翻译过来：**HBM 容量是「充分利用算力」的头号约束**（尤其在国产芯片 HBM 相对有限的前提下），所以 M4 的核心动作是把 KV Cache 直接搬到 SSD，同时不让延迟崩掉。这是把「模型架构」和「推理系统」绑在一起做协同设计，而不是先训模型、再想办法部署。

对一直在跟 SGLang HiCache / Mooncake / KV Cache 分层的人来说，这是一份「厂商亲自下场做 KV 下沉 SSD」的官方答案——所以它值得单独成篇。

## 1. 一句话概括

**M4 最大的技术价值不是 2.74T 参数，而是它把四件事放进同一个优化目标里：模型架构（MSA2）、KV Cache（MFlashKV）、强化学习（MOPD）、异构芯片（昇腾 / 平头哥）。** 四条线共同指向一个目的——**降低对 HBM 容量的依赖，让超大规模 MoE 在非 NVIDIA 芯片上也能充分利用算力。**

<div class="fig">
<svg viewBox="0 0 680 320" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MiniMax M4 四项创新围绕降低 HBM 依赖这一共同目标">
  <defs>
    <marker id="m4a" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">M4 的四条技术线，围着一个圆心：降低对 HBM 容量的依赖</text>

  <rect x="250" y="120" width="180" height="76" rx="12" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.4"/>
  <text x="340" y="148" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#633806">减 HBM 依赖</text>
  <text x="340" y="168" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#854F0B">充分利用非 NVIDIA 算力</text>

  <rect x="40" y="40" width="220" height="56" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="150" y="60" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">模型架构 · MSA2</text>
  <text x="150" y="80" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">稀疏注意力 · 每 token KV 降 4×</text>
  <line x1="150" y1="96" x2="280" y2="122" stroke="#185FA5" stroke-width="1.4" marker-end="url(#m4a)"/>

  <rect x="420" y="40" width="220" height="56" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="530" y="60" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">KV 系统 · MFlashKV</text>
  <text x="530" y="80" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">KV 下沉 SSD · lookahead 异步加载</text>
  <line x1="530" y1="96" x2="400" y2="122" stroke="#185FA5" stroke-width="1.4" marker-end="url(#m4a)"/>

  <rect x="40" y="224" width="220" height="56" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="150" y="244" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">训练体系 · MOPD</text>
  <text x="150" y="264" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">28 领域专家 · 多教师蒸馏合并</text>
  <line x1="150" y1="224" x2="280" y2="196" stroke="#0F6E56" stroke-width="1.4" marker-end="url(#m4a)"/>

  <rect x="420" y="224" width="220" height="56" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="530" y="244" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">异构芯片 · 昇腾 950DT</text>
  <text x="530" y="264" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">100 TPS 下 3× GB300 上 Kimi K3.1</text>
  <line x1="530" y1="224" x2="400" y2="196" stroke="#0F6E56" stroke-width="1.4" marker-end="url(#m4a)"/>
</svg>
<p class="cap">图 1：M4 的四条技术线——MSA2（模型）、MFlashKV（KV 系统）、MOPD（训练）、昇腾 950DT（芯片）——共同指向一个圆心：降低对 HBM 容量的依赖，把算力利用推到非 NVIDIA 芯片的功耗墙。</p>
</div>

下面这张表，是五块优化的「原理速览」——先记住每块的「一句话原理」和「省的是什么」，后面第 3–6 节再逐块拆机制。

| 优化 | 一句话原理 | 省的是什么 |
|---|---|---|
| **MSA2 稀疏注意力** | 把「每个 token 看全部历史」改成「只看索引选中的关键块」，存的、算的、索引一起减 | KV 存量 + 注意力计算 |
| **MFlashKV 分层 KV** | 热 KV 留 HBM、冷 KV 下 SSD，靠 lookahead 预测让慢的读取不拖后腿 | HBM 里的 KV 占用 |
| **MOPD 多教师蒸馏** | 28 个领域专家分而治之训好，再蒸馏合并成一个 | RL 训练算力 + 稳定性 |
| **CISPO 裁 IS 权重** | 裁「权重」不裁「token」，保住关键转折词的梯度（完整机制见 <a href="/LLM-blog/blog/rl2-cispo">rl2</a>） | 训练效率（约 2×） |
| **异构芯片适配** | 模型侧省 HBM，补偿芯片侧 HBM / 算力不足 | 降低对 NVIDIA 的依赖 |

这五块的共同落点，就是开篇那句「model–system co-design」：**把 HBM 和算力这两样稀缺资源，从模型架构、KV 系统、训练算法、芯片适配四个方向同时做减法**，最终换来「超大规模 MoE 也能在非 NVIDIA 芯片上充分利用算力」。

## 2. 规格：涨的是参数，但激活参数也涨了 2.8 倍

先把基础数据摆出来，官方口径：

| 参数 | MiniMax-M4 |
|---|---|
| 总参数量 | **2.74T** |
| 每 Token 激活参数 | **66B** |
| 上下文长度 | **1M** |
| 模型架构 | 原生多模态 MoE |
| Attention 层 | **68 层，全 MSA2** |
| 注意力机制 | MSA2（MiniMax Sparse Attention 2） |
| KV Cache 系统 | MFlashKV |
| RL 专家领域 | 28 个 |
| RL 算力投入 | 预训练算力的约 20% |

与 M3.1-Flash 对比：

| 指标 | M3.1-Flash | M4 |
|---|---|---|
| 总参数 | 428B | 2.74T |
| 激活参数 | 23B | 66B |
| 上下文 | 1M | 1M |

**一个容易漏掉的点：M4 不只是把 MoE 专家数量扩了，激活参数也从 23B 涨到 66B（约 2.8 倍）。** 也就是说「每个 token 实际要算的量」也变大了，不能简单理解为「更大、更稀疏」。激活参数跟着涨，意味着 MSA2 / MFlashKV 省下来的 KV 开销，要用来喂给一个更「厚」的 per-token 计算。

官方 API 定价也一并记下：$0.80 / M input、$3.10 / M output、$0.05 / M cached input——缓存命中极便宜，这跟 MFlashKV 的「热点 KV 常驻」设计是同一个思路的商业化映射。

## 3. 核心创新一：MSA2 稀疏注意力，四个组件

M4 的 68 个 Attention 层**全部**采用 MSA2。这是继 M3 的 MSA（Indexer 选块 + block-sparse GQA）之后的第二代，官方把它拆成四个技术设计：

1. **KV-sharing Multi-Query Attention**：多个 Query Head 共享 KV，从源头降低 KV Cache 存储量；
2. **Fine-grained Block-Sparse Attention**：以更细粒度的 Block 为单位做稀疏注意力计算；
3. **Compressed Multi-Head Indexing**：压缩多头索引信息，降低索引的存储与计算开销；
4. **Two-layer Lookahead Index Prediction**：提前预测后续两层所需的 KV Block。

<div class="fig">
<svg viewBox="0 0 680 340" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MSA2 四个技术组件的数据流串联">
  <defs>
    <marker id="m4b" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">MSA2 四组件：从「省 KV」到「提前取 KV」的完整闭环</text>

  <rect x="40" y="60" width="130" height="92" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="105" y="82" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">① KV-sharing MQA</text>
  <text x="105" y="104" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">多 Q Head 共享 KV</text>
  <text x="105" y="122" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">源头压缩 KV 量</text>
  <line x1="174" y1="106" x2="198" y2="106" stroke="#185FA5" stroke-width="1.5" marker-end="url(#m4b)"/>

  <rect x="202" y="60" width="130" height="92" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="267" y="82" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">② Block-Sparse</text>
  <text x="267" y="104" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">细粒度块稀疏</text>
  <text x="267" y="122" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">只算选中的块</text>
  <line x1="336" y1="106" x2="360" y2="106" stroke="#185FA5" stroke-width="1.5" marker-end="url(#m4b)"/>

  <rect x="364" y="60" width="130" height="92" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="429" y="82" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">③ 压缩索引</text>
  <text x="429" y="104" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">压缩多头索引</text>
  <text x="429" y="122" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">降索引存储开销</text>
  <line x1="498" y1="106" x2="522" y2="106" stroke="#185FA5" stroke-width="1.5" marker-end="url(#m4b)"/>

  <rect x="526" y="60" width="114" height="92" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.2"/>
  <text x="583" y="82" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#0C447C">④ Lookahead</text>
  <text x="583" y="104" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">预测后两层</text>
  <text x="583" y="122" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0C447C">所需 KV 块</text>

  <line x1="340" y1="156" x2="340" y2="190" stroke="#888780" stroke-width="1.5" marker-end="url(#m4b)"/>

  <rect x="40" y="196" width="600" height="56" rx="12" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="340" y="216" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#444441">官方性能：每 token KV Cache ↓4× · Prefill ↑4.48× · Decode ↑8×</text>
  <text x="340" y="238" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#5F5E5A">均为「相比上一代稀疏注意力」的对比口径，不代表所有硬件与 batch size</text>
</svg>
<p class="cap">图 2：MSA2 的四组件形成一条闭环——① 从源头省 KV（KV-sharing MQA），② 只算重要块（block-sparse），③ 压索引开销，④ 提前预测并加载后两层需要的块。前三个压「存」，第四个压「取」。</p>
</div>

### 这四件事里，前三个是「省 KV」，第四个是「隐藏 KV 的取」

- **KV-sharing MQA** 是 ① 的基底：KV 头的数量本身就是 KV Cache 的乘数，把它压下去，后面的稀疏和索引才有意义；
- **Block-Sparse + 压缩索引** 决定「注意力只算哪些位置」以及「这份『该算哪些』的元信息本身要花多少显存」；
- **Lookahead** 是关键转折——它不省 KV，而是**把「取 KV」这件事藏进上一层的计算时间里**。这正是 M4 能放心把 KV 塞进 SSD 的前提：既然能提前两层预测下一层要读哪块，SSD 的读写延迟就能被计算覆盖掉。

官方给的性能口径要读准：**每 token KV Cache 需求降 4×、Prefill 吞吐 4.48×、Decode 吞吐 8×**，全部是「相比上一代稀疏注意力（M3 的 MSA）」的结果，**不是对所有硬件、所有 batch size 都成立**。这几个数字的意义在于方向——MSA2 的 KV 开销确实被大幅压低——而不是一个可以到处套用的加速比。

### MSA2 vs MSA：四处改动逐项对照

上面四个组件是「做了什么」，但真正值得记住的是「**改了哪些参数**」——因为 MSA2 相对 MSA 的收益全部可以从四个具体数字反推出来：

| 维度 | MSA（M3 时代） | MSA2（M4） | 倍数 |
|---|---|---|---|
| **KV 结构** | 常规多头 KV，每个头各自缓存 | 128 个 Query Head 共享 1 个 KV Head，单头 **256 维** | 每 token KV 占用 **↓4×** |
| **位置编码** | 全维施加 RoPE | 只对**前 64 维**施加 RoPE，Value 取**后 192 维非旋转子空间** | KV 占用不增加 |
| **块粒度** | 128 token 一块，选 16 块 | **16 token 一块**，选 **128 块** | 粒度细 **8×**，预算恒为 2048 token |
| **索引压缩** | 索引头较多，索引键不压缩 | **16 个 Index Query Head + 1 个 Index Key Head**，连续 4 个索引键压成 1 个代表向量 | 索引算量 / 缓存 **↓4×** |
| **索引时序** | 当层现算 | 第 n 层的索引在**第 n−2 层**注意力之后、MoE 之前提前算 | 隐藏延迟 |

**第 1 项里藏着一个关键的路线分歧：Value 为什么不带 RoPE。**

MSA2 的缓存里，每个 token 每层只存**一个 256 维向量** $c_i$，它同时充当 key 和 value——这是共享 KV 带来的节省。但由此产生一个问题：如果 value 直接复用完整的旋转 key，注意力输出就会带上绝对位置信息。

DeepSeek-V4 的解法是对输出再做一次**反向旋转**（VO-RoPE）把它抵消掉。MiniMax 指出这条路在低精度下不成立：反向旋转只在精确算术下严格抵消，而中间表示以 BF16 / FP8 存储时，旋转对内部的离群通道会产生**不可逆的舍入误差**（误差先被舍入、再被抵消，信息已经丢了）。

于是 MSA2 换了做法，把 $c_i$ 切成旋转段和非旋转段：

```text
c_i = [c_i^R ; c_i^N]          # 拆成两段
k_i = [R_i · c_i^R ; c_i^N]    # key：前 64 维旋转，后 192 维原样
v_i = c_i^N                    # value：只取后 192 维（非旋转）
```

其中 $d=256$、$d_R=64$。**key 仍然是完整的 256 维**，表达力不降、KV 占用也不增；代价是 value 放弃那 64 维，换来的是彻底绕开反向旋转的数值坑。这是一个典型的「用一点表达力换数值稳定性」的取舍。

**第 2 项的真正驱动力不是精度，是 SSD 页大小。** 块从 128 token 缩到 16 token，表面理由是「块越细挑得越准」，但真正的约束来自下一节的 MFlashKV：

```text
16 token × 256 维 × 8 bit = 4096 Byte = 4 KiB
                                        ↑
                                  正好一个 SSD 物理页
```

这一项是「模型架构为了存储介质的物理规格而改」，不是纯算法优化——后面第 4 节会展开。

**第 4 项也不只是为了省算力。** 提前两层算索引，制造出一个横跨「两个 MoE 块 + 一个注意力块」的时间窗口——这个窗口是 MFlashKV 异步读盘的**唯一容身之处**。没有 lookahead，SSD 的读延迟就会直接暴露在 decode 的关键路径上。

官方在微基准上给出的四个数字（仅看稀疏注意力核心算子本身）：

| 场景 | MSA2 相对 MSA 吞吐 |
|---|---|
| BF16 前向 | **3.98×** |
| BF16 反向 | **1.54×** |
| FP8 Prefill | **4.48×** |
| FP8 Decode | **8×** |

反向只涨 1.54× 是合理的——省的主要是 KV 读取与前向稀疏计算，反向的梯度路径并不等比受益。这也说明 MSA2 的收益结构**明显偏向推理侧**（Decode 8× 最高），与 M4「推理效率服务 RL rollout」的整体设计意图一致。

## 4. 核心创新二：MFlashKV，KV Cache 下沉 SSD

传统推理里，KV Cache 全放在 HBM / GPU 显存里，长上下文会直接撞 HBM 容量墙。MFlashKV 把运行时 KV Cache 分层：

- **HBM**：只保留热点 KV Block + 索引；
- **SSD**：存放绝大部分历史 KV Cache（冷数据）；
- **Lookahead**：提前预测下一层要读的块，在当前层计算期间异步读入。

<div class="fig">
<svg viewBox="0 0 680 340" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="传统 KV Cache 与 MFlashKV 分层 KV Cache 的对比">
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">传统 KV Cache vs MFlashKV 分层 KV Cache</text>

  <rect x="30" y="48" width="300" height="260" rx="12" fill="#FBEAF0" stroke="#993556" stroke-width="1.2"/>
  <text x="180" y="70" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#72243E">传统：全量 KV 塞 HBM</text>
  <rect x="50" y="86" width="260" height="150" rx="10" fill="#F5CDDC" stroke="#993556" stroke-width="1.2"/>
  <text x="180" y="118" text-anchor="middle" dominant-baseline="central" font-size="12" font-weight="700" fill="#72243E">HBM / 显存</text>
  <text x="180" y="142" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">全部 KV Cache</text>
  <text x="180" y="162" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">长上下文容易占满</text>
  <text x="180" y="182" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">容量 = 硬上限</text>
  <rect x="50" y="250" width="260" height="44" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="180" y="272" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#444441">计算单元直接读 KV</text>

  <rect x="350" y="48" width="300" height="260" rx="12" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="500" y="70" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">MFlashKV：HBM + SSD 分层</text>
  <rect x="370" y="86" width="260" height="90" rx="10" fill="#9FE1CB" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="500" y="108" text-anchor="middle" dominant-baseline="central" font-size="12" font-weight="700" fill="#085041">HBM</text>
  <text x="500" y="128" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#085041">热点 KV 块 + 索引</text>
  <text x="500" y="148" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#085041">lookahead 预测 + 异步加载</text>
  <rect x="370" y="190" width="260" height="90" rx="10" fill="#C7B8F0" stroke="#534AB7" stroke-width="1.2"/>
  <text x="500" y="212" text-anchor="middle" dominant-baseline="central" font-size="12" font-weight="700" fill="#3C3489">SSD</text>
  <text x="500" y="232" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">绝大部分 KV Cache（冷数据）</text>
  <text x="500" y="252" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">需要时提前读入</text>
  <line x1="500" y1="176" x2="500" y2="190" stroke="#0F6E56" stroke-width="1.5" stroke-dasharray="4 3"/>
</svg>
<p class="cap">图 3：传统做法把 KV 全塞 HBM（容量是硬上限）；MFlashKV 把绝大部分 KV 下沉 SSD，HBM 只留热点块 + 索引，靠 lookahead 在上一层计算期间把下一层要读的块提前取回来，隐藏 SSD 延迟。</p>
</div>

### 为什么重要？它和 HiCache / Mooncake 不是一回事
MFlashKV 会让人立刻想到站内 sys 系列讲过的三个东西，但它们的「着力点」不同：

| 技术 | 核心思路 | 与 MFlashKV 的关系 |
|---|---|---|
| SGLang HiCache（sys10 / sys11） | KV Cache 分层管理与迁移（HBM ↔ Host） | 同属「分层 KV」，但介质与触发机制不同 |
| LMCache / Mooncake（sys12） | KV Cache 外部存储、复用与分布式传输 | 面向「跨请求复用」，MFlashKV 面向「单请求长上下文」 |
| MFlashKV | 面向 MSA2 的 SSD KV 存储 + 预测 + 异步加载 | 与稀疏访问模式深度协同 |

关键结论：**MFlashKV 不等于「把 HiCache 的存储介质换成 SSD」。** 它的核心不是「能存多少」，而是「能预测未来要读哪块，并把加载延迟藏进计算里」。这一能力是 MSA2 的 Lookahead 索引预测给的——稀疏注意力的「索引」恰好就是「下一层该读哪些 KV」的现成预测信号。所以 MFlashKV 和 MSA2 是**配对设计**，单独拆出来当普通外置 KV 后端，会丢掉这套预测-预取协同。

### 两个让它「不额外引入开销」的工程细节

**① 读放大是怎么被消掉的：把块大小对齐 SSD 物理页。**

前面提到 MSA2 把块从 128 token 切到 16 token。真正的理由在这里：

```text
1 块 = 16 token × 256 维 × 8 bit = 4096 Byte = 4 KiB
                                    ↑
                            正好一个 SSD 物理页
```

如果沿用 MSA 的 128 token 大块，一块是 32 KiB，跨 8 个物理页；从 SSD 读一块会把 8 个页全搬进内存，其中大量 token 这一段根本用不上——这就是**读放大**。16 token 的块一次读恰好一页，一个字节都不多读。

这也解释了为什么 MSA2 要把选块数从 16 增到 128：块细了 8 倍，要覆盖同样的信息量就得多选几块，但**单次注意力预算仍是 2048 token（128 × 16），计算量没变**。这是一笔「用索引开销换存储友好」的交换，而索引侧的 4 倍压缩（第 3 节第 4 项）正好把这个成本又压了回去。

**② 异步 I/O 不经过 CPU：双内核设计。**

传统 offload 的流程是「GPU 缺页 → 通知 CPU → CPU 发 I/O → CPU 轮询等待 → GPU 继续」，全程占 CPU 且反复轮询。MFlashKV 把它拆成两个由 GPU 驱动的内核：

| 内核 | 职责 |
|---|---|
| **提交内核**（submit） | 确认缺页块编号后，直接发出 4 KiB 对齐的读请求即退出，不做等待 |
| **完成内核**（complete） | 在目标层启动前，检查数据是否已就绪 |
| **Lookahead** | 提供两层的计算时间作为窗口，供上述两个内核一进一出 |

CPU 全程不逐笔介入、不常驻轮询。磁盘时延被前层矩阵运算（两个 MoE 块 + 一个注意力块）盖住，所以官方才敢说「大幅减少 HBM 占用，同时没有引入额外开销」。

**③ 一个必须划清的边界：下沉的是 KV，不是权重。**

MFlashKV offload 的对象是**运行时 KV Cache**，不是模型权重。2.74T 的参数依然要靠专家并行 / 张量并行分片放在显存里。它解决的是「百万上下文时 KV 太长」，不是「模型太大放不下」——这两件事经常被混为一谈。

顺带记一个隐含代价：8-bit 缓存意味着读回来要反量化，这是算子内部的额外工作量。但相对于省下的 HBM 容量、以及由此换来的**并发请求数**，这笔账是划算的——尤其在 HBM 容量只有 GB300 一半的国产芯片上，容量本身就是最紧的约束。


## 5. 核心创新三：MOPD，Scale-out → Scale-in 的 RL 训练

M4 的强化学习走一条「先铺开、再收拢」的路：

- **Scale-out（横向扩展）**：跨多个集群并行训练，与领域专家合作，训出 **28 个不同领域的专业模型**，各自用 RL 强化；
- **Scale-in（能力整合）**：用 **MOPD（Multi-Teacher On-Policy Distillation，多教师在线策略蒸馏）** 把 28 个专业模型的能力合并进一个统一的 M4。

<div class="fig">
<svg viewBox="0 0 680 260" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MOPD 从 Scale-out 到 Scale-in 的训练策略">
  <defs>
    <marker id="m4c" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">MOPD：Scale-out 训 28 个专家，Scale-in 蒸馏成一个</text>

  <rect x="40" y="52" width="600" height="66" rx="12" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.2"/>
  <text x="340" y="74" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#3C3489">阶段一 · Scale-out：跨集群并行，训出 28 个领域专业模型</text>
  <text x="340" y="96" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">与领域专家合作 · 分别用 RL 强化 · CISPO 算法保证稳定</text>

  <line x1="340" y1="118" x2="340" y2="144" stroke="#888780" stroke-width="1.5" marker-end="url(#m4c)"/>

  <rect x="40" y="150" width="600" height="66" rx="12" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="340" y="172" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">阶段二 · Scale-in：MOPD 多教师在线策略蒸馏</text>
  <text x="340" y="194" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">把 28 个专业模型的能力合并进统一的 M4</text>
</svg>
<p class="cap">图 4：MOPD 的两阶段——Scale-out 在多个集群并行训 28 个领域专家（CISPO 保证稳定性），Scale-in 用多教师在线策略蒸馏把能力合并成一个统一模型。</p>
</div>

官方披露的几组数字：

| 项目 | 数据 |
|---|---|
| RL 算力投入 | 预训练算力的 **20%** |
| 专业模型领域 | **28 个** |
| Posttrain Bench v1.2 | **38.2** |
| RSI 研发算力占比 | 约 **15%**（且持续上升） |
| 未来 RL 算力占比 | 计划提到 **50%** |

两个值得单独拎出来的点：

1. **RL 算力占比 20%，且计划翻到 50%。** 这印证了 fa4 / rl1 反复出现的一个判断：后训练（RL + 蒸馏）正在取代预训练成为「智能」的主要来源。M4 报告里那句「RL 和评估占了总研发算力的 30–40%」更直接——**推理效率和训练效率同样重要，因为 RL 阶段模型要一边跑推理一边被训练。** 这解释了为什么 M4 要花这么大力气做 MSA2 / MFlashKV 的推理优化：不只是为了服务用户，更是为了喂饱自家 RL 的 rollout。
2. **MOPD 是「多教师」蒸馏。** 这与 sys4 讲的单教师知识蒸馏一脉相承，但 M4 的 28 个领域专家本身就是多个「教师」，最后用 on-policy 的方式统一蒸馏——这也是它和普通「SFT 后合并」的本质区别。

### RSI：模型参与了自己的研发

上表里「RSI 研发算力占比 约 15%」这一格最容易被当成一个装饰性数字带过，但它其实是整份报告里信号最强的一条。

**RSI = Recursive Self-Improvement（递归自我改进）。** 字面意思是「模型改进下一代模型」，M4 报告里给出的具体形态是：**M4 的早期版本实际参与了自身的研发流程**，承担的工作包括——

| 环节 | 模型具体做了什么 |
|---|---|
| **RL 数据构造** | 参与生成/筛选 RL 训练用的题目与轨迹，扩充 rollout 的覆盖面 |
| **RFT（拒绝采样微调）** | 产出候选解并参与筛选，为 SFT 阶段供数据 |
| **Infra 优化** | 参与训练/推理基础设施的调优，包括算子与并行策略层面的问题定位 |
| **训练监控** | 参与训练过程的异常检测与诊断，替人盯 loss 曲线 |

这四项加起来，约占 **总研发算力的 15%，且仍在上升**。

为什么这个数字比「RL 占 20%」更值得记：

1. **它改变的是「研发的边际成本结构」。** 传统上提升一代模型靠加人、加卡、加数据；RSI 意味着拉长研发链路上有一段的成本由模型自己承担。15% 不是「模型帮忙打了点杂」，而是研发算力里已经有一个可观的份额在闭环内部流转。
2. **它解释了 28 个专家的分工为什么落在这些领域。** 上文的 28 个专家里，coding 9 个、terminal/agent 6 个、computer use 4 个——这三个方向正好是「能替研发干活」的方向。专家池的领域分布本身就是 RSI 的基础设施：模型要在 coding / agent / computer use 上足够强，才谈得上参与 infra 优化和训练监控。
3. **它是「后训练主导」趋势的极端形态。** 前面说 RL 从 20% 走向 50%，说的是**算力配比**的迁移；RSI 说的是**研发主体**的迁移——从「人用算力训模型」走向「模型用算力改进模型」。前者是量的变化，后者是结构的变化。
4. **必须划清的边界：RSI ≠ 全自动研发。** 15% 是「参与」，不是「主导」。数据筛选、方案决策、最终验收仍然由人把关；模型做的是研发流程里那些可验证、可批量、反馈信号明确的环节。把它读成「M4 自己训出了 M4」是过度解读。

对照 rl1 里讲过的分布式 RL 与 rl2 的 CISPO：RSI 是**训练目标层**的进展（谁在生产训练信号），CISPO 是**优化器层**的进展（信号怎么稳定地变成梯度）。两者叠加，才是 M4 后训练阶段的完整图景。

## 6. 异构芯片：昇腾 950DT 的官方数据

这是 M4 对「非 NVIDIA 芯片」最有信号价值的部分。官方明确提出**不应只针对 NVIDIA GPU 优化模型**，而要通过 model–system co-design 让模型在不同芯片平台上充分利用算力。

官方给出的昇腾 950DT 数据（务必读准口径）：

> At an output speed of 100 TPS, M4 deployed on Huawei's 950DT delivers **3× the throughput of Kimi K3.1 deployed on NVIDIA's most advanced GB300**, even though the 950DT has only **50% of the GB300's HBM capacity and 13% of its compute**.

拆开这句话：

- 对比条件是「**100 TPS 输出速度**」这一固定服务质量下；
- 参照物是「GB300 上的 Kimi K3.1」（Kimi 数据引自 SemiAnalysis）；
- 结果：950DT 上的 M4 吞吐是它的 **3 倍**；
- 前提：950DT 只有 GB300 **50% 的 HBM、13% 的算力**。

<strong>这个对比不能直接外推成「昇腾比 NVIDIA 强」。</strong> 它真正想说的是：**当模型架构本身把 HBM 依赖压下去之后，一块 HBM 小、算力也小的国产芯片，也能在长上下文服务上跑出可观的吞吐。** 换句话说，M4 是在用「模型侧的省」去补偿「芯片侧的缺」。这对国内算力生态——尤其对你在跟的昆仑芯 P800/P900——是一个可复用的方法学信号，而不是一份「昇腾赢了」的榜单。

## 7. 对昆仑芯 P800 / P900 的适配价值

结合站内 sys11（HiCache L2 昆仑芯调优）、sys12（Mooncake）、sys6（HiSparse）这条线，M4 带来的可借鉴点按优先级排：

| M4 技术 | 昆仑芯适配研究方向 | 优先级 |
|---|---|---|
| MFlashKV | SSD + HBM 分层 KV，lookahead 预取 | **最高** |
| MSA2 Block-Sparse | 稀疏 Attention 算子实现 | 高 |
| KV-sharing MQA | KV Head 共享与显存优化 | 高 |
| Compressed Indexing | 索引压缩与索引计算 | 高 |
| Lookahead Prediction | 下一层 KV 预取 | 高 |
| MOPD | 多教师蒸馏与 RL 训练 | 中 |
| CISPO | RL 训练算法 | 中 |

三个最值得做的技术验证：

**第一，MSA2 能否移植到 SGLang-Kunlun？** 要啃的是 Block-Sparse Attention 算子、KV-sharing MQA 的数据布局、索引压缩/预测的计算开销，以及 P800 上稀疏注意力的访存效率。这块是纯算子工程，和 op 系列（尤其 op3 EagleQBSA 的「量化 × 稀疏联合」思路）能直接对话。

**第二，MFlashKV 能否结合现有 HiCache？** 重点在 KV Block 的 SSD 存储格式、SSD → Host → P800 的传输路径、lookahead 预取机制、KV 块的调度/淘汰/命中率、以及预取带宽与 Attention 计算的重叠。**但不要把它当作 HiCache 的一个普通存储后端**——MSA2 的稀疏访问、索引预测和 KV 块调度必须协同设计，硬塞进去会丢掉 lookahead 的隐藏延迟收益。

**第三，M4 的 2.74T / 66B 激活对 P800 是否友好？** 总参数大不代表好跑：专家分布、跨卡通信（MoE All-to-All）、KV Cache 容量与带宽、Prefill/Decode 分离、INT8/FP8 量化适配，每一项都会影响实际性能。这条线和 sys13（MoE 专家并行通信）的 Dispatcher / DeepEP / EPLB 直接相关。

## 8. 权重状态与数据存疑处

截至 2026-12-04，**权重尚未开源**。官方口径是「We will release the weights soon」/「完成内部与第三方安全评估后，希望在未来几周内完成」。所以现在能拿到的是技术报告 PDF，还不能直接开始本地权重部署与算子适配。

写作时核对口径，有几处需要标注：

| 疑点 | 现象 | 我的判断 |
|---|---|---|
| 「1589 tokens/s/芯片」 | 网传数字，官方 blog 未出现 | 以技术报告 PDF 为准，本文不采信 blog 未确认的数字 |
| 950DT 的 3× | 官方 blog 明确给出 | 但条件严格（100 TPS、GB300 上 Kimi K3.1、Kimi 数据引自 SemiAnalysis），不可外推为芯片通用性能 |
| MSA2 的 4× / 4.48× / 8× | 官方报告对比口径 | 均「相比上一代稀疏注意力」，不代表所有硬件与 batch |
| 66B 激活 vs 2.74T 总参 | 官方口径 | 激活参数较 M3.1-Flash 涨约 2.8×，「更稀疏」不成立 |
| 网络安全能力 | 官方主动说明 | 通用版已「弱化」部分网安能力，另出 Cyber edition 给合规机构——安全评估是权重延迟的原因之一 |

## 9. 与系列文章的衔接

- **fa3 / fa10（MiniMax M2.7 → M3 → M3.1-Flash）**：M4 是这条 MiniMax 稀疏注意力线的第三篇——MSA（Indexer 选块）→ MSA2（四组件 + lookahead）→ 配套 MFlashKV 把 KV 下沉 SSD。
- **sys3（MSA / CSA / HCA）**：MSA2 仍是「不压缩 KV、只选重要位置 + 省 KV 头」这一支的最新形态，可与 DeepSeek 的 CSA 压缩路线、HCA 分层路线对照阅读。
- **sys6 / sys10 / sys11 / sys12（HiSparse / HiCache / Mooncake）**：MFlashKV 是「厂商亲自把 KV 下沉 SSD」的官方答案，与这三篇的分层 KV / 外置 KV 是同一主题的工业实现。
- **sys13（MoE 专家并行通信）**：M4 的 2.74T MoE 在国产芯片上的 TP/EP 切分、All-to-All 通信，直接套用这篇的 Dispatcher / DeepEP / EPLB 框架。
- **fa4 / rl1 / rl2（DeepSeek V4 / 分布式 RL / CISPO）**：MOPD 的 28 领域专家 + 多教师在线蒸馏，以及「RL 算力 20% 并计划提到 50%」，是训练侧「后训练主导」趋势的最新实证；M4 延续的 CISPO（裁 IS 权重、保关键 token 梯度）已单独成篇，见 rl2。
- **op1 / op3（MLA 算子 / EagleQBSA）**：MSA2 的 KV-sharing MQA 与索引压缩，是继 MLA 之后的又一套「省 KV + 省索引」算子设计，适合下一步做算子级拆解。

> 下一篇若权重开源，可继续做 fa13：把 MSA2 的完整 Attention 计算流程、Block 索引预测与 MFlashKV 数据流拆成算子级伪代码（对照 op1 的 MLA 写法）。
