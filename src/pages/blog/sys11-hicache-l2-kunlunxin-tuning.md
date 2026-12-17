---
title: 推理系统基础设施手记（十一）：SGLang HiCache L2 在昆仑芯 P800/P900 上的适配与调优实战
description: 把 SGLang HiCache 的 L2（Host DRAM 前缀缓存）真正跑快：从分层架构与净收益公式出发，落到昆仑芯 P800/P900 上的布局选择（page_first_direct → layer_first）、DMA 段数、异步搬运、NUMA 亲和、透明大页、PCIe IDO 保序、写入策略语义修复与 Ghost List、TP 组共享 Host KV，并补入通信算子劣化、跨 Rank 到达偏差、连续请求退化三块深度 Trace 归因，最后给出端到端 TTFT 从 28.83s 降到 18.45s（叠加 cache-aware + dp-aware 路由降到 14.47s）的实测收益；文末附四项优化的归属说明与上游 SGLang main 状态对照（截至 2026-12-17）。
pubDate: 2026-09-15
series: 推理系统基础设施手记
lang: zh
altLang: en
altHref: /en/blog/sys11-hicache-l2-kunlunxin-tuning
layout: ../../layouts/BlogPost.astro
---

## 0. 一句话主线

> **分层缓存收益能否成立，不但取决于命中率能做多高，也取决于跨层传输代价能压多低。**

HiCache 把前缀 KV 从显存（L1）扩展到 Host DRAM（L2）、再到外部存储（L3），本质是用一层更慢但大得多的存储换前缀复用率。但昆仑芯上这套机制默认是「负收益」——只要跨层搬运的额外开销盖过命中省下的计算，整体就变慢。本文沿着 sys1 的 NUMA × PCIe × NIC 拓扑，把 L2 在 P800/P900 上从「能跑」调到「跑得快」的全过程拆开。

<div class="fig">
<svg viewBox="0 0 680 440" width="100%" font-size="13" font-weight="400" role="img" aria-label="sys11 核心知识点总览">
<title>HiCache L2 调优：核心知识点总览</title>
<text x="340" y="28" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#1a1a1a">HiCache L2 调优：核心知识点总览</text>
<text x="340" y="50" text-anchor="middle" dominant-baseline="central" fill="#374151">一条主线 · 三层存储 · 四步调优 · 三项深度归因</text>
<rect x="40" y="68" width="600" height="54" rx="10" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="0.5"/>
<text x="340" y="88" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#2C2C2A">净收益 = 命中率提升省下的计算 − 跨层搬运额外开销</text>
<text x="340" y="108" text-anchor="middle" dominant-baseline="central" fill="#444441">所有优化都落在两项上：抬命中率，或压搬运代价；默认配置在昆仑芯上是负收益</text>
<text x="40" y="140" text-anchor="start" dominant-baseline="central" font-weight="500" fill="#2C2C2A">分层底座</text>
<rect x="40" y="152" width="180" height="52" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/>
<text x="130" y="170" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#26215C">L1 · XPU HBM</text>
<text x="130" y="190" text-anchor="middle" dominant-baseline="central" fill="#3C3489">10 GB 级 · 直接命中</text>
<rect x="250" y="152" width="180" height="52" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/>
<text x="340" y="170" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#04342C">L2 · Host DRAM</text>
<text x="340" y="190" text-anchor="middle" dominant-baseline="central" fill="#085041">100 GB–TB · PCIe D2H/H2D</text>
<rect x="460" y="152" width="180" height="52" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
<text x="550" y="168" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#042C53">L3 · 外部存储</text>
<text x="550" y="188" text-anchor="middle" dominant-baseline="central" fill="#0C447C">TB–PB · 经 L2 中转</text>
<text x="340" y="220" text-anchor="middle" dominant-baseline="central" fill="#444441">Radix 树只管索引，KV 数据按层存放；淘汰下沉、命中加载</text>
<text x="40" y="244" text-anchor="start" dominant-baseline="central" font-weight="500" fill="#2C2C2A">L2 调优四步</text>
<rect x="40" y="250" width="150" height="102" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/>
<text x="115" y="268" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#26215C">① 主路线 2.1–2.3</text>
<text x="115" y="290" text-anchor="middle" dominant-baseline="central" fill="#3C3489">layer_first 布局</text>
<text x="115" y="310" text-anchor="middle" dominant-baseline="central" fill="#3C3489">DMA 段数 39936→78</text>
<text x="115" y="330" text-anchor="middle" dominant-baseline="central" fill="#3C3489">双向异步搬运</text>
<rect x="200" y="250" width="150" height="102" rx="10" fill="#FBEAF0" stroke="#993556" stroke-width="0.5"/>
<text x="275" y="268" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#72243E">② 深度归因 2.4</text>
<text x="275" y="290" text-anchor="middle" dominant-baseline="central" fill="#993556">通信算子 +260ms</text>
<text x="275" y="310" text-anchor="middle" dominant-baseline="central" fill="#993556">跨 Rank 110→1082ms</text>
<text x="275" y="330" text-anchor="middle" dominant-baseline="central" fill="#993556">连续请求 evict 0→48</text>
<rect x="360" y="250" width="150" height="102" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="0.5"/>
<text x="435" y="268" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#412402">③ 物理形态 2.5–2.6</text>
<text x="435" y="290" text-anchor="middle" dominant-baseline="central" fill="#854F0B">NUMA / THP / LIFO</text>
<text x="435" y="310" text-anchor="middle" dominant-baseline="central" fill="#854F0B">PCIe IDO 保序</text>
<text x="435" y="330" text-anchor="middle" dominant-baseline="central" fill="#854F0B">注册内存=成本</text>
<rect x="520" y="250" width="150" height="102" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/>
<text x="595" y="268" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#04342C">④ 软件策略 2.7–2.8</text>
<text x="595" y="290" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">写入修复 + Ghost</text>
<text x="595" y="310" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">TP 组共享 Host KV</text>
<text x="595" y="330" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">容量×8 / D2H÷8</text>
<rect x="40" y="366" width="600" height="68" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/>
<text x="340" y="386" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#04342C">端到端 TTFT 28.83s → 18.45s → 14.47s</text>
<text x="340" y="406" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">前缀命中率 46.28% → 72%；其中 12.6pt 来自纯传输路径优化，未改模型计算</text>
<text x="340" y="424" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">结论：命中率与传输代价两条线缺一不可，这就是全文主线</text>
</svg>
<p class="cap">图 1：全文核心知识点总览——一条净收益主线、L1/L2/L3 分层底座、四步 L2 调优与三项深度归因，最终落到 TTFT 与命中率两项结果。</p>
</div>

## 1. 为什么需要分层前缀缓存

### 1.1 问题：L1 容量与前缀复用之间的矛盾

大模型推理的 Prefill 阶段存在大量重复计算。Agent、多轮对话这类流量里，system prompt、tool 定义、历史上下文在请求之间大量重叠，前缀重复度很高。Radix Cache 的作用就是复用这部分计算：把算过的前缀 KV 留在显存里，下次命中就跳过重算。

但 Radix Cache 驻留在 XPU HBM 上，容量被显存死死卡住——高并发下，缓存在几分钟内就被新请求挤占一空。显存不可能再扩，而显存之外还有两层被闲置的存储：**单机数百 GB 到 TB 级的 Host DRAM**，以及**集群级的外部存储**。HiCache 要解决的就是如何把前缀缓存扩展到这两层。

### 1.2 HiCache 的分层设计

HiCache 的核心思路是把「前缀的索引结构」和「KV 数据的存放位置」拆开：Radix 树只负责回答「这段 token 序列对应树上哪个节点」，节点的 KV 数据具体放在哪一层是另一件事。

<div class="fig">
<svg viewBox="0 0 680 432" width="100%" font-size="13" font-weight="400" role="img" aria-label="HiCache 三层前缀缓存架构">
<title>HiCache 三层前缀缓存架构</title>
<defs>
<marker id="ar1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
</marker>
</defs>
<text x="340" y="34" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#1a1a1a">HiCache 三层前缀缓存架构</text>
<text x="340" y="54" text-anchor="middle" dominant-baseline="central" fill="#374151">Radix 树只管索引，KV 数据按层存放</text>
<rect x="200" y="78" width="280" height="60" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/>
<text x="340" y="102" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#26215C">L1 · XPU HBM</text>
<text x="340" y="122" text-anchor="middle" dominant-baseline="central" fill="#3C3489">10 GB 级 · 直接命中 · 无额外开销</text>
<rect x="200" y="168" width="280" height="60" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/>
<text x="340" y="192" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#04342C">L2 · Host DRAM</text>
<text x="340" y="212" text-anchor="middle" dominant-baseline="central" fill="#085041">100 GB – TB 级 · PCIe 传输 (D2H / H2D)</text>
<rect x="200" y="258" width="280" height="60" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
<text x="340" y="282" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#042C53">L3 · 外部存储</text>
<text x="340" y="302" text-anchor="middle" dominant-baseline="central" fill="#0C447C">TB – PB 级 · 网络+IO · 经 L2 中转</text>
<path d="M312 138 L312 168" stroke="#5F5E5A" stroke-width="1.5" fill="none" marker-end="url(#ar1)"/>
<path d="M368 168 L368 138" stroke="#5F5E5A" stroke-width="1.5" fill="none" marker-end="url(#ar1)"/>
<text x="300" y="154" text-anchor="end" dominant-baseline="central" fill="#444441">淘汰下沉</text>
<text x="380" y="154" text-anchor="start" dominant-baseline="central" fill="#444441">命中加载</text>
<path d="M312 228 L312 258" stroke="#5F5E5A" stroke-width="1.5" fill="none" marker-end="url(#ar1)"/>
<path d="M368 258 L368 228" stroke="#5F5E5A" stroke-width="1.5" fill="none" marker-end="url(#ar1)"/>
<text x="300" y="244" text-anchor="end" dominant-baseline="central" fill="#444441">evict</text>
<text x="380" y="244" text-anchor="start" dominant-baseline="central" fill="#444441">load</text>
<rect x="120" y="346" width="440" height="64" rx="10" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="0.5"/>
<text x="340" y="370" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#2C2C2A">净收益 = 命中率提升省下的计算 − 跨层搬运额外开销</text>
<text x="340" y="392" text-anchor="middle" dominant-baseline="central" fill="#444441">命中率↑ 与 传输代价↓ 两条主线共同决定收益正负</text>
</svg>
<p class="cap">图 2：L1/L2/L3 三层。一个节点被 L1 淘汰时，KV 可下沉到 L2 而非丢弃；下次前缀命中再从 L2 加载回 L1。L3 是 L2 的下一级兜底，且可让多实例共享同一份缓存。</p>
</div>

引入 HiCache 后，Radix 树本身不用改：token 序列仍对应树上一个确定节点，前缀匹配、引用计数、淘汰逻辑完全不变。变的只是节点上那份 KV 数据存在哪一层。这就决定了一个贯穿全文的评价标准：

```
净收益 = 命中率提升省下的计算时间 − 跨层数据移动带来的额外开销
```

后续所有变更，要么提升命中率（增大 L2 空间 / 提升 L2 利用效率 / 引入 L3），要么降低跨层传输开销——而跨层开销又可拆成四块：① 跨层传输带宽；② 布局转换开销；③ 算子下发调用耗时；④ 额外传输对推理主流程的串扰。

### 1.3 昆仑芯上的适配面

在昆仑芯 P800/P900 上落地 HiCache，主要处理三个层次的问题：

- **算子层**：上游跨层搬运 kernel 是 CUDA 实现的，需要在昆仑芯上补一套功能相同的算子。不适配就跑不起来。
- **框架层**：传输在什么线程提交、按什么粒度切分、哪些数据该写、写几份。不影响能否跑通，但直接决定净收益正负。
- **主机层**：NUMA 拓扑、页表规模、PCIe 保序策略。在 CUDA 生态里通常被驱动和硬件掩盖，在昆仑芯上会直接表现为性能问题。

## 2. L2 适配与调优

### 2.1 布局选择：page_first_direct → layer_first

先讲清楚三种布局的本质区别：**KV Cache 在 Host DRAM（HiCache L2）里，究竟优先按 Layer 组织还是按 Page 组织，以及是否采用直接映射的物理布局。** 三者存的 KV 数据本身没有区别，差异只在内存地址连续性、读写粒度，以及 GPU↔CPU 搬运时 DMA 的效率。

一句话记住：

- `layer_first`：同一层的数据连续，适合按层批量搬运。
- `page_first`：同一个 Page 的多层数据聚集，适合按 Page 组织访问。
- `page_first_direct`：保持 Page 优先，但采用更直接的物理地址映射，通常增加跨层、跨 Page 搬运的碎片化。

<div class="fig">
<svg viewBox="0 0 680 415" width="100%" font-size="13" font-weight="400" role="img" aria-label="三种 KV 布局的内存排布">
<title>三种 KV 布局的内存排布</title>
<text x="340" y="28" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#1a1a1a">三种 KV 布局的内存排布</text>
<text x="340" y="50" text-anchor="middle" dominant-baseline="central" fill="#374151">示例: page_num=2 · layer_num=3 · page_size=2 · 每格是一个 token 的一层 KV 单元 · 格子顺序即地址顺序</text>
<rect x="40" y="68" width="190" height="282" rx="10" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="0.5"/>
<text x="135" y="90" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#2C2C2A">layer_first</text>
<text x="135" y="109" text-anchor="middle" dominant-baseline="central" fill="#444441">先 Layer → Page → Token</text>
<rect x="55" y="128" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="72" y="138" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="95" y="128" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="112" y="138" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="135" y="128" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="152" y="138" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="175" y="128" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="192" y="138" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="55" y="154" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="72" y="164" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="95" y="154" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="112" y="164" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="135" y="154" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="152" y="164" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="175" y="154" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="192" y="164" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="55" y="180" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="72" y="190" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<rect x="95" y="180" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="112" y="190" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<rect x="135" y="180" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="152" y="190" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<rect x="175" y="180" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="192" y="190" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<rect x="245" y="68" width="190" height="282" rx="10" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="0.5"/>
<text x="340" y="90" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#2C2C2A">page_first</text>
<text x="340" y="109" text-anchor="middle" dominant-baseline="central" fill="#444441">先 Page → Token → Layer</text>
<rect x="265" y="128" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="282" y="138" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="305" y="128" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="322" y="138" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="345" y="128" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="362" y="138" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<rect x="265" y="154" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="282" y="164" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="305" y="154" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="322" y="164" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="345" y="154" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="362" y="164" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<rect x="265" y="180" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="282" y="190" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="305" y="180" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="322" y="190" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="345" y="180" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="362" y="190" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<rect x="265" y="206" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="282" y="216" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="305" y="206" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="322" y="216" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="345" y="206" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="362" y="216" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<text x="335" y="248" text-anchor="middle" dominant-baseline="central" fill="#444441">Page0: Token0,Token1</text>
<text x="335" y="266" text-anchor="middle" dominant-baseline="central" fill="#444441">Page1: Token0,Token1</text>
<text x="335" y="298" text-anchor="middle" dominant-baseline="central" fill="#185FA5">✓ Page 整块连续</text>
<text x="335" y="316" text-anchor="middle" dominant-baseline="central" fill="#185FA5">→ 适合 L3 / RDMA zero-copy</text>
<text x="335" y="334" text-anchor="middle" dominant-baseline="central" fill="#993556">✗ 需 Gather Kernel 重排为 Layer</text>
<rect x="440" y="68" width="200" height="282" rx="10" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="0.5"/>
<text x="540" y="90" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#2C2C2A">page_first_direct</text>
<text x="540" y="109" text-anchor="middle" dominant-baseline="central" fill="#444441">先 Page → Layer → Token</text>
<rect x="470" y="128" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="487" y="138" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="510" y="128" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="527" y="138" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="470" y="152" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="487" y="162" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="510" y="152" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="527" y="162" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="470" y="176" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="487" y="186" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<rect x="510" y="176" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="527" y="186" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<rect x="470" y="200" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="487" y="210" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="510" y="200" width="34" height="20" rx="4" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/><text x="527" y="210" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#26215C">L0</text>
<rect x="470" y="224" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="487" y="234" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="510" y="224" width="34" height="20" rx="4" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/><text x="527" y="234" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#04342C">L1</text>
<rect x="470" y="248" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="487" y="258" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<rect x="510" y="248" width="34" height="20" rx="4" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/><text x="527" y="258" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#042C53">L2</text>
<text x="540" y="290" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">✓ Page 连续 + 页内 Layer 连续</text>
<text x="540" y="308" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">→ Direct DMA 兼顾 Page/Layer IO</text>
<text x="540" y="326" text-anchor="middle" dominant-baseline="central" fill="#993556">✗ 需 direct backend，小 page 碎片化</text>
<text x="135" y="298" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">✓ 同 Layer 内 Page 连续</text>
<text x="135" y="316" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">→ DMA 按 Layer 合并</text>
<text x="135" y="334" text-anchor="middle" dominant-baseline="central" fill="#993556">✗ 一个 Page 拆成多层段</text>
<rect x="60" y="362" width="560" height="36" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="0.5"/>
<text x="340" y="380" text-anchor="middle" dominant-baseline="central" fill="#2C2C2A">同样的数据、不同的地址顺序：搬运方式从「直接按层」到「Gather 重排」到「Direct DMA」</text>
</svg>
<p class="cap">图 3：三种布局的内存排布。每格是一个 token 在某一层的 KV 单元，格子排列顺序就是物理地址顺序。layer_first 按层连续；page_first 按 token 聚齐多层；page_first_direct 以 Page 为最外维、页内按层连续。颜色仅用于区分 Layer。</p>
</div>

三者的系统性对比：

| 对比维度 | `layer_first` | `page_first` | `page_first_direct` |
|---|---|---|---|
| 最外层维度 | Layer | Page | Page |
| Page 内部顺序 | 按 Layer 分散 | Token-major | Layer-major |
| 单个 Page 是否连续 | 否 | 是 | 是 |
| 单个 Layer 内 Token 是否连续 | 是 | 否 | 是 |
| H2D/D2H 搬运 | 直接按 Layer 搬运 | 需 Gather Kernel 重排 | Direct DMA |
| Kernel backend | 支持 | 支持 | 不支持 |
| Direct backend | 支持 | 不支持 | 支持 |
| Mooncake zero-copy | 不适合 | 适合 | 适合 |

初版实现选用了 `page_first_direct`——整页连续、单 layer 内 page_size 个 token 连续，适合 direct（DMA）式搬运。

快速验证的结果却令人沮丧：关闭 HiCache 时首条请求 5.95s，开启后变成 15.44s，且 Replay 请求（全命中）也略有提升。说明代价与写回的数据规模直接挂钩，而非一次性固定开销。

真正的问题在 **DMA 提交次数**。`page_first_direct` 的 dims 是 `(page_num, layer_num, page_size, 1, kv_dim)`，最外层是 page。Host 侧同 page 内不同 layer 目标地址相邻可合并，但不同 page 的同一 layer 隔着 `layer_num × page_size` 永远无法合并；device 侧不同 layer 是不同 buffer，天然不连续。两边限制叠加，段数固定在 `page_num × layer_num`。

换成 `layer_first`（dims `(layer, size, 1, kv_dim)`）后，同 layer 内不同 page 目标地址连续时可整段合并。以 32K tokens、page_size=64、78 层为例：512 page × 78 层 = 39,936 段；换成 layer_first 后理想情况是 **78 次连续搬运**，段数下降约两个数量级。每一段都要独立算地址并下发一次 DMA 描述符，段数本身就决定单层传输能不能跑到接近顺序带宽。

<div class="fig">
<svg viewBox="0 0 680 400" width="100%" font-size="13" font-weight="400" role="img" aria-label="KV 布局与 DMA 段数">
<title>KV 布局 vs DMA 段数</title>
<defs>
<marker id="ar2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
</marker>
</defs>
<text x="340" y="34" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#1a1a1a">KV 布局决定 DMA 提交段数</text>
<text x="340" y="54" text-anchor="middle" dominant-baseline="central" fill="#374151">示例: 32K tokens · page_size 64 · 78 层 → 512 page</text>
<rect x="40" y="80" width="270" height="200" rx="10" fill="#FAECE7" stroke="#993C1D" stroke-width="0.5"/>
<text x="175" y="104" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#4A1B0C">page_first_direct</text>
<text x="175" y="124" text-anchor="middle" dominant-baseline="central" fill="#712B13">page 为最外维 · 页内跨 layer</text>
<rect x="70" y="142" width="48" height="120" rx="4" fill="#F0997B" stroke="#993C1D" stroke-width="0.5"/>
<rect x="124" y="142" width="48" height="120" rx="4" fill="#F0997B" stroke="#993C1D" stroke-width="0.5"/>
<rect x="178" y="142" width="48" height="120" rx="4" fill="#F0997B" stroke="#993C1D" stroke-width="0.5"/>
<rect x="232" y="142" width="48" height="120" rx="4" fill="#F0997B" stroke="#993C1D" stroke-width="0.5"/>
<text x="153" y="284" text-anchor="middle" dominant-baseline="central" fill="#712B13">每 page 切 layer_num 段</text>
<text x="175" y="318" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#4A1B0C">段数 = page_num × layer_num</text>
<text x="175" y="342" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#993C1D">512 × 78 = 39,936</text>
<path d="M330 190 L350 190" stroke="#5F5E5A" stroke-width="1.5" fill="none" marker-end="url(#ar2)"/>
<text x="340" y="176" text-anchor="middle" dominant-baseline="central" fill="#444441">↓ 约 2 个数量级</text>
<rect x="370" y="80" width="270" height="200" rx="10" fill="#EAF3DE" stroke="#3B6D11" stroke-width="0.5"/>
<text x="505" y="104" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#173404">layer_first</text>
<text x="505" y="124" text-anchor="middle" dominant-baseline="central" fill="#27500A">layer 为最外维 · page 合并</text>
<rect x="400" y="146" width="210" height="22" rx="4" fill="#97C459" stroke="#3B6D11" stroke-width="0.5"/>
<rect x="400" y="176" width="210" height="22" rx="4" fill="#97C459" stroke="#3B6D11" stroke-width="0.5"/>
<rect x="400" y="206" width="210" height="22" rx="4" fill="#97C459" stroke="#3B6D11" stroke-width="0.5"/>
<rect x="400" y="236" width="210" height="22" rx="4" fill="#97C459" stroke="#3B6D11" stroke-width="0.5"/>
<text x="505" y="284" text-anchor="middle" dominant-baseline="central" fill="#27500A">同 layer 内 page 连续合并</text>
<text x="505" y="318" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#173404">段数 = layer_num</text>
<text x="505" y="342" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#3B6D11">78 段</text>
<rect x="120" y="356" width="440" height="34" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="0.5"/>
<text x="340" y="373" text-anchor="middle" dominant-baseline="central" fill="#2C2C2A">两端布局一致 → 无需维度交换 → 净收益转正 (冷启 10.7s → 7.9s)</text>
</svg>
<p class="cap">图 4：布局选择直接决定 DMA 提交段数。layer_first 让 host 与 device 两侧布局一致，算子内部不再做维度交换，段数从 page_num×layer_num 降到 layer_num。</p>
</div>

主路线由此定型：**layer_first + 双向异步**。Host 布局换成 layer_first 后，搬运算子换成同布局的 `transfer_kv_per_layer_mla`（H2D 逐层）/ `transfer_kv_all_layer_mla`（D2H 整体），冷启动首条请求从 10.74s 降到 7.91s。

选型建议可以按目标分层：

- **重点是 L1↔L2 的 Host DRAM 搬运效率**：选 `layer_first`，同层连续可直接按层合并 DMA，段数从 `page_num × layer_num` 降到 `layer_num`。
- **重点是 L2↔L3 的 Mooncake/RDMA 零拷贝**：选 `page_first` 或 `page_first_direct`，单页整块连续才能做 zero-copy；`page_first` 从 Host 加载时要额外用 `transfer_kv_per_layer_pf_lf` 做 Gather Kernel 重排。
- **想在同一布局里兼顾 Page 连续与 Direct DMA**：`page_first_direct` 是折中，但要关注它的 DMA 分段数——不要因为它同时满足 Page 连续和 Layer 内 Token 连续，就想当然认为实际 DMA 性能最好。

结论是：**先把 `layer_first` 作为 L2 主路径，再根据是否引入 Mooncake L3 决定要不要切到 page-first 布局。** 主路线从初版 `page_first_direct` 调整为 `layer_first + kernel backend + 双向异步`，原因不是数据量变小，而是同样的数据在 layer_first 下能合并搬运、显著降低 DMA 提交次数。

### 2.2 把传输提交挪出调度主线程

初版实现里，H2D/D2H 搬运算子的 CPU 侧提交（Kernel Launch）是内联在调度主线程的 `cache_unfinished_req` 路径里的。以 D2H 为例，单个 `transfer_kv_all_layer_direct_lf_pf` 的 CPU 侧提交典型耗时 1.3s，且提交不返回调度循环就无法继续。一次请求要写回多个 chunk，足以解释上面多出来的 9 秒。

解法很自然：把 D2H 与 H2D 各起一个 daemon 线程消费一个队列。`start_writing()` 不再内联提交，而是把请求投递到 backup 队列，由 backup 线程在专用 stream 上提交；`start_loading()` 同理投递到 load 队列。异步化后主线程不再被提交阻塞，但实测非命中场景仍比不开 HiCache 高约 26%——说明代价不止在「谁来提交」。

### 2.3 真正的问题：DMA 提交次数

异步化把提交挪出主线程，但一次写回要搬运的数据量并没有减少。问题出在 DMA 提交次数上（见 2.1）。换成 layer_first 后段数下降约两个数量级，单层传输才能跑到接近顺序带宽。这一步是让 L2 主路线从「负收益」翻正的关键。

### 2.4 主路线定型后：新一轮性能归因

布局定型为 layer_first + 双向异步后，做了一轮分阶段场景测试：3 条互不相同的 16K 请求预热 → 1 条 32K 目标请求建立缓存 → 10 条互不相同的 32K 请求驱逐 GPU KV Pool → 重放目标请求。这样把 D2H（flush 阶段）与 H2D（replay 阶段）分开，可以分别归因。

| 阶段 | 开启 HiCache | 关闭 HiCache |
|---|---|---|
| 首次 32K 目标请求 TTFT | 6.04s | 5.67s |
| 10 条 32K 不同请求 TTFT 平均 | 10.55s | 7.72s |
| 10 条 32K 不同请求 TTFT 范围 | 8.74–13.18s | 7.56–7.94s |
| 最后 replay 目标请求 32K TTFT | **2.16s** | 5.15s |

重放请求从 L2 加载已经是明确的正收益（2.16s vs 5.15s）。问题集中在 L1 → L2 的写回场景：耗时退化且抖动极大。下面三块 Trace 归因解释「一个纯 Host 内存写回，为什么会让 GPU 上的集合通信变慢、并放大到全局」。

#### 2.4.1 通信算子劣化：kernel 数量没变，变慢的是已有 kernel

对同一个 Prefill 的相同迭代抓开/关 HiCache 两份 trace，按 run_batch span → nn.Module 逐层 breakdown → kernel 级聚合三层对齐：`run_batch` 1499ms vs 1246ms，慢约 **252ms**。反直觉的是，两份 trace 的 GPU kernel 数量完全相同（14483 个），Module 结构完全一致——HiCache 没有在模型执行路径里引入任何新 kernel，包括没有额外的 D2H Memcpy Kernel。252ms 全部来自**已有 kernel 变慢**。

逐层对比（每层平均，HiCache − 无 HiCache）：

- Dense 层：compute +19μs（噪声）、comm **+2022μs**、mem +3μs；
- MoE 层：compute −4μs（噪声）、comm **+3266μs**、mem +0.2μs。

compute 和 mem 几乎没变，增量 100% 落在通信。按 3 个 Dense + 76 个 MoE 累加约 251ms，与 run_batch 的 252ms 完全吻合。kernel 级证据（count 均未变化）：

| Kernel | 无 HiCache | 开 HiCache | 增量 |
|---|---|---|---|
| `kl3_all_gather_ibgda` | 239.7ms | 403.4ms | +163.7ms（+68%） |
| `kl3_notify_dispatch_kernel` | 36.6ms | 76.2ms | +39.6ms（+108%） |
| `kl3_cache_notify_kernel` | 69.2ms | 101.6ms | +32.3ms（+47%） |
| `kl3_internode_dispatch_kernel` | 36.9ms | 60.9ms | +24.0ms（+65%） |

增量前几名全是集合通信 kernel（ibgda = InfiniBand GPUDirect Async，dispatch/notify = EP MoE all-to-all），合计约 260ms，几乎就是全部差异；所有计算 kernel 的增量都在噪声级别。

**根因是注册内存与 RDMA 资源竞争**：HiCache 申请了一大块 pinned/registered 的 Host KV pool，它与 IBGDA all_gather 所用的 RDMA 资源（注册内存区、NIC 队列、GDR/BAR 空间）存在竞争。改变注册内存大小并叠加 NUMA 绑定后可以验证：

| 是否开启 HiCache | NUMA 绑定 | HiCache Size | 10 条 32K 平均 | 对比 |
|---|---|---|---|---|
| 否 | 不绑定 | — | 7.89s | Base |
| 否 | `0,0,3,3,4,4,5,5` | — | 7.54s | −4.4% |
| 是 | 不绑定 | 80GB | 9.52s | +20.6% |
| 是 | 不绑定 | 40GB | 8.80s | +11.5% |
| 是 | 不绑定 | 15GB | 8.59s | +8.8% |
| 是 | `0,0,3,3,4,4,5,5` | 40GB | 7.72s | −2.1% |
| 是 | `0,1,2,3,4,7,5,6` | 40GB | 7.95s | +0.7% |
| 是 | `0,0,3,3,4,4,5,5` | 80GB | 7.60s | −3.7% |

两条结论：**退化幅度与注册内存规模正相关**（80GB → 15GB，退化从 +20.6% 单调降到 +8.8%），而不是与实际传输数据量正相关；**把 Host KV pool 按 XPU 拓扑绑到本地 NUMA node 后退化基本消除**（+11.5% → −2.1%）。竞争的本质是远端内存访问与 RDMA 争抢同一条本地内存 / PCIe 路径——这直接指向后面对 Host 内存物理形态的优化（2.5）。

#### 2.4.2 跨 Rank 到达偏差被集合通信放大

更隐蔽的一条：Trace 中记录的 all_reduce/all_gather 耗时，不只包含实际通信时间，还包含**等待其他 Rank 进入 collective 的时间**。当各 Rank 进入 collective 的时间点差异变大，就表现为通信算子耗时上升——这是 2.4.1 现象的另一半原因。

HiCache 流程中有三个跨 Rank 同步点：

1. **Host 页分配结果同步**：每个 Rank 分配 Host KV 页后 all_reduce(MIN) 汇总。只要一个 Rank 分配失败，所有 Rank 一起回滚、淘汰后重试。
2. **异步 backup 进度同步**：backup 完成后写 ack，主线程通过 all_reduce(MIN) 对齐各 Rank 已完成的 ack 数，再统一弹出并更新 Radix 树引用计数。
3. **调度状态同步**：all_reduce 同步未完成请求数，all_gather 收集 batch 元数据（含 HiCache 命中长度），broadcast 分发新请求。

任何让某个 Rank 的 cache 收尾变慢的因素，都会通过这三个同步点传导成全局延迟。实测压力状态下 Rank 到达偏差从约 **110ms 恶化到约 1082ms**——接近一个数量级。慢 Rank 的卡点：

```text
process_batch_result_disagg_prefill
└─ cache_unfinished_req
   ├─ HiRadixCache.insert / write_backup / Event.record
   └─ HiRadixCache.match_prefix / aten::cat / cudaLaunchKernel
```

仍然是调度主线程上的算子提交阻塞，且与后台异步的 `transfer_kv_all_layer_mla` 高度时间重叠。注意已经开启了异步 Backup 并调整为 layer_first——**异步化并没有把跨 Rank 偏差消掉，它只解决了「谁来提交」**。剩下的代价来自 D2H 的次数和份数，这把优化方向从「让传输更快」推向「让传输更少」——也就是后面的写入策略过滤（2.7）和去 TP 冗余（2.8）。

#### 2.4.3 连续请求下的性能退化

在 80 条长度相同、内容不同的请求测试中，TTFT 从 7.4s 缓慢爬升到 8.4s。对比第 5 条与第 55 条：

| 指标 | 第 5 条 | 第 55 条 |
|---|---|---|
| 7 次 run_batch 合计 | 约 7.82s | 约 7.90s |
| 最后一次 run_batch 之后的尾部 | 约 0.64–0.69s | **约 4.10–4.87s** |
| 每 Rank 逻辑 backup 数 / indices | 7 / 52,352 | 7 / 52,288 |
| `HiRadixCache.evict_host` | 0 次 | **48 次** |
| `cache_controller.write` | 56 次 | 104 次 |

模型计算几乎没退化（合计仅差约 1%），backup 的逻辑工作量也基本相同。差异全部在最后一次 run_batch 结束后的收尾阶段，且 Kernel Launch 时间劣化百倍以上。变化的是 Host Cache 的状态：`write` 调用次数翻倍，说明第 55 条请求已进入驱逐阶段，驱逐路径上的分配与同步被放大。多卡场景下任意 Rank 的性能抖动都会放大成全局延迟。

#### 2.4.4 小结：三条优化主线

<div class="fig">
<svg viewBox="0 0 680 340" width="100%" font-size="13" font-weight="400" role="img" aria-label="三块归因与三条优化主线">
<title>三块归因与三条优化主线</title>
<rect x="30" y="40" width="620" height="52" rx="10" fill="#FBEAF0" stroke="#993556" stroke-width="0.5"/>
<text x="340" y="58" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#72243E">归因一 · 通信算子劣化 + 注册内存 / RDMA 竞争</text>
<text x="340" y="78" text-anchor="middle" dominant-baseline="central" fill="#993556">kernel 数不变，集合通信 +260ms；退化幅度随注册内存规模单调变化</text>
<rect x="30" y="102" width="620" height="52" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="0.5"/>
<text x="340" y="120" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#412402">归因二 · 跨 Rank 到达偏差被集合通信放大</text>
<text x="340" y="140" text-anchor="middle" dominant-baseline="central" fill="#854F0B">三个同步点传导慢 Rank；到达偏差 110ms → 1082ms</text>
<rect x="30" y="164" width="620" height="52" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/>
<text x="340" y="182" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#26215C">归因三 · 连续请求下驱逐放大</text>
<text x="340" y="202" text-anchor="middle" dominant-baseline="central" fill="#534AB7">evict_host 0 → 48 次，尾部 0.6s → 4.5s，Kernel Launch 劣化百倍</text>
<text x="340" y="238" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#2C2C2A">↓ 三条优化主线</text>
<rect x="30" y="254" width="196" height="60" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/>
<text x="128" y="274" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#04342C">改善单次传输代价</text>
<text x="128" y="296" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">内存物理形态 · PCIe 保序</text>
<rect x="242" y="254" width="196" height="60" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/>
<text x="340" y="274" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#04342C">减少传输总量</text>
<text x="340" y="296" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">写入策略过滤 · 去 TP 冗余</text>
<rect x="454" y="254" width="196" height="60" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/>
<text x="552" y="274" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#04342C">提升空间利用效率</text>
<text x="552" y="296" text-anchor="middle" dominant-baseline="central" fill="#0F6E56">TP 组共享 Host KV</text>
</svg>
<p class="cap">图 5：三块 Trace 归因收束成三条优化主线——改善单次传输代价（2.5/2.6）、减少传输总量（2.7）、提升空间利用效率（2.8）。</p>
</div>

### 2.5 Host 内存的物理形态

异步化解决了「谁来提交」，但剩下两类代价来自 Host 内存本身的物理形态：

- **NUMA 亲和绑定**：P800 单机多卡分布在不同 NUMA Node 上。Host KV Pool 若落在远端 Node，每次 D2H/H2D 都跨 NUMA，并与本地 RDMA 注册内存争抢带宽。做法是指定每张卡对应的 NUMA Node，关掉框架自动探测。
- **透明大页（THP）**：一块 100GB 的 Host Buffer 若用 4KB 页，需要约 2600 万个页表项，同时加重 CPU 页表、IOMMU 和设备 DMA 三条地址翻译路径。改用 2MB 大页把映射条目降约 512 倍。实现上走匿名 mmap + `madvise(MADV_HUGEPAGE)`，且 `madvise` 必须在 `cudaHostRegister` 之前（注册会 Pin 住页面，之后 THP 无法再合并）。
- **空闲链表改 LIFO**：默认 FIFO 释放的 slot 排到队尾，分配指针在整个 pool 上循环扫描；改成 LIFO 让最近释放的 slot 优先被复用，写入集中在少数热页面上，带来纯内存局部性提升（不改变命中率与淘汰策略）。

实测验证：注册内存规模本身就是成本——80GB → 15GB，退化从 +20.6% 单调降到 +8.8%；把 Host KV pool 按 XPU 拓扑绑到本地 NUMA 后，退化基本消除（+11.5% → -2.1%）。

### 2.6 平台侧 PCIe 保序策略：IDO

海光平台有个硬件约束：当前 128 条高速 PCIe lanes 中，每颗 CPU 的 64 条固定用于 CPU 互联，剩余 64 条只能划出 4 条 PCIe x16。如果每张 P800 独占一个 x16，主网卡就没 PCIe 资源可用——因此**两颗 XPU 共享一个 PCIe x16 的上行带宽**。这带来一个直接后果：若严格按 P800 NUMA 拓扑一对一绑定，整台机器的 L2 只能用一半内存（典型 1.5T 机器约 750GB，8 卡均分再扣组件占用，每卡最多约 75GB），成为容量瓶颈。

若强制用到所有 NUMA 节点（如 H3C 拓扑 `1 1 3 3 5 5 7 7`，SGLang 设为 `0 1 2 3 4 5 6 7`），虽能用到全部内存，但 D2H 带宽严重下降。根因是：同一 PCIe Switch 下的两颗 XPU 对内存的写操作本应相互独立，但**严格保序策略让它们互相阻塞**。

<div class="fig">
<svg viewBox="0 0 680 380" width="100%" font-size="13" font-weight="400" role="img" aria-label="NUMA 拓扑与 PCIe 保序">
<title>NUMA 拓扑与 PCIe 保序</title>
<defs>
<marker id="ar3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
</marker>
</defs>
<text x="340" y="34" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#1a1a1a">NUMA 拓扑与 PCIe 保序 (海光 P800)</text>
<text x="340" y="54" text-anchor="middle" dominant-baseline="central" fill="#374151">两颗 XPU 共享一个 Switch 的 x16 上行带宽</text>
<rect x="180" y="80" width="320" height="120" rx="10" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="0.5"/>
<text x="340" y="100" text-anchor="middle" dominant-baseline="central" fill="#2C2C2A">PCIe Switch (SW0)</text>
<rect x="60" y="230" width="200" height="64" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/>
<text x="160" y="254" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#26215C">XPU0 → NUMA0</text>
<text x="160" y="274" text-anchor="middle" dominant-baseline="central" fill="#3C3489">D2H 写事务 ID=A</text>
<rect x="420" y="230" width="200" height="64" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="0.5"/>
<text x="520" y="254" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#04342C">XPU1 → NUMA1</text>
<text x="520" y="274" text-anchor="middle" dominant-baseline="central" fill="#085041">D2H 写事务 ID=B</text>
<rect x="280" y="230" width="120" height="64" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="0.5"/>
<text x="340" y="254" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#042C53">NIC1</text>
<text x="340" y="274" text-anchor="middle" dominant-baseline="central" fill="#0C447C">RDMA 争抢</text>
<path d="M160 294 L260 200" stroke="#534AB7" stroke-width="1.5" fill="none" marker-end="url(#ar3)"/>
<path d="M520 294 L420 200" stroke="#0F6E56" stroke-width="1.5" fill="none" marker-end="url(#ar3)"/>
<path d="M340 294 L340 200" stroke="#185FA5" stroke-width="1.5" fill="none" marker-end="url(#ar3)"/>
<rect x="60" y="316" width="560" height="44" rx="8" fill="#FAECE7" stroke="#993C1D" stroke-width="0.5"/>
<text x="340" y="334" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#4A1B0C">严格保序: ID=A 与 ID=B 互相阻塞 → D2H 带宽↓</text>
<text x="340" y="352" text-anchor="middle" dominant-baseline="central" fill="#712B13">改 IDO (ID-Based Ordering): 不同来源 ID 不再互等 → 带宽恢复</text>
</svg>
<p class="cap">图 6：两颗 XPU 共享同一 Switch 的 x16 上行。严格 PCIe 保序让两路 D2H 写事务互相阻塞；改为 ID-Based Ordering (IDO) 后，不同来源 ID 的写事务不再互相等待，D2H 带宽回升符合预期。</p>
</div>

解法是修改 CPU 寄存器，把 PCIe RC 端的通信策略调整为**基于 ID 的保序（IDO）**，让不同来源 ID 的写事务不再互相等待。适用于需要 NUMA 一对一绑定的场景，开启后性能回升符合预期。

### 2.7 写入策略语义修复 + Ghost List

L1 → L2 的写入策略默认有 `write_back` / `write_through` / `write_through_selective`（仅当 L1 命中次数 ≥ 2 才 backup，过滤一次性前缀）。但在 PD 分离的 Prefill 实例上，同一请求会插入 Radix 树两次（`cache_unfinished_req` 一次、`cache_finished_req` 一次），单个请求就把 `hit_count` 增长到 2，于是 `write_through_selective` 静默退化成 `write_through`，过滤效果完全消失——这是个语义非预期问题。

修复有两个机制：

1. **抑制同请求重复计数**：finished 阶段跳过 `hit_count` 累加，让 `hit_count` 重新表示「访问过该前缀的不同请求数」。
2. **Ghost List**：修复后引入新问题——若两次复用间隔超过该前缀在 L1 的驻留时间，第二次到来时节点已被 L1 淘汰、`hit_count` 归零，L2 命中率下降。Ghost List 用额外且容量可控的 Hash Map 存被 L1 淘汰的 page hash（粒度是 page 而非 node，因为不同请求 chunk 边界、部分命中长度都不同；page 边界哈希从 root 累积算到该边界，同时编码内容和位置）。重建时从后往前扫，找到的第一个命中即最长复用前缀，只把被证明复用的那段写到 L2。key 是 64-bit 整数，用 OrderedDict 实现 O(1) 增删查，每条约 120 字节。

<div class="fig">
<svg viewBox="0 0 680 420" width="100%" font-size="13" font-weight="400" role="img" aria-label="写入策略 Ghost List TP 组共享">
<title>写入策略 / Ghost List / TP 组共享</title>
<rect x="40" y="80" width="600" height="96" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="0.5"/>
<text x="60" y="104" text-anchor="start" dominant-baseline="central" font-weight="500" fill="#412402">1 · write_through_selective 语义修复</text>
<text x="60" y="128" text-anchor="start" dominant-baseline="central" fill="#633806">PD 分离下同一请求插树两次 → hit_count 虚高 → 静默退化为 write_through</text>
<text x="60" y="152" text-anchor="start" dominant-baseline="central" fill="#633806">修复: finished 阶段跳过累加 → hit_count 重新表示"不同请求数"</text>
<rect x="40" y="188" width="600" height="96" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="0.5"/>
<text x="60" y="212" text-anchor="start" dominant-baseline="central" font-weight="500" fill="#26215C">2 · Ghost List</text>
<text x="60" y="236" text-anchor="start" dominant-baseline="central" fill="#3C3489">page 粒度哈希 (64-bit) · OrderedDict LRU · O(1) 增删查 · 每条约 120B</text>
<text x="60" y="260" text-anchor="start" dominant-baseline="central" fill="#3C3489">从后往前扫命中即最长复用前缀 · 只写被证明复用的那段 · 有界可配</text>
<rect x="40" y="296" width="600" height="96" rx="10" fill="#EAF3DE" stroke="#3B6D11" stroke-width="0.5"/>
<text x="60" y="320" text-anchor="start" dominant-baseline="central" font-weight="500" fill="#173404">3 · TP 组共享 Host KV</text>
<text x="60" y="344" text-anchor="start" dominant-baseline="central" fill="#27500A">MAP_SHARED buffer · 仅 tp0 执行 D2H · 所有 rank 同 indices 读取</text>
<text x="60" y="368" text-anchor="start" dominant-baseline="central" fill="#27500A">MLA/NSA replicated latent 逐 bit 相同 → L2 有效容量 ×8 · D2H 流量 ÷8</text>
</svg>
<p class="cap">图 7：三项软件优化。写入策略语义修复 + Ghost List 减少无效写回；TP 组共享 Host KV 把多份冗余合并成一份，放大有效容量并削减 D2H 流量。</p>
</div>

该策略默认关闭——收益是有条件的：节省的 D2H 带来的 TTFT 下降 与 命中率下降带来的 TTFT 上升 谁占优，取决于 L2 容量与数据集复用距离分布。L2 越紧张，过滤越有价值（挡住一次性前缀，让有限 L2 装「已被证明会复用」的高价值 KV）。

### 2.8 TP 组共享 Host KV

这是单项收益最大的一条。对 MLA/NSA 架构，Host 侧 KV 是一个 replicated latent，每个 TP rank 持有逐 bit 相同的同一份数据（即使开 dp attention，TP≠1 时仍有冗余）。于是 TP=8 意味着：8 份完全相同的 Host 内存副本（L2 有效容量只有名义值 1/8）+ 8 倍 D2H 流量（而 PCIe 带宽、IOMMU/TLB 预算、kernel launch 配额都是按设备或主机共享的）。

机制：一个 TP 组共用一份 `MAP_SHARED` 的 Host Buffer，只有组内 rank 0 执行 D2H 写入，所有 rank 用相同 indices 读取。介质约束决定走 `/dev/shm` + `MADV_HUGEPAGE`（XPU 驱动无法注册 hugetlbfs，但 THP-backed tmpfs 注册正常），注册期间临时切 `MPOL_INTERLEAVE` 覆盖全部在线 node。附带效果是共享模式下 NUMA 绑定从必选变可选（L2 内存本身已跨 node 交织）。正确性依赖隐式不变量：host pool 的 alloc/free 必须在各 rank 上 SPMD 确定一致，并提供可选自检开关做跨 rank 哈希一致性校验。

### 2.9 归属说明：与上游 SGLang HiCache 的状态对照（截至 2026-12-17）

> 2.5–2.8 的四项优化，是**昆仑芯 P800/P900 适配分支与平台侧配置**上的改动，不代表上游 `sgl-project/sglang` main 的 HiCache 默认能力。截至 2026-12-17 对照上游 main 的代码与 PR，状态如下：

| 优化 | 归属 | 上游 main 现状（2026-12-17） | 上游 PR / 代码依据 |
|---|---|---|---|
| 2.5 Host 内存形态：THP / NUMA / LIFO | 本地适配分支 | **没有**。上游 `memory_pool_host.py` 无 NUMA 绑定、无 `madvise(MADV_HUGEPAGE)`；空闲槽仍是 `free_slots[:need_size]` 顺序切分 + 延迟合并，不是 LIFO | NUMA 相关 #54342、#46710 仍 open；#51351（2026-11-20 合并）是全局 `SGLANG_DISABLE_THP` 开关，不是 HiCache host pool 大页优化 |
| 2.6 平台侧 PCIe IDO 保序 | 平台 / 固件配置（CPU 寄存器） | **不属于 HiCache 代码**。SGLang 仓库内没有对应实现，只能算海光平台部署调优 | 无上游 PR |
| 2.7 写入策略修复 + Ghost List | 策略上游原生；修复方式不同；Ghost List 本地自研 | `write_through_selective` 上游本就有。同请求重复计数问题上游在 #41520 用另一种方式修了（2026-10-02 合并，晚于本文 09-15）：仅 `insert_req` 累加 `hit_count`，checkpoint、prompt-split 重插与 storage fill 均不计（`cache_unfinished_req` → `checkpoint_req`，`chunked` → `record_end`）。同类修复 #30689 已关闭未合并。**Ghost List 未检索到上游实现或 PR** | #41520、#30689 |
| 2.8 TP 组共享 Host KV | 本地自研（`/dev/shm` + `MAP_SHARED` 单份 buffer，rank0 D2H，全 rank 共读） | **不是这套机制**。上游只有 MLA/DSA host dedup：源 rank 持有 host pool，加载时经独立 NCCL 组逐层 broadcast 恢复；#36800（2026-09-08 合并）仅为原语、默认关闭，`maybe_create_mla_host_dedup_context` 在 main 上只有定义与单测、未接入生产路径；接入 PR #26691 已关闭未合并，#44536 / #45141 / #42009 仍 open | #36800、#26691、#44536、#45141、#42009 |

一句话：四项里只有 `write_through_selective` 策略本身是上游能力，其语义问题在上游有对应修复（实现不同、时间在本文之后）；TP 组共享 Host KV 在上游只有机制不同的 MLA/DSA host dedup 原语且尚未接通；Host 内存形态与 PCIe IDO 均不在上游 HiCache 中。复现本文结果需要昆仑芯适配分支与对应平台配置，不能假设它们是上游开关；上述上游状态也不影响本文实测数据的有效性。

## 3. 收益汇总

GLM5 Workbuddy 24K–64K、前缀理论复用率 0.82、PD 分离、并发 10 的端到端测试：

| 阶段 | 关键改动 | TTFT | Prefix 命中率 | 相对 Base |
|---|---|---|---|---|
| Base | 关闭 HiCache，仅 L1 Radix | 28.83s | 46.28% | — |
| 主路线定型 | layer_first + kernel backend + 双向异步 | 22.08s | 69.23% | -23.42% |
| + Host 内存形态 | NUMA 亲和 / 大页 / LIFO | 20.86s | 69.23% | -27.66% |
| + TP 组共享 Host KV | 去 N 份冗余，L2 放大到 400GB | 19.12s | 72.79% | -33.69% |
| + L2 容量调优 | 回调到 200GB，命中率饱和 | 18.45s | 71.94% | -36.01% |

<div class="fig">
<svg viewBox="0 0 680 420" width="100%" font-size="13" font-weight="400" role="img" aria-label="端到端 TTFT 收益瀑布">
<title>端到端 TTFT 收益瀑布</title>
<defs>
<marker id="ar5" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
</marker>
</defs>
<text x="340" y="34" text-anchor="middle" dominant-baseline="central" font-weight="500" fill="#1a1a1a">端到端 TTFT 收益瀑布</text>
<text x="340" y="54" text-anchor="middle" dominant-baseline="central" fill="#374151">GLM5 Workbuddy 24K–64K · 前缀复用率 0.82 · 并发 10</text>
<rect x="180" y="78" width="500" height="36" rx="6" fill="#F09595" stroke="#A32D2D" stroke-width="0.5"/>
<text x="188" y="96" text-anchor="start" dominant-baseline="central" fill="#501313">Base · 仅 L1 Radix</text>
<text x="672" y="96" text-anchor="end" dominant-baseline="central" font-weight="500" fill="#501313">28.83s</text>
<rect x="180" y="124" width="383" height="36" rx="6" fill="#F7C1C1" stroke="#A32D2D" stroke-width="0.5"/>
<text x="188" y="142" text-anchor="start" dominant-baseline="central" fill="#501313">+ layer_first + 双向异步</text>
<text x="555" y="142" text-anchor="end" dominant-baseline="central" font-weight="500" fill="#501313">22.08s · -23.4%</text>
<rect x="180" y="170" width="362" height="36" rx="6" fill="#FAC775" stroke="#854F0B" stroke-width="0.5"/>
<text x="188" y="188" text-anchor="start" dominant-baseline="central" fill="#412402">+ Host 内存形态 (NUMA/大页/LIFO)</text>
<text x="534" y="188" text-anchor="end" dominant-baseline="central" font-weight="500" fill="#412402">20.86s · -27.7%</text>
<rect x="180" y="216" width="332" height="36" rx="6" fill="#C0DD97" stroke="#3B6D11" stroke-width="0.5"/>
<text x="188" y="234" text-anchor="start" dominant-baseline="central" fill="#173404">+ TP 组共享 Host KV</text>
<text x="504" y="234" text-anchor="end" dominant-baseline="central" font-weight="500" fill="#173404">19.12s · -33.7%</text>
<rect x="180" y="262" width="320" height="36" rx="6" fill="#97C459" stroke="#3B6D11" stroke-width="0.5"/>
<text x="188" y="280" text-anchor="start" dominant-baseline="central" fill="#173404">+ L2 容量调优 (200GB)</text>
<text x="492" y="280" text-anchor="end" dominant-baseline="central" font-weight="500" fill="#173404">18.45s · -36.0%</text>
<rect x="180" y="308" width="251" height="36" rx="6" fill="#639922" stroke="#3B6D11" stroke-width="0.5"/>
<text x="188" y="326" text-anchor="start" dominant-baseline="central" fill="#ffffff">+ cache-aware + dp-aware 路由</text>
<text x="423" y="326" text-anchor="end" dominant-baseline="central" font-weight="500" fill="#ffffff">14.47s · -42.6%</text>
<line x1="180" y1="64" x2="180" y2="360" stroke="#5F5E5A" stroke-width="0.5"/>
<text x="174" y="96" text-anchor="end" dominant-baseline="central" fill="#444441">0</text>
<rect x="60" y="364" width="560" height="34" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="0.5"/>
<text x="340" y="381" text-anchor="middle" dominant-baseline="central" fill="#2C2C2A">命中率 46%→72% 是主体收益；-23%→-36% 的 12.6pt 全来自传输路径优化</text>
</svg>
<p class="cap">图 8：端到端 TTFT 瀑布。从 28.83s 降到 18.45s；再叠加 cache-aware + dp-aware 路由，TTFT 进一步降到 14.47s。</p>
</div>

两点关键结论：

- **收益来自两方面**：命中率从 46.28% 提升到约 72%（+25pt）是主体，来自 L2 把有效缓存容量放大一个量级；而从 -23.42% 到 -36.01% 的 12.6pt，全部来自传输路径本身的优化——没有改任何模型计算，也没有提升命中率上限，纯粹是把「跨层数据移动的额外开销」压下去的结果。这正好印证开篇的净收益公式。
- **容量不是越大越好**：最后一行是容量下调带来的收益——命中率基本持平时，较小的 L2 反而更快。因为注册内存规模本身就是成本。合理做法是**从小到大逐档试**，观察命中率边际增益，进入平台期就停；超出平台期的容量只会增加注册内存规模，反过来拖慢 DMA 与 RDMA 路径。

L2 全命中的拟合公式：`T(n) = 779.1ms + 13.539us · n`，其中 779ms ≈ 735ms（两种模式共有，部署 floor） + 44ms（L2 路径独有）。H2D 实测带宽约 7.40 GB/s。平衡点约在 3K token：>3K token 的命中才取得收益。

## 4. 总结与展望

HiCache L2 在昆仑芯 P800/P900 上已具备实际应用价值，形成以**布局优化、异步传输、NUMA 亲和、TP 组共享**为核心的实现方案。但本文所有数值都是特定环境下的测量结果，不宜直接外推到其他平台或负载——换平台或换负载时，建议按同样的顺序重新归因：先确认主机侧（保序策略、NUMA、大页）没有留下明显单次传输代价，再按容量逐档试探命中率边际增益，最后才调整写入策略这类与数据集强相关的开关。

未来方向是 **L3**：单纯靠 L2 的 Host DRAM 空间扩展，在更长上下文与更高效率要求下仍不够。落地最快、成本最低的方案是把 PD 分离架构中 **D 节点的 Host DRAM 通过 Mooncake 池化**——D 节点本身承担 Decode，Host DRAM 长期低利用，纳入池化无需新增硬件即可为 Prefill 实例提供可观 L3 容量，且介质仍是 DRAM，跨层代价明显低于落盘；同时把单机私有缓存变为集群级共享缓存，命中率不再受单实例流量局部性限制。仍待验证的关键点是 RDMA 传输与 L2 写回的相互干扰，以及池化元数据在大规模实例下的一致性开销。

## 5. 系列导航

- **sys1（P900 + HiCache 的 NUMA × PCIe × NIC 数据链路）** 讲硬件拓扑，正是本篇 L2 搬运为什么必须做并行、锁页与 IDO 优化的背景。
- **sys9 / sys10（KV Cache 全景与工程实现）** 讲 KV Cache 的原理、分类与 SGLang / vLLM / AttentionStore 的实现，本篇是其昆仑芯 L2 适配的实战补完。
- 一句话串起来：**sys1 看清链路 → sys9/sys10 讲清原理与引擎 → sys11 把 L2 在昆仑芯上真正跑快。**
