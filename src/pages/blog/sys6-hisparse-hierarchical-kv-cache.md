---
title: '推理系统基础设施手记（六）：HiSparse 选型评估与生产落地 —— 长上下文稀疏注意力推理的显存分层、选型判据与上游贡献'
description: '稀疏注意力把长上下文解码的「算力」压到 top-k，可服务系统仍把整份 KV 留在 GPU HBM，于是显存先于算力耗尽。本篇在 Stanford MAST HiSparse（arXiv:2608.07009）原理基础上，补上我们基于 GLM-5.2 原生 DSA 架构、8×H200（NVLink）环境的生产级实测与架构演进：一套「输入输出比 R × 并发规模 × 前缀复用率」的四象限选型决策模型、五大典型业务场景基准、开源原生实现的三处结构性缺陷、三项深度优化（准入口径修复 / Shared-Layer Index-K 显存消除 / Host-tier Unified Radix Cache 前缀复用）以及向上游 SGLang 提交的 8 项核心 PR。'
pubDate: 2026-09-07
series: 推理系统基础设施手记
lang: zh
altLang: en
altHref: /en/blog/sys6-hisparse-hierarchical-kv-cache
layout: ../../layouts/BlogPost.astro
---

> **更新说明（2026-12）**：本篇在 9 月的「论文精读」基础上做了一次大版本升级——补上了我们在 GLM-5.2（原生 DSA）+ 8×H200 上的端到端工程实践、四象限选型决策模型、开源实现的三大缺陷定位与三项深度优化，以及向上游 SGLang 提交的 8 项核心 PR。

## 0. 一句话主线

> **前三篇（sys3/sys5）讲的是「怎么让 KV 变小、让每次读得更少」；这一篇讲的是更小之后仍然装不下的那一半问题——把 GPU HBM 从「KV 的居住地」降级成「KV 的缓存」。而这篇要做的不只是讲原理，还要回答「什么时候值得开、开完怎么调、开源实现里还埋着什么坑」。**

HiSparse（*Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management*，Stanford MAST Lab，arXiv:2608.07009，2026-08）的核心主张只有一句：**既然 top-k 稀疏注意力每步只读 k 个 KV 条目，那 HBM 里凭什么要常驻 L_ctx 个？** 把全量 KV 挪到主机 DRAM，GPU 只留一个固定大小的热缓存，再配一个融合 CUDA 核把「命中检测 + LRU 替换 + 主机抓取」一次做完——就能在**输出逐 token 完全不变**的前提下，把长上下文的并发度拉上去。

它已经合入 **SGLang 上游**。本篇在原理之上，用 8×H200 的实测数据和三项上游贡献回答了一个更实际的问题：**HiSparse 的收益有清晰的物理边界，不是所有场景都该开**——只有输入输出比 R 足够小、并发真正超越 HBM 饱和阈值、且前缀复用被正确启用时，它才带来 2.7× 并发与 2.2× 吞吐级别的跃迁。

---

## 1. 当前大模型推理的核心难题

### 1.1 难题一：单卡 HBM 容量增长落后

先看硬件大盘。单卡 HBM 容量增速，远落后于上下文长度与高并发需求的扩张：

| 代次 | 单 GPU HBM 容量 | 带宽 | 时间 / 状态 |
|---|---|---|---|
| B300（Blackwell Ultra） | 288 GB HBM3e | 约 8 TB/s | 在产 |
| Rubin（VR200 / R100） | 288 GB HBM4（容量持平） | 约 22 TB/s（约 2.8×） | 2026 |
| Rubin Ultra（VR300） | 1 TB HBM4e（每封装 4 die） | — | 规划 2027 H2，整机架约 600 kW |
| Feynman | 未披露 | — | 规划 2028 |

未来一至两年内，采购和在用加速卡的主流单卡显存将维持在 **288GB** 水平，没有量级飞跃；而同期线上并发请求量与序列长度仍在成倍增加。即便模型架构把单 token 计算量压缩数倍，只要并发规模同步扩张，**显存容量瓶颈就会再次出现**。

### 1.2 难题二：稀疏注意力的显存瓶颈

以 GLM-5.x、DeepSeek-V3.2 / V4 为代表的新一代大模型普遍采用**原生稀疏注意力**（如 DeepSeek Sparse Attention，DSA）：在 Decode 阶段每生成一个新 token，模型通过轻量索引器（Indexer）扫描全部历史索引键，仅挑选相关性最高的一组 top-k token 参与稠密注意力计算（实机读取：GLM-5.1 / 5.2 为 2048，DSv4-Flash 为 512，支持上下文上限达 1M）。

这带来了明显的**计算与访存不对称**：注意力的计算量（FLOPs）随 top-k 显著压缩，但显存（HBM）占用并未减少。由于当前解码步无法预知后续会命中哪些历史位置，传统部署模式依然必须把整条序列的完整 KV Cache 常驻在 GPU HBM 中。

超大规模生产集群的公开运行轨迹印证了这一瓶颈的普遍性：

| 来源 | 生产集群规模 | 核心实测数据 |
|---|---|---|
| 阿里云 ASI（OSDI '26） | 155,410 张 GPU、6 个月生产轨迹（已开源） | 原文："GenAI inference is memory-bound, consuming 94% of GPU memory but only 5% of SM"；GenAI 推理：**94% 显存 / 5% SM** |
| 微软 M365（arXiv 2610.22863） | 1.21 亿次模型调用，4 条生产业务轨迹 | KV Cache 驻留期间真正在做推理计算的只占 **5.6%**；单个 P99 Deep Research 会话的 KV 容量即超过单张 H100 的 80 GB HBM |

结论很一致：**算力大量闲置，显存先被耗尽。**

---

## 2. HiSparse 技术定位：以主机内存承接在途活跃 KV

### 2.1 核心矛盾：历史前缀与在途活跃 KV 的本质差异

在大模型服务全生命周期里，存在两类生命周期与时延预算完全不同的 KV 缓存：

1. **历史前缀 KV**：属于「计算完成即固定」的静态数据，Prefill 结束便不再写入，仅供后续相同前缀的新请求复用。
2. **在途活跃 KV**：属于「正在自回归解码的动态工作集」，每生成一个新 token，模型都必须立刻基于整条历史序列计算当前步注意力，读写发生在服务的最关键路径上。

两者的**延迟预算**存在数量级断层——这直接决定了为什么不能用 SSD 等慢速介质：

- **Prefill 阶段**：上下文较长（数万至数十万 token），计算耗时数百毫秒到数秒，前缀数据的加载和预取有极其宽裕的时间窗口，百微秒级甚至亚毫秒级的慢速持久化存储池（NVMe SSD、分布式存储）完全可以胜任。
- **Decode 阶段**：自回归解码逐 token 步进，单步计算耗时极短（通常 20~50ms）。若在关键路径上发生同步等待，百微秒级的介质延迟将直接让单步时间翻倍，彻底破坏线上首要指标 TPOT。

**选型结论**：在现有物理存储体系中，**微秒级访问延迟的主机锁页内存（Host Pinned DRAM）**，是唯一既具备 TB 级容量优势、又能满足毫秒级 Decode 单步换入预算的扩展介质。

### 2.2 破局之道：以主机内存换并发

HiSparse 的核心思路是**解耦在途 KV 存储与单步注意力计算**：在 Decode 节点上利用 Host DRAM 承载全量在途序列，GPU 端仅为每个请求预留小额固定槽位的物理热缓冲区（`device_buffer_size`，如 4K~8K）；每步自回归解码时，轻量 Indexer 选出 top-k 后，经由 PCIe 将未命中的 KV 块按需换入（swap-in）GPU。

正如论文所指出，该机制的收益本质上来自**批大小效应（batch-size effect）**：由于多了一步微秒级 H2D 调度，单请求单步耗时微增 2~3ms；但通过把单请求显存占用压缩数倍，同一块 GPU 可承载 2.67~2.73× 的在途并发请求，使原本未饱和的 Tensor Core 算力充分利用，换取成倍的稳态吞吐。

这条技术路线并非 NVIDIA 独有——华为也在昇腾平台上适配了同类机制（arXiv:2609.37538），持续推进 SGLang 上游硬件后端集成。这充分证明「在途活跃 KV 卸载至主机锁页内存」已成为长上下文推理的通用演进方向。

---

## 3. 原理回顾：两级内存层次与 RESOLVE 融合核

HiSparse 的解法是不碰模型逻辑，**只改 KV 记录放在哪**：

<div class="arch-fig">
<svg viewBox="0 0 680 400" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="HiSparse 分层 KV 缓存架构：主机 DRAM 存全量权威副本，GPU HBM 只留 B 槽热缓存，RESOLVE 核负责抓取">
  <defs>
    <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L8,3 L0,6 Z" fill="#8B4513"/>
    </marker>
    <style>
      .host{fill:#eff6ff;stroke:#1d4ed8;stroke-width:1.5}
      .gpu{fill:#fff7ed;stroke:#c2410c;stroke-width:1.5}
      .kern{fill:#fef9c3;stroke:#a16207;stroke-width:1.5}
      .lab{font:600 13px -apple-system,'PingFang SC',sans-serif;fill:#1f2937}
      .sub{font:11px -apple-system,'PingFang SC',sans-serif;fill:#475569}
      .tiny{font:10px -apple-system,'PingFang SC',sans-serif;fill:#6b7280}
      .warn{font:600 11px -apple-system,'PingFang SC',sans-serif;fill:#b91c1c}
    </style>
  </defs>

  <rect x="30" y="20" width="280" height="86" rx="8" class="host"/>
  <text x="46" y="44" class="lab">① 主机 KV 池（Host DRAM · pinned）</text>
  <text x="46" y="64" class="sub">每个请求的权威全量 KV 历史，prefill 时直接写入</text>
  <text x="46" y="82" class="sub">容量 ≈ 主机内存，与 L_ctx 同量级</text>
  <text x="46" y="99" class="tiny">GLM-5.1 128K 单请求 ≈ 13.09 GB，主机内存毫无压力</text>

  <rect x="370" y="20" width="280" height="86" rx="8" class="gpu"/>
  <text x="386" y="44" class="lab">② GPU 热缓存（HBM · 固定 B 槽）</text>
  <text x="386" y="64" class="sub">每个「请求 × 层」一份，B ≥ k，只放最近被选中的 KV</text>
  <text x="386" y="82" class="sub">HBM 占用 = N_ℓ × B × W_KV × s，与 L_ctx 解耦</text>
  <text x="386" y="99" class="tiny">128K GLM-5.1 实测最高省 30× 显存</text>

  <rect x="175" y="160" width="330" height="72" rx="8" class="kern"/>
  <text x="191" y="184" class="lab">③ RESOLVE 融合 CUDA 核（在 decode CUDA graph 内）</text>
  <text x="191" y="204" class="sub">暂存 → 标记 → 扫描 → 抓取 → 发布，一次 launch 做完</text>
  <text x="191" y="222" class="tiny">GPU 线程用 ld.global.nc.v2.b64 直接从 pinned 主机内存拉 KV</text>

  <line x1="150" y1="106" x2="230" y2="158" stroke="#8B4513" stroke-width="1.6" marker-end="url(#arrow)"/>
  <text x="140" y="140" class="sub">miss 抓取</text>
  <line x1="500" y1="160" x2="500" y2="110" stroke="#8B4513" stroke-width="1.6" marker-end="url(#arrow)"/>
  <text x="510" y="140" class="sub">写回 / 更新页表</text>

  <rect x="175" y="268" width="330" height="52" rx="8" class="gpu"/>
  <text x="191" y="290" class="lab">④ 稀疏注意力核</text>
  <text x="191" y="308" class="sub">拿到物理设备偏移后照常算，读到的内容与全量驻留完全一致</text>
  <line x1="340" y1="232" x2="340" y2="266" stroke="#8B4513" stroke-width="1.6" marker-end="url(#arrow)"/>

  <text x="30" y="352" class="lab">关键不变式</text>
  <text x="30" y="372" class="sub">只改 KV 的物理存放位置，不改模型结构、不改计算 → 输出逐 token 不变（exact）</text>
  <text x="30" y="390" class="warn">代价只有一个：host ↔ device 的 IO 带宽</text>
</svg>
<p class="cap">图 1：HiSparse 的两级层次。主机 DRAM 是「权威副本」，GPU HBM 退化成一个由 RESOLVE 核管理的热缓存。</p>
</div>

三个部件各司其职：**主机 KV 池**（唯一权威副本）、**GPU 热缓存**（每个「请求 × 层」B 个槽位，B ≥ k）、**元数据**（紧凑页表 + LRU 最近性位）。单请求 HBM 消耗变成 `HBM 占用 = N_ℓ × B × W_KV × s`，**L_ctx 消失了**——这就是「把解码吞吐与显存容量解耦」的实质。

RESOLVE 融合核把「暂存 → 标记 → 扫描 → 抓取 → 发布」五阶段一次 launch 做完，其中**「GPU 辅助 IO」是真正的技术贡献**：GPU 线程用矢量化非一致性加载（`ld.global.nc.v2.b64`）直接从 pinned 主机内存拉 KV，绕开「CPU 发现缺页 → 通知 → 再搬运」的长路径，且全程在 decode CUDA Graph 内部完成。

缓存靠局部性吃饭：连续解码步会**重复选中大量相同 token**（时间局部性），GLM-5.1（k=2048）实测 miss rate 在 B=k 时 30%、B=2k 时 13.4%、B=4k 时 6.7%——**B 只需几倍 k 就够**。更狠的一招是「精确逐层预取」：GLM-5.2 等多组层共享索引器输出，锚点层确定选择后，系统即可确定性地预取共享层的 miss 计划，与当前层计算重叠，隐藏掉约一半的剩余 IO。

---

## 4. 选型决策模型：HiSparse 的收益边界在哪

> 这是本篇最关键的一节。HiSparse 不是「开了就赚」，它的收益区间受三个维度强约束。

### 4.1 约束一：输入输出比 R 决定整集群收益上限（R ≤ 8 为临界点）

HiSparse 仅作用于 Decode 阶段。整集群能省的成本比例，上限取决于 Decode 资源在整集群总资源中的占比，而该占比由 **输入输出比 R = 输入长度 / 输出长度** 决定：

| 典型业务场景 | 输入 / 输出 | R | Decode 成本占比 | k=1.63 时整集群降幅 | k=3.0 时整集群降幅 | 适用性评估 |
|---|---|---|---|---|---|---|
| 推理模型长思考 | 4K / 16K | 0.25 | 97.0% | 37.5% | 64.6% | Decode 占主要成本，收益显著 |
| 高并发对话 | 1K / 1K | 1.00 | 88.9% | 34.4% | 59.2% | 受序列总长度制约 |
| 低延迟长对话 | 40K / 20K | 2.00 | 80.0% | 30.9% | 53.3% | Decode 占主要成本，收益显著 |
| Agent / 代码生成 | 32K / 8K | 4.00 | 66.6% | 25.8% | 44.4% | 需配合前缀复用优化 |
| 知识库 / RAG 问答 | 8K / 1K | 8.00 | 49.9% | 19.3% | 33.3% | 整集群成本占比平衡点 |
| 长文档单次问答 | 32K / 1K | 32.00 | 20.0% | 7.7% | 13.3% | Prefill 占大头，仅作容量补充 |
| 长文摘要批处理 | 60K / 0.5K | 120.00 | 6.2% | 2.4% | 4.2% | Prefill 占 94% 成本，整机收益微弱 |

**核心结论：只有当 R ≤ 8 时，Decode 阶段才占到集群整体成本的一半以上。** SGLang 官方验证过的基准点均满足 R ≤ 10；DeepSeek 开源周披露的线上真实生产流量为 **R = 3.62**（日输入 608B token / 日输出 168B token），正处于高收益区间，对应整集群成本降幅约 45%。

### 4.2 约束二：实际运行并发必须超越 HBM 显存池饱和阈值

当并发请求数较少、GPU HBM 本身足以容纳全部在途请求时，开启 HiSparse 无法带来更高的批大小，反而因每步必须执行 Host-to-Device 换入而带来额外时延，导致吞吐出现 **19%~34% 的倒挂**。

只有当并发规模超过 HBM 原生承载上限时，传统部署因显存耗尽陷入排队甚至崩溃，而 HiSparse 借助 Host 内存实现稳定扩容，吞吐优势随并发提升持续放大。实测表明，**8×H200 节点在长序列场景下的收益转折点落在 60~96 并发区间**。

### 4.3 约束三：前缀复用率约束与开源实现缺陷

在多轮对话与 Agent 场景中，通常存在大量跨请求共享的前缀（如系统提示词、长背景文档）。然而，开源原生 HiSparse 不支持 Unified Radix Cache（`--disable-radix-cache`），且在 PD 分离架构下连 Decode 节点本地前缀复用也一并阻断。

禁用前缀缓存会导致两项严重损失：命中前缀的部分无法在 Decode 本地复用，每次请求均需跨机全量重传前缀 KV；多个并发请求在 Host 内存中各自保存一份独立全量副本，原本仅需存 1 份的共享前缀膨胀为 N 份，迅速耗尽主机内存与跨机 RDMA 带宽。

### 4.4 原生 HiSparse 业务场景四象限判定

结合上述三项约束，开源原生 HiSparse 的业务适用性可划分为四个象限：

| 象限 | 判定条件 | 落地建议 |
|---|---|---|
| 第一象限 | R ≤ 8 + 低共享前缀 | 原生版本唯一优先推荐区间；长思考推理、独立长文生成，整集群 TCO 降幅 33%~65%，建议直接推进 |
| 第二象限 | R > 30 + 低共享前缀 | Decode 节点数可缩减至约三分之一，但受限于 Prefill 成本占比高，仅适合在 Decode 节点 ≥ 2 台的大集群做容量补齐 |
| 第三象限 | 高共享前缀（Agent / 多轮对话） | 原生版本暂不适用；合入第 6 节的 Host-tier Radix 混合前缀树优化后，该象限转为核心收益场景 |
| 第四象限 | R 偏大 + 高共享前缀，或低并发 | 三个收益条件均不满足，不建议启用 HiSparse |

---

## 5. NVIDIA H200 基准实测与物理规律

为验证原生 HiSparse 的生产表现，我们在两台 8 卡 NVIDIA H200 节点（SM90，单卡 141GB HBM3e，卡间 900GB/s NVLink，节点间 InfiniBand 互联，采用 1P1D 分离架构）上部署 **GLM-5.2-FP8**（SGLang v0.5.23），对 5 种典型业务负载展开全面基准评测。

Decode 节点配置**数据并行注意力机制**（`--enable-dp-attention --dp-size 8 --ep-size 8`），消除传统张量并行下 MLA KV 在多卡间的冗余副本；底层注意力后端采用 `dsa` / `flashmla_kv`。

### 5.1 五大典型业务场景实测

| 业务场景 | 并发放大倍数 | 吞吐收益比 | 输入 / 输出 | R | 峰值序列长 L+O | DSA 最大实际并发 | HiSparse 最大实际并发 | DSA 稳态吞吐 (tok/s) | HiSparse 稳态吞吐 (tok/s) | 场景瓶颈归因 |
|---|---|---|---|---|---|---|---|---|---|---|
| Agent / 代码 | 2.73× | 2.19× (+119%) | 32K / 8K | 4.0 | 40,960 | 88 | 240 | 2,034 | 4,452 | 显存饱和 · 吞吐翻倍 |
| 长上下文对话 | 2.67× | 2.21× (+121%) | 40K / 20K | 2.0 | 61,440 | 72 | 192 | 1,684 | 3,724 | 显存饱和 · 吞吐翻倍 |
| 知识库 RAG | 1.06× | 1.00× | 8K / 1K | 8.0 | 9,216 | 79 | 84 | 1,813 | 1,817 | Prefill 算力瓶颈 |
| 高并发对话 | 1.00× | 0.99× | 1K / 1K | 1.0 | 2,048 | 256 | 256 | 5,252 | 5,199 | 显存未饱和 |
| 长思考推理 | 1.00× | 0.96× | 4K / 16K | 0.25 | 20,480 | 256 | 256 | 5,161 | 4,965 | 显存未饱和 |

核心工作成果：在长序列显存饱和场景下，HiSparse 把实际在途并发提升 **2.67~2.73×**，稳态吞吐实现 **2.19~2.21×（+119%~+121%）** 翻倍；同时依托 900GB/s NVLink 带宽充分掩盖换入延迟，单步解码时延（TPOT）劣化仅 1~2ms。

### 5.2 关键发现：核心性能指标规律

1. **稳态吞吐**：短/中序列（1K/1K、4K/16K）下 DSA 与 HiSparse 曲线高度重合，随并发近线性升至 ~5,200 tok/s；长序列（32K/8K、40K/20K）下并发超 60 后明显分化——DSA 因 HBM 耗尽封顶在 2,034 / 1,684 tok/s，HiSparse 依托 Host 内存攀升至 4,452 / 3,724 tok/s。
2. **实际运行并发**：32K/8K 与 40K/20K 下，DSA 实际在途并发被截断在 88 / 72 路，后续请求全量积压；HiSparse 拓展至 240 / 192 路，充分释放 Tensor Core 算力。
3. **单步解码时延（TPOT）**：从 8 到 256 并发，TPOT 稳定在 22~52ms，开启 HiSparse 仅微增 1~2ms——900GB/s NVLink 有效掩盖动态 top-k 换入延迟。
4. **首字时延（TTFT）**：长输入场景（8K/1K）即便 Decode 显存未饱和，受 Prefill 节点切块计算排队积压影响，TTFT 随并发从 0.2s 升至 81s。**对 R ≥ 8 的长输入场景，系统瓶颈在 Prefill 算力而非 Decode 存储**，优化重点应放在扩容 Prefill 实例（如 2P1D / 4P1D）。

---

## 6. 开源原生 HiSparse 的三大缺陷

基准测试在验证长序列并发潜力的同时，也暴露出开源原生实现的三处关键工程缺陷：

| 缺陷 | 根因 | 后果 |
|---|---|---|
| **准入容量口径错误** | 调度器把 GPU 侧物理热缓冲区大小视作单请求上限 | 逻辑池完全充裕时，超过 14.7 万 token 的超长请求被直接拒绝服务 |
| **Shared-topk 共享层显存浪费** | GLM-5.2 的 78 层注意力中 57 层共享主层 top-k 索引，但代码仍为这 57 层全额预留未被使用的 index-K 显存 | 每个 token 的 KV cell 被无谓撑大，等额显存可容纳 token 数减少，压低解码批大小 |
| **Host 内存池缺乏前缀复用** | 不支持 Unified Radix Cache | 多并发请求在 Host 内存各自独占一份完整前缀副本，Host 内存随请求数线性增长，且存在跨节点重复传输 |

---

## 7. 三项深度优化与架构改进

针对上述三处缺陷，我们在 SGLang v0.5.23 核心实现中完成架构改进，重点落地三项核心优化。

### 7.1 优化一：解码准入容量口径修复

修正 `managers/tp_worker.py` 与 `mem_cache/allocator/hisparse.py` 中的可用容量评估口径。在 HiSparse Decode 节点上，在途序列完整 KV 驻留于主机内存，GPU 侧仅占用固定热缓冲区，**请求准入的真实容量边界应为主机逻辑池容量（`max_token_pool_size`）而非设备侧物理槽位数**。

修复思路：准入判定与单请求 `max-new-tokens` 估算以同一门限协同对齐到逻辑池——前者把对外暴露的准入容量取 `max(kv_capacity, max_token_pool_size)` 按逻辑池计价，后者在解码路径下先把 token 容量抬升至逻辑池容量再估算可继续生成的 token 数，避免「按逻辑池放进来、却被物理池估算再度卡住」的割裂；prefill / null 路径每个 prompt token 均占一个物理 device 行，容量天然受设备行数限制，保持原逻辑不变。**消除超长 Prompt 被误拦截的问题。**

### 7.2 优化二：Shared-Layer Index-K 显存消除

在 DSA 的 IndexShare 模式下，indexer 为每层产出 top-k 选位的 index-K，但同一组内只有 anchor 层真正运行 indexer，其余层直接复用 anchor 的 top-k 结果、从不读写自身的 index-K。以 GLM-5.2 为例，**78 层中仅 21 层携带 indexer，另外 57 个共享层的 index-K 逻辑上恒为空**。然而原实现仍为全部 78 层统一预留 index-K，把每个 token 的 KV cell 无谓撑大。

基于此，我们在构建 KV pool 时对共享层执行 index-K 消除：仅为携带 indexer 的层分配 index-K，将 skip-topk 层缓冲收缩为零行，释放的显存归还 KV 池；消除范围严格限定在 HiSparse 的 PD 解码引擎，单引擎、prefill 端、draft worker 及 NPU / 分层缓存等路径仍保留完整 index-K。

该改动不触及 PD/RDMA 传输协议：零字节缓冲不注册 RDMA 内存区，发送端相应跳过这些层，跨节点 RDMA 路径与原有 PD 握手协议保持完全向后兼容。经此消除，**每 token 设备侧开销由 112,944 B 降至 67,800 B（−40.0%）**。

### 7.3 优化三：HiSparse Shared-Prefix Unified Radix Cache（L2 Host Tier）

优化二把逻辑行设备开销降至 67,800 B，token 容量扩大 1.67 倍。但开源原生设计中 Host 内存池与设备槽位按固定倍率绑定，token 容量放大 1.67 倍会同步推高 pinned Host 内存（单卡 58.4→97.3 GB、整机 8 卡约 0.78 TB），极易耗尽宿主机物理内存。其根因在于原生解码引擎不支持 Unified Radix Cache：主机侧每请求独立存储整条序列全量 KV，共享长前缀被每个请求重复接收并重复占用主机容量。

为此，我们在 Decode 侧基数树中扩展 **Host-only 缓存节点与混合寻址机制**，令相同前缀在请求间仅保留单份主机拷贝：

1. **Host-only 节点寻址与增量传输**：新请求到达时优先在 Decode 本地前缀树中匹配，直接复用命中的 Host 物理槽位；将匹配长度回传 Prefill，Prefill 仅计算并经 RDMA 发送未命中的增量后缀；首步解码前仅将命中前缀的 index-K 恢复至 GPU 槽位，latent KV 全程保留在 Host 共享槽位。
2. **基数树更新时机解耦**：Prompt 前缀传输完成即挂树（移出关键路径，与后续 GPU 前向异步并行）；Decode 增量 KV 结束时批量提交（把单请求加锁次数从数万次收敛为 1 次）。
3. **主机池独立定容与回撤保障**：引入 `host token capacity`，解除 Host 内存池与 GPU 显存池的乘积绑定；实现以物理槽位为键的资源账本，在突发流量触发回撤（Retract）时保障引用计数一致与无损重调度。

### 7.4 端到端收益验证

在相同的两台 8×H200 节点上部署 GLM-5.2-FP8，对「开源原生 HiSparse」与「三项优化全开方案」做同机同参数对照（每轮正式计时前先发 1 条同前缀请求预热，确保 Decode 侧 Host 前缀树处于真实线上稳态）。

**单 Token 显存开销与 KV 池容量**（`host_to_device_ratio = 6`）：

| 对比方案 | 带 index-K 层数 | 单 token 设备显存成本（r=6） | 实测设备池行数 S（每 rank） | 单机 8 rank 逻辑池总容量 | Host 内存池规划机制 |
|---|---|---|---|---|---|
| 开源原生 HiSparse | 78 层 | 51,168 + 78×132×6 = **112,944 B** | 190,272 | 9.13M tokens | 按 S×r 固定乘积绑定（58.42 GB/rank） |
| 三项优化方案 | 21 层 | 51,168 + 21×132×6 = **67,800 B**（−40.0%） | 316,992（1.67×） | 15.22M tokens（1.67×） | host_token_capacity 独立定容 + 前缀树单副本共享 |

**四类典型负载端到端实测**：

| 评测场景 | 对比方案 | 并发度 BS | 客户端总吞吐 (tok/s) | Decode 稳态吞吐 (tok/s) | TPOT p50/p99 (ms) | TTFT p50/p99 (s) | Host 内存池占用 | 结果分析 |
|---|---|---|---|---|---|---|---|---|
| 场景一：262K 超长上下文全命中 | 原生 | 请求被拒（0 路） | — | — | — | — | — | 准入误用物理槽位数，单请求即触发长度拦截 |
| | 优化 | 56 / 56 / 56 | 1,057 | 1,148 | 48.6 / 55.2 | 0.98 / 55.46* | 77.3 GB/rank | 按逻辑池校验准入，0 defer / 0 retract |
| 场景二：172K 超长输入全命中 | 原生 | 48 / 48 / 44 | 874 | 976 | 45.2 / 48.9 | 13.45 / 46.28 | 87.1 GB/rank | 无前缀复用，重复跨机传输 172K KV，队列积压 |
| | 优化 | 80 / 80 / 80 | 1,538（+76%） | 1,559（+60%） | 51.2 / 56.3 | 1.14（−92%） / 2.68 | 83.7 GB/rank | 仅传未命中后缀，TTFT p50 降 92% |
| 场景三：40K/20K 多轮长对话 | 原生 | 144 / 144 / 144 | 2,742 | 2,742 | 52.5 / 52.8 | — | 95.5 GB/rank（89%） | 75% 共享前缀重复存储 144 份 |
| | 优化 | 240 / 240 / 240（+67%） | 4,202（+53%） | 4,202（+53%） | 56.8 / 57.5 | — | 61.2 GB/rank（−36%） | 共享前缀单副本，Host 内存降 36% |

**核心成果总结**：

1. **超长上下文 Prompt 稳定接纳**：场景一中开源版本因准入误用 GPU 物理槽位数（上限 190,266）把 262K 请求直接拒掉；修正为准入基准后，8×H200 节点稳定运行 56 路并发，Decode 稳态吞吐 1,148 tok/s。
2. **同等显存预算下并发 +67%、吞吐 +53%~60%**：单 token 显存降 40.0% 后，172K 场景并发 48→80 路、40K/20K 场景 144→240 路，稳态吞吐分别 +60% / +53%；TPOT 仅随批大小自然上升 8%~13%。
3. **共享前缀单副本存储**：40K/20K（75% 前缀共享）饱和压测中，原生 144 路并发耗 95.5 GB/rank，优化方案复用同一份前缀、并发扩至 240 路时主机内存反而降至 61.2 GB/rank（−36%）；172K 全命中测试 TTFT p50 从 13.45s 缩至 1.14s（−92%）。
4. **非饱和负载零额外开销、饱和压测零回撤**：线上常规流量（中位并发约 95 路）下优化前后 TPOT 完全一致（p50 47.8ms vs 47.9ms，p99 均 49.4ms）；三组饱和容量压测中所有在途请求均平稳完成解码。

### 7.5 正确性、精度与回撤稳定性

- **单元与回归测试**：覆盖容量边界、寻址加载、回撤重调度与引用计数模块，1,117 个子项全部通过（0 失败）；
- **贪心生成等价性**：32 组 282K 超长 Prompt（temperature=0）下，输出 token 与稠密基线逐字 100% 一致；
- **标准推理精度**：GSM8K（200 题，5-shot，端到端 PD 调度）优化前后精度无退化；
- **极限回撤稳定性**：64 并发 ×（12K 输入 + 8K 输出）压满 Host 内存主动触发回撤，64 个请求 100% 成功交付（累计生成超 51 万 token）；
- **内存探针校验**：近万次 LRU 逐出、80 次客户端异常中断与 105 万行缓冲区扫描后，0 字节不一致、0 槽位泄漏、0 内存双重释放。

---

## 8. 上游 SGLang 社区贡献

在工程实践与调优过程中，我们先后向上游 SGLang 社区提交了 8 项核心 PR，多项已被官方列入核心性能追踪项（#51550），并被 SGLang Q4 Roadmap（#43699 / #43098）重点引用与采纳：

| PR 编号 | 模块 | 状态 | 核心工作 | 收益验证 |
|---|---|---|---|---|
| #33075 | dsa_backend | 已合入（官方追踪 #51550） | 放开 SM120/SM121 架构下的 DSA 后端，将 flashinfer_sparse_mla 纳入合法后端 | 解锁 SM120（RTX PRO 6000/5500/5090）运行 FP8 HiSparse |
| #47221 | dsa_index_k | Maintainer 审阅通过 | 省去共享层 index-K 显存预留，每 token 从 154KB 压至 78KB | 设备池规模 1.954×；并发 15→30，吞吐 +34.0% |
| #49326 | host_radix_cache | Roadmap #43098 引用 | 把 Prompt 前缀共享到 Decode 的 Host-tier (L2) RadixCache | 全命中并发 7→13（+86%），吞吐 +64%，TTFT p50 −84% |
| #36331 | pipeline_parallel | 官方追踪 #51550 | 修复流水线并行层索引越界，引入 local_layer_id | TP4/PP2 下 KV 承载 1.85×，吞吐 1.58× |
| #51559 | nixl_host_transfer | Q4 Roadmap #43699 | NIXL 后端支持 Prefill 直传 Decode Host 锁页内存 | 跨节点 RDMA 直写 Decode Host 内存池 + 安全释放 |
| #37617 | jit/csrc/hisparse | Review 推进中 | 修复非 64B 步长下 planned-copy 性能塌陷，重构 16B 对齐读 | 单次 planned-copy 从 1578μs 骤降至 127.2μs |
| #34847 | kernel_grid | Review 推进中 | 修复预取重放核固定网格串行瓶颈，重构 grid=num_reqs | 消除高并发下预取性能倒挂 |
| #50075 | scheduler_admission | Open | Decode 准入按 Host 逻辑池而非物理槽评估 | 解除超长上下文调度误拦截 |

---

## 9. 总结与工作规划

围绕规模化投产与异构算力落地，后续里程碑规划如下：

| 规划维度 | 核心工作 | 关键举措 | 预计时间 |
|---|---|---|---|
| 国产异构算力迁移与优化 | 昆仑芯 P800 / P900 / M100 等平台适配 | 片间拓扑与 PCIe 互联下的 swap-in 计算核均摊搬运、热缓冲槽位调优、hskmove + Indexer 算子流水化；复用 SGLang UnifiedRadixCache 的 component_registry_override 扩展点零侵入集成 | 2026 Q4 ~ 2027 Q1 |
| 上游 SGLang PR 闭环推进 | 核心架构优化合入主干 | 推进 #47221 正式合入，闭环 #37617 / #34847 / #50075，协同 #43098 / #43699 合入 #49326 与 #51559 | 2026 Q4 ~ 2027 Q1 |
| 全链路推理存储底座协同 | Prefill 与 Decode 分层缓存融合 | Prefill 侧分层前缀缓存降首字重算，Decode 侧 HiSparse + Host-tier Radix 承载在途上下文并复用增量传输 | 2027 Q2 |
| 多节点路由协同 | Prefix-aware 路由机制集成 | 基于前缀哈希把同系统提示词 / 长背景请求调度至固定 Decode 节点，最大化单机 Radix 树命中率 | 2027 Q3 |

---

## 10. 一句话串起来

把 sys3 / sys5 和本篇叠起来看，KV 这条主线就完整了：

> **MLA 是「每个 token 存得更小」，NSA / DSA / Quest 是「每次只读重要的 k 条」，CSA 是「先把 token 压小再做稀疏读取」，HCA 是「把很长的历史压成很短的摘要后全读」——而 HiCache 与 HiSparse 是在 KV 已经产生之后，解决「放在哪一层存储」的问题。**

再往前一步区分二者：**HiCache** 解决「KV 放 GPU、CPU 还是更低层存储」（存储层级问题）；**HiSparse** 解决「稀疏解码下 GPU 里到底需要常驻多少」（容量账单与 k 而非 L_ctx 挂钩）。本篇进一步补上落地判据：**R ≤ 8 + 并发越阈值 + 前缀复用启用**，三者齐了，HiSparse 才是那把对的刀。

---

## 11. 与已有文章的衔接

- **KV Cache 压缩方向全景（MHA → HiCache）** → 见 [`sys5-attention-evolution-kvcache`](../sys5-attention-evolution-kvcache)
- **MSA / CSA / HCA 三种注意力改造路线** → 见 [`sys3-attention-evolution`](../sys3-attention-evolution)
- **HiCache 与 NUMA × PCIe × NIC 数据链路** → 见 [`sys1-pcie-numa-nic-hicache`](../sys1-pcie-numa-nic-hicache)
- **SGLang 原理（前缀复用与吞吐优化）** → 见 [`fw3-sglang-internals`](../fw3-sglang-internals)
- **HiCache / Mooncake 的 KV 复用与组合正确性** → 见 [`tr2-vllm-sglang-20260807`](../tr2-vllm-sglang-20260807)

---

## 附：联合共创团队与参考资料

本篇的生产落地实践由以下团队联合共创完成：

**混合云部 · 高性能互联产品研发组 / 基础产品研发组**

- **定位**：聚焦大模型分布式推理系统架构演进与工程落地，专注长上下文分层缓存、PD 分离调度与跨节点通信协议优化。
- **分工**：HiSparse 技术预研与落地整体把控；基于「输入输出比 R、并发规模、前缀复用率」的四象限选型决策模型；主导 NIXL 后端 Prefill 直传 Decode Host 锁页内存方案。

**系统部 · 智能互联组**

- **定位**：立足 AI 基础硬件体系架构与智算集群互联，专注 NVLink / PCIe / RDMA 高性能拓扑分析与通信优化，围绕长上下文稀疏注意力（DSA）推理开展算子微架构调优与内存分层架构设计。
- **分工**：8×H200 五大典型业务场景端到端评测；Shared-Prefix Unified Radix Cache（L2）与共享层 Index-K 显存消除优化；非 64B 步长访存重构与动态预取网格优化。

**联合共创成员**：缪懋、薄雪婷、周兴杰、夏伟、张袁、翟安然、彭茂坤。有任何问题欢迎与缪懋、张袁交流讨论。

**技能标签**：大模型推理优化 | 稀疏注意力（DSA） | HiSparse 分层缓存 | Unified Radix Cache 前缀复用（L2） | PD 分离调度 | SGLang | NVLink / RDMA

### 参考资料

**学术论文**：HiSparse（arXiv:2608.07009）；阿里云 ASI 集群轨迹（OSDI '26 / 开源生产数据）；微软 M365 生产轨迹（arXiv:2610.22863）；华为 AVSG（arXiv:2609.37538）。

**SGLang 上游生态**：HiSparse 官方文档与技术博客（2026-04-10）；DeepSeek-V4 Day-0 博客（2026-04-25）；官方追踪 Issue #51550；Q4 PD 分离路线图 #43699；智能缓存调度路线图 #43098。

**硬件架构**：NVIDIA Rubin 架构规格汇总（2026-11）；Rubin Ultra 1TB HBM4e 托盘展示与官方路线图。

> 本篇前半部分为论文精读与工程解读，后半部分为团队在 GLM-5.2 + H200 上的生产落地实践。数据引自原论文、alphaxiv 解读页与团队实测，不构成任何技术选型或投资建议。
