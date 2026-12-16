---
title: 推理系统基础设施手记（十五）：DeepSeek 把 KV Cache 压了四代——MLA 压条目、DSA 压读取、CSA/HCA 压序列、V4.1 压层与精度
description: 承接 fa4 与 sys5，把 DeepSeek 从 V2 到 V4.1 的 KV Cache 压缩线第一次串成完整一讲：MLA 的低秩潜在 KV + 矩阵吸收 + RoPE 解耦，DSA 用一个 indexer 把 O(L²) 读降到 top-2048（存储反而略增），V4 的 CSA 4×/HCA 128× 交错 + 128 token 不压缩滑窗，V4.1 的 CSA2 + 层间复用 + MXFP4。附 1M 上下文 83.9→9.62 GiB 的逐项拆解、异构 KV 池、磁盘 KV 与共享前缀复用，以及哪些数字必须打折看的口径清单。
pubDate: 2026-12-16
series: 推理系统基础设施手记
lang: zh
altLang: en
altHref: /en/blog/sys15-deepseek-kv-cache-compression
layout: ../../layouts/BlogPost.astro
---

## 0. 为什么单开这一篇

sys5 已经把「从 MHA 到 HiCache」的 KV Cache 压缩方向串成一条全景链，但 DeepSeek 这一支只写到「MLA 是每 token 存得更小、DSA 是只读重要 token、CSA/HCA 先压再读」。fa4 则站在架构侧讲 V4 的 CSA + HCA + Muon + OPD。

问题是，**这四代之间不是并列关系，而是递进关系**——每一代动的是不同维度，而且可以相乘。单看任何一篇都会漏掉最重要的一句话：

> DeepSeek 没有在某一个维度上把 KV 压到极限，而是逐代打开了**条目、读取、序列、层与精度**四个旋钮，让它们乘在一起。

这一篇就把它补齐：从 V2 的 MLA 一路写到 2026 年 9 月的 V4.1-Flash，并把 1M 上下文下那笔显存账算清楚。

## 1. 一张图看清四代动了哪一刀

<div class="fig">
<svg viewBox="0 0 680 330" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="DeepSeek 四代 KV Cache 压缩维度演进">
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">四代压缩：每一代打开一个新旋钮，效果相乘</text>

  <rect x="30" y="48" width="620" height="54" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.2"/>
  <text x="48" y="70" font-size="13" font-weight="700" fill="#0C447C">V2 / V3 · MLA</text>
  <text x="48" y="90" font-size="11.5" fill="#185FA5">压「条目」：每 token 存多少 → 低秩潜在 KV，576 维/层取代完整多头 KV</text>
  <text x="636" y="76" font-size="11" fill="#185FA5" text-anchor="end">约 1/50~1/70</text>

  <rect x="30" y="114" width="620" height="54" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="48" y="136" font-size="13" font-weight="700" fill="#085041">V3.2 · DSA</text>
  <text x="48" y="156" font-size="11.5" fill="#0F6E56">压「读取」：每个 query 扫多少位置 → Lightning Indexer 选 top-2048，存几乎不变</text>
  <text x="636" y="142" font-size="11" fill="#0F6E56" text-anchor="end">读量≈1/8</text>

  <rect x="30" y="180" width="620" height="54" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.2"/>
  <text x="48" y="202" font-size="13" font-weight="700" fill="#633806">V4 · CSA + HCA</text>
  <text x="48" y="222" font-size="11.5" fill="#854F0B">压「序列」：几个 token 存一条 → CSA 4× 稀疏选块 / HCA 128× 稠密，另留 128 token 滑窗</text>
  <text x="636" y="208" font-size="11" fill="#854F0B" text-anchor="end">KV≈10%</text>

  <rect x="30" y="246" width="620" height="54" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.2"/>
  <text x="48" y="268" font-size="13" font-weight="700" fill="#3C3489">V4.1-Flash · CSA2</text>
  <text x="48" y="288" font-size="11.5" fill="#534AB7">压「层与精度」：多少层各存一份、用几位存 → 层间复用 + MXFP4，global KV 890 B/token</text>
  <text x="636" y="274" font-size="11" fill="#534AB7" text-anchor="end">1/4</text>
</svg>
<p class="cap">图 1：四代压缩各动一个维度——条目（存多小）、读取（读多少）、序列（几个 token 合一条）、层与精度（存几份、几位）。</p>
</div>

## 2. 第一代 MLA：把「每个 token 存多少」压下去

标准 MHA 里，每个 token 每层要把所有头的 K 和 V 都存下来。以 V2/V3 的配置（128 个头、$qk\_nope\_head\_dim=128$、$v\_head\_dim=128$、$qk\_rope\_head\_dim=64$）计，这是数万维的量级。

MLA 的做法是**对 K/V 联合做低秩压缩**：

```text
c_KV = h · W_DKV              # [hidden] → [kv_lora_rank = 512]   压缩
k_C  = c_KV · W_UK            # 内容部分还原成 per-head Key
v    = c_KV · W_UV            # Value 同样从潜在向量还原
k_R  = h · W_KR               # 位置部分单独走，64 维，不压缩
```

真正精妙的是**矩阵吸收**。训练 / prefill 时走「压缩→还原」路径（计算密集，划算）；decode 时把上投影 $W_{UK}$ 吸收进 Query 投影：

```text
原始：   attn = (q_nope · k_Cᵀ) / √d      # k_C = c_KV · W_UK
吸收后： q_l   = einsum(q, W_UK)          # 把 W_UK 折进 Q
        attn = (q_l · c_KVᵀ) / √d        # 直接对压缩向量做点积
```

于是 decode 阶段**永远不需要把 K/V 还原出来**，读取量接近 MQA，表达力却接近 MHA。

### RoPE 为什么要解耦

RoPE 是位置相关的——同一个 token 在不同位置，旋转后的 K 不同，所以这部分**不能**被压进位置无关的潜在向量。MLA 因此把 K 切成两段：内容段走低秩压缩（可被吸收），位置段 $k_R$ 单独保留 64 维。

这个「内容可压 / 位置不可压」的二分法，后面会反复出现——V4 的 Shared-KV 用 64 维 RoPE + 192 维 NoPE，本质是同一个矛盾的另一种解法。

<div class="keybox">
<strong>口径提醒：</strong>「压到约 1/50~1/70」是相对标准 MHA 的粗略比，取决于层数（V2 60 层 / V3 61 层）、是否计入 RoPE 维、比较时用什么精度。论文另给过「内容部分压缩 96.9%」这类更窄口径的数字。别把不同口径的压缩比混着引用。
</div>

## 3. 第二代 DSA：存储没少，读取得以下降

V3.2 的 DSA（DeepSeek Sparse Attention）容易被误读成「又压了一层 KV」。恰恰相反——**它几乎是唯一一代让 KV Cache 存储略微变大的**。

原因：MLA 已经把每个 token 存得很小了，decode 的瓶颈变成了「每个 query 还是要扫全部历史位置」。DSA 的答案是加一个**轻量级 Lightning Indexer**：

- 从 MLA 的 query latent 出发，生成 64 个索引头（每头 128 维）的 $q^I$；
- 从隐状态生成一个**所有头共享**的索引 key $k^I$（每 token 128 个值，FP8 缓存）；
- 再加 per-head 权重 $w^I$，用 ReLU 打分（选 ReLU 是为了吞吐，不是精度）；
- 每个 query 取 $top_k=2048$ 个位置，主注意力只读这些位置。

打分公式：

```text
I(t,s) = Σ_j w(t,j) · ReLU(q(t,j) · k(s))
S_t    = TopK_s≤t I(t,s)                 # k = 2048
```

这样主注意力从 $O(L^2)$ 降到 $O(Lk)$，但 indexer 自己仍是 $O(L^2)$——只是每对的计算便宜得多。所以 DSA 省的是**带宽与时间**，不是容量；索引 key 反而是新增的存储。训练时还会用 KL 蒸馏让 indexer 的分布对齐主注意力真正产生的分布，否则「选出来的位置」和「该看的位置」会错位。

**这一代的意义在于换了个优化目标**：从「怎么存得更小」转向「怎么读得更少」。V4 沿着这个方向又往前走了一步。

## 4. 第三代 CSA/HCA：直接改「存储粒度」

V4 不再满足于「全部 token 都存、只选着读」，而是**把历史序列本身就压成更短的条目序列**。

- **CSA（Compressed Sparse Attention）**：每 $m=4$ 个 token 压成 1 条 entry（V4-Flash 用 64 个 indexer 头、top-k=512），再做稀疏选择。压缩 entry 是相邻 $2m$ 个 token 投影的 softmax 门控混合，条目之间有重叠，还带可学习位置偏置。
- **HCA（Heavily Compressed Attention）**：每 $m'=128$ 个 token 压成 1 条，不做重叠，在压缩条目上跑**稠密**注意力。
- **SWA 滑窗**：每层都保留最近 128 个 token 的不压缩 KV。两个理由——query 只能读自己之前的完整压缩块，读不到自己所在块的「过去」；而且近处 token 本来就更重要。

CSA 与 HCA **按层交错**：V4-Pro 的 61 层 = 30 个 c4a 层 + 31 个 c128a 层。

<div class="fig">
<svg viewBox="0 0 680 230" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="V4 近处不压缩远处狠压的分层结构">
  <text x="20" y="26" font-size="14" font-weight="700" fill="#1a1a1a">Query 位置 → 历史 KV 的三种处理</text>

  <rect x="20" y="52" width="180" height="62" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="110" y="74" font-size="13" font-weight="700" fill="#085041" text-anchor="middle">最近 128 token</text>
  <text x="110" y="96" font-size="11" fill="#0F6E56" text-anchor="middle">SWA · 原始 KV，不压缩</text>

  <rect x="215" y="52" width="200" height="62" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.2"/>
  <text x="315" y="74" font-size="13" font-weight="700" fill="#0C447C" text-anchor="middle">中距 · CSA</text>
  <text x="315" y="96" font-size="11" fill="#185FA5" text-anchor="middle">4 token → 1 条，indexer 选块</text>

  <rect x="430" y="52" width="230" height="62" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.2"/>
  <text x="545" y="74" font-size="13" font-weight="700" fill="#633806" text-anchor="middle">远端 · HCA</text>
  <text x="545" y="96" font-size="11" fill="#854F0B" text-anchor="middle">128 token → 1 条，稠密读全部条目</text>

  <line x1="200" y1="83" x2="213" y2="83" stroke="#6b7280" stroke-width="1.4"/>
  <line x1="415" y1="83" x2="428" y2="83" stroke="#6b7280" stroke-width="1.4"/>

  <rect x="20" y="140" width="640" height="66" rx="10" fill="#f8fafc" stroke="#e5e7eb" stroke-width="1.2"/>
  <text x="40" y="162" font-size="12.5" font-weight="700" fill="#1a1a1a">官方口径（相对 V3.2 @ 1M）：</text>
  <text x="40" y="184" font-size="12.5" fill="#1a1a1a">Pro 每 token FLOPs ≈ 27%、KV ≈ 10%；Flash FLOPs ≈ 10%、KV ≈ 7%</text>
  <text x="40" y="200" font-size="11" fill="#6b7280">越靠近当前位置越精细，越往历史深处压缩比越大</text>
</svg>
<p class="cap">图 2：V4 的分层注意力——近处不压缩、中距压缩后稀疏选、远端重度压缩后稠密读。头两层只有 SWA。</p>
</div>

## 5. 四个轴相乘：1M 上下文那笔账

把四代的旋钮放在一起，会发现它们是**乘法**关系。以 vLLM 博客给的那笔账为例（1M token、BF16 口径）：

| 节省因素 | 贡献 | 作用在哪一代 |
|---|---|---|
| 共享 K = V（K/V 用同一份缓存） | **2×** | MLA 起，V4 明确 Shared-KV |
| CSA 压缩（步长 4，30 层） | **4×** | V4 |
| HCA 压缩（步长 128，31 层） | **128×** | V4 |
| 低精度（FP8 注意力 / FP4 索引） | **再约 1/2** | 横切各代 |

结果：

```text
V3.2 风格（61 层，BF16）：约 83.9 GiB
  每层每 token：MLA 缓存 (512+64)×2 = 1152 B + 索引器 128×2 = 256 B
V4（30 c4a + 31 c128a，BF16，K=V 共享）：约 9.62 GiB
  共享 KV entry：512×2 = 1024 B
  c4a 层：(128 + 1M/4) × 1024 B + 索引器 → 约 320 MiB/层
  c128a 层：(128 + 1M/128) × 1024 B → 约 8.1 MiB/层
                              总体约 8.7× 节省
```

<div class="fig">
<svg viewBox="0 0 680 224" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="四个相乘的压缩轴与 1M 上下文显存结果">
  <text x="20" y="26" font-size="14" font-weight="700" fill="#1a1a1a">四个轴相乘，才换来 1M 上下文从装不下到装得下</text>

  <rect x="30" y="46" width="140" height="66" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.2"/>
  <text x="100" y="68" font-size="12.5" font-weight="700" fill="#0C447C" text-anchor="middle">条目</text>
  <text x="100" y="90" font-size="11" fill="#185FA5" text-anchor="middle">512 维潜在 + K=V 共享</text>

  <text x="180" y="80" font-size="15" fill="#6b7280" text-anchor="middle">×</text>

  <rect x="190" y="46" width="140" height="66" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.2"/>
  <text x="260" y="68" font-size="12.5" font-weight="700" fill="#633806" text-anchor="middle">序列</text>
  <text x="260" y="90" font-size="11" fill="#854F0B" text-anchor="middle">CSA 4× / HCA 128×</text>

  <text x="340" y="80" font-size="15" fill="#6b7280" text-anchor="middle">×</text>

  <rect x="350" y="46" width="140" height="66" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.2"/>
  <text x="420" y="68" font-size="12.5" font-weight="700" fill="#3C3489" text-anchor="middle">层</text>
  <text x="420" y="90" font-size="11" fill="#534AB7" text-anchor="middle">交错 / V4.1 复用</text>

  <text x="500" y="80" font-size="15" fill="#6b7280" text-anchor="middle">×</text>

  <rect x="510" y="46" width="140" height="66" rx="10" fill="#FBEAF0" stroke="#993556" stroke-width="1.2"/>
  <text x="580" y="68" font-size="12.5" font-weight="700" fill="#72243E" text-anchor="middle">精度</text>
  <text x="580" y="90" font-size="11" fill="#993556" text-anchor="middle">FP8 / MXFP4</text>

  <rect x="30" y="136" width="620" height="64" rx="10" fill="#f1efe8" stroke="#5f5e5a" stroke-width="1.2"/>
  <text x="340" y="160" font-size="13" font-weight="700" fill="#444441" text-anchor="middle">83.9 GiB → 9.62 GiB（约 8.7×）</text>
  <text x="340" y="182" font-size="11" fill="#5f5e5a" text-anchor="middle">再叠加 FP8 / FP4 后，实际 KV 体积还能再降约一半</text>
</svg>
<p class="cap">图 3：条目 × 序列 × 层 × 精度——四个轴相乘，才把 1M 上下文的 KV 从约 84 GiB 压到约 10 GiB。</p>
</div>

### 存储结构也跟着变异了

一个重要但容易被忽略的后果：**V4 的 KV 不再是一个连续张量**。因为要分别处理 SWA 原始 KV、CSA 压缩条目、HCA 压缩条目、索引器 key、以及还在凑块中的尾部状态，SGLang 为了它建了 7 个池：

```text
kv / swa / c4 / c4_indexer / c128 / c4_state / c4_indexer_state
```

一个 token 的状态不再是连续内存块，而是散在多个池里。这直接影响推理引擎的 KV Cache 管理器设计——也意味着 sys10 / sys12 那套「统一分页 + 前缀复用」的假设，在 V4 上要重新审视。

## 6. 第四代 V4.1：压「层」与「精度」

V4.1-Flash（2026-09）把这条线推到当前终点，方向是**层维度复用 + 更低精度**：

- 去掉 HCA，走纯 **CSA2**；40 层切两半——前 20 层含 2 层纯 SWA + 18 层 CSA2（m=2），后 20 层 CSA2（m=1）；
- 38 个 CSA2 层里**只有 8 层真干活**：4 层 Full 生产 main KV、4 层 Reindex 重打分，其余 30 层直接复用上游结果；
- main KV 走 **MXFP4**，global KV 降到 **890 B/token**，是 V4-Flash 的 1/4；持久化 KV 是 1/8；
- 池结构变成 8 个（c1 / c2 及各自的 indexer / scale 池），V4 那套状态池整类消失。

这里的关键不是「又多压了 4 倍」，而是**换了一种省法**：不再让每层各存一份、各算一遍索引，而是让多层共享同一份 main KV 与选择结果。这是继「序列压缩」之后的第二个结构维度。

## 7. 横切的一刀：低精度、磁盘 KV、共享前缀

除了四个主轴，还有三件贯穿始终的事：

**① 低精度是横切乘数。** V4 的压缩 entry 约 584 B（448 维 nope FP8 + 128 维 rope BF16 + 8 B scale），索引器 key 用 FP8（132 B/token/层）；indexer 的 QK 路径甚至用 FP4。注意 RoPE 维保留 BF16——低位宽下旋转编码的逆旋转会带来不可逆舍入误差，这和上篇 fa13 讲 MiniMax MSA2 时「64 维 RoPE + 192 维 NoPE」是同一个矛盾。

**② 磁盘 KV Cache + 共享前缀复用。** V4 技术报告明确提到 compressed entry 可全部落盘，共享前缀命中时直接读回，直到最后一个完整压缩块；尾部不完整块仍需重算。这是把「压缩后的 KV」进一步下沉到便宜介质——和 sys10 / sys12 的 HiCache / Mooncake 是同一类问题，只是粒度变成了压缩条目。

**③ 与 MFlashKV 的分工。** MiniMax M4 用 2 层 lookahead 把 KV 预取藏进计算（fa12），DeepSeek 这一步靠的是「条目本身就短」+「前缀命中直接读盘」。两条路都在解「HBM 装不下」，但一条改架构制造时间窗口，一条改压缩比减少要搬的字节。

## 8. 口径清单：哪些数字要打折看

写这篇时核对了多源，有几处必须标注，否则容易误引：

| 数字 | 来源性质 | 怎么用 |
|---|---|---|
| FLOPs 27% / KV 10%（Pro），10% / 7%（Flash） | DeepSeek V4 官方技术报告 | 相对 V3.2 @ 1M，可引用 |
| 83.9 → 9.62 GiB（约 8.7×） | vLLM 博客转引 + 社区复算 | 注明「vLLM 口径」，BF16 假设 |
| 584 B entry / 7 个 KV 池 | SGLang 源码布局断言 + 社区复核 | 属实现细节，引擎版本会变 |
| 890 B/token、8 层干活 30 层复用 | V4.1 报告，社区整理转引 | 未经逐页复核，标「社区口径」 |
| MLA「1/50~1/70」 | 社区按配置粗算 | 层数/精度/是否含 RoPE 口径不同，别混用 |

## 9. 小结与系列导航

**四代四刀，层层相乘**：MLA 压条目的宽 → DSA 压读取的长 → CSA/HCA 压序列的密 → V4.1 压层的重复与数的精度。低精度与 KV 分层则是横切所有代的乘数。

一句话记住分工：**DSA / CSA / HCA 解决「Attention 怎么读、KV 存多粗」，HiCache / Mooncake / MFlashKV 解决「这些 KV 放哪层、怎么搬」。** 前者在架构侧减少要搬的字节，后者在系统侧决定搬的路径——这也是 sys 系列与 fa 系列互为表里的地方。

系列导航：

- 架构侧总览 → [`fa4-deepseek-v4`](../fa4-deepseek-v4)（CSA + HCA + Muon + OPD）
- KV 压缩全景 → [`sys5-attention-evolution-kvcache`](../sys5-attention-evolution-kvcache)（MHA → HiCache）
- 算子级 MLA → [`op1-mla-operator`](../op1-mla-operator)（c_kv 伪代码与缓存缩小的量级）
- KV 池与工程实现 → [`sys10-kv-cache-engineering-sglang-vllm-attentionstore`](../sys10-kv-cache-engineering-sglang-vllm-attentionstore)
- MoE 通信 → [`sys13-moe-expert-parallel-comms`](../sys13-moe-expert-parallel-comms)
- 同为「压 KV + 下沉 SSD」的另一条路 → [`fa12-minimax-m4`](../fa12-minimax-m4)（MSA2 + MFlashKV）
- 低精度动因 → [`fa13-msa2-hardware-codesign`](../fa13-msa2-hardware-codesign)（64 维 RoPE + 192 维 NoPE 的数值稳定性）

参考：

- DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model（MLA）
- DeepSeek-V3 Technical Report
- DeepSeek-V3.2 / V3.2-Exp（DSA）
- DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence（arXiv，2026-04）
- DeepSeek-V4.1-Flash（2026-09）
- vLLM 官方博客附录（KV Cache 尺寸核算）
- SGLang `deepseek_v4_memory_pool.py`（池布局）
