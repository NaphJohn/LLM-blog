---
title: '算子讲解手记（四）：FlashAttention 1→3 演进——从省 IO 的分块，到吃满算力的并行，再到 Hopper 异步流水线'
description: 'FlashAttention 三代不是三个孤立 kernel，而是一条递进主线：FA1 用分块 + 在线 softmax + 反向重计算把 N×N 留在 SRAM，把瓶颈从 FLOPs 改写成 HBM IO；FA2 用延迟重缩放、按序列并行与按 Q 切分 warp，把 A100 利用率从 25–40% 推到 50–73%；FA3 面向 Hopper 用 TMA/WGMMA、warp specialization、ping-pong 调度与 FP8 分块量化 + 不相干处理，FP16 达 740 TFLOPs/s（75%）、FP8 近 1.2 PFLOPs/s，FP8 误差较基线低 2.6×。'
pubDate: 2026-12-17
series: 算子讲解手记
lang: zh
altLang: en
altHref: /en/blog/op4-flashattention-1-2-3
layout: ../../layouts/BlogPost.astro
---

## 0. 一句话主线

FlashAttention 的三代演进不是「换一个更快的 softmax」，而是三次递进的瓶颈转移：**FA1 把主矛盾从「算得不够快」改写成「HBM 搬得太多」；FA2 在 IO 已省之后解决「GPU 吃不满」（并行度与 warp 分工）；FA3 面向 Hopper 把「Tensor Core 等软件」改写成「异步流水线 + 低精度」**。一句话：FA1 省搬运，FA2 提利用率，FA3 做重叠与低精度。

本文只讲清 1→2→3 各自「为什么改、改了什么、换来什么、边界在哪」，所有数字标注出处口径；文末给出一张对照表和一页速记。

## 1. 起点：标准注意力为什么慢——不是算得不够，是搬得太多

标准注意力三步走：

```text
S = Q · Kᵀ            # N×N，写回 HBM
P = softmax(S)        # 读 S、写 P，两次都是 N×N
O = P · V             # 读 P、V，写 O（N×d）
```

问题不在 FLOPs，而在 **IO**：`S` 和 `P` 都是 N×N 的中间矩阵，必须完整写回 HBM 再读回来。N = 8K 时 N×N ≈ 6.4×10⁷ 个元素；N = 128K 时是 1.6×10¹⁰，光是存一遍就几十 GB。GPU 的存储层级却是：片上 SRAM / 寄存器只有 KB 到百 KB 级、带宽极高但容量极小；HBM 有 40–80 GB、带宽 ~2–3 TB/s 但相对算力越来越慢。**注意力本来只需要输出 O（N×d），却被 N×N 的中间矩阵绑架了**。

FlashAttention 的出发点叫 **IO-aware**：不改变注意力的数学定义，重新安排计算顺序，让中间结果留在片上 SRAM 里流转，减少 HBM 读写。论文给出的 HBM 访问量对比（M 为片上 SRAM 容量）：

- 标准注意力：Θ(N² + Nd)
- FlashAttention：Θ(N²d²/M)

对典型的 d = 64–128、M 在百 KB 量级，`N²d²/M` 比 `N²` 小一到两个数量级。要强调：**FA 是精确注意力（exact），不是稀疏 / 低秩近似**；结果与标准注意力数学等价，差别只来自浮点加法顺序（可忽略）。

<div class="fig"><svg viewBox="0 0 680 320" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="朴素注意力与 FlashAttention 的访存路径对比"><defs><marker id="fa1arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L6,3 L0,6 Z" fill="#6b7280"/></marker></defs><text x="20" y="24" font-size="14" font-weight="700" fill="var(--fg)">左：朴素注意力把 N×N 矩阵写回 HBM 两趟　｜　右：FlashAttention 让分块只在片内流转</text><rect x="14" y="38" width="322" height="268" rx="10" fill="#f8fafc" stroke="#e5e7eb"></rect><text x="30" y="60" font-size="12.5" font-weight="700" fill="#1e3a8a">标准注意力：HBM 是大仓库，来回搬</text><rect x="34" y="74" width="42" height="22" rx="4" fill="#dbeafe" stroke="#2563eb"></rect><text x="55" y="89" text-anchor="middle" font-size="11" fill="#1e3a8a">Q</text><rect x="82" y="74" width="42" height="22" rx="4" fill="#dbeafe" stroke="#2563eb"></rect><text x="103" y="89" text-anchor="middle" font-size="11" fill="#1e3a8a">K</text><rect x="130" y="74" width="42" height="22" rx="4" fill="#dbeafe" stroke="#2563eb"></rect><text x="151" y="89" text-anchor="middle" font-size="11" fill="#1e3a8a">V</text><text x="182" y="89" font-size="10.5" fill="#6b7280">N×d，读自 HBM</text><path d="M103 96 V118" stroke="#6b7280" stroke-width="1.5" marker-end="url(#fa1arr)"></path><text x="112" y="112" font-size="9.5" fill="#6b7280">写 HBM</text><rect x="34" y="124" width="210" height="42" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.3"></rect><text x="139" y="143" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">S = QKᵀ　（N×N）</text><text x="139" y="159" text-anchor="middle" font-size="10" fill="#92400e">整块物化，先写回 HBM</text><text x="254" y="149" font-size="10" fill="#b45309">N² 项</text><path d="M139 166 V188" stroke="#6b7280" stroke-width="1.5" marker-end="url(#fa1arr)"></path><text x="148" y="181" font-size="9.5" fill="#6b7280">读回 → softmax</text><rect x="34" y="192" width="210" height="42" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.3"></rect><text x="139" y="211" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">P = softmax(S)　（N×N）</text><text x="139" y="227" text-anchor="middle" font-size="10" fill="#92400e">再写回 HBM，等 PV 读</text><path d="M139 234 V254" stroke="#6b7280" stroke-width="1.5" marker-end="url(#fa1arr)"></path><text x="148" y="248" font-size="9.5" fill="#6b7280">读回 → PV</text><rect x="34" y="258" width="210" height="32" rx="6" fill="#dbeafe" stroke="#2563eb"></rect><text x="139" y="279" text-anchor="middle" font-size="11.5" fill="#1e3a8a">O = PV（N×d）→ 写 HBM</text><text x="30" y="302" font-size="10" fill="#6b7280">HBM 读写：Θ(N² + Nd)；两趟 N×N 是主要开销</text><rect x="344" y="38" width="322" height="268" rx="10" fill="#f0fdf4" stroke="#86efac"></rect><text x="360" y="60" font-size="12.5" font-weight="700" fill="#065f46">FlashAttention：把「案板」放进片内 SRAM</text><rect x="360" y="74" width="290" height="34" rx="6" fill="#e0e7ff" stroke="#4f46e5" stroke-dasharray="5 3"></rect><text x="505" y="95" text-anchor="middle" font-size="10.5" fill="#3730a3">HBM：Q / K / V 大矩阵，只按块进出</text><path d="M420 110 V132" stroke="#4f46e5" stroke-width="1.5" marker-end="url(#fa1arr)"></path><text x="428" y="125" font-size="9.5" fill="#4f46e5">加载 Q_i、K_j、V_j 块</text><path d="M634 132 V110" stroke="#16a34a" stroke-width="1.5" marker-end="url(#fa1arr)"></path><text x="626" y="125" font-size="9.5" fill="#166534" text-anchor="end">只写回 O 与 LSE</text><rect x="360" y="136" width="290" height="112" rx="8" fill="#dcfce7" stroke="#16a34a" stroke-width="1.5"></rect><text x="505" y="154" text-anchor="middle" font-size="10.5" font-weight="700" fill="#166534">片上 SRAM / 寄存器（KB–百 KB 级）</text><rect x="372" y="164" width="58" height="24" rx="4" fill="#bbf7d0" stroke="#15803d"></rect><text x="401" y="180" text-anchor="middle" font-size="10" fill="#14532d">Q_i 块</text><text x="438" y="180" font-size="11" fill="#166534">×</text><rect x="450" y="164" width="70" height="24" rx="4" fill="#fef08a" stroke="#ca8a04"></rect><text x="485" y="180" text-anchor="middle" font-size="10" fill="#713f12">K_j, V_j 块</text><text x="528" y="180" font-size="11" fill="#166534">→</text><rect x="544" y="164" width="46" height="24" rx="4" fill="#fef08a" stroke="#ca8a04"></rect><text x="567" y="180" text-anchor="middle" font-size="10" fill="#713f12">S_ij</text><text x="598" y="180" font-size="9.5" fill="#166534">留在片内</text><rect x="372" y="200" width="264" height="32" rx="5" fill="#ffffff" stroke="#16a34a"></rect><text x="504" y="220" text-anchor="middle" font-size="10" fill="#166534">在线 softmax（跑 m、l）→ P̃_ij → O_i ← O_i + P̃_ij V_j</text><text x="366" y="240" font-size="9.5" fill="#166534">循环 j = 1 … T_c，K/V 块逐个流过</text><text x="360" y="272" font-size="10.5" fill="#065f46">回写 HBM 的只有 O（N×d）与 LSE（N）</text><text x="360" y="292" font-size="10" fill="#065f46">显存 O(N)；HBM 读写 Θ(N²d²/M)，M 为片容量</text></svg><p class="cap">图 1：朴素注意力要物化 N×N 的 S、P，两次写回 HBM；FlashAttention 把 Q/K/V 分块搬进 SRAM，中间结果全部在片内消耗，只回写 O 与 logsumexp。</p></div>

## 2. FlashAttention-1（2022）：把 N×N 留在 SRAM

FA1（Dao et al., arXiv:2205.14135）的贡献可以拆成三件互相咬合的事：**分块、在线 softmax、反向重计算**。

### 2.1 分块（tiling）：外层固定 Q 块，内层扫 K/V 块

- 把 Q 按行切成 `B_r × d` 的块 `Q_i`，**常驻 SRAM**；
- 内层循环 `j = 1 … T_c`，每次只把 `B_c × d` 的 `K_j, V_j` 搬进 SRAM；
- 在片上算出 `S_ij = Q_i K_jᵀ`（`B_r × B_c` 小块），立刻做 softmax、乘 `V_j`，累加进 `O_i`（`B_r × d`）；
- 全程没有任何 N×N 矩阵写回 HBM。

### 2.2 在线 softmax：不知道全局最大值，也能算对

普通 softmax 要整行 `rowmax` 和 `Σexp`，但分块计算时一次只看得到一块。做法是维护运行状态（running max `m`、运行分母 `l`、运行累加器 `O`），每来一个新块就**就地更新**：

```text
读入新块 S_ij：
  m_new = max(m_old, rowmax(S_ij))
  l_new = exp(m_old - m_new) * l_old + rowsum(exp(S_ij - m_new))
  O_new = exp(m_old - m_new) * O_old + exp(S_ij - m_new) * V_j
循环结束：
  O = O / l
```

<div class="fig"><svg viewBox="0 0 680 220" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="在线 softmax 三步更新示意"><defs><marker id="fa2arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L6,3 L0,6 Z" fill="#6b7280"/></marker></defs><text x="20" y="24" font-size="14" font-weight="700" fill="var(--fg)">在线 softmax：每来一块，把旧累加器整体乘一个修正因子 α ≤ 1，再累加新块</text><rect x="14" y="42" width="190" height="128" rx="10" fill="#eff6ff" stroke="#93c5fd"></rect><text x="109" y="64" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">① 运行状态（片上）</text><text x="30" y="90" font-size="11" fill="#1e3a8a">m：目前见过的最大 logit</text><text x="30" y="112" font-size="11" fill="#1e3a8a">l：Σ exp(S − m)</text><text x="30" y="134" font-size="11" fill="#1e3a8a">O：未归一化的输出累加</text><text x="30" y="156" font-size="10" fill="#6b7280">循环结束后 O ← O / l</text><path d="M206 106 H236" stroke="#6b7280" stroke-width="1.5" marker-end="url(#fa2arr)"></path><rect x="240" y="42" width="190" height="128" rx="10" fill="#fefce8" stroke="#fde047"></rect><text x="335" y="64" text-anchor="middle" font-size="12" font-weight="700" fill="#854d0e">② 读入新块 S_ij</text><text x="254" y="90" font-size="11" fill="#713f12">m_new = max(m, rowmax(S_ij))</text><text x="254" y="114" font-size="11" fill="#713f12">α = exp(m − m_new) ≤ 1</text><text x="254" y="138" font-size="11" fill="#713f12">P̃ = exp(S_ij − m_new)</text><text x="254" y="158" font-size="10" fill="#6b7280">旧值只需乘 α 即可安全合并</text><path d="M432 106 H462" stroke="#6b7280" stroke-width="1.5" marker-end="url(#fa2arr)"></path><rect x="466" y="42" width="200" height="128" rx="10" fill="#ecfdf5" stroke="#86efac"></rect><text x="566" y="64" text-anchor="middle" font-size="12" font-weight="700" fill="#065f46">③ 重缩放并累加</text><text x="480" y="90" font-size="11" fill="#065f46">l ← α·l + rowsum(P̃)</text><text x="480" y="114" font-size="11" fill="#065f46">O ← α·O + P̃·V_j</text><text x="480" y="138" font-size="11" fill="#065f46">m ← m_new</text><text x="480" y="158" font-size="10" fill="#6b7280">每块都是 O(B_r B_c) 级片内操作</text><text x="20" y="200" font-size="11" fill="var(--muted)">关键：softmax 对「整行同时加一个常数」不变；在线更新把旧块的基准从 m_old 改到 m_new，乘 exp(m_old − m_new) 正好补齐差值。</text></svg><p class="cap">图 2：在线 softmax 的三步递推。旧累加器 O 和新分母 l 都按同一个修正因子 α 重缩放，因此不需要先扫完整行求全局最大值。</p></div>

### 2.3 反向：不存 N×N，用重计算换 IO

反向传播需要 `P`（softmax 后的注意力权重）来算梯度。若把 N×N 的 `P` 存下来给反向用，前向省下的 HBM 就白省了。FA 的做法是：**前向只保存输出 `O`（N×d）和每行的 logsumexp `L`（长度 N），反向时用 Q、K 在片上重新算出 `S_ij` 和 `P_ij`**。重计算多花了一些 FLOPs，但省掉了 N×N 的读写，**墙钟时间反而更短**——这也是 FlashAttention 最反直觉、也最核心的一步：在带宽受限的时代，多算一点换少搬很多是划算的。

### 2.4 成绩与边界

FA1 论文报告：BERT-large（seq 512）端到端比 MLPerf 1.1 训练纪录快 15%，GPT-2（seq 1K）3×，Long Range Arena（1K–4K）2.4×；显存从随 N² 增长变为随 N 线性增长，64K 长度（Path-256）首次可训。FA2 论文的总结口径是：相对优化过的基线 **2–4× 加速、显存省 5–20×**，且无近似。

但 FA1 还不够快：FA2 论文实测 **FA1 只跑到 A100 理论峰值的 25–40%**。原因有三类：non-matmul FLOPs 多、并行度不够、warp 分工不合理——这正是 FA2 的靶子。

## 3. FlashAttention-2（2023）：从「省 IO」到「吃满 Tensor Core」

FA2（arXiv:2307.08691）没有改数据流，改的是**工作怎么分给 SM、block、warp**。

### 3.1 瓶颈变了：non-matmul FLOPs 与 occupancy

- **非矩阵乘指令很贵**：A100 的 FP16/BF16 矩阵乘理论峰值 312 TFLOPs/s，而 CUDA core 上的非矩阵 FP32 只有 19.5 TFLOPs/s——**一个非矩阵 FLOP 大约贵 16 倍**。在线 softmax 里的 exp、max、缩放都是非矩阵运算，占比一高就会拖慢整体。
- **并行度不够**：FA1 的网格只有 `batch × heads` 个 thread block（一个 head 一个 block）；长序列场景往往 batch 小或 heads 少，A100 的 108 个 SM 吃不满。
- **warp 分工不合理**：FA1 把一个 block 里的 4 个 warp 切在 K、V 上（split-K），每个 warp 算一部分 K/V 的中间结果，最后要写 shared memory、同步、再归约。

### 3.2 三处改动 + 一处掩码优化

1. **减少 non-matmul FLOPs**（算法微调）
   - **延迟重缩放**：O 在 K/V 循环里保持「未归一化」状态，不再每步都乘 `diag(l)⁻¹`，只在循环结束后统一除以 `l`；
   - **只存 logsumexp**：反向只保存一行 `L = m + log l`，不再同时存 `m` 和 `l` 两份统计量。
2. **沿序列长度并行**（解决 occupancy）
   - 外层循环遍历 Q 行块，不同 Q 行块之间没有依赖，直接派到不同 thread block；网格变成 `(batch, heads, Q 行块)`，长序列也能铺满 SM；
   - 反向按 K/V 列块并行，跨 block 唯一要共享的是 `dQ`，用 atomic add 累加。
3. **warp 切 Q 不切 K/V**（解决同步）
   - 每个 warp 负责一段 Q 行；K、V 对所有 warp 可见（从 shared memory 读同一份）；各 warp 自己累加自己的 O 行，**warp 之间不需要通信和归约**（避免 split-K）。
4. **因果掩码跳块**：因果掩码下大量 tile 全部位于对角线右上方、整块都是 `−∞`，直接跳过不算（约省一半 tile），只对对角块做逐元素 mask；论文报告相比不带掩码的循环约 **1.7–1.8×** 加速。

（顺带：循环顺序从「外层 K/V、内层 Q」改为「外层 Q 行块、内层 K/V 块」，论文注明这一改动最早由 Triton 实现提出。）

<div class="fig"><svg viewBox="0 0 680 360" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="FA1 与 FA2 的线程块网格和 warp 分工对比"><text x="20" y="24" font-size="14" font-weight="700" fill="var(--fg)">FA2 的两刀：网格加上「Q 行块」维，warp 从切 K/V 改成切 Q</text><rect x="12" y="38" width="320" height="250" rx="10" fill="#fef2f2" stroke="#fca5a5"></rect><text x="26" y="60" font-size="12.5" font-weight="700" fill="#991b1b">FA1：1 个 head = 1 个 thread block</text><text x="26" y="80" font-size="10.5" fill="#7f1d1d">网格 = batch × heads；长序列时块数远少于 SM 数</text><g><rect x="26" y="92" width="22" height="18" rx="3" fill="#fecaca" stroke="#dc2626"></rect><rect x="52" y="92" width="22" height="18" rx="3" fill="#fecaca" stroke="#dc2626"></rect><rect x="78" y="92" width="22" height="18" rx="3" fill="#fecaca" stroke="#dc2626"></rect><rect x="104" y="92" width="22" height="18" rx="3" fill="#f3f4f6" stroke="#d1d5db"></rect><rect x="130" y="92" width="22" height="18" rx="3" fill="#f3f4f6" stroke="#d1d5db"></rect><rect x="156" y="92" width="22" height="18" rx="3" fill="#f3f4f6" stroke="#d1d5db"></rect><rect x="182" y="92" width="22" height="18" rx="3" fill="#f3f4f6" stroke="#d1d5db"></rect><rect x="208" y="92" width="22" height="18" rx="3" fill="#f3f4f6" stroke="#d1d5db"></rect><rect x="234" y="92" width="22" height="18" rx="3" fill="#f3f4f6" stroke="#d1d5db"></rect><rect x="260" y="92" width="22" height="18" rx="3" fill="#f3f4f6" stroke="#d1d5db"></rect></g><text x="26" y="128" font-size="10" fill="#6b7280">红 = 有活干的 SM；灰 = 空闲（示意，实际 108 个）</text><rect x="26" y="142" width="292" height="134" rx="8" fill="#ffffff" stroke="#dc2626"></rect><text x="172" y="160" text-anchor="middle" font-size="11" font-weight="700" fill="#991b1b">一个 thread block（4 warps）：切 K、V</text><g font-size="9.5" fill="#1e3a8a"><rect x="38" y="172" width="62" height="52" rx="4" fill="#dbeafe" stroke="#2563eb"></rect><text x="69" y="190" text-anchor="middle">warp 0</text><text x="69" y="204" text-anchor="middle">K/V 1/4</text><rect x="106" y="172" width="62" height="52" rx="4" fill="#dbeafe" stroke="#2563eb"></rect><text x="137" y="190" text-anchor="middle">warp 1</text><text x="137" y="204" text-anchor="middle">K/V 1/4</text><rect x="174" y="172" width="62" height="52" rx="4" fill="#dbeafe" stroke="#2563eb"></rect><text x="205" y="190" text-anchor="middle">warp 2</text><text x="205" y="204" text-anchor="middle">K/V 1/4</text><rect x="242" y="172" width="62" height="52" rx="4" fill="#dbeafe" stroke="#2563eb"></rect><text x="273" y="190" text-anchor="middle">warp 3</text><text x="273" y="204" text-anchor="middle">K/V 1/4</text></g><path d="M69 224 V238 H273 V224" fill="none" stroke="#6b7280" stroke-width="1.2"></path><text x="172" y="258" text-anchor="middle" font-size="10.5" fill="#991b1b">中间结果写 shared memory → 同步 → 归约</text><rect x="348" y="38" width="320" height="250" rx="10" fill="#ecfdf5" stroke="#86efac"></rect><text x="362" y="60" font-size="12.5" font-weight="700" fill="#065f46">FA2：Q 行块也进网格，每个 warp 管一段 Q</text><text x="362" y="80" font-size="10.5" fill="#064e3b">网格 = batch × heads × Q 行块；长序列也能铺满 SM</text><g><rect x="362" y="92" width="22" height="18" rx="3" fill="#bbf7d0" stroke="#16a34a"></rect><rect x="388" y="92" width="22" height="18" rx="3" fill="#bbf7d0" stroke="#16a34a"></rect><rect x="414" y="92" width="22" height="18" rx="3" fill="#bbf7d0" stroke="#16a34a"></rect><rect x="440" y="92" width="22" height="18" rx="3" fill="#bbf7d0" stroke="#16a34a"></rect><rect x="466" y="92" width="22" height="18" rx="3" fill="#bbf7d0" stroke="#16a34a"></rect><rect x="492" y="92" width="22" height="18" rx="3" fill="#bbf7d0" stroke="#16a34a"></rect><rect x="518" y="92" width="22" height="18" rx="3" fill="#bbf7d0" stroke="#16a34a"></rect><rect x="544" y="92" width="22" height="18" rx="3" fill="#bbf7d0" stroke="#16a34a"></rect><rect x="570" y="92" width="22" height="18" rx="3" fill="#bbf7d0" stroke="#16a34a"></rect><rect x="596" y="92" width="22" height="18" rx="3" fill="#bbf7d0" stroke="#16a34a"></rect></g><text x="362" y="128" font-size="10" fill="#6b7280">同样的 SM 数：Q 被切成行块后，独立工作变多了</text><rect x="362" y="142" width="292" height="134" rx="8" fill="#ffffff" stroke="#16a34a"></rect><text x="508" y="160" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">一个 thread block（4 warps）：切 Q</text><g font-size="9.5" fill="#065f46"><rect x="374" y="170" width="108" height="18" rx="4" fill="#d1fae5" stroke="#16a34a"></rect><text x="428" y="183" text-anchor="middle">warp 0：Q 行 0–31</text><rect x="374" y="191" width="108" height="18" rx="4" fill="#d1fae5" stroke="#16a34a"></rect><text x="428" y="204" text-anchor="middle">warp 1：Q 行 32–63</text><rect x="374" y="212" width="108" height="18" rx="4" fill="#d1fae5" stroke="#16a34a"></rect><text x="428" y="225" text-anchor="middle">warp 2：Q 行 64–95</text><rect x="374" y="233" width="108" height="18" rx="4" fill="#d1fae5" stroke="#16a34a"></rect><text x="428" y="246" text-anchor="middle">warp 3：Q 行 96–127</text></g><rect x="498" y="170" width="142" height="81" rx="4" fill="#fef9c3" stroke="#ca8a04"></rect><text x="569" y="192" text-anchor="middle" font-size="10.5" fill="#713f12">K、V 同一份</text><text x="569" y="208" text-anchor="middle" font-size="10.5" fill="#713f12">4 个 warp 共享读取</text><text x="569" y="230" text-anchor="middle" font-size="10" fill="#713f12">各 warp 累加自己的 O 行</text><text x="508" y="268" text-anchor="middle" font-size="10.5" fill="#065f46">warp 之间零通信、零归约</text><rect x="12" y="300" width="656" height="48" rx="8" fill="#f8fafc" stroke="#e5e7eb"></rect><text x="340" y="320" text-anchor="middle" font-size="11" fill="#1f2937">因果掩码：整块落在对角线上方的 tile 直接跳过（约一半），只对对角块做逐元素 mask</text><text x="340" y="338" text-anchor="middle" font-size="10.5" fill="#6b7280">论文报告：相比不带掩码的循环约 1.7–1.8× 加速（§3.1.1）</text></svg><p class="cap">图 3：FA1 与 FA2 的工作划分对比。左边的问题不是「算不动」，而是 SM 里空位多、warp 之间还要通过 shared memory 归约；右边把并行维度扩到 Q 行块，并让每个 warp 独立完成自己那几行 Q 的全部 K/V 累加。</p></div>

### 3.3 成绩与边界

- 相对 FA1 约 **2×**（论文区间 1.7–3.0×）；在 A100 上达到理论峰值的 **50–73%**（前向最高 73%、反向最高 63%），单算子前向最高约 230 TFLOPs/s；
- 端到端 GPT 训练（8×A100）达到 **225 TFLOPs/s/GPU、72% 模型 FLOPs 利用率（MFU）**，逼近同代 GEMM 效率；
- 但到 H100 上，FA2 只用到约 **35% 利用率**（FA3 论文口径）——Hopper 的 TMA、WGMMA、FP8 等新单元，FA2 基本没吃到。这就是 FA3 的出发点。

## 4. FlashAttention-3（2024）：Hopper 上的异步流水线与 FP8

FA3（arXiv:2407.08608）是**面向 Hopper（H100/H200）的专用重构**：目标不再是少搬数据，而是让 Tensor Core 与「非矩阵的 softmax」真正并行起来，并把 FP8 做准。

### 4.1 Hopper 给了什么，以及为什么还吃不满

- **TMA（Tensor Memory Accelerator）**：硬件异步搬运，一次拷贝整块，地址计算不占线程；
- **WGMMA**：warpgroup 级（4 个 warp 一组）异步矩阵乘，累加器在寄存器里，发出后不阻塞；
- **FP8 Tensor Core**：吞吐是 FP16 的两倍；
- **`setmaxnreg`**：允许在 producer / consumer 之间动态调整寄存器配额。

问题是 H100 的算力剪刀差更极端：SXM5 上 FP16 矩阵乘 989 TFLOPs/s，而特殊函数（指数）只有约 **3.9 TFLOPs/s**；head_dim=128 的 FP16 注意力里，指数运算理论上就能占掉矩阵乘周期的一半左右，FP8 下矩阵乘再翻倍、指数吞吐不变，矛盾更尖锐。如果 softmax 和 GEMM 串行执行，Tensor Core 就有一半时间在等。

### 4.2 三件套 + FP8

**① Producer / consumer warp specialization + TMA 环形缓冲**

- **producer warpgroup**（只需极少线程）专门用 TMA 把 Q 以及 K/V 按块搬进 shared memory 的 `s` 级环形缓冲；**consumer warpgroup** 专心算 WGMMA 和 softmax；buffer 空/满通过 signal/wait 协调；用 `setmaxnreg` 把寄存器从 producer 挪给 consumer；
- 数据搬运与计算重叠，TMA 延迟被藏在计算后面；MQA/GQA 下 K/V 只存一份、不复制；反向再加一个 **dQ-writer warp** 专门处理 `dQ` 的原子累加，避免争用拖住整个 CTA。

**② Ping-pong 调度（FP16 路径）**

- 两个 consumer warpgroup 处理同一块 Q 的两半；用 `bar.sync` 强制二者的 GEMM 错开：**一组在跑 softmax 时，另一组正好在发 WGMMA**，随后角色互换；
- 论文实测：FP16、d=128、seqlen 8192、非因果前向，从约 570 提到 **620–640 TFLOPs/s**（完整流水线在另一组配置下最高 661 TFLOPs/s）。

**③ WGMMA 与 softmax 的 warpgroup 内两阶段流水**

- softmax 依赖前一个 GEMM 的输出 S，后一个 GEMM 又依赖 softmax 输出的 P̃，天然串行；FA3 在寄存器里多留一块 `S_next` 缓冲，把 exp、行和、FP32→FP16 转换、O 重缩放和异步 WGMMA 交错排布，让它们重叠；
- 工程局限也写得很诚实：NVCC 会重排指令，需靠 SASS 分析确认实际是否重叠；三阶段流水线试过反而更差（SASS 显示只有第一个 WGMMA 与 softmax 重叠，且寄存器压力更大）。

**④ FP8 路径：分块量化 + 不相干处理（incoherent processing）**

- **分块量化**：Q、K、V 都按块量化到 FP8，每个块保留一个缩放标量（不是整个张量一个 scale）。Q 块 `B_r×d`、K/V 块 `B_c×d`；缩放可以融进 RoPE 等前置算子，几乎不额外花钱。工程上还要解决两个布局问题：V 在 WGMMA 需要 k-major 布局 → kernel 内用 `ldmatrix/stmatrix` 做块内转置；FP32 累加器与 FP8 操作数的寄存器布局不同 → 用字节置换对齐；
- **不相干处理**：量化前把 Q、K 同乘一个随机正交矩阵 `M`（`M = 随机 ±1 对角 × Hadamard 矩阵`）。因为 `M Mᵀ = I`，有 `(QM)(KM)ᵀ = QKᵀ`，**数学上不改变注意力**；但每个元素变成原来元素的随机加权和，大离群值被摊平，量化误差显著下降；Hadamard 乘法是 `O(d log d)`，还能和 RoPE 融合；
- 效果：在模拟 LLM 离群值的测试里，FP8 FA3 的相对误差 RMSE 约 **9.1×10⁻³**，基线 FP8 注意力 2.4×10⁻²，**误差低约 2.6×**。消融显示主要贡献来自不相干处理，分块量化贡献较小；两者缺一不可。

<div class="fig"><svg viewBox="0 0 680 312" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="FlashAttention-3 的 Hopper 异步流水线示意"><text x="20" y="24" font-size="14" font-weight="700" fill="var(--fg)">FA3：producer 用 TMA 喂数据，两个 consumer warpgroup 交替做 GEMM 与 softmax</text><rect x="20" y="36" width="12" height="12" rx="2" fill="#fdba74" stroke="#ea580c"></rect><text x="38" y="47" font-size="10.5" fill="var(--muted)">WGMMA（Tensor Core）</text><rect x="196" y="36" width="12" height="12" rx="2" fill="#93c5fd" stroke="#2563eb"></rect><text x="214" y="47" font-size="10.5" fill="var(--muted)">softmax / 重缩放（CUDA core）</text><rect x="420" y="36" width="12" height="12" rx="2" fill="#86efac" stroke="#16a34a"></rect><text x="438" y="47" font-size="10.5" fill="var(--muted)">TMA 搬运（异步）</text><text x="18" y="86" font-size="10.5" fill="var(--fg)">Producer WG</text><text x="18" y="100" font-size="9.5" fill="var(--muted)">TMA → s 级环缓冲</text><text x="18" y="140" font-size="10.5" fill="var(--fg)">Consumer WG0</text><text x="18" y="188" font-size="10.5" fill="var(--fg)">Consumer WG1</text><text x="18" y="242" font-size="10.5" fill="var(--fg)">Tensor Core</text><text x="18" y="256" font-size="9.5" fill="var(--muted)">是否忙碌</text><g stroke="#e5e7eb" stroke-width="1"><line x1="130" y1="56" x2="130" y2="270"></line><line x1="196" y1="56" x2="196" y2="270"></line><line x1="262" y1="56" x2="262" y2="270"></line><line x1="328" y1="56" x2="328" y2="270"></line><line x1="394" y1="56" x2="394" y2="270"></line><line x1="460" y1="56" x2="460" y2="270"></line><line x1="526" y1="56" x2="526" y2="270"></line><line x1="592" y1="56" x2="592" y2="270"></line><line x1="658" y1="56" x2="658" y2="270"></line></g><rect x="130" y="64" width="66" height="24" rx="4" fill="#86efac" stroke="#16a34a"></rect><text x="163" y="80" text-anchor="middle" font-size="9.5" fill="#14532d">TMA Q</text><rect x="196" y="64" width="132" height="24" rx="4" fill="#bbf7d0" stroke="#16a34a"></rect><text x="262" y="80" text-anchor="middle" font-size="9.5" fill="#14532d">TMA K/V · stage 0</text><rect x="328" y="64" width="132" height="24" rx="4" fill="#bbf7d0" stroke="#16a34a"></rect><text x="394" y="80" text-anchor="middle" font-size="9.5" fill="#14532d">TMA K/V · stage 1</text><rect x="460" y="64" width="132" height="24" rx="4" fill="#bbf7d0" stroke="#16a34a"></rect><text x="526" y="80" text-anchor="middle" font-size="9.5" fill="#14532d">TMA K/V · stage 2</text><rect x="592" y="64" width="66" height="24" rx="4" fill="#bbf7d0" stroke="#16a34a"></rect><text x="625" y="80" text-anchor="middle" font-size="9.5" fill="#14532d">stage 3</text><rect x="130" y="114" width="66" height="30" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="163" y="133" text-anchor="middle" font-size="9.5" fill="#7c2d12">QKᵀ</text><rect x="196" y="114" width="66" height="30" rx="4" fill="#93c5fd" stroke="#2563eb"></rect><text x="229" y="133" text-anchor="middle" font-size="9.5" fill="#1e3a8a">softmax</text><rect x="262" y="114" width="66" height="30" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="295" y="133" text-anchor="middle" font-size="9.5" fill="#7c2d12">PV</text><rect x="328" y="114" width="66" height="30" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="361" y="133" text-anchor="middle" font-size="9.5" fill="#7c2d12">QKᵀ</text><rect x="394" y="114" width="66" height="30" rx="4" fill="#93c5fd" stroke="#2563eb"></rect><text x="427" y="133" text-anchor="middle" font-size="9.5" fill="#1e3a8a">softmax</text><rect x="460" y="114" width="66" height="30" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="493" y="133" text-anchor="middle" font-size="9.5" fill="#7c2d12">PV</text><rect x="526" y="114" width="66" height="30" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="559" y="133" text-anchor="middle" font-size="9.5" fill="#7c2d12">QKᵀ</text><rect x="592" y="114" width="66" height="30" rx="4" fill="#93c5fd" stroke="#2563eb"></rect><text x="625" y="133" text-anchor="middle" font-size="9.5" fill="#1e3a8a">softmax</text><rect x="130" y="160" width="66" height="30" rx="4" fill="#93c5fd" stroke="#2563eb"></rect><text x="163" y="179" text-anchor="middle" font-size="9.5" fill="#1e3a8a">softmax</text><rect x="196" y="160" width="66" height="30" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="229" y="179" text-anchor="middle" font-size="9.5" fill="#7c2d12">PV</text><rect x="262" y="160" width="66" height="30" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="295" y="179" text-anchor="middle" font-size="9.5" fill="#7c2d12">QKᵀ</text><rect x="328" y="160" width="66" height="30" rx="4" fill="#93c5fd" stroke="#2563eb"></rect><text x="361" y="179" text-anchor="middle" font-size="9.5" fill="#1e3a8a">softmax</text><rect x="394" y="160" width="66" height="30" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="427" y="179" text-anchor="middle" font-size="9.5" fill="#7c2d12">PV</text><rect x="460" y="160" width="66" height="30" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="493" y="179" text-anchor="middle" font-size="9.5" fill="#7c2d12">QKᵀ</text><rect x="526" y="160" width="66" height="30" rx="4" fill="#93c5fd" stroke="#2563eb"></rect><text x="559" y="179" text-anchor="middle" font-size="9.5" fill="#1e3a8a">softmax</text><rect x="592" y="160" width="66" height="30" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="625" y="179" text-anchor="middle" font-size="9.5" fill="#7c2d12">PV</text><rect x="130" y="216" width="528" height="20" rx="4" fill="#fdba74" stroke="#ea580c"></rect><text x="394" y="230" text-anchor="middle" font-size="10" fill="#7c2d12">任一时刻至少有一组在发 WGMMA：Tensor Core 不等 softmax</text><text x="20" y="284" font-size="10" fill="var(--muted)">注：为示意画的理想交替；论文指出实际调度受寄存器压力与 NVCC 指令重排影响，并不如示意图整齐（需 SASS 级验证）。</text><text x="20" y="302" font-size="10.5" fill="var(--fg)">FP8 另加：Q/K/V 分块各一个 scale；Q、K 同乘随机正交 Hadamard（M·Mᵀ = I，结果不变）把 outlier 摊平。</text></svg><p class="cap">图 4：FA3 的 Hopper 流水线。producer warpgroup 只负责 TMA 搬运；两个 consumer warpgroup 错峰执行，橙色的 WGMMA 与蓝色的 softmax 交替重叠，让 Tensor Core 在 softmax 期间也不空转。</p></div>

### 4.3 成绩与边界

- H100 上相对 FA2：前向 **1.5–2.0×**、反向 1.5–1.75×；
- FP16 前向最高 **740 TFLOPs/s（约 75% 利用率）**；FP8 接近 **1.2 PFLOPs/s**；
- FP8 误差：相对基线 FP8 注意力降低约 **2.6×**；
- 边界也很明确：
  - **Hopper 专用**（依赖 TMA/WGMMA），Ampere 等老卡仍以 FA2 为最优；Blackwell 之后是另一条路线（FA4，站内 `tr3` 已跟踪到 vLLM 在 SM100 上的适配）；
  - **FP8 + 因果掩码在 head_dim 128/256 时落后 cuDNN**（论文脚注：FP8 路径尚未做 persistent kernel 与负载均衡；head_dim 64 时领先）。不要把 1.2 PFLOPs 当成所有形状都能拿到；
  - FP8 的精度收益依赖「分块量化 + 不相干处理」组合，且需要模拟真实离群值分布来验证，不能只看标准正态输入上的误差。

## 5. 一张表看懂 1 → 2 → 3

| 代际 | 目标硬件 | 当时的新瓶颈 | 核心手段 | 关键结果（论文口径） | 局限 / 边界 |
|---|---|---|---|---|---|
| **FA1**（2022, arXiv:2205.14135） | Ampere（A100） | 标准注意力物化 N×N 矩阵，卡在 HBM IO | 分块 tiling；在线 softmax；反向重计算（只存 O 与 LSE） | 相对优化基线 2–4×、显存 5–20× 节省；GPT-2 3×、LRA 2.4×；显存 O(N) | 仅跑到 A100 峰值 25–40%（FA2 论文实测）；并行度与 warp 分工差 |
| **FA2**（2023, arXiv:2307.08691） | Ampere A100 为主（也支持 H100，但没吃新单元） | 并行度不够（网格只有 batch×heads）+ non-matmul FLOPs 贵 + split-K 同步 | 延迟重缩放；反向只存 LSE；网格加 Q 行块维（序列并行）；warp 切 Q 不切 K/V；因果跳块 | 相对 FA1 约 2×；A100 峰值 50–73%（前向最高 73%、反向 63%，最高约 230 TFLOPs/s）；端到端 225 TFLOPs/s（72% MFU） | 到 H100 上利用率仅约 35%：TMA/WGMMA/FP8 没用上 |
| **FA3**（2024, arXiv:2407.08608） | Hopper（H100/H200） | Tensor Core 等 softmax；FP8 需要低误差方案 | TMA + WGMMA；producer/consumer warp specialization；ping-pong 交错两 WG；2 阶段 GEMM–softmax 流水；FP8 分块量化 + Hadamard 不相干处理 | H100 FP16 1.5–2.0× vs FA2，最高 740 TFLOPs/s（75%）；FP8 近 1.2 PFLOPs/s；FP8 误差较基线低 2.6× | Hopper 专用；FP8 因果 + head_dim 128/256 落后 cuDNN；依赖寄存器/编译器条件，调优复杂 |

> **横向读表的口径提醒**：三代数字来自各自论文、各自硬件与形状（head_dim、序列长度、因果/非因果、FP16/FP8），不能直接拼成一个「FA3 比 FA1 快 6×」的结论。FA1 的 2–4× 是相对当时优化过的基线；FA3 的 1.5–2× 是相对 FA2。取数时先问：什么硬件、什么 seqlen、kernel 级还是端到端。

## 6. 工程视角：怎么选、怎么读这些数字

- **按硬件代际选**：Ampere 及更早 → FA2；Hopper → FA3（FP16 路径或 FP8 路径）；Blackwell → FA4。vLLM / SGLang 把注意力后端抽象成可切换的 backend，推理引擎侧的结构见 [`fw2`](../fw2-vllm-internals)。
- **按负载形状选**：FA1–3 的主战场是**训练与长上下文 prefill**（大量 Q 行 × 长 K/V）。decode 阶段 `seqlen_q = 1` 时分块算法退化，属于另一条线——Flash-Decoding（split-KV）、PagedAttention、GQA/MLA 的舞台（见 [`mm5`](../mm5-efficiency-frontier) 的注意力五件套、[`sys9`](../sys9-kv-cache-fundamentals-optimization) 的 KV Cache 全景）。
- **它省的是「中间矩阵的 IO」，不是 KV Cache**：FA 去掉的是 N×N 的 S/P 物化，让长上下文训练能开更大 batch；推理时的 KV Cache 显存由 GQA/MLA/量化/分层缓存解决（[`sys15`](../sys15-deepseek-kv-cache-compression)、[`qt5`](../qt5-kv-cache-fp4)）。
- **对自研 / 国产算子的启示**：FA 三代其实是同一套方法论的三个层次——先对齐**存储层级**（FA1：片上 vs 片外），再对齐**线程组织**（FA2：SM / thread block / warp 的负载与通信），最后对齐**专用异步单元**（FA3：TMA、WGMMA 与低精度 Tensor Core）。这个「算法 → 内存层级 → 线程组织 → 硬件专用单元」的映射顺序，同样适用于昇腾等架构：站内 [`op3`](../op3-eagleqbsa) 里 EagleQBSA 在 Cube/Vector 上的改造就是同一逻辑的另一种写法。

## 7. 站内串联与参考

**站内串联**

- 注意力全景与「五件套」→ [`mm5-efficiency-frontier`](../mm5-efficiency-frontier)（把 FlashAttention 放回 RoPE / GQA / MLA / RMSNorm 的坐标系里）
- 分页注意力与推理引擎后端 → [`fw2-vllm-internals`](../fw2-vllm-internals)、[`fw7-cuda-graph`](../fw7-cuda-graph)（注意力后端与 CUDA Graph 的兼容性）
- KV Cache 压缩与分层 → [`sys9-kv-cache-fundamentals-optimization`](../sys9-kv-cache-fundamentals-optimization)、[`sys15-deepseek-kv-cache-compression`](../sys15-deepseek-kv-cache-compression)
- 低精度格式地基 → [`qt8-fp8-e4m3-e5m2`](../qt8-fp8-e4m3-e5m2)（E4M3 / E5M2 的位分配，FA3 FP8 的格式前提）
- 昇腾上的注意力算子改造 → [`op3-eagleqbsa`](../op3-eagleqbsa)（量化×稀疏联合注意力）
- 上游跟踪中的 FA4（Blackwell）→ [`tr3-vllm-sglang-20260811`](../tr3-vllm-sglang-20260811)

**参考**

- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. <a href="https://arxiv.org/abs/2205.14135">arXiv:2205.14135</a>（2022）
- Tri Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. <a href="https://arxiv.org/abs/2307.08691">arXiv:2307.08691</a>（2023）
- Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. <a href="https://arxiv.org/abs/2407.08608">arXiv:2407.08608</a>（2024）

<div class="keybox">
<strong>一句话收束：</strong>FA1 的洞见是「注意力慢在搬，不在算」，于是把 N×N 关进 SRAM；FA2 发现「省了搬之后，SM 与 warp 还没排满」，于是重排并行与分工；FA3 看到「Hopper 有了异步搬运、异步矩阵乘和 FP8，但软件没喂上」，于是用 warp specialization + ping-pong + 不相干处理把硬件榨到 75%。三代共同的方法论只有一句：<strong>先问瓶颈在哪个硬件层级，再决定改算法、改分工还是改精度。</strong>
</div>
