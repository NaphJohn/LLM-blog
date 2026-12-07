---
title: 强化学习训练手记（二）：CISPO——裁剪重要性采样权重，而不是裁剪 token
description: CISPO（Clipped Importance Sampling Policy Optimization）是 MiniMax 在 M1 论文提出的 RL 算法，专治 PPO / GRPO 的一个隐性缺陷：长推理链里那些低概率但关键的转折词（However / Wait / 然而）会让策略比率 r_t 爆炸，被 clip 机制裁掉后永久失去梯度，模型学不会「反思」。CISPO 改裁重要性采样权重本身（限制标量 ρ 的上限）而非 token 更新，保留所有 token 的梯度贡献。官方实测：Qwen2.5-32B 上优于 GRPO / DAPO、约 2× 加速，DAPO 级性能只用一半训练时间；M4 延续 CISPO 保障大规模训练稳定性。本文讲清改动的量、目标函数对比、关键 token 机制、FP32 精度修复，并与 rl1 的 GRPO 公式、fa12 的 MOPD 训练体系串起来。
pubDate: 2026-12-04
series: 强化学习训练手记
lang: zh
altLang: en
altHref: /en/blog/rl2-cispo
layout: ../../layouts/BlogPost.astro
---

## 0. 一句话定位

**CISPO（Clipped Importance Sampling Policy Optimization，裁剪重要性采样权重的策略优化）** 是 MiniMax 在 M1 论文（2025）里提出的强化学习算法。它的改动只有一个点，但正好戳在 PPO / GRPO 的命门上：

> PPO / GRPO 裁剪的是「策略更新幅度」，结果把长推理链里那些**低概率但关键**的转折词（However、Wait、Recheck、Aha；中文的「然而」「重新检查」「啊哈」）的梯度给裁没了；CISPO 改裁**重要性采样权重本身**，保留所有 token 的梯度贡献，同时限制梯度不爆炸。

一句话：**别裁「该不该学这个 token」，只裁「这个 token 的梯度权重大不大」。**

它和 rl1 讲的 GRPO 是同一张地图上的相邻两格——GRPO 删掉了 Critic（用组内相对优劣当优势），CISPO 则在「要不要留这个 token 的梯度」上做了修正。两者可以叠加。

## 1. 问题：PPO / GRPO 的 clip 把关键 token 的梯度裁没了

先回顾 rl1 里 PPO 的核心。PPO 的目标是限制「一次更新别走太远」，做法是对策略比率 `r_t = π_θ(a_t|s_t) / π_old(a_t|s_t)` 做 clip：

```text
L_CLIP = E[ min( r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t ) ]
```

GRPO 保留了同一个 clip 结构，只是把优势 `A_t` 换成组内标准化（`A_i = (r_i - mean)/std`），删掉 Critic。**但 clip 的对象没变：还是那个策略比率 `r_t`。**

问题就出在这里。RL 训练（尤其是复现 R1-Zero / DAPO 那套长链推理 RL）时，MiniMax 观察到一个现象：

- 长推理链条的「价值」高度集中在少数**转折 token**上——`However`、`Wait`、`Recheck`、`Aha`，这些词标志着模型正在「反思 / 纠错 / 换思路」；
- 但这些词在旧策略 `π_old` 里**概率很低**（模型一开始不擅长反思）；
- 当新策略 `π_θ` 想提高它们概率时，`r_t = π_θ / π_old` 会变得**很大**；
- 于是 `clip(r_t, 1-eps, 1+eps)` 把它们裁掉，`min(...)` 又选了 clip 后的那个更小的值 → **这些 token 的梯度贡献直接归零**。

更糟的是：**一旦被 clip，这个 token 就「永远」失去梯度**——它概率提不上来，`r_t` 就一直很大，下一轮继续被 clip。一个死循环。模型于是学不会「说 However」，也就是学不会真正的推理转折。

<div class="fig">
<svg viewBox="0 0 680 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="GRPO 裁剪策略比率导致关键 token 失去梯度，CISPO 改裁重要性采样权重保留梯度">
  <defs>
    <marker id="cispoa" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">同一批「转折词」，两种裁剪对象，两种结局</text>

  <rect x="30" y="46" width="300" height="218" rx="12" fill="#FBEAF0" stroke="#993556" stroke-width="1.2"/>
  <text x="180" y="68" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#72243E">PPO / GRPO：裁「策略比率」r_t</text>
  <text x="180" y="92" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">clip(r_t, 1-ε, 1+ε) 截断更新幅度</text>
  <text x="180" y="118" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">低概率关键词 r_t 很大 → 被裁掉</text>
  <rect x="60" y="136" width="240" height="54" rx="8" fill="#F5CDDC" stroke="#993556" stroke-width="1.2"/>
  <text x="180" y="156" text-anchor="middle" dominant-baseline="central" font-size="11" font-weight="700" fill="#72243E">However / Wait / 然而 · 梯度归零</text>
  <text x="180" y="174" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#993556">下一轮继续被裁 → 永远学不会转折</text>
  <rect x="60" y="202" width="240" height="44" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="180" y="224" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#444441">副作用：反思 / 纠错能力学不出来</text>

  <rect x="350" y="46" width="300" height="218" rx="12" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="500" y="68" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">CISPO：裁「重要性采样权重」ρ</text>
  <text x="500" y="92" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">只对 IS 权重的标量上限做裁剪</text>
  <text x="500" y="118" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">token 更新本身不再被整体截断</text>
  <rect x="380" y="136" width="240" height="54" rx="8" fill="#9FE1CB" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="500" y="156" text-anchor="middle" dominant-baseline="central" font-size="11" font-weight="700" fill="#085041">However / Wait / 然而 · 梯度保留</text>
  <text x="500" y="174" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">幅度受控，但贡献不清零</text>
  <rect x="380" y="202" width="240" height="44" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="500" y="224" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#444441">结果：反思能力学得出来，训练更快</text>
</svg>
<p class="cap">图 1：同一批低概率转折词，GRPO 裁「策略比率」导致梯度归零、模型学不会反思；CISPO 改裁「重要性采样权重」的标量上限，保留梯度、幅度受控。</p>
</div>

## 2. CISPO 的解法：把 clip 挪到「重要性采样权重」上

CISPO 的改动可以一句话概括：**clip 的对象，从「策略更新 / 策略比率」换成「重要性采样权重」这个标量本身。**

官方（M2.1 技术分享）把它讲得很直白——CISPO 的目标函数「和 REINFORCE 非常相似」，本质上就是一个 **off-policy 场景下做了重要性采样修正的 REINFORCE**：

```text
L_REINFORCE = -E[ ρ_t * A_t ]            # ρ_t = π_θ / π_old 是重要性采样权重（标量）
L_CISPO     = -E[ clip(ρ_t, upper) * A_t ]   # 只对 ρ_t 的「上限」做裁剪
```

关键差异在两点：

1. **PPO / GRPO 的 clip 包在 `min` 里、作用于「策略比率 × 优势」整个乘积**，本质是「截断这个 token 的更新」；一旦命中上界，token 的梯度贡献直接归零；
2. **CISPO 的 clip 只作用于 `ρ_t` 这个标量**，把它的**上限**压住（不让梯度爆炸），但**不把梯度归零**——低概率关键 token 依然保留一份（被压小的）梯度，得以缓慢地把概率提上来。

所以「裁剪」这个词在两个算法里的对象完全不同：PPO 裁的是「更新」，CISPO 裁的是「权重」。

### 精确目标函数：把 clip 放在 stop-gradient 里

上面那两行是「改动落在哪个量上」的示意式。把 M1 论文给出的精确形式写出来，结构分歧会清楚得多：

```text
                    1        ⌈                                    ⌉
J_CISPO(θ) = E[ ───────── · Σ ⌊ sg[ min(r_{i,t}(θ), c) ] · A_{i,t} · log π_θ(y_{i,t} | x, y_{i,<t}) ⌋ ]
                 Σ_i |y_i|   i  t

  其中  r_{i,t}(θ) = π_θ(y_{i,t} | x, y_{i,<t}) / π_old(y_{i,t} | x, y_{i,<t})   ← 重要性采样权重
        sg[·]      = stop-gradient（前向取值、反向不回传）
        c          = 裁剪常数（上界）
        Σ_i |y_i|  = 组内所有回复的有效 token 总数
```

把这个式子拆成三个设计点，每一个都对应 PPO / GRPO 的一处不同：

| 设计点 | PPO / GRPO | CISPO | 后果 |
|---|---|---|---|
| **clip 的对象** | `min(r·A, clip(r, 1-ε, 1+ε)·A)` —— 裁整个乘积 | 只裁 `r` 本身，且 `sg` 挡住反向 | 梯度**不被归零**，只被限幅 |
| **梯度从哪来** | 乘在 `r` 上，被 clip 后归零 | 乘在 `log π_θ` 上，`r` 退化为常数权重 | 关键 token 始终有梯度 |
| **归一化分母** | 按 token 数或按序列平均 | 除以「组内**有效 token 总数**」 | 消掉长/短轨迹的偏置 |

**第一点：`sg` 是整件事的枢纽。** 注意 CISPO 的梯度是对 `log π_θ` 求的——`sg[min(r, c)]` 在反向时被当作一个**常数权重**，不参与求导。于是：

- 当 `r_{i,t} ≤ c`（正常 token）：权重就是 `r_{i,t}`，等价于标准 REINFORCE 的重要性采样修正，无偏；
- 当 `r_{i,t} > c`（低概率但关键的转折词）：权重被削到 `c`，**梯度变小但不为零**。

对比 PPO：命中上界时 `min` 选出 `clip(r)·A` 这一项，而它对 θ 的导数在 `r` 被截断的区间里恒为 0——**梯度彻底消失**。两者之间不是「多裁一点」和「少裁一点」的差别，而是**「有梯度」和「没梯度」**的差别。这就是为什么 CISPO 能学会「However」，GRPO 学不会。

**第二点：为什么必须用 `Σ_i |y_i|` 归一化。** 如果按「每条轨迹平均」再加权，长轨迹里每个 token 的权重会被稀释、短轨迹里被放大——那么在长度分布剧烈变化的 RL 早期（模型还在学怎么把 CoT 写长），梯度尺度会剧烈抖动。除以组内**有效 token 总数**，等于让每个 token 的贡献在 batch 内可加、可比，与轨迹长短无关。这个细节在 GRPO 的「按序列平均」下是缺失的。

**第三点：只有上界 `c`，没有下界 `1-ε`。** PPO 是双侧裁剪（`1-ε` 到 `1+ε`），因为它要限制「这一步别走太远」。CISPO 只需压住上界——**下界对应的场景是「新策略大幅降低了某 token 的概率」，那本来就是梯度该往反方向推的合法情形，不需要裁。** 这也是它能写成 REINFORCE 形式的原因：单侧限幅不破坏重要性采样的无偏性方向。

> 口径提醒：上式按 M1 论文的目标函数结构整理，符号做了统一以便与 rl1 的 GRPO 公式对照；论文里可能还带 KL / 熵正则项与长度归一化的具体实现细节。本文的重点是**结构分歧点**（clip 的对象、sg 的位置、归一化的分母），不是逐字符复刻原文。

## 3. 关键 token 为什么会「永久失去梯度」

这是 CISPO 最值得记住的机理，用一个因果链说清：

```text
旧策略里「However」概率很低
        ↓
新策略想提高它 → r_t = π_θ / π_old 很大
        ↓
PPO/GRPO 的 clip(r_t, 1-ε, 1+ε) 把它截断 → min() 取 clip 后的值
        ↓
这个 token 的梯度贡献 = 0
        ↓
概率永远提不上来 → r_t 永远很大 → 下一轮继续被裁（死循环）
        ↓
模型学不会「转折 / 反思」，长链推理能力被卡住
```

CISPO 把这个死循环从「clip 更新」这一环剪断：`ρ_t` 上界被压住，但梯度不为零，关键 token 得以缓慢累积梯度、逐步提升概率。

## 4. 配套修复：FP32 精度

CISPO 之外，M1 论文里还有一个容易被人忽略、但在工程上很关键的配套点：**LM head 需要升级到 FP32。**

原因直接：CISPO 保留了那些低概率 token 的梯度，而这些 token 恰好在**概率分布的极低尾部**。低概率区间的数值精度本来就差（FP16/BF16 在接近 0 的概率上舍入误差大），一旦还要对它们做重要性采样修正、保留梯度，数值误差会被放大，导致训练不稳。把 LM head 提到 FP32，就是给「保留低概率 token 梯度」这件事补上数值地基。

这跟 CISPO 是一体的：**算法上「保梯度」，数值上也得「保得住精度」**，否则保下来的梯度是噪声。

## 5. 实测数据（官方口径）

| 项目 | 数据 |
|---|---|
| 对比基线 | Qwen2.5-32B，同训练步数下 CISPO 显著优于 GRPO / DAPO |
| 训练加速 | 约 **2×**（达到 DAPO 级性能只需其一半训练时间） |
| AIME 收敛 | 收敛速度约为 DAPO 的 **2 倍** |
| M1 整个 RL 阶段 | 512×H800 × 3 周，成本 **$534,700**（比预期低一个数量级） |

这些数字里最值得注意的是 M1 那条：**「更好的 RL 算法」直接翻译成了「更少的卡 × 更短的周期 × 更低的钱」。** 这正是 M4 报告里那句「推理效率与训练效率同样重要」在训练侧的同义反复——RL 算法省下的每一步，都是实打实的算力。

## 6. 与 M4 的关系：CISPO 是「更新器」，MOPD 是「合并器」

在刚写的 fa12（MiniMax M4）里，CISPO 和 MOPD 是两个不同层面的东西，放在一起看才完整：

- **CISPO** 是**单个模型训练时用的更新算法**：负责「在 28 个领域专家各自做 RL 时，保证每一步更新稳定、正确、不丢关键 token 梯度」；
- **MOPD** 是**多个模型之间的蒸馏合并策略**：负责「把 28 个训好的领域专家，用多教师在线策略蒸馏合并进一个统一的 M4」。

M4 报告明确说「延续使用 CISPO 保证大规模训练稳定性和正确性」——也就是说 M4 的训练体系是：**CISPO 负责每个专家的『单点训练』，MOPD 负责 28 个专家的『多点合并』，RL 算力投入达预训练的 20% 并计划提到 50%。**

<div class="fig">
<svg viewBox="0 0 680 240" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="CISPO 与 MOPD 在 M4 RL 训练体系中的分工">
  <defs>
    <marker id="cispob" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="26" font-size="15" font-weight="700" fill="#1a1a1a">M4 的 RL 训练体系：CISPO 管「单点」，MOPD 管「合并」</text>

  <rect x="40" y="52" width="280" height="120" rx="12" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.2"/>
  <text x="180" y="76" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#085041">CISPO · 更新器</text>
  <text x="180" y="98" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">每个领域专家做 RL 时</text>
  <text x="180" y="116" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">裁 IS 权重保关键 token 梯度</text>
  <text x="180" y="134" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">保证单点更新稳定、正确</text>
  <text x="180" y="152" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#0F6E56">× 28 个领域专家</text>

  <rect x="360" y="52" width="280" height="120" rx="12" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.2"/>
  <text x="500" y="76" text-anchor="middle" dominant-baseline="central" font-size="13" font-weight="700" fill="#3C3489">MOPD · 合并器</text>
  <text x="500" y="98" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">多教师在线策略蒸馏</text>
  <text x="500" y="116" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">把 28 个专家能力合并</text>
  <text x="500" y="134" text-anchor="middle" dominant-baseline="central" font-size="11" fill="#3C3489">进一个统一的 M4</text>

  <line x1="320" y1="112" x2="360" y2="112" stroke="#888780" stroke-width="1.5" marker-end="url(#cispob)"/>
  <text x="340" y="100" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#6b7280">训好 →</text>

  <rect x="40" y="188" width="600" height="34" rx="8" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.2"/>
  <text x="340" y="206" text-anchor="middle" dominant-baseline="central" font-size="12" font-weight="700" fill="#633806">RL 算力 = 预训练的 20%（计划提到 50%），Posttrain Bench v1.2 = 38.2</text>
</svg>
<p class="cap">图 2：M4 的 RL 训练体系里，CISPO 是「单点更新器」（28 个专家各自训练时用），MOPD 是「多点合并器」（把 28 个专家蒸馏成一个）。</p>
</div>

## 7. 与系列文章的衔接

- **rl1（分布式 RL 训练）**：本文是它的算法续篇——rl1 讲「把 rollout 和训练拆开的工程」，本文讲「训练那一步里 clip 该裁哪个量」。rl1 的 GRPO 公式（组内标准化优势 + clip 策略比率）正是 CISPO 的对比基线。
- **fa12（MiniMax M4）**：CISPO 是 M4 明确延续的 RL 算法，与 MOPD（多教师蒸馏）、28 领域专家、RL 算力 20% 一起构成 M4 的训练体系。
- **fa4（DeepSeek V4）**：V4 的 CANN-GRPO 走的是「把 KL 校正与奖励建模融进单次前向」的工程路线，与 CISPO 的「裁 IS 权重」是同一个问题（RL 长链训练）的两种解法，可对照。
- **sys4（知识蒸馏）**：MOPD 的多教师在线蒸馏，其「教师」侧就是 28 个用 CISPO 训出来的领域专家。

> 下一篇可回到训练侧的另一块：把 MOPD 的「多教师在线策略蒸馏」拆开——on-policy 与 off-policy 蒸馏的差异、为什么多教师能合并、以及它和 sys4 单教师蒸馏的区别（rl3）。
