---
title: 多模态解码手记（七）：MiniMax H3 的 Context IR——把「提示词工程」变成编译器问题
description: 接在（六）视频生成架构之后，拆 MiniMax H3 最容易被跳过、却最决定成片质量的一层：H3-Context-IR。它把自由形态的多模态输入（文本/图/视频/音频）编译成 H3-Base 能直接执行的结构化「上下文中间表示」（Context Intermediate Representation），三个字段——integrated_multimodal_description / overall_soundscape / non_diegetic_music——切开的正是「画面+同期声 / 环境音 / 观众才听得到的配乐」这三件在物理上就不同的事。本文讲清 IR 从编译器借来的含义、三模块流水线（Context-IR → H3-Base 768p → Regenerate-2K）、33B 稠密单流 Omni Transformer 的工程细节（f16t4d24 VAE / 40Hz 音频 latent / MM-RoPE / 13B AdaLN 可剪枝）、以及为什么 2K 用 in-context 重生成而不是超分。
pubDate: 2026-12-07
series: 多模态解码手记
lang: zh
altLang: en
altHref: /en/blog/mm7-minimax-h3-context-ir
layout: ../../layouts/BlogPost.astro
---

## 0. 为什么 H3 要单开一章

（六）拆的是「视频模型怎么搭」——MAGI-2 的单流 vs Seedance 2.5 的双分支，焦点在**模型本体**。

H3 让人意外的地方在于：它的模型本体反而是这几家里最简单的。33B **稠密**单流 Transformer，attention 层和 FFN 层里没有任何模态专属结构，模态相关性只出现在输入/输出层和 AdaLN 分支。在一个所有人都在堆 MoE、堆双分支的时代，这几乎是反潮流的极简。

那么它的能力从哪来？官方 README 把系统拆成三个模块，第一个模块就回答了这个问题：

> **H3-Context-IR**：随着输入内容日益复杂，我们构建了一个专用系统，用于深入理解和优化输入的多模态指令，并将其转换为 H3 易于理解的形式——上下文中间表示（Context Intermediate Representation），以供生成使用。

**H3 的核心工程创新不在模型里，在模型前面。** 它把「用户随手扔进来的一堆图、视频、音频、几句话」和「模型能高效执行的结构化指令」之间的那道鸿沟，显式地做成了一个独立系统。这道鸿沟过去是靠「提示词工程」用人力填的——写提示词的人实际上在干编译器的活，只是没人这么叫它。

这一章就把这层拆开。顺带把 H3-Base 和 Regenerate-2K 的工程细节讲清，因为它们和 Context IR 是同一套设计哲学的延伸。

## 1. 三模块流水线

官方定义非常干净，一条三段式流水线：

<div class="fig">
<svg viewBox="0 0 680 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MiniMax H3 的三模块流水线：Context-IR 到 H3-Base 768p 再到 Regenerate-2K">
  <defs>
    <marker id="h3a" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#4b5563"/>
    </marker>
  </defs>
  <text x="20" y="24" font-size="15" font-weight="700" fill="#1a1a1a">MiniMax H3：三段式流水线，第一段不在模型里</text>

  <rect x="20" y="48" width="180" height="56" rx="8" fill="#F1EFE8" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="110" y="70" text-anchor="middle" dominant-baseline="central" font-size="12" font-weight="700" fill="#444441">自由形态输入</text>
  <text x="110" y="90" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#5F5E5A">文本 / ≤9 图 / ≤3 视频 / ≤3 音频</text>

  <line x1="204" y1="76" x2="228" y2="76" stroke="#888780" stroke-width="1.5" marker-end="url(#h3a)"/>

  <rect x="232" y="40" width="196" height="72" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.6"/>
  <text x="330" y="62" text-anchor="middle" dominant-baseline="central" font-size="12.5" font-weight="700" fill="#3C3489">① H3-Context-IR</text>
  <text x="330" y="82" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#3C3489">托管式预处理与编排（未开源）</text>
  <text x="330" y="100" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#534AB7">解析 → 关联 → 序列化为 IR</text>

  <line x1="432" y1="76" x2="456" y2="76" stroke="#888780" stroke-width="1.5" marker-end="url(#h3a)"/>

  <rect x="460" y="40" width="200" height="72" rx="10" fill="#E1F5EE" stroke="#0F6E56" stroke-width="1.6"/>
  <text x="560" y="62" text-anchor="middle" dominant-baseline="central" font-size="12.5" font-weight="700" fill="#085041">② H3-Base</text>
  <text x="560" y="82" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#0F6E56">33B 稠密单流 Omni Transformer</text>
  <text x="560" y="100" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#0F6E56">联合生成音频 + 视频 @ 768p</text>

  <path d="M560 116 L560 140" fill="none" stroke="#888780" stroke-width="1.5" marker-end="url(#h3a)"/>

  <rect x="460" y="144" width="200" height="72" rx="10" fill="#B5D4F4" stroke="#185FA5" stroke-width="1.6"/>
  <text x="560" y="166" text-anchor="middle" dominant-baseline="central" font-size="12.5" font-weight="700" fill="#0C447C">③ H3-Regenerate-2K</text>
  <text x="560" y="186" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#0C447C">768p 结果 + 原始上下文</text>
  <text x="560" y="204" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#185FA5">重新喂回 H3 → 2K 再生（非超分）</text>

  <rect x="20" y="140" width="404" height="76" rx="10" fill="#FAEEDA" stroke="#854F0B" stroke-width="1.2"/>
  <text x="222" y="162" text-anchor="middle" dominant-baseline="central" font-size="11.5" font-weight="700" fill="#633806">为什么要单独一个模块？</text>
  <text x="222" y="182" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#854F0B">Context-IR 依赖多阶段工作流 + 多个托管模型与服务</text>
  <text x="222" y="200" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#854F0B">→ 官方明确表示「不包含在本次开源发布中」，只给 API</text>

  <rect x="20" y="236" width="640" height="48" rx="8" fill="#FBEAF0" stroke="#993556" stroke-width="1.2"/>
  <text x="340" y="252" text-anchor="middle" dominant-baseline="central" font-size="11" font-weight="700" fill="#72243E">输出规格：4–15 秒 · 短边默认 768px（2K 需经③）· 24 FPS · 32 kHz 立体声 · 11 种对话语言</text>
  <text x="340" y="270" text-anchor="middle" dominant-baseline="central" font-size="10" fill="#993556">开源的是 ② 的权重（含 H3-VisualVAE / H3-AudioVAE / H3-Encoder），① 只给 API，③ 依赖 ② 本体</text>
</svg>
<p class="cap">图 1：H3 的三段式流水线。① 负责「理解与编排」，把自由形态的多模态输入编译成上下文中间表示（IR）；② 用 33B 稠密单流 Omni Transformer 联合生成 768p 音视频；③ 把 768p 结果连同原始上下文一起送回模型，以 in-context 方式再生 2K。① 因依赖多个托管模型与服务而未开源。</p>
</div>

三个模块的分工可以一句话概括：**① 是编译器，② 是执行器，③ 是「以同一个执行器跑第二遍、用更细的坐标系」。**

这个划分里最反直觉的是 ③。行业内做高分辨率的常规做法是接一个独立的超分模块——先在低分辨率生成，再用另一个模型把像素「猜」上去。H3 不用这条路，官方给的理由也很直接：让底座模型以 in-context 方式重新生成自己的低分辨率结果，能最大化复用 H3 本体已经学到的生成能力，同时把**原始多模态上下文**一并带入高分辨率生成——于是超分只能靠「猜」的信息（小字号文字、精细纹理），在重生成里是**有据可依**的。

换句话说：**分辨率提升被当成一种「任务泛化」吸收了，而不是外挂一个专用模型。**

## 2. IR 这个词是从编译器借来的

「上下文中间表示」这个命名不是修辞。它精确对应编译原理里的一个核心角色。

编译器要解决的问题是：**人类写的高层语言**（意图清晰、但对机器是模糊的）和**机器能高效执行的指令**（精确、但对人是不可读的）之间存在结构性鸿沟。**IR（Intermediate Representation，中间表示）** 就是这两者之间的那层：它既保留足够多的语义（不丢失源程序的意图），又足够规整（能被后续优化器和代码生成器直接消费）。

把这张对照表列出来，H3-Context-IR 的定位就一目了然：

| 编译器 | H3-Context-IR |
|---|---|
| 源程序（C / Python） | 用户的多模态输入：文本、图片、参考视频、音频 |
| 前端（lexer / parser） | 指令解析、跨模态关联、时序理解、复杂逻辑推理 |
| **IR（中间表示）** | **Context Intermediate Representation** |
| 优化器（可选补全） | 在不偏离原始意图的前提下，补足缺失或描述不足的语义细节 |
| 目标机器能执行的指令 | H3-Base 能直接消费的结构化序列 |
| 代码生成 | 768p 音视频生成 |

这个类比最有价值的地方在于：**它解释了为什么这一层必须独立存在。**

编译器不会把「优化」和「代码生成」混在一个巨函数里，因为 IR 是一个**稳定的接口**——前端可以换语言、后端可以换架构，只要 IR 的形状不变，两边就能独立演进。H3 的这套设计同理：用户输入的模态组合会越来越怪（9 张图 + 3 段视频 + 3 段音频 + 一句话），底座模型的架构也会换代，但 IR 的形状是它们之间稳定的契约。

而「提示词工程」之所以脆弱，恰恰因为它是**用人力在做编译**：写提示词的人靠经验和反复试错，手动把意图翻译成模型能吃的形式，没有 IR、没有优化器、没有可复用性。H3 把它系统化了——这一步的产出是确定的结构，不是「一段写得还不错的散文」。

## 3. Context IR 长什么样：三个字段

IR 的具体形状官方给了两个版本：纯文本/首尾帧任务用**三字段**，全参考模式（Ref2VA）用**六字段**。先看三字段，因为它最能体现设计的「切法」。

```text
integrated_multimodal_description: [Shot 1] ... [Shot 2] At 00:04.500, ...
overall_soundscape: ...
non_diegetic_music: ...
```

字段顺序固定，不可互换。这一刀切在哪里，是整个设计里信息密度最高的部分：

| 字段 | 装什么 | 物理属性 |
|---|---|---|
| **integrated_multimodal_description** | 镜头：构图、主体、环境、动作、运镜，以及「在某个具体时刻听见什么」（带时间戳） | **与画面绑定的同期声**——声源在场景里、在那一帧发生 |
| **overall_soundscape** | 环境声与拟音：室内底噪、雨、车流、冰箱嗡鸣 | **场景持续存在的声底**——没有明确起始时刻，全片成立 |
| **non_diegetic_music** | 配乐：风格、配器、速度、情绪走向 | **场景外、场景里的人听不见**——只对观众成立 |

这三个字段不是「提示词三段式」的排版习惯，而是**按声画关系的物理性质切开的**。这正是 IR 该有的特征：切分依据是语义的客观结构，不是书写的方便。

最容易踩的坑也因此有了解释：**把配乐写进环境声字段**，等于告诉模型「这个房间里真的有一支乐队在演奏」，生成出来就是画外有个音箱在放。反过来，纪实类素材常需要 `non_diegetic_music: none`——这是一条完全正当、但很少有人主动用的指令。

Ref2VA 的六字段是这个思路的扩展，多出来的三段负责「素材契约」：

| 段落 | 职责 |
|---|---|
| `subject_definitions` | 定义被参考的内容及其标签：`&lt;Subject 1&gt;` 是什么、外观来自哪张图 |
| `summary` | 用方括号任务类型前缀概括任务、目标视频与主要参考关系 |
| `retention_analysis` | 逐项声明保留强度：`fully_preserved` / `weak_reference` / `partially_copy` / `reference` |
| `detailed_description` | 按播放顺序逐镜头描述画面、动作、声音、对白（主体部分） |
| `overall_soundscape` | 环境声与物理声音 |
| `non_diegetic_music` | 观众才听得到的配乐（无则 `N/A`） |

**`retention_analysis` 这个字段是整套设计里最工程化的一个。** 多素材参考之所以是「最强也最容易翻车」的模式，根本原因是素材的角色天然模糊：一张人物图可以提供脸、发型、服装、身材比例，也可能只该提供「这个人是谁」；一段参考视频可以提供动作、运镜、剪辑节奏，但那里面的演员和背景一个字都不该带进新片子。不清不楚，模型只能猜。

`retention_analysis` 把这件事变成显式声明——**每份素材、每一份信息，保留强度必须写死**。这和编译器里的类型标注是同一件事：类型不是给程序员看的注释，是给编译器做检查的契约。

## 4. H3-Base：33B 稠密单流的工程细节

模型本体的设计哲学可以浓缩成一句官方原话：**「为了实现可扩展性和泛化性，我们采用了相对简洁的 Transformer block 设计。」**

具体规格：

| 项目 | 数值 |
|---|---|
| 参数 | **33B dense，single-stream** |
| 其中 AdaLN 相关分支 | 约 **13B** |
| attention / FFN | **无任何模态专属结构** |
| 模态专属参数 | 仅存在于 input/output 层与 AdaLN 分支 |
| 位置编码 | **MM-RoPE**，三维（t, h, w） |
| 视觉 tokenizer | H3-VisualVAE，**f16t4d24**（16× 空间 / 4× 时间 / 24 latent channel） |
| 视觉 patchify | 1 × 2 × 2 → 等效 **32× 空间下采样**，时间仍 4× |
| 音频 tokenizer | H3-AudioVAE，每声道 32 kHz → **40 Hz** latent 序列，左右声道共用同一 encoder/decoder |
| 文本编码器 | H3-Encoder，复用 Qwen3-VL-32B 预训练权重 |

三个值得单独拎出来的工程点：

**① 13B 参数在 AdaLN 分支里，而且推理时可以完全不加载。**

这是 H3 在「33B 听起来很重」这件事上最漂亮的一次化解。AdaLN（Adaptive Layer Norm）的调制输出可以**预先计算并缓存**——它只依赖条件信号，不依赖当前 token。于是纯推理部署时，这 13B 权重根本不需要进显存。

效果是：**名义 33B，推理侧的实际负担接近 20B。** 配合 AdaLN 剪枝与 NVFP4/INT8 量化，社区已经把 H3-Base 跑在单张 24 GB 的卡上。这不是「模型小」，而是**把参数按「是否需要每步参与计算」重新分了一次类**——和 fa12 里 MSA2 的「不压缩 KV、只选重要位置」是同一个思路在不同层面的应用：先看清哪些计算是必要的。

**② 模态专属结构只出现在两端，中间完全共享。**

attention 层和 FFN 层里没有任何 modality-specific 结构。这意味着音视频在 Transformer 内部是**同构处理**的——它们只是同一条序列里来自不同 tokenizer 的 token，走完全相同的权重。模态差异被压缩到了输入端（各自的 VAE）和输出端（各自的 unpatchify / decode）。

对比（六）里 Seedance 的双分支：那是「不同模态走不同网络，最后融合」；H3 是「不同模态走同一网络，只在两端分叉」。前者的容量可以按模态分配，后者的泛化更好——**因为任何跨模态的规律都能在共享权重里被学到，不需要设计融合层。**

代价也很清楚：单流意味着音频和视频在同一条序列里争抢注意力预算。H3 用模态专属 AdaLN 来补——官方说这是「以相对较低的额外训练和推理成本提升生成质量」。**注意这里没有用「融合模块」，用的是「条件调制」**，这是一个更轻的做法：不改网络拓扑，只改每一层的缩放偏移。

**③ 最后阶段引入原生稀疏注意力，但实现没开源。**

官方明确：训练最后阶段引入了 native sparse attention 来降低长序列计算成本，但稀疏注意力的实现**不包含在初始开源版本中，将在后续更新单独发布**。

这意味着现在能跑的开源版本，长序列成本没有优化到位。做本地部署评估时要把这条算进去——**别用现在的实测吞吐去推断它的能力上限。**

## 5. Regenerate-2K：为什么不用超分

这条值得单独说，因为它是「模型-系统协同」思路的又一个例证。

主流高分辨率方案是一个**信息单向损失**的过程：低分辨率生成时丢掉的细节（小字、细纹理、远处人脸），超分模块只能靠先验去「猜」。它猜得好不好，取决于它见过多少类似样本——**和你的原始上下文无关。**

Regenerate-2K 走的是另一条路：

```text
768p 生成结果  +  原始多模态上下文（含用户给的参考图/视频/音频）
                        ↓
              一起送回 H3 本体
                        ↓
        以 in-context 方式重新生成 2K 输出
```

关键差别在那个「+ 原始上下文」。超分模型的输入只有低清图；重生成的输入是**低清图 + 当初的意图 + 当初的参考素材**。于是小字号文字该是什么、衣服纹理该是什么、那个人脸该长什么样——这些在原始参考里本来就有答案，不需要猜。

**这是一个把「分辨率提升」重新定义为「带完整上下文的条件下重新生成」的设计。** 它没有新增模型，只新增了一次推理——用同一套权重、同一个接口，代价是算力，收益是信息保真。

当然它也有明确的代价结构：**2K 档的算力大约是 768p 的两倍以上**（要生成 4× 像素量），所以官方把它做成可选第二步而不是默认路径。这也解释了为什么（六）里 Seedance 的原生 4K 那么贵——高分辨率这件事，无论走超分还是走重生成，都要真金白银。

## 6. 和 fa12（MiniMax M4）对照着看

同一家公司、相隔不久的两次发布，正好展示了「模型-系统协同」在两个方向上的形态：

| 维度 | M4（fa12） | H3（本篇） |
|---|---|---|
| 任务 | 多模态**理解** + 语言生成 | 多模态**生成**（音视频） |
| 协同的着力点 | **后端**：MSA2 + MFlashKV，把 KV 下沉 SSD | **前端**：Context-IR，把输入编译成结构化 IR |
| 核心瓶颈假设 | HBM 容量 | 输入的语义保真度 |
| 解决手段 | 改模型架构去适配存储介质（16 token = 4 KiB） | 加一个编译层去适配模型接口 |
| 开源状态 | 权重未开源 | Base 权重开源，Context-IR 不开源 |

两个方向其实是同一个判断的两面：**当模型本体的能力提升开始边际递减，收益就转移到「模型之外」——要么往存储/系统侧压（M4），要么往输入/接口侧压（H3）。**

还一个有意思的对称：M4 的 28 个领域专家最终用 MOPD 蒸馏合并回一个模型（**scale-out → scale-in**），H3 则是把一个复杂系统拆成三个模块、其中两个对外只暴露接口（**一个模型，三种用法**）。前者在训练侧做「分而治之再合」，后者在推理侧做「分层解耦」。这两件事都是「别指望一个单体网络解决所有问题」的实践。

## 7. 存疑与口径提醒

| 项目 | 现象 | 判断 |
|---|---|---|
| 「视频模型的 DS 时刻」 | 社区说法，非官方 | 情绪化表述，不作为技术判断依据 |
| 「斩杀线」 | 媒体报道用词 | 同上。真正硬的是规格表，不是形容词 |
| Context-IR 的具体实现 | 官方明确不开源 | 只能通过 API 观察行为，或按提示词指南自建。**任何「Context-IR 内部用了哪几个模型」的细节都是推测** |
| 稀疏注意力 | 官方说「后续单独发布」 | 当前开源版本不含，评估长序列性能时要留余量 |
| 33B vs 实际推理负担 | 13B 在 AdaLN，可预计算缓存 | 「33B」不是推理时的真实显存门槛，别拿它当选型结论 |
| 社区基准数据 | Colab L4 / 24 GB 可跑等实测 | 来自第三方，需自行复现；官方未给出这些口径 |

## 8. 系列导航

```text
（一）基础与对齐范式  → 多模态=把生成空间从文本外推到图像/动作
（二）VLM 演进        → ViT/CLIP/LLaVA：看+说的标准范式
（三）生成模型        → 扩散/GAN：画出来的原理层
（四）VLA+世界模型    → RT-2→π0.7→HiF-VLA：动手+先想再动
（五）高效+前沿       → 注意力/推理优化/端侧/前沿RL：跑得起跑得快的底座
（六）视频生成架构    → 单流 vs 双分支：30 秒带声音的片子怎么搭出来的
（七）Context IR      → 把提示词工程做成编译器：输入侧的那一层
```

（六）看的是「模型内部怎么搭」，（七）看的是「模型之前怎么准备输入」。两篇合起来，才是一条完整的视频生成链路——**从用户的一句话，到一帧能播的像素。**

往下可以接：H3 的 sparse attention 实现发布后做算子级拆解（对照 op 系列）；或者把 Ref2VA 的六字段契约和 ControlNet 类多条件控制做对照——前者用「声明式保留强度」，后者用「结构图注入」，是解决同一个问题（怎么精确控制）的两种范式。

> 相关篇目：fa12（MiniMax M4，同为 MiniMax 的模型-系统协同）、mm6（视频生成架构分野）、fw9（Wan2.2 双专家 MoE 与 vllm-omni 部署侧）、op3（EagleQBSA 量化×稀疏）。
