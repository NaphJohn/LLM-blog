---
title: 多模态解码手记（八）：MiniMax H3 的视觉输入路径——RGB 三通道是怎么变成 5376 维 token 的
description: 接在（七）Context IR 之后，把官方文档里最容易被一句「视觉输入同时由 H3-Encoder 和 H3-VisualVAE 编码」带过的那一格拆到公式层：一帧 RGB 到底怎么进入 33B Omni Transformer 的计算。答案是两条路——像素经 H3-VisualVAE 压成 24 通道 latent，按 1×2×2 patchify 成 96 维，再由 video_patch_proj（Linear 96→5376）投影成 token 向量；同一份像素另走 Qwen3-VL-32B，取第 50 层 hidden states（5120 维）经 condition_proj（Linear 5120→5376）成为语义条件。全文给出完整公式流程图，算平 f16t4d24 的维数账（4 帧 × 32×32 像素 = 12288 个像素值 → 96 → 5376），对齐 latents_mean/std 的归一化方向、modality tag 与逐行 AdaLN 的调制公式、以及输出侧严格对称的解码路径，并纠正一个流传很广的「5120→5376 零投影」说法。
pubDate: 2026-12-30
series: 多模态解码手记
lang: zh
altLang: en
altHref: /en/blog/mm8-h3-rgb-to-token
layout: ../../layouts/BlogPost.astro
---

## 0. 一个看似基础、却很少有人讲清的问题

「MiniMax H3 里，RGB 三通道最后是怎么进入计算的？有对应公式吗？是变成 embedding 向量了吗？」

问题来自一个具体的困惑：H3 的架构图里，视觉侧画的是「H3-Encoder + H3-VisualVAE」，然后就是 33B 的单流 Transformer，中间那几步——**像素怎么变成 token、token 有多宽、是谁把它变成这个宽度的**——官方文档只有一句话带过：

> 视觉输入同时由 H3-Encoder 和 H3-VisualVAE 编码。

（七）讲完了输入侧的 Context IR 和 33B 主干的规格，这一章把这句话展开到公式层。

先把结论放在前面，省得绕：

- **3 通道的 RGB 从头到尾没有以「3 通道」的身份进过 Transformer。** 这个「3」在整个模型里只出现在两个地方：VAE 编码器的第一层卷积（`in_channels = 3`），以及 Qwen3-VL 视觉塔的 patch embedding。
- 进入 50 层主干的，是一行 **5376 维**的向量；它确实来自一次线性投影，叫它 embedding 没错——但那是**连续向量的矩阵乘**（patch embedding），不是 `nn.Embedding` 那种查表。
- RGB 走的是**两条路**：一条管「长什么样」（VAE → latent → 96 维 → 5376），一条管「是什么、要做什么」（Qwen3-VL → 5120 维 → 5376）。两份输入是同一帧像素。

## 1. 先看全景：两条路，同一份像素

<div class="fig">
<svg viewBox="0 0 680 670" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="MiniMax H3 中 RGB 三通道进入计算的流程图：VAE 路径把像素编码成 24 通道 latent，patchify 成 96 维后线性投影到 5376 维；Qwen3-VL 语义路径取第 50 层 hidden states 的 5120 维，经 condition_proj 投影到 5376 维；两路汇入 packed sequence 后经 50 层 Omni Transformer 计算">
  <defs>
    <marker id="h3arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#6b7280"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="680" height="670" rx="12" fill="#FCFCFD"/>
  <text x="340" y="27" text-anchor="middle" font-size="15" font-weight="700" fill="#1a1a1a" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">MiniMax H3：RGB 三通道 → 96 维 patch → 5376 维 token</text>
  <text x="340" y="45" text-anchor="middle" font-size="10.5" fill="#5F5E5A" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">蓝：像素 / 生成路径（H3-VisualVAE） · 紫：语义路径（Qwen3-VL） · 两条路吃的是同一帧 RGB</text>
  <rect x="210" y="58" width="260" height="84" rx="10" fill="#F4F3EE" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="340" y="77" text-anchor="middle" font-size="13" font-weight="700" fill="#1F1E1D" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">输入：RGB 像素帧</text>
  <text x="340" y="95" text-anchor="middle" font-size="10.5" fill="#5F5E5A" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">形状 B × 3 × T × H × W，取值 [0, 1]</text>
  <text x="340" y="115" text-anchor="middle" font-size="11" fill="#1F1E1D" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">x̂ = (x − μ_pix) / σ_pix</text>
  <text x="340" y="132" text-anchor="middle" font-size="10.5" fill="#5F5E5A" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">μ, σ 为 ImageNet 逐通道统计量（3 通道各自归一）</text>
  <path d="M340 142 L340 160 L175 160 L175 172" fill="none" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <path d="M340 142 L340 160 L505 160 L505 172" fill="none" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="20" y="176" width="310" height="84" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.4"/>
  <text x="175" y="195" text-anchor="middle" font-size="13" font-weight="700" fill="#0C447C" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">① H3-VisualVAE 编码器</text>
  <text x="175" y="213" text-anchor="middle" font-size="10.5" fill="#185FA5" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">3→128 卷积 · 空间 16× / 时间 4× · 24 通道</text>
  <text x="175" y="233" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">m = QuantConv(E(x̂)) ∈ R^{B×48×T′×H′×W′}</text>
  <text x="175" y="250" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">z = μ + σ⊙ε，z̃ = (z − m_c) / s_c</text>
  <line x1="175" y1="260" x2="175" y2="292" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="20" y="296" width="310" height="84" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.4"/>
  <text x="175" y="315" text-anchor="middle" font-size="13" font-weight="700" fill="#0C447C" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">② patchify 1×2×2 → 96 维</text>
  <text x="175" y="333" text-anchor="middle" font-size="10.5" fill="#185FA5" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">每个 patch：24 通道 × 1 × 2 × 2，顺序 channel → t → h → w</text>
  <text x="175" y="353" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">p_i = flat(z̃[:, :, t, 2h:2h+2, 2w:2w+2])</text>
  <text x="175" y="370" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">N_v = (T/4) · (H/32) · (W/32) 个 token</text>
  <line x1="175" y1="380" x2="175" y2="412" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="20" y="416" width="310" height="84" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.4"/>
  <text x="175" y="435" text-anchor="middle" font-size="13" font-weight="700" fill="#0C447C" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">③ 输入投影（变 embedding 的一步）</text>
  <text x="175" y="453" text-anchor="middle" font-size="10.5" fill="#185FA5" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">等价于 kernel = stride = (1, 2, 2) 的 3D 卷积</text>
  <text x="175" y="473" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">h_i^(0) = W_v · p_i + b_v</text>
  <text x="175" y="490" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">W_v ∈ R^{5376×96}, b_v ∈ R^{5376}</text>
  <rect x="350" y="176" width="310" height="84" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.4"/>
  <text x="505" y="195" text-anchor="middle" font-size="13" font-weight="700" fill="#3C3489" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">①′ H3-Encoder（Qwen3-VL-32B）</text>
  <text x="505" y="213" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">视觉塔 + LLM 主干，只取第 50 层 hidden states</text>
  <text x="505" y="233" text-anchor="middle" font-size="11" fill="#2E276E" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">e_j = hidden_50(image, text) ∈ R^{5120}</text>
  <text x="505" y="250" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">视觉语义 token 与文本 token 都在这一列</text>
  <line x1="505" y1="260" x2="505" y2="292" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="350" y="296" width="310" height="84" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.4"/>
  <text x="505" y="315" text-anchor="middle" font-size="13" font-weight="700" fill="#3C3489" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">②′ condition_proj</text>
  <text x="505" y="333" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">从理解宽度 5120 投到主干宽度 5376</text>
  <text x="505" y="353" text-anchor="middle" font-size="11" fill="#2E276E" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">c_j = W_c · e_j + b_c</text>
  <text x="505" y="370" text-anchor="middle" font-size="11" fill="#2E276E" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">W_c ∈ R^{5376×5120}（不是"零投影"直连）</text>
  <line x1="505" y1="380" x2="505" y2="412" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="350" y="416" width="310" height="84" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.4"/>
  <text x="505" y="435" text-anchor="middle" font-size="13" font-weight="700" fill="#3C3489" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">③′ 条件段就位</text>
  <text x="505" y="453" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">与文本 token 一起构成条件上下文</text>
  <text x="505" y="473" text-anchor="middle" font-size="11" fill="#2E276E" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">两路都在 5376 维上对齐，再拼接成一行行</text>
  <text x="505" y="490" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">主干内部无任何模态专属 attention / FFN</text>
  <path d="M175 500 L175 536" fill="none" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <path d="M505 500 L505 536" fill="none" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="20" y="540" width="640" height="112" rx="10" fill="#F4F3EE" stroke="#5F5E5A" stroke-width="1.4"/>
  <text x="340" y="560" text-anchor="middle" font-size="13" font-weight="700" fill="#1F1E1D" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">④ packed sequence → H3-Omni-Transformer · 50 层</text>
  <text x="340" y="581" text-anchor="middle" font-size="11" fill="#1F1E1D" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">y = x + g_msa ⊙ Attn((1 + s_msa) ⊙ RMSNorm(x) + d_msa)</text>
  <text x="340" y="599" text-anchor="middle" font-size="11" fill="#1F1E1D" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">x′ = y + g_mlp ⊙ MLP((1 + s_mlp) ⊙ RMSNorm(y) + d_mlp)</text>
  <text x="340" y="618" text-anchor="middle" font-size="10.5" fill="#5F5E5A" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">（s, d, g）按 (时间步, modality tag) 查表：video=0 / text=1 / audio=2；Q/K 施加 3D MM-RoPE on (t, h, w)</text>
  <text x="340" y="637" text-anchor="middle" font-size="10.5" fill="#5F5E5A" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">输出头对称：video_out：5376 → 96 → unpatchify 回 24 通道 → VAE 解码回 RGB</text>
</svg>
<p class="cap">图 1：MiniMax H3 中 RGB 像素进入计算的完整路径。蓝线是像素 / 生成路径：H3-VisualVAE 把像素压成 24 通道 latent，patchify 成 96 维，再由 video_patch_proj 线性投影到 5376 维；紫线是语义路径：同一帧 RGB 经 Qwen3-VL-32B 取第 50 层 hidden states（5120 维），再由 condition_proj 投影到 5376 维。两路汇进同一条 packed sequence，在 50 层 Omni Transformer 里被同一套权重处理。</p>
</div>

读图有两个要点。第一，**两条路吃的是同一帧 RGB**，但目的完全不同：蓝路是「生成对象与外观条件」，紫路是「理解与指令」。第二，**两路最后在同一个宽度（5376）上对齐**，然后变成序列里的一行行 token——对主干来说，一行由 RGB 派生的视觉 token 和一行文本 token 没有结构差异。这也是（七）里那句「attention 和 FFN 里没有任何模态专属结构」在输入侧的体现。

## 2. 路径 A：像素 → latent → 96 维 patch → 5376 维 token

### 2.1 第 0 步：像素归一化

H3 的像素约定是「[0, 1] 范围的 RGB，按 ImageNet 统计量逐通道归一化」。diffusers 的 H3 modular pipeline 把这两个常量写死在打包模块里：

```text
x̂ = (x − μ_pix) / σ_pix
μ_pix = (0.485, 0.456, 0.406)
σ_pix = (0.229, 0.224, 0.225)
```

注意是**逐通道**的：RGB 三个通道各减各的均值、各除各的标准差。过了这一步，「3 个通道」的语义就交给卷积核去管了，此后整条主干里不再出现任何「第几个通道」的概念。

（解码端严格对称：VAE 解码出来的结果仍带 ImageNet 归一化，所以最后一步是 `x = clamp(y · σ_pix + μ_pix, 0, 1)`。）

### 2.2 第 1 步：VAE 编码，3 → 24

`FL2VA/video_vae/config.json` 加上它的 `source/config.json`，把编码器的结构交代得很全：

| 配置项 | 值 | 含义 |
|---|---|---|
| `in_channels` / `out_ch` | 3 / 3 | 输入就是 RGB；「3」在主干路径里只出现这一次 |
| `ch` / `ch_mult` | 128 / `[1, 2, 2, 4, 4, 8]` | 6 级通道：128 → 256 → 256 → 512 → 512 → 1024 |
| `num_res_blocks` | 2 | 每级 2 个残差块 |
| `space_down` | `[2, 2, 2, 2, 1, 1]` | 乘积 16 → 空间 16× |
| `time_down` | `[1, 2, 2, 1, 1, 1]` | 乘积 4 → 时间 4× |
| `embed_dim` / `z_channels` | 24 / 24 | latent 24 通道 |
| `causal_encoder` | `true` | 时间因果（只看当前与过去帧） |
| `pixel_norm_type` | `imagenet` | 像素按 ImageNet 统计量归一 |
| 解码器 | ViT3D，36 层 / 32 头 | 不是反卷积，是 ViT 解码器 |

编码的四个式子连起来：

```text
m  = QuantConv1x1( E(x̂) )          ∈ R^{B × 48 × T' × H' × W'}
T' = T/4 ,  H' = H/16 ,  W' = W/16

(μ, log σ²) = split(m, 2)          # 各 24 通道；48 = 24 × 2

z  = μ + σ ⊙ ε ,  ε ~ N(0, I)      # 重参数化采样，得到 24 通道 latent
z̃ = (z − m_c) / s_c ,  c = 1..24    # 逐通道标准化：latents_mean / latents_std
```

这四行里有两处容易踩空：

**① 48 通道是「矩」，不是特征。** `quant_conv` 输出 48 个通道，是均值与对数方差各 24 个，采样之后才是 24 通道的 `z`。所以「VAE 把 3 通道压成 24 通道」这句话省掉了中间那层高斯分布——真正的压缩是 `E(·)` 做的，`quant_conv` 只是把矩参数化。

**② 归一化方向别搞反。** `video_vae/config.json` 里给了 24 个 `latents_mean` 和 24 个 `latents_std`。解码前做的是 `z = z̃ · s_c + m_c`，所以 **DiT 空间里的是 `z̃ = (z − m_c) / s_c`**。这个方向和很多「先乘 std 再加 mean」的写法刚好相反，读代码时对错方向，数值会直接爆炸。

### 2.3 第 2 步：patchify 1×2×2 → 96 维

latent 还是 4D 的 `(B, 24, T', H', W')`，接下来按 `patch_size = (1, 2, 2)` 切块。官方 README 只说了结果（「等效空间下采样 32×，时间 4×」），具体的展平顺序要看打包函数的实现：

```text
z̃ : (B, 24, T', H', W')
  → reshape  (B, 24, T'/1, 1, H'/2, 2, W'/2, 2)
  → permute  (B, T'/1, H'/2, W'/2, 24, 1, 2, 2)
  → flatten  (B · T' · H'/2 · W'/2, 96)

p_i ∈ R^{24 × 1 × 2 × 2} = R^96      # 顺序：channel → patch_t → patch_h → patch_w
N_v = T' · (H'/2) · (W'/2) = (T/4) · (H/32) · (W/32)
```

两点值得记住：

- **每行的第 1 维是 96**，它是「24 个通道 × 4 个空间位置」的拼接，不是把 4 个位置各自通道平均或求和——patchify 只做重排，不做任何计算。
- **一个视觉 token 对应的像素量**：1 个 latent 帧覆盖 4 帧原始画面，2×2 个 latent 位置覆盖 32×32 像素，所以是 `4 × 32 × 32 × 3 = 12288` 个像素值 → 96 个数 → 再变成 5376 维向量。这就是「空间 32×、时间 4×」这个口径的具体含义。

### 2.4 第 3 步：那一行「变 embedding」的公式

到了这一步，问题里那句「变成 embedding 向量了吗」的答案才出现：

```text
h_i^(0) = W_v · p_i + b_v
W_v ∈ R^{5376 × 96} ,  b_v ∈ R^{5376}
```

一行 96 维的 patch 向量，乘以一个 `5376 × 96` 的矩阵、加上偏置，就是进入主干第 1 层的 token 向量。**就这么一个式子，没有别的。**

三个补充说明：

**① 它在权重里叫什么。** 官方配置里这一层对应 `video_patch_proj`（社区 MLX 移植版逐字保留了 checkpoint 的命名树（权重名没改））。输入维度 `96 = latents_dim 24 × patch_size 1×2×2`，输出维度 `hidden_size = 5376`。

**② 数学上等价于一个 3D 卷积。** `kernel_size = stride = (1, 2, 2)` 的卷积作用在 latent 上，和「切块展平再线性投影」做的是同一件事。ViT 里管这叫 patch embedding，这里也是一样的机制。

**③ 它小得可以忽略，所以别把功劳记在它头上。** 这层参数是 `5376 × 96 + 5376 ≈ 52 万`，占 33B 的千分之一点五。像素信息不是在这里被「理解」的——被压缩、被组织的是在训练好的 VAE 里完成的；这一层只负责把 96 维搬到 5376 维的「主干宽度」上。想明白这一点，就知道为什么 H3 说视觉 tokenizer 是它的关键技术：**token 的信息密度在 VAE 里就定死了，输入投影只是换了个坐标系。**

另外，**条件帧与目标帧走的是同一个投影**：首帧 / 尾帧 / 参考视频的帧同样经过 VAE → patchify → 96 维 → `video_patch_proj`；生成目标本身也不例外——从 24 通道高斯噪声 latent 出发，patchify 后同样进这一层。所以整条链路上，「3 通道的 RGB」只在 VAE 编码器门口出现过一次，出了 VAE 就再没有 3 通道张量。

## 3. 路径 B：同一份 RGB 再过一遍 32B 的理解模型

如果只有路径 A，H3 就只能做「把这张图动起来」，做不了「按这句话的意思改」。语义条件是另一条路给的：

```text
e_j ∈ R^{5120}                      # Qwen3-VL-32B 第 50 层 hidden states（文本 + 视觉 token）
c_j = W_c · e_j + b_c
W_c ∈ R^{5376 × 5120}
```

Qwen3-VL 的视觉塔先把图像 / 视频帧切成 patch、编码成视觉 token，和文本 token 一起进 LLM 主干；H3 只取第 50 层的 hidden states（不是最后一层），所以得到的是一层「还没被语言头收束」的语义表示，维度 5120。

**这里要纠正一个流传很广的说法。** 不少二手解读说「5120 恰好就是主干输入维度、所以是零投影直连」——查配置就会发现不成立：`transformer/config.json` 里 `text_dim = 5120`、`hidden_size = 5376`，两者差 256；社区移植版的权重清单也明确有一个 `condition_proj`（Linear 5120 → 5376）。所以不是零投影，而是一个真实的线性层。这个「对齐层」很小（`5376 × 5120 ≈ 2750 万`），但它的存在说明一件重要的事：**32B 理解模型和 33B 生成主干并不是同一个宽度，中间需要一层显式的对齐。**

两条路的分工，一张表说清：

| | 路径 A：VAE → patch → Linear | 路径 B：Qwen3-VL → hidden → Linear |
|---|---|---|
| 吃进去 | 归一化后的 RGB 像素（条件帧 / 参考帧 / 目标噪声 latent） | 原始图像 + 文本（经视觉塔与 LLM） |
| 出来 | `h_i ∈ R^{5376}`，像素级 token | `c_j ∈ R^{5376}`，语义 token + 文本 token |
| 回答的问题 | 「这一帧长什么样、下一帧该补什么像素」 | 「图里是谁、要做什么、和参考素材什么关系」 |
| 谁在承担主要计算 | 单独训练的 H3-VisualVAE | 32B 的 Qwen3-VL |
| 投影层参数量 | `5376 × 96 ≈ 52 万` | `5376 × 5120 ≈ 2750 万` |

## 4. 汇合之后：5376 维的一行在主干里被怎么算

两路 token 加上文本、音频，按固定的段序拼成一条 packed sequence：

```text
[ text tokens | 条件行（首尾帧 / 参考视频 latent） | 目标音频 | 目标视频 ]
```

每一行带一个 **modality tag**：`video = 0`，`text = 1`，`audio = 2`。第 0 层把每行投到 5376 维之后，接下来 50 层里，每一层对每一行做的是同一套公式（AdaLN + 单流 self-attention）：

```text
y   = x + g_msa ⊙ Attn( (1 + s_msa) ⊙ RMSNorm(x) + d_msa )
x′  = y + g_mlp ⊙ MLP(  (1 + s_mlp) ⊙ RMSNorm(y) + d_mlp )
```

其中调制参数 `(s, d, g)` 由**时间步与这一行的 modality tag** 共同决定——也就是说，同一层里，视频行的缩放偏移和音频行的缩放偏移是两套数。模态差异在主干里就体现在这一处；attention 的 Q/K 上再按 `(t, h, w)` 施加三维 MM-RoPE，时间维和两个空间维各有各的旋转频率。

由此可以回答「进入计算」的准确含义：

- **输入侧**：`h_i^(0) = W_v · p_i + b_v` 把 96 维 patch 搬上 5376 维；
- **主干内**：这行 5376 维向量和文本 token、音频 token 一起躺在同一条序列里，被同一套 self-attention 读写，差别只在每层取哪一行 AdaLN 调制参数；
- **输出侧**：见下一节。

顺带一句（七）里说过的账：AdaLN 分支承担了 H3 约 13B 的参数，而它的调制输出只依赖时间步与 modality tag、不依赖当前 token，所以可以预计算并缓存，纯推理部署时不用加载。**模态专属的参数只存在于输入 / 输出层和 AdaLN 分支——输入层面就是这一章讲的两个线性投影。**

## 5. 输出侧：严格对称的逆过程

主干最后一层之后，视频侧的出口是：

```text
final_layer: RMSNorm → AdaLN → video_out:  Linear(5376 → 96)
→ unpatchify：每行 96 维还原为 24 通道 × 1×2×2 的块
→ z = z̃ · s_c + m_c                     # 反归一化回 VAE 的 latent 空间
→ VAE 解码（ViT3D，36 层 / 32 头）→ y    # 仍带 ImageNet 归一化
→ x = clamp(y · σ_pix + μ_pix, 0, 1)    # 回到像素
```

从 `h_i^(0)` 到 `video_out` 是同一个 5376 ↔ 96 的线性映射，中间是 50 层完全共享的 transformer。**头尾对称**这件事本身也说明了「3 通道 RGB 没有直接进主干」不是省略，而是架构事实：主干从头到尾活在 24 通道 latent / 96 维 patch 的空间里，像素空间只在 VAE 的门口出现。

## 6. 把账算平：一张形状表

| 阶段 | 形状（记 `T' = T/4, H' = H/16, W' = W/16`） | 单个 token / 单个位置对应什么 |
|---|---|---|
| RGB 输入 | `B × 3 × T × H × W` | 3 个通道 |
| 像素归一化后 | 同上 | 逐通道减均值除标准差 |
| VAE latent | `B × 24 × T' × H' × W'` | 1 个 latent 位置 ≈ 16×16 像素、1 个 latent 帧 ≈ 4 帧 |
| patch 行 `p_i` | `(B · T' · H'/2 · W'/2) × 96` | 4 帧 × 32×32 像素的 3 通道 = 12288 个像素值 → 96 个数 |
| 输入投影后 | `N_v × 5376` | 与主干同宽 |
| 50 层之后 | `N_v × 5376` | — |
| `video_out` | `N_v × 96` | 与 `video_patch_proj` 的输入同形 |
| 解码输出 | `B × 3 × T × H × W` | 回到 RGB |

一条 token 数的公式可以顺手记下：

```text
N_v = (T/4) · (H/32) · (W/32)
```

（这里 `T` 是原始视频帧数、`H/W` 是像素高宽；`N_v` 不含首尾帧等条件行。）

## 7. 三个容易搞混的点，和口径提醒

| 常见说法 | 实际情况 |
|---|---|
| 「rgb3 三个通道分别算一遍再合并」 | 不存在。张量是 `[B, 3, T, H, W]`，通道维直接进第一层卷积；「3」只在 VAE 编码器的首层卷积和 Qwen3-VL 的 patch embedding 出现 |
| 「RGB 变成了 embedding 向量」 | 是，但只指第 2.4 节那一次线性投影；它是连续向量的矩阵乘，不是 `nn.Embedding` 查表；真正的压缩在 VAE |
| 「5120 → 5376 是零投影直连」 | 不是。配置里 `text_dim = 5120`、`hidden_size = 5376`，权重清单里也有 `condition_proj`（Linear 5120 → 5376） |
| 「3 通道 RGB 直接喂给 transformer」 | 没有。主干只见 24 通道 latent 派生的 96 维行与 5120 维语义向量 |
| 「视频 VAE 是反卷积解码器」 | 配置里是 ViT3D（36 层、32 头、带 register / RoPE 细节的 ViT 解码器），不是反卷积 |

**口径提醒**：官方 README 只给了规格（`f16t4d24`、patch `1×2×2`、等效 32× / 4×、24 通道、Qwen3-VL 第 50 层、`text_dim` / `hidden_size` 等）。本文里更细的东西——patchify 的展平顺序（`channel → t → h → w`）、层名 `video_patch_proj` / `condition_proj` / `video_out`、以及归一化公式的具体位置——来自开源仓库里的 `config.json`、diffusers 版 H3 modular pipeline 的打包与解码模块，以及社区 MLX 移植版逐字对齐的权重命名。数值都是从配置与代码读出来的，**没有本地跑权重做逐层对拍**；如果后续官方放出完整建模代码或修订了这些细节，以官方为准。

## 8. 系列导航

```text
（一）基础与对齐范式  → 多模态=把生成空间从文本外推到图像/动作
（二）VLM 演进        → ViT/CLIP/LLaVA：看+说的标准范式
（三）生成模型        → 扩散/GAN：画出来的原理层
（四）VLA+世界模型    → RT-2→π0.7→HiF-VLA：动手+先想再动
（五）高效+前沿       → 注意力/推理优化/端侧/前沿RL：跑得起跑得快的底座
（六）视频生成架构    → 单流 vs 双分支：30 秒带声音的片子怎么搭出来的
（七）Context IR      → 把提示词工程做成编译器：输入侧的那一层
（八）视觉输入路径    → RGB 三通道 → 96 维 patch → 5376 维 token：两条路与公式
```

（七）讲的是「输入怎么被编译成指令」，（八）把这句「视觉输入同时由 H3-Encoder 和 H3-VisualVAE 编码」拆到了公式层：一份 RGB，一条像素 / 生成路，一条语义路，在 5376 维上对齐后汇进同一条序列。两篇合起来，「用户的多模态素材」到「主干里的 token」这一整段链路才算真正闭环。

往下可以接：H3 稀疏注意力的算子级拆解（等官方实现放出，对照 op 系列）；或者 Regenerate-2K 里「768p 结果 + 原始上下文」是怎么打包回 packed sequence 的——那正是本章那套行序与 modality tag 的复用。

> 相关篇目：mm7（H3 的 Context IR 与 33B 主干规格）、mm6（视频生成的架构分野：统一单流 vs 双分支）、fw9（Wan2.2 双专家 MoE 与 vllm-omni 部署侧）、fa12（MiniMax M4，同为 MiniMax 的模型-系统协同）。
