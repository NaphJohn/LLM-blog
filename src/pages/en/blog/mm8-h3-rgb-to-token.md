---
title: "Multimodal Decoding Notes (8): The Visual Input Path of MiniMax H3 — How Three RGB Channels Become a 5376-d Token"
description: "Continuing from (7) on Context IR, this post tears down the one box the official docs wave through with a single line — visual inputs are encoded by both H3-Encoder and H3-VisualVAE — down to the formulas: how a single RGB frame enters the computation of the 33B Omni Transformer. There are two paths. One compresses pixels through H3-VisualVAE into a 24-channel latent, patchifies it 1x2x2 into 96 dimensions, and projects it with video_patch_proj (Linear 96 to 5376). The other sends the same pixels through Qwen3-VL-32B, takes the 50th-layer hidden states (5120-d), and projects them with condition_proj (Linear 5120 to 5376). The post gives the full formula flowchart, squares the f16t4d24 shape budget (4 frames x 32x32 pixels = 12288 pixel values to 96 to 5376), aligns the latents_mean/std normalization direction, the modality tags and the per-row AdaLN modulation formulas, and the strictly symmetric decoder path, and corrects the widespread claim that 5120 to 5376 is a zero-projection direct connection."
pubDate: 2026-12-30
series: Multimodal Decoding Notes
lang: en
altLang: zh
altHref: /blog/mm8-h3-rgb-to-token
layout: ../../../layouts/BlogPost.astro
---

## 0. A Basic Question Nobody Quite Answers

"How do the three RGB channels actually enter the computation in MiniMax H3? Is there a formula for it? Do they become an embedding vector?"

The question comes from a concrete confusion. In the architecture diagram of H3, the visual side is drawn as "H3-Encoder + H3-VisualVAE" and then the 33B single-stream Transformer. The steps in between — how pixels become tokens, how wide a token is, and who turns it into that width — are covered by the official docs with a single line:

> Visual inputs are encoded by both the H3-Encoder and the H3-VisualVAE.

(7) covered the Context IR on the input side and the specs of the 33B backbone. This chapter opens that sentence down to the formula level.

Here is the conclusion up front:

- **The three RGB channels never enter the Transformer as "three channels".** The number 3 appears in exactly two places in the whole model: the first convolution of the VAE encoder (`in_channels = 3`) and the patch embedding of the Qwen3-VL vision tower.
- What enters the 50-layer backbone is a single **5376-dimensional** row vector. It does come from a linear projection, so calling it an embedding is fair — but it is a **matrix multiply over continuous vectors** (a patch embedding), not an `nn.Embedding` lookup table.
- RGB takes **two paths**: one answers "what does it look like" (VAE → latent → 96-d → 5376), the other answers "what is it and what should happen" (Qwen3-VL → 5120-d → 5376). Both paths are fed the same pixels.

## 1. The Whole Picture: Two Paths, One Frame of Pixels

<div class="fig">
<svg viewBox="0 0 680 670" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Flowchart of how RGB channels enter computation in MiniMax H3: the VAE path encodes pixels into a 24-channel latent, patchifies it to 96 dimensions and linearly projects it to 5376; the Qwen3-VL semantic path takes 5120-dimensional 50th-layer hidden states and projects them with condition_proj to 5376; both paths merge into one packed sequence processed by the 50-layer Omni Transformer">
  <defs>
    <marker id="h3arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L6,3 L0,6 Z" fill="#6b7280"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="680" height="670" rx="12" fill="#FCFCFD"/>
  <text x="340" y="27" text-anchor="middle" font-size="15" font-weight="700" fill="#1a1a1a" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">MiniMax H3: RGB channels → 96-d patch → 5376-d token</text>
  <text x="340" y="45" text-anchor="middle" font-size="10.5" fill="#5F5E5A" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">Blue: pixel / generation path (H3-VisualVAE) · Purple: semantic path (Qwen3-VL) · same RGB frame feeds both</text>
  <rect x="210" y="58" width="260" height="84" rx="10" fill="#F4F3EE" stroke="#5F5E5A" stroke-width="1.2"/>
  <text x="340" y="77" text-anchor="middle" font-size="13" font-weight="700" fill="#1F1E1D" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">Input: RGB pixel frames</text>
  <text x="340" y="95" text-anchor="middle" font-size="10.5" fill="#5F5E5A" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">shape B × 3 × T × H × W, values in [0, 1]</text>
  <text x="340" y="115" text-anchor="middle" font-size="11" fill="#1F1E1D" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">x̂ = (x − μ_pix) / σ_pix</text>
  <text x="340" y="132" text-anchor="middle" font-size="10.5" fill="#5F5E5A" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">μ, σ: per-channel ImageNet statistics (each of the 3 channels normalized)</text>
  <path d="M340 142 L340 160 L175 160 L175 172" fill="none" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <path d="M340 142 L340 160 L505 160 L505 172" fill="none" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="20" y="176" width="310" height="84" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.4"/>
  <text x="175" y="195" text-anchor="middle" font-size="13" font-weight="700" fill="#0C447C" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">① H3-VisualVAE encoder</text>
  <text x="175" y="213" text-anchor="middle" font-size="10.5" fill="#185FA5" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">3→128 conv · 16× spatial / 4× temporal · 24 ch</text>
  <text x="175" y="233" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">m = QuantConv(E(x̂)) ∈ R^{B×48×T′×H′×W′}</text>
  <text x="175" y="250" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">z = μ + σ⊙ε,  z̃ = (z − m_c) / s_c</text>
  <line x1="175" y1="260" x2="175" y2="292" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="20" y="296" width="310" height="84" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.4"/>
  <text x="175" y="315" text-anchor="middle" font-size="13" font-weight="700" fill="#0C447C" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">② patchify 1×2×2 → 96-d</text>
  <text x="175" y="333" text-anchor="middle" font-size="10.5" fill="#185FA5" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">each patch: 24 ch × 1 × 2 × 2, order c → t → h → w</text>
  <text x="175" y="353" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">p_i = flat(z̃[:, :, t, 2h:2h+2, 2w:2w+2])</text>
  <text x="175" y="370" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">N_v = (T/4) · (H/32) · (W/32) tokens</text>
  <line x1="175" y1="380" x2="175" y2="412" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="20" y="416" width="310" height="84" rx="10" fill="#E6F1FB" stroke="#185FA5" stroke-width="1.4"/>
  <text x="175" y="435" text-anchor="middle" font-size="13" font-weight="700" fill="#0C447C" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">③ input projection (the embedding step)</text>
  <text x="175" y="453" text-anchor="middle" font-size="10.5" fill="#185FA5" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">equivalent to a 3D conv with kernel = stride = (1, 2, 2)</text>
  <text x="175" y="473" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">h_i^(0) = W_v · p_i + b_v</text>
  <text x="175" y="490" text-anchor="middle" font-size="11" fill="#0B3B69" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">W_v ∈ R^{5376×96}, b_v ∈ R^{5376}</text>
  <rect x="350" y="176" width="310" height="84" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.4"/>
  <text x="505" y="195" text-anchor="middle" font-size="13" font-weight="700" fill="#3C3489" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">①′ H3-Encoder (Qwen3-VL-32B)</text>
  <text x="505" y="213" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">vision tower + LLM, 50th-layer hidden states only</text>
  <text x="505" y="233" text-anchor="middle" font-size="11" fill="#2E276E" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">e_j = hidden_50(image, text) ∈ R^{5120}</text>
  <text x="505" y="250" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">visual semantic tokens and text tokens both live here</text>
  <line x1="505" y1="260" x2="505" y2="292" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="350" y="296" width="310" height="84" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.4"/>
  <text x="505" y="315" text-anchor="middle" font-size="13" font-weight="700" fill="#3C3489" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">②′ condition_proj</text>
  <text x="505" y="333" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">from understanding width 5120 to backbone width 5376</text>
  <text x="505" y="353" text-anchor="middle" font-size="11" fill="#2E276E" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">c_j = W_c · e_j + b_c</text>
  <text x="505" y="370" text-anchor="middle" font-size="11" fill="#2E276E" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">W_c ∈ R^{5376×5120} (not a zero-projection)</text>
  <line x1="505" y1="380" x2="505" y2="412" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="350" y="416" width="310" height="84" rx="10" fill="#EEEDFE" stroke="#534AB7" stroke-width="1.4"/>
  <text x="505" y="435" text-anchor="middle" font-size="13" font-weight="700" fill="#3C3489" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">③′ conditioning rows in place</text>
  <text x="505" y="453" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">forms the conditioning context together with text tokens</text>
  <text x="505" y="473" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">both paths align at 5376-d, then join one sequence</text>
  <text x="505" y="490" text-anchor="middle" font-size="10.5" fill="#534AB7" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">no modality-specific layers inside the backbone</text>
  <path d="M175 500 L175 536" fill="none" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <path d="M505 500 L505 536" fill="none" stroke="#6b7280" stroke-width="1.4" marker-end="url(#h3arr)"/>
  <rect x="20" y="540" width="640" height="112" rx="10" fill="#F4F3EE" stroke="#5F5E5A" stroke-width="1.4"/>
  <text x="340" y="560" text-anchor="middle" font-size="13" font-weight="700" fill="#1F1E1D" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">④ packed sequence → H3-Omni-Transformer · 50 layers</text>
  <text x="340" y="581" text-anchor="middle" font-size="11" fill="#1F1E1D" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">y = x + g_msa ⊙ Attn((1 + s_msa) ⊙ RMSNorm(x) + d_msa)</text>
  <text x="340" y="599" text-anchor="middle" font-size="11" fill="#1F1E1D" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">x′ = y + g_mlp ⊙ MLP((1 + s_mlp) ⊙ RMSNorm(y) + d_mlp)</text>
  <text x="340" y="618" text-anchor="middle" font-size="10.5" fill="#5F5E5A" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">(s, d, g) are looked up by (timestep, modality tag): video=0 / text=1 / audio=2; Q/K get 3D MM-RoPE over (t, h, w)</text>
  <text x="340" y="637" text-anchor="middle" font-size="10.5" fill="#5F5E5A" font-family="-apple-system, 'PingFang SC', 'Noto Sans SC', 'Helvetica Neue', Arial, sans-serif">symmetric output head: video_out 5376 → 96 → unpatchify to 24 channels → VAE decode back to RGB</text>
</svg>
<p class="cap">Figure 1: The full path RGB pixels take into the computation of MiniMax H3. The blue side is the pixel / generation path: H3-VisualVAE compresses pixels into a 24-channel latent, patchify turns it into 96-d rows, and video_patch_proj projects them to 5376. The purple side is the semantic path: the same RGB frame goes through Qwen3-VL-32B, the 50th-layer hidden states (5120-d) come out, and condition_proj projects them to 5376. Both merge into one packed sequence and are processed by the same weights of the 50-layer Omni Transformer.</p>
</div>

Two things to take from the figure. First, **both paths consume the same RGB**, but with different goals: the blue path is "the object to generate and the appearance condition", the purple path is "understanding and instruction". Second, **both paths end up at the same width (5376)** and then become rows of the sequence. To the backbone, a visual token derived from RGB has no structural difference from a text token. That is the input-side counterpart of the line from (7): there is no modality-specific structure in attention or FFN.

## 2. Path A: Pixels → Latent → 96-d Patch → 5376-d Token

### 2.1 Step 0: Pixel Normalization

The pixel convention of H3 is "ImageNet-normalized RGB over a [0, 1] base range". The H3 modular pipeline in diffusers pins both constants in its packing module:

```text
x̂ = (x − μ_pix) / σ_pix
μ_pix = (0.485, 0.456, 0.406)
σ_pix = (0.229, 0.224, 0.225)
```

Note that this is **per channel**: each of R, G and B gets its own mean subtracted and its own std divided. After this step the "three channels" are entirely the business of the convolution kernels; the backbone never again sees a notion of "which channel".

(The decoder side is exactly symmetric: the VAE output is still ImageNet-normalized, so the last step is `x = clamp(y · σ_pix + μ_pix, 0, 1)`.)

### 2.2 Step 1: VAE Encoding, 3 → 24

`FL2VA/video_vae/config.json` together with its `source/config.json` describes the encoder in full:

| Field | Value | Meaning |
|---|---|---|
| `in_channels` / `out_ch` | 3 / 3 | input is RGB; this is the only "3" on the backbone path |
| `ch` / `ch_mult` | 128 / `[1, 2, 2, 4, 4, 8]` | six levels: 128 → 256 → 256 → 512 → 512 → 1024 |
| `num_res_blocks` | 2 | two residual blocks per level |
| `space_down` | `[2, 2, 2, 2, 1, 1]` | product 16 → 16× spatial |
| `time_down` | `[1, 2, 2, 1, 1, 1]` | product 4 → 4× temporal |
| `embed_dim` / `z_channels` | 24 / 24 | 24 latent channels |
| `causal_encoder` | `true` | temporally causal (only current and past frames) |
| `pixel_norm_type` | `imagenet` | ImageNet statistics for pixel normalization |
| decoder | ViT3D, 36 layers / 32 heads | a ViT decoder, not transposed convolutions |

The four encoding equations, end to end:

```text
m  = QuantConv1x1( E(x̂) )          ∈ R^{B × 48 × T' × H' × W'}
T' = T/4 ,  H' = H/16 ,  W' = W/16

(μ, log σ²) = split(m, 2)          # 24 channels each; 48 = 24 × 2

z  = μ + σ ⊙ ε ,  ε ~ N(0, I)      # reparameterized sample: a 24-channel latent
z̃ = (z − m_c) / s_c ,  c = 1..24    # per-channel standardization: latents_mean / latents_std
```

Two places are easy to miss:

**1) The 48 channels are moments, not features.** `quant_conv` emits 48 channels: 24 for the mean and 24 for log-variance. Only after sampling do we get the 24-channel `z`. So the phrase "the VAE compresses 3 channels into 24 channels" skips the Gaussian in between — the actual compression is done by `E(·)`, and `quant_conv` only parameterizes the moments.

**2) Do not flip the normalization direction.** `video_vae/config.json` ships 24 `latents_mean` and 24 `latents_std` values. Before decoding, the code does `z = z̃ · s_c + m_c`, so **what lives in DiT space is `z̃ = (z − m_c) / s_c`**. This is the opposite of the common "multiply by std then add mean" convention; get it backwards and the numbers blow up immediately.

### 2.3 Step 2: Patchify 1×2×2 → 96-d

The latent is still 4D, `(B, 24, T', H', W')`, and is cut with `patch_size = (1, 2, 2)`. The official README only states the outcome ("effective spatial downsampling 32×, temporal 4×"); the exact flattening order lives in the packing function:

```text
z̃ : (B, 24, T', H', W')
  → reshape  (B, 24, T'/1, 1, H'/2, 2, W'/2, 2)
  → permute  (B, T'/1, H'/2, W'/2, 24, 1, 2, 2)
  → flatten  (B · T' · H'/2 · W'/2, 96)

p_i ∈ R^{24 × 1 × 2 × 2} = R^96      # order: channel → patch_t → patch_h → patch_w
N_v = T' · (H'/2) · (W'/2) = (T/4) · (H/32) · (W/32)
```

Two things worth remembering:

- **Each row is 96-dimensional**: it is the concatenation of "24 channels × 4 spatial positions", not an average or sum over positions — patchify only rearranges, it computes nothing.
- **How many pixels one visual token stands for**: one latent frame covers 4 original frames, and 2×2 latent positions cover 32×32 pixels, so it is `4 × 32 × 32 × 3 = 12288` pixel values → 96 numbers → then a 5376-d vector. That is what "32× spatial, 4× temporal" means concretely.

### 2.4 Step 3: The "Becomes an Embedding" Formula

Only here does the answer to "does it become an embedding vector" show up:

```text
h_i^(0) = W_v · p_i + b_v
W_v ∈ R^{5376 × 96} ,  b_v ∈ R^{5376}
```

A 96-d patch row times a `5376 × 96` matrix plus a bias gives the token vector entering layer 1 of the backbone. **That is the whole formula, nothing else.**

Three remarks:

**1) What it is called in the weights.** In the official config the layer corresponds to `video_patch_proj` (the community MLX port keeps the checkpoint naming tree verbatim). Its input width is `96 = latents_dim 24 × patch_size 1×2×2`, its output width is `hidden_size = 5376`.

**2) Mathematically it equals a 3D convolution.** A conv on the latent with `kernel_size = stride = (1, 2, 2)` does the same thing as "cut patches, flatten, linear project". ViT calls this a patch embedding; so does H3.

**3) It is tiny, so do not credit it with the intelligence.** The layer has `5376 × 96 + 5376 ≈ 0.52M` parameters, about 0.15% of 33B. Pixels are not "understood" here — the compression and organization happen in the trained VAE. This layer only lifts the 96-d row to the "backbone width" of 5376. Once you see that, you can see why H3 calls its visual tokenizer a key technology: **the information density of a token is fixed inside the VAE; the input projection merely changes the coordinate system.**

Also: **condition frames and target frames share the same projection.** First-frame, last-frame and reference-video frames go through VAE → patchify → 96-d → `video_patch_proj`; so do the generation targets, which start from 24-channel Gaussian noise latents, get patchified and enter the same linear layer. Along the entire pipeline, the "3-channel RGB" appears once, at the door of the VAE encoder; after the VAE there is no 3-channel tensor anymore.

## 3. Path B: The Same RGB Through a 32B Understanding Model

With Path A alone, H3 could only "make this image move", not "change it according to this sentence". The semantic condition comes from the other path:

```text
e_j ∈ R^{5120}                      # Qwen3-VL-32B 50th-layer hidden states (text + visual tokens)
c_j = W_c · e_j + b_c
W_c ∈ R^{5376 × 5120}
```

The Qwen3-VL vision tower cuts image / video frames into patches and encodes them as visual tokens, which join text tokens in the LLM backbone. H3 reads only the 50th-layer hidden states, not the last layer, so what it gets is a semantic representation not yet collapsed by the language head, 5120-d.

**One widespread claim needs correcting here.** Several secondhand write-ups say "5120 happens to equal the backbone input width, so it is a zero-projection direct connection". The config says otherwise: in `transformer/config.json`, `text_dim = 5120` while `hidden_size = 5376`, a difference of 256; the weight list of the community port also contains an explicit `condition_proj` (Linear 5120 → 5376). So it is not a zero projection but a real linear layer. The alignment layer is small (`5376 × 5120 ≈ 27.5M`), yet its existence says something important: **the 32B understanding model and the 33B generation backbone are not the same width; there is an explicit alignment step between them.**

The division of labour between the two paths, in one table:

| | Path A: VAE → patch → Linear | Path B: Qwen3-VL → hidden → Linear |
|---|---|---|
| Consumes | normalized RGB pixels (condition frames / reference frames / target noise latents) | raw images + text (through vision tower and LLM) |
| Emits | `h_i ∈ R^{5376}`, pixel-level tokens | `c_j ∈ R^{5376}`, semantic + text tokens |
| Answers | "what does this frame look like, which pixels come next" | "who is in the frame, what to do, how it relates to references" |
| Main compute owner | the separately trained H3-VisualVAE | the 32B Qwen3-VL |
| Projection size | `5376 × 96 ≈ 0.52M` | `5376 × 5120 ≈ 27.5M` |

## 4. After Merging: How a 5376-d Row Is Computed

Tokens from both paths, plus text and audio, are packed into one sequence in a fixed segment order:

```text
[ text tokens | condition rows (first / last frame, reference-video latents) | target audio | target video ]
```

Every row carries a **modality tag**: `video = 0`, `text = 1`, `audio = 2`. Once layer 0 has projected each row to 5376-d, every one of the 50 layers applies the same formulas to every row (AdaLN + single-stream self-attention):

```text
y   = x + g_msa ⊙ Attn( (1 + s_msa) ⊙ RMSNorm(x) + d_msa )
x′  = y + g_mlp ⊙ MLP(  (1 + s_mlp) ⊙ RMSNorm(y) + d_mlp )
```

The modulation parameters `(s, d, g)` are decided jointly by **the timestep and the modality tag of the row** — i.e. within one layer, a video row and an audio row get two different sets of scale and shift numbers. That is the only place modality shows up inside the backbone; on top of that, Q/K in attention get 3D MM-RoPE over `(t, h, w)`, with separate rotation frequencies for the temporal and the two spatial axes.

So "entering the computation" means precisely:

- **At the input**: `h_i^(0) = W_v · p_i + b_v` lifts the 96-d patch to 5376-d;
- **Inside the backbone**: the 5376-d row sits in the same sequence as text and audio tokens and is read and written by the same self-attention; the only difference is which AdaLN row it uses per layer;
- **At the output**: see the next section.

One more piece of accounting from (7): the AdaLN branches hold about 13B of the parameters of H3, and their modulation outputs depend only on timestep and modality tag, not on the current token, so they can be precomputed and cached and need not be loaded for inference-only deployment. **Modality-specific parameters exist only in the input/output layers and the AdaLN branches — on the input side, that is exactly the two linear projections described here.**

## 5. The Output Side: A Strictly Symmetric Inverse

After the last layer, the video exit is:

```text
final_layer: RMSNorm → AdaLN → video_out:  Linear(5376 → 96)
→ unpatchify: each 96-d row back into a 24-channel 1×2×2 block
→ z = z̃ · s_c + m_c                     # de-normalize to VAE latent space
→ VAE decode (ViT3D, 36 layers / 32 heads) → y   # still ImageNet-normalized
→ x = clamp(y · σ_pix + μ_pix, 0, 1)    # back to pixels
```

From `h_i^(0)` to `video_out` it is the same 5376 ↔ 96 linear mapping, with 50 fully shared transformer layers in between. **The head and tail are symmetric**, which also shows that "3-channel RGB never enters the backbone" is not an omission but an architectural fact: the backbone lives entirely in the space of 24-channel latents / 96-d patches; pixel space appears only at the door of the VAE.

## 6. Squaring the Books: A Shape Table

| Stage | Shape (with `T' = T/4, H' = H/16, W' = W/16`) | What one token / one position stands for |
|---|---|---|
| RGB input | `B × 3 × T × H × W` | 3 channels |
| After pixel normalization | same | per-channel mean subtraction and std division |
| VAE latent | `B × 24 × T' × H' × W'` | 1 latent position ≈ 16×16 pixels, 1 latent frame ≈ 4 frames |
| patch rows `p_i` | `(B · T' · H'/2 · W'/2) × 96` | 4 frames × 32×32 pixels × 3 ch = 12288 pixel values → 96 numbers |
| After input projection | `N_v × 5376` | backbone width |
| After 50 layers | `N_v × 5376` | — |
| `video_out` | `N_v × 96` | same shape as the input of `video_patch_proj` |
| Decoded output | `B × 3 × T × H × W` | back to RGB |

One token-count formula worth keeping:

```text
N_v = (T/4) · (H/32) · (W/32)
```

(where `T` is the number of original frames and `H/W` are pixel height/width; `N_v` excludes conditioning rows such as keyframes.)

## 7. Three Common Confusions, and Sourcing Caveats

| Common claim | What actually happens |
|---|---|
| "The rgb3 channels are processed separately and merged" | No. The tensor is `[B, 3, T, H, W]`; the channel axis goes straight into the first convolution. The number 3 appears only in the first conv of the VAE encoder and in the patch embedding of Qwen3-VL |
| "RGB becomes an embedding vector" | Yes, but only through the single linear projection in 2.4; it is a matrix multiply over continuous vectors, not an `nn.Embedding` lookup; the real compression happens in the VAE |
| "5120 → 5376 is a zero-projection direct connection" | No. The config has `text_dim = 5120` and `hidden_size = 5376`, and the weight list contains `condition_proj` (Linear 5120 → 5376) |
| "3-channel RGB is fed straight into the transformer" | No. The backbone sees only 96-d rows derived from 24-channel latents and 5120-d semantic vectors |
| "The video VAE decoder is transposed convolutions" | The config uses a ViT3D decoder (36 layers, 32 heads, with register tokens / RoPE details), not transposed convolutions |

**Sourcing note**: the official README only gives specs (`f16t4d24`, patch `1×2×2`, effective 32× / 4×, 24 channels, Qwen3-VL 50th layer, `text_dim` / `hidden_size`, etc.). The finer details here — the flattening order of patchify (`channel → t → h → w`), the layer names `video_patch_proj` / `condition_proj` / `video_out`, and where the normalization sits — come from the `config.json` files in the open repository, the packing and decoding modules of the diffusers H3 modular pipeline, and the community MLX port whose weight names match the checkpoint verbatim. Every number was read from configs and code; **I did not run the weights to verify layer by layer**. If the official modelling code lands later or revises these details, the official version wins.

## 8. Series Navigation

```text
(1) Foundations & alignment  -> multimodal = extending the generation space beyond text
(2) VLM evolution            -> ViT / CLIP / LLaVA: the see-and-say standard
(3) Generative models        -> diffusion / GAN: the principle layer of drawing
(4) VLA + world models       -> RT-2 -> pi0.7 -> HiF-VLA: act, and think before acting
(5) Efficiency + frontier    -> attention / inference optimization / on-device / RL
(6) Video-gen architecture   -> single stream vs dual branch: how a clip with sound is built
(7) Context IR               -> prompt engineering as a compiler: the layer before the model
(8) Visual input path        -> RGB channels -> 96-d patch -> 5376-d token: two paths and the formulas
```

(7) explains how input is compiled into instructions; (8) takes the line "visual inputs are encoded by both H3-Encoder and H3-VisualVAE" apart down to the formulas: one RGB frame, one pixel / generation path, one semantic path, aligned at 5376-d and merged into one sequence. Together they close the loop from a user multimodal asset to the tokens inside the backbone.

What could come next: an operator-level teardown of the H3 sparse attention once the implementation ships (against the op series), or how Regenerate-2K packs "the 768p result + the original context" back into a packed sequence — which reuses exactly the row order and modality tags from this chapter.

> Related posts: mm7 (H3 Context IR and 33B backbone specs), mm6 (the architectural fork in video generation: unified single stream vs dual branch), fw9 (Wan2.2 dual-expert MoE and the vllm-omni deployment side), fa12 (MiniMax M4, model-system co-design from the same company).
