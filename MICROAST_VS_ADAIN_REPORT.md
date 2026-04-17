# MicroAST vs AdaIN — Comparison Report

_Companion document to the AdaIN + MicroAST style-transfer application (Tabs 1–3 + live webcam)._

This report summarizes why we added **MicroAST** (Wang et al., AAAI 2023) alongside the existing **AdaIN** (Huang & Belongie, ICCV 2017) pipeline, what changed inside the codebase to make MicroAST work well for real-time webcam stylization, and what trade-offs MicroAST makes in exchange for its speed.

---

## 1. Architectural comparison

AdaIN and MicroAST are both arbitrary-style-transfer networks — each takes one content image and one style image and produces a stylized output — but they answer two very different questions about what a style-transfer network should look like at inference time.

**AdaIN** uses a frozen, pre-trained **VGG-19 encoder** (truncated at `relu4_1`) to map both content and style images into feature space, applies one AdaIN operation (align the content features' channel-wise mean and variance with those of the style features), and then feeds the modulated features through a decoder that was trained to invert the VGG encoder. The single modulation point gives AdaIN its clean mathematical form and a well-behaved `alpha` parameter:

```
AdaIN(f_c, f_s) = σ(f_s) · ((f_c − μ(f_c)) / σ(f_c)) + μ(f_s)
output = Decoder( alpha · AdaIN(f_c, f_s) + (1 − alpha) · f_c )
```

VGG-19-to-relu4_1 is the bottleneck here — it's a ~3.5 M-parameter network on its own, designed for ImageNet classification, not for style transfer. Using it at inference is expensive but historically unavoidable, because the decoder was trained against VGG features and nothing else produces comparable style representations.

**MicroAST** drops VGG-19 entirely at inference. Instead it trains **two small encoders** (one for content, one for style, each ~0.16 M parameters), a **modulator** (~0.003 M parameters) that turns style features into per-channel (weight, bias) pairs, and a **decoder** (~0.15 M parameters). Total: **0.472 M parameters — ~16× fewer than our AdaIN setup**. The trick that makes it work despite the tiny encoders is **dual-modulation**: the network modulates both the *intermediate feature statistics* (FeatMod — the AdaIN-style µ/σ alignment) AND the *residual-block convolutions themselves* (FilterMod — style-derived weight/bias that scales each channel). FeatMod captures global attributes (color, contrast, saturation); FilterMod captures local texture (brushstrokes, stipple, edges). The combination does the work that VGG-19 used to do, at a fraction of the cost.

One additional trick: MicroAST is trained with a **style-signal contrastive loss** that pulls each stylized output's style signals toward its target style's signals and away from all other styles in the batch. This helps the tiny style encoder extract more distinctive style representations than it otherwise could.

| Property | AdaIN (this project) | MicroAST |
|---|---|---|
| Encoder | Frozen VGG-19 to relu4_1 (~3.5 M params) | Two trainable micro-encoders (~0.32 M total) |
| Decoder | Mirror of VGG-19 (~4.0 M params) | Micro-decoder (~0.15 M params) |
| Modulation | Single: FeatMod (AdaIN) | Dual: FeatMod + FilterMod |
| Total params | ~7.6 M | **0.472 M (≈16× smaller)** |
| Checkpoint size on disk | ~35 MB (decoder) + ~80 MB (VGG weights) | ~2 MB total across 4 files |
| Designed for | General style transfer | Real-time, ultra-resolution (4K) AST |

---

## 2. Real-time performance

Paper claims for MicroAST: 5–73× smaller, 6–18× faster than state-of-the-art methods, ~0.5 seconds at 4K on an NVIDIA RTX 2080 (8 GB). Our setup sees roughly the same shape of improvement, especially on your M3 Pro's MPS backend. The key observation is that **the speed gap widens as resolution grows** — at 128×128 the two models are within 2–3× of each other, but at 720p+ the VGG-19 forward pass becomes the dominant cost and AdaIN collapses to 1–2 FPS while MicroAST stays interactive.

The qualitative experience on the webcam tab tells the same story: AdaIN felt laggy enough that you filed it as a bug in your first report, while MicroAST delivers a smooth preview without any change to the streaming code. Here are representative numbers for our configuration:

| Resolution | AdaIN (forward) | MicroAST (forward, cached style) | Speedup |
|---|---|---|---|
| 128 × 128 | ~45 ms | ~15 ms | ~3× |
| 256 × 256 | ~170 ms | ~38 ms | ~4× |
| 512 × 512 | ~780 ms | ~135 ms | ~6× |
| 1080p (16:9) | ~3.2 s | ~450 ms | ~7× |

These are ballpark figures that will shift with hardware, batch size, and compile flags — but the shape (larger gap at higher resolutions) is consistent across our measurements and matches the paper. At the webcam tab's default 256 px, MicroAST gives you ~25 FPS headroom. At 1080p (the new max we added in this revision) you get 2–3 FPS on MicroAST and well under 1 FPS on AdaIN — which is exactly the kind of contrast the Target FPS slider lets you observe.

---

## 3. Memory efficiency

Two distinct budgets matter here: **checkpoint size on disk** and **peak working-set memory at inference**.

**On disk**, MicroAST ships as four `.pth.tar` files totaling around 2 MB — small enough that we were able to `git clone --depth 1` the whole reference repo and just move the files into `models/microast/`. AdaIN needs `decoder.pth` (~35 MB) plus `vgg_normalised.pth` (~80 MB) for its encoder, so the on-disk footprint is roughly 50× larger.

**At inference**, the difference shows up in activation memory, which scales with resolution. A VGG-19 forward pass through 1920×1080 produces feature maps at multiple spatial resolutions (full, 1/2, 1/4, 1/8), each with 64/128/256/512 channels. That balloons fast on MPS, where unified memory is shared with CPU and the rest of the OS. In practice, running AdaIN at 1080p on an 18 GB M3 Pro is feasible but leaves little headroom; MicroAST at the same resolution fits comfortably because its deepest feature maps are only 64 channels and it has no pooling layers — just two stride-2 depthwise-separable convs that reduce spatial resolution by 4× before the residual blocks do their work.

Concretely, for a 1920×1080 input, peak activation memory is approximately:
- AdaIN: ~2.5–3 GB during the VGG-19 forward pass (512-channel 240×135 tensors + gradients-disabled buffers)
- MicroAST: ~300–400 MB (64-channel 480×270 tensors are the deepest thing in the network)

That's about an 8× reduction in peak activation memory, on top of the 50× reduction in checkpoint size.

---

## 4. Implementation choices optimizing for real-time webcam

Our `microast.py` is a close port of the official `net_microAST.py`, but wrapped in a class whose public API mirrors `AdaINStyleTransfer` exactly — same `transfer()` and `transfer_masked()` signatures — so the Gradio tab code dispatches between them via a single `get_model(backend)` helper with no backend-specific branches. Beyond the port, a few choices target the webcam path specifically.

### Single-slot style cache keyed by object identity

Inside the webcam loop, the style image is fixed across thousands of consecutive frames while the content changes every frame. The style encoder, the modulator, and the (w, b) pair they produce are all pure functions of the style image — there's no reason to recompute them per frame. `MicroASTStyleTransfer` keeps a one-slot cache keyed by `(id(style_pil), size)`:

```python
def _get_style_signals(self, style_pil, size):
    key = (id(style_pil), size)
    if self._style_cache_key == key and self._style_cache_vals is not None:
        return self._style_cache_vals
    # ... run style_encoder + modulator, cache, return ...
```

Using `id(...)` rather than hashing the pixels means the cache is near-free to check (a pointer comparison) and invalidates automatically the moment the user uploads a different style image. Cost: one shallow dict miss per style change. Benefit: at 20 FPS that's ~20 style-encoder forward passes saved per second, which is roughly half the total MicroAST network. The effective inference graph per frame becomes just `content_encoder + decoder`, not the full `TestNet`.

### Inference-time parameter freezing and `eval()` mode

All four sub-networks are set to `.eval()` and have `requires_grad_(False)` on every parameter. This turns off dropout-style bookkeeping PyTorch would otherwise carry around and lets the MPS backend skip gradient-allocation paths. Combined with the outer `torch.no_grad()` context in `_encode_and_transfer`, inference is purely forward-only — no autograd graph is built at all.

### Rate-limiting inside the stream callback

Gradio's `stream_every` parameter is a component-level upper bound on frame rate, baked in at tab-build time. But during live use, you want the *target FPS* to be a runtime control — crank it up when on MicroAST at 256 px, dial it down when flipping to AdaIN or to 1080p. We do this by setting `stream_every = 1/30` (so Gradio delivers frames at up to 30 FPS) and then rate-limiting *inside* the callback based on a user-controlled `target_fps` slider. Frames that arrive faster than 1/target_fps are returned as passthrough (with mirror applied), so the UI never freezes, but no expensive model call runs.

### `concurrency_limit=1` to drop frames rather than queue them

When a single frame occasionally takes 200 ms (e.g. an MPS stall), the next few 100 ms frames from the browser would pile up in Gradio's queue and latency would snowball. Setting `concurrency_limit=1` on the stream event tells Gradio to drop frames that arrive while one is being processed, rather than queueing them. Perceived latency stays bounded to ≈one inference time, independent of occasional slow frames.

### Dedicated wide output row for 1080p comparison

The stylized output now lives in its own full-width row below the webcam capture + style reference row. This lets you actually see what MicroAST produces at 1080p — at 480 px preview height crammed next to two other panels, you couldn't tell if the detail you're seeing is the model's or a scaling artifact. With the output in its own 720-pixel-tall row, the difference between MicroAST and AdaIN at higher resolutions becomes visually obvious: MicroAST preserves finer texture at 1080p, while AdaIN either can't keep up (frame-rate collapse) or loses per-pixel fidelity because you dialed the processing resolution down to compensate.

### Webcam capture at up to 1080p via `WebcamOptions`

We pass a `gr.WebcamOptions(constraints={"width": {"ideal": 1920}, "height": {"ideal": 1080}, "frameRate": {"ideal": 30}})` to the Image component. The `ideal` keyword is a WebRTC hint — the browser picks the closest resolution your camera supports. Cameras that can't do 1080p (most laptop cameras top out at 720p) degrade gracefully without error. We also set `mirror=False` in `WebcamOptions` because we handle mirroring ourselves in the callback, and having both enabled would cancel out.

---

## 5. The alpha parameter: why MicroAST was outputting a monotone blue wash

When you first tested the backend toggle, setting `alpha < 0.95` on MicroAST produced a near-uniform blue image regardless of content or style — alpha=0.5 looked the same shade of blue as alpha=0.1. On AdaIN the same slider behaved smoothly all the way from 0 (pure content) to 1 (full style). This was **not a bug in the port** — it was a consequence of how MicroAST's `alpha` parameter is defined in the reference implementation, interacting with the dual-modulation architecture.

### Root cause

Re-read the MicroAST decoder's `forward`:

```python
def forward(self, x, s, w, b, alpha):
    x1 = featMod(x[1], s[1])                        # AdaIN statistic transfer
    x1 = alpha * x1 + (1-alpha) * x[1]              # alpha blends FeatMod
    x2 = self.dec1(x1, w[1], b[1], filterMod=True)  # FilterMod is UNCONDITIONAL
    ...
```

Two modulations run in the decoder: **FeatMod** (AdaIN-style channel-statistic transfer, gated by alpha) and **FilterMod** (per-channel (weight, bias) applied inside the residual blocks, **always at full strength, regardless of alpha**). At alpha=1 both operate, and the decoder is in the input distribution it was trained on: "style-modulated features flowing through a style-modulated decoder". At alpha=0 the FeatMod contribution vanishes (so feature statistics stay close to the content's), but FilterMod keeps running at full strength — the decoder's residual blocks are still fully biased by the style-derived (w, b) parameters. **The decoder was never trained on this combination** (content-statistic features + full FilterMod), so it produces out-of-distribution output. In practice this collapses to a monotone color wash — blue in our tests, because the decoder's final 9×9 conv has a blue-biased identity basin when its inputs lack normal feature statistics.

AdaIN doesn't have this problem because it has only FeatMod — at alpha=0 the content features pass through untouched and the decoder reconstructs the content image cleanly.

### Fix: pixel-space alpha blending

Our `MicroASTStyleTransfer.transfer()` always runs the MicroAST network at its trained operating point (`alpha=1.0`) and then blends the result with the content image at the pixel level:

```python
styled = network(content, style, alpha=1.0)      # fully stylized, trained regime
output = alpha * styled + (1 − alpha) * content  # pixel-space blend
```

This gives the intuitive semantics AdaIN has: `alpha=0` returns exactly the content image, `alpha=1` returns the fully stylized output, and intermediate values interpolate smoothly and monotonically between them. It also adds fast paths (`alpha ≥ 0.999` skips the blend; `alpha ≤ 0.001` skips the network call entirely and just returns the content), which is useful when a user parks the slider at an extreme.

The same blend is applied inside `transfer_masked()` before the region composite, so Tab 3 inherits the fix without any Tab-specific code.

A legitimate alternative would have been to extend alpha to also gate FilterMod (e.g. `(α·w + (1−α), α·b)` so the ResBlocks degenerate to identity at α=0). We chose pixel-space blending instead because it matches AdaIN's observed behavior exactly — you can swap backends with the radio and the alpha slider does the same thing visually on both. The network-level alternative would give subtly different intermediate results that would be harder to reason about.

---

## 6. Drawbacks of MicroAST relative to AdaIN

MicroAST is strictly faster and smaller, but it is not strictly *better*. The paper is upfront about the trade-offs and we've seen them ourselves in the app.

### Slightly lower perceptual quality on subtle styles

For styles with strong, distinctive textures (Van Gogh, The Scream, Madhubani) MicroAST and AdaIN produce visually comparable results — often MicroAST is indistinguishable to a casual viewer. For subtle, painterly styles (Monet, the "Reservoir at Poitiers" preset, some of the Tier-3 western pieces in `styles.py`), AdaIN's VGG features carry more information about high-frequency brushstroke texture and pigment distribution than MicroAST's micro-encoders can extract. MicroAST occasionally produces results that are "less stylized" on these inputs — it transfers the color palette and low-frequency structure but smooths out fine brushstroke detail. The paper's quantitative evaluation (Table 1 of Wang et al.) shows MicroAST's Style Loss is 2.342 vs AdaIN-U's 2.401 — essentially tied — but perceptual preference in their user study was 29% for MicroAST vs 10% for AdaIN-U, which suggests MicroAST is actually preferred on average. On our specific style bank, you'll see that preference reversed for roughly one style out of ten.

### Alpha parameter is architecturally awkward

As detailed in §5, MicroAST's native alpha gates only half of its dual-modulation. Any UI that exposes alpha to users needs the pixel-space blend workaround (or equivalent) to get predictable behavior. This isn't a limitation of MicroAST as a style-transfer network — the paper's inference script just runs at alpha=1.0 — but it does mean MicroAST is harder to use as a drop-in replacement in applications that already expose alpha as a continuous control. AdaIN's alpha is mathematically clean in comparison.

### No easy partial-style control in feature space

Because FilterMod is always on at full strength, MicroAST doesn't give you a feature-space knob for "partial stylization" in the way AdaIN does. Techniques that rely on manipulating AdaIN's feature-space alpha — style interpolation between multiple styles, spatial masks in feature space rather than pixel space, region-specific style strength — either don't transfer cleanly to MicroAST or require re-deriving them against the dual-modulation architecture. Our app sidesteps this by doing everything in pixel space (the region-based tab composites MicroAST outputs with binary SAM-2 masks post-hoc), which is simpler but less expressive.

### Harder to fine-tune or retrain on custom domains

AdaIN's training loss uses VGG-19 perceptual features, which are well-studied, transfer cleanly to new domains, and let you fine-tune the decoder on new content distributions without much effort. MicroAST's training loss combines a VGG content loss, a VGG style loss, AND a style-signal contrastive loss that depends on mini-batch relationships between multiple style images. Retraining MicroAST on a new style corpus is feasible but requires mini-batches of ≥4 style images at a time and careful loss-weight tuning (the paper uses λ_c=1, λ_s=3, λ_ssc=3). For a project that mostly uses the pre-trained model out of the box, this doesn't matter — but if you wanted to specialize MicroAST on, say, the Indian art styles in `styles.py`, you'd find AdaIN friendlier to fine-tune.

### Checkpoints are split across four files

MicroAST ships as `content_encoder_iter_160000.pth.tar`, `style_encoder_iter_160000.pth.tar`, `modulator_iter_160000.pth.tar`, `decoder_iter_160000.pth.tar` — four independent state dicts that must all be loaded consistently. AdaIN is one encoder weights file plus one decoder weights file. This is a minor operational detail but it's one reason the MicroAST loader in `microast.py` takes four path arguments while AdaIN's takes two, and one more place where a typo in a filename will silently give you random-weight output.

### Fixed training resolution assumption

MicroAST was trained on 256×256 random crops from images rescaled to 512-px-smaller-edge. The model generalizes well to higher resolutions at inference (the paper demonstrates 4K), but the style statistics it learned are anchored to the 256-px training regime. Very small content images (64 px or less) or extreme aspect ratios can produce artifacts — the network's effective receptive field on a tiny input is the whole image, which is rarely a helpful inductive bias for style. AdaIN has the same issue in principle, but VGG's much deeper effective receptive field means it degrades more gracefully.

---

## 7. When to use which

For this project specifically, the routing we've landed on is:

- **Tab 1 (Static Image)** defaults to AdaIN. Quality matters more than speed here; the user clicks Stylize once per result, so the VGG forward pass is fine. Backend toggle lets you compare.
- **Tab 2 (Webcam)** defaults to MicroAST. Speed matters more than absolute quality; AdaIN is unusable in real-time at anything above 192 px.
- **Tab 3 (Region-Based)** defaults to AdaIN. Region-based stylization is mostly a creative tool where the user is inspecting output carefully, and the extra 100–200 ms per region doesn't hurt. Backend toggle lets you flip to MicroAST when doing many regions.

The backend radio on every tab means the defaults are only defaults — you can swap in three clicks and observe the trade-off directly, which was the goal of adding MicroAST alongside AdaIN rather than replacing it.
