"""
microast.py — MicroAST Style Transfer Module
----------------------------------------------
Implementation of MicroAST (Wang et al., AAAI 2023):
    "MicroAST: Towards Super-Fast Ultra-Resolution Arbitrary Style Transfer"
    https://github.com/EndyWon/MicroAST

Unlike AdaIN (which uses a frozen VGG-19 encoder), MicroAST drops the VGG
encoder entirely at inference and uses two small encoders (content + style)
plus a modulator and a decoder — yielding a ~15x parameter reduction and
a 6-18x inference speedup. The network architecture here is a direct port
of the official net_microAST.py, re-organized into the same shape as
adain.py so that it is drop-in compatible with the existing Gradio app.

Architecture (inference only, no VGG):
    Encoder  ──► [f1, f2]   (two feature levels, 64-channel, 1/4 spatial)
    Modulator([f_style]) ──► [w1, w2], [b1, b2]   (channel-wise filter params)
    Decoder(f_content, f_style, w, b, alpha) ──► stylized output

Style transfer is applied at TWO levels of the decoder:
    Level 1:  FeatMod using f_style[1]  (AdaIN statistics)  +  FilterMod using w[1], b[1]  (ResBlock1)
    Level 2:  FeatMod using f_style[0]                       +  FilterMod using w[0], b[0]  (ResBlock2)

Designed to be a drop-in replacement for AdaINStyleTransfer. Usage:

    from microast import MicroASTStyleTransfer

    model = MicroASTStyleTransfer(
        content_encoder_path = "models/microast/content_encoder_iter_160000.pth.tar",
        style_encoder_path   = "models/microast/style_encoder_iter_160000.pth.tar",
        modulator_path       = "models/microast/modulator_iter_160000.pth.tar",
        decoder_path         = "models/microast/decoder_iter_160000.pth.tar",
    )
    output_pil = model.transfer(content_pil, style_pil, alpha=1.0, size=256)
    output_pil = model.transfer_masked(content_pil, style_pil, mask_pil, alpha=1.0, size=256)
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# DEVICE — identical to adain.py
# ─────────────────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# SMALL HELPERS (ported from the official function.py)
# ─────────────────────────────────────────────────────────────────────────────

def calc_mean_std(feat: torch.Tensor, eps: float = 1e-5):
    """Per-channel mean and std over spatial dims (used by AdaIN / FeatMod)."""
    size = feat.size()
    assert len(size) == 4, f"expected 4D tensor, got {size}"
    N, C    = size[:2]
    feat_var  = feat.view(N, C, -1).var(dim=2) + eps
    feat_std  = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std


def adaptive_instance_normalization(content_feat: torch.Tensor,
                                    style_feat:   torch.Tensor) -> torch.Tensor:
    """
    FeatMod (AdaIN): align content-feature statistics with style-feature statistics.
    Same as in adain.py, but we import it locally so microast.py is self-contained.
    """
    assert content_feat.size()[:2] == style_feat.size()[:2]
    size = content_feat.size()
    style_mean,   style_std   = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    normed = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normed * style_std.expand(size) + style_mean.expand(size)


# alias matching the official code so the decoder reads naturally
featMod = adaptive_instance_normalization


# ─────────────────────────────────────────────────────────────────────────────
# ARCHITECTURE — direct port of net_microAST.py
# slim_factor = 1 matches the released checkpoints; don't change it unless
# you retrain from scratch.
# ─────────────────────────────────────────────────────────────────────────────
SLIM_FACTOR = 1


class ConvLayer(nn.Module):
    """Reflection-padded Conv2d. Supports grouped convolutions for depthwise-sep."""

    def __init__(self, in_channels, out_channels, kernel_size, stride, groupnum):
        super().__init__()
        padding_size = kernel_size // 2
        self.reflection_pad = nn.ReflectionPad2d(padding_size)
        self.conv_layer     = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, groups=groupnum,
        )

    def forward(self, x):
        return self.conv_layer(self.reflection_pad(x))


class ResidualLayer(nn.Module):
    """
    Residual block used in both encoder (plain mode) and decoder (FilterMod mode).

    In FilterMod mode the convolutional outputs are modulated by style-derived
    (weight, bias) channel-wise scalars — this is the novel FilterMod from the
    paper. It rewrites `Conv(x, w*F + b) ≈ w * Conv(x, F) + b * x` via the
    distributive/associative property of convolution, so modulation happens on
    feature maps rather than filter weights.
    """

    def __init__(self, channels=128, kernel_size=3, groupnum=1):
        super().__init__()
        self.conv1 = ConvLayer(channels, channels, kernel_size, stride=1, groupnum=groupnum)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = ConvLayer(channels, channels, kernel_size, stride=1, groupnum=groupnum)

    def forward(self, x, weight=None, bias=None, filterMod=False):
        if filterMod:
            x1 = self.conv1(x)
            x2 = weight * x1 + bias * x                 # FilterMod, level 1
            x3 = self.relu(x2)
            x4 = self.conv2(x3)
            x5 = weight * x4 + bias * x3                # FilterMod, level 2
            return x + x5
        return x + self.conv2(self.relu(self.conv1(x)))


class Encoder(nn.Module):
    """
    Micro encoder — used for BOTH content and style (two independent instances
    with separate weights). 1 stride-1 conv + 2 stride-2 depthwise-separable
    convs + 2 residual blocks. Outputs two feature levels [enc1_out, enc2_out].
    """

    def __init__(self):
        super().__init__()
        c16, c32, c64 = int(16 * SLIM_FACTOR), int(32 * SLIM_FACTOR), int(64 * SLIM_FACTOR)
        self.enc1 = nn.Sequential(
            ConvLayer(3,   c16, kernel_size=9, stride=1, groupnum=1),     nn.ReLU(inplace=True),
            ConvLayer(c16, c32, kernel_size=3, stride=2, groupnum=c16),   nn.ReLU(inplace=True),
            ConvLayer(c32, c32, kernel_size=1, stride=1, groupnum=1),     nn.ReLU(inplace=True),
            ConvLayer(c32, c64, kernel_size=3, stride=2, groupnum=c32),   nn.ReLU(inplace=True),
            ConvLayer(c64, c64, kernel_size=1, stride=1, groupnum=1),     nn.ReLU(inplace=True),
            ResidualLayer(c64, kernel_size=3),
        )
        self.enc2 = nn.Sequential(
            ResidualLayer(c64, kernel_size=3),
        )

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        return [x1, x2]


class Decoder(nn.Module):
    """
    Micro decoder — mostly symmetric to the encoder, but upsamples with bilinear
    interpolation instead of pooling. Applies dual-modulation at TWO levels
    (FeatMod + FilterMod) before running the ResBlocks, then upsamples back to
    full resolution. No normalization layers inside (deliberate — see paper).
    """

    def __init__(self):
        super().__init__()
        c16, c32, c64 = int(16 * SLIM_FACTOR), int(32 * SLIM_FACTOR), int(64 * SLIM_FACTOR)

        self.dec1 = ResidualLayer(c64, kernel_size=3)
        self.dec2 = ResidualLayer(c64, kernel_size=3)
        self.dec3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear'),
            ConvLayer(c64, c32, kernel_size=3, stride=1, groupnum=c32),   nn.ReLU(inplace=True),
            ConvLayer(c32, c32, kernel_size=1, stride=1, groupnum=1),     nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear'),
            ConvLayer(c32, c16, kernel_size=3, stride=1, groupnum=c16),   nn.ReLU(inplace=True),
            ConvLayer(c16, c16, kernel_size=1, stride=1, groupnum=1),     nn.ReLU(inplace=True),
            ConvLayer(c16, 3,   kernel_size=9, stride=1, groupnum=1),
        )

    def forward(self, x, s, w, b, alpha):
        # x = [content_f1, content_f2], s = [style_f1, style_f2]
        # w = [w1, w2], b = [b1, b2]  — each (N, C, 1, 1) from Modulator

        # ── Level 1 (deeper): FeatMod + FilterMod on ResBlock1 ──────────────
        x1 = featMod(x[1], s[1])                    # AdaIN with style level-2
        x1 = alpha * x1 + (1 - alpha) * x[1]        # alpha blend (content ↔ style)
        x2 = self.dec1(x1, w[1], b[1], filterMod=True)

        # ── Level 2 (shallower): FeatMod + FilterMod on ResBlock2 ────────────
        x3 = featMod(x2, s[0])                      # AdaIN with style level-1
        x3 = alpha * x3 + (1 - alpha) * x2
        x4 = self.dec2(x3, w[0], b[0], filterMod=True)

        # upsample back to original resolution
        return self.dec3(x4)


class Modulator(nn.Module):
    """
    Converts each style feature level into a pair of channel-wise (weight, bias)
    vectors. Each subnet is a depthwise 3x3 conv followed by global average
    pooling → output shape (N, C, 1, 1). These are used for FilterMod in the decoder.
    """

    def __init__(self):
        super().__init__()
        c64 = int(64 * SLIM_FACTOR)
        def _head():
            return nn.Sequential(
                ConvLayer(c64, c64, kernel_size=3, stride=1, groupnum=c64),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
        self.weight1, self.bias1 = _head(), _head()
        self.weight2, self.bias2 = _head(), _head()

    def forward(self, x):
        # x = [style_f1, style_f2]
        w1, b1 = self.weight1(x[0]), self.bias1(x[0])
        w2, b2 = self.weight2(x[1]), self.bias2(x[1])
        return [w1, w2], [b1, b2]


class TestNet(nn.Module):
    """Inference-only wrapper (no VGG, no loss). Matches official TestNet."""

    def __init__(self, content_encoder, style_encoder, modulator, decoder):
        super().__init__()
        self.content_encoder = content_encoder
        self.style_encoder   = style_encoder
        self.modulator       = modulator
        self.decoder         = decoder

    def forward(self, content, style, alpha=1.0):
        assert 0 <= alpha <= 1
        style_feats     = self.style_encoder(style)
        w, b            = self.modulator(style_feats)
        content_feats   = self.content_encoder(content)
        return self.decoder(content_feats, style_feats, w, b, alpha)


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE UTILITIES — same signatures as adain.py
# ─────────────────────────────────────────────────────────────────────────────

def pil_to_tensor(img: Image.Image, size: int = 512) -> torch.Tensor:
    """PIL → normalized (0,1) float tensor on device. Square-resizes for consistency."""
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    return tf(img.convert("RGB")).unsqueeze(0).to(device)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """(1, 3, H, W) float tensor → PIL Image (RGB uint8)."""
    arr = tensor.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))


# ─────────────────────────────────────────────────────────────────────────────
# MicroASTStyleTransfer — high-level wrapper (API mirrors AdaINStyleTransfer)
# ─────────────────────────────────────────────────────────────────────────────

class MicroASTStyleTransfer:
    """
    High-level MicroAST style transfer, API-compatible with AdaINStyleTransfer.

    Construction loads four small checkpoints (content encoder, style encoder,
    modulator, decoder). All four files ship in the official repo's models/
    directory — see SETUP.md for download commands.

    Public methods:
        transfer(content_pil, style_pil, alpha, size)        → PIL
        transfer_masked(content_pil, style_pil, mask_pil,
                        alpha, size)                         → PIL

    Built-in style caching:
        For webcam streaming, successive frames share the same style image.
        The wrapper caches (style_feats, w, b) keyed by (id(style_pil), size)
        so the style encoder + modulator run only once, not per frame.
    """

    def __init__(
        self,
        content_encoder_path: str,
        style_encoder_path:   str,
        modulator_path:       str,
        decoder_path:         str,
    ):
        content_encoder = Encoder()
        style_encoder   = Encoder()
        modulator       = Modulator()
        decoder         = Decoder()

        content_encoder.load_state_dict(torch.load(content_encoder_path, map_location=device))
        style_encoder  .load_state_dict(torch.load(style_encoder_path,   map_location=device))
        modulator      .load_state_dict(torch.load(modulator_path,       map_location=device))
        decoder        .load_state_dict(torch.load(decoder_path,         map_location=device))
        print(f"[MicroAST] Loaded 4 checkpoints.")

        self.net = TestNet(content_encoder, style_encoder, modulator, decoder).to(device).eval()

        # Freeze all parameters
        for p in self.net.parameters():
            p.requires_grad_(False)

        # Style cache: avoids re-encoding the same style image every webcam frame.
        # Keyed by (id(style_pil_object), size). Tiny (1 slot kept).
        self._style_cache_key  = None
        self._style_cache_vals = None

        print(f"[MicroAST] Ready on device: {device}")

    # ── private: style encoding with 1-slot cache ────────────────────────────
    def _get_style_signals(self, style_pil: Image.Image, size: int):
        """Encode a style image into (style_feats, w, b), caching by identity."""
        key = (id(style_pil), size)
        if self._style_cache_key == key and self._style_cache_vals is not None:
            return self._style_cache_vals

        style_tensor = pil_to_tensor(style_pil, size=size)
        with torch.no_grad():
            style_feats = self.net.style_encoder(style_tensor)
            w, b        = self.net.modulator(style_feats)

        self._style_cache_key  = key
        self._style_cache_vals = (style_feats, w, b)
        return self._style_cache_vals

    # ── private: shared inference core ───────────────────────────────────────
    # IMPORTANT — alpha handling in MicroAST differs from AdaIN:
    #
    # In AdaIN, alpha blends content-features vs. style-normalized-features inside
    # the single modulation path. At alpha=0 the decoder receives untouched content
    # features and faithfully reconstructs the content image.
    #
    # In MicroAST, alpha gates only FeatMod (the AdaIN statistic transfer); the
    # FilterMod (style-derived residual-block (w, b) parameters) ALWAYS applies at
    # full strength. The decoder is never trained on "content features + identity
    # FilterMod", so passing a low alpha to the network produces out-of-distribution
    # outputs (typically a monotone blue/green wash). That's what the user was
    # seeing at alpha < 0.95.
    #
    # Fix: we always run the network at alpha=1.0 (its trained operating point) and
    # then blend with the content at the PIXEL LEVEL. This gives clean, monotonic
    # alpha semantics matching AdaIN — alpha=0 exactly returns the content, alpha=1
    # returns the fully-stylized output, and intermediate values smoothly interpolate.
    def _encode_and_transfer(
        self,
        content_tensor: torch.Tensor,
        style_pil:      Image.Image,
        size:           int,
    ) -> torch.Tensor:
        """Run the MicroAST network at its trained alpha=1.0. Returns fully stylized tensor."""
        style_feats, w, b = self._get_style_signals(style_pil, size)
        with torch.no_grad():
            content_feats = self.net.content_encoder(content_tensor)
            out = self.net.decoder(content_feats, style_feats, w, b, alpha=1.0)
        return out.clamp(0, 1)

    # ── public: static image ─────────────────────────────────────────────────
    def transfer(
        self,
        content_pil: Image.Image,
        style_pil:   Image.Image,
        alpha:       float = 1.0,
        size:        int   = 256,
    ) -> Image.Image:
        """
        Stylize a single content image with a single style image.

        Alpha semantics match AdaIN: alpha=0 returns pure content, alpha=1 returns
        full style, intermediate values blend smoothly. Internally this runs the
        network at alpha=1 (its trained operating point) and blends in pixel space
        (see note in `_encode_and_transfer` for why network-level alpha is unusable).

        Args:
            content_pil: content image (PIL)
            style_pil:   style image (PIL)
            alpha:       style strength in [0, 1]; 1 = full style, 0 = pure content
            size:        processing resolution (resizes both inputs to size×size)

        Returns:
            Stylized PIL Image.
        """
        if content_pil is None or style_pil is None:
            return None

        content_tensor = pil_to_tensor(content_pil, size=size)

        # Fast path when alpha is ~1 or ~0 — skip the blend.
        if alpha >= 0.999:
            out_tensor = self._encode_and_transfer(content_tensor, style_pil, size)
            return tensor_to_pil(out_tensor)
        if alpha <= 0.001:
            return tensor_to_pil(content_tensor)

        styled_tensor = self._encode_and_transfer(content_tensor, style_pil, size)
        blended       = alpha * styled_tensor + (1 - alpha) * content_tensor
        return tensor_to_pil(blended.clamp(0, 1))

    # ── public: region-masked (SAM2 hook) ────────────────────────────────────
    def transfer_masked(
        self,
        content_pil: Image.Image,
        style_pil:   Image.Image,
        mask_pil:    Image.Image,
        alpha:       float = 1.0,
        size:        int   = 256,
    ) -> Image.Image:
        """
        Stylize only the region specified by mask_pil (white = stylize).
        Pixels outside the mask are kept from the original content.

        Uses the same pixel-space alpha blending as transfer() — alpha controls
        the style strength INSIDE the mask region, the outside is untouched.

        Plug-in point for SAM2 integration: the SAM2 mask (PIL 'L' mode) feeds
        directly in here, so Tab 3 can switch between AdaIN and MicroAST without
        any changes to the SAM2 pipeline itself.
        """
        if content_pil is None or style_pil is None or mask_pil is None:
            return None

        content_tensor = pil_to_tensor(content_pil, size=size)
        styled_tensor  = self._encode_and_transfer(content_tensor, style_pil, size)

        # Apply pixel-space alpha blend first (same as transfer()).
        if alpha >= 0.999:
            effective_styled = styled_tensor
        elif alpha <= 0.001:
            effective_styled = content_tensor
        else:
            effective_styled = alpha * styled_tensor + (1 - alpha) * content_tensor

        # Resize mask to processing resolution.
        mask_resized = mask_pil.convert("L").resize((size, size), Image.NEAREST)
        mask_tensor  = transforms.ToTensor()(mask_resized).to(device)       # (1, H, W)

        # Composite: blended-styled * mask + content * (1 - mask)
        composite = effective_styled * mask_tensor + content_tensor * (1 - mask_tensor)
        return tensor_to_pil(composite.clamp(0, 1))

    # ── cache management ─────────────────────────────────────────────────────
    def clear_style_cache(self):
        """Drop the cached style signals. Call if you want to force re-encoding."""
        self._style_cache_key  = None
        self._style_cache_vals = None
