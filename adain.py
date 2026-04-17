"""
adain.py — AdaIN Style Transfer Module
---------------------------------------
Contains all model definitions, the AdaIN operation, image utilities, and the core inference logic.

Designed to be imported into gradio_app.py (or any other interface):

    from adain import AdaINStyleTransfer

Usage:
    model = AdaINStyleTransfer(
        decoder_path="models/decoder.pth",
        vgg_path="models/vgg_normalised.pth",  # optional
    )

    # Static image
    output_pil = model.transfer(content_pil, style_pil, alpha=1.0, size=256)

    # Streaming (webcam frame)
    output_pil = model.transfer(frame_pil, style_pil, alpha=1.0, size=128)

    # With a binary mask (PIL Image, same size as content) — for SAM2 integration
    output_pil = model.transfer_masked(content_pil, style_pil, mask_pil, alpha=1.0, size=256)
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# AdaIN OPERATION
# Equation: AdaIN(x, y) = sigma(y) * ((x - mu(x)) / sigma(x)) + mu(y)
# x = content features, y = style features
# Transfers style by aligning channel-wise mean and variance.
# ─────────────────────────────────────────────────────────────────────────────
def adain(content_feat: torch.Tensor, style_feat: torch.Tensor) -> torch.Tensor:
    """
    Adaptive Instance Normalization.

    Normalizes content features to zero mean / unit variance,
    then rescales and shifts using style feature statistics.

    Args:
        content_feat: (B, C, H, W) content feature maps from VGG encoder
        style_feat:   (B, C, H, W) style feature maps from VGG encoder

    Returns:
        (B, C, H, W) feature maps with content structure, style statistics
    """
    eps    = 1e-5
    c_mean = content_feat.mean(dim=[2, 3], keepdim=True)
    c_std  = content_feat.std(dim=[2, 3],  keepdim=True) + eps
    s_mean = style_feat.mean(dim=[2, 3],   keepdim=True)
    s_std  = style_feat.std(dim=[2, 3],    keepdim=True) + eps
    return s_std * (content_feat - c_mean) / c_std + s_mean


# ─────────────────────────────────────────────────────────────────────────────
# VGG ENCODER
# Fixed VGG-19 up to relu4_1, weights frozen.
# Encodes both content and style images into feature space.
# ─────────────────────────────────────────────────────────────────────────────
class VGGEncoder(nn.Module):
    """
    VGG-19 encoder truncated at relu4_1.
    Weights are frozen — used only for feature extraction.

    Args:
        vgg_path: path to vgg_normalised.pth weights file (optional).
                  If None, weights are randomly initialized (not recommended
                  for inference, fine for testing the pipeline).
    """

    def __init__(self, vgg_path: str = None):
        super().__init__()
        vgg = nn.Sequential(
            nn.Conv2d(3, 3, (1, 1)),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(3, 64, (3, 3)),
            nn.ReLU(),                                                  # relu1_1
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 64, (3, 3)),
            nn.ReLU(),                                                  # relu1_2
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 128, (3, 3)),
            nn.ReLU(),                                                  # relu2_1
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, (3, 3)),
            nn.ReLU(),                                                  # relu2_2
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 256, (3, 3)),
            nn.ReLU(),                                                  # relu3_1
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 512, (3, 3)),
            nn.ReLU(),                                                  # relu4_1
        )
        if vgg_path:
            vgg.load_state_dict(
                torch.load(vgg_path, map_location=device), strict=False
            )
            print(f"[AdaIN] Loaded VGG encoder from: {vgg_path}")
        else:
            print("[AdaIN] VGG encoder: no weights path provided, using random init.")

        self.slice = vgg
        # Freeze all encoder weights — never updated
        for param in self.slice.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.slice(x)


# ─────────────────────────────────────────────────────────────────────────────
# DECODER
# Mirrors the encoder architecture (no normalization layers — intentional).
# Trained to invert AdaIN output t back to pixel space.
# ─────────────────────────────────────────────────────────────────────────────
def build_decoder(decoder_path: str = None) -> nn.Sequential:
    """
    Build the AdaIN decoder network.

    Mirrors the VGG encoder with upsampling instead of pooling.
    Deliberately has NO BatchNorm or InstanceNorm layers —
    normalization in the decoder would force all outputs toward
    a single style, defeating the purpose of AdaIN.

    Args:
        decoder_path: path to decoder.pth weights file (required for inference).

    Returns:
        Decoder nn.Sequential, loaded and set to eval mode.
    """
    dec = nn.Sequential(
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 256, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 128, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 128, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 64, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 64, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 3, (3, 3)),
    )
    if decoder_path:
        dec.load_state_dict(torch.load(decoder_path, map_location=device))
        print(f"[AdaIN] Loaded decoder from: {decoder_path}")
    else:
        print("[AdaIN] Decoder: no weights path provided, using random init.")

    return dec.to(device).eval()


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def pil_to_tensor(img: Image.Image, size: int = 512) -> torch.Tensor:
    """
    Convert a PIL image to a normalised (0-1) float tensor on device.

    Args:
        img:  PIL Image (any mode — converted to RGB internally)
        size: resize both spatial dims to this value before conversion

    Returns:
        (1, 3, size, size) float tensor on the global device
    """
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),          # scales to [0, 1]
    ])
    return transform(img.convert("RGB")).unsqueeze(0).to(device)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Convert a (1, 3, H, W) float tensor back to a PIL Image.

    Args:
        tensor: output tensor from the decoder, values in [0, 1]

    Returns:
        PIL Image (RGB, uint8)
    """
    arr = tensor.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))


# ─────────────────────────────────────────────────────────────────────────────
# AdaINStyleTransfer — Main Class
# Wraps encoder, decoder, and inference logic in one importable object.
# ─────────────────────────────────────────────────────────────────────────────
class AdaINStyleTransfer:
    """
    High-level wrapper for AdaIN style transfer.

    Initialise once, call transfer() or transfer_masked() as many times as needed.

    Args:
        decoder_path: path to decoder.pth  (required for real inference)
        vgg_path:     path to vgg_normalised.pth  (optional but recommended)

    Example:
        model = AdaINStyleTransfer(
            decoder_path="models/decoder.pth",
            vgg_path="models/vgg_normalised.pth",
        )
        out = model.transfer(content_pil, style_pil, alpha=0.8, size=256)
    """

    def __init__(self, decoder_path: str, vgg_path: str = None):
        self.encoder = VGGEncoder(vgg_path=vgg_path).to(device).eval()
        self.decoder = build_decoder(decoder_path)
        print(f"[AdaIN] Ready on device: {device}")

    # ── core feature-space inference ─────────────────────────────────────────
    def _encode_and_transfer(
        self,
        content_tensor: torch.Tensor,
        style_tensor:   torch.Tensor,
        alpha:          float,
    ) -> torch.Tensor:
        """
        Shared logic: encode both inputs, apply AdaIN + alpha blend, decode.

        Returns:
            (1, 3, H, W) output tensor, values in [0, 1]
        """
        content_feat = self.encoder(content_tensor)
        style_feat   = self.encoder(style_tensor)

        # AdaIN feature transfer
        t = adain(content_feat, style_feat)

        # Alpha blend: alpha=1 → full style, alpha=0 → pure content
        # Equation: t = alpha * AdaIN(f(c), f(s)) + (1 - alpha) * f(c)
        t = alpha * t + (1 - alpha) * content_feat

        return self.decoder(t).clamp(0, 1)

    # ── public: static image transfer ────────────────────────────────────────
    def transfer(
        self,
        content_pil: Image.Image,
        style_pil:   Image.Image,
        alpha:       float = 1.0,
        size:        int   = 256,
    ) -> Image.Image:
        """
        Apply style transfer to a static PIL image.

        Args:
            content_pil: content image (PIL)
            style_pil:   style image (PIL)
            alpha:       style strength in [0, 1]
            size:        resolution to resize both images to before processing

        Returns:
            Stylized PIL Image
        """
        if content_pil is None or style_pil is None:
            return None

        content_tensor = pil_to_tensor(content_pil, size=size)
        style_tensor   = pil_to_tensor(style_pil,   size=size)

        with torch.no_grad():
            output = self._encode_and_transfer(content_tensor, style_tensor, alpha)

        return tensor_to_pil(output)

    # ── public: masked / region-aware transfer ────────────────────────────────
    def transfer_masked(
        self,
        content_pil: Image.Image,
        style_pil:   Image.Image,
        mask_pil:    Image.Image,
        alpha:       float = 1.0,
        size:        int   = 256,
    ) -> Image.Image:
        """
        Apply style transfer only inside the mask region.
        Pixels outside the mask are taken from the original content image.

        This is the hook for SAM2 integration:
            - SAM2 produces a binary mask (white = region to style)
            - Pass that mask here as mask_pil

        Args:
            content_pil: content image (PIL)
            style_pil:   style image (PIL)
            mask_pil:    binary mask (PIL, white = stylize, black = keep original)
            alpha:       style strength in [0, 1]
            size:        resolution to process at

        Returns:
            Composite PIL Image — styled inside mask, original outside
        """
        if content_pil is None or style_pil is None or mask_pil is None:
            return None

        content_tensor = pil_to_tensor(content_pil, size=size)
        style_tensor   = pil_to_tensor(style_pil,   size=size)

        with torch.no_grad():
            styled_tensor = self._encode_and_transfer(content_tensor, style_tensor, alpha)

        # Resize mask to match processing resolution, convert to float tensor [0,1]
        mask_resized = mask_pil.convert("L").resize((size, size), Image.NEAREST)
        mask_tensor  = transforms.ToTensor()(mask_resized).to(device)  # (1, H, W)

        # Composite: styled * mask + content * (1 - mask)
        composite = styled_tensor * mask_tensor + content_tensor * (1 - mask_tensor)

        return tensor_to_pil(composite.clamp(0, 1))