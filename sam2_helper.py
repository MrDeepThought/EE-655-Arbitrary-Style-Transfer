"""
sam2_helper.py — SAM2 Segmentation Wrapper
--------------------------------------------
Wraps Meta's SAM2 library for image-mode segmentation:

  Image mode  (Tab 3 — Region-Based Style Transfer)
     - SAM2RegionSelector.encode_image(pil)       → prepares image for clicking
     - SAM2RegionSelector.predict_mask(x, y)      → returns binary PIL mask
     - SAM2RegionSelector.predict_mask_with_box() → box-prompted alternative

Both classes follow the same pattern as AdaINStyleTransfer in adain.py:
    - Constructed once at startup
    - Methods are stateless (image mode)
    - All outputs are PIL Images or numpy arrays — no torch tensors leak out

Graceful degradation:
    If sam2 is not installed, SAM2_AVAILABLE = False.
    Tab 3 catches this and shows an install message instead of crashing.

Install SAM2:
    pip install git+https://github.com/facebookresearch/sam2.git
    # Then download checkpoints:
    # sam2.1_hiera_small.pt  (fast, good for CPU/low VRAM)
    # sam2.1_hiera_large.pt  (best quality, needs GPU)
    # https://github.com/facebookresearch/sam2?tab=readme-ov-file#download-checkpoints

Checkpoint paths are resolved relative to this script's directory:
    models/sam2/sam2.1_hiera_small.pt
    models/sam2/sam2.1_hiera_large.pt  (optional)
"""

from __future__ import annotations

import gc
import os
import numpy as np
from PIL import Image, ImageFilter
from typing import Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Optional SAM2 import — graceful degradation if not installed
# ─────────────────────────────────────────────────────────────────────────────
SAM2_AVAILABLE = False
try:
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_AVAILABLE = True
    print("[SAM2] sam2 library found.")
except ImportError:
    print("[SAM2] sam2 library NOT found. Tab 3 (Region-Based) will show install instructions.")


# ─────────────────────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────────────────────
def _get_device() -> str:
    if not SAM2_AVAILABLE:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# MASK UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def mask_to_pil(mask_np: np.ndarray) -> Image.Image:
    """
    Convert a (H, W) boolean or 0/1 float numpy mask to a PIL 'L' image.
    White (255) = region to style, Black (0) = keep original.
    """
    arr = (mask_np.astype(np.float32) * 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def feather_mask(mask_pil: Image.Image, radius: int = 4) -> Image.Image:
    """
    Soften mask edges with a Gaussian blur for natural-looking compositing.
    radius=0 → hard edges, radius>0 → soft feathered edges.
    """
    if radius <= 0:
        return mask_pil
    return mask_pil.filter(ImageFilter.GaussianBlur(radius=radius))


def mask_to_rgba_overlay(
    mask_pil: Image.Image,
    color: Tuple[int, int, int] = (255, 100, 50),
    alpha: int = 140,
) -> Image.Image:
    """
    Create a colored RGBA overlay for visualizing a mask over the content image.
    Used to show the user which region is selected.

    Args:
        mask_pil: 'L' mode mask image
        color:    RGB tint for the selected region
        alpha:    opacity of the overlay (0 = transparent, 255 = opaque)

    Returns:
        RGBA PIL Image — transparent outside mask, tinted inside
    """
    mask_arr = np.array(mask_pil)
    overlay  = np.zeros((*mask_arr.shape, 4), dtype=np.uint8)
    overlay[mask_arr > 127] = [*color, alpha]
    return Image.fromarray(overlay, mode="RGBA")


_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def composite_regions(
    content_pil:    Image.Image,
    styled_regions: list,          
    feather_radius: int = 4,
) -> Image.Image:
    """
    Composite multiple styled regions over the original content image.

    styled_regions is a list of (styled_pil, mask_pil) pairs.
    Regions are applied in order — later regions paint over earlier ones
    where masks overlap.

    Args:
        content_pil:    original content image (PIL RGB)
        styled_regions: list of (styled_image, mask) pairs
        feather_radius: blur radius for mask edges

    Returns:
        Final composited PIL Image (RGB)
    """
    result = content_pil.copy().convert("RGB")
    for styled_pil, mask_pil in styled_regions:
        w, h    = content_pil.size
        mask    = mask_pil.convert("L").resize((w, h), Image.NEAREST)
        mask    = feather_mask(mask, radius=feather_radius)
        styled  = styled_pil.convert("RGB").resize((w, h), _LANCZOS)

        result = Image.composite(styled, result, mask)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# SAM2RegionSelector — Image Mode (Tab 3)
# ─────────────────────────────────────────────────────────────────────────────

class SAM2RegionSelector:
    """
    Wraps SAM2ImagePredictor for point-prompted segmentation on a single image.

    Workflow:
        selector = SAM2RegionSelector(checkpoint_path, config_path)

        # Once per image:
        selector.encode_image(content_pil)

        # For each user click:
        mask_pil = selector.predict_mask(x, y)

        # Clear state between images:
        selector.reset()

    The predictor keeps the image embedding cached after encode_image() —
    multiple clicks on the same image are fast (no re-encoding).
    """

    def __init__(self, checkpoint_path: str, config_path: str = "configs/sam2.1/sam2.1_hiera_s.yaml"):
        if not SAM2_AVAILABLE:
            raise RuntimeError(
                "SAM2 is not installed. Run: "
                "pip install git+https://github.com/facebookresearch/sam2.git"
            )

        self.device          = _get_device()
        self._image_encoded  = False
        self._current_size   = None

        sam_model       = build_sam2(config_path, checkpoint_path, device=self.device)
        self.predictor  = SAM2ImagePredictor(sam_model)
        print(f"[SAM2] SAM2RegionSelector ready on: {self.device}")

    # ── encode ────────────────────────────────────────────────────────────────

    def encode_image(self, content_pil: Image.Image) -> None:
        """
        Encode a PIL image into SAM2's image embedding.
        Must be called once before any predict_mask() calls.
        Call again if the image changes.
        """
        img_np               = np.array(content_pil.convert("RGB"))
        self._current_size   = content_pil.size     # (W, H)
        self._image_encoded  = True
        with torch.no_grad():
            self.predictor.set_image(img_np)

    # ── predict ───────────────────────────────────────────────────────────────

    def predict_mask(
        self,
        x: float,
        y: float,
        multimask: bool = False,
    ) -> Image.Image | None:
        """
        Generate a segmentation mask from a single click point.

        Args:
            x, y:      click coordinates in the original image's pixel space
            multimask: if True, return the highest-scoring of SAM2's 3 candidates
                       if False, return the single best mask

        Returns:
            PIL 'L' mode mask (white = selected region), or None if not encoded.
        """
        if not self._image_encoded:
            return None

        point_coords = np.array([[x, y]], dtype=np.float32)
        point_labels = np.array([1], dtype=np.int32)   # 1 = foreground click

        with torch.no_grad():
            masks, scores, _ = self.predictor.predict(
                point_coords     = point_coords,
                point_labels     = point_labels,
                multimask_output = multimask,
            )

        # Pick the highest-scoring mask
        best_idx  = int(np.argmax(scores))
        best_mask = masks[best_idx]          # (H, W) bool
        return mask_to_pil(best_mask)

    def predict_mask_with_box(
        self,
        x1: float, y1: float,
        x2: float, y2: float,
    ) -> Image.Image | None:
        """
        Generate a mask from a bounding box instead of a point click.
        Useful for larger regions.

        Args:
            x1, y1: top-left corner
            x2, y2: bottom-right corner

        Returns:
            PIL 'L' mode mask
        """
        if not self._image_encoded:
            return None

        box = np.array([x1, y1, x2, y2], dtype=np.float32)

        with torch.no_grad():
            masks, scores, _ = self.predictor.predict(
                box              = box[None, :],
                multimask_output = False,
            )

        best_idx = int(np.argmax(scores))
        return mask_to_pil(masks[best_idx])

    # ── state ─────────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear cached image embedding. Call between different content images."""
        self._image_encoded = False
        self._current_size  = None
        try:
            self.predictor.reset_predictor()
        except Exception as e:
            print(f"[SAM2] Warning: reset_predictor() failed: {e}")
        gc.collect()

    @property
    def is_ready(self) -> bool:
        """True if an image has been encoded and masks can be predicted."""
        return self._image_encoded