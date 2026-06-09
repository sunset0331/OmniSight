"""
visualization.py — Overlay masks and labels onto images for output.

Design decisions:
  - Random-but-distinct colours: seeded by label hash so the same class
    always gets the same colour across frames (important for video workflows).
  - Separate overlay + label functions so callers can compose them selectively.
  - Returns np.ndarray (BGR, uint8) — directly writable by OpenCV / API encoder.
"""

from __future__ import annotations

import base64
import hashlib
import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from clip_sam.utils.mask_utils import SegmentationInstance

logger = logging.getLogger(__name__)

# Colour palette — 20 visually distinct colours (BGR)
_PALETTE = [
    (230, 25, 75),   (60, 180, 75),   (255, 225, 25),  (0, 130, 200),
    (245, 130, 48),  (145, 30, 180),  (70, 240, 240),  (240, 50, 230),
    (210, 245, 60),  (250, 190, 212), (0, 128, 128),   (220, 190, 255),
    (170, 110, 40),  (255, 250, 200), (128, 0, 0),     (170, 255, 195),
    (128, 128, 0),   (255, 215, 180), (0, 0, 128),     (128, 128, 128),
]


def _label_colour(label: str) -> Tuple[int, int, int]:
    """Deterministic colour from label string (same label → same colour)."""
    idx = int(hashlib.md5(label.encode()).hexdigest(), 16) % len(_PALETTE)
    r, g, b = _PALETTE[idx]
    return (b, g, r)  # OpenCV expects BGR


def draw_masks_on_image(
    image: np.ndarray,
    instances: List[SegmentationInstance],
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Blend coloured mask overlays onto the image.

    Args:
        image: BGR uint8 image, shape (H, W, 3).
        instances: Detected segmentation instances.
        alpha: Mask opacity ∈ [0, 1].  0=invisible, 1=opaque.

    Returns:
        New BGR uint8 image with masks blended in.
    """
    output = image.copy()

    for inst in instances:
        colour = _label_colour(inst.label)
        coloured_mask = np.zeros_like(image)
        coloured_mask[inst.mask] = colour
        output = cv2.addWeighted(output, 1.0, coloured_mask, alpha, 0)

    return output


def draw_labels(
    image: np.ndarray,
    instances: List[SegmentationInstance],
    font_scale: float = 0.55,
) -> np.ndarray:
    """
    Draw bounding boxes and confidence labels on the image.

    Args:
        image: BGR uint8 image (already has masks if desired).
        instances: Detected segmentation instances.
        font_scale: OpenCV font scale.

    Returns:
        Image with bounding boxes and text labels drawn.
    """
    output = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1

    for inst in instances:
        x1, y1, x2, y2 = inst.bbox
        colour = _label_colour(inst.label)

        # Bounding box
        cv2.rectangle(output, (x1, y1), (x2, y2), colour, 2)

        # Label background + text
        text = f"{inst.label} {inst.combined_score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(output, (x1, y1 - th - 6), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(
            output, text,
            (x1 + 2, y1 - 4),
            font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA,
        )

    return output


def annotate_image(
    image: Image.Image,
    instances: List[SegmentationInstance],
    alpha: float = 0.4,
    font_scale: float = 0.55,
) -> np.ndarray:
    """
    Full annotation pipeline: PIL → masks → labels → BGR ndarray.

    Args:
        image: Input PIL image.
        instances: Segmentation instances to visualise.
        alpha: Mask overlay opacity.
        font_scale: Label font scale.

    Returns:
        Annotated BGR uint8 ndarray.
    """
    bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    bgr = draw_masks_on_image(bgr, instances, alpha=alpha)
    bgr = draw_labels(bgr, instances, font_scale=font_scale)
    return bgr


def encode_image_base64(image_bgr: np.ndarray, fmt: str = ".jpg") -> str:
    """
    Encode a BGR OpenCV image to a base64 JPEG/PNG string.

    Used by the FastAPI endpoint to embed the annotated image in JSON.

    Args:
        image_bgr: BGR uint8 ndarray.
        fmt: Output format (".jpg" or ".png").

    Returns:
        Base64-encoded string (no data URI prefix).
    """
    success, buffer = cv2.imencode(fmt, image_bgr)
    if not success:
        raise RuntimeError(f"cv2.imencode failed with format '{fmt}'")
    return base64.b64encode(buffer).decode("utf-8")


def save_annotated_image(image_bgr: np.ndarray, path: str) -> None:
    """Write an annotated BGR image to disk."""
    cv2.imwrite(path, image_bgr)
    logger.info("Saved annotated image → %s", path)
