"""
proposal_utils.py — Bounding-box NMS and candidate management.

WHY a separate utility module?
    NMS logic is shared between the CLIP candidate stage and post-SAM3
    mask stage.  Keeping it here avoids duplication and makes it
    independently testable.

NMS Strategy — Two-Stage:
    Stage 1 (pre-SAM3):  Fast bounding-box IoU NMS on CLIP patches.
                         Purpose: avoid sending heavily overlapping patches
                         to SAM3 (each SAM3 call costs ~20ms).
    Stage 2 (post-SAM3): Pixel-level mask IoU NMS on final masks.
                         Purpose: eliminate duplicate instance detections.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

from clip_sam.models.types import ScoredPatch

logger = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]   # (x1, y1, x2, y2)

def expand_box(box: BBox, img_w: int, img_h: int, factor: float = 0.12) -> BBox:
    """
    Expand a bounding box by a given factor in all directions.
    Giving SAM3 slightly more context often improves the mask quality,
    especially if the original CLIP patch truncated the object.

    Args:
        box: (x1, y1, x2, y2)
        img_w: Image width
        img_h: Image height
        factor: Expansion factor (e.g., 0.12 = 12% larger)
    """
    x1, y1, x2, y2 = box
    w, h = (x2 - x1) * factor, (y2 - y1) * factor
    
    return (
        max(0, int(x1 - w)),
        max(0, int(y1 - h)),
        min(img_w, int(x2 + w)),
        min(img_h, int(y2 + h))
    )


# ── Bounding-Box IoU ─────────────────────────────────────────────────────────

def bbox_iou(box_a: BBox, box_b: BBox) -> float:
    """
    Compute intersection-over-union for two axis-aligned bounding boxes.

    Args:
        box_a: (x1, y1, x2, y2)
        box_b: (x1, y1, x2, y2)

    Returns:
        IoU ∈ [0, 1].
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ── Pre-SAM NMS (bounding-box level) ─────────────────────────────────────────

def nms_patches(
    patches: List[ScoredPatch],
    iou_threshold: float = 0.5,
    top_k: int = 20,
) -> List[ScoredPatch]:
    """
    Non-maximum suppression on CLIP-scored patches using bounding-box IoU.

    Patches are assumed sorted by score descending (CLIPEncoder guarantees this).
    Greedy NMS: keep the highest-scoring patch, suppress all others with
    IoU > threshold.

    Args:
        patches: CLIP candidate patches, sorted by score descending.
        iou_threshold: Suppress patches with IoU above this threshold.
        top_k: Maximum number of patches to retain after NMS.

    Returns:
        Filtered list of ScoredPatch, at most top_k entries.
    """
    if not patches:
        return []

    kept: List[ScoredPatch] = []
    suppressed = [False] * len(patches)

    for i, patch in enumerate(patches):
        if suppressed[i]:
            continue
        kept.append(patch)
        if len(kept) >= top_k:
            break
        for j in range(i + 1, len(patches)):
            if not suppressed[j]:
                iou = bbox_iou(patch.bbox, patches[j].bbox)
                if iou > iou_threshold:
                    suppressed[j] = True

    logger.debug("nms_patches: %d → %d candidates (iou_thr=%.2f)", len(patches), len(kept), iou_threshold)
    return kept


# ── Post-SAM NMS (mask level) ─────────────────────────────────────────────────

def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """
    Pixel-level intersection-over-union between two binary masks.

    WHY pixel IoU instead of box IoU post-SAM?
        SAM3 often produces non-rectangular masks with concave shapes.
        Box IoU overestimates overlap; pixel IoU is exact.
        Cost: O(H×W) per pair — acceptable for ≤20 masks.

    Args:
        mask_a: Boolean array shape (H, W).
        mask_b: Boolean array shape (H, W).

    Returns:
        IoU ∈ [0, 1].
    """
    intersection = np.logical_and(mask_a, mask_b).sum()
    if intersection == 0:
        return 0.0
    union = np.logical_or(mask_a, mask_b).sum()
    return float(intersection) / float(union) if union > 0 else 0.0


def patches_to_boxes(patches: List[ScoredPatch]) -> List[BBox]:
    """Extract raw bounding-box tuples from a list of ScoredPatch."""
    return [p.bbox for p in patches]
