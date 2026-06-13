"""
mask_utils.py — Post-SAM3 mask processing, NMS, and scoring.

WHY two-stage NMS?
    Stage 1 (bounding-box NMS in proposal_utils.py):
        Fast, runs before SAM3 to avoid expensive decoding of duplicate boxes.
    Stage 2 (pixel-level mask NMS here):
        Accurate.  SAM3 masks from adjacent prompts can still overlap
        significantly even when their prompt boxes had low IoU.

Combined scoring:
    CLIP gives us text-alignment confidence.
    SAM3 gives us mask-quality confidence (predicted IOU).
    We fuse them as a weighted average: α·CLIP + (1-α)·SAM.
    Default α=0.6 favours text alignment for open-vocabulary tasks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from clip_sam.models.sam3_segmentor import MaskResult
from clip_sam.utils.proposal_utils import mask_iou

logger = logging.getLogger(__name__)


@dataclass
class SegmentationInstance:
    """
    Final output object representing a single detected + segmented instance.

    Attributes:
        mask: Binary mask (H, W) dtype bool.
        bbox: Tight bounding box (x1, y1, x2, y2) derived from the mask.
        clip_score: CLIP cosine similarity of the source patch.
        sam_score: SAM3's predicted mask-quality IOU score.
        combined_score: Weighted fusion of clip_score and sam_score.
        area: Foreground pixel count.
        label: The text query that produced this detection.
    """
    mask: np.ndarray
    bbox: Tuple[int, int, int, int]
    clip_score: float
    sam_score: float
    combined_score: float
    area: int
    label: str


def compute_combined_score(
    clip_score: float,
    sam_score: float,
    alpha: float = 0.6,
) -> float:
    """
    Fuse CLIP and SAM3 scores into a single ranking metric.

    Formula: combined = α·clip + (1-α)·sam

    Args:
        clip_score: CLIP cosine similarity ∈ [0, 1].
        sam_score: SAM3 mask-quality IOU score ∈ [0, 1].
        alpha: Weight for CLIP score (default 0.6).

    Returns:
        Combined score ∈ [0, 1].
    """
    return alpha * clip_score + (1 - alpha) * sam_score


def build_instances(
    mask_results: List[MaskResult],
    clip_scores: List[float],
    label: str,
    alpha: float = 0.6,
) -> List[SegmentationInstance]:
    """
    Convert SAM3 MaskResults into SegmentationInstances with combined scores.

    Args:
        mask_results: Raw SAM3 outputs.
        clip_scores: Corresponding CLIP scores for each prompt box.
                     Must be the same length as mask_results.
        label: The text query string.
        alpha: Score fusion weight.

    Returns:
        List of SegmentationInstance, sorted by combined_score descending.
    """
    assert len(mask_results) == len(clip_scores), (
        f"mask_results ({len(mask_results)}) and clip_scores ({len(clip_scores)}) "
        "must have the same length."
    )

    instances: List[SegmentationInstance] = []
    for mr, cs in zip(mask_results, clip_scores):
        combined = compute_combined_score(cs, mr.score, alpha)
        instances.append(
            SegmentationInstance(
                mask=mr.mask,
                bbox=mr.bbox,
                clip_score=cs,
                sam_score=mr.score,
                combined_score=combined,
                area=mr.area,
                label=label,
            )
        )

    instances.sort(key=lambda x: x.combined_score, reverse=True)
    return instances


def nms_masks(
    instances: List[SegmentationInstance],
    iou_threshold: float = 0.4,
    ioa_threshold: float = 0.8,
) -> List[SegmentationInstance]:
    """
    Greedy pixel-level mask NMS: suppress duplicate and nested instances.

    Instances must be sorted by combined_score descending.
    Suppresses masks if IoU > iou_threshold OR if IoA (Intersection over Minimum Area) > ioa_threshold
    to handle SAM3's tendency to predict sub-parts of the same object.

    Args:
        instances: Sorted segmentation instances.
        iou_threshold: Pixel-mask IoU suppression threshold.
        ioa_threshold: Pixel-mask IoA (nested) suppression threshold.

    Returns:
        Filtered list of SegmentationInstance.
    """
    if len(instances) <= 1:
        return instances

    kept: List[SegmentationInstance] = []
    suppressed = [False] * len(instances)

    for i, inst in enumerate(instances):
        if suppressed[i]:
            continue
        kept.append(inst)
        area_i = inst.area
        for j in range(i + 1, len(instances)):
            if not suppressed[j]:
                intersection = np.logical_and(inst.mask, instances[j].mask).sum()
                if intersection > 0:
                    area_j = instances[j].area
                    union = area_i + area_j - intersection
                    iou = intersection / union if union > 0 else 0.0
                    ioa = intersection / min(area_i, area_j) if min(area_i, area_j) > 0 else 0.0
                    
                    if iou > iou_threshold or ioa > ioa_threshold:
                        suppressed[j] = True

    logger.debug(
        "nms_masks: %d → %d instances (iou_thr=%.2f, ioa_thr=%.2f)",
        len(instances),
        len(kept),
        iou_threshold,
        ioa_threshold,
    )
    return kept


def filter_by_area(
    instances: List[SegmentationInstance],
    min_area: int = 200,
    max_area: int | None = None,
    max_ratio: float | None = None,
) -> List[SegmentationInstance]:
    """
    Remove instances with mask area outside the acceptable range.

    Args:
        instances: Input instances.
        min_area: Minimum foreground pixels.
        max_area: Maximum foreground pixels (None = no upper limit).
        max_ratio: Maximum mask area as a fraction of total image pixels
                   (e.g. 0.9 drops masks covering >90% of the image).
                   Derived from the mask shape, so no image size arg needed.
                   None = no upper-ratio limit.

    Returns:
        Filtered list.
    """
    result = [i for i in instances if i.area >= min_area]
    if max_area is not None:
        result = [i for i in result if i.area <= max_area]
    if max_ratio is not None:
        filtered = []
        for inst in result:
            total_pixels = inst.mask.size  # H * W
            if total_pixels > 0 and (inst.area / total_pixels) <= max_ratio:
                filtered.append(inst)
        result = filtered
    return result
