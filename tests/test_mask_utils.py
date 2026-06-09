"""
test_mask_utils.py — Unit tests for mask NMS, IoU, and scoring utilities.
No GPU or model loading required.
"""

from __future__ import annotations

import numpy as np
import pytest

from clip_sam.utils.mask_utils import (
    SegmentationInstance,
    build_instances,
    compute_combined_score,
    filter_by_area,
    nms_masks,
)
from clip_sam.utils.proposal_utils import bbox_iou, mask_iou, nms_patches
from clip_sam.models.clip_encoder import ScoredPatch
from clip_sam.models.sam3_segmentor import MaskResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_mask(h: int, w: int, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Create a binary mask with a rectangular foreground region."""
    mask = np.zeros((h, w), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


def _make_mask_result(
    h: int, w: int, x1: int, y1: int, x2: int, y2: int, score: float = 0.8
) -> MaskResult:
    mask = _make_mask(h, w, x1, y1, x2, y2)
    area = int(mask.sum())
    return MaskResult(
        mask=mask, score=score, bbox=(x1, y1, x2, y2), area=area, prompt_bbox=(x1, y1, x2, y2)
    )


# ── bbox_iou Tests ────────────────────────────────────────────────────────────

def test_bbox_iou_identical():
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_bbox_iou_no_overlap():
    assert bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)


def test_bbox_iou_partial():
    # 5×10 overlap, union = 10×10 + 10×10 - 5×10 = 150
    iou = bbox_iou((0, 0, 10, 10), (5, 0, 15, 10))
    assert 0.0 < iou < 1.0


# ── mask_iou Tests ────────────────────────────────────────────────────────────

def test_mask_iou_identical():
    mask = _make_mask(50, 50, 10, 10, 30, 30)
    assert mask_iou(mask, mask) == pytest.approx(1.0)


def test_mask_iou_no_overlap():
    m1 = _make_mask(100, 100, 0, 0, 30, 30)
    m2 = _make_mask(100, 100, 50, 50, 80, 80)
    assert mask_iou(m1, m2) == pytest.approx(0.0)


def test_mask_iou_half_overlap():
    m1 = _make_mask(100, 100, 0, 0, 50, 50)
    m2 = _make_mask(100, 100, 25, 0, 75, 50)
    # overlap = 25×50 = 1250; union = 50×50 + 50×50 - 1250 = 3750
    expected = 1250 / 3750
    assert mask_iou(m1, m2) == pytest.approx(expected, rel=1e-3)


# ── nms_patches Tests ─────────────────────────────────────────────────────────

def test_nms_patches_keeps_highest():
    patches = [
        ScoredPatch(bbox=(0, 0, 50, 50), score=0.9, scale=50),
        ScoredPatch(bbox=(5, 5, 55, 55), score=0.7, scale=50),  # overlaps heavily
        ScoredPatch(bbox=(200, 200, 250, 250), score=0.6, scale=50),  # no overlap
    ]
    kept = nms_patches(patches, iou_threshold=0.5)
    assert len(kept) == 2
    assert kept[0].score == 0.9  # highest kept
    assert kept[1].bbox == (200, 200, 250, 250)


def test_nms_patches_top_k():
    patches = [ScoredPatch((i * 100, 0, i * 100 + 50, 50), 0.9 - i * 0.01, 50) for i in range(30)]
    kept = nms_patches(patches, iou_threshold=0.5, top_k=5)
    assert len(kept) <= 5


# ── combined_score Tests ──────────────────────────────────────────────────────

def test_combined_score_alpha_0():
    # alpha=0 means only SAM score matters
    assert compute_combined_score(0.0, 0.8, alpha=0.0) == pytest.approx(0.8)


def test_combined_score_alpha_1():
    # alpha=1 means only CLIP score matters
    assert compute_combined_score(0.7, 0.0, alpha=1.0) == pytest.approx(0.7)


def test_combined_score_default():
    # 0.6 * 0.8 + 0.4 * 0.6 = 0.48 + 0.24 = 0.72
    assert compute_combined_score(0.8, 0.6, alpha=0.6) == pytest.approx(0.72)


# ── nms_masks Tests ───────────────────────────────────────────────────────────

def _make_instance(
    h: int, w: int, x1: int, y1: int, x2: int, y2: int, score: float
) -> SegmentationInstance:
    mask = _make_mask(h, w, x1, y1, x2, y2)
    return SegmentationInstance(
        mask=mask, bbox=(x1, y1, x2, y2),
        clip_score=score, sam_score=score, combined_score=score,
        area=int(mask.sum()), label="test"
    )


def test_nms_masks_suppresses_duplicate():
    """Two identical masks → only the higher-scored one survives."""
    inst1 = _make_instance(100, 100, 10, 10, 50, 50, score=0.9)
    inst2 = _make_instance(100, 100, 10, 10, 50, 50, score=0.6)
    result = nms_masks([inst1, inst2], iou_threshold=0.5)
    assert len(result) == 1
    assert result[0].combined_score == 0.9


def test_nms_masks_keeps_non_overlapping():
    inst1 = _make_instance(200, 200, 0, 0, 50, 50, score=0.9)
    inst2 = _make_instance(200, 200, 100, 100, 150, 150, score=0.8)
    result = nms_masks([inst1, inst2], iou_threshold=0.5)
    assert len(result) == 2


# ── filter_by_area Tests ──────────────────────────────────────────────────────

def test_filter_by_area_removes_small():
    inst_small = _make_instance(100, 100, 10, 10, 12, 12, score=0.9)  # 4 pixels
    inst_large = _make_instance(100, 100, 10, 10, 50, 50, score=0.8)  # 1600 pixels
    result = filter_by_area([inst_small, inst_large], min_area=100)
    assert len(result) == 1
    assert result[0].area == inst_large.area
