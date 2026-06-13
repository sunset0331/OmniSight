"""
config.py — Typed configuration for the CLIP + SAM3 pipeline.

WHY a dedicated config module?
    Baking magic numbers into model classes creates brittle code and makes
    hyperparameter sweeps impossible.  A single dataclass here means every
    threshold, scale, and batch size is visible, version-controlled, and
    overridable at runtime (e.g. from the FastAPI request body).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class CLIPConfig:
    """Configuration for the CLIP encoder and region-proposal stage."""

    # ── Model ─────────────────────────────────────────────────────────────
    model_name: str = "ViT-L/14"
    """CLIP model variant.  ViT-B/32 is the best speed/quality trade-off;
    ViT-L/14 is higher quality but ~3× slower and needs more VRAM."""

    # ── Multi-scale grid scoring ───────────────────────────────────────────
    patch_scales: List[int] = field(default_factory=lambda: [32, 64, 96, 128, 160, 224, 320])
    """Patch sizes (pixels) at which the image is divided into a grid.
    Removed 256px — it spans >25% of a typical image and causes CLIP to score
    background+group context patches highly, swamping individual detections.
    64–96px catches small/partial people; 128–160px catches full-body crops."""

    stride_ratio: float = 0.5
    """Overlap between adjacent patches as a fraction of the patch size.
    0.5 = 50% overlap.  Lower values = more patches, better coverage, slower."""

    batch_size: int = 32
    """Patches are batched before CLIP inference to saturate GPU memory.
    Reduce if you get OOM errors on small-VRAM cards."""

    clip_score_threshold: float = 0.15
    """Minimum CLIP cosine similarity to treat a patch as a candidate.
    Typical values: 0.20–0.25.  ViT-B/32 raw cosine sims for genuine patches
    land in the 0.20–0.24 range, so keep this at or below 0.23.
    NOTE: when negative_queries are used, scores are adjusted (positive - mean_neg)
    before clamping — the threshold applies to the adjusted score."""

    top_k_candidates: int = 30
    """Maximum candidates forwarded to SAM3 after CLIP scoring + NMS.
    15 balances coverage (enough to catch all people in a crowd) vs.
    inference time (each SAM3 decode is ~20ms)."""


    pre_nms_iou_threshold: float = 0.5
    """IoU threshold for bounding-box NMS applied to CLIP candidates
    BEFORE passing them to SAM3.  Eliminates redundant adjacent patches."""


@dataclass
class SAM3Config:
    """Configuration for the SAM3 segmentation stage."""

    # ── Model ─────────────────────────────────────────────────────────────
    hf_model_id: str = "facebook/sam3"
    """HuggingFace model ID (gated — requires approved HF token).

    Both model families load from the SAME checkpoint:
      Sam3Model         (PCS) — loaded for predict_from_text()
      Sam3TrackerModel  (PVS) — loaded for predict_from_boxes()

    Switch to 'facebook/sam3.1' for the March-2026 update which adds
    object multiplexing — track up to 16 objects in a single forward pass."""

    # ── Inference ─────────────────────────────────────────────────────────
    sam_score_threshold: float = 0.5
    """SAM3's own mask-quality score threshold.  Each prediction comes with
    an IOU-quality score; we discard masks below this."""

    multimask_output: bool = True
    """If True, SAM3 returns 3 candidate masks per prompt and we pick the
    best.  Set False for deterministic single-mask output (slightly faster)."""

    max_mask_area_ratio: float = 0.9
    """Discard masks that cover more than this fraction of the image.
    Guards against degenerate 'whole image' outputs for ambiguous prompts."""

    min_mask_area: int = 200
    """Discard masks smaller than this many pixels.
    Prevents noise from being returned as detections."""


@dataclass
class PipelineConfig:
    """Top-level config composing CLIP + SAM3 settings."""

    clip: CLIPConfig = field(default_factory=CLIPConfig)
    sam3: SAM3Config = field(default_factory=SAM3Config)

    # ── Post-processing ────────────────────────────────────────────────────
    post_nms_iou_threshold: float = 0.5
    """IoU threshold for mask-level NMS applied AFTER SAM3.
    Lower = keep more overlapping masks; higher = more aggressive suppression."""
    
    post_nms_ioa_threshold: float = 0.7
    """IoA threshold for nested mask suppression. Removes sub-components."""

    combined_score_alpha: float = 0.6
    """Weight for CLIP score in combined_score = α·clip + (1-α)·sam.
    0.6 favours text alignment; 0.4 gives SAM's spatial confidence more weight."""

    # ── Visualisation ──────────────────────────────────────────────────────
    mask_alpha: float = 0.4
    """Opacity of the coloured mask overlay on the output image (0=transparent)."""

    font_scale: float = 0.55
    """OpenCV font scale for confidence labels drawn on output images."""
