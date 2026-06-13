"""
clip_sam_pipeline.py — Main orchestrator for CLIP + SAM3 inference.

=============================================================================
Two Operating Modes
=============================================================================

  MODE 1: CLIP-Hybrid (default, mode="clip_hybrid")
  ─────────────────────────────────────────────────
  Step 1 │ CLIP encode text query → normalised embedding
  Step 2 │ CLIP multi-scale grid scoring → N candidate patches with scores
  Step 3 │ Bounding-box NMS → top-K prompts (pre-SAM3 deduplication)
  Step 4 │ SAM3 predict_from_boxes → MaskResult per box prompt
  Step 5 │ Build SegmentationInstances (fuse 0.6·CLIP + 0.4·SAM3 scores)
  Step 6 │ Pixel-level mask NMS → deduplicate overlapping detections
  Step 7 │ Area filter → remove noise masks

  Best for: industrial / niche vocabulary, when CLIP re-ranking matters.

  MODE 2: SAM3 Native PCS (mode="sam3_native")
  ─────────────────────────────────────────────
  Step 1 │ SAM3 predict_from_text → all instances in a single forward pass
  Step 2 │ Pixel-level mask NMS + area filter
  (CLIP not used — SAM3's own detection head handles localisation)

  Best for: standard vocabulary, fastest inference, exhaustive detection.
=============================================================================
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from clip_sam.models.clip_encoder import CLIPEncoder
from clip_sam.models.config import PipelineConfig
from clip_sam.models.sam3_segmentor import SAM3Segmentor
from clip_sam.utils.device import DeviceManager
from clip_sam.utils.mask_utils import (
    SegmentationInstance,
    build_instances,
    filter_by_area,
    nms_masks,
)
from clip_sam.utils.proposal_utils import nms_patches, patches_to_boxes, expand_box
from clip_sam.utils.visualization import annotate_image, encode_image_base64

logger = logging.getLogger(__name__)


class CLIPSAMPipeline:
    """
    End-to-end open-vocabulary instance segmentation pipeline.

    Usage::

        pipeline = CLIPSAMPipeline()
        image = Image.open("site.jpg")
        instances = pipeline.segment(image, "hard hat")
        annotated = pipeline.visualize(image, instances)

    The pipeline is stateful: it caches the SAM3 image encoding across
    multiple queries on the same image (common in batch/video scenarios).
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        device: Optional[str] = None,
    ) -> None:
        """
        Args:
            config: Full pipeline config.  Defaults to PipelineConfig() which
                    uses sensible defaults for all thresholds.
            device: Force a specific device ("cuda", "mps", "cpu").
                    None = auto-detect (CUDA → MPS → CPU).
        """
        self.config = config or PipelineConfig()
        self.dm = DeviceManager(preferred=device)
        logger.info("Pipeline device: %s", self.dm.info())

        # Lazy model loading — models are loaded here but can be deferred
        self.clip = CLIPEncoder(self.config.clip, self.dm)
        self.sam3 = SAM3Segmentor(self.config.sam3, self.dm)

        self._last_image: Optional[Image.Image] = None

    # ── Main Entry Point ───────────────────────────────────────────────────

    def segment(
        self,
        image: Image.Image,
        query: str,
        negative_queries: Optional[List[str]] = None,
        mode: str = "clip_hybrid",
        clip_threshold: Optional[float] = None,
        nms_iou_threshold: Optional[float] = None,
        min_mask_area: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> List[SegmentationInstance]:
        """
        Run segmentation for a single text query.

        Args:
            image: PIL Image (RGB or RGBA; RGBA converted to RGB internally).
            query: Free-form text prompt, e.g. "fire extinguisher".
            negative_queries: Optional list of negative text prompts to subtract.
            mode: "clip_hybrid" (default) — CLIP proposals → SAM3 box prompts.
                  "sam3_native" — SAM3 PCS text prompting, no CLIP scoring.
            clip_threshold: Override config.clip.clip_score_threshold.
                            Only used in "clip_hybrid" mode.
            nms_iou_threshold: Override config.post_nms_iou_threshold.
            min_mask_area: Override config.sam3.min_mask_area.
            top_k: Override config.clip.top_k_candidates.

        Returns:
            List of SegmentationInstance sorted by combined_score descending.
            Empty list if no detections above thresholds.
        """
        t0 = time.perf_counter()
        image = self._ensure_rgb(image)

        iou_thr  = nms_iou_threshold or self.config.post_nms_iou_threshold
        area_min = min_mask_area or self.config.sam3.min_mask_area

        if mode == "sam3_native":
            instances = self._run_native(image, query, iou_thr, area_min)
        else:
            # Apply per-call overrides without mutating config
            clip_cfg = self.config.clip
            orig_threshold = clip_cfg.clip_score_threshold
            orig_topk = clip_cfg.top_k_candidates
            if clip_threshold is not None:
                clip_cfg.clip_score_threshold = clip_threshold
            if top_k is not None:
                clip_cfg.top_k_candidates = top_k
            try:
                instances = self._run_hybrid(
                    image, query, iou_thr, area_min, negative_queries
                )
            finally:
                clip_cfg.clip_score_threshold = orig_threshold
                clip_cfg.top_k_candidates = orig_topk

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "segment('%s'): %d instances in %.0fms [device=%s]",
            query, len(instances), elapsed_ms, self.dm.device_str,
        )
        return instances

    def segment_multi(
        self,
        image: Image.Image,
        queries: List[str],
        negative_queries: Optional[List[str]] = None,
        **kwargs,
    ) -> Dict[str, List[SegmentationInstance]]:
        """
        Run segmentation for multiple queries on the same image.

        SAM3 image encoding is performed once and reused (significant speedup).
        Results are returned as a dict: {query → [instances]}.

        Args:
            image: Input PIL image.
            queries: List of text queries.
            negative_queries: Optional list of negative text prompts applied to all queries.
            **kwargs: Passed to segment().

        Returns:
            Dict mapping each query to its list of SegmentationInstance.
        """
        image = self._ensure_rgb(image)

        results: Dict[str, List[SegmentationInstance]] = {}
        for query in queries:
            results[query] = self.segment(image, query, negative_queries, **kwargs)
        return results

    # ── Visualisation ──────────────────────────────────────────────────────

    def visualize(
        self,
        image: Image.Image,
        instances: List[SegmentationInstance],
    ) -> np.ndarray:
        """
        Render masks and labels on the image.

        Args:
            image: Original PIL image.
            instances: Detected instances to render.

        Returns:
            Annotated BGR uint8 ndarray.
        """
        return annotate_image(
            image,
            instances,
            alpha=self.config.mask_alpha,
            font_scale=self.config.font_scale,
        )

    def visualize_b64(
        self,
        image: Image.Image,
        instances: List[SegmentationInstance],
    ) -> str:
        """Render and base64-encode the annotated image (for API responses)."""
        bgr = self.visualize(image, instances)
        return encode_image_base64(bgr)

    # ── Internal Pipelines ─────────────────────────────────────────────────

    def _run_hybrid(
        self,
        image: Image.Image,
        query: str,
        iou_thr: float,
        area_min: int,
        negative_queries: Optional[List[str]] = None,
    ) -> List[SegmentationInstance]:
        """CLIP-hybrid mode: CLIP grid scoring → box prompts → SAM3 masks."""

        # Step 1-2: CLIP scoring
        raw_patches = self.clip.score_patches(image, query, negative_queries)
        if not raw_patches:
            logger.info("No patches above CLIP threshold for query '%s'", query)
            return []

        # Step 3: Pre-SAM bounding-box NMS
        candidate_patches = nms_patches(
            raw_patches,
            iou_threshold=self.config.clip.pre_nms_iou_threshold,
            top_k=self.config.clip.top_k_candidates,
        )
        boxes = patches_to_boxes(candidate_patches)
        img_w, img_h = image.size
        boxes = [expand_box(b, img_w, img_h, factor=0.12) for b in boxes]
        
        clip_scores = [p.score for p in candidate_patches]

        # Step 4: SAM3 box-prompted mask decoding
        mask_results = self.sam3.predict_from_boxes(boxes, image=image)

        if not mask_results:
            logger.info("SAM3 returned no valid masks for query '%s'", query)
            return []

        # Align CLIP scores to mask results (some boxes filtered in SAM3)
        box_to_score = {b: s for b, s in zip(boxes, clip_scores)}
        aligned_clip_scores = [
            box_to_score.get(mr.prompt_bbox, 0.0) for mr in mask_results
        ]

        # Step 5: Build instances with fused scores
        instances = build_instances(
            mask_results,
            aligned_clip_scores,
            label=query,
            alpha=self.config.combined_score_alpha,
        )

        # Steps 6-7: Post-process
        instances = filter_by_area(
            instances, max_ratio=self.config.sam3.max_mask_area_ratio
        )
        instances = nms_masks(
            instances, 
            iou_threshold=iou_thr,
            ioa_threshold=self.config.post_nms_ioa_threshold
        )
        instances = filter_by_area(instances, min_area=area_min)
        return instances

    def _run_native(
        self,
        image: Image.Image,
        query: str,
        iou_thr: float,
        area_min: int,
    ) -> List[SegmentationInstance]:
        """
        SAM3-native mode: text prompt → SAM3 PCS → all instances in one pass.

        Since CLIP is not used, clip_score = sam_score (combined = sam_score).
        """
        mask_results = self.sam3.predict_from_text(image, query)

        if not mask_results:
            logger.info("SAM3 native: no instances found for '%s'", query)
            return []

        # clip_score = sam_score since CLIP is not used
        sam_scores = [mr.score for mr in mask_results]
        instances = build_instances(
            mask_results,
            sam_scores,            # clip_score ← sam_score
            label=query,
            alpha=0.5,             # equal weight when CLIP not available
        )
        instances = filter_by_area(
            instances, max_ratio=self.config.sam3.max_mask_area_ratio
        )
        instances = nms_masks(
            instances, 
            iou_threshold=iou_thr,
            ioa_threshold=self.config.post_nms_ioa_threshold
        )
        instances = filter_by_area(instances, min_area=area_min)
        return instances

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _ensure_rgb(image: Image.Image) -> Image.Image:
        """Convert RGBA / palette images to RGB."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    @property
    def device_info(self) -> dict:
        """Return device information for health checks and logging."""
        return self.dm.info()
