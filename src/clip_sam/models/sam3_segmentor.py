"""
sam3_segmentor.py — SAM3 wrapper with correct model routing.

=============================================================================
SAM3 has TWO distinct model families (verified from official HF docs):

  ┌──────────────────────────────────────────────────────────────────────┐
  │ Sam3Model + Sam3Processor                                            │
  │   → Promptable Concept Segmentation (PCS)                           │
  │   → Accepts: text prompts, box prompts (with labels), mixed prompts │
  │   → Post-process: post_process_instance_segmentation()              │
  │   → Returns: {masks, boxes, scores} per detected instance           │
  │   → Best for: "find ALL hard hats in this image"                    │
  ├──────────────────────────────────────────────────────────────────────┤
  │ Sam3TrackerModel + Sam3TrackerProcessor                              │
  │   → Promptable Visual Segmentation (PVS) — SAM2 drop-in            │
  │   → Accepts: point clicks, bounding boxes, masks                    │
  │   → Post-process: post_process_masks()                              │
  │   → Returns: [num_objects, num_masks, H, W] ranked by quality       │
  │   → Best for: "segment THIS specific region I'm pointing to"        │
  └──────────────────────────────────────────────────────────────────────┘

Pipeline routing:
  predict_from_text()  → Sam3Model        (PCS — text, exhaustive)
  predict_from_boxes() → Sam3TrackerModel (PVS — box prompts, SAM2-style)

WHY use Sam3TrackerModel for box prompts?
  CLIP gives us bounding boxes — one per candidate region.
  We want one precise mask per box.  Sam3TrackerModel is designed for this:
  each box = one object prompt → one refined mask.
  Sam3Model's box prompts define a CONCEPT (multiple boxes = same concept),
  not individual objects — wrong semantics for our use case.
=============================================================================
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from clip_sam.models.config import SAM3Config
from clip_sam.utils.device import DeviceManager

logger = logging.getLogger(__name__)


# ── Result Dataclass ──────────────────────────────────────────────────────────

@dataclass
class MaskResult:
    """Single segmentation result from SAM3.

    Attributes:
        mask:         Binary mask (H, W), dtype bool.
        score:        SAM3 confidence score ∈ [0, 1].
        bbox:         Tight bounding box (x1, y1, x2, y2).
        area:         Foreground pixel count.
        prompt_bbox:  The box prompt that generated this mask (None if text-prompted).
    """
    mask: np.ndarray
    score: float
    bbox: Tuple[int, int, int, int]
    area: int
    prompt_bbox: Optional[Tuple[int, int, int, int]] = None


# ── SAM3 Segmentor ────────────────────────────────────────────────────────────

class SAM3Segmentor:
    """
    Unified SAM3 wrapper that loads and routes to the correct model family.

    Two internal models:
      self._pcs_model    (Sam3Model)        — text-prompted PCS
      self._pvs_model    (Sam3TrackerModel) — box/point-prompted PVS

    Models are lazy-loaded on first use to avoid loading both ~5GB of weights
    when only one mode is needed.

    Public API::

        # Mode 1: Native SAM3 text prompting (PCS)
        results = segmentor.predict_from_text(image, "hard hat")

        # Mode 2: CLIP-guided box prompts (PVS/SAM2-style)
        results = segmentor.predict_from_boxes(boxes, image=image)

        # Mode 3: Text + exclusion zones (PCS with negative boxes)
        results = segmentor.predict_text_with_exclusion(image, "handle", [oven_box])
    """

    def __init__(self, config: SAM3Config, device_manager: DeviceManager) -> None:
        self.config = config
        self.dm = device_manager
        self.device = device_manager.device
        self._dtype = torch.float16 if self.dm.is_gpu else torch.float32

        self._check_hf_token()

        # Lazy-loaded — only instantiated when their mode is first called
        self._pcs_model = None       # Sam3Model
        self._pcs_processor = None   # Sam3Processor
        self._pvs_model = None       # Sam3TrackerModel
        self._pvs_processor = None   # Sam3TrackerProcessor

        # Cache the last image for SAM2-style set_image pattern
        self._current_image: Optional[Image.Image] = None

    # ── Public: Mode 1 — PCS Text Prompting ──────────────────────────────────

    def predict_from_text(
        self,
        image: Image.Image,
        text: str,
    ) -> List[MaskResult]:
        """
        Use SAM3's Promptable Concept Segmentation (PCS) with a text prompt.

        Detects and segments ALL instances of the concept in a single forward
        pass — no sliding window, no CLIP scoring needed.

        Model: Sam3Model | Post-process: post_process_instance_segmentation()

        Args:
            image: PIL Image (RGB).
            text:  Text concept, e.g. "hard hat".

        Returns:
            List[MaskResult] sorted by score descending.
        """
        model, processor = self._get_pcs()
        self._current_image = image
        W, H = image.size

        inputs = processor(
            images=image,
            text=text,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = model(**inputs)

        # PCS post-processing → list[dict] with "masks", "boxes", "scores"
        target_sizes = (
            inputs["original_sizes"].tolist()
            if "original_sizes" in inputs
            else [(H, W)]
        )
        batch_results = processor.post_process_instance_segmentation(
            outputs,
            threshold=self.config.sam_score_threshold,
            mask_threshold=0.5,
            target_sizes=target_sizes,
        )

        results = self._parse_pcs_results(batch_results[0], W * H)
        logger.debug("predict_from_text('%s'): %d instances", text, len(results))
        return results

    # ── Public: Mode 2 — PVS Box Prompts (CLIP Hybrid) ───────────────────────

    def predict_from_boxes(
        self,
        boxes: List[Tuple[int, int, int, int]],
        image: Optional[Image.Image] = None,
    ) -> List[MaskResult]:
        """
        Segment each bounding box using Sam3TrackerModel (SAM2-style PVS).

        Performance Note: All boxes are batched into a single forward pass.
        The image is encoded exactly ONCE, and the prompt encoder processes
        all candidate boxes simultaneously.

        Args:
            boxes: List of (x1, y1, x2, y2) CLIP-proposal boxes.
            image: PIL Image. Required on first call; cached thereafter.

        Returns:
            List[MaskResult], one per valid box.
        """
        model, processor = self._get_pvs()

        if image is not None:
            self._current_image = image
        if self._current_image is None:
            raise RuntimeError(
                "No image set. Pass image= on the first call to predict_from_boxes()."
            )

        if not boxes:
            return []

        W, H = self._current_image.size
        image_area = W * H

        # Batch all boxes: shape [batch=1, num_objects=N, 4]
        input_boxes = [[list(b) for b in boxes]]

        inputs = processor(
            images=self._current_image,
            input_boxes=input_boxes,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = model(**inputs, multimask_output=self.config.multimask_output)

        original_sizes = (
            inputs["original_sizes"]
            if "original_sizes" in inputs
            else torch.tensor([[H, W]])
        )
        masks_per_image = processor.post_process_masks(
            outputs.pred_masks.cpu(),
            original_sizes,
        )

        masks_all_objects = masks_per_image[0]  # (num_objects, num_masks, H, W)
        
        if hasattr(outputs, "iou_scores") and outputs.iou_scores is not None:
            scores_all_objects = outputs.iou_scores.cpu()[0]  # (num_objects, num_masks)
        else:
            scores_all_objects = None

        results: List[MaskResult] = []
        for i, box in enumerate(boxes):
            masks = masks_all_objects[i] # (num_masks, H, W)
            if scores_all_objects is not None:
                scores = scores_all_objects[i]
            else:
                scores = torch.tensor([float(m.sum()) for m in masks])

            best_idx = int(scores.argmax())
            best_score = float(scores[best_idx])
            best_mask = masks[best_idx].numpy().astype(bool)

            area = int(best_mask.sum())
            if best_score < self.config.sam_score_threshold:
                continue
            if area < self.config.min_mask_area:
                continue
            if area / image_area > self.config.max_mask_area_ratio:
                continue

            tight_bbox = self._mask_to_bbox(best_mask)
            results.append(
                MaskResult(
                    mask=best_mask,
                    score=best_score,
                    bbox=tight_bbox,
                    area=area,
                    prompt_bbox=box,
                )
            )

        logger.debug("predict_from_boxes: %d/%d boxes → valid masks", len(results), len(boxes))
        return results

    # ── Public: Mode 3 — PCS Text + Negative Box Exclusion ───────────────────

    def predict_text_with_exclusion(
        self,
        image: Image.Image,
        text: str,
        exclude_boxes: List[Tuple[int, int, int, int]],
    ) -> List[MaskResult]:
        """
        Segment by text but suppress specific regions with negative box prompts.

        Example::

            # "handle" everywhere EXCEPT the oven handle
            results = segmentor.predict_text_with_exclusion(
                image, "handle", exclude_boxes=[oven_handle_bbox]
            )

        Args:
            image:         PIL Image.
            text:          Text concept to segment.
            exclude_boxes: Regions to suppress (negative prompts, label=0).

        Returns:
            List[MaskResult] with exclusion zones suppressed.
        """
        model, processor = self._get_pcs()
        self._current_image = image
        W, H = image.size

        input_boxes  = [[list(b) for b in exclude_boxes]]
        input_labels = [[0] * len(exclude_boxes)]   # 0 = negative (exclude)

        inputs = processor(
            images=image,
            text=text,
            input_boxes=input_boxes,
            input_boxes_labels=input_labels,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = model(**inputs)

        target_sizes = (
            inputs["original_sizes"].tolist()
            if "original_sizes" in inputs
            else [(H, W)]
        )
        batch_results = processor.post_process_instance_segmentation(
            outputs,
            threshold=self.config.sam_score_threshold,
            mask_threshold=0.5,
            target_sizes=target_sizes,
        )

        results = self._parse_pcs_results(batch_results[0], W * H)
        logger.debug(
            "predict_text_with_exclusion('%s'): %d results, %d exclusions",
            text, len(results), len(exclude_boxes),
        )
        return results

    # ── Lazy Model Loaders ────────────────────────────────────────────────────

    def _get_pcs(self):
        """Lazy-load Sam3Model + Sam3Processor (PCS — text prompts)."""
        if self._pcs_model is None:
            logger.info(
                "Loading Sam3Model (PCS) '%s' on %s …",
                self.config.hf_model_id, self.device,
            )
            from transformers import Sam3Model, Sam3Processor  # type: ignore

            self._pcs_processor = Sam3Processor.from_pretrained(self.config.hf_model_id)
            self._pcs_model = Sam3Model.from_pretrained(
                self.config.hf_model_id,
                torch_dtype=self._dtype,
            ).to(self.device)
            self._pcs_model.eval()
            logger.info("Sam3Model (PCS) loaded ✓")

        return self._pcs_model, self._pcs_processor

    def _get_pvs(self):
        """Lazy-load Sam3TrackerModel + Sam3TrackerProcessor (PVS — box/point prompts)."""
        if self._pvs_model is None:
            logger.info(
                "Loading Sam3TrackerModel (PVS) '%s' on %s …",
                self.config.hf_model_id, self.device,
            )
            from transformers import Sam3TrackerModel, Sam3TrackerProcessor  # type: ignore

            self._pvs_processor = Sam3TrackerProcessor.from_pretrained(self.config.hf_model_id)
            self._pvs_model = Sam3TrackerModel.from_pretrained(
                self.config.hf_model_id,
                torch_dtype=self._dtype,
            ).to(self.device)
            self._pvs_model.eval()
            logger.info("Sam3TrackerModel (PVS) loaded ✓")

        return self._pvs_model, self._pvs_processor

    # ── Internal: PCS result parsing ──────────────────────────────────────────

    def _parse_pcs_results(
        self,
        frame_results: dict,
        image_area: int,
    ) -> List[MaskResult]:
        """
        Convert PCS post_process_instance_segmentation output → List[MaskResult].

        frame_results keys: "masks" Tensor[N,H,W], "boxes" Tensor[N,4], "scores" Tensor[N]
        """
        masks  = frame_results.get("masks")
        scores = frame_results.get("scores")
        boxes  = frame_results.get("boxes")

        if masks is None or len(masks) == 0:
            return []

        results: List[MaskResult] = []
        for i in range(len(masks)):
            mask_np = masks[i].cpu().numpy().astype(bool)
            score   = float(scores[i])
            box_raw = boxes[i].cpu().tolist()
            bbox    = (int(box_raw[0]), int(box_raw[1]), int(box_raw[2]), int(box_raw[3]))
            area    = int(mask_np.sum())

            if area < self.config.min_mask_area:
                continue
            if area / image_area > self.config.max_mask_area_ratio:
                continue

            results.append(MaskResult(
                mask=mask_np,
                score=score,
                bbox=bbox,
                area=area,
                prompt_bbox=None,
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    # ── Utility ───────────────────────────────────────────────────────────────

    @staticmethod
    def _mask_to_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
        """Convert binary mask to tight bounding box (x1, y1, x2, y2)."""
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not rows.any():
            return (0, 0, 0, 0)
        row_idx = np.where(rows)[0]
        col_idx = np.where(cols)[0]
        y1, y2 = int(row_idx[0]), int(row_idx[-1])
        x1, x2 = int(col_idx[0]), int(col_idx[-1])
        return (x1, y1, x2, y2)

    @staticmethod
    def _check_hf_token() -> None:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        if not token:
            logger.warning(
                "\n"
                "⚠️  HF_TOKEN not found.\n"
                "    SAM3 (facebook/sam3) is gated on HuggingFace.\n"
                "    Set your token:  export HF_TOKEN=hf_your_token_here\n"
                "    Or run:          huggingface-cli login\n"
                "    Request access:  https://huggingface.co/facebook/sam3"
            )
