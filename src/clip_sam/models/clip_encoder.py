"""
clip_encoder.py — CLIP-based region proposal via multi-scale grid scoring.

=============================================================================
WHY grid scoring instead of RPN or selective search?
=============================================================================

  ┌─────────────────┬──────────────┬──────────────┬──────────────┐
  │ Method          │ Training?    │ Text-guided? │ Speed (GPU)  │
  ├─────────────────┼──────────────┼──────────────┼──────────────┤
  │ Grid (ours)     │ None         │ ✅ Yes        │ ~1s (batched)│
  │ Selective Search│ None         │ ❌ No         │ ~2s (CPU)    │
  │ RPN / YOLO      │ Required     │ ❌ Fixed cls  │ ~50ms        │
  │ OWL-ViT         │ Fine-tuned   │ ✅ Yes        │ ~200ms       │
  └─────────────────┴──────────────┴──────────────┴──────────────┘

Grid scoring divides the image into overlapping patches at 3 scales, encodes
every patch with CLIP's vision encoder, and computes cosine similarity with
the text embedding.  High-scoring patches become bounding-box prompts for SAM3.

Known weakness (paper/resume note):
  Grid scoring has a hard resolution floor equal to the smallest patch size.
  Objects smaller than 64px will be missed.  Papers like GLIP or OWL-ViT solve
  this by jointly training text-image alignment on region crops.  Position your
  work as a *training-free, open-vocabulary baseline* — fully valid contribution.
=============================================================================
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import clip
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from clip_sam.models.config import CLIPConfig
from clip_sam.models.types import ScoredPatch
from clip_sam.utils.device import DeviceManager

logger = logging.getLogger(__name__)

# ── Prompt Ensembling Templates ───────────────────────────────────────────────
# CLIP was trained on natural-language captions, not bare class names.
# Averaging embeddings from multiple templates significantly improves recall
# (same technique as OpenAI's zero-shot ImageNet classification).
_PROMPT_TEMPLATES = [
    "a photo of a {}",
    "a picture of a {}",
    "a {} in a scene",
    "a {} visible in the image",
    "this is a {}",
    "{}",  # bare query as fallback anchor
]


def is_background_patch(patch_img: Image.Image, variance_threshold: float = 0.02) -> bool:
    """Low color variance = likely uniform background"""
    arr = np.array(patch_img) / 255.0
    return bool(arr.var() < variance_threshold)


class CLIPEncoder:
    """
    Wraps OpenAI CLIP for:
      - text → embedding
      - image → embedding
      - multi-scale grid patch scoring → ranked region proposals

    Design decision — single model load:
        Loading CLIP once and reusing it for both text and image encoding
        avoids the 2-4s cold-start on each request.  The pipeline calls
        set_text() once per query and score_patches() once per image.
    """

    def __init__(self, config: CLIPConfig, device_manager: DeviceManager) -> None:
        """
        Args:
            config: CLIPConfig with model variant and scoring parameters.
            device_manager: Provides the resolved torch.device.
        """
        self.config = config
        self.dm = device_manager
        self.device = device_manager.device

        logger.info("Loading CLIP model '%s' on %s …", config.model_name, self.device)
        self.model, self.preprocess = clip.load(config.model_name, device=self.device)
        self.model.eval()
        logger.info("CLIP loaded ✓")

        # Cached text embedding — set by encode_text(), reused by score_patches()
        self._text_embedding: torch.Tensor | None = None
        self._current_query: str | None = None

        # Cache image embeddings to avoid O(N) slowdown for N queries
        self._cached_image: Image.Image | None = None
        self._cached_patch_embs: torch.Tensor | None = None
        self._cached_coords: List[Tuple[int, int, int, int]] | None = None
        self._cached_scales: List[int] | None = None

    # ── Text Encoding ──────────────────────────────────────────────────────

    def encode_text(self, query: str) -> torch.Tensor:
        """
        Encode a free-form text query into a normalised CLIP embedding.

        Uses prompt ensembling: encodes the query with multiple natural-language
        templates and averages the resulting embeddings before normalising.
        This matches how CLIP was trained and gives significantly better recall
        for short/bare class-name queries like "person" or "hard hat".

        Cache is single-slot keyed on the query string.

        Args:
            query: Natural-language text, e.g. "hard hat" or "person without gloves".

        Returns:
            Normalised ensemble embedding of shape (1, D) on self.device.
        """
        if query == self._current_query and self._text_embedding is not None:
            return self._text_embedding

        # Build ensemble: if query already looks like a sentence, use as-is + bare.
        # Otherwise expand through all templates.
        if len(query.split()) >= 4:  # already a sentence
            prompts = [query]
        else:
            prompts = [t.format(query) for t in _PROMPT_TEMPLATES]

        tokens = clip.tokenize(prompts).to(self.device)
        with torch.no_grad():
            embs = self.model.encode_text(tokens)          # (N, D)
            embs = F.normalize(embs, dim=-1)
            embedding = embs.mean(dim=0, keepdim=True)     # (1, D) — average
            embedding = F.normalize(embedding, dim=-1)     # renormalise

        self._text_embedding = embedding
        self._current_query = query
        logger.debug(
            "Encoded text query: '%s' via %d templates  shape=%s",
            query, len(prompts), embedding.shape,
        )
        return embedding

    # ── Image Encoding (whole image) ──────────────────────────────────────

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """
        Encode a full image into a normalised CLIP embedding.

        Useful for image-level similarity, not region proposal.

        Args:
            image: PIL Image.

        Returns:
            Normalised embedding of shape (1, D) on self.device.
        """
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self.model.encode_image(tensor)
            embedding = F.normalize(embedding, dim=-1)
        return embedding

    # ── Multi-Scale Grid Scoring ───────────────────────────────────────────

    def score_patches(
        self,
        image: Image.Image,
        query: str,
        negative_queries: Optional[List[str]] = None,
    ) -> List[ScoredPatch]:
        """
        Divide image into overlapping patches at multiple scales, score each
        against the text query with CLIP, and return top candidates.

        Algorithm:
            1. For each scale in config.patch_scales:
               a. Generate sliding-window patch coordinates.
               b. Crop and preprocess each patch (CLIP input = 224×224).
               c. Batch-encode all patches through CLIP vision encoder.
               d. Compute cosine similarity with text embedding.
               e. Keep patches above config.clip_score_threshold.
            2. Merge all scale results; return sorted by descending score.

        Args:
            image: PIL Image (any size).
            query: Text query string.

        Returns:
            List of ScoredPatch sorted by score descending.
        """
        text_emb = self.encode_text(query)
        # Handle negative prompts
        if negative_queries:
            neg_embs = torch.stack([self.encode_text(nq) for nq in negative_queries]).squeeze(1)

        W, H = image.size

        # Patch generation is query-independent (square patches at all scales).
        # Cache embeddings purely on image identity — the same patch set is
        # reused for every query on the same image (critical for multi-query speed).
        if image is self._cached_image and self._cached_patch_embs is not None:
            all_img_embs = self._cached_patch_embs
            all_coords = self._cached_coords
            all_scales = self._cached_scales
        else:
            all_crops = []
            all_coords = []
            all_scales = []
            for scale in self.config.patch_scales:
                pw, ph = scale, scale  # always square — CLIP resizes to 224×224 anyway
                stride_x = max(1, int(pw * self.config.stride_ratio))
                stride_y = max(1, int(ph * self.config.stride_ratio))
                coords = self._sliding_window_coords(W, H, pw, ph, stride_x, stride_y)

                if not coords:
                    continue
                for c in coords:
                    crop = image.crop(c)
                    if not is_background_patch(crop):
                        all_crops.append(self.preprocess(crop))
                        all_coords.append(c)
                        all_scales.append(scale)

            if not all_crops:
                return []

            patch_tensor = torch.stack(all_crops).to(self.device)
            all_img_embs = self._encode_patches(patch_tensor)

            self._cached_image = image
            self._cached_patch_embs = all_img_embs
            self._cached_coords = all_coords
            self._cached_scales = all_scales
            logger.debug(
                "Patch cache built: %d patches from image %dx%d",
                len(all_coords), W, H,
            )

        all_patches: List[ScoredPatch] = []
        
        # Vectorized cosine similarity
        with torch.no_grad():
            pos_sims = (all_img_embs @ text_emb.T).squeeze(-1)  # raw positive scores
            if negative_queries:
                neg_sims = (all_img_embs @ neg_embs.T)
                mean_neg_sims = neg_sims.mean(dim=1)
                # Adjusted scores used for ranking; threshold gates on raw positive
                # so negative prompts re-rank but don't accidentally suppress real detections
                adj_sims = (pos_sims - mean_neg_sims).clamp(0, 1)
            else:
                adj_sims = pos_sims.clamp(0, 1)
            
            pos_sims_list = pos_sims.cpu().tolist()
            adj_sims_list = adj_sims.cpu().tolist()

        for (x1, y1, x2, y2), scale, raw_score, adj_score in zip(
            all_coords, all_scales, pos_sims_list, adj_sims_list
        ):
            # Gate on raw positive similarity — negatives only affect ranking
            if raw_score >= self.config.clip_score_threshold:
                all_patches.append(
                    ScoredPatch(
                        bbox=(x1, y1, x2, y2),
                        score=float(adj_score),  # adjusted score drives ranking
                        scale=scale,
                    )
                )

        all_patches.sort(key=lambda p: p.score, reverse=True)
        logger.debug(
            "score_patches: %d candidates from %d patches (threshold=%.2f)",
            len(all_patches),
            len(all_coords),
            self.config.clip_score_threshold,
        )
        return all_patches

    # ── Internal Helpers ───────────────────────────────────────────────────

    def _sliding_window_coords(
        self, W: int, H: int, patch_w: int, patch_h: int, stride_x: int, stride_y: int
    ) -> List[Tuple[int, int, int, int]]:
        """Generate (x1, y1, x2, y2) coordinates for all sliding-window patches."""
        coords = []
        for y in range(0, max(1, H - patch_h + 1), stride_y):
            for x in range(0, max(1, W - patch_w + 1), stride_x):
                coords.append((x, y, x + patch_w, y + patch_h))
        # Edge patches (right/bottom border)
        if W > patch_w:
            for y in range(0, max(1, H - patch_h + 1), stride_y):
                coords.append((W - patch_w, y, W, y + patch_h))
        if H > patch_h:
            for x in range(0, max(1, W - patch_w + 1), stride_x):
                coords.append((x, H - patch_h, x + patch_w, H))
                
        # Deduplicate and clamp
        return [
            (x1, y1, min(W, x2), min(H, y2))
            for x1, y1, x2, y2 in dict.fromkeys(coords)
        ]

    def _encode_patches(self, patch_tensor: torch.Tensor) -> torch.Tensor:
        """
        Encode patches in mini-batches to avoid GPU OOM, returning normalised embeddings.
        """
        batch_size = self.config.batch_size
        all_embs = []

        for i in range(0, len(patch_tensor), batch_size):
            batch = patch_tensor[i : i + batch_size]
            with torch.no_grad():
                img_emb = self.model.encode_image(batch)
                img_emb = F.normalize(img_emb, dim=-1)
                all_embs.append(img_emb)

        return torch.cat(all_embs, dim=0)
