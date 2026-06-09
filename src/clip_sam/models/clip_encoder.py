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
from typing import List, Tuple

import clip
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from clip_sam.models.config import CLIPConfig
from clip_sam.models.types import ScoredPatch
from clip_sam.utils.device import DeviceManager

logger = logging.getLogger(__name__)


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

        We cache the result keyed on the query string because the same
        text prompt is often reused across multiple frames in a video or
        batch.  Cache is single-slot (last query wins).

        Args:
            query: Natural-language text, e.g. "hard hat" or "person without gloves".

        Returns:
            Normalised embedding of shape (1, D) on self.device.
        """
        if query == self._current_query and self._text_embedding is not None:
            return self._text_embedding

        tokens = clip.tokenize([query]).to(self.device)
        with torch.no_grad():
            embedding = self.model.encode_text(tokens)
            embedding = F.normalize(embedding, dim=-1)

        self._text_embedding = embedding
        self._current_query = query
        logger.debug("Encoded text query: '%s'  shape=%s", query, embedding.shape)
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
        W, H = image.size

        # Use cached patch embeddings if this is the same image
        if image is self._cached_image and self._cached_patch_embs is not None:
            all_img_embs = self._cached_patch_embs
            all_coords = self._cached_coords
            all_scales = self._cached_scales
        else:
            all_crops = []
            all_coords = []
            all_scales = []
            for scale in self.config.patch_scales:
                stride = max(1, int(scale * self.config.stride_ratio))
                coords = self._sliding_window_coords(W, H, scale, stride)
                if not coords:
                    continue
                crops = [self.preprocess(image.crop(c)) for c in coords]
                all_crops.extend(crops)
                all_coords.extend(coords)
                all_scales.extend([scale] * len(coords))
            
            if not all_crops:
                return []
            
            patch_tensor = torch.stack(all_crops).to(self.device)
            # Encode all patches once and cache the embeddings
            all_img_embs = self._encode_patches(patch_tensor)
            
            self._cached_image = image
            self._cached_patch_embs = all_img_embs
            self._cached_coords = all_coords
            self._cached_scales = all_scales

        all_patches: List[ScoredPatch] = []
        
        # Vectorized cosine similarity: (num_patches, D) @ (1, D)^T -> (num_patches, 1)
        with torch.no_grad():
            sims = (all_img_embs @ text_emb.T).squeeze(-1)
            sims = sims.clamp(0, 1).cpu().tolist()

        for (x1, y1, x2, y2), scale, score in zip(all_coords, all_scales, sims):
            if score >= self.config.clip_score_threshold:
                all_patches.append(
                    ScoredPatch(
                        bbox=(x1, y1, x2, y2),
                        score=float(score),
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
        self, W: int, H: int, patch_size: int, stride: int
    ) -> List[Tuple[int, int, int, int]]:
        """Generate (x1, y1, x2, y2) coordinates for all sliding-window patches."""
        coords = []
        for y in range(0, H - patch_size + 1, stride):
            for x in range(0, W - patch_size + 1, stride):
                coords.append((x, y, x + patch_size, y + patch_size))
        # Edge patches (right/bottom border)
        if W > patch_size:
            for y in range(0, H - patch_size + 1, stride):
                coords.append((W - patch_size, y, W, y + patch_size))
        if H > patch_size:
            for x in range(0, W - patch_size + 1, stride):
                coords.append((x, H - patch_size, x + patch_size, H))
        return list(dict.fromkeys(coords))  # deduplicate while preserving order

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
