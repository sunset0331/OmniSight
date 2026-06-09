"""
types.py — Shared data-only types with NO internal package imports.

WHY a separate types module?
    Placing shared dataclasses here breaks the circular import cycle:

    clip_encoder → utils.device → utils/__init__ → mask_utils
    → proposal_utils → clip_encoder  ← CYCLE

    Both clip_encoder and proposal_utils now import ScoredPatch from HERE
    instead of from each other, cutting the cycle entirely.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class ScoredPatch:
    """A candidate region returned by CLIP grid scoring.

    Attributes:
        bbox:  (x1, y1, x2, y2) in absolute pixel coordinates.
        score: CLIP cosine similarity ∈ [0, 1].
        scale: Patch size (pixels) at which this patch was extracted.
    """
    bbox: Tuple[int, int, int, int]
    score: float
    scale: int
