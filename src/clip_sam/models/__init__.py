"""clip_sam.models package."""
from clip_sam.models.types import ScoredPatch
from clip_sam.models.config import PipelineConfig, CLIPConfig, SAM3Config
# CLIPEncoder and SAM3Segmentor import lazily — import them directly when needed
# to avoid triggering circular dependencies through the utils package.

__all__ = [
    "ScoredPatch",
    "PipelineConfig", "CLIPConfig", "SAM3Config",
]
