"""
clip_sam — Open-Vocabulary Instance Segmentation using CLIP + SAM3.

Public API surface:
    from clip_sam import CLIPSAMPipeline
    from clip_sam.models import CLIPEncoder, SAM3Segmentor
    from clip_sam.utils import DeviceManager
"""

from clip_sam.pipelines.clip_sam_pipeline import CLIPSAMPipeline
from clip_sam.utils.device import DeviceManager

__version__ = "0.1.0"
__all__ = ["CLIPSAMPipeline", "DeviceManager"]
