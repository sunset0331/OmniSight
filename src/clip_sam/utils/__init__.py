"""clip_sam.utils package.

Kept minimal — do NOT eagerly import from mask_utils or proposal_utils here.
Those modules import from clip_sam.models, which would recreate the circular
import cycle: models → utils/__init__ → mask_utils → proposal_utils → models.

Import utils submodules directly in the files that need them.
"""
from clip_sam.utils.device import DeviceManager, get_default_device

__all__ = ["DeviceManager", "get_default_device"]
