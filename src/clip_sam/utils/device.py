"""
device.py — Centralised device detection and management.

WHY a separate module?
    Device selection is referenced by CLIP, SAM3, and the pipeline.
    Centralising it avoids drift (e.g. CLIP on CUDA, SAM3 on CPU).

Strategy:
    1. CUDA (NVIDIA GPU)       — fastest, required for real-time use
    2. MPS  (Apple Silicon)    — good for M1/M2/M3 Mac development
    3. CPU                     — always available, expect 5-20× slower inference
"""

from __future__ import annotations

import logging
import warnings
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)


class DeviceManager:
    """
    Detects and exposes the best available compute device.

    Usage::

        dm = DeviceManager()
        device = dm.device          # torch.device
        device_str = dm.device_str  # "cuda", "mps", or "cpu"
    """

    _PRIORITY = ["cuda", "mps", "cpu"]

    def __init__(self, preferred: str | None = None) -> None:
        """
        Args:
            preferred: Force a specific device ("cuda", "mps", "cpu").
                       Falls back gracefully if requested device is unavailable.
        """
        self._device = self._resolve(preferred)
        self._warn_if_cpu()

    # ── Public API ─────────────────────────────────────────────────────────

    @property
    def device(self) -> torch.device:
        """Return the resolved torch.device."""
        return self._device

    @property
    def device_str(self) -> str:
        """Return device as a plain string ("cuda", "mps", "cpu")."""
        return self._device.type

    @property
    def is_gpu(self) -> bool:
        """True when running on CUDA or MPS (GPU acceleration)."""
        return self._device.type in ("cuda", "mps")

    def info(self) -> dict:
        """Return a dict of device details for logging / health endpoint."""
        info: dict = {"device": self.device_str, "is_gpu": self.is_gpu}
        if self._device.type == "cuda":
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 1
            )
        elif self._device.type == "mps":
            info["note"] = "Apple Silicon MPS — performance is good but slower than CUDA"
        else:
            info["note"] = (
                "CPU mode — inference will be 5-20× slower. "
                "GPU strongly recommended for production."
            )
        return info

    # ── Internal ───────────────────────────────────────────────────────────

    @classmethod
    def _resolve(cls, preferred: str | None) -> torch.device:
        candidates = [preferred] + cls._PRIORITY if preferred else cls._PRIORITY

        for name in candidates:
            if name is None:
                continue
            try:
                if name == "cuda" and torch.cuda.is_available():
                    dev = torch.device("cuda")
                    logger.info("DeviceManager: selected CUDA (%s)", torch.cuda.get_device_name(0))
                    return dev
                elif name == "mps" and torch.backends.mps.is_available():
                    dev = torch.device("mps")
                    logger.info("DeviceManager: selected MPS (Apple Silicon)")
                    return dev
                elif name == "cpu":
                    dev = torch.device("cpu")
                    logger.info("DeviceManager: selected CPU")
                    return dev
            except Exception as exc:  # noqa: BLE001
                logger.warning("DeviceManager: skipping %s (%s)", name, exc)

        # Should never reach here — CPU is always available
        return torch.device("cpu")

    def _warn_if_cpu(self) -> None:
        if self._device.type == "cpu":
            warnings.warn(
                "No GPU detected. Running on CPU. "
                "Expect ~30-90s per image. "
                "Install CUDA drivers or run on a GPU machine for real-time use.",
                RuntimeWarning,
                stacklevel=3,
            )


@lru_cache(maxsize=1)
def get_default_device() -> DeviceManager:
    """Module-level singleton — avoids re-detection on every call."""
    return DeviceManager()
