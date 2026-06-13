"""
test_clip_encoder.py — Unit tests for CLIPEncoder.

These tests mock the CLIP model so they run without a GPU or model downloads.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image

from clip_sam.models.config import CLIPConfig
from clip_sam.utils.device import DeviceManager


def _make_device_manager(device: str = "cpu") -> DeviceManager:
    dm = MagicMock(spec=DeviceManager)
    dm.device = torch.device(device)
    dm.device_str = device
    dm.is_gpu = False
    return dm


@pytest.fixture()
def mock_clip_model():
    """Return a mock CLIP model that returns fixed-size tensors."""
    model = MagicMock()
    preprocess = MagicMock(side_effect=lambda img: torch.zeros(3, 224, 224))

    # encode_text returns shape (1, 512)
    model.encode_text.return_value = torch.ones(1, 512) / 512 ** 0.5
    # encode_image returns shape (B, 512)
    model.encode_image.side_effect = lambda x: torch.ones(x.shape[0], 512) / 512 ** 0.5

    return model, preprocess


def test_encode_text_shape(mock_clip_model):
    """Text embedding should be (1, D) and normalised."""
    mock_model, mock_preprocess = mock_clip_model
    with patch("clip.load", return_value=(mock_model, mock_preprocess)):
        from clip_sam.models.clip_encoder import CLIPEncoder

        enc = CLIPEncoder(CLIPConfig(), _make_device_manager())
        emb = enc.encode_text("hard hat")

        assert emb.shape[0] == 1, "Batch dim should be 1"
        assert emb.shape[1] > 0, "Embedding dim should be positive"
        # Check near-unit norm
        norm = emb.norm().item()
        assert abs(norm - 1.0) < 0.01, f"Embedding not normalised, norm={norm}"


def test_encode_text_cache(mock_clip_model):
    """Second call with same query should not call model.encode_text again."""
    mock_model, mock_preprocess = mock_clip_model
    with patch("clip.load", return_value=(mock_model, mock_preprocess)):
        from clip_sam.models.clip_encoder import CLIPEncoder

        enc = CLIPEncoder(CLIPConfig(), _make_device_manager())
        enc.encode_text("hard hat")
        enc.encode_text("hard hat")  # Should use cache

        assert mock_model.encode_text.call_count == 1


def test_sliding_window_coords():
    """Sliding window should produce valid non-overlapping-past-boundary coords."""
    with patch("clip.load", return_value=(MagicMock(), MagicMock())):
        from clip_sam.models.clip_encoder import CLIPEncoder

        enc = CLIPEncoder(CLIPConfig(), _make_device_manager())
        coords = enc._sliding_window_coords(W=400, H=300, patch_w=64, patch_h=64, stride_x=32, stride_y=32)

        assert len(coords) > 0
        for x1, y1, x2, y2 in coords:
            assert x1 >= 0 and y1 >= 0
            assert x2 <= 400 and y2 <= 300
            assert x2 - x1 == 64
            assert y2 - y1 == 64


def test_score_patches_returns_sorted(mock_clip_model):
    """score_patches output should be sorted by score descending."""
    mock_model, mock_preprocess = mock_clip_model
    # Make scores vary so order matters
    call_count = [0]

    def varying_encode(x):
        n = x.shape[0]
        scores = torch.linspace(0.1, 0.9, n).unsqueeze(1).expand(n, 512)
        call_count[0] += 1
        return scores

    mock_model.encode_image.side_effect = varying_encode

    with patch("clip.load", return_value=(mock_model, mock_preprocess)):
        from clip_sam.models.clip_encoder import CLIPEncoder

        cfg = CLIPConfig(patch_scales=[64], clip_score_threshold=0.0, batch_size=8)
        enc = CLIPEncoder(cfg, _make_device_manager())
        image = Image.new("RGB", (200, 200), color=(128, 128, 128))
        patches = enc.score_patches(image, "test query")

        scores = [p.score for p in patches]
        assert scores == sorted(scores, reverse=True), "Patches not sorted by score"


def test_score_patches_threshold(mock_clip_model):
    """Patches below threshold should not appear in results."""
    mock_model, mock_preprocess = mock_clip_model
    # All scores will be cosine similarity of equal vectors = 1.0 (high)
    with patch("clip.load", return_value=(mock_model, mock_preprocess)):
        from clip_sam.models.clip_encoder import CLIPEncoder

        # Set threshold very high → nothing should pass
        cfg = CLIPConfig(patch_scales=[64], clip_score_threshold=0.999)
        enc = CLIPEncoder(cfg, _make_device_manager())
        image = Image.new("RGB", (200, 200))
        patches = enc.score_patches(image, "test")
        # With threshold=0.999, all clamp(0,1) values of 1.0 should pass
        # or with normalised vectors dot product = 1.0 → OK
        # Change threshold to unreachable value
        enc.config.clip_score_threshold = 1.01
        patches_filtered = enc.score_patches(image, "filtered")
        assert len(patches_filtered) == 0, "No patches should pass threshold > 1.0"
