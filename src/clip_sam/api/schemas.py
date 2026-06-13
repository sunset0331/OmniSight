"""
schemas.py — Pydantic request/response models for the FastAPI endpoint.

WHY Pydantic schemas?
    FastAPI uses them for automatic request validation, serialisation,
    and Swagger UI generation.  Separating schemas from business logic
    keeps the API contract explicit and versionable.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from pydantic import BaseModel, Field


class SegmentationRequest(BaseModel):
    """Parameters embedded in the multipart form alongside the image file."""

    query: str = Field(
        ...,
        description="Free-form text query, e.g. 'hard hat' or 'person without gloves'.",
        examples=["hard hat"],
        min_length=1,
        max_length=200,
    )
    negative_query: Optional[str] = Field(
        None,
        description="Optional negative prompts separated by commas, e.g. 'background, trees'.",
        max_length=200,
    )
    clip_threshold: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Override CLIP score threshold (default from config ~0.22).",
    )
    nms_iou_threshold: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Override post-SAM3 mask NMS IoU threshold (default ~0.4).",
    )
    min_mask_area: Optional[int] = Field(
        None,
        ge=0,
        description="Override minimum mask area in pixels (default 200).",
    )
    top_k: Optional[int] = Field(
        None,
        ge=1,
        le=50,
        description="Override max candidates forwarded to SAM3 (default 20).",
    )


class InstanceResult(BaseModel):
    """Single detected + segmented instance in the API response."""

    label: str = Field(description="The text query that produced this detection.")
    bbox: Tuple[int, int, int, int] = Field(
        description="Tight bounding box [x1, y1, x2, y2] of the mask."
    )
    clip_score: float = Field(description="CLIP cosine similarity ∈ [0,1].")
    sam_score: float = Field(description="SAM3 mask-quality IOU score ∈ [0,1].")
    combined_score: float = Field(description="Fused ranking score ∈ [0,1].")
    area: int = Field(description="Foreground pixel count.")
    # Mask is omitted from JSON by default (large); clients can request it
    mask_rle: Optional[str] = Field(
        None,
        description=(
            "Run-length encoded binary mask string (row-major). "
            "Only included when ?include_mask=true."
        ),
    )


class SegmentationResponse(BaseModel):
    """Full API response."""

    query: str
    num_detections: int
    processing_time_ms: float = Field(description="Total server-side inference time.")
    instances: List[InstanceResult]
    annotated_image_b64: str = Field(
        description="Base64-encoded JPEG of the annotated image."
    )
    device_info: dict = Field(description="Device used for inference.")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str
    device_info: dict
