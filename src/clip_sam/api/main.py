"""
main.py — FastAPI application for CLIP + SAM3 segmentation.

=============================================================================
Step 5: FastAPI Endpoint Design
=============================================================================

Endpoint:  POST /segment
  - Accepts: multipart/form-data
      image: UploadFile (JPEG/PNG)
      query: str
      (optional overrides: clip_threshold, nms_iou_threshold, min_mask_area, top_k)
  - Returns: SegmentationResponse JSON
      {instances, annotated_image_b64, processing_time_ms, device_info}

Endpoint:  GET /health
  - Returns: {status, version, device_info}

WHY singleton pipeline?
    CLIP + SAM3 model loading takes 10-30 seconds.  Loading on every request
    would make the API unusable.  We load once at startup and share the
    instance across requests (FastAPI is single-threaded per worker by default).

WHY not use BackgroundTasks for inference?
    This is a synchronous CPU/GPU-bound task.  FastAPI's BackgroundTasks are
    for post-response work (e.g. logging).  For real async concurrency, use
    Celery + Redis — noted in comments as a production upgrade path.
=============================================================================
"""

from __future__ import annotations

import io
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from dotenv import load_dotenv

# Load HF_TOKEN and configuration
load_dotenv()

from clip_sam import CLIPSAMPipeline
from clip_sam.api.schemas import HealthResponse, InstanceResult, SegmentationResponse
from clip_sam.utils.mask_utils import SegmentationInstance

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Global pipeline instance (loaded once at startup) ──────────────────────
_pipeline: Optional[CLIPSAMPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup; clean up on shutdown."""
    global _pipeline
    logger.info("🚀 Loading CLIP + SAM3 pipeline …")
    _pipeline = CLIPSAMPipeline()
    logger.info("✅ Pipeline ready on %s", _pipeline.device_info)
    yield
    logger.info("🛑 Shutting down pipeline")
    _pipeline = None


app = FastAPI(
    title="CLIP + SAM3 Segmentation API",
    description=(
        "Open-vocabulary instance segmentation for industrial safety. "
        "Send an image and a text query; get back segmentation masks and "
        "confidence scores."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten in production
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Helpers ─────────────────────────────────────────────────────────────────

def _encode_mask_rle(mask: np.ndarray) -> str:
    """Simple run-length encode a boolean mask to a compact string."""
    flat = mask.flatten().tolist()
    rle_parts = []
    count = 1
    for i in range(1, len(flat)):
        if flat[i] == flat[i - 1]:
            count += 1
        else:
            rle_parts.append(f"{flat[i-1]}:{count}")
            count = 1
    rle_parts.append(f"{flat[-1]}:{count}")
    return ",".join(rle_parts)


def _instance_to_schema(
    inst: SegmentationInstance, include_mask: bool = False
) -> InstanceResult:
    return InstanceResult(
        label=inst.label,
        bbox=inst.bbox,
        clip_score=round(inst.clip_score, 4),
        sam_score=round(inst.sam_score, 4),
        combined_score=round(inst.combined_score, 4),
        area=inst.area,
        mask_rle=_encode_mask_rle(inst.mask) if include_mask else None,
    )


# ── Routes ──────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Health check — confirms the pipeline is loaded and returns device info."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not yet initialised")
    return HealthResponse(
        status="ok",
        version="0.1.0",
        device_info=_pipeline.device_info,
    )


@app.post("/segment", response_model=SegmentationResponse, tags=["Inference"])
async def segment(
    image: UploadFile = File(..., description="JPEG or PNG image file."),
    query: str = Form(..., description="Target object to find. For multiple objects, separate by commas."),
    negative_query: Optional[str] = Form(None, description="Comma-separated negative prompts (e.g. background, trees)"),
    clip_threshold: Optional[float] = Form(None, description="Override config default. Try 0.20-0.28."),
    nms_iou_threshold: Optional[float] = Form(None),
    min_mask_area: Optional[int] = Form(None),
    top_k: Optional[int] = Form(None),
    include_mask: bool = Form(False, description="Include RLE masks in response."),
):
    """
    Segment all instances matching the text query in the uploaded image.

    Returns an annotated image (base64 JPEG) and structured instance data.

    **Example cURL**:
    ```bash
    curl -X POST http://localhost:8000/segment \\
      -F "image=@construction.jpg" \\
      -F "query=hard hat" \\
      -F "clip_threshold=0.25"
    ```
    """
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")

    # Validate file type
    if image.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported image type '{image.content_type}'. Use JPEG or PNG.",
        )

    # Read and decode image
    try:
        img_bytes = await image.read()
        pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not decode image: {exc}")

    # Run inference
    t0 = time.perf_counter()
    try:
        queries = [q.strip() for q in query.split(",") if q.strip()]
        neg_queries = [q.strip() for q in negative_query.split(",") if q.strip()] if negative_query else None
        
        if len(queries) > 1:
            multi_results = _pipeline.segment_multi(
                pil_image,
                queries,
                negative_queries=neg_queries,
                clip_threshold=clip_threshold,
                nms_iou_threshold=nms_iou_threshold,
                min_mask_area=min_mask_area,
                top_k=top_k,
            )
            # Flatten instances
            instances = []
            for q_insts in multi_results.values():
                instances.extend(q_insts)
            
            # Global NMS across all queries to prevent overlapping identical objects
            from clip_sam.utils.mask_utils import nms_masks
            iou_thr = nms_iou_threshold or _pipeline.config.post_nms_iou_threshold
            instances.sort(key=lambda x: x.combined_score, reverse=True)
            instances = nms_masks(instances, iou_threshold=iou_thr)
        else:
            instances = _pipeline.segment(
                pil_image,
                queries[0] if queries else query,
                negative_queries=neg_queries,
                clip_threshold=clip_threshold,
                nms_iou_threshold=nms_iou_threshold,
                min_mask_area=min_mask_area,
                top_k=top_k,
            )
    except Exception as exc:
        logger.exception("Inference error for query '%s'", query)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    elapsed_ms = (time.perf_counter() - t0) * 1000

    # Annotate image
    annotated_b64 = _pipeline.visualize_b64(pil_image, instances)

    return SegmentationResponse(
        query=query,
        num_detections=len(instances),
        processing_time_ms=round(elapsed_ms, 1),
        instances=[_instance_to_schema(i, include_mask) for i in instances],
        annotated_image_b64=annotated_b64,
        device_info=_pipeline.device_info,
    )


# ── Dev Server Entry Point ───────────────────────────────────────────────────

def run():
    """Entry point for `clip-sam-api` CLI command."""
    import uvicorn
    uvicorn.run("clip_sam.api.main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    run()
