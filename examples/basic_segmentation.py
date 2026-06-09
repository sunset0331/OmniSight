"""
basic_segmentation.py — Minimal end-to-end demo of CLIP + SAM3.

Run:
    python examples/basic_segmentation.py --image path/to/image.jpg --query "hard hat"

Prerequisites:
    pip install -e .
    export HF_TOKEN=<your_huggingface_token>
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from PIL import Image

# Allow running from project root without install
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main():
    parser = argparse.ArgumentParser(
        description="Open-vocabulary instance segmentation with CLIP + SAM3"
    )
    parser.add_argument("--image", required=True, help="Path to input image (JPEG/PNG)")
    parser.add_argument("--query", required=True, help="Text query, e.g. 'hard hat'")
    parser.add_argument("--output", default="output_annotated.jpg", help="Output image path")
    parser.add_argument("--device", default=None, help="cuda | mps | cpu  (auto-detect if omitted)")
    parser.add_argument("--threshold", type=float, default=None, help="CLIP score threshold override")
    parser.add_argument("--top-k", type=int, default=None, help="Max candidates for SAM3")
    args = parser.parse_args()

    from clip_sam import CLIPSAMPipeline
    from clip_sam.utils.visualization import save_annotated_image

    # ── Load pipeline ─────────────────────────────────────────────────────
    print(f"\n🚀 Loading CLIP + SAM3 pipeline …")
    pipeline = CLIPSAMPipeline(device=args.device)
    print(f"✅ Device: {pipeline.device_info}")

    # ── Load image ────────────────────────────────────────────────────────
    image = Image.open(args.image).convert("RGB")
    print(f"\n🖼️  Image: {args.image}  ({image.size[0]}×{image.size[1]})")
    print(f"🔍 Query: '{args.query}'")

    # ── Run segmentation ──────────────────────────────────────────────────
    instances = pipeline.segment(
        image,
        args.query,
        clip_threshold=args.threshold,
        top_k=args.top_k,
    )

    # ── Print results ─────────────────────────────────────────────────────
    print(f"\n📊 Results: {len(instances)} instance(s) found")
    print(f"{'#':<4} {'BBox':^25} {'CLIP':>6} {'SAM3':>6} {'Score':>6} {'Area':>7}")
    print("-" * 58)
    for i, inst in enumerate(instances):
        x1, y1, x2, y2 = inst.bbox
        print(
            f"{i+1:<4} ({x1:4d},{y1:4d},{x2:4d},{y2:4d})  "
            f"{inst.clip_score:>6.3f} {inst.sam_score:>6.3f} "
            f"{inst.combined_score:>6.3f} {inst.area:>7d}"
        )

    # ── Save annotated image ───────────────────────────────────────────────
    annotated = pipeline.visualize(image, instances)
    save_annotated_image(annotated, args.output)
    print(f"\n✅ Annotated image saved → {args.output}")


if __name__ == "__main__":
    main()
