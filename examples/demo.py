"""
demo.py — Interactive multi-mode demo for CLIP + SAM3.

Shows all three SAM3 usage modes:
  1. clip_hybrid  — CLIP region proposals → Sam3TrackerModel box prompts
  2. sam3_native  — Sam3Model PCS text prompting (one pass, exhaustive)
  3. sam3_exclude — Sam3Model PCS text + negative box exclusion zones

Run:
    python examples/demo.py --image path/to/image.jpg --query "hard hat"
    python examples/demo.py --image path/to/image.jpg --query "handle" --mode sam3_native
    python examples/demo.py --image path/to/image.jpg --query "handle" --mode sam3_exclude \
           --exclude "40,183,318,204"

Prerequisites:
    pip install -e .
    export HF_TOKEN=hf_your_token_here
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from PIL import Image
from dotenv import load_dotenv

# Load environment variables (like HF_TOKEN) from .env file
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def parse_box(s: str):
    """Parse 'x1,y1,x2,y2' string into a (x1,y1,x2,y2) tuple."""
    parts = [int(x.strip()) for x in s.split(",")]
    assert len(parts) == 4, f"Expected 4 integers, got: {s}"
    return tuple(parts)


def print_results(instances, mode: str):
    print(f"\n📊 Mode: {mode}")
    print(f"   {len(instances)} instance(s) found")
    if not instances:
        print("   (try lowering --clip-threshold or using sam3_native mode)")
        return
    print(f"\n{'#':<4} {'BBox':^25} {'CLIP':>6} {'SAM3':>6} {'Score':>7} {'Area':>8}")
    print("-" * 60)
    for i, inst in enumerate(instances):
        x1, y1, x2, y2 = inst.bbox
        print(
            f"{i+1:<4} ({x1:4d},{y1:4d},{x2:4d},{y2:4d})  "
            f"{inst.clip_score:>6.3f} {inst.sam_score:>6.3f} "
            f"{inst.combined_score:>7.3f} {inst.area:>8d}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="CLIP + SAM3 segmentation demo — three operating modes"
    )
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--query", type=str, required=True, help="Text query, e.g. 'hard hat'")
    parser.add_argument("--negative-query", type=str, default=None, help="Negative text query, e.g. 'baseball cap, background'")
    parser.add_argument("--output", type=str, default="demo_output.jpg")
    parser.add_argument("--device",    default=None, help="cuda | mps | cpu")
    parser.add_argument(
        "--mode",
        default="clip_hybrid",
        choices=["clip_hybrid", "sam3_native", "sam3_exclude"],
        help=(
            "clip_hybrid : CLIP proposals → Sam3TrackerModel (SAM2-style box prompts)\n"
            "sam3_native : Sam3Model PCS — text → all instances in one forward pass\n"
            "sam3_exclude: Sam3Model PCS text + negative box exclusion zones"
        ),
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        metavar="x1,y1,x2,y2",
        help="Exclusion zones for sam3_exclude mode, e.g. '40,183,318,204'",
    )
    parser.add_argument("--clip-threshold", type=float, default=None)
    parser.add_argument("--top-k",          type=int,   default=None)
    args = parser.parse_args()

    from clip_sam import CLIPSAMPipeline
    from clip_sam.utils.visualization import save_annotated_image

    print(f"\n🚀 Loading pipeline …")
    pipeline = CLIPSAMPipeline(device=args.device)
    print(f"✅ Device: {pipeline.device_info}")

    image = Image.open(args.image).convert("RGB")
    print(f"🖼️  Image: {args.image} ({image.size[0]}×{image.size[1]})")
    print(f"🔍 Query: '{args.query}'  |  Mode: {args.mode}")

    if args.mode == "sam3_exclude":
        exclude_boxes = [parse_box(b) for b in args.exclude]
        if not exclude_boxes:
            print("⚠️  sam3_exclude mode requires --exclude x1,y1,x2,y2")
            sys.exit(1)
        print(f"🚫 Exclusion zones: {exclude_boxes}")
        instances = pipeline.sam3.predict_text_with_exclusion(
            image, args.query, exclude_boxes
        )
        # Wrap raw MaskResults into SegmentationInstances for visualization
        from clip_sam.utils.mask_utils import build_instances
        instances = build_instances(instances, [m.score for m in instances], args.query)

    else:
        neg_queries = [q.strip() for q in args.negative_query.split(",")] if args.negative_query else None
        instances = pipeline.segment(
            image,
            args.query,
            negative_queries=neg_queries,
            mode=args.mode,
            clip_threshold=args.clip_threshold,
            top_k=args.top_k,
        )

    print_results(instances, args.mode)

    annotated = pipeline.visualize(image, instances)
    save_annotated_image(annotated, args.output)
    print(f"\n✅ Annotated image saved → {args.output}")


if __name__ == "__main__":
    main()
