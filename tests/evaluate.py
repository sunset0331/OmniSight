"""
evaluate.py — Precision, Recall, IoU evaluation with MLflow logging.

=============================================================================
Step 6: Evaluation Pipeline
=============================================================================

Metrics computed per query class:
  - Precision   = TP / (TP + FP)   — how many detections are correct
  - Recall      = TP / (TP + FN)   — how many GT instances are found
  - F1          = 2·P·R / (P+R)    — harmonic mean
  - mIoU        = mean mask IoU over matched pairs (threshold ≥ 0.5)
  - AP@0.5      = average precision at IoU 0.5

GT format: COCO JSON annotations.
Prediction format: our SegmentationInstance objects.

MLflow experiment structure:
  experiment: "clip_sam_baseline"
  run: named by query + timestamp
  params:  clip_threshold, nms_iou_threshold, top_k, device
  metrics: precision, recall, f1, mIoU per class + macro average
  artifacts: annotated images (sample), metrics CSV

=============================================================================
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import mlflow.pytorch
import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask
from pycocotools.coco import COCO
from tqdm import tqdm

from clip_sam import CLIPSAMPipeline
from clip_sam.utils.mask_utils import SegmentationInstance
from clip_sam.utils.proposal_utils import mask_iou
from clip_sam.utils.visualization import annotate_image, save_annotated_image

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

# COCO categories to evaluate as text queries
EVAL_QUERIES: Dict[str, str] = {
    "person":       "person",
    "bicycle":      "bicycle",
    "backpack":     "backpack",
    "handbag":      "handbag",
    "sports ball":  "sports ball",
}

IOU_MATCH_THRESHOLD = 0.5   # IoU threshold to declare a TP

DATA_DIR = Path(__file__).parents[4] / "data"
RESULTS_DIR = Path(__file__).parents[4] / "results"


# ── Metric Computation ────────────────────────────────────────────────────────

def compute_metrics_for_class(
    gt_masks: List[np.ndarray],
    pred_instances: List[SegmentationInstance],
    iou_threshold: float = IOU_MATCH_THRESHOLD,
) -> Dict[str, float]:
    """
    Compute detection metrics for a single query class.

    Matching strategy:
      For each GT mask (in order), find the highest-IoU unmatched prediction.
      If IoU ≥ threshold → True Positive (TP).
      Unmatched GTs → False Negatives (FN).
      Unmatched predictions → False Positives (FP).

    Args:
        gt_masks: Ground-truth binary masks for this category.
        pred_instances: Predicted instances for the same category.
        iou_threshold: IoU match threshold.

    Returns:
        Dict with keys: precision, recall, f1, mIoU, num_gt, num_pred.
    """
    n_gt = len(gt_masks)
    n_pred = len(pred_instances)

    if n_gt == 0 and n_pred == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "mIoU": 1.0, "num_gt": 0, "num_pred": 0}
    if n_gt == 0:
        return {"precision": 0.0, "recall": 1.0, "f1": 0.0, "mIoU": 0.0, "num_gt": 0, "num_pred": n_pred}
    if n_pred == 0:
        return {"precision": 1.0, "recall": 0.0, "f1": 0.0, "mIoU": 0.0, "num_gt": n_gt, "num_pred": 0}

    matched_pred = set()
    matched_ious: List[float] = []
    tp = 0

    for gt_mask in gt_masks:
        best_iou = 0.0
        best_j = -1
        for j, pred in enumerate(pred_instances):
            if j in matched_pred:
                continue
            iou = mask_iou(gt_mask, pred.mask)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_threshold and best_j >= 0:
            tp += 1
            matched_pred.add(best_j)
            matched_ious.append(best_iou)

    fp = n_pred - tp
    fn = n_gt - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    m_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mIoU": round(m_iou, 4),
        "num_gt": n_gt,
        "num_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


# ── Main Evaluation Loop ──────────────────────────────────────────────────────

def run_evaluation(
    pipeline: CLIPSAMPipeline,
    coco_ann_path: Path,
    coco_img_dir: Path,
    queries: Dict[str, str] = EVAL_QUERIES,
    num_images: int = 20,
    mlflow_run_name: Optional[str] = None,
    save_annotated: bool = True,
) -> Dict[str, Any]:
    """
    Full evaluation loop over COCO val2017 subset with MLflow logging.

    Args:
        pipeline: Loaded CLIPSAMPipeline.
        coco_ann_path: Path to instances_val2017.json.
        coco_img_dir: Directory of COCO val2017 images.
        queries: Dict mapping COCO category name → text query string.
        num_images: Number of images to evaluate (subset for speed).
        mlflow_run_name: Name for the MLflow run.
        save_annotated: If True, save annotated images to results/.

    Returns:
        Dict with per-class and macro-averaged metrics.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    coco = COCO(str(coco_ann_path))
    all_img_ids = coco.getImgIds()[:num_images]

    run_name = mlflow_run_name or f"clip_sam_{int(time.time())}"
    mlflow.set_experiment("clip_sam_baseline")

    with mlflow.start_run(run_name=run_name):
        # Log pipeline params
        mlflow.log_params({
            "clip_model": pipeline.config.clip.model_name,
            "clip_threshold": pipeline.config.clip.clip_score_threshold,
            "patch_scales": str(pipeline.config.clip.patch_scales),
            "nms_iou_threshold": pipeline.config.post_nms_iou_threshold,
            "sam3_model": pipeline.config.sam3.hf_model_id,
            "device": pipeline.device_info["device"],
            "num_eval_images": num_images,
        })

        class_metrics: Dict[str, List[Dict]] = {q: [] for q in queries}

        for img_id in tqdm(all_img_ids, desc="Evaluating"):
            img_info = coco.loadImgs(img_id)[0]
            img_path = coco_img_dir / img_info["file_name"]

            if not img_path.exists():
                logger.warning("Image not found: %s", img_path)
                continue

            image = Image.open(img_path).convert("RGB")
            W, H = image.size

            # Run all queries on this image (SAM3 image cached)
            pred_results = pipeline.segment_multi(image, list(queries.values()))

            for cat_name, query in queries.items():
                # Ground-truth masks for this category on this image
                cat_ids = coco.getCatIds(catNms=[cat_name])
                ann_ids = coco.getAnnIds(imgIds=img_id, catIds=cat_ids, iscrowd=False)
                anns = coco.loadAnns(ann_ids)

                gt_masks = []
                for ann in anns:
                    if ann.get("segmentation"):
                        rle = coco.annToRLE(ann)
                        mask = coco_mask.decode(rle).astype(bool)
                        gt_masks.append(mask)

                preds = pred_results.get(query, [])
                metrics = compute_metrics_for_class(gt_masks, preds)
                class_metrics[cat_name].append(metrics)

            # Save annotated image for first 3 images
            if save_annotated and all_img_ids.index(img_id) < 3:
                all_instances = [
                    inst
                    for preds in pred_results.values()
                    for inst in preds
                ]
                ann_bgr = annotate_image(image, all_instances)
                ann_path = RESULTS_DIR / f"annotated_{img_info['file_name']}"
                save_annotated_image(ann_bgr, str(ann_path))
                mlflow.log_artifact(str(ann_path), artifact_path="annotated_images")

        # Aggregate metrics per class
        summary = {}
        macro_precision, macro_recall, macro_f1, macro_iou = [], [], [], []

        for cat_name, per_image_metrics in class_metrics.items():
            if not per_image_metrics:
                continue
            avg = {
                k: round(float(np.mean([m[k] for m in per_image_metrics])), 4)
                for k in ["precision", "recall", "f1", "mIoU"]
            }
            summary[cat_name] = avg
            macro_precision.append(avg["precision"])
            macro_recall.append(avg["recall"])
            macro_f1.append(avg["f1"])
            macro_iou.append(avg["mIoU"])

            # Log per-class metrics
            for metric_name, value in avg.items():
                mlflow.log_metric(f"{cat_name}/{metric_name}", value)

        # Macro averages
        macro = {
            "macro_precision": round(float(np.mean(macro_precision)), 4),
            "macro_recall":    round(float(np.mean(macro_recall)), 4),
            "macro_f1":        round(float(np.mean(macro_f1)), 4),
            "macro_mIoU":      round(float(np.mean(macro_iou)), 4),
        }
        summary["macro"] = macro
        mlflow.log_metrics(macro)

        # Save full results JSON as artifact
        results_json = RESULTS_DIR / f"results_{run_name}.json"
        with open(results_json, "w") as f:
            json.dump(summary, f, indent=2)
        mlflow.log_artifact(str(results_json))

        logger.info("Evaluation complete. Results saved to %s", results_json)
        _print_results_table(summary)

    return summary


def _print_results_table(summary: Dict[str, Any]) -> None:
    """Pretty-print evaluation results."""
    print("\n" + "=" * 65)
    print(f"{'Category':<20} {'Precision':>9} {'Recall':>7} {'F1':>7} {'mIoU':>7}")
    print("-" * 65)
    for cat, metrics in summary.items():
        if cat == "macro":
            continue
        print(
            f"{cat:<20} {metrics['precision']:>9.4f} {metrics['recall']:>7.4f} "
            f"{metrics['f1']:>7.4f} {metrics['mIoU']:>7.4f}"
        )
    print("-" * 65)
    m = summary.get("macro", {})
    print(
        f"{'MACRO AVG':<20} {m.get('macro_precision',0):>9.4f} "
        f"{m.get('macro_recall',0):>7.4f} {m.get('macro_f1',0):>7.4f} "
        f"{m.get('macro_mIoU',0):>7.4f}"
    )
    print("=" * 65)


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Evaluate CLIP + SAM3 on COCO val2017 subset")
    parser.add_argument("--data-dir",    type=Path, default=DATA_DIR, help="Root data directory")
    parser.add_argument("--num-images",  type=int,  default=20,       help="Number of images to evaluate")
    parser.add_argument("--mlflow-run",  type=str,  default=None,     help="MLflow run name")
    parser.add_argument("--device",      type=str,  default=None,     help="cuda | mps | cpu")
    args = parser.parse_args()

    ann_path = args.data_dir / "coco_subset" / "annotations" / "instances_val2017.json"
    img_dir  = args.data_dir / "coco_subset" / "images"

    if not ann_path.exists():
        print(f"ERROR: Annotations not found at {ann_path}")
        print("Run: python -m clip_sam.data.downloader")
        raise SystemExit(1)

    pipeline = CLIPSAMPipeline(device=args.device)
    run_evaluation(
        pipeline,
        ann_path,
        img_dir,
        num_images=args.num_images,
        mlflow_run_name=args.mlflow_run,
    )
