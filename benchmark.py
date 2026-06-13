#!/usr/bin/env python3
import argparse
import json
import logging
import time
import requests
import random
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm
import numpy as np

# pycocotools imports
try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import pycocotools.mask as maskUtils
except ImportError:
    print("Error: pycocotools is required. Please install it using: pip install pycocotools")
    exit(1)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Descriptive prompts significantly improve CLIP recall over bare class names.
# CLIP was trained on natural captions, not single nouns.
COCO_PROMPT_MAP = {
    "person":     "a photo of a person or human figure",
    "car":        "a photo of a car or automobile",
    "dog":        "a photo of a dog",
    "cat":        "a photo of a cat",
    "chair":      "a photo of a chair or seat",
    "bottle":     "a photo of a bottle",
    "laptop":     "a photo of an open laptop computer",
    "cell phone": "a photo of a cell phone or smartphone",
    "book":       "a photo of a book",
    "cup":        "a photo of a cup or mug",
}
# Reverse map: descriptive prompt → original COCO category name
COCO_PROMPT_TO_NAME = {v: k for k, v in COCO_PROMPT_MAP.items()}

def decode_mask_rle_numpy(rle_str: str, shape: tuple) -> np.ndarray:
    """Decodes the custom API RLE format into a binary mask numpy array."""
    if not rle_str:
        return np.zeros(shape, dtype=np.uint8)
    parts = rle_str.split(',')
    vals = [True if p.split(':')[0] == 'True' else False for p in parts]
    counts = [int(p.split(':')[1]) for p in parts]
    return np.repeat(vals, counts).reshape(shape).astype(np.uint8)

class COCOBenchmarkLoader:
    """Loads COCO val2017 annotations and subsets the dataset."""
    def __init__(self, annotations_path: str, subset_size: int, seed: int, target_categories: List[str]):
        self.annotations_path = Path(annotations_path)
        if not self.annotations_path.exists():
            raise FileNotFoundError(f"Annotations not found at {self.annotations_path}. Did you run setup_data.py?")
        
        logger.info(f"Loading COCO annotations from {self.annotations_path}...")
        self.coco = COCO(str(self.annotations_path))
        
        # Map target category names to COCO category IDs
        self.category_name_to_id = {}
        self.category_id_to_name = {}
        self.valid_category_ids = []
        
        all_cats = self.coco.loadCats(self.coco.getCatIds())
        cat_name_map = {cat['name']: cat['id'] for cat in all_cats}
        
        for name in target_categories:
            if name in cat_name_map:
                cat_id = cat_name_map[name]
                self.category_name_to_id[name] = cat_id
                self.category_id_to_name[cat_id] = name
                self.valid_category_ids.append(cat_id)
            else:
                logger.warning(f"Category '{name}' not found in COCO. Skipping.")
                
        # Get all image IDs that contain at least one target category
        all_img_ids = set()
        for cat_id in self.valid_category_ids:
            all_img_ids.update(self.coco.getImgIds(catIds=[cat_id]))
        all_img_ids = list(all_img_ids)
        
        # Subsetting
        random.seed(seed)
        random.shuffle(all_img_ids)
        self.img_ids = all_img_ids[:subset_size]
        logger.info(f"Selected {len(self.img_ids)} images for evaluation.")

    def get_images(self) -> List[dict]:
        return self.coco.loadImgs(self.img_ids)

class COCOEvaluator:
    """Evaluates the OmniSight pipeline using pycocotools."""
    def __init__(self, api_url: str, loader: COCOBenchmarkLoader, images_dir: Path, target_categories: List[str]):
        self.api_url = api_url
        self.loader = loader
        self.images_dir = images_dir
        self.target_categories = target_categories
        self.results = []
        
        # Ground truth COCO format needed for COCOeval
        self.gt_coco = self.loader.coco
        
    def evaluate_image(self, img_info: dict) -> List[dict]:
        """Calls the API and converts results to COCO format."""
        img_path = self.images_dir / img_info['file_name']
        if not img_path.exists():
            logger.error(f"Image not found: {img_path}")
            return []

        # Use descriptive prompts instead of bare category names for better CLIP alignment
        query_str = ",".join(COCO_PROMPT_MAP.get(c, c) for c in self.target_categories)
        
        # API call - Using the actual FastAPI multipart/form-data interface
        files = {"image": (img_info['file_name'], open(img_path, "rb"), "image/jpeg")}
        data = {
            "query": query_str,
            "negative_queries": "background,wall,floor,ceiling,sky,road,sidewalk,grass,pavement",
            "include_mask": "true",
            "top_k": 30
        }
        
        try:
            response = requests.post(self.api_url, files=files, data=data, timeout=3000)
            if response.status_code != 200:
                # Retry once
                time.sleep(2)
                files["image"].seek(0)
                response = requests.post(self.api_url, files=files, data=data, timeout=3000)
                response.raise_for_status()
                
            res_json = response.json()
        except Exception as e:
            logger.error(f"API request failed for {img_info['file_name']}: {e}")
            return []
            
        instances = res_json.get("instances", [])
        formatted_results = []
        
        for inst in instances:
            cat_name = inst.get("label")
            # Reverse map descriptive prompt back to original COCO name
            cat_name = COCO_PROMPT_TO_NAME.get(cat_name, cat_name)
            cat_id = self.loader.category_name_to_id.get(cat_name)
            if not cat_id:
                continue # Skip if label isn't in target categories
                
            # COCO bbox format: [x, y, width, height]
            x1, y1, x2, y2 = inst["bbox"]
            w = x2 - x1
            h = y2 - y1
            
            # Create COCO format result
            res = {
                "image_id": img_info['id'],
                "category_id": cat_id,
                "bbox": [x1, y1, w, h],
                "score": inst.get("combined_score", inst.get("confidence", 0.0))
            }
            
            # Handle mask
            mask_rle_str = inst.get("mask_rle")
            if mask_rle_str:
                img_h, img_w = img_info['height'], img_info['width']
                binary_mask = decode_mask_rle_numpy(mask_rle_str, (img_h, img_w))
                # Encode binary mask to COCO RLE
                encoded_mask = maskUtils.encode(np.asfortranarray(binary_mask))
                # COCO RLE counts is a bytes object, decode to str for JSON serialization
                encoded_mask['counts'] = encoded_mask['counts'].decode('utf-8')
                res["segmentation"] = encoded_mask
            
            formatted_results.append(res)
            
        return formatted_results

    def run_benchmark(self, checkpoint_file: str):
        images = self.loader.get_images()
        start_time = time.time()
        
        logger.info(f"Starting API evaluation on {len(images)} images...")
        with tqdm(total=len(images), desc="Evaluating") as pbar:
            for i, img_info in enumerate(images):
                img_results = self.evaluate_image(img_info)
                self.results.extend(img_results)
                
                pbar.set_postfix({"Detections": len(self.results)})
                pbar.update(1)
                
                # Checkpoint every 50 images
                if (i + 1) % 50 == 0:
                    with open(checkpoint_file, "w") as f:
                        json.dump(self.results, f)
                        
        total_time = time.time() - start_time
        logger.info(f"Finished API evaluation in {total_time:.1f}s.")
        return total_time
        
    def compute_metrics(self) -> dict:
        if not self.results:
            logger.warning("No detections found across all images.")
            return {}
            
        # COCOeval needs the results in its internal COCO object format
        coco_dt = self.gt_coco.loadRes(self.results)
        
        metrics = {}
        
        # BBox Evaluation
        logger.info("Running COCOeval for bounding boxes...")
        coco_eval_bbox = COCOeval(self.gt_coco, coco_dt, "bbox")
        coco_eval_bbox.params.imgIds = self.loader.img_ids
        coco_eval_bbox.params.catIds = self.loader.valid_category_ids
        coco_eval_bbox.evaluate()
        coco_eval_bbox.accumulate()
        coco_eval_bbox.summarize()
        
        metrics["bbox"] = {
            "AP": coco_eval_bbox.stats[0],
            "AP50": coco_eval_bbox.stats[1]
        }
        
        # Per-category BBox AP
        metrics["bbox"]["per_category_ap50"] = {}
        for idx, cat_id in enumerate(coco_eval_bbox.params.catIds):
            # Evaluate just this category
            ce = COCOeval(self.gt_coco, coco_dt, "bbox")
            ce.params.imgIds = self.loader.img_ids
            ce.params.catIds = [cat_id]
            ce.evaluate()
            ce.accumulate()
            # Stats[1] is AP50
            if len(ce.eval['precision']) > 0:
                ap50 = np.mean(ce.eval['precision'][1, :, :, 0, 2]) # [T=0.5, R, K=cat, A=all, M=100]
            else:
                ap50 = 0.0
            metrics["bbox"]["per_category_ap50"][self.loader.category_id_to_name[cat_id]] = ap50
            
        # Segmentation Evaluation
        has_masks = any("segmentation" in r for r in self.results)
        if has_masks:
            logger.info("Running COCOeval for segmentation masks...")
            coco_eval_mask = COCOeval(self.gt_coco, coco_dt, "segm")
            coco_eval_mask.params.imgIds = self.loader.img_ids
            coco_eval_mask.params.catIds = self.loader.valid_category_ids
            coco_eval_mask.evaluate()
            coco_eval_mask.accumulate()
            coco_eval_mask.summarize()
            
            metrics["mask"] = {
                "AP": coco_eval_mask.stats[0],
                "AP50": coco_eval_mask.stats[1]
            }
            
            # Per-category Mask AP
            metrics["mask"]["per_category_ap50"] = {}
            for idx, cat_id in enumerate(coco_eval_mask.params.catIds):
                ce = COCOeval(self.gt_coco, coco_dt, "segm")
                ce.params.imgIds = self.loader.img_ids
                ce.params.catIds = [cat_id]
                ce.evaluate()
                ce.accumulate()
                if len(ce.eval['precision']) > 0:
                    ap50 = np.mean(ce.eval['precision'][1, :, :, 0, 2])
                else:
                    ap50 = 0.0
                metrics["mask"]["per_category_ap50"][self.loader.category_id_to_name[cat_id]] = ap50
                
        return metrics

def print_summary_table(metrics: dict, target_categories: List[str]):
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"{'Category':<15} | {'AP50 bbox':<9} | {'AP50 mask':<9}")
    print("-" * 40)
    
    bbox_cat_metrics = metrics.get("bbox", {}).get("per_category_ap50", {})
    mask_cat_metrics = metrics.get("mask", {}).get("per_category_ap50", {})
    
    for cat in target_categories:
        if cat in bbox_cat_metrics:
            bbox_ap = f"{bbox_cat_metrics[cat]:.3f}"
            mask_ap = f"{mask_cat_metrics.get(cat, 0.0):.3f}"
            print(f"{cat:<15} | {bbox_ap:<9} | {mask_ap:<9}")
            
    print("-" * 40)
    overall_bbox_ap = metrics.get("bbox", {}).get("AP50", 0.0)
    overall_mask_ap = metrics.get("mask", {}).get("AP50", 0.0)
    print(f"{'OVERALL':<15} | {overall_bbox_ap:.3f}     | {overall_mask_ap:.3f}")
    print("="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(description="OmniSight COCO Benchmark")
    parser.add_argument("--subset", type=int, default=100, help="Number of images to evaluate (default: 100)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subset sampling (default: 42)")
    parser.add_argument("--categories", type=str, default="person,car,dog,cat,chair,bottle,laptop,cell phone,book,cup", 
                        help="Comma-separated list of categories to evaluate")
    parser.add_argument("--output", type=str, default="benchmark_results.json", help="Output JSON filename")
    parser.add_argument("--api-url", type=str, default="http://localhost:8080/segment", help="FastAPI endpoint URL")
    parser.add_argument("--data-dir", type=str, default="./data/coco", help="Path to COCO dataset root directory")
    
    args = parser.parse_args()
    target_cats = [c.strip() for c in args.categories.split(",")]
    
    base_dir = Path(args.data_dir)
    images_dir = base_dir / "val2017"
    annotations_path = base_dir / "annotations" / "instances_val2017.json"
    checkpoint_file = "benchmark_results_checkpoint.json"
    
    print(f"--- Configuration ---")
    print(f"Subset Size : {args.subset}")
    print(f"Seed        : {args.seed}")
    print(f"API URL     : {args.api_url}")
    print(f"Categories  : {len(target_cats)} -> {', '.join(target_cats)}")
    print(f"---------------------\n")
    
    try:
        loader = COCOBenchmarkLoader(annotations_path, args.subset, args.seed, target_cats)
    except FileNotFoundError as e:
        logger.error(e)
        return
        
    evaluator = COCOEvaluator(args.api_url, loader, images_dir, target_cats)
    
    # Run evaluation
    total_time = evaluator.run_benchmark(checkpoint_file)
    
    # Compute metrics
    metrics = evaluator.compute_metrics()
    
    if metrics:
        # Save final results
        final_results = {
            "config": {
                "subset_size": args.subset,
                "seed": args.seed,
                "categories": target_cats,
            },
            "runtime_seconds": total_time,
            "metrics": metrics
        }
        
        with open(args.output, "w") as f:
            json.dump(final_results, f, indent=2)
            
        logger.info(f"Final results saved to {args.output}")
        
        # Print Table
        print_summary_table(metrics, target_cats)

if __name__ == "__main__":
    main()
