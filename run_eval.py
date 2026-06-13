#!/usr/bin/env python3
"""Run COCOeval on the downloaded checkpoint file."""
import json
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CHECKPOINT = "/Users/utkarshgaur/python3/clip+sam/benchmark_results_checkpoint.json"
ANNOTATIONS = "/Users/utkarshgaur/python3/clip+sam/data/coco_proxy/annotations/instances_val2017.json"

# --- Load detections ---
print("Loading checkpoint...")
with open(CHECKPOINT) as f:
    results = json.load(f)
print(f"Total detections: {len(results)}")
img_ids = list(set(r["image_id"] for r in results))
print(f"Images evaluated: {len(img_ids)}")

# --- We need real COCO val annotations, download if missing ---
import os, urllib.request, zipfile
ann_path = "/tmp/coco_eval/annotations/instances_val2017.json"
if not os.path.exists(ann_path):
    print("Downloading COCO val2017 annotations (~241MB)...")
    os.makedirs("/tmp/coco_eval", exist_ok=True)
    urllib.request.urlretrieve(
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        "/tmp/coco_eval/ann.zip"
    )
    with zipfile.ZipFile("/tmp/coco_eval/ann.zip") as z:
        z.extractall("/tmp/coco_eval")
    print("Done.")

# --- Load GT ---
print("Loading COCO ground truth...")
coco_gt = COCO(ann_path)

# Filter results to only image IDs present in GT
gt_img_ids = set(coco_gt.getImgIds())
results = [r for r in results if r["image_id"] in gt_img_ids]
img_ids = list(set(r["image_id"] for r in results))
print(f"Valid detections: {len(results)} across {len(img_ids)} images")

if not results:
    print("No valid detections found!")
    exit(1)

coco_dt = coco_gt.loadRes(results)

cats = ["person","car","dog","cat","chair","bottle","laptop","cell phone","book","cup"]
cat_name_to_id = {c["name"]: c["id"] for c in coco_gt.loadCats(coco_gt.getCatIds())}

print("\n" + "="*55)
print("VIT-L/14 BENCHMARK RESULTS")
print("="*55)
print(f"{'Category':<15} | {'AP50 bbox':<9} | {'AP50 mask':<9}")
print("-"*45)

for cat_name in cats:
    cat_id = cat_name_to_id.get(cat_name)
    if not cat_id:
        continue
    row = []
    for iou_type in ["bbox", "segm"]:
        try:
            ce = COCOeval(coco_gt, coco_dt, iou_type)
            ce.params.imgIds = img_ids
            ce.params.catIds = [cat_id]
            ce.evaluate()
            ce.accumulate()
            prec = ce.eval.get("precision", np.array([]))
            ap50 = float(np.mean(prec[1, :, 0, 0, 2])) if prec.size else -1.0
        except Exception as e:
            ap50 = -1.0
        row.append(f"{ap50:.3f}")
    print(f"{cat_name:<15} | {row[0]:<9} | {row[1]:<9}")

print("-"*45)
# Overall
for iou_type in ["bbox", "segm"]:
    try:
        ce = COCOeval(coco_gt, coco_dt, iou_type)
        ce.params.imgIds = img_ids
        ce.params.catIds = [cat_name_to_id[c] for c in cats if c in cat_name_to_id]
        ce.evaluate()
        ce.accumulate()
        ce.summarize()
        overall = ce.stats[1]
    except:
        overall = -1.0
print(f"{'OVERALL':<15} | {overall:.3f}     | (see above)")
print("="*55)
