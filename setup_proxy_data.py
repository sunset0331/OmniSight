import os
import json
import shutil
from pathlib import Path
from PIL import Image
import numpy as np
import pycocotools.mask as maskUtils

def create_proxy_dataset():
    base_dir = Path("./data/coco_proxy")
    images_dir = base_dir / "val2017"
    ann_dir = base_dir / "annotations"
    
    images_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    
    test_images_dir = Path("./test_images")
    if not test_images_dir.exists():
        print("test_images dir not found. Cannot create proxy data.")
        return
        
    image_files = list(test_images_dir.glob("*.jpg"))
    if not image_files:
        print("No images found in test_images.")
        return
        
    # We will use exactly 5 images
    image_files = image_files[:5]
    
    coco_json = {
        "info": {"description": "Proxy dataset"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"supercategory": "person", "id": 1, "name": "person"},
            {"supercategory": "vehicle", "id": 3, "name": "car"},
            {"supercategory": "animal", "id": 17, "name": "cat"},
            {"supercategory": "animal", "id": 18, "name": "dog"}
        ]
    }
    
    ann_id = 1
    for img_id, img_path in enumerate(image_files, 1):
        # Format filename to COCO style: 000000000001.jpg
        coco_filename = f"{img_id:012d}.jpg"
        dest_path = images_dir / coco_filename
        shutil.copy2(img_path, dest_path)
        
        with Image.open(dest_path) as img:
            w, h = img.size
            
        coco_json["images"].append({
            "id": img_id,
            "file_name": coco_filename,
            "width": w,
            "height": h
        })
        
        # Add a dummy ground truth annotation (person covering middle 50%)
        # Just to ensure evaluation logic works and metric doesn't error out.
        x, y = w // 4, h // 4
        box_w, box_h = w // 2, h // 2
        
        # Dummy mask RLE
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y:y+box_h, x:x+box_w] = 1
        rle = maskUtils.encode(np.asfortranarray(mask))
        rle['counts'] = rle['counts'].decode('utf-8')
        
        coco_json["annotations"].append({
            "id": ann_id,
            "image_id": img_id,
            "category_id": 1, # person
            "segmentation": rle,
            "area": box_w * box_h,
            "bbox": [x, y, box_w, box_h],
            "iscrowd": 0
        })
        ann_id += 1
        
    ann_file = ann_dir / "instances_val2017.json"
    with open(ann_file, "w") as f:
        json.dump(coco_json, f)
        
    print(f"Proxy dataset created at {base_dir}")
    print(f"Run benchmark with: python benchmark.py --data-dir ./data/coco_proxy --subset 5")

if __name__ == "__main__":
    create_proxy_dataset()
