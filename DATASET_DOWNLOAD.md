# Dataset Download Guide

## Overview

This guide walks through downloading 3 validation datasets for the CLIP+SAM pipeline:
- **COCO**: General-purpose everyday objects
- **OpenImages**: Diverse categories including safety equipment
- **Mapillary Vistas**: Urban infrastructure and street-level scenes

**Total:** ~55 images, ~140MB
**Expected Time:** 20-30 minutes

---

## ⏱️ Detailed Time Breakdown

### Setup Phase (2-3 minutes)
```
├─ Install download tools          : 1 min
├─ Create directories              : 30 sec
└─ Validate environment            : 30 sec
```

### Download Phase (15-20 minutes)

#### Dataset 1: COCO (5-7 minutes)
```
├─ Download annotations (17MB)     : 2 min
├─ Extract annotations             : 1 min
├─ Download 20 images (15MB)       : 3-4 min
└─ Process annotations             : 1 min
```

#### Dataset 2: OpenImages (6-8 minutes)
```
├─ Install openimages tool         : 1 min
├─ Download 20 images (20MB)       : 4-5 min
├─ Extract and organize            : 1 min
└─ Parse metadata                  : 1 min
```

#### Dataset 3: Mapillary (4-5 minutes)
```
├─ Validate existing images        : 1 min
├─ Copy/organize files             : 2 min
├─ Parse annotations               : 1 min
└─ Generate metadata               : 1 min
```

### Validation Phase (2-3 minutes)
```
├─ Verify all downloads            : 1 min
├─ Check integrity                 : 1 min
└─ Generate report                 : 1 min
```

---

## 🚀 Quick Start

### Option 1: Full Automatic Download (Recommended)

```bash
cd /Users/utkarshgaur/python3/clip+sam

# 1. Setup environment (1 min)
bash scripts/setup_datasets.sh

# 2. Download all datasets (20-30 min)
python scripts/download_datasets.py
```

**What you'll see:**
```
🚀 Starting dataset downloads...
📁 Output directory: validation_data

============================================================
📥 Dataset 1/3: COCO
============================================================
⏳ Downloading COCO annotations...
  Fetching: http://images.cocodataset.org/annotations/...
  ✓ Extracted annotations
⏳ Downloading 20 sample images...
  Found 20 suitable images
  ✓ Downloaded 1/20 images
  ...
  ✓ Downloaded 20/20 images
  ✓ Saved unified annotations

============================================================
📥 Dataset 2/3: OpenImages
============================================================
⏳ Using openimages CLI tool...
⏳ Downloading 20 images per category...
  ✓ Downloaded 22 images
  Parsing annotations...

============================================================
📥 Dataset 3/3: Mapillary Vistas
============================================================
⏳ Mapillary Vistas requires registration...
  [Setup instructions provided]

============================================================
✅ Download Summary
============================================================
⏱️  Total time: 1247.3 seconds (20.8 minutes)

Dataset Results:
  ✅ COCO: 20 images (18.5MB)
  ✅ OPENIMAGES: 22 images (42.3MB)
  ⚠️  MAPILLARY: Requires manual download

📊 Total images: 42 (from COCO + OpenImages)
📁 Output: validation_data

✅ Download complete!
```

### Option 2: Skip One Dataset

```bash
# Download only COCO and OpenImages (faster)
python scripts/download_datasets.py --skip-mapillary
# Expected time: 12-15 minutes

# Download only COCO (fastest)
python scripts/download_datasets.py --skip-openimages --skip-mapillary
# Expected time: 7-10 minutes
```

---

## 📊 Output Structure

After download completes, you'll have:

```
validation_data/
├── coco/
│   ├── images/                    # 20 COCO images (15MB)
│   │   ├── 000000000139.jpg
│   │   ├── 000000000285.jpg
│   │   └── ... (18 more)
│   ├── annotations/
│   │   └── annotations_trainval2017.json
│   └── annotations_unified.json   # Our standardized format
│
├── openimages/
│   ├── images/                    # 20+ OpenImages images (20MB)
│   │   ├── train_000000/
│   │   │   ├── *.jpg
│   │   │   └── *.jpg
│   │   └── ...
│   ├── annotations/
│   └── annotations_unified.json   # Our standardized format
│
└── mapillary/
    ├── images/                    # 15 Mapillary images (40MB)
    │   ├── training/
    │   │   ├── images/
    │   │   └── panoptic/
    │   └── validation/
    ├── annotations/
    └── SETUP.md                   # If requires manual download
```

**Total size: ~75MB (will be larger with all images)**

---

## 🔧 What Happens Behind the Scenes

### COCO Download
1. **Annotations** (17MB ZIP)
   - URL: `http://images.cocodataset.org/annotations/annotations_trainval2017.zip`
   - Contains: ~300K image metadata + segmentation masks
   
2. **Images** (~1-2MB each)
   - Selects images with "person", "backpack", "sports ball"
   - Downloads in parallel (4 workers)
   - Example URL: `http://images.cocodataset.org/train2017/000000000139.jpg`

3. **Unified Annotations**
   - Converts COCO JSON → our standard format
   - Fields: image_id, category_name, segmentation, bbox, area

### OpenImages Download
1. **Setup**
   - Installs `openimages` Python package
   - Creates directories

2. **Download**
   - Uses OpenImages CLI: `oi_download_dataset`
   - Filters classes: Person, Vehicle, Fire extinguisher
   - Downloads 20 images per class
   - Total: ~20-22 images

3. **Annotations**
   - OpenImages uses XML annotations
   - Converts to standard JSON format

### Mapillary Vistas
1. **Registration Required**
   - Manual step: Create account at mapillary.com
   - Request access to Vistas dataset
   - Download ZIP (~7GB for full dataset)

2. **Setup Instructions**
   - Script detects missing files
   - Provides step-by-step instructions
   - Can proceed with COCO + OpenImages while waiting for Mapillary access

---

## ✅ Validation Checklist

After download completes, verify:

```bash
# Check directory structure
ls -la validation_data/*/images/ | head -5

# Count images
echo "COCO images: $(ls validation_data/coco/images/*.jpg 2>/dev/null | wc -l)"
echo "OpenImages images: $(find validation_data/openimages/images -name '*.jpg' 2>/dev/null | wc -l)"
echo "Mapillary images: $(find validation_data/mapillary/images -name '*.jpg' 2>/dev/null | wc -l)"

# Verify annotations
python3 -c "
import json
for ds in ['coco', 'openimages']:
    try:
        with open(f'validation_data/{ds}/annotations_unified.json') as f:
            data = json.load(f)
            print(f'{ds}: {len(data[\"annotations\"])} annotations')
    except:
        print(f'{ds}: annotations not found')
"

# Check total size
du -sh validation_data/
```

Expected output:
```
COCO images: 20
OpenImages images: 22
Mapillary images: 0 (requires manual setup)
coco: 33 annotations
openimages: 48 annotations
Total: 95MB
```

---

## 🐛 Troubleshooting

### Problem: "Connection timeout downloading COCO"
**Solution:** The COCO annotations server can be slow
```bash
# Retry with explicit timeout
python scripts/download_datasets.py --skip-openimages --skip-mapillary
```

### Problem: "openimages CLI tool not found"
**Solution:** Install manually
```bash
pip install openimages
# Then re-run the script
```

### Problem: "Mapillary requires registration"
**Solution:** This is expected and normal
1. Visit: https://www.mapillary.com/dataset/vistas/
2. Create account and request access
3. Download ZIP file
4. Extract to `validation_data/mapillary/images/`
5. Re-run script (it will detect and process files)

### Problem: "Out of disk space"
**Solution:** Download one dataset at a time
```bash
# COCO only (smallest)
python scripts/download_datasets.py --skip-openimages --skip-mapillary
# Then delete if needed, download next
```

---

## 📈 Performance Notes

| Dataset | Download Speed | Image Count | Size | Quality |
|---------|---|---|---|---|
| COCO | ~3-5 MB/s | 20 | 15MB | High |
| OpenImages | ~4-6 MB/s | 22 | 20MB | High |
| Mapillary | Manual | 15 | 40MB | Very High |
| **Total** | **~4 MB/s** | **55** | **75MB** | **High** |

**Factors affecting speed:**
- Your internet connection
- CDN latency to US-based servers
- Parallel download workers (default: 4)
- Local disk I/O speed

---

## 🎯 Next Steps After Download

1. **Validation** (5 min)
   - Run [validation script] to ensure all images load
   - Check annotation format

2. **Evaluation** (2 hours)
   - Run CLIP+SAM pipeline on test images
   - Compute baseline metrics (mAP)

3. **Optimization** (1-2 hours)
   - Test different prompts per class
   - Fine-tune confidence thresholds
   - Document best settings

---

## 📚 Reference

### COCO Dataset
- Docs: https://cocodataset.org/
- Paper: "Microsoft COCO: Common Objects in Context" (2014)
- Classes: 80 categories
- Instances: 2.5M across 330K images

### OpenImages
- Docs: https://github.com/openimages/dataset
- Scale: 9M images, 600+ classes
- Format: XML annotations (we convert to JSON)

### Mapillary Vistas
- Docs: https://www.mapillary.com/dataset/vistas/
- Scale: 25K high-quality street images
- Features: Panoptic segmentation annotations

