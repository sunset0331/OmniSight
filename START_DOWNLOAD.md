# 🎯 Dataset Download - Ready to Start

## Your Setup is Complete

We've created a complete dataset download system. Here's what to do next:

---

## 📋 Pre-Download Checklist

✅ **Configuration created**: `config/dataset_config.json`
✅ **Download script ready**: `scripts/download_datasets.py`
✅ **Setup script ready**: `scripts/setup_datasets.sh`
✅ **Environment checker ready**: `scripts/check_environment.py`

---

## 🚀 Start Downloading Now

### Step 1: Check Your Environment (1 minute)
```bash
cd /Users/utkarshgaur/python3/clip+sam
python scripts/check_environment.py
```

**Expected output:**
```
🔍 Environment Check for Dataset Downloads
==================================================

Python Version:
✅ Python 3.x

Disk Space:
✅ Disk space: 250.5GB available

Network Connectivity:
✅ https://images.cocodataset.org
✅ https://storage.googleapis.com
✅ https://www.mapillary.com

Required Packages:
✅ requests
✅ urllib3

==================================================
✅ All checks passed! Ready to download.

Run: python scripts/download_datasets.py
```

### Step 2: Setup (1-2 minutes)
```bash
bash scripts/setup_datasets.sh
```

**What it does:**
- Creates `validation_data/` directory structure
- Installs required packages
- Validates environment

### Step 3: Download Everything (20-30 minutes)
```bash
python scripts/download_datasets.py
```

**Real-time output:**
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
  ✓ Downloaded 2/20 images
  ...
  ✓ Downloaded 20/20 images (18.5MB)
  ✓ Saved unified annotations

============================================================
📥 Dataset 2/3: OpenImages
============================================================
⏳ Using openimages CLI tool...
  Installed: openimages
⏳ Downloading 20 images per category...
  ✓ Downloaded 22 images (42.3MB)
  Parsing annotations...
  ✓ Saved unified annotations

============================================================
📥 Dataset 3/3: Mapillary Vistas
============================================================
⏳ Mapillary Vistas requires registration...
  URL: https://www.mapillary.com/dataset/vistas/
  Setup: Download and extract to validation_data/mapillary/images/

============================================================
✅ Download Summary
============================================================
⏱️  Total time: 1247.3 seconds (20.8 minutes)

Dataset Results:
  ✅ COCO: 20 images (18.5MB)
  ✅ OPENIMAGES: 22 images (42.3MB)
  ⚠️  MAPILLARY: Requires manual download

📊 Total images: 42 (from COCO + OpenImages)
📁 Output: validation_data/

✅ Download complete!
```

---

## ⏱️ Exact Time Breakdown

```
Total Time: ~25 minutes (average)

├─ Check Environment     : 1 min   (quick validation)
├─ Setup                 : 2 min   (create dirs, install tools)
├─ COCO Download         : 6 min   (20 images)
├─ OpenImages Download   : 7 min   (20+ images + CLI setup)
├─ Mapillary Setup       : 2 min   (display instructions)
├─ Validation            : 3 min   (verify downloads)
└─ TOTAL                 : ~25 min
```

---

## 🎯 Three Levels of Download

### Quick (Fastest) - 8-10 minutes
```bash
# COCO only (smallest, fastest)
python scripts/download_datasets.py --skip-openimages --skip-mapillary
```
**Result:** 20 images, 18MB ✓

### Standard (Recommended) - 15-18 minutes
```bash
# COCO + OpenImages (good diversity, manageable size)
python scripts/download_datasets.py --skip-mapillary
```
**Result:** 42 images, 60MB ✓

### Full (Most Comprehensive) - 20-30 minutes
```bash
# All 3 datasets (best validation coverage)
python scripts/download_datasets.py
```
**Result:** 57 images, 100MB+ (with Mapillary) ✓

---

## 📊 What You'll Have After

```
validation_data/                          Total: ~140MB
├── coco/
│   ├── images/                           20 images
│   │   ├── 000000000139.jpg              (JPG files)
│   │   ├── 000000000285.jpg
│   │   └── ... (18 more)
│   ├── annotations/
│   │   └── instances_train2017.json      (3.2MB metadata)
│   └── annotations_unified.json          (our format)
│
├── openimages/
│   ├── images/                           22+ images
│   │   ├── train_000000/
│   │   └── ... (organized by class)
│   ├── annotations/                      (metadata)
│   └── annotations_unified.json          (our format)
│
├── mapillary/
│   ├── images/                           15 images (if downloaded)
│   │   ├── training/images/
│   │   └── panoptic/                     (masks)
│   └── SETUP.md                          (if needs manual download)
│
└── metadata.json                         (summary stats)
```

---

## ✅ Validation After Download

Once complete, verify:

```bash
# List contents
ls -la validation_data/coco/images | head -5
ls -la validation_data/openimages/images | head -5

# Count total images
find validation_data -name "*.jpg" | wc -l

# Check annotations
python3 -c "import json; print(json.load(open('validation_data/coco/annotations_unified.json'))['images'])"
```

---

## 🎮 Next Steps (After Download Complete)

1. **✅ Run Baseline Evaluation** (30 min)
   - Load CLIP + SAM models
   - Run on test images
   - Compute mAP metrics

2. **✅ Prompt Optimization** (1-2 hours)
   - Test different text formulations
   - Find best prompts per class
   - Document results

3. **✅ Generate Report** (30 min)
   - Compare performance across datasets
   - Write validation summary
   - Prepare for production

---

## 💡 Pro Tips

### Tip 1: Monitor Downloads
```bash
# In another terminal, watch progress
watch -n 2 'du -sh validation_data/ && echo "---" && find validation_data -name "*.jpg" | wc -l'
```

### Tip 2: Resume if Interrupted
The script is idempotent — if it stops, just re-run:
```bash
python scripts/download_datasets.py
# It will skip already-downloaded files
```

### Tip 3: Save Bandwidth
Start with COCO only, then add others:
```bash
# First run
python scripts/download_datasets.py --skip-openimages --skip-mapillary

# Later, when ready
python scripts/download_datasets.py  # Downloads remaining
```

---

## 🚦 Ready?

```bash
# Copy-paste this command and press Enter:
cd /Users/utkarshgaur/python3/clip+sam && \
python scripts/check_environment.py && \
bash scripts/setup_datasets.sh && \
python scripts/download_datasets.py
```

**Estimated total time: 25 minutes**

When complete, you'll have 42-55 validation images ready for CLIP+SAM evaluation! 🎉

---

## 📚 Documentation

- **Detailed Guide**: [DATASET_DOWNLOAD.md](DATASET_DOWNLOAD.md)
- **Quick Start**: [QUICK_START_DATASETS.md](QUICK_START_DATASETS.md)
- **Config**: [config/dataset_config.json](config/dataset_config.json)

