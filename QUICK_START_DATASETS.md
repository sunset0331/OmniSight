# 📥 Quick Start: Download Validation Datasets

## 🎯 In 3 Commands

```bash
# 1. Check environment (1 min)
python scripts/check_environment.py

# 2. Setup directories and tools (1-2 min)
bash scripts/setup_datasets.sh

# 3. Download all 3 datasets (20-30 min)
python scripts/download_datasets.py
```

---

## ⏱️ Time Estimates

| Phase | Time | What Happens |
|-------|------|--------------|
| **Check Environment** | ~1 min | Verifies Python, disk space, network |
| **Setup** | 1-2 min | Creates directories, installs tools |
| **Download COCO** | 5-7 min | 20 images + annotations (18MB) |
| **Download OpenImages** | 6-8 min | 20+ images + annotations (22MB) |
| **Download Mapillary** | 4-5 min | Setup or copy existing images |
| **Validation** | 2-3 min | Verify all downloads |
| **TOTAL** | **20-30 min** | Ready to use! |

---

## 📊 What You'll Get

- **55 images total** from 3 diverse sources
- **~140MB** total size
- **Unified annotation format** (standardized JSON)
- **Ready for CLIP+SAM evaluation**

```
validation_data/
├── coco/          # 20 everyday objects
├── openimages/    # 20+ safety equipment + general
└── mapillary/     # 15 street/infrastructure scenes
```

---

## 🚀 Run It Now

```bash
cd /Users/utkarshgaur/python3/clip+sam

# All-in-one (check + setup + download)
python scripts/check_environment.py && \
bash scripts/setup_datasets.sh && \
python scripts/download_datasets.py
```

---

## ⚠️ Optional: Download Specific Datasets

```bash
# Only COCO (7-10 min, fastest)
python scripts/download_datasets.py --skip-openimages --skip-mapillary

# Only COCO + OpenImages (12-15 min)
python scripts/download_datasets.py --skip-mapillary

# Full setup with Mapillary (20-30 min)
python scripts/download_datasets.py
```

---

## 📋 For More Details

See [DATASET_DOWNLOAD.md](DATASET_DOWNLOAD.md) for:
- Detailed time breakdown per dataset
- Troubleshooting
- Output structure
- Validation steps
- Performance notes

---

## ✅ After Download

Once complete, you'll have:
1. ✅ 55 validation images across 3 datasets
2. ✅ Standardized annotation format (JSON)
3. ✅ Ready to run [CLIP+SAM pipeline evaluation]
4. ✅ Baseline metrics on diverse data

Next: [Build the pipeline and run evaluations]
