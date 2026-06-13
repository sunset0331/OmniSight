# OmniSight

Zero-shot, open-vocabulary instance segmentation pipeline combining CLIP and SAM3. Built for dynamic anomaly and PPE detection with a FastAPI backend.

## Features
- **Open-Vocabulary**: Detect any object via natural language query (no training required).
- **Pixel-Perfect Masks**: Uses Meta's SAM3 Tracker Model (PVS) to generate tight segmentation masks.
- **FastAPI Backend**: Fully production-ready REST API.
- **Apple Silicon Optimized**: Batched prompt inference natively on `mps`.

## Benchmark Results (V2)
We benchmarked the zero-shot sliding-window pipeline against 1,250 images from the COCO `val2017` dataset. The pipeline operates entirely zero-shot, using the `ViT-L/14` backbone with multi-scale patches (32px to 320px).

| Category | AP50 (Mask) | Notes |
| :--- | :--- | :--- |
| **laptop** | **0.181** | 🏆 Best performer (rigid, rectangular, unoccluded) |
| **cell phone** | **0.088** | 🥈 2nd best |
| **cup** | **0.039** | |
| **chair** | **0.035** | |
| **car** | **0.024** | |
| **bottle** | **0.022** | |
| **cat** | **0.016** | |
| **dog** | **0.015** | |
| **book** | **0.007** | |
| **person** | **0.004** | 📉 Fails due to dense crowds & partial occlusion |
| --- | --- | --- |
| **OVERALL** | **0.045** | |

*Note on Architecture limits*: While the zero-shot sliding window works decently well for rigid, isolated objects (laptops, phones), it fundamentally struggles with non-rigid, occluded entities (humans) and extremely small background objects (books).

## Setup

1. Install the project in editable mode:
```bash
pip install -e .
```

2. Create a `.env` file in the root directory with your HuggingFace token:
```env
HF_TOKEN=hf_your_token_here
```

## Usage

### CLI Demo
Run the CLI demo to test object detection on a local image:
```bash
python examples/demo.py --image test_images/construction_workers.jpg --query "hard hat"
```

### FastAPI Server
Start the API server:
```bash
python -m clip_sam.api.main
```
Test the API from another terminal:
```bash
python examples/test_api.py --image test_images/construction_workers.jpg --query "safety vest"
```
