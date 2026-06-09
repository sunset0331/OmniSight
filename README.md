# OmniSight

Zero-shot, open-vocabulary instance segmentation pipeline combining CLIP and SAM3. Built for dynamic anomaly and PPE detection with a FastAPI backend.

## Features
- **Open-Vocabulary**: Detect any object via natural language query (no training required).
- **Pixel-Perfect Masks**: Uses Meta's SAM3 Tracker Model (PVS) to generate tight segmentation masks.
- **FastAPI Backend**: Fully production-ready REST API.
- **Apple Silicon Optimized**: Batched prompt inference natively on `mps`.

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
