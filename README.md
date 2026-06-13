# OmniSight: Zero-Shot Open-Vocabulary Instance Segmentation

OmniSight is a zero-shot, open-vocabulary instance segmentation pipeline that uniquely combines the semantic understanding of **CLIP (Contrastive Language-Image Pretraining)** with the pixel-perfect localization of **Meta's SAM3 (Segment Anything Model)**. 

Built originally for dynamic anomaly and Personal Protective Equipment (PPE) detection, the pipeline is highly extensible and designed to detect any object purely via natural language queries—no fine-tuning or specialized training required.

## 🚀 Key Features
- **Open-Vocabulary Detection**: Specify what you want to find using plain English (e.g., "safety vest", "hard hat", "spilled liquid").
- **Zero-Shot Architecture**: Uses a multi-scale sliding window approach over the image to extract high-resolution CLIP embeddings without prior training on specific classes.
- **Pixel-Perfect Masks**: Feeds the highest-scoring CLIP bounding box proposals directly into Meta's SAM3 Tracker Model to generate incredibly tight, high-quality segmentation masks.
- **Hardware Optimized**: Built for Apple Silicon. Implements batched prompt inference running natively on the `mps` (Metal Performance Shaders) backend for maximum throughput.
- **Production-Ready Backend**: Ships with a fully functional FastAPI REST API for seamless integration into larger platforms or frontend dashboards.

## 🧠 How it Works
1. **Grid Extraction**: The image is broken down into overlapping patches of varying scales (from 32px to 320px).
2. **Semantic Scoring**: Each patch is fed into a `ViT-L/14` CLIP vision encoder. The resulting embeddings are scored against positive text prompts (the query) and negative text prompts (background noise) using cosine similarity.
3. **NMS Filtering**: Overlapping, high-scoring patches are filtered down using Non-Maximum Suppression (NMS) to generate the final bounding box proposals.
4. **Segmentation**: The filtered bounding boxes act as spatial prompts for SAM3, which extracts precise segmentation masks for each detected object.

## 📊 Benchmarks
This pipeline has been benchmarked extensively on 1,250 images from the **COCO val2017 dataset** to test its limits as a pure zero-shot sliding-window detector.

For detailed performance metrics, AP50 scores, and architectural findings, please see the [**BENCHMARK_RESULTS.md**](BENCHMARK_RESULTS.md) file.

## 🛠 Setup & Installation

1. Install the project in editable mode:
```bash
pip install -e .
```

2. Create a `.env` file in the root directory and add your HuggingFace token (needed for gated models like SAM):
```env
HF_TOKEN=hf_your_token_here
```

## 💻 Usage

### 1. CLI Demonstration
Run the pipeline directly from the command line to test object detection on a local image:
```bash
python examples/demo.py --image test_images/construction_workers.jpg --query "hard hat"
```

### 2. Run the API Server
Start the FastAPI REST server:
```bash
python -m clip_sam.api.main
```
Test the API from another terminal (ensure the server is running first):
```bash
python examples/test_api.py --image test_images/construction_workers.jpg --query "safety vest"
```
