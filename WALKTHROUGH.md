# CLIP + SAM for Open-Vocabulary Instance Segmentation

## Overview

This system combines **CLIP** (Contrastive Language-Image Pre-training) and **SAM** (Segment Anything Model 3) to enable **open-vocabulary instance segmentation** — automatically identifying and segmenting objects in images based on text descriptions, without requiring class-specific training data.

---

## How It Works: The Pipeline

### Stage 1: Image Understanding with CLIP
```
Text Prompt: "hard hat"
         ↓
    [CLIP Encoder]
         ↓
    Text Embedding
    
Image: [JPG/PNG]
    ↓
[CLIP Vision Encoder]
    ↓
Visual Features + Spatial Attention Map
```

**CLIP's Role:**
- Encodes your text prompt ("hard hat", "fire extinguisher") into a semantic embedding
- Encodes the image into visual features
- Computes attention/saliency map: areas in the image most relevant to the text query
- Provides: **region proposals** (candidate object locations)

---

### Stage 2: Precise Segmentation with SAM3
```
Image + Region Proposals
    ↓
[SAM3 Encoder] (processes image once)
    ↓
[SAM3 Decoder] (multiple times for each proposal)
    ↓
High-Quality Masks
```

**SAM3's Role:**
- Takes the image and CLIP's region proposals as prompts
- Generates precise, high-quality segmentation masks
- Can output multiple mask options (ranked by confidence)
- No training needed — works on arbitrary object classes

---

## Key Components of Our System

### 1. **CLIPModel** (`models/clip_model.py`)
```python
# Loads CLIP model (ViT-B/32 or ViT-L/14)
# Provides:
# - encode_text() → semantic embeddings
# - encode_image() → visual features
# - compute_saliency() → attention map showing relevant regions
```

**Use Case:** "Where in this image is the hard hat?"
- Returns heatmap showing high-confidence regions

---

### 2. **SAM3Model** (`models/sam3_model.py`)
```python
# Loads SAM3 checkpoint
# Provides:
# - encode_image() → efficient image encoding (done once)
# - predict_masks() → generates masks from prompts
# - get_mask_quality() → confidence scores
```

**Use Case:** "Generate a mask for this region"
- Takes coordinates/points/boxes as input
- Returns clean, precise segmentation masks

---

### 3. **CLIPSAMPipeline** (`pipelines/clip_sam.py`)
```python
# Orchestrates the full workflow:
# 1. Load image
# 2. CLIP: text → embedding
# 3. CLIP: image → visual features + saliency
# 4. Extract bounding boxes from saliency
# 5. SAM3: refine masks for each box
# 6. Return: instances with masks + confidence scores
```

---

## Data Flow: End-to-End Example

### Input
```
Image: street_scene.jpg
Prompt: "hard hat"
```

### Processing

**Step 1: CLIP Text Encoding**
```
"hard hat" 
  → CLIP Text Encoder 
  → [512-dim embedding] = semantic representation
```

**Step 2: CLIP Image Encoding**
```
street_scene.jpg 
  → CLIP Vision Encoder 
  → [HxWx768] spatial features
  → Compute similarity with "hard hat" embedding
  → [HxW] attention heatmap (0-1)
```

**Step 3: Extract Proposals**
```
Attention heatmap
  → Connected component analysis / Non-max suppression
  → Extract bounding boxes where confidence > threshold
  → Example output: 
     Box1: (100, 50, 150, 120) confidence=0.85
     Box2: (300, 200, 380, 280) confidence=0.72
```

**Step 4: SAM3 Refine**
```
For each box:
  Image + Box coordinates
    → SAM3 Encoder (once per image)
    → SAM3 Decoder (once per box)
    → High-quality mask [HxW binary]
    
Result: 2 instances with precise masks
```

### Output
```
{
  "detections": [
    {
      "mask": [[1,1,0,...],[1,1,1,...], ...],  # Binary mask
      "bbox": [100, 50, 150, 120],
      "confidence": 0.85,
      "area": 4200  # pixels
    },
    {
      "mask": [[0,0,1,...],[0,1,1,...], ...],
      "bbox": [300, 200, 380, 280],
      "confidence": 0.72,
      "area": 3850
    }
  ]
}
```

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    User Interface                            │
│         (Image + Text Prompt → Click "Segment")             │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────────┐
│              CLIPSAMPipeline (Orchestrator)                 │
├─────────────────────────────────────────────────────────────┤
│  - Validates inputs                                          │
│  - Chains CLIP → SAM3                                       │
│  - Post-processes masks                                      │
│  - Returns instance list                                     │
└─┬─────────────────────────────────────────────────────────┬─┘
  │                                                          │
┌─┴─────────────────────┐                    ┌──────────────┴┐
│   CLIP Component       │                    │  SAM3 Component
├───────────────────────┤                    ├───────────────┤
│ Models:              │                    │ Models:       │
│ - text encoder       │                    │ - image enc   │
│ - vision encoder     │                    │ - mask dec    │
│ - saliency computer  │                    │ - prompt enc  │
│                      │                    │               │
│ Outputs:            │                    │ Outputs:      │
│ - embeddings        │                    │ - masks       │
│ - attention maps    │                    │ - confidence  │
│ - proposals         │                    │               │
└──────────────────────┘                    └───────────────┘
         │                                          │
         └─────────────────┬──────────────────────┘
                           │
            ┌──────────────┴──────────────┐
            │                             │
    ┌───────▼────────┐         ┌─────────▼──────┐
    │  Input Image   │         │  Text Queries  │
    │  (JPG/PNG)     │         │  ("hard hat")  │
    └────────────────┘         └────────────────┘
```

---

## Key Design Decisions

### 1. **Why CLIP for Detection?**
- **Semantic Understanding:** CLIP understands natural language descriptions
- **Open-Vocabulary:** Works with any text prompt, no pre-training on specific classes
- **Saliency Maps:** Provides spatial attention (not just classification)
- **Fast:** Inference is real-time on modern GPUs

### 2. **Why SAM3 for Segmentation?**
- **Foundation Model:** SAM3 is trained on massive diverse datasets
- **Precise Masks:** High-quality boundaries without fine-tuning
- **Flexible Prompts:** Works with boxes, points, masks, or text
- **No Training:** Generalize to any object category

### 3. **Why Combine Them?**
- **CLIP:** "Find what I'm looking for" (WHERE)
- **SAM3:** "Draw a perfect mask around it" (WHAT)
- **Together:** Open-vocabulary instance segmentation with precise boundaries

---

## Use Cases (Extends Sentinel Vision)

### 1. **Infrastructure Inspection**
```
Image: Construction site aerial photo
Prompts: ["hard hat", "fire extinguisher", "equipment"]
Output: Instance masks for each equipment type → Safety audit
```

### 2. **Industrial Safety**
```
Image: Factory floor
Prompts: ["PPE violation", "hazard zone", "machinery"]
Output: Instance segmentation → Alert system
```

### 3. **Environmental Monitoring**
```
Image: Forest fire satellite image
Prompts: ["active fire", "smoke", "burned area"]
Output: Instance masks → Fire spread tracking
```

### 4. **Urban Planning**
```
Image: City street
Prompts: ["pothole", "graffiti", "debris", "vehicle"]
Output: Instance segmentation → Maintenance prioritization
```

---

## Project Structure

```
clip+sam/
├── src/
│   └── clip_sam/
│       ├── __init__.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── clip_model.py          # CLIP wrapper
│       │   ├── sam3_model.py          # SAM3 wrapper
│       │   └── config.py              # Model configurations
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── image_utils.py         # Image loading, preprocessing
│       │   ├── mask_utils.py          # Mask processing, visualization
│       │   ├── prompt_utils.py        # Prompt engineering
│       │   └── visualization.py       # Overlay masks on images
│       └── pipelines/
│           ├── __init__.py
│           ├── clip_sam.py            # Main pipeline
│           └── batch_processor.py     # Batch inference
├── notebooks/
│   └── tutorial.ipynb                 # Interactive walkthrough
├── examples/
│   ├── basic_segmentation.py          # Simple example
│   ├── batch_inference.py             # Process multiple images
│   └── demo.py                        # Interactive demo
├── tests/
│   ├── test_clip_model.py
│   ├── test_sam3_model.py
│   └── test_pipeline.py
├── requirements.txt
├── setup.py
└── WALKTHROUGH.md (this file)
```

---

## Quick Start Workflow

### 1. **Install & Setup**
```bash
pip install -r requirements.txt
# Downloads CLIP and SAM3 models (~2GB)
```

### 2. **Basic Usage**
```python
from clip_sam import CLIPSAMPipeline

pipeline = CLIPSAMPipeline(device='cuda')

image = pipeline.load_image('photo.jpg')
results = pipeline.segment(image, prompts=['hard hat', 'fire extinguisher'])

# results = [
#   {'mask': array, 'confidence': 0.85, 'class': 'hard hat'},
#   {'mask': array, 'confidence': 0.72, 'class': 'fire extinguisher'}
# ]

pipeline.visualize_results(image, results, save_path='output.jpg')
```

### 3. **Batch Processing**
```python
processor = BatchProcessor(pipeline)
results = processor.process_folder('images/', prompts=['hard hat'])
processor.export_json(results, 'detections.json')
```

### 4. **Advanced: Fine-tuning Confidence Thresholds**
```python
results = pipeline.segment(
    image,
    prompts=['hard hat'],
    clip_threshold=0.6,      # CLIP confidence minimum
    nms_threshold=0.5,       # Overlap threshold
    min_mask_area=100        # Minimum mask pixels
)
```

---

## Performance Characteristics

| Metric | Value |
|--------|-------|
| **CLIP Encoding** | ~50ms (image) + ~5ms (text) |
| **SAM3 Encoding** | ~100ms per image |
| **SAM3 Mask Gen** | ~50ms per mask |
| **Total (1 prompt)** | ~200-300ms |
| **Total (5 prompts)** | ~450-600ms |
| **Memory** | ~4GB VRAM (ViT-B/32) |
| **GPU Requirement** | RTX 3060+ recommended |

---

## Advanced Features (In Implementation)

### 1. **Multi-Scale Processing**
- Process image at multiple scales → better small/large object detection

### 2. **Prompt Engineering**
- "a hard hat on a construction worker"
- "yellow safety helmet"
- Automatic query expansion

### 3. **Confidence Filtering**
- CLIP confidence (semantic match)
- SAM3 confidence (mask quality)
- Combined ranking

### 4. **Refinement Loop**
- User clicks on missed objects → local refinement
- Iterative mask adjustment

### 5. **Performance Optimization**
- Batch processing
- Model quantization (INT8)
- ONNX export for production

---

## Next Steps

1. **Create Core Models** → CLIP and SAM3 wrappers
2. **Build Pipeline** → Chain them together
3. **Add Utilities** → Visualization, mask processing
4. **Examples** → Basic and batch processing
5. **Testing** → Unit and integration tests
6. **Documentation** → API docs and tutorials

---

## Questions to Keep in Mind During Implementation

- ✅ How to extract clean bounding boxes from CLIP's attention map?
- ✅ How to efficiently batch SAM3 prompts?
- ✅ How to handle overlapping masks?
- ✅ How to optimize for real-time inference?
- ✅ How to integrate with Sentinel Vision monitoring?

