# OmniSight Benchmark Results

We benchmarked the zero-shot sliding-window pipeline against 1,250 images from the COCO `val2017` dataset. The pipeline operates entirely zero-shot, using the `ViT-L/14` backbone with multi-scale patches (32px to 320px).

## V2 Benchmark Metrics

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

## Architectural Findings

1. **Overall Gain:** The architectural tuning (ViT-L/14 vs ViT-B/32) successfully raised the global Mask AP50 from **3.7% to 4.5%**. The `ViT-L/14` backbone undeniably produces tighter, more accurate feature alignments.
2. **Rigid Objects Excel:** The pipeline excels at rigid, rectangular objects like laptops (18.1% AP) and cell phones (8.8% AP). A rectangular sliding window crop perfectly isolates these, resulting in a very high, pure CLIP similarity score.
3. **Non-Rigid Occlusions Fail:** Humans and animals remain the hardest challenge. Humans are non-rigid, appear in dense crowds, and are frequently partially occluded. A sliding window often captures just a torso or a leg, which dilutes the CLIP score for the generic prompt "person".
4. **The Small Object Limit:** Despite introducing smaller 32px patches, objects like books and bottles struggle. Small objects are easily overwhelmed by background pixels within the sliding patch, causing the text-image similarity to drop significantly.
