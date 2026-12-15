# HazardInpaint: Diffusion Inpainting vs. Copy-Paste for Rare Road-Hazard Detection

**Course:** Deep Models for Generative AI (67030), HIT, Semester A 2026/27
**Team:** Daniel Sinai, Shahar Laria
**Status:** interim (midterm) milestone

## Problem
Oil spills, potholes and debris on the road cause accidents, and they are usually reported only after someone was already affected. A camera-based detector could warn earlier, but real labeled images of rare hazards are scarce, and many harmless things look like hazards (shadows, puddles, manholes, asphalt patches).

**Input:** a road image (dashcam view). **Output:** bounding boxes for `oil_spill` and `pothole`.

**Research question:** when real examples of a rare hazard are scarce, does adding diffusion-inpainted examples improve detection more than adding the same number of Copy-Paste examples?

## Datasets
| Dataset | Source | Used classes | Images used (train / valid / test) | Notes |
|---|---|---|---|---|
| Oil Slick on Roads | Roboflow `mahathi-t6www/oil_slick_on_roads`, v11 (CC BY 4.0) | Oil-Slick-Roads -> `oil_spill` | 318 / 10 / 15 | 343 images built from ~133 originals; train images are 3x augmented (flips, 90° rotations, grayscale) |
| RDD2020 | Roboflow `new-workspace-cwddl/rdd-2020`, v1 (public domain); original: Arya et al., Data in Brief 2021 | D40 -> `pothole` (D00/D10/D20 cracks dropped) | 1,260 / 270 / 270 | no valid/test split in this version, so a seeded 70/15/15 split is created; capped at 1,500 hazard images + 20% hazard-free images |

Images are not stored in this repository. The notebook downloads them with a free Roboflow API key (see `.env.example`).

### EDA highlights
- Train boxes: 735 `oil_spill` vs 1,892 `pothole`; test boxes: **19** `oil_spill` vs 432 `pothole`.
- **Domain gap:** oil-spill boxes are large (close-up photos), while 64% of pothole boxes cover less than 1% of the image (dashcam view). Real oil spills seen from a driving perspective are missing from the data.
- Leakage check (exact MD5 + 16x16 difference hash): 0 test images duplicated in train/valid.

![Boxes per class](visuals/eda_class_counts.png)
![Box size and density](visuals/eda_box_size_and_density.png)

## Method
| Exp | Training data | Detector |
|---|---|---|
| 0 | none (zero-shot, prompt "oil spill. pothole.") | Grounding DINO tiny |
| 1 | real images only | YOLOv8n |
| 2 | real + N Copy-Paste oil spills | YOLOv8n, same config |
| 3 | real + N diffusion-inpainted oil spills | YOLOv8n, same config |

**Synthetic data generation.** A target box is chosen on empty asphalt in a real RDD2020 road image. Copy-Paste fills the box with a real oil-spill crop; diffusion inpainting (`stable-diffusion-v1-5/stable-diffusion-inpainting`) paints a spill inside the same box on a zoomed crop. The box is the label. Prompts vary spill type (glossy, rainbow sheen, fresh puddle, dried stain) and conditions (hard shadows, wet road with puddles, overcast, low sun), targeting the look-alike cases. Each prompt, seed and model is logged to `generation_log.csv`.

**Training config (all YOLO runs):** YOLOv8n from COCO weights, 40 epochs, imgsz 640, batch 16, AdamW (auto), seed 0, patience 15, T4 GPU.

**Evaluation:** one function for all models on the same test split: mAP@50 (torchmetrics), recall per class, missed hazards and false alarms at confidence 0.25 with IoU >= 0.5 matching.

## Interim results (test split)
| Model | Class | AP50 | Recall | Missed | False alarms | GT boxes |
|---|---|---|---|---|---|---|
| Exp0 Grounding DINO (zero-shot) | oil_spill | 0.041 | 0.421 | 11 | 458 | 19 |
| Exp0 Grounding DINO (zero-shot) | pothole | 0.008 | 0.058 | 407 | 355 | 432 |
| Exp1 YOLOv8n, real only | oil_spill | 0.319 | 0.421 | 11 | 7 | 19 |
| Exp1 YOLOv8n, real only | pothole | 0.455 | 0.359 | 277 | 88 | 432 |

Overall mAP@50: Exp0 0.024, Exp1 0.387. Full table: [`results/interim_metrics.csv`](results/interim_metrics.csv).

- Training on real data removes most false alarms (oil: 458 -> 7) but does not raise oil-spill recall (8 of 19 in both).
- With only 19 oil-spill test boxes, one detection changes recall by about 5 points; the oil test set must grow.

![Recall per class](visuals/results_recall_per_class.png)

### GenAI pilot (first version)
![GenAI vs Copy-Paste, first version](visuals/genai_vs_copypaste_v1.png)

The first inpainting version (full image resized to 512x512) produced almost no visible spill inside the box: the target region was too small in the diffusion input. The notebook now inpaints a zoomed square crop around the box (40 steps, guidance 10). Copy-Paste crops from the close-up oil dataset show the expected problems: hard edges and mismatched perspective.

## Limitations (interim)
- Very small oil-spill test set (19 boxes, 15 images).
- Oil spills and potholes come from different camera domains (close-up vs dashcam), so a detector can partly separate them by image style.
- Exp 2 and Exp 3 are not run yet.

## Completion plan
| Task | Risk | Fallback |
|---|---|---|
| Fix and filter inpainting outputs; measure FID on accepted samples | low realism | manual filtering, stronger prompts, SDXL inpainting |
| Run Exp 2 vs Exp 3 with equal N (e.g. 100, 300) and repeated seeds | small differences within noise | report confidence intervals, more seeds |
| Build a larger oil-spill test set in dashcam view (other sources from the lecturer's list, manual labeling) | labeling time | smaller but domain-matched set |
| Add hazard-free road images and report image-level safe/dangerous F1 | | |

## Reproduce
1. Open `notebooks/road_hazards_interim.ipynb` in Google Colab with a T4 GPU.
2. Run all cells from the top; enter your Roboflow API key when asked.
3. Figures and CSVs are written to `/content/project/figures`.

Python 3.11+; packages in `requirements.txt`.

## Repository structure
```
notebooks/   interim notebook (data, EDA, baselines, error analysis, GenAI pilot)
results/     metric tables
visuals/     figures used in the README and slides
slides/      proposal deck (PPTX + PDF); midterm deck to be added
```

## Related work (selected)
- Ghiasi et al., *Simple Copy-Paste Is a Strong Data Augmentation Method for Instance Segmentation*, CVPR 2021.
- Zhao et al., *X-Paste: Revisiting Scalable Copy-Paste for Instance Segmentation using CLIP and StableDiffusion*, ICML 2023.
- Cano-Ortiz et al., *Improving detection of asphalt distresses with deep learning-based diffusion model for intelligent road maintenance*, Developments in the Built Environment, 2024.
- *RoadFusion: Latent Diffusion Model for Pavement Defect Detection*, arXiv 2507.15346, 2025.
- Arya et al., *RDD2020: An annotated image dataset for automatic road damage detection using deep learning*, Data in Brief, 2021.

## Team contributions
To be completed by the team.
