# PRUHFuse

**Prototype Routing on a Unified Hypersphere for Infrared and Visible Image Fusion**

## Overview

PRUHFuse combines thermal targets from infrared images with textures and edges from visible images. It matches features by their direction on a unit hypersphere and preserves their magnitude in a separate content stream. Shared prototypes carry information across scales and control how much each modality contributes to the fused image.

This repository includes the fusion model, three ablation variants, and evaluation scripts for image fusion, semantic segmentation, and object detection.

## Table of Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Architecture](#architecture)
- [Results](#results)
- [Model Checkpoints](#model-checkpoints)
- [Usage](#usage)

## Requirements

The evaluation scripts use CUDA when available. Pass `--device cpu` to run on CPU. SegFormer uses BF16 on CUDA.

The CPU test environment used Python 3.11, PyTorch 2.2.1, torchvision 0.17.1, NumPy 1.26.4, OpenCV 4.10, and Pillow 11.3.

## Installation

```bash
git clone https://github.com/Yuride0404127/PRUHFuse.git
cd PRUHFuse
python -m pip install torch==2.2.1 torchvision==0.17.1 numpy==1.26.4 opencv-python==4.10.0.84 Pillow==11.3.0
```

## Architecture

![PRUHFuse multiscale encoder, hyperspherical embedding, and prototype routing](images/Architecture.png)

The encoder extracts infrared and visible features at three scales. The fusion network then processes them in three stages.

- **Unified Hypersphere Decoupled Embedding (UHDE)** normalizes the matching keys while retaining the magnitude of the content values.
- **Hierarchical Prototype Routing (HPR)** updates shared prototypes across scales and aggregates content from both modalities without building a dense pixel-to-pixel correspondence matrix.
- **Prototype-Modulated Feature Reconstruction (PMFR)** uses the prototypes and their aggregated content to gate information flowing in each direction. It combines this context with local features to reconstruct the fused luminance.

## Results

Higher scores are better. **Bold** marks the best scores and *italics* the second best, following the rankings in the paper. Table II highlights only the best scores.

### Table I. Image Fusion

#### MSRS

| Method | Venue | EN | SCD | Q<sup>AB/F</sup> | VIF | SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| U2Fusion [12] | TPAMI 2022 | 5.06 | 1.06 | 0.33 | 0.48 | 0.71 |
| SwinFusion [14] | JAS 2022 | 6.62 | 1.69 | 0.66 | 1.00 | **0.92** |
| DATFuse [15] | TCSVT 2023 | 6.47 | 1.40 | 0.62 | 0.89 | 0.79 |
| CDDFuse [13] | CVPR 2023 | *6.70* | 1.61 | 0.67 | *1.02* | 0.88 |
| EMMA [22] | CVPR 2024 | **6.72** | 1.62 | 0.62 | 0.95 | 0.89 |
| MaeFuse [23] | TIP 2025 | 6.57 | *1.71* | 0.49 | 0.74 | 0.81 |
| S4Fusion [16] | TIP 2025 | 6.52 | 1.53 | 0.66 | 0.99 | 0.85 |
| HSENet [18] | PR 2026 | 6.59 | 1.55 | **0.69** | 0.96 | 0.86 |
| HSFusion [19] | ESWA 2026 | 6.53 | 1.61 | 0.54 | 0.79 | 0.88 |
| **PRUHFuse** | — | **6.72** | **1.84** | *0.68* | **1.03** | *0.90* |

#### FMB

| Method | Venue | EN | SCD | Q<sup>AB/F</sup> | VIF | SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| U2Fusion [12] | TPAMI 2022 | 6.59 | 1.49 | 0.57 | 0.65 | 0.84 |
| SwinFusion [14] | JAS 2022 | 6.67 | 1.56 | 0.67 | 0.85 | *0.95* |
| DATFuse [15] | TCSVT 2023 | 6.32 | 1.23 | 0.54 | 0.69 | 0.88 |
| CDDFuse [13] | CVPR 2023 | 6.77 | 1.62 | 0.65 | 0.85 | 0.94 |
| EMMA [22] | CVPR 2024 | 6.77 | 1.50 | 0.63 | 0.81 | 0.94 |
| MaeFuse [23] | TIP 2025 | *6.94* | *1.68* | 0.45 | 0.59 | 0.83 |
| S4Fusion [16] | TIP 2025 | 6.57 | 1.06 | **0.69** | **0.92** | **0.96** |
| HSENet [18] | PR 2026 | 6.55 | 1.46 | 0.69 | 0.78 | 0.93 |
| HSFusion [19] | ESWA 2026 | 6.71 | 1.55 | 0.51 | 0.63 | 0.90 |
| **PRUHFuse** | — | **7.01** | **1.76** | *0.68* | *0.90* | 0.94 |

#### M3FD

| Method | Venue | EN | SCD | Q<sup>AB/F</sup> | VIF | SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| U2Fusion [12] | TPAMI 2022 | 6.66 | 1.56 | 0.53 | 0.63 | 0.82 |
| SwinFusion [14] | JAS 2022 | 6.79 | 1.56 | 0.60 | 0.78 | *0.92* |
| DATFuse [15] | TCSVT 2023 | 6.40 | 1.28 | 0.46 | 0.62 | 0.84 |
| CDDFuse [13] | CVPR 2023 | 6.89 | 1.64 | 0.59 | 0.77 | 0.91 |
| EMMA [22] | CVPR 2024 | 6.92 | 1.49 | 0.57 | 0.75 | *0.92* |
| MaeFuse [23] | TIP 2025 | *7.02* | *1.74* | 0.37 | 0.53 | 0.78 |
| S4Fusion [16] | TIP 2025 | 6.88 | 1.12 | *0.65* | **0.90** | **0.93** |
| HSENet [18] | PR 2026 | 6.66 | 1.50 | **0.66** | 0.75 | 0.90 |
| HSFusion [19] | ESWA 2026 | 6.85 | 1.50 | 0.46 | 0.58 | 0.87 |
| **PRUHFuse** | — | **7.12** | **1.78** | 0.64 | *0.86* | *0.92* |

### Table II. Ablation Study

The first five metrics measure fusion quality on MSRS. The two mAP columns report detection on M3FD. The last two columns report segmentation on FMB. Detection and segmentation scores are percentages.

| Method | EN | SCD | Q<sup>AB/F</sup> | VIF | SSIM | mAP@50 | mAP@50–95 | mAcc | mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w/o UHDE | 6.45 | 1.72 | 0.54 | 0.80 | 0.90 | 81.31 | 50.88 | 67.21 | 58.92 |
| w/o HPR | 6.62 | 1.82 | 0.63 | 0.91 | 0.89 | 81.32 | 51.79 | 69.04 | 60.91 |
| w/o PMFR | 6.48 | 1.77 | 0.54 | 0.81 | **0.91** | 81.00 | 52.19 | 68.35 | 59.82 |
| **PRUHFuse** | **6.72** | **1.84** | **0.68** | **1.03** | 0.90 | **84.98** | **54.77** | **69.25** | **61.38** |

### Table III. Semantic Segmentation

SegFormer results are reported as per-class IoU and mean IoU (%).

#### FMB

| Method | Background | Car | Motorcycle | Sign | Lamp | Pole | mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Visible | 18.47 | 81.48 | *45.32* | 71.66 | 29.68 | 45.18 | 59.35 |
| Infrared | 16.88 | 79.86 | 35.29 | 61.29 | 13.94 | 29.07 | 55.71 |
| U2Fusion [12] | 19.09 | 82.04 | 33.69 | 72.73 | 30.98 | *46.71* | 59.77 |
| SwinFusion [14] | 19.90 | 82.64 | 37.88 | 70.54 | 32.23 | 45.63 | 60.66 |
| DATFuse [15] | 19.20 | 81.59 | 35.74 | 71.03 | 27.10 | 44.52 | 57.74 |
| CDDFuse [13] | 19.68 | 83.18 | 38.43 | 71.74 | 31.38 | 45.45 | 61.08 |
| EMMA [22] | 19.11 | 82.80 | 39.80 | 71.76 | 32.84 | 45.38 | 60.81 |
| MaeFuse [23] | 19.03 | 82.22 | 36.64 | 63.99 | 21.48 | 44.55 | 59.09 |
| S4Fusion [16] | 19.67 | 82.14 | 42.25 | *73.54* | 32.55 | 45.29 | 60.00 |
| HSENet [18] | 19.98 | 83.15 | 39.38 | 72.91 | 33.08 | 45.94 | 61.13 |
| HSFusion [19] | *20.44* | *83.53* | 41.00 | 72.39 | **35.12** | 45.87 | **62.13** |
| **PRUHFuse** | **21.90** | **88.58** | **48.69** | **73.94** | *34.66* | **48.28** | *61.38* |

#### MSRS

| Method | Background | Car | Person | Car stop | Cone | Bump | mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Visible | 98.24 | 88.91 | 63.66 | **70.95** | 59.08 | 74.84 | 72.34 |
| Infrared | 98.15 | 87.68 | 72.10 | 61.65 | 55.67 | 69.36 | 68.98 |
| U2Fusion [12] | 98.39 | 89.20 | 73.25 | 68.87 | 52.51 | 74.18 | 74.14 |
| SwinFusion [14] | 98.44 | 89.63 | 73.27 | 68.67 | 61.62 | 76.16 | 74.57 |
| DATFuse [15] | 98.44 | 89.51 | 73.39 | 69.41 | 62.43 | 76.39 | 74.77 |
| CDDFuse [13] | 98.44 | 89.50 | 73.52 | 69.52 | *61.96* | *77.48* | 74.77 |
| EMMA [22] | 98.44 | 89.59 | 73.59 | 69.81 | 60.91 | 75.91 | 74.65 |
| MaeFuse [23] | 98.28 | 88.89 | 70.67 | 65.32 | 55.21 | 74.45 | 72.17 |
| S4Fusion [16] | 98.41 | 89.04 | *73.61* | 69.11 | 60.90 | 73.78 | 74.04 |
| HSENet [18] | *98.45* | 89.53 | 73.57 | 69.96 | 61.51 | 77.23 | *74.88* |
| HSFusion [19] | 98.43 | *89.69* | 73.24 | 68.36 | 60.51 | 76.64 | 74.00 |
| **PRUHFuse** | **98.52** | **90.51** | **74.34** | *70.71* | **62.76** | **77.84** | **75.28** |

### Table IV. Object Detection

YOLOv5s results on M3FD are reported as per-class AP and mean AP (%).

| Method | Bus | Car | Lamp | Motorcycle | People | Truck | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Visible | *92.55* | 90.92 | *81.21* | 70.97 | 67.44 | *86.51* | 81.60 | 51.01 |
| Infrared | 88.85 | 87.44 | 53.02 | 63.69 | **78.71** | 81.20 | 75.49 | 47.60 |
| U2Fusion [12] | 91.11 | 90.78 | 79.26 | *72.88* | 76.91 | 84.12 | 82.51 | *52.69* |
| SwinFusion [14] | 91.22 | 90.73 | 77.34 | 65.20 | 76.19 | 82.66 | 80.55 | 52.06 |
| DATFuse [15] | 89.55 | 89.38 | 75.09 | 65.29 | 76.84 | 82.66 | 79.80 | 50.47 |
| CDDFuse [13] | 91.80 | 90.45 | 79.02 | 69.33 | 76.23 | 82.75 | 81.60 | 52.08 |
| EMMA [22] | 90.89 | 90.74 | 78.91 | 67.43 | 75.71 | 84.28 | 81.33 | 51.89 |
| MaeFuse [23] | 91.06 | 89.12 | 73.72 | 65.87 | 73.93 | 81.29 | 79.16 | 50.47 |
| S4Fusion [16] | 91.93 | *91.13* | 80.12 | 72.37 | 74.61 | 86.12 | *82.71* | 52.57 |
| HSENet [18] | 90.91 | 91.08 | 79.65 | 71.22 | 76.35 | 86.36 | 82.60 | 52.52 |
| HSFusion [19] | 91.14 | 90.73 | 79.15 | 67.90 | 75.72 | 84.32 | 81.49 | 52.38 |
| **PRUHFuse** | **92.62** | **91.73** | **83.45** | **77.39** | *78.17* | **86.54** | **84.98** | **54.77** |

## Model Checkpoints

Download [PRUHFuse_checkpoints.zip from Baidu Netdisk](https://pan.baidu.com/s/1SiHRQn9ErKVEnUGloFct6A?pwd=8hdk) using the extraction code `8hdk`.

Place the archive in the repository root and extract it into `checkpoints/`.

```bash
python -m zipfile -e PRUHFuse_checkpoints.zip checkpoints
```

```text
checkpoints/
├── fusion.json
├── fusion/
├── segmentation.json
├── segmentation/
├── detection.json
└── detection/
```

Each JSON file lists the model names, weight paths, and SHA-256 checksums for its task. The scripts read these files even when displaying `--help`.

## Usage

### Data Preparation

Place registered infrared and visible images in `ir/` and `vis/` under each dataset. Each pair must have the same image dimensions and filename stem, such as `ir/001.png` and `vis/001.png`.

```text
data/test/
├── MSRS/
│   ├── ir/
│   └── vis/
├── FMB/
│   ├── ir/
│   └── vis/
└── M3FD/
    ├── ir/
    └── vis/
```

The examples use `--data-root ./data`. A full fusion evaluation expects 361 pairs for MSRS, 280 for FMB, and 300 for M3FD.

### Inference

Fuse the first MSRS pair and save the color and grayscale images.

```bash
python test.py --data-root ./data --datasets MSRS --limit 1 --save-images
```

### Fusion Evaluation

Evaluate PRUHFuse at the original image resolution and save the per-image scores and dataset averages.

```bash
python test.py --data-root ./data --datasets MSRS FMB M3FD --save-images --save-metrics
```

Results are written to `outputs/<timestamp>/<model>/`. The `images/` directory contains the color images, `images/gray/` contains the fused luminance, and `metrics/` contains the CSV files.

To compare PRUHFuse with `wo_uhde`, `wo_hpr`, and `wo_pmfr` on MSRS, run the four models together.

```bash
python test.py --model paper --data-root ./data --datasets MSRS --save-metrics
```

### Downstream Evaluation

The downstream tests require the original split manifests, images, and annotations in a separate `IVIF_Downstream/` directory. The checkpoint archive contains only the weights and their catalogs. The scripts verify each manifest against the checksum in `segmentation.json` or `detection.json`.

For the full PRUHFuse model, the scripts look for these manifests under `--downstream-root`.

```text
IVIF_Downstream/
├── Segmentation/data/pruhfuse/FMB/PRUHFuse/test.json
├── Segmentation/data/pruhfuse/MSRS/PRUHFuse/test.json
└── Detection/data/m3fd_pruhfuse/PRUHFuse/test.txt
```

Run SegFormer on FMB and MSRS, then YOLOv5s on M3FD.

```bash
python test_segmentation.py --downstream-root ./IVIF_Downstream --model PRUHFuse_FMB
python test_segmentation.py --downstream-root ./IVIF_Downstream --model PRUHFuse_MSRS
python test_detection.py --downstream-root ./IVIF_Downstream --model PRUHFuse
```

The scripts report scores as fractions. Multiply by 100 to compare them with the percentages in Tables III and IV.
