# MS-YOLO26-Sem

**Five-channel YOLO26 adaptation for multispectral UAV crop–weed semantic segmentation, with reproducible evaluation protocols and controlled spectral comparisons.**

Accompanying code release for the published article:
> **Salem, M.A.; Rabia, A.H.** *MS-YOLO26-Sem: Multispectral Semantic Segmentation for Crop–Weed Mapping in UAV Imagery.* **MDPI *AI*** 2026, 7(12), 537.  
> **Article:** [https://www.mdpi.com/2673-2688/7/12/537](https://www.mdpi.com/2673-2688/7/12/537) | **DOI:** [https://doi.org/10.3390/ai7120537](https://doi.org/10.3390/ai7120537)

---

## Key Features

- **5-Channel Multispectral Stem Adaptation (`src/models/spectral_init.py`):** Extends pretrained 3-channel YOLO26s-Sem RGB stems to 5-channel `[R, G, B, RE, NIR]` inputs (`transfer_avg` and 9 alternative initialization modes).
- **Standardized Architectures (`src/models/`):** Includes `YOLO26s-Sem` (RGB & MS5), `DeepLabV3+` (ResNet-50, OS=16, ASPP), and `SegFormer-B0` (`nvidia/mit-b0`) under a unified `AdamW` + `CE + Dice` protocol.
- **Official WeedsGalore Split (`splits/official/`):** Exact `train` (104) / `val` (26) / `test` (26) non-overlapping partition (`0%` verified footprint overlap, `>= 2.58 m` minimum test-to-train separation).
- **Temporal Date-Held-Out Split (`splits/temporal/`):** `train` (96: May 25 & May 30) / `val` (48: June 6) / `test` (12: June 15).
- **External Field Validation:** Zero-shot evaluation on **Maize2024** ([Zenodo 22275502](https://zenodo.org/records/22275502)).
- **Reproducible Evaluation (`src/evaluation/metrics.py`):** Identical 3-class confusion-matrix evaluator reporting `Crop IoU`, `Weed IoU`, `Background IoU`, `Target mIoU` (mean of Crop and Weed IoU), and single-image inference latency.

---

## Data Conventions

- **Input band order (5-channel):** `[R, G, B, RE, NIR]`
- **Input band order (3-channel):** `[R, G, B]`
- **Semantic labels:**
  - `0` = Background
  - `1` = Crop
  - `2` = Weed
- **Spatial resolution:** `600 × 600` native tiles, zero-padded to `608 × 608` (padding excluded during validation and test evaluation).

---

## Pretrained & Trained Checkpoints (Hugging Face)

All base pretrained weights (`yolo26s-sem.pt`, `yolo26s-seg.pt`) and all **25 trained official-split checkpoints** (5 paired seeds across `Official-RGB-Sem`, `Official-MS5-Sem`, `Official-MS5-Instance`, `Official-MS5-SegFormer`, and `Official-MS5-DeepLab`) are hosted on Hugging Face:

- **Hugging Face Archive:** [MS_YOLO26_Sem_Drive_Checkpoints_Package.zip](https://huggingface.co/MohamedAbdallah/MS-Yolo26-Sem/blob/main/MS_YOLO26_Sem_Drive_Checkpoints_Package.zip)

```bash
wget https://huggingface.co/MohamedAbdallah/MS-Yolo26-Sem/resolve/main/MS_YOLO26_Sem_Drive_Checkpoints_Package.zip
unzip MS_YOLO26_Sem_Drive_Checkpoints_Package.zip
```

---

## Installation

```bash
conda env create -f environment.yml
conda activate ms_yolo26
```

Or with `pip`:

```bash
pip install -r requirements.txt
```

---

## Quick Start

### 1. Verify Dataset Integrity

```bash
python scripts/verify_dataset.py --data-root /path/to/weedsgalore-dataset
```

### 2. Run Smoke Tests

```bash
python tests/test_smoke.py
```

### 3. Train & Evaluate MS-YOLO26-Sem (Official Split)

```bash
python scripts/train.py \
  --arch yolo26s-sem \
  --channels 5 \
  --init-mode transfer_avg \
  --pretrained-weights /path/to/yolo26s-sem.pt \
  --data-root /path/to/weedsgalore-dataset \
  --output-dir runs/official_ms5_sem_seed0 \
  --seed 0

python scripts/evaluate.py \
  --checkpoint runs/official_ms5_sem_seed0/best.pt \
  --arch yolo26s-sem \
  --channels 5 \
  --data-root /path/to/weedsgalore-dataset
```

### 4. Run Inference on a Tile

```bash
python scripts/infer.py \
  --checkpoint runs/official_ms5_sem_seed0/best.pt \
  --images-dir /path/to/weedsgalore-dataset/2023-05-25/images \
  --scene-id 2023-05-25_0109 \
  --channels 5 \
  --output-mask outputs/2023-05-25_0109_pred.png
```

### 5. Reproduce the 5-Seed Official Benchmark

Pass the local `yolo26s-sem.pt` checkpoint explicitly. The benchmark stops if
the file is missing, unreadable, or empty; it does not fall back to training
from scratch. Use the same pretrained checkpoint as the study for both the
RGB and five-band runs. Record the download source and SHA-256 so the file
can be verified independently:

```bash
sha256sum /path/to/yolo26s-sem.pt
```

- **Study checkpoint:** Ultralytics `yolo26s-sem.pt` (Cityscapes-pretrained, 19 classes)
- **Expected SHA-256:** `bc3e2152329831303de83e1af91d4b57d547e8794de8bb6edb1f2a622d1d5435`

```bash
bash scripts/reproduce_official_benchmark.sh /path/to/weedsgalore-dataset /path/to/yolo26s-sem.pt
```

---

## Official WeedsGalore Spatial Benchmark Results (`N = 5` Paired Seeds)

| Configuration | Input | Params | Target mIoU (Mean ± SD) | Crop IoU | Weed IoU | E2E Latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| `YOLO26s-Sem` | RGB (3-ch) | 6.50M | 0.6718 ± 0.0104 | 0.6719 ± 0.0101 | 0.6717 ± 0.0122 | **3.60** |
| `YOLO26s-Sem` | MS5 (5-ch) | 6.50M | 0.6918 ± 0.0132 | 0.6895 ± 0.0188 | 0.6942 ± 0.0082 | **3.74** |
| `SegFormer-B0` | MS5 (5-ch) | **3.72M** | 0.7088 ± 0.0054 | 0.6896 ± 0.0135 | 0.7280 ± 0.0038 | 5.25 |
| `DeepLabV3+` | MS5 (5-ch) | 40.35M | **0.7546 ± 0.0041** | **0.7561 ± 0.0063** | **0.7531 ± 0.0029** | 8.29 |

### Key Figures & Qualitative Results (Published Version)

#### Graphical Abstract
![Graphical Abstract](assets/Graphical_Abstract.png)

#### Qualitative Results — WeedsGalore (Figure 5) & Independent Maize2024 Field (Figure 9)
| WeedsGalore Qualitative Predictions (Figure 5) | Zero-Shot Maize2024 Qualitative Predictions (Figure 9) |
|:---:|:---:|
| ![Figure 5: WeedsGalore Qualitative](assets/Figure_5.png) | ![Figure 9: Maize2024 Qualitative](assets/Figure_9.png) |

#### Methodology & Geographic Split (Figures 1–3)
| Experimental Workflow (Figure 1) | Architecture Schematics (Figure 2) | Official UTM 33N Footprints (Figure 3) |
|:---:|:---:|:---:|
| ![Figure 1: Workflow](assets/Figure_1.png) | ![Figure 2: Architectures](assets/Figure_2.png) | ![Figure 3: Geographic Footprints](assets/Figure_3.png) |

#### Quantitative Results & Diagnostics (Figures 4, 6–8)
| Accuracy–Efficiency Pareto Frontiers (Figure 4) | Spectral Information Controls (Figure 6) |
|:---:|:---:|
| ![Figure 4: Pareto Frontiers](assets/Figure_4.png) | ![Figure 6: Spectral Controls](assets/Figure_6.png) |

| June 15 NMS × `max_det` Factorial (Figure 7) | Official-Split Model Comparison (Figure 8) |
|:---:|:---:|
| ![Figure 7: NMS x max_det](assets/Figure_7.png) | ![Figure 8: Official Split Models](assets/Figure_8.png) |

---

## Citation

If you use this codebase or benchmark protocol, please cite:

```bibtex
@Article{ai7120537,
  AUTHOR         = {Salem, Mohamed Abdallah and Rabia, Ahmed Harb},
  TITLE          = {MS-YOLO26-Sem: Multispectral Semantic Segmentation for Crop--Weed Mapping in UAV Imagery},
  JOURNAL        = {AI},
  VOLUME         = {7},
  YEAR           = {2026},
  NUMBER         = {12},
  ARTICLE-NUMBER = {537},
  URL            = {https://www.mdpi.com/2673-2688/7/12/537},
  ISSN           = {2673-2688},
  DOI            = {10.3390/ai7120537}
}
```

---

## License

This codebase is released under the [MIT License](LICENSE). The WeedsGalore dataset is governed by its own dataset license.
