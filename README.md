# 🔬 Real-Time Surgical Instrument Segmentation in Degraded Laparoscopic Video

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![FPS](https://img.shields.io/badge/Speed-42.4%20FPS-brightgreen.svg)]()
[![IoU](https://img.shields.io/badge/Val%20IoU-0.949-blue.svg)]()

A complete deep learning pipeline for **real-time pixel-level segmentation and tracking of surgical instruments** in laparoscopic video. Built as part of a Computer Vision / AI internship task.

---

## 📊 Results at a Glance

| Metric | Value |
|---|---|
| Val IoU (mIoU) | **0.949** |
| Val Dice Score | **0.974** |
| Precision | 0.970 |
| Recall | 0.978 |
| Full Pipeline FPS | **42.4 FPS** ✅ (target: ≥25 FPS) |
| MOTA (Tracking) | 0.636 |
| CholecT50 F1 | **0.936** |

---

## 🏗️ Architecture

![Pipeline Architecture](results/figures/pipeline_diagram.png)

**Why EfficientNet-B0 + UNet?**
- EfficientNet-B0 gives best speed/accuracy tradeoff among lightweight backbones
- UNet skip connections preserve spatial detail for precise instrument boundaries
- 6.25M parameters — deployable on clinical-grade GPUs
- 42.4 FPS full pipeline — 1.7× above real-time requirement

---

## 📁 Project Structure

```
surgical-instrument-tracking/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb     # Dataset analysis & visualization
│   ├── 02_preprocessing.ipynb        # Augmentation pipeline & data splits
│   ├── 03_train_segmentation.ipynb   # Model training (EfficientNet-B0 + UNet)
│   ├── 04_tracking.ipynb             # SORT tracker implementation & evaluation
│   └── 05_evaluation.ipynb           # Final metrics, figures, robustness tests
│
├── src/
│   ├── dataset.py      # EndoVisDataset PyTorch class
│   ├── model.py        # build_model() — EfficientNet-B0 + UNet
│   ├── loss.py         # DiceBCELoss with pos_weight
│   ├── transforms.py   # Train/val augmentation pipelines
│   ├── tracker.py      # SORT — KalmanBoxTracker + SORTTracker
│   └── metrics.py      # IoU, Dice, Precision, Recall
│
├── configs/
│   └── config.yaml     # All hyperparameters in one place
│
├── results/
│   ├── figures/        # All evaluation plots (fig1–fig6, tracking)
│   └── metrics/        # JSON result files from evaluation
│
├── report/
│   └── technical_report_final.docx
│
├── requirements.txt
└── README.md
```

---

## 🗃️ Datasets

### EndoVis 2017 (MICCAI Challenge)
- **Used for:** Training and validation (primary segmentation dataset)
- **Structure:** 11 sequences, 2,701 frames with pixel-level binary masks
- **Split:** train + val1–val7 → training | val8, val9, val10 → validation
- **Kaggle:** [endovis2017](https://www.kaggle.com/datasets/ljhstaunch/endovis2017)

### CholecT50
- **Used for:** Cross-dataset generalization validation
- **Structure:** 15 videos, 28,022 annotated frames (tool presence triplet format)
- **Annotation:** Frame-level tool presence (grasper, hook, bipolar, scissors, clipper, irrigator, specimen_bag)
- **Kaggle:** [cholect50](https://www.kaggle.com/datasets/yogeshwartheboss/cholect50)

---

## ⚙️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/asadshahnawaz20/surgical-instrument-tracking.git
cd surgical-instrument-tracking
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download datasets
Add both datasets to your Kaggle notebook or download locally to a `data/` folder:
```
data/
  endovis2017/
    train/  val1/  val2/ ... val10/
  cholect50/
    CholecT50/
      labels/  videos/
```

---

## 🚀 Running the Pipeline

All notebooks are designed to run sequentially on **Kaggle** (free T4 GPU).

| Step | Notebook | Runtime |
|---|---|---|
| 1 | `01_data_exploration.ipynb` | ~5 min |
| 2 | `02_preprocessing.ipynb` | ~10 min |
| 3 | `03_train_segmentation.ipynb` | ~60 min (GPU) |
| 4 | `04_tracking.ipynb` | ~15 min |
| 5 | `05_evaluation.ipynb` | ~20 min |

### Quick usage example
```python
from src.model import build_model
from src.tracker import SORTTracker, mask_to_boxes
import torch, cv2

# Load model
model = build_model()
model.load_state_dict(torch.load('checkpoints/best_model.pth')['model_state'])
model.eval()

# Run on a frame
tracker = SORTTracker(max_age=5, min_hits=2, iou_threshold=0.3)
frame   = cv2.imread('frame.png')

# Predict mask
# ... (see notebooks/04_tracking.ipynb for full inference code)
```

---

## 📈 Training Details

| Hyperparameter | Value |
|---|---|
| Architecture | EfficientNet-B0 + UNet |
| Encoder weights | ImageNet pretrained |
| Input size | 512 × 512 |
| Loss | DiceBCE (0.5 Dice + 0.5 BCE) |
| pos_weight | 6.07 |
| Optimizer | AdamW (lr=3e-4, wd=1e-4) |
| Scheduler | CosineAnnealingLR (T=30) |
| Epochs | 30 (best at epoch 27) |
| Batch size | 8 |
| Mixed precision | FP16 |

---

## 🛡️ Robustness Results

| Challenge Condition | IoU | IoU Drop |
|---|---|---|
| Clean (baseline) | 0.9497 | — |
| Blood Occlusion | 0.9452 | -0.45% |
| Motion Blur | 0.9292 | -2.05% |
| Surgical Smoke | 0.9280 | -2.17% |
| Specular Reflections | 0.9253 | -2.44% |
| Low Lighting | 0.8469 | -10.28% |

---

## ⚡ Speed Benchmark (NVIDIA Tesla T4)

| Stage | Latency | FPS |
|---|---|---|
| Segmentation | 21.80 ms | 45.9 |
| Box Extraction | 0.77 ms | 1,292 |
| SORT Tracking | 0.90 ms | 1,113 |
| **Full Pipeline** | **23.56 ms** | **42.4** ✅ |

---

## 📦 Key Dependencies

| Library | Version | Purpose |
|---|---|---|
| PyTorch | ≥2.0 | Deep learning framework |
| segmentation-models-pytorch | ≥0.3.3 | EfficientNet-B0 + UNet |
| albumentations | ≥1.3 | Augmentation pipeline |
| filterpy | ≥1.4.5 | Kalman filter for SORT |
| OpenCV | ≥4.8 | Image processing |

---

## 📄 Report

Full technical report with methodology, results, and figures available in [`report/technical_report.pdf`](report/technical_report.pdf)

---

## 🔭 Future Work

- Replace SORT with **DeepSORT** for appearance-based re-identification
- Multi-class segmentation (per instrument type)
- Temporal modeling with ConvLSTM or transformer attention
- TensorRT INT8 quantization for edge deployment
- Full CholecT50 (50 videos) and EndoVis 2018 evaluation

---

## 📚 References

1. Allan, M. et al. (2019). *2017 Robotic Instrument Segmentation Challenge*. arXiv:1902.06426
2. Nwoye, C.I. et al. (2022). *CholecT50*. Medical Image Analysis, 78
3. Bewley, A. et al. (2016). *SORT*. ICASSP 2016
4. Tan, M. & Le, Q.V. (2019). *EfficientNet*. ICML 2019
5. Ronneberger, O. et al. (2015). *U-Net*. MICCAI 2015

---

## 📝 License

MIT License — free to use for academic and research purposes.
