# Detecting and Classifying PCB Defects Using Transfer Learning

CS5998 Capstone Project · MSc Data Science and Artificial Intelligence · University of Moratuwa
Dilhan M.A.K (28451E) · Supervisor: Dr Chathuranga Hettiarachchi

The system takes one image of a bare printed circuit board, finds each defect, draws a box
around it and names its type (missing hole, mouse bite, open circuit, short, spur, spurious copper).
It compares three approaches: a classical feature-based baseline, CNN classifiers with transfer
learning, and a YOLOv8 detector fine-tuned from COCO weights.

| Scope | |
|---|---|
| Problem type | Object detection + multi-class classification |
| Data type | Image |
| Technique | Computer vision: deep learning with transfer learning vs. classical baseline |
| System context | End-to-end pipeline + application, with comparative analysis |

![architecture](docs/architecture.png)

## Repository layout

```
src/
  config.py              paths, class names, seed (42)
  prepare_data.py        audit, leak-free board-level split, YOLO export, DeepPCB conversion, patches
  eda.py                 exploratory data analysis -> docs/figures/0x_*.png, results/eda_stats.json
  baseline_classical.py  Method 1: HOG + LBP + HSV features -> SVM / Random Forest
  train_cnn.py           Method 2: ResNet-18 / EfficientNet-B0 (frozen / fine-tune / scratch)
  train_yolo.py          Method 3: YOLOv8 detector (COCO transfer learning)
  infer.py               inference service (whole image or tiled + NMS), CLI
  summarize.py           collects metrics -> results/summary.md + comparison figures
  common_eval.py         shared metrics + confusion matrices
app/app.py               Streamlit demo application
notebooks/               Colab notebook for GPU training
docs/                    architecture diagram, figures, milestone reports
results/metrics/         every experiment's metrics as JSON
```

## Reproduce

```bash
# 1. Environment (tested: Python 3.11, macOS / Apple M4, PyTorch MPS backend)
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Data: download https://www.kaggle.com/datasets/liuxiaolong1/pcb-defect-detection-dataset
#    and unzip so that "archive (2)/PKU-Market-PCB(Data enhanced version)" and
#    "archive (2)/DeepPCB" exist in the project root.

# 3. Pipeline
python -m src.prepare_data          # split + exports (about 1 min)
python -m src.eda                   # figures
python -m src.baseline_classical    # Method 1
python -m src.train_cnn --all       # Method 2 (4 configurations)
python -m src.train_yolo --model yolov8n.pt --imgsz 640  --name yolov8n_640
python -m src.train_yolo --model yolov8n.pt --imgsz 1024 --batch 8 --name yolov8n_1024
python -m src.summarize             # tables + comparison figures

# 4. Demo app
streamlit run app/app.py
```

All randomness is seeded with `42` (split, scikit-learn, PyTorch, Ultralytics `deterministic=True`).

## Decision log

| # | Decision | Why |
|---|---|---|
| D1 | **Discard the dataset's provided valid/test split** | Audit (`results/data_summary.json`): all 366 valid and 366 test images are `_1` copies of boards that are also in train, with identical labels. Scores on that split would measure memorisation. |
| D2 | **Ignore `train/images/train1/`** | 1,333 byte-identical duplicates of images in `train/images`, without labels. |
| D3 | **Re-split by original board**, stratified by defect type, 70/15/15 | 693 boards → 485 / 104 / 104. A board and its augmented copies always stay in one split. |
| D4 | **Augmented copies used for training only**; val/test = original images | Matches the M1 risk mitigation; evaluation reflects real, unseen boards. |
| D5 | **Test split and DeepPCB stay sealed until the final milestone** | M1 commitment: the test set is used once. Milestone 2 numbers are on validation. |
| D6 | Classification patches cut from original images only, square crop = 1.5 × longest box side, 128 px | Keeps the three classification splits comparable; context around the defect helps tell spur vs. mouse bite. |
| D7 | Classical tuning with `GroupKFold` grouped by board | Patches from one board are highly correlated; ungrouped CV would be optimistic. |
| D8 | CNN: fixed epochs, final-epoch model reported (no checkpoint picking on val) | Avoids tuning to the validation set we report on. |
| D9 | Detector baseline 640 px, improved 1024 px | EDA: at 640 px the median defect is 18 px and 36 % of defects are < 16 px; at 1024 px only 7 % are. |
| D10 | Flips (h + v) and 90° rotations as augmentation; no arbitrary rotation | PCB layouts are axis-aligned; arbitrary rotation would make axis-aligned boxes loose. |
| D11 | DeepPCB `pin-hole` mapped to PKU `missing_hole` | Closest class, but not the same defect; reported as a limitation of the cross-dataset test. |

## Results so far (validation split, 104 held-out boards)

| Task | Model | Score |
|---|---|---|
| Defect type (patches) | HOG/LBP/HSV + SVM (baseline) | macro-F1 0.912 |
| | ResNet-18, ImageNet, frozen | macro-F1 0.868 |
| | ResNet-18 from scratch | macro-F1 0.998 |
| | ResNet-18 / EfficientNet-B0, ImageNet, fine-tuned | macro-F1 0.998 |
| Detection (full board) | YOLOv8n 640 px (baseline) | mAP@0.5 0.942 · recall 0.906 |
| | YOLOv8n 1024 px (improved) | **mAP@0.5 0.964 · recall 0.946** · 7.7 ms/img |

Full tables, figures and interpretation: [`docs/milestone2_report.md`](docs/milestone2_report.md).
The test split and DeepPCB are held back for the final evaluation.

## Status

- [x] Milestone 1: project definition
- [x] Milestone 2: preprocessing, EDA, baseline + improved methods, architecture, app (see `docs/milestone2_report.md`)
- [ ] Milestone 3: Faster R-CNN comparison, tiling, scratch-detector ablation, test + DeepPCB evaluation, final report
