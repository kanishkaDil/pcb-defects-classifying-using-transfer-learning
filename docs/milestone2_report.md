# Milestone 2 – Technical Checkpoint

**Detecting and Classifying PCB Defects Using Transfer Learning**
Dilhan M.A.K (28451E) · CS5998 Capstone Project · Supervisor: Dr Chathuranga Hettiarachchi

**Code:** https://github.com/kanishkaDil/pcb-defects-classifying-using-transfer-learning
**Demo video:** _to be added_

| Milestone 2 requirement | Where |
|---|---|
| Data preprocessing completed | §1 · `src/prepare_data.py` |
| Exploratory data analysis | §2 · `src/eda.py`, `docs/figures/01–11` |
| Baseline + improved method implemented | §3 · `src/baseline_classical.py`, `src/train_cnn.py`, `src/train_yolo.py` |
| System architecture diagram | §4 · `docs/architecture.png` |
| Code or system link | link above · demo app `app/app.py` |
| Demo video (≤ 6 min) | to be added |

All numbers in this report are on the **validation split** (104 boards the models never trained
on). As committed in Milestone 1, the test split (104 boards) and the DeepPCB dataset stay sealed
until the final evaluation.

---

## 1. Data preprocessing

### 1.1 Audit of the downloaded dataset

Before any modelling I audited the Kaggle copy of PKU-Market-PCB. Two problems change how the data must be used:

| Finding | Evidence | Action |
|---|---|---|
| **The provided validation and test splits leak.** | All 366 valid and all 366 test images are `_1` copies of boards that are also in train, and their labels are identical to the original board's labels. | Discarded the provided split. |
| **Duplicate folder.** | `train/images/train1/` holds 1,333 byte-identical copies of training images, with no labels. | Ignored. |
| Labels are consistent. | 693 original boards, 2,953 boxes, class counts match Milestone 1 exactly; 0 of 9,052 boxes out of image bounds; class ids verified against file names; augmented-copy boxes checked visually. | None needed. |

Any score measured on the provided split would mostly measure memorisation. This was listed as the
main risk in Milestone 1, and the audit confirms it.

### 1.2 Leak-free split

The 693 original boards are split **by board**, stratified by defect type, with seed 42:

| Split | Boards | Images used | Defect boxes | Notes |
|---|---|---|---|---|
| Train | 485 | 1,940 | 8,132 | original + the dataset's 3 augmented copies |
| Validation | 104 | 104 | 459 | original images only |
| Test (sealed) | 104 | 104 | 461 | original images only |

A board and all of its augmented copies always land in the same split, and the code asserts this.
Every class has 17–18 boards in validation and in test.

### 1.3 Outputs of the pipeline

- **YOLO dataset** for detection (images are symlinked, labels copied) plus `data.yaml`.
- **2,953 defect patches** (2,033 / 459 / 461) for the classification experiments. Each is a square crop of 1.5 × the longest box side, resized to 128 px, cut from original images only.
- **DeepPCB converted** to YOLO format with PKU class ids: 1,500 images, 10,013 boxes. Its `pin-hole` class is mapped to `missing_hole`; this is the closest match but not the same defect.
- `results/data_summary.json` records the audit and the split, so the numbers above can be reproduced.

## 2. Exploratory data analysis

| | Finding | Consequence for the design |
|---|---|---|
| ![](figures/01_class_balance.png) | Classes are balanced: 482–503 boxes and 115–116 boards each. Every board contains only one defect type, usually 3 or 5 defects. | Accuracy and macro-F1 are both meaningful. No re-weighting needed. |
| ![](figures/04_defect_size.png) | Defects are tiny: median box 64 × 63 px on boards of about 3,000 × 2,000 px, i.e. **0.07 % of the image area**. Resized to 640 px, the median defect is **18 px** and **36 %** of defects are under 16 px. At 1024 px, only **7 %** are. | Use a larger input (1024 px) as the improved detector; plan tiling. |
| ![](figures/03_image_resolution.png) | 10 different resolutions, from 2240 to 3056 px wide. | Letterbox resizing; never stretch. |
| ![](figures/09_dataset_augmentations.png) | The dataset's "augmented" copies are crops, zooms and noise of the same board. | Explains the leakage. Copies are used for training only. |
| ![](figures/10_domain_gap.png) | PKU boards are colour photographs (mean RGB 20/86/28). DeepPCB images are binarised black-and-white scans, with boxes about 4 × larger relative to the image. | A large domain gap for the cross-dataset test. Grayscale training is planned as a mitigation. |

The remaining plots are in `docs/figures/`: defects per image, location heat-map, aspect ratio, patch
gallery and split composition. `results/eda_stats.json` holds the numbers.

## 3. Methods and results

### 3.1 Classification of defect type (patches)

**Baseline: Method 1, classical features.** Each patch becomes a 1,843-dimensional hand-crafted vector:
HOG for shape, LBP at two radii for texture, HSV histograms for colour, plus edge density and
intensity statistics. An RBF-SVM and a Random Forest were tuned with 5-fold `GroupKFold`
grouped by board, so patches of one board are never split across folds. Best settings:
SVM C = 10, γ = scale; RF 600 trees, `max_features` = sqrt.

**Improved: Method 2, CNN transfer learning.** ResNet-18 and EfficientNet-B0 take 224 px input.
Training uses AdamW with a OneCycle schedule, 25 epochs, batch 32, and flip, 90° rotation and
colour-jitter augmentation. The three ablations from Milestone 1 share identical data and schedule.
The final-epoch model is reported, with no checkpoint picking on validation.

| Model | Trainable params | Macro-F1 | Accuracy | mouse_bite F1 | spur F1 | ms / patch |
|---|---|---|---|---|---|---|
| HOG/LBP/HSV + Random Forest | – | 0.898 | 0.900 | 0.833 | 0.819 | – |
| HOG/LBP/HSV + SVM **(baseline)** | – | 0.912 | 0.911 | 0.847 | 0.822 | – |
| ResNet-18, ImageNet, **frozen** | 3 k | 0.868 | 0.867 | 0.800 | 0.698 | 3.2 |
| ResNet-18, **from scratch** | 11.2 M | 0.998 | 0.998 | 0.993 | 1.000 | 3.0 |
| ResNet-18, ImageNet, **fine-tuned** | 11.2 M | **0.998** | 0.998 | 0.993 | 1.000 | 3.0 |
| EfficientNet-B0, ImageNet, fine-tuned | 4.0 M | **0.998** | 0.998 | 0.993 | 1.000 | 4.1 |

![](figures/20_classifier_comparison.png)

**Interpretation**

- **Fine-tuned CNNs beat the baseline clearly.** They make 1 error on 459 patches, against 41 for the SVM. The SVM's errors are mostly **mouse bite ↔ spur** (16 of 41). These two defects are mirror images, a notch out of a track versus a bump on it, and fixed texture and orientation features cannot tell them apart reliably.
- **A frozen ImageNet backbone is worse than the classical baseline (0.868).** Features learned on natural photographs do not describe copper-track geometry. Fine-tuning is required.
- **Pre-training did not raise final accuracy on patches.** The from-scratch model reaches the same 0.998. What pre-training buys is speed and stability: validation accuracy first reaches ≥ 0.98 at **epoch 3** with ImageNet weights, against **epoch 11** from scratch, which stays at 0.53–0.65 for its first 7 epochs. The patch task is easy once the box is given, so this ablation is not where transfer learning makes a difference. A reduced-data experiment is planned for the final milestone (§6).
- **Failure case.** All three strong CNNs miss the *same* patch: `06_open_circuit_10`, box 1, labelled open circuit and predicted mouse bite. The break is a partial bite into the track rather than a clean cut, so the label itself is borderline (`figures/23_cnn_failure_case.png`).

### 3.2 Detection of defect location and type (full boards)

**Method 3: YOLOv8n fine-tuned from COCO weights.** The detector sees the whole board.
Settings: 30 epochs, early-stopping patience 15, seed 42, deterministic mode, mosaic augmentation
(closed for the last 10 epochs), horizontal and vertical flips. Only the input size differs between the two runs:

- **Baseline:** 640 px, batch 16.
- **Improved:** 1024 px, batch 8, motivated by the EDA finding that 36 % of defects fall below 16 px at 640 px.

| Validation (104 boards, 459 boxes) | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Inference ms / image | Train time |
|---|---|---|---|---|---|---|
| YOLOv8n, 640 px **(baseline)** | 0.942 | 0.494 | 0.949 | 0.906 | 4.9 | 46 min |
| YOLOv8n, 1024 px **(improved)** | **0.964** | **0.549** | **0.955** | **0.946** | 7.7 | 127 min |

| Class | Recall 640 → 1024 | AP@0.5 640 → 1024 | AP@0.5:0.95 640 → 1024 |
|---|---|---|---|
| missing_hole | 0.986 → 1.000 | 0.995 → 0.995 | 0.589 → 0.637 |
| mouse_bite | 0.817 → 0.845 | 0.862 → 0.905 | 0.429 → 0.530 |
| open_circuit | 0.909 → 0.987 | 0.966 → 0.978 | 0.506 → 0.564 |
| short | 1.000 → 0.984 | 0.995 → 0.993 | 0.539 → 0.547 |
| spur | 0.834 → 0.886 | 0.894 → 0.925 | 0.443 → 0.467 |
| spurious_copper | 0.889 → 0.975 | 0.941 → 0.987 | 0.456 → 0.547 |

![](figures/22_detector_per_class.png)

**Interpretation**

- **The larger input mainly fixes missed defects.** Recall rises from 0.906 to 0.946 while precision barely moves (0.949 → 0.955). The gain is largest on the smallest defects: open circuit +0.08 recall, spurious copper +0.09, spur +0.05. This matches the EDA prediction that 36 % of defects drop below 16 px at 640 px.
- **Boxes become more precise.** mAP@0.5:0.95 rises from 0.494 to 0.549 (+11 % relative), which means the boxes fit tighter as well as being found more often. Mouse bite gains the most (+0.10).
- **Cost.** Inference goes from 4.9 to 7.7 ms per image, which is still far faster than any inspection line needs. Training takes 2.8 × longer. The 1024 px model is the default in the application.
- **Remaining weakness: mouse bite and spur.** These are the two lowest classes at both sizes (AP@0.5 0.905 and 0.925), and the same pair the classical baseline confused. They are small notches or bumps on a track edge that cover only a few pixels even at 1024 px.

![](figures/24_detection_example.png)

*A hard validation board: three tiny mouse bites. The 640 px model finds none. The 1024 px model
finds one correctly, finds a second but labels it open circuit, and misses the third. Tiled
inference (implemented in `src/infer.py`, evaluated in Milestone 3) targets exactly this case.*

**Classification vs detection.** The patch classifiers reach 0.998 because the box is given. The
detector has to find the defect first, and almost all of its remaining errors are missed small
defects, not wrong labels. Detection is therefore where improvements in the final milestone should
focus.

## 4. System architecture

![](architecture.png)

The system has four layers. The **data pipeline** audits, splits and exports the data. The
**modelling** layer holds the three methods. The **evaluation** layer computes metrics and confusion
matrices and writes them to `results/metrics/*.json`. The **application** layer is a Streamlit app
(`app/app.py`) on top of an inference service (`src/infer.py`).

**Demo application.** The user uploads a PCB image, or picks a held-out validation board so the
ground truth is shown side by side. The detector returns the annotated board (box, type,
confidence), a detections table, a count per defect type and the inference time. Confidence and
NMS thresholds and the choice of detector are adjustable. An experimental tiled mode runs the
detector on overlapping 1024 px tiles and merges the boxes with class-wise NMS.

```bash
streamlit run app/app.py
```

## 5. Reproducibility so far

| Item | Status |
|---|---|
| Dependencies | `requirements.txt` (Python 3.11) |
| Hardware | Apple M4, 16 GB unified memory, PyTorch MPS backend. A Colab T4 notebook is provided. |
| Seeds | 42 for split, scikit-learn, PyTorch and Ultralytics (`deterministic=True`) |
| Splits | board-level 485 / 104 / 104; recorded in `data/processed/manifest.csv` and `results/data_summary.json` |
| Hyper-parameters | stored inside every `results/metrics/*.json` |
| Data | public (Kaggle); download instructions in the README |

## 6. Risks, failure modes and plan for Milestone 3

| Item | Status / plan |
|---|---|
| Data leakage | **Resolved** by the audit and the board-level split (§1). |
| Small defects | 1024 px input implemented. Next: evaluate tiled inference and report per-class recall at each input size. |
| Patch classification saturates (0.998) | Re-run the pretrained vs scratch ablation with 10 % and 25 % of the training boards. Pre-training is expected to matter there. |
| Same board layouts in every split | PKU defects are synthesised on a small set of base boards. The 693 images have exactly 10 distinct resolutions, which is consistent with about 10 layouts. Validation boards therefore share layouts with training boards. Defect positions differ, but scores may be optimistic for a new board design. The DeepPCB test addresses this; a leave-one-layout-out split is an option for the final milestone. |
| Domain gap to DeepPCB | Cross-dataset test on the sealed DeepPCB data, plus a grayscale-trained variant. |
| Remaining Milestone 1 commitments | Faster R-CNN comparison; YOLO trained from scratch; one-time test-split evaluation; final report. |
