"""Shared paths, class names and constants for the PCB defect project."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "archive (2)"
PKU_RAW = RAW_DIR / "PKU-Market-PCB(Data enhanced version)"
DEEPPCB_RAW = RAW_DIR / "DeepPCB"

DATA_DIR = ROOT / "data"
PROCESSED = DATA_DIR / "processed"
MANIFEST_CSV = PROCESSED / "manifest.csv"          # one row per PKU image (orig + aug)
BOXES_CSV = PROCESSED / "boxes.csv"                # one row per bounding box
YOLO_PKU = PROCESSED / "yolo_pku"                  # YOLO-format dataset (leak-free split)
YOLO_DEEPPCB = PROCESSED / "yolo_deeppcb"          # DeepPCB re-labelled to PKU class ids
PATCHES = PROCESSED / "patches"                    # cropped defect patches for classification

RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
MODELS = ROOT / "models"

# Class ids as used in the PKU-Market-PCB YOLO labels (verified against filenames).
CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]

# DeepPCB label ids -> PKU class ids.
# DeepPCB: 1 open, 2 short, 3 mousebite, 4 spur, 5 copper, 6 pin-hole.
# "pin-hole" is the closest match to "missing_hole" but is not the same defect
# (a void in copper vs. an un-drilled hole). This is reported as a limitation.
DEEPPCB_TO_PKU = {1: 2, 2: 3, 3: 1, 4: 4, 5: 5, 6: 0}

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
PATCH_SIZE = 128
