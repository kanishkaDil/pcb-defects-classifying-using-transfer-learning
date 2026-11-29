"""Data preprocessing: audit, leak-free re-split, YOLO export, patch extraction.

Steps
-----
1. Index every PKU-Market-PCB image + label, ignoring the duplicate ``train/images/train1``
   folder (byte-identical copies, no labels).
2. Audit the dataset's *provided* train/valid/test split for leakage. Every valid/test
   image is a ``_1`` copy of a board that is also in train, so the provided split is
   discarded.
3. Re-split by ORIGINAL BOARD (stratified by defect type, fixed seed). A board and all its
   augmented copies always land in the same split. Augmented copies are used for
   training only; val/test contain original images only.
4. Export a YOLO-format dataset (images are symlinked to save disk space).
5. Convert DeepPCB to YOLO format with PKU class ids for the cross-dataset test.
6. Crop a square patch around every defect box in the original images for the
   classification experiments (Methods 1 and 2).

Run:  python -m src.prepare_data
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import (BOXES_CSV, CLASSES, DEEPPCB_RAW, DEEPPCB_TO_PKU, MANIFEST_CSV,
                        PATCH_SIZE, PATCHES, PKU_RAW, PROCESSED, RESULTS, SEED, SPLIT_RATIOS,
                        YOLO_DEEPPCB, YOLO_PKU)

NAME_RE = re.compile(r"^(?P<board>\d+_(?P<defect>[a-z_]+?)_\d+)(?:_(?P<aug>\d))?$")


# --------------------------------------------------------------------------- indexing
def read_yolo_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            c, x, y, w, h = parts
            rows.append((int(c), float(x), float(y), float(w), float(h)))
    return rows


def index_pku() -> pd.DataFrame:
    """One row per (provided_split, image). The train1 duplicate folder is skipped."""
    rows = []
    for split in ["train", "valid", "test"]:
        img_dir, lbl_dir = PKU_RAW / split / "images", PKU_RAW / split / "labels"
        for img in sorted(img_dir.glob("*.jpg")):  # glob is non-recursive -> skips train1/
            m = NAME_RE.match(img.stem)
            if not m:
                raise ValueError(f"Unexpected file name: {img.name}")
            lbl = lbl_dir / f"{img.stem}.txt"
            with Image.open(img) as im:
                w, h = im.size
            rows.append(dict(
                provided_split=split, file=img.name, image_path=str(img),
                label_path=str(lbl) if lbl.exists() else "",
                board_id=m["board"], defect_type=m["defect"],
                aug_idx=int(m["aug"]) if m["aug"] else 0, width=w, height=h,
            ))
    return pd.DataFrame(rows)


def audit_provided_split(df: pd.DataFrame) -> dict:
    boards = {s: set(df.loc[df.provided_split == s, "board_id"]) for s in ["train", "valid", "test"]}
    dup_dir = PKU_RAW / "train" / "images" / "train1"
    n_dup = len(list(dup_dir.glob("*.jpg"))) if dup_dir.exists() else 0
    report = {
        "images_per_provided_split": df.provided_split.value_counts().to_dict(),
        "unique_boards_per_provided_split": {k: len(v) for k, v in boards.items()},
        "valid_boards_also_in_train": len(boards["valid"] & boards["train"]),
        "test_boards_also_in_train": len(boards["test"] & boards["train"]),
        "valid_boards_also_in_test": len(boards["valid"] & boards["test"]),
        "duplicate_train1_images_ignored": n_dup,
        "missing_label_files": int((df.label_path == "").sum()),
        "conclusion": "Provided valid/test are copies of training boards -> 100% leakage. "
                      "Discarded and re-split by original board.",
    }
    return report


# --------------------------------------------------------------------------- splitting
def split_by_board(df: pd.DataFrame) -> pd.DataFrame:
    """Stratified (by defect type) split of the 693 original boards."""
    boards = (df[(df.provided_split == "train") & (df.aug_idx == 0)]
              [["board_id", "defect_type"]].drop_duplicates())
    assert boards.board_id.is_unique
    test_frac = SPLIT_RATIOS["test"]
    val_frac = SPLIT_RATIOS["val"] / (1 - test_frac)
    trval, test = train_test_split(boards, test_size=test_frac, stratify=boards.defect_type,
                                   random_state=SEED)
    train, val = train_test_split(trval, test_size=val_frac, stratify=trval.defect_type,
                                  random_state=SEED)
    board_split = {**{b: "train" for b in train.board_id}, **{b: "val" for b in val.board_id},
                   **{b: "test" for b in test.board_id}}

    # Only use images from the provided *train* folder: it holds every original (aug 0) and
    # the augmented copies (aug 1-3). Provided valid/test are redundant copies.
    out = df[df.provided_split == "train"].copy()
    out["split"] = out.board_id.map(board_split)
    # val/test: original images only (no augmented copies -> honest evaluation).
    out = out[(out.split == "train") | (out.aug_idx == 0)].reset_index(drop=True)
    return out


def build_boxes(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in manifest.itertuples():
        for i, (c, x, y, w, h) in enumerate(read_yolo_labels(Path(r.label_path))):
            rows.append(dict(file=r.file, board_id=r.board_id, split=r.split, aug_idx=r.aug_idx,
                             box_idx=i, class_id=c, class_name=CLASSES[c],
                             xc=x, yc=y, w=w, h=h, img_w=r.width, img_h=r.height,
                             w_px=w * r.width, h_px=h * r.height))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- exports
def _fresh(d: Path):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)


def export_yolo_pku(manifest: pd.DataFrame):
    _fresh(YOLO_PKU)
    for split, g in manifest.groupby("split"):
        (YOLO_PKU / split / "images").mkdir(parents=True)
        (YOLO_PKU / split / "labels").mkdir(parents=True)
        for r in g.itertuples():
            os.symlink(r.image_path, YOLO_PKU / split / "images" / r.file)
            shutil.copy(r.label_path, YOLO_PKU / split / "labels" / f"{Path(r.file).stem}.txt")
    (YOLO_PKU / "data.yaml").write_text(
        f"path: {YOLO_PKU}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")


def export_yolo_deeppcb() -> dict:
    """DeepPCB labels are 'x1 y1 x2 y2 cls' in pixels -> YOLO normalised, PKU class ids."""
    _fresh(YOLO_DEEPPCB)
    img_out, lbl_out = YOLO_DEEPPCB / "test" / "images", YOLO_DEEPPCB / "test" / "labels"
    img_out.mkdir(parents=True), lbl_out.mkdir(parents=True)
    n_img = n_box = 0
    for split in ["train", "valid", "test"]:  # never trained on -> all 1,500 are test data
        for img in sorted((DEEPPCB_RAW / split / "images").glob("*.jpg")):
            lbl = DEEPPCB_RAW / split / "labels" / f"{img.stem}.txt"
            with Image.open(img) as im:
                W, H = im.size
            lines = []
            for line in lbl.read_text().splitlines():
                p = line.split()
                if len(p) != 5:
                    continue
                x1, y1, x2, y2, c = map(int, p)
                lines.append(f"{DEEPPCB_TO_PKU[c]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            name = f"{split}_{img.name}"
            os.symlink(img, img_out / name)
            (lbl_out / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n")
            n_img += 1
            n_box += len(lines)
    (YOLO_DEEPPCB / "data.yaml").write_text(
        f"path: {YOLO_DEEPPCB}\ntrain: test/images\nval: test/images\ntest: test/images\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    return {"deeppcb_images": n_img, "deeppcb_boxes": n_box}


def crop_patch(img: np.ndarray, xc, yc, w, h, context: float = 1.5, min_px: int = 32):
    """Square crop centred on the box, side = context * longest box side."""
    H, W = img.shape[:2]
    side = max(min_px, int(round(max(w * W, h * H) * context)))
    cx, cy = xc * W, yc * H
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = min(max(0, x1), max(0, W - side)), min(max(0, y1), max(0, H - side))
    crop = img[y1:y1 + side, x1:x1 + side]
    return cv2.resize(crop, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)


def export_patches(boxes: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Patches from ORIGINAL images only, so all three splits are comparable."""
    _fresh(PATCHES)
    orig = boxes[boxes.aug_idx == 0]
    paths = manifest.set_index("file").image_path
    rows = []
    for file, g in tqdm(orig.groupby("file"), desc="patches"):
        img = cv2.imread(paths[file])
        for r in g.itertuples():
            out = PATCHES / r.split / r.class_name / f"{Path(file).stem}_b{r.box_idx}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), crop_patch(img, r.xc, r.yc, r.w, r.h))
            rows.append(dict(path=str(out), split=r.split, class_id=r.class_id,
                             class_name=r.class_name, board_id=r.board_id))
    df = pd.DataFrame(rows)
    df.to_csv(PATCHES / "patches.csv", index=False)
    return df


# --------------------------------------------------------------------------- main
def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("Indexing PKU-Market-PCB ...")
    raw = index_pku()
    audit = audit_provided_split(raw)
    print(json.dumps(audit, indent=2))

    manifest = split_by_board(raw)
    manifest.to_csv(MANIFEST_CSV, index=False)
    boxes = build_boxes(manifest)
    boxes.to_csv(BOXES_CSV, index=False)

    # Sanity checks: no board in two splits, val/test hold originals only.
    per_board = manifest.groupby("board_id").split.nunique()
    assert (per_board == 1).all(), "board appears in more than one split"
    assert (manifest[manifest.split != "train"].aug_idx == 0).all()

    print("Exporting YOLO datasets ...")
    export_yolo_pku(manifest)
    deep = export_yolo_deeppcb()
    print("Extracting defect patches ...")
    patches = export_patches(boxes, manifest)

    summary = {
        "audit_of_provided_split": audit,
        "new_split": {
            "boards": manifest[manifest.aug_idx == 0].split.value_counts().to_dict(),
            "images": manifest.split.value_counts().to_dict(),
            "boxes": boxes.split.value_counts().to_dict(),
            "boards_per_class_per_split": (manifest[manifest.aug_idx == 0]
                                           .groupby(["split", "defect_type"]).size()
                                           .unstack().to_dict(orient="index")),
            "patches": patches.split.value_counts().to_dict(),
            "seed": SEED,
        },
        **deep,
    }
    (RESULTS / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["new_split"], indent=2), deep)


if __name__ == "__main__":
    main()
