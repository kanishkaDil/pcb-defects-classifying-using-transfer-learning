"""Exploratory Data Analysis. Writes figures to docs/figures and stats to results/eda_stats.json.

Run after prepare_data:  python -m src.eda
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (BOXES_CSV, CLASSES, FIGURES, MANIFEST_CSV, PATCHES, RESULTS, SEED,
                        YOLO_DEEPPCB)

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="notebook")
PALETTE = dict(zip(CLASSES, sns.color_palette("tab10", len(CLASSES))))


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    man = pd.read_csv(MANIFEST_CSV)
    box = pd.read_csv(BOXES_CSV)
    orig_man = man[man.aug_idx == 0]
    orig_box = box[box.aug_idx == 0].copy()
    orig_box["rel_area_pct"] = orig_box.w * orig_box.h * 100
    orig_box["aspect"] = orig_box.w_px / orig_box.h_px
    stats: dict = {}

    # 1. Class balance (boxes and boards) -----------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    bc = orig_box.class_name.value_counts().reindex(CLASSES)
    ic = orig_man.defect_type.value_counts().reindex(CLASSES)
    sns.barplot(x=bc.values, y=bc.index, ax=ax[0], palette=PALETTE, hue=bc.index, legend=False)
    ax[0].set(title="Defect boxes per class (original images)", xlabel="boxes", ylabel="")
    sns.barplot(x=ic.values, y=ic.index, ax=ax[1], palette=PALETTE, hue=ic.index, legend=False)
    ax[1].set(title="Boards per class", xlabel="images", ylabel="")
    save(fig, "01_class_balance.png")
    stats["boxes_per_class"] = bc.to_dict()
    stats["boards_per_class"] = ic.to_dict()

    # 2. Defects per image ---------------------------------------------------------------
    per_img = orig_box.groupby("file").size()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.countplot(x=per_img.values, ax=ax, color="#4C72B0")
    ax.set(title="Defects per board image", xlabel="number of defects", ylabel="images")
    save(fig, "02_defects_per_image.png")
    stats["defects_per_image"] = per_img.value_counts().sort_index().to_dict()
    stats["all_boxes_in_image_share_one_class"] = bool(
        (orig_box.groupby("file").class_id.nunique() == 1).all())

    # 3. Image resolution ----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    res = orig_man.groupby(["width", "height"]).size().reset_index(name="n")
    ax.scatter(res.width, res.height, s=res.n * 4, alpha=0.6)
    for r in res.itertuples():
        ax.annotate(str(r.n), (r.width, r.height), fontsize=8, ha="center", va="center")
    ax.set(title="Original image resolutions (bubble = count)", xlabel="width px", ylabel="height px")
    save(fig, "03_image_resolution.png")
    stats["distinct_resolutions"] = int(len(res))
    stats["width_range"] = [int(orig_man.width.min()), int(orig_man.width.max())]
    stats["height_range"] = [int(orig_man.height.min()), int(orig_man.height.max())]

    # 4. Defect size: the small-object problem ------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    sns.boxplot(data=orig_box, x="rel_area_pct", y="class_name", order=CLASSES, ax=ax[0],
                palette=PALETTE, hue="class_name", legend=False, showfliers=False)
    ax[0].set(title="Defect box area as % of image area", xlabel="% of image", ylabel="")
    # Effective size after the image is letterboxed to the network input.
    longest = orig_box[["img_w", "img_h"]].max(axis=1)
    for s, ls in [(640, "-"), (1024, "--")]:
        side = np.maximum(orig_box.w_px, orig_box.h_px) * s / longest
        sns.kdeplot(side, ax=ax[1], label=f"input {s}px", linestyle=ls, fill=True, alpha=0.2)
        stats[f"median_defect_side_px_at_{s}"] = float(np.median(side))
        stats[f"share_defects_below_16px_at_{s}"] = float((side < 16).mean())
    ax[1].axvline(16, color="red", lw=1)
    ax[1].text(16.5, ax[1].get_ylim()[1] * 0.9, "16 px", color="red")
    ax[1].set(title="Longest defect side after resizing to network input",
              xlabel="pixels", ylabel="density")
    ax[1].legend()
    save(fig, "04_defect_size.png")
    stats["median_box_area_pct"] = float(orig_box.rel_area_pct.median())
    stats["median_box_px"] = [float(orig_box.w_px.median()), float(orig_box.h_px.median())]

    # 5. Location heat-map ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.hexbin(orig_box.xc, orig_box.yc, gridsize=25, cmap="viridis")
    ax.invert_yaxis()
    ax.set(title="Defect centre positions (normalised)", xlabel="x", ylabel="y")
    save(fig, "05_defect_locations.png")

    # 6. Aspect ratio --------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.violinplot(data=orig_box, x="aspect", y="class_name", order=CLASSES, ax=ax,
                   palette=PALETTE, hue="class_name", legend=False, cut=0)
    ax.set(title="Box aspect ratio (w/h)", xlabel="w / h", ylabel="", xlim=(0, 3))
    save(fig, "06_aspect_ratio.png")

    # 7. Sample boards with boxes --------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    paths = man.set_index("file").image_path
    for ax, cls in zip(axes.ravel(), CLASSES):
        f = rng.choice(orig_man[orig_man.defect_type == cls].file.values)
        img = cv2.cvtColor(cv2.imread(paths[f]), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        for r in orig_box[orig_box.file == f].itertuples():
            x1, y1 = int((r.xc - r.w / 2) * W), int((r.yc - r.h / 2) * H)
            x2, y2 = int((r.xc + r.w / 2) * W), int((r.yc + r.h / 2) * H)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), max(4, W // 250))
        ax.imshow(img)
        ax.set_title(f"{cls}  ({f})", fontsize=9)
        ax.axis("off")
    save(fig, "07_sample_boards.png")

    # 8. Patch gallery (what the classifiers see) ---------------------------------------
    pdf = pd.read_csv(PATCHES / "patches.csv")
    n = 8
    fig, axes = plt.subplots(len(CLASSES), n, figsize=(n * 1.4, len(CLASSES) * 1.5))
    for i, cls in enumerate(CLASSES):
        sel = pdf[(pdf.class_name == cls) & (pdf.split == "train")].sample(n, random_state=SEED)
        for j, p in enumerate(sel.path):
            axes[i, j].imshow(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
            axes[i, j].axis("off")
        axes[i, 0].set_title(cls, fontsize=9, loc="left")
    save(fig, "08_patch_gallery.png")

    # 9. Augmentation in the source data ------------------------------------------------
    board = orig_man[orig_man.defect_type == "short"].board_id.iloc[0]
    g = man[man.board_id == board].sort_values("aug_idx")
    fig, axes = plt.subplots(1, len(g), figsize=(4 * len(g), 3.5))
    for ax, r in zip(axes, g.itertuples()):
        img = cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(f"aug {r.aug_idx}: {r.width}x{r.height}", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Board {board}: original + the dataset's 3 augmented copies")
    save(fig, "09_dataset_augmentations.png")

    # 10. Colour statistics + DeepPCB domain gap ----------------------------------------
    def mean_rgb(p, size=256):
        im = cv2.resize(cv2.imread(p), (size, size))
        return im[..., ::-1].reshape(-1, 3).mean(0), im.std()

    pku_s = orig_man.sample(80, random_state=SEED).image_path
    deep_s = sorted((YOLO_DEEPPCB / "test" / "images").glob("*.jpg"))
    deep_s = [str(deep_s[i]) for i in rng.choice(len(deep_s), 80, replace=False)]
    pku_rgb = np.array([mean_rgb(p)[0] for p in pku_s])
    deep_rgb = np.array([mean_rgb(p)[0] for p in deep_s])
    stats["pku_mean_rgb"] = pku_rgb.mean(0).round(1).tolist()
    stats["deeppcb_mean_rgb"] = deep_rgb.mean(0).round(1).tolist()
    stats["deeppcb_is_grayscale_or_binary"] = bool(np.abs(deep_rgb[:, 0] - deep_rgb[:, 1]).max() < 2)

    fig = plt.figure(figsize=(14, 4))
    a1 = fig.add_subplot(1, 3, 1)
    a1.imshow(cv2.cvtColor(cv2.imread(pku_s.iloc[0]), cv2.COLOR_BGR2RGB))
    a1.set_title("PKU-Market-PCB (colour photo)"); a1.axis("off")
    a2 = fig.add_subplot(1, 3, 2)
    a2.imshow(cv2.cvtColor(cv2.imread(deep_s[0]), cv2.COLOR_BGR2RGB))
    a2.set_title("DeepPCB (binarised scan)"); a2.axis("off")
    a3 = fig.add_subplot(1, 3, 3)
    for arr, lab in [(pku_rgb, "PKU"), (deep_rgb, "DeepPCB")]:
        a3.scatter(arr[:, 1], arr[:, 0], label=lab, alpha=0.6)
    a3.set(xlabel="mean G", ylabel="mean R", title="Per-image mean colour")
    a3.legend()
    save(fig, "10_domain_gap.png")

    deep_lbl = YOLO_DEEPPCB / "test" / "labels"
    dbox = []
    for f in deep_lbl.glob("*.txt"):
        for line in f.read_text().split("\n"):
            if line.strip():
                c, x, y, w, h = line.split()
                dbox.append((CLASSES[int(c)], float(w) * float(h) * 100))
    dbox = pd.DataFrame(dbox, columns=["class_name", "rel_area_pct"])
    stats["deeppcb_boxes_per_class"] = dbox.class_name.value_counts().reindex(CLASSES).to_dict()
    stats["deeppcb_median_box_area_pct"] = float(dbox.rel_area_pct.median())

    # 11. Split composition --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 3.5))
    comp = box.groupby(["split", "class_name"]).size().unstack().reindex(["train", "val", "test"])
    comp.plot(kind="bar", stacked=True, ax=ax, color=[PALETTE[c] for c in comp.columns], rot=0)
    ax.set(title="Boxes per split (train includes the dataset's augmented copies)",
           ylabel="boxes", xlabel="")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    save(fig, "11_split_composition.png")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "eda_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
