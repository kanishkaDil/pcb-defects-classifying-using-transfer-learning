"""Collect every metrics JSON into comparison tables + figures for the report.

Run:  python -m src.summarize      -> results/summary.md, docs/figures/2x_*.png
"""
from __future__ import annotations

import json

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CLASSES, FIGURES, RESULTS

matplotlib.use("Agg")
sns.set_theme(style="whitegrid")
M = RESULTS / "metrics"

LABELS = {
    "classical_svm_rbf": "M1 · HOG/LBP/HSV + SVM",
    "classical_random_forest": "M1 · HOG/LBP/HSV + Random Forest",
    "cnn_resnet18_scratch": "M2 · ResNet-18 from scratch",
    "cnn_resnet18_frozen": "M2 · ResNet-18 ImageNet, frozen",
    "cnn_resnet18_finetune": "M2 · ResNet-18 ImageNet, fine-tuned",
    "cnn_efficientnet_b0_finetune": "M2 · EfficientNet-B0 ImageNet, fine-tuned",
}


def classifiers() -> pd.DataFrame:
    rows = []
    for key, label in LABELS.items():
        f = M / f"classifier_{key}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        rows.append({"model": label, "key": key, "accuracy": d["accuracy"],
                     "macro_f1": d["macro_f1"], **{c: d["per_class_f1"][c] for c in CLASSES},
                     "latency_ms": d.get("latency_ms_per_patch"),
                     "train_min": d.get("train_minutes", round(d.get("fit_seconds", 0) / 60, 1))})
    return pd.DataFrame(rows)


def detectors() -> pd.DataFrame:
    rows = []
    for f in sorted(M.glob("detector_*.json")):
        d = json.loads(f.read_text())
        e = d["eval"]
        rows.append({"model": d["name"], "imgsz": d["imgsz"], "mAP50": e["mAP50"],
                     "mAP50_95": e["mAP50_95"], "precision": e["precision"], "recall": e["recall"],
                     **{f"AP50_{c}": e["per_class"].get(c, {}).get("AP50") for c in CLASSES},
                     "ms_per_img": e["speed_ms_per_image"]["inference"],
                     "train_min": d["train_minutes"]})
    return pd.DataFrame(rows)


def main():
    lines = ["# Milestone 2 results (validation split, 104 held-out boards)\n"]
    clf = classifiers()
    if not clf.empty:
        t = clf.drop(columns="key").round(3)
        lines += ["## Defect-type classification (459 val patches)\n", t.to_markdown(index=False), ""]
        fig, ax = plt.subplots(figsize=(8, 0.55 * len(clf) + 1))
        sns.barplot(data=clf, y="model", x="macro_f1", ax=ax, color="#4C72B0")
        for i, v in enumerate(clf.macro_f1):
            ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=9)
        ax.set(xlim=(max(0, clf.macro_f1.min() - 0.1), 1.0), xlabel="macro-F1 (val)", ylabel="",
               title="Classification: baseline vs transfer learning")
        fig.tight_layout(); fig.savefig(FIGURES / "20_classifier_comparison.png", dpi=140)
        plt.close(fig)

        hm = clf.set_index("model")[CLASSES]
        fig, ax = plt.subplots(figsize=(10, 0.55 * len(clf) + 1.5))
        sns.heatmap(hm, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0.6, vmax=1, ax=ax, cbar=False)
        ax.set(title="Per-class F1 (val)", ylabel="")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        fig.tight_layout(); fig.savefig(FIGURES / "21_classifier_per_class.png", dpi=140)
        plt.close(fig)

    det = detectors()
    if not det.empty:
        lines += ["## Detection (459 val boxes)\n", det.round(3).to_markdown(index=False), ""]
        long = det.melt(id_vars="model", value_vars=[f"AP50_{c}" for c in CLASSES],
                        var_name="class", value_name="AP50")
        long["class"] = long["class"].str.replace("AP50_", "")
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(data=long, x="class", y="AP50", hue="model", ax=ax)
        ax.set(ylim=(0, 1), title="Detection AP@0.5 per class (val)", xlabel="")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout(); fig.savefig(FIGURES / "22_detector_per_class.png", dpi=140)
        plt.close(fig)

    (RESULTS / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
