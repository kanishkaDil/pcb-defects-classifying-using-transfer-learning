"""Shared classification metrics + confusion-matrix plotting."""
from __future__ import annotations

import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

from src.config import CLASSES, FIGURES, RESULTS

matplotlib.use("Agg")


def classification_metrics(y_true, y_pred, name: str, extra: dict | None = None) -> dict:
    rep = classification_report(y_true, y_pred, labels=list(range(len(CLASSES))),
                                target_names=CLASSES, output_dict=True, zero_division=0)
    out = {
        "name": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class_f1": {c: float(rep[c]["f1-score"]) for c in CLASSES},
        "per_class_recall": {c: float(rep[c]["recall"]) for c in CLASSES},
        "confusion_matrix": confusion_matrix(y_true, y_pred,
                                             labels=list(range(len(CLASSES)))).tolist(),
        **(extra or {}),
    }
    (RESULTS / "metrics").mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics" / f"classifier_{name}.json").write_text(json.dumps(out, indent=2))
    plot_confusion(np.array(out["confusion_matrix"]), f"{name}  (macro-F1 {out['macro_f1']:.3f})",
                   f"cm_{name}.png")
    return out


def plot_confusion(cm: np.ndarray, title: str, fname: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(norm, annot=cm, fmt="d", cmap="Blues", vmin=0, vmax=1, cbar=False,
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES / fname, dpi=140)
    plt.close(fig)
