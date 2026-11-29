"""Method 1: classical baseline for defect-type classification.

Hand-crafted features on each 128x128 defect patch:
  * HOG (shape / edge orientation)            -> grayscale, 64x64, 8x8 cells
  * Uniform LBP histograms at 2 radii (texture)
  * HSV colour histograms (copper vs. substrate vs. pad)
  * Canny edge density + intensity statistics
Classifiers: RBF-SVM and Random Forest. Hyper-parameters are tuned with GroupKFold on the
training patches (groups = board id, so patches of one board never sit in both folds), then
the refit model is scored once on the validation patches.

Run:  python -m src.baseline_classical
"""
from __future__ import annotations

import json
import time

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from src.common_eval import classification_metrics
from src.config import MODELS, PATCHES, RESULTS, SEED


def extract_features(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    f_hog = hog(g64, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                block_norm="L2-Hys", feature_vector=True)
    f_lbp = []
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        hist, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)
        f_lbp.append(hist)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    f_col = [cv2.calcHist([hsv], [i], None, [16], [0, 256 if i else 180]).ravel() for i in range(3)]
    f_col = [h / h.sum() for h in f_col]
    edges = cv2.Canny(gray, 50, 150)
    f_stat = np.array([edges.mean() / 255, gray.mean() / 255, gray.std() / 255])
    return np.concatenate([f_hog, *f_lbp, *f_col, f_stat]).astype(np.float32)


def load_split(df: pd.DataFrame, split: str):
    d = df[df.split == split]
    X = np.stack([extract_features(cv2.imread(p)) for p in tqdm(d.path, desc=f"features {split}")])
    return X, d.class_id.values, d.board_id.values


def main():
    df = pd.read_csv(PATCHES / "patches.csv")
    Xtr, ytr, gtr = load_split(df, "train")
    Xva, yva, _ = load_split(df, "val")
    print(f"feature dim = {Xtr.shape[1]}")
    cv = GroupKFold(n_splits=5)

    candidates = {
        "svm_rbf": (make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
                    {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 1e-3, 1e-4]}),
        "random_forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1,
                                                 class_weight="balanced"),
                          {"n_estimators": [300, 600], "max_depth": [None, 20],
                           "max_features": ["sqrt", 0.1]}),
    }
    MODELS.mkdir(exist_ok=True)
    summary = {}
    for name, (est, grid) in candidates.items():
        gs = GridSearchCV(est, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        t0 = time.time()
        gs.fit(Xtr, ytr, groups=gtr)
        fit_s = time.time() - t0
        t0 = time.time()
        pred = gs.best_estimator_.predict(Xva)
        ms = (time.time() - t0) / len(Xva) * 1000
        m = classification_metrics(yva, pred, f"classical_{name}", {
            "eval_split": "val", "best_params": gs.best_params_,
            "cv_macro_f1": float(gs.best_score_), "fit_seconds": round(fit_s, 1),
            "predict_ms_per_patch_excl_features": round(ms, 3), "feature_dim": int(Xtr.shape[1]),
        })
        joblib.dump(gs.best_estimator_, MODELS / f"classical_{name}.joblib")
        summary[name] = {k: m[k] for k in ["accuracy", "macro_f1", "cv_macro_f1", "best_params"]}
        print(name, json.dumps(summary[name], indent=2))
    (RESULTS / "metrics" / "classical_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
