"""Inference service used by the demo app (and usable from the command line).

    python -m src.infer path/to/board.jpg --weights models/yolov8n_1024.pt --out out.jpg

Supports whole-image inference and an optional tiled mode for very small defects:
the board is cut into overlapping tiles, each tile is detected at full resolution,
boxes are shifted back to board coordinates and merged with class-wise NMS.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

from src.config import CLASSES, MODELS

COLORS = {  # BGR, one fixed colour per class
    "missing_hole": (180, 119, 31), "mouse_bite": (14, 127, 255), "open_circuit": (44, 160, 44),
    "short": (40, 39, 214), "spur": (189, 103, 148), "spurious_copper": (75, 86, 140),
}


@dataclass
class Result:
    detections: pd.DataFrame        # one row per defect
    annotated_bgr: np.ndarray
    latency_ms: float

    @property
    def counts(self) -> dict:
        return self.detections.class_name.value_counts().reindex(CLASSES, fill_value=0).to_dict()


def available_weights() -> list[Path]:
    return sorted(MODELS.glob("yolo*.pt"))


class DefectDetector:
    def __init__(self, weights: str | Path, imgsz: int | None = None):
        self.model = YOLO(str(weights))
        # Default the inference size to the size the model was trained at.
        train_args = (getattr(self.model, "ckpt", None) or {}).get("train_args", {})
        self.imgsz = imgsz or int(train_args.get("imgsz", 640))
        self.device = "mps" if torch.backends.mps.is_available() else \
            ("0" if torch.cuda.is_available() else "cpu")

    def _predict(self, img, conf, iou):
        r = self.model.predict(img, imgsz=self.imgsz, conf=conf, iou=iou, device=self.device,
                               verbose=False)[0]
        b = r.boxes
        return (b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int))

    def detect(self, bgr: np.ndarray, conf: float = 0.25, iou: float = 0.5,
               tiled: bool = False, tile: int = 1024, overlap: float = 0.2) -> Result:
        t0 = time.time()
        if not tiled:
            xyxy, sc, cl = self._predict(bgr, conf, iou)
        else:
            H, W = bgr.shape[:2]
            step = int(tile * (1 - overlap))
            all_b, all_s, all_c = [], [], []
            for y in range(0, max(H - tile, 0) + step, step):
                for x in range(0, max(W - tile, 0) + step, step):
                    y0, x0 = min(y, max(H - tile, 0)), min(x, max(W - tile, 0))
                    b, s, c = self._predict(bgr[y0:y0 + tile, x0:x0 + tile], conf, iou)
                    if len(b):
                        all_b.append(b + [x0, y0, x0, y0]); all_s.append(s); all_c.append(c)
            if all_b:
                b, s, c = map(np.concatenate, (all_b, all_s, all_c))
                keep = batched_nms(torch.tensor(b, dtype=torch.float32),
                                   torch.tensor(s, dtype=torch.float32),
                                   torch.tensor(c), iou).numpy()
                xyxy, sc, cl = b[keep], s[keep], c[keep]
            else:
                xyxy, sc, cl = np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
        ms = (time.time() - t0) * 1000

        det = pd.DataFrame({
            "class_name": [CLASSES[i] for i in cl], "confidence": sc.round(3),
            "x1": xyxy[:, 0].astype(int), "y1": xyxy[:, 1].astype(int),
            "x2": xyxy[:, 2].astype(int), "y2": xyxy[:, 3].astype(int),
        }).sort_values("confidence", ascending=False).reset_index(drop=True)
        return Result(det, draw(bgr, det), ms)


def draw(bgr: np.ndarray, det: pd.DataFrame) -> np.ndarray:
    out = bgr.copy()
    th = max(2, out.shape[1] // 500)
    fs = max(0.6, out.shape[1] / 2000)
    for r in det.itertuples():
        col = COLORS[r.class_name]
        cv2.rectangle(out, (r.x1, r.y1), (r.x2, r.y2), col, th)
        label = f"{r.class_name} {r.confidence:.2f}"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(out, (r.x1, r.y1 - tht - 8), (r.x1 + tw + 4, r.y1), col, -1)
        cv2.putText(out, label, (r.x1 + 2, r.y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255), th, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tiled", action="store_true")
    ap.add_argument("--out", default="prediction.jpg")
    a = ap.parse_args()
    w = a.weights or available_weights()[-1]
    res = DefectDetector(w).detect(cv2.imread(a.image), conf=a.conf, tiled=a.tiled)
    cv2.imwrite(a.out, res.annotated_bgr)
    print(res.detections.to_string(), f"\n{len(res.detections)} defects, {res.latency_ms:.0f} ms")


if __name__ == "__main__":
    main()
