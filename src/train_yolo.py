"""Method 3: YOLOv8 defect detector fine-tuned from COCO weights (transfer learning).

Examples
--------
python -m src.train_yolo --model yolov8n.pt --imgsz 640  --name yolov8n_640    # baseline detector
python -m src.train_yolo --model yolov8n.pt --imgsz 1024 --name yolov8n_1024   # larger input (small defects)
python -m src.train_yolo --model yolov8n.yaml --pretrained false --name yolov8n_640_scratch

Evaluation uses the VALIDATION split by default. The test split (and DeepPCB) are held
back for the final milestone, as stated in the project definition.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import torch
from ultralytics import YOLO

from src.config import CLASSES, MODELS, RESULTS, SEED, YOLO_DEEPPCB, YOLO_PKU


def pick_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def evaluate(weights: str, data_yaml: str, split: str, imgsz: int, device: str) -> dict:
    model = YOLO(weights)
    m = model.val(data=data_yaml, split=split, imgsz=imgsz, device=device, batch=8,
                  plots=True, verbose=False, project=str(RESULTS / "yolo_eval"),
                  name=f"{split}", exist_ok=True)
    per_class = {}
    for i, c in enumerate(m.box.ap_class_index):
        per_class[CLASSES[int(c)]] = {
            "precision": float(m.box.p[i]), "recall": float(m.box.r[i]),
            "AP50": float(m.box.ap50[i]), "AP50_95": float(m.box.ap[i]),
        }
    return {
        "split": split, "imgsz": imgsz,
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
        "per_class": per_class,
        "speed_ms_per_image": {k: float(v) for k, v in m.speed.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pretrained", default="true")
    ap.add_argument("--name", required=True)
    ap.add_argument("--eval_split", default="val", choices=["val", "test"])
    ap.add_argument("--deeppcb", action="store_true", help="also evaluate on DeepPCB (final only)")
    args = ap.parse_args()

    device = pick_device()
    print(f"device={device}")
    model = YOLO(args.model)
    t0 = time.time()
    model.train(
        data=str(YOLO_PKU / "data.yaml"), imgsz=args.imgsz, epochs=args.epochs,
        patience=args.patience, batch=args.batch, device=device, seed=SEED,
        deterministic=True, pretrained=args.pretrained.lower() == "true",
        project=str(RESULTS / "yolo_runs"), name=args.name, exist_ok=True,
        workers=4, cache="ram", plots=True,
        # Geometric aug that is valid for PCBs (boards can be flipped / rotated in the line).
        fliplr=0.5, flipud=0.5, degrees=0.0, mosaic=1.0, close_mosaic=10,
    )
    train_min = (time.time() - t0) / 60

    run_dir = RESULTS / "yolo_runs" / args.name
    best = run_dir / "weights" / "best.pt"
    MODELS.mkdir(exist_ok=True)
    shutil.copy(best, MODELS / f"{args.name}.pt")

    out = {"name": args.name, "model": args.model, "pretrained": args.pretrained,
           "imgsz": args.imgsz, "epochs_max": args.epochs, "train_minutes": round(train_min, 1),
           "device": device, "seed": SEED,
           "eval": evaluate(str(best), str(YOLO_PKU / "data.yaml"), args.eval_split,
                            args.imgsz, device)}
    if args.deeppcb:
        out["deeppcb"] = evaluate(str(best), str(YOLO_DEEPPCB / "data.yaml"), "test",
                                  args.imgsz, device)
    (RESULTS / "metrics").mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics" / f"detector_{args.name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
