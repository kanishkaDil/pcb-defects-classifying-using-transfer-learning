"""PCB defect inspection demo.

    streamlit run app/app.py

Upload a PCB image (or pick a held-out validation board), and the detector returns the
board with every defect boxed, its type, a confidence score and a per-class count.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLASSES, MANIFEST_CSV, RESULTS  # noqa: E402
from src.infer import COLORS, DefectDetector, available_weights, draw  # noqa: E402

st.set_page_config(page_title="PCB Defect Inspector", layout="wide")


@st.cache_resource
def load_detector(path: str) -> DefectDetector:
    return DefectDetector(path)


@st.cache_data
def val_boards() -> pd.DataFrame:
    if not MANIFEST_CSV.exists():
        return pd.DataFrame()
    m = pd.read_csv(MANIFEST_CSV)
    return m[m.split == "val"].reset_index(drop=True)


def ground_truth(row) -> pd.DataFrame:
    rows = []
    for line in Path(row.label_path).read_text().splitlines():
        c, x, y, w, h = map(float, line.split())
        W, H = row.width, row.height
        rows.append(dict(class_name=CLASSES[int(c)], confidence=1.0,
                         x1=int((x - w / 2) * W), y1=int((y - h / 2) * H),
                         x2=int((x + w / 2) * W), y2=int((y + h / 2) * H)))
    return pd.DataFrame(rows)


st.title("PCB Defect Inspector")
st.caption("Finds and names defects on a bare printed circuit board: missing hole, mouse bite, "
           "open circuit, short, spur, spurious copper. Detector: YOLOv8 fine-tuned from COCO.")

weights = available_weights()
if not weights:
    st.error("No trained detector found in models/. Run `python -m src.train_yolo ...` first.")
    st.stop()

def val_map50(p: Path) -> float:
    f = RESULTS / "metrics" / f"detector_{p.stem}.json"
    return json.loads(f.read_text())["eval"]["mAP50"] if f.exists() else -1.0


# Default to the detector with the best validation mAP@0.5.
default_idx = max(range(len(weights)), key=lambda i: val_map50(weights[i]))

with st.sidebar:
    st.header("Settings")
    w_path = st.selectbox("Detector", weights, format_func=lambda p: p.stem,
                          index=default_idx)
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("NMS IoU", 0.1, 0.9, 0.5, 0.05)
    tiled = st.checkbox("Tiled inference (experimental, slower)", value=False,
                        help="Runs the detector on overlapping 1024 px tiles to help with tiny defects.")
    metrics_file = RESULTS / "metrics" / f"detector_{w_path.stem}.json"
    if metrics_file.exists():
        ev = json.loads(metrics_file.read_text())["eval"]
        st.markdown("**Validation scores of this model**")
        st.metric("mAP@0.5", f"{ev['mAP50']:.3f}")
        st.metric("Recall", f"{ev['recall']:.3f}")
    st.markdown("---")
    st.markdown("**Legend**")
    for c in CLASSES:
        b, g, r = COLORS[c]
        st.markdown(f"<span style='color:rgb({r},{g},{b})'>■</span> {c}", unsafe_allow_html=True)

src = st.radio("Image source", ["Upload an image", "Pick a validation board"], horizontal=True)
bgr, gt = None, None
if src == "Upload an image":
    up = st.file_uploader("PCB image", type=["jpg", "jpeg", "png", "bmp"])
    if up:
        bgr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
else:
    vb = val_boards()
    if vb.empty:
        st.warning("Run `python -m src.prepare_data` to create the validation split.")
    else:
        f = st.selectbox("Validation board (never seen in training)", vb.file)
        row = vb[vb.file == f].iloc[0]
        bgr = cv2.imread(row.image_path)
        gt = ground_truth(row)

if bgr is not None:
    det = load_detector(str(w_path))
    with st.spinner("Detecting defects ..."):
        res = det.detect(bgr, conf=conf, iou=iou, tiled=tiled)

    k1, k2, k3 = st.columns(3)
    k1.metric("Defects found", len(res.detections))
    k2.metric("Inference time", f"{res.latency_ms:.0f} ms")
    if gt is not None:
        k3.metric("Ground-truth defects", len(gt))

    cols = st.columns(2 if gt is not None else 1)
    cols[0].image(cv2.cvtColor(res.annotated_bgr, cv2.COLOR_BGR2RGB), caption="Prediction",
                  width="stretch")
    if gt is not None:
        cols[1].image(cv2.cvtColor(draw(bgr, gt), cv2.COLOR_BGR2RGB), caption="Ground truth",
                      width="stretch")

    c1, c2 = st.columns([1, 2])
    c1.subheader("Count by type")
    c1.dataframe(pd.Series(res.counts, name="count"), width="stretch")
    c2.subheader("Detections")
    c2.dataframe(res.detections, width="stretch", hide_index=True)
    ok, buf = cv2.imencode(".jpg", res.annotated_bgr)
    st.download_button("Download annotated image", buf.tobytes(), "pcb_prediction.jpg",
                       "image/jpeg")
