"""Method 2: CNN defect-type classifier with transfer learning + ablations.

Modes (same data, same epochs, same schedule -> a controlled comparison):
  frozen    ImageNet weights, backbone frozen, only the final layer is trained
  finetune  ImageNet weights, whole network fine-tuned
  scratch   random initialisation, whole network trained

Run:  python -m src.train_cnn --arch resnet18 --mode finetune
      python -m src.train_cnn --all            # every configuration used in the report
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.common_eval import classification_metrics
from src.config import CLASSES, MODELS, PATCHES, RESULTS, SEED

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
INPUT = 224


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Rot90:
    """Random multiple-of-90 rotation: PCB traces are axis-aligned, so this is label-safe."""
    def __call__(self, img):
        return img.rotate(90 * random.randint(0, 3))


def transforms_for(train: bool):
    t = [transforms.Resize((INPUT, INPUT))]
    if train:
        t += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), Rot90(),
              transforms.ColorJitter(0.2, 0.2, 0.2, 0.02)]
    t += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(t)


class PatchDS(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool):
        self.paths, self.y = df.path.tolist(), df.class_id.tolist()
        self.tf = transforms_for(train)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.y[i]


def build_model(arch: str, mode: str) -> nn.Module:
    pretrained = mode != "scratch"
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
        head = m.fc
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(CLASSES))
        head = m.classifier[1]
    else:
        raise ValueError(arch)
    if mode == "frozen":
        for p in m.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True
    return m


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(dev)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def run(arch: str, mode: str, epochs: int, batch: int, lr: float | None) -> dict:
    set_seed()
    dev = device()
    df = pd.read_csv(PATCHES / "patches.csv")
    g = torch.Generator().manual_seed(SEED)
    tr = DataLoader(PatchDS(df[df.split == "train"], True), batch_size=batch, shuffle=True,
                    num_workers=4, generator=g, persistent_workers=True)
    va = DataLoader(PatchDS(df[df.split == "val"], False), batch_size=64, num_workers=2)

    model = build_model(arch, mode).to(dev)
    if lr is None:  # frozen head can take a large LR; full networks need a smaller one
        lr = {"frozen": 1e-2, "finetune": 3e-4, "scratch": 1e-3}[mode]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tr))
    loss_fn = nn.CrossEntropyLoss()
    n_train = sum(p.numel() for p in params)

    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        if mode == "frozen":
            model.eval()  # keep frozen BatchNorm statistics fixed
        tot = n = 0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        yv, pv = predict(model, va, dev)
        acc = float((yv == pv).mean())
        history.append({"epoch": ep, "train_loss": tot / n, "val_acc": acc})
        print(f"[{arch}/{mode}] ep {ep:02d} loss {tot / n:.4f} val_acc {acc:.4f}", flush=True)
    train_min = (time.time() - t0) / 60

    # Latency: single patch, batch size 1, after warm-up.
    model.eval()
    x1 = torch.randn(1, 3, INPUT, INPUT, device=dev)
    with torch.no_grad():
        for _ in range(5):
            model(x1)
        if dev.type == "mps":
            torch.mps.synchronize()
        t1 = time.time()
        for _ in range(50):
            model(x1)
        if dev.type == "mps":
            torch.mps.synchronize()
    ms = (time.time() - t1) / 50 * 1000

    name = f"cnn_{arch}_{mode}"
    yv, pv = predict(model, va, dev)  # final-epoch model, no checkpoint picking on val
    MODELS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS / f"{name}.pt")
    return classification_metrics(yv, pv, name, {
        "eval_split": "val", "arch": arch, "mode": mode, "epochs": epochs, "batch": batch,
        "lr": lr, "optimizer": "AdamW + OneCycle", "input_px": INPUT,
        "trainable_params": int(n_train), "train_minutes": round(train_min, 1),
        "latency_ms_per_patch": round(ms, 2), "device": str(dev), "seed": SEED,
        "history": history,
    })


CONFIGS = [("resnet18", "frozen"), ("resnet18", "finetune"), ("resnet18", "scratch"),
           ("efficientnet_b0", "finetune")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "efficientnet_b0"])
    ap.add_argument("--mode", default="finetune", choices=["frozen", "finetune", "scratch"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    cfgs = CONFIGS if a.all else [(a.arch, a.mode)]
    summary = {}
    for arch, mode in cfgs:
        m = run(arch, mode, a.epochs, a.batch, a.lr)
        summary[m["name"]] = {k: m[k] for k in ["accuracy", "macro_f1", "trainable_params",
                                                "train_minutes", "latency_ms_per_patch"]}
        print(json.dumps(summary[m["name"]], indent=2))
    if a.all:
        (RESULTS / "metrics" / "cnn_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
