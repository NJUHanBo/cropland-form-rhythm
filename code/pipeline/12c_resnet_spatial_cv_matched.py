#!/usr/bin/env python3
"""Spatial CV for the ResNet-18 with the exact training recipe of the final model (09_).

12b_ used 6 epochs, flips only and batch 32 to fit a CPU budget. This version
matches 09_: 35 epochs, flips + 15 deg rotation + colour jitter, batch 128,
same layer freezing. Images are cached in memory. Results go to *_e35 files.

  python 12c_resnet_spatial_cv_matched.py --scheme all
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/jiangsu_output"
TILE = ROOT / "data/jiangsu_tiles_all"
VAL = OUT / "validation"

LABEL_MAP = {"A": 0, "B": 1, "C": 2, "D": 3}
LABEL_NAMES = ["A", "B", "C", "D"]
SEED = 42
N_SPLITS = 5
EPOCHS = 35
BATCH = 128
IMG_SIZE = 128
TAG = "e35"

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class CachedDS(Dataset):
    def __init__(self, images, labels, indices, transform):
        self.images, self.labels = images, labels
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        return self.transform(self.images[idx]), int(self.labels[idx])


def metrics_bundle(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3], zero_division=0)
    out = {
        "oa": float(accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    for i, name in enumerate(LABEL_NAMES):
        out[f"F1_{name}"] = float(f[i])
    return out


def load_table() -> pd.DataFrame:
    lab = pd.read_csv(OUT / "labels_3p5_10k.csv")
    samp = pd.read_csv(OUT / "sample_10k_province.csv")
    df = samp.merge(lab[["tile_id", "label"]], on="tile_id", how="inner")
    df = df[df["label"].isin(list("ABCD"))].copy()
    df["y"] = df["label"].map(LABEL_MAP).astype(int)
    df["block"] = (
        np.floor(df["lon"] / 0.5).astype(int).astype(str) + "_"
        + np.floor(df["lat"] / 0.5).astype(int).astype(str)
    )
    return df.reset_index(drop=True)


def make_model(device):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for p in list(m.parameters())[:-20]:
        p.requires_grad = False
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 4))
    return m.to(device)


def run_fold(df, images, scheme, fold, device):
    torch.manual_seed(SEED + fold)
    y = df["y"].to_numpy()
    groups = df["block"].to_numpy() if scheme == "spatial_block" else df["county"].to_numpy()
    tr, te = list(GroupKFold(N_SPLITS).split(np.zeros(len(y)), y, groups))[fold - 1]
    model = make_model(device)
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    dl_tr = DataLoader(CachedDS(images, y, tr, train_tf), batch_size=BATCH, shuffle=True)
    dl_te = DataLoader(CachedDS(images, y, te, val_tf), batch_size=256, shuffle=False)
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"  {scheme} fold{fold} epoch {ep+1}/{EPOCHS} {(time.time()-t0)/60:.1f} min", flush=True)
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in dl_te:
            preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    np.savez(VAL / f"oof_{scheme}_fold{fold}_{TAG}.npz", idx=te, pred=pred, y=y[te])
    m = metrics_bundle(y[te], pred)
    m.update({"scheme": scheme, "fold": fold, "n_test": len(te),
              "minutes": (time.time() - t0) / 60, "device": device, "epochs": EPOCHS})
    print(json.dumps({k: m[k] for k in ("scheme", "fold", "oa", "macro_f1", "minutes")}), flush=True)
    return m


def summarize(schemes):
    rows = []
    for scheme in schemes:
        frags = sorted(VAL.glob(f"oof_{scheme}_fold*_{TAG}.npz"))
        if len(frags) < N_SPLITS:
            continue
        y = np.concatenate([np.load(f)["y"] for f in frags])
        pred = np.concatenate([np.load(f)["pred"] for f in frags])
        m = metrics_bundle(y, pred)
        m.update({"scheme": scheme, "fold": "OOF", "n_test": len(y), "epochs": EPOCHS})
        rows.append(m)
        pd.DataFrame(confusion_matrix(y, pred, labels=[0, 1, 2, 3]),
                     index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(VAL / f"cm_ResNet18_{scheme}_{TAG}.csv")
    if rows:
        pd.DataFrame(rows).to_csv(VAL / f"cv_resnet_summary_{TAG}.csv", index=False)
        print(pd.DataFrame(rows)[["scheme", "oa", "kappa", "macro_f1"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=["spatial_block", "leave_county", "all"], default="all")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    device = args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu"
    df = load_table()
    print(f"caching {len(df)} images ...", flush=True)
    images = [Image.open(TILE / f).convert("RGB") for f in df["filename"]]
    schemes = ["spatial_block", "leave_county"] if args.scheme == "all" else [args.scheme]
    rows = []
    for scheme in schemes:
        for fold in range(1, N_SPLITS + 1):
            rows.append(run_fold(df, images, scheme, fold, device))
            pd.DataFrame(rows).to_csv(VAL / f"cv_resnet_all_folds_{TAG}.csv", index=False)
    summarize(schemes)


if __name__ == "__main__":
    main()
