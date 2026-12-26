"""
江苏全省：ResNet18 训练 + 全省推理（对齐响水 2km pipeline）

科学设定不变：5-fold CV × 25 epoch + 全量 35 epoch → 全省 P(A)。
工程提速（不改协议）：
  - 标注图一次性读入内存，避免每 epoch 重开 PNG
  - 更大 batch（MPS）
  - 推理用 DataLoader 多进程读盘
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from pyproj import Transformer
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

# ============================================================
# Config（协议对齐响水 2km；仅 I/O / batch 提速）
# ============================================================

TILE_DIR = Path('data/jiangsu_tiles_all')
OUT_DIR = Path('data/jiangsu_output')
LABEL_CSV = OUT_DIR / 'labels_3p5_10k.csv'
SAMPLE_CSV = OUT_DIR / 'sample_10k_province.csv'
INDEX_CSV = TILE_DIR / 'tile_index.csv'
GADM = '/Users/hanbo/clawd/projects/gccm-fragmentation/gadm_china.gpkg'

MODEL_PATH = OUT_DIR / 'resnet18_jiangsu_3p5.pth'
PRED_CSV = OUT_DIR / 'jiangsu_2km_predictions.csv'
FIG_PATH = OUT_DIR / 'jiangsu_2km_results.png'
CV_REPORT = OUT_DIR / 'cv_report_3p5.txt'

LABEL_MAP = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
LABEL_NAMES = ['规整耕地', '细碎耕地', '建设用地', '水体/养殖']
COLORS = ['#F5A623', '#FFF3E0', '#2C3E50', '#3498DB']

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
IMG_SIZE = 128
BATCH_TRAIN = 128
BATCH_INFER = 256
CV_EPOCHS = 25
FINAL_EPOCHS = 35
N_FOLDS = 5
SEED = 42
INFER_WORKERS = 6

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


class CachedIndexDS(Dataset):
    """内存中的 PIL 图 + 下标子集（CV fold 用）。"""

    def __init__(self, images, labels, indices, transform):
        self.images = images
        self.labels = labels
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        return self.transform(self.images[idx]), int(self.labels[idx])


class FileTileDS(Dataset):
    """推理：按文件读（多进程 DataLoader）。"""

    def __init__(self, df, transform):
        self.filenames = df['filename'].tolist()
        self.meta = df.to_dict('records')
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, i):
        img = Image.open(TILE_DIR / self.filenames[i]).convert('RGB')
        return self.transform(img), i


def make_model():
    m = models.resnet18(weights='IMAGENET1K_V1')
    for p in list(m.parameters())[:-20]:
        p.requires_grad = False
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 4))
    return m.to(DEVICE)


def load_labeled():
    if not LABEL_CSV.exists():
        raise FileNotFoundError(f'缺少标注文件: {LABEL_CSV}')
    labels = pd.read_csv(LABEL_CSV)
    labels = labels[labels['label'].isin(list('ABCD'))].copy()
    labels['label_int'] = labels['label'].map(LABEL_MAP)

    index = pd.read_csv(INDEX_CSV)
    merged = labels.merge(
        index[['tile_id', 'filename', 'row', 'col', 'utm_x', 'utm_y']],
        on='tile_id', how='inner',
    )
    if SAMPLE_CSV.exists():
        sample = pd.read_csv(SAMPLE_CSV)
        merged = merged.merge(
            sample[['tile_id', 'lon', 'lat', 'prefecture', 'county']],
            on='tile_id', how='left',
        )
    merged = merged.reset_index(drop=True)
    print(f"Labeled usable: {len(merged)}")
    print(f"  Class dist: {merged['label'].value_counts().to_dict()}")
    return merged


def preload_labeled_images(merged):
    print(f"\nPreloading {len(merged)} labeled PNGs into RAM...")
    t0 = time.time()
    images = []
    for i, fn in enumerate(merged['filename']):
        with Image.open(TILE_DIR / fn) as im:
            images.append(im.convert('RGB').copy())
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(merged)}", flush=True)
    print(f"  Done in {time.time()-t0:.1f}s")
    return images


def run_cv(merged, images):
    print(f"\n--- {N_FOLDS}-fold CV (epochs={CV_EPOCHS}, batch={BATCH_TRAIN}) ---")
    print(f"Device: {DEVICE}")
    y = merged['label_int'].to_numpy()
    kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_accs = []
    lines = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(np.arange(len(merged)), y)):
        t_fold = time.time()
        tr_loader = DataLoader(
            CachedIndexDS(images, y, tr_idx, train_tf),
            batch_size=BATCH_TRAIN, shuffle=True, num_workers=0,
        )
        va_loader = DataLoader(
            CachedIndexDS(images, y, va_idx, val_tf),
            batch_size=BATCH_INFER, shuffle=False, num_workers=0,
        )

        model = make_model()
        opt = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-3, weight_decay=1e-4,
        )
        crit = nn.CrossEntropyLoss()
        best_acc = 0.0
        best_preds, best_trues = None, None

        for epoch in range(CV_EPOCHS):
            model.train()
            for imgs, labs in tr_loader:
                imgs, labs = imgs.to(DEVICE), labs.to(DEVICE)
                opt.zero_grad(set_to_none=True)
                crit(model(imgs), labs).backward()
                opt.step()

            model.eval()
            preds, trues = [], []
            with torch.inference_mode():
                for imgs, labs in va_loader:
                    preds.extend(model(imgs.to(DEVICE)).argmax(1).cpu().numpy())
                    trues.extend(labs.numpy())
            acc = accuracy_score(trues, preds)
            if acc > best_acc:
                best_acc = acc
                best_preds, best_trues = preds, trues
            if fold == 0 and ((epoch + 1) % 5 == 0 or epoch == 0):
                print(f"    fold1 epoch {epoch+1:02d}: acc={acc:.4f} best={best_acc:.4f}",
                      flush=True)

        fold_accs.append(best_acc)
        msg = f"  Fold {fold+1}: {best_acc:.4f}  ({(time.time()-t_fold)/60:.1f} min)"
        print(msg, flush=True)
        lines.append(msg)
        if fold == 0 and best_preds is not None:
            cm = confusion_matrix(best_trues, best_preds)
            lines.append('  Fold1 confusion:\n' + str(cm))

    summary = (
        f"\nJiangsu 2km ResNet18 CV (3.5 labels): "
        f"{np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f}\n"
        f"Xiangshui 2km baseline: 0.831\n"
    )
    print(summary)
    lines.append(summary)
    CV_REPORT.write_text('\n'.join(lines))
    return fold_accs


def train_final(merged, images):
    print(f"\nTraining final model ({FINAL_EPOCHS} epochs, batch={BATCH_TRAIN})...")
    y = merged['label_int'].to_numpy()
    model = make_model()
    opt = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3, weight_decay=1e-4,
    )
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(
        CachedIndexDS(images, y, np.arange(len(merged)), train_tf),
        batch_size=BATCH_TRAIN, shuffle=True, num_workers=0,
    )
    t0 = time.time()
    model.train()
    for epoch in range(FINAL_EPOCHS):
        losses = []
        for imgs, labs in loader:
            imgs, labs = imgs.to(DEVICE), labs.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(imgs), labs)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  epoch {epoch+1:02d}/{FINAL_EPOCHS}  loss={np.mean(losses):.4f}",
                  flush=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"  Saved → {MODEL_PATH}  ({(time.time()-t0)/60:.1f} min)")
    return model


def inside_jiangsu_tiles():
    cache = OUT_DIR / 'jiangsu_inside_tiles.csv'
    if cache.exists():
        df = pd.read_csv(cache)
        print(f"Loaded inside tiles: {len(df)}")
        return df

    print("Building Jiangsu-interior tile list...")
    index = pd.read_csv(INDEX_CSV)
    tr = Transformer.from_crs('EPSG:32651', 'EPSG:4326', always_xy=True)
    lon, lat = tr.transform(index.utm_x.values, index.utm_y.values)
    index = index.copy()
    index['lon'], index['lat'] = lon, lat

    counties = gpd.read_file(GADM, layer='ADM_ADM_3')
    counties = counties[counties['NAME_1'] == 'Jiangsu'].to_crs('EPSG:4326')
    gdf = gpd.GeoDataFrame(
        index,
        geometry=[Point(xy) for xy in zip(lon, lat)],
        crs='EPSG:4326',
    )
    joined = gpd.sjoin(
        gdf, counties[['NAME_2', 'NAME_3', 'geometry']],
        how='inner', predicate='within',
    )
    out = joined[['tile_id', 'filename', 'row', 'col', 'utm_x', 'utm_y',
                  'lon', 'lat', 'NAME_2', 'NAME_3']].rename(
        columns={'NAME_2': 'prefecture', 'NAME_3': 'county'}
    )
    out = out.drop_duplicates('tile_id').reset_index(drop=True)
    out.to_csv(cache, index=False)
    print(f"  Inside: {len(out)} → {cache}")
    return out


def infer_province(model, tiles_df):
    print(f"\nInferring {len(tiles_df)} province tiles "
          f"(batch={BATCH_INFER}, workers={INFER_WORKERS})...")
    model.eval()
    ds = FileTileDS(tiles_df.reset_index(drop=True), val_tf)
    loader = DataLoader(
        ds, batch_size=BATCH_INFER, shuffle=False,
        num_workers=INFER_WORKERS, prefetch_factor=2,
        persistent_workers=INFER_WORKERS > 0,
    )
    meta = ds.meta
    rows = []
    t0 = time.time()
    n_done = 0

    with torch.inference_mode():
        for imgs, idxs in loader:
            probs = torch.softmax(model(imgs.to(DEVICE)), dim=1).cpu().numpy()
            for j, p in zip(idxs.numpy(), probs):
                m = meta[int(j)]
                rows.append({
                    'tile_id': int(m['tile_id']),
                    'filename': m['filename'],
                    'row': int(m['row']),
                    'col': int(m['col']),
                    'utm_x': float(m['utm_x']),
                    'utm_y': float(m['utm_y']),
                    'lon': float(m['lon']),
                    'lat': float(m['lat']),
                    'prefecture': m.get('prefecture'),
                    'county': m.get('county'),
                    'prob_A': float(p[0]),
                    'prob_B': float(p[1]),
                    'prob_C': float(p[2]),
                    'prob_D': float(p[3]),
                    'pred_class': int(p.argmax()),
                    'pred_label': 'ABCD'[int(p.argmax())],
                })
            n_done += len(idxs)
            if n_done % (BATCH_INFER * 8) < BATCH_INFER:
                rate = n_done / (time.time() - t0)
                print(f"  [{n_done}/{len(ds)}] {rate:.0f} tiles/s", flush=True)

    pred = pd.DataFrame(rows)
    pred.to_csv(PRED_CSV, index=False)
    print(f"  Predictions: {len(pred)} → {PRED_CSV}  ({(time.time()-t0)/60:.1f} min)")
    print(f"  Class dist: {pred['pred_label'].value_counts().to_dict()}")
    pa = pred['prob_A']
    print(f"  P(A): mean={pa.mean():.3f}  >0.7={(pa>0.7).mean()*100:.1f}%  "
          f"0.3-0.7={((pa>=0.3)&(pa<=0.7)).mean()*100:.1f}%  <0.3={(pa<0.3).mean()*100:.1f}%")
    return pred


def plot_results(pred):
    print("\nPlotting province maps...")
    rmax, cmax = int(pred['row'].max()) + 1, int(pred['col'].max()) + 1
    pa_grid = np.full((rmax, cmax), np.nan)
    class_grid = np.full((rmax, cmax), -1, dtype=int)
    for r, c, pa, cls in zip(
        pred['row'].to_numpy(), pred['col'].to_numpy(),
        pred['prob_A'].to_numpy(), pred['pred_class'].to_numpy(),
    ):
        pa_grid[int(r), int(c)] = pa
        class_grid[int(r), int(c)] = cls

    lon0, lon1 = pred['lon'].min(), pred['lon'].max()
    lat0, lat1 = pred['lat'].min(), pred['lat'].max()
    extent = [lon0, lon1, lat0, lat1]

    fig, axes = plt.subplots(1, 2, figsize=(16, 10))
    im = axes[0].imshow(
        pa_grid, cmap=plt.cm.YlOrRd, vmin=0, vmax=1,
        extent=extent, origin='upper', interpolation='nearest', aspect='auto',
    )
    axes[0].set_title('Jiangsu Regularity Score P(A)', fontsize=13)
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    plt.colorbar(im, ax=axes[0], fraction=0.035, label='P(consolidated)')

    cmap4 = ListedColormap(COLORS)
    masked = np.ma.masked_where(class_grid < 0, class_grid)
    axes[1].imshow(
        masked, cmap=cmap4, vmin=0, vmax=3,
        extent=extent, origin='upper', interpolation='nearest', aspect='auto',
    )
    patches = [mpatches.Patch(color=COLORS[i], label=LABEL_NAMES[i]) for i in range(4)]
    axes[1].legend(handles=patches, loc='lower left', fontsize=9)
    axes[1].set_title('4-class Classification', fontsize=13)
    axes[1].set_xlabel('Longitude')

    plt.tight_layout()
    fig.savefig(FIG_PATH, dpi=200)
    plt.close()
    print(f"  Saved → {FIG_PATH}")


if __name__ == '__main__':
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged = load_labeled()
    if len(merged) < 500:
        raise SystemExit(
            f"标注太少 ({len(merged)})，等 08_jiangsu_sample_label_3p5.py 跑完再训。"
        )
    images = preload_labeled_images(merged)
    run_cv(merged, images)
    model = train_final(merged, images)
    del images  # 给推理腾内存
    tiles = inside_jiangsu_tiles()
    pred = infer_province(model, tiles)
    plot_results(pred)
    print("\nDone. 对齐响水：离散标签训分类器 → softmax P(A) 作连续规整度。")
