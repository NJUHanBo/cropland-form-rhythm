"""
江苏全省：分层随机抽 10000 张 + Gemini 3.5 Flash 标注

对齐响水 pipeline：
  2km RGB 瓦片 → Gemini 标注 (A/B/C/D) → 后续 ResNet 训 P(A) 规整度

与此前 2.5-flash 苏北串行标注隔离：结果写入独立 CSV。
3.5-flash RPD=10K，采样恰好 10000；重试最多 1 次以免超额。
"""

import os
import time
import warnings
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from pyproj import Transformer

warnings.filterwarnings('ignore')
import google.generativeai as genai

# ============================================================
# Config
# ============================================================

API_KEY = os.environ['GEMINI_API_KEY']  # set your own key
MODEL_NAME = 'gemini-3.5-flash'
N_SAMPLE = 10000
MIN_PER_COUNTY = 40
MAX_WORKERS = 12
BATCH_SIZE = 200
SAVE_EVERY = 50
SEED = 20260805

TILE_DIR = 'data/jiangsu_tiles_all'
OUT_DIR = 'data/jiangsu_output'
SAMPLE_CSV = f'{OUT_DIR}/sample_10k_province.csv'
LABEL_CSV = f'{OUT_DIR}/labels_3p5_10k.csv'
GADM = '/Users/hanbo/clawd/projects/gccm-fragmentation/gadm_china.gpkg'

PROMPT = """你是遥感影像解译专家。这是一张2km×2km的卫星RGB瓦片（中国江苏省）。
判断属于哪个景观类别：
A - 规整耕地：大块条田，地块规则整齐，方向一致，颜色均匀（如国有农场、整治过的大片耕地）
B - 细碎耕地：小地块，形状不规则，颜色斑杂，可能有零星房屋（普通农村散户耕地）
C - 建设用地：灰白色为主，建筑密集，城镇或工业区
D - 水体/养殖：深色水面、矩形鱼塘、河流、盐田
注意：如果瓦片内混合了多种类别，选占主导面积的那个。
只回答：字母,置信度(高/中/低)"""

genai.configure(api_key=API_KEY, transport='rest')
os.makedirs(OUT_DIR, exist_ok=True)

thread_local = threading.local()


def get_model():
    if not hasattr(thread_local, 'model'):
        thread_local.model = genai.GenerativeModel(MODEL_NAME)
    return thread_local.model


# ============================================================
# Phase 1: 全省分层随机采样
# ============================================================

def build_sample():
    if Path(SAMPLE_CSV).exists():
        df = pd.read_csv(SAMPLE_CSV)
        print(f"Loaded existing sample: {len(df)} → {SAMPLE_CSV}")
        return df

    print("=== Phase 1: Stratified random sample across Jiangsu ===")
    index = pd.read_csv(f'{TILE_DIR}/tile_index.csv')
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
    print(f"  Inside Jiangsu: {len(joined)} tiles / {joined['NAME_3'].nunique()} counties")

    # 每县至少 MIN_PER_COUNTY，剩余按县规模比例分配
    rng = np.random.default_rng(SEED)
    county_sizes = joined.groupby('NAME_3').size()
    n_counties = len(county_sizes)
    base = min(MIN_PER_COUNTY, int(N_SAMPLE / n_counties))
    allocated = {c: min(base, int(county_sizes[c])) for c in county_sizes.index}
    remaining = N_SAMPLE - sum(allocated.values())

    # 按剩余可抽容量加权
    capacity = {c: int(county_sizes[c]) - allocated[c] for c in county_sizes.index}
    total_cap = sum(capacity.values())
    if remaining > 0 and total_cap > 0:
        # 最大余数法
        raw = {c: remaining * capacity[c] / total_cap for c in capacity}
        floors = {c: int(raw[c]) for c in raw}
        leftover = remaining - sum(floors.values())
        frac_order = sorted(raw.keys(), key=lambda c: raw[c] - floors[c], reverse=True)
        for c in frac_order[:leftover]:
            floors[c] += 1
        for c, n in floors.items():
            allocated[c] += min(n, capacity[c])

    # 若仍不足（极小县），从大县补
    short = N_SAMPLE - sum(allocated.values())
    if short > 0:
        big = sorted(capacity.keys(), key=lambda c: capacity[c] - (allocated[c] - base), reverse=True)
        for c in big:
            can = int(county_sizes[c]) - allocated[c]
            take = min(can, short)
            allocated[c] += take
            short -= take
            if short <= 0:
                break

    samples = []
    for county, n in allocated.items():
        sub = joined[joined['NAME_3'] == county]
        take = min(n, len(sub))
        chosen = sub.sample(n=take, random_state=SEED)
        samples.append(chosen)

    sample_df = pd.concat(samples).reset_index(drop=True)
    # 若超量则再随机砍
    if len(sample_df) > N_SAMPLE:
        sample_df = sample_df.sample(n=N_SAMPLE, random_state=SEED).reset_index(drop=True)

    cols = ['tile_id', 'filename', 'utm_x', 'utm_y', 'lon', 'lat', 'NAME_2', 'NAME_3']
    sample_df = sample_df[cols].rename(columns={'NAME_2': 'prefecture', 'NAME_3': 'county'})
    sample_df.to_csv(SAMPLE_CSV, index=False)

    print(f"  Sampled: {len(sample_df)}")
    print(f"  Prefectures: {sample_df['prefecture'].nunique()} / 13")
    print(f"  Counties: {sample_df['county'].nunique()} / 78")
    print(f"  Per-prefecture:\n{sample_df.groupby('prefecture').size().sort_values(ascending=False).to_string()}")
    print(f"  Saved → {SAMPLE_CSV}")
    return sample_df


# ============================================================
# Phase 2: Gemini 3.5 标注
# ============================================================

def label_one(tile_id, filename):
    path = f'{TILE_DIR}/{filename}'
    with open(path, 'rb') as f:
        img = f.read()
    model = get_model()
    for attempt in range(2):  # 最多 1 次重试，控 RPD
        try:
            resp = model.generate_content([
                PROMPT,
                {'mime_type': 'image/png', 'data': img},
            ])
            raw = resp.text.strip() if resp.text else ''
            parts = raw.split(',')
            label = parts[0].strip().upper() if parts else None
            conf = parts[1].strip() if len(parts) > 1 else None
            if label not in ('A', 'B', 'C', 'D'):
                label = None
            return {'tile_id': tile_id, 'label': label, 'confidence': conf, 'model': MODEL_NAME}
        except Exception as e:
            msg = str(e)
            if '429' in msg or 'quota' in msg.lower():
                time.sleep(15 * (attempt + 1))
            else:
                time.sleep(2)
            if attempt == 1:
                return {
                    'tile_id': tile_id, 'label': None, 'confidence': None,
                    'model': MODEL_NAME, 'error': msg[:160],
                }
    return {'tile_id': tile_id, 'label': None, 'confidence': None, 'model': MODEL_NAME}


def run_labeling(sample_df):
    print(f"\n=== Phase 2: Label {len(sample_df)} tiles with {MODEL_NAME} ===")

    if Path(LABEL_CSV).exists():
        done = pd.read_csv(LABEL_CSV)
        done_ids = set(done['tile_id'].tolist())
        results = done.to_dict('records')
        print(f"  Resuming: {len(done_ids)} already labeled")
    else:
        done_ids = set()
        results = []

    todo = sample_df[~sample_df['tile_id'].isin(done_ids)].reset_index(drop=True)
    print(f"  To label: {len(todo)} / {len(sample_df)}")
    print(f"  Workers: {MAX_WORKERS}")

    if len(todo) == 0:
        print("  All done!")
        return pd.DataFrame(results)

    t0 = time.time()
    new_count = 0

    for batch_start in range(0, len(todo), BATCH_SIZE):
        batch = todo.iloc[batch_start:batch_start + BATCH_SIZE]
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = [
                ex.submit(label_one, int(row['tile_id']), row['filename'])
                for _, row in batch.iterrows()
            ]
            for fut in as_completed(futures):
                results.append(fut.result())
                new_count += 1
                if new_count % SAVE_EVERY == 0:
                    pd.DataFrame(results).to_csv(LABEL_CSV, index=False)
                    elapsed = time.time() - t0
                    rate = new_count / elapsed if elapsed else 0
                    eta = (len(todo) - new_count) / rate if rate else 0
                    valid_n = sum(1 for r in results if r.get('label') in list('ABCD'))
                    print(
                        f"  [{len(results):5d}/{len(sample_df)}] "
                        f"valid={valid_n}  {rate:.1f}/s  ~{eta/60:.0f}min",
                        flush=True,
                    )
        pd.DataFrame(results).to_csv(LABEL_CSV, index=False)

    labels_df = pd.DataFrame(results)
    labels_df.to_csv(LABEL_CSV, index=False)
    valid = labels_df[labels_df['label'].notna()]
    print(f"\n{'='*50}")
    print(f"Done in {(time.time()-t0)/60:.1f} min")
    print(f"Valid: {len(valid)}/{len(labels_df)} ({100*len(valid)/len(labels_df):.1f}%)")
    print(f"Distribution: {valid['label'].value_counts().to_dict()}")
    print(f"Saved → {LABEL_CSV}")
    print(f"{'='*50}")
    print("\n下一步（对齐响水）: 用成功标签训 ResNet18 → 全省推理 P(A) 规整度热力图")
    return labels_df


if __name__ == '__main__':
    sample_df = build_sample()
    run_labeling(sample_df)
