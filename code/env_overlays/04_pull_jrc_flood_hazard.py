#!/usr/bin/env python3
"""
Pull third-party flood hazard overlays for all 16,914 Jiangsu 2 km x 2 km windows:
  1. European Commission JRC CEMS GloFAS Global River Flood Hazard Maps v2.1 (90 m)
     Asset: JRC/CEMS_GLOFAS/FloodHazard/v2_1
  2. Tellman et al. (2021, Nature) Global Flood Database (250 m, 2000-2018 observed events)
     Asset: GLOBAL_FLOOD_DB/MODIS_EVENTS/V1

Outputs:
  paper_erl/data/jrc_flood_hazard_all16914.csv (exact 16,914 rows, 1-to-1 with windows_layers_s20.csv)
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import ee
import numpy as np
import pandas as pd

BASE = "/Users/hanbo/clawd/projects/landscape-consolidation-xiangshui"
OUT_DIR = f"{BASE}/paper_erl/data/jrc_flood_batches"
OUT_CSV = f"{BASE}/paper_erl/data/jrc_flood_hazard_all16914.csv"
os.makedirs(OUT_DIR, exist_ok=True)

ee.Initialize(project="ee-lamoitie")

# Load exact 16,914 windows
win = pd.read_csv(f"{BASE}/paper_jag/release/data/windows/windows_layers_s20.csv", usecols=["tile_id"])
pred = pd.read_csv(f"{BASE}/paper_jag/release/data/windows/jiangsu_2km_predictions.csv", usecols=["tile_id", "lon", "lat"])
df = win.merge(pred, on="tile_id", how="left")
assert len(df) == 16914, f"Expected 16914 windows, got {len(df)}"
assert df["lon"].notna().all() and df["lat"].notna().all(), "Missing lon/lat!"

# Build static GEE image stack
js_box = ee.Geometry.Rectangle([116.2, 30.6, 122.1, 35.3])
jrc = ee.ImageCollection("JRC/CEMS_GLOFAS/FloodHazard/v2_1").filterBounds(js_box).mosaic()
perm = jrc.select("permanent_water_class").unmask(0).eq(1)
land_mask = perm.Not()

rp100 = jrc.select("RP100_depth").unmask(0).where(perm, 0)
rp50 = jrc.select("RP50_depth").unmask(0).where(perm, 0)
rp20 = jrc.select("RP20_depth").unmask(0).where(perm, 0)
rp10 = jrc.select("RP10_depth").unmask(0).where(perm, 0)

gfd_ic = ee.ImageCollection("GLOBAL_FLOOD_DB/MODIS_EVENTS/V1").filterBounds(js_box)
gfd_ever = gfd_ic.select("flooded").max().unmask(0).where(perm, 0)
gfd_cnt = gfd_ic.select("flooded").sum().unmask(0).where(perm, 0)

# Masked on non-permanent-water land for hazard metrics, plus unmasked permanent water share
hazard_stack = ee.Image.cat([
    rp100.gt(0.1).toFloat().rename("jrc_rp100_frac"),
    rp100.rename("jrc_rp100_depth"),
    rp50.gt(0.1).toFloat().rename("jrc_rp50_frac"),
    rp20.gt(0.1).toFloat().rename("jrc_rp20_frac"),
    rp10.gt(0.1).toFloat().rename("jrc_rp10_frac"),
    gfd_ever.gt(0).toFloat().rename("gfd_ever_frac"),
    gfd_cnt.rename("gfd_event_cnt"),
]).updateMask(land_mask).addBands(perm.toFloat().rename("perm_water_frac"))

BATCH_SIZE = 750
batches = [(i, df.iloc[i : i + BATCH_SIZE].copy()) for i in range(0, len(df), BATCH_SIZE)]
HALF_LAT = 1000.0 / 111320.0


def run_batch(batch_idx: int, sub: pd.DataFrame) -> str:
    bpath = f"{OUT_DIR}/batch_{batch_idx:05d}.csv"
    if os.path.exists(bpath):
        old = pd.read_csv(bpath)
        if len(old) == len(sub):
            return f"cached batch {batch_idx} ({len(old)})"

    feats = []
    for r in sub.itertuples(index=False):
        hlon = 1000.0 / (111320.0 * np.cos(np.deg2rad(r.lat)))
        geom = ee.Geometry.Rectangle(
            [r.lon - hlon, r.lat - HALF_LAT, r.lon + hlon, r.lat + HALF_LAT],
            geodesic=False,
        )
        feats.append(ee.Feature(geom, {"tile_id": int(r.tile_id)}))
    fc = ee.FeatureCollection(feats)

    for attempt in range(4):
        try:
            res = hazard_stack.reduceRegions(
                collection=fc,
                reducer=ee.Reducer.mean(),
                scale=92.76624245578115,
                tileScale=4,
            ).getInfo()
            rows = [f["properties"] for f in res["features"]]
            out = pd.DataFrame(rows)
            out.to_csv(bpath, index=False)
            return f"done batch {batch_idx} ({len(out)} rows)"
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


t0 = time.time()
print(f"Pulling JRC GloFAS v2.1 + Tellman 2021 GFD for {len(df)} windows in {len(batches)} batches (workers=3)...")
with ThreadPoolExecutor(max_workers=3) as ex:
    futs = {ex.submit(run_batch, idx, sub): idx for idx, sub in batches}
    done_n = 0
    for fut in as_completed(futs):
        msg = fut.result()
        done_n += 1
        if done_n % 5 == 0 or done_n == len(batches):
            print(f"[{done_n}/{len(batches)}] {msg} ({time.time() - t0:.1f}s)")

parts = [pd.read_csv(f"{OUT_DIR}/batch_{idx:05d}.csv") for idx, _ in batches]
full = pd.concat(parts, ignore_index=True)
full["tile_id"] = full["tile_id"].astype(int)
full = df[["tile_id"]].merge(full, on="tile_id", how="left")

assert len(full) == 16914, f"Merged length mismatch: {len(full)}"
assert full["tile_id"].nunique() == 16914, "Duplicate tile_ids!"
na_counts = full.isna().sum().to_dict()
print("NA counts:", na_counts)
full.to_csv(OUT_CSV, index=False)
print(f"Saved {OUT_CSV} ({len(full)} rows) in {time.time() - t0:.1f}s")
