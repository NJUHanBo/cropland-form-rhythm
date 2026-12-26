#!/usr/bin/env python3
"""
Season-split crop-calendar metrics for the JAG revision.

The annual-maximum NDVI date used in 16_ flips between the wheat peak (May) and
the rice peak (September) in rice-wheat rotations, so its within-window SD
mixes calendar spread with which season happens to peak higher. Here each
season is treated separately: peak date and post-peak harvest date are taken
within the season window, and only pixels that actually carry a crop in that
season enter the window statistics.

  python 40_seasonal_phenology_pull.py --scale 100
  python 40_seasonal_phenology_pull.py --scale 20 --batch 40 --tiles data/huanghai_farm_tiles_correct.csv --tag huanghai
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import ee
import pandas as pd

ee.Initialize(project="ee-lamoitie")

ROOT = Path(__file__).resolve().parent
PRED = ROOT / "data/jiangsu_output/jiangsu_2km_predictions.csv"

YEAR = 2023
CLOUD = 60
ROI = ee.Geometry.Rectangle([116.2, 30.7, 121.9, 35.1])
DOYS = list(range(1, 361, 10))
# Summer-harvest season (wheat, rapeseed) and autumn-harvest season (rice, maize,
# soybean). The split at mid-June separates the two NDVI peaks of a rotation.
SEASONS = {
    "s1": [d for d in DOYS if d <= 161],
    "s2": [d for d in DOYS if 171 <= d <= 331],
}
CROP_PEAK_MIN = 0.40
CROP_AMP_MIN = 0.20
HARVEST_FRAC = 0.35


def mask_s2(img):
    scl = img.select("SCL")
    return img.updateMask(scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)))


def dekadal_ndvi() -> ee.Image:
    bands = []
    for doy in DOYS:
        start = ee.Date.fromYMD(YEAR, 1, 1).advance(doy - 1, "day")
        col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(ROI)
            .filterDate(start, start.advance(10, "day"))
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD))
            .map(mask_s2)
        )
        bands.append(col.median().normalizedDifference(["B8", "B4"]).rename(f"n{doy:03d}"))
    return ee.Image.cat(bands).clip(ROI)


def season_metrics(ndvi: ee.Image, base: ee.Image, key: str, doys: list[int]) -> ee.Image:
    """Peak date, harvest date and crop mask within one season."""
    stack = [
        ndvi.select(f"n{d:03d}").rename("ndvi").addBands(
            ee.Image.constant(d).toFloat().rename("doy")
        )
        for d in doys
    ]
    peak = ee.ImageCollection(stack).qualityMosaic("ndvi")
    peak_doy = peak.select("doy")
    peak_ndvi = peak.select("ndvi")
    amp = peak_ndvi.subtract(base)
    crop = peak_ndvi.gte(CROP_PEAK_MIN).And(amp.gte(CROP_AMP_MIN))

    # Harvest may fall just after the season window closes, so search 30 days on.
    search = [d for d in DOYS if d >= doys[0] and d <= doys[-1] + 30]
    h_thresh = base.add(amp.multiply(HARVEST_FRAC))
    harv = [
        ee.Image.constant(d).toFloat().updateMask(
            peak_doy.lt(d).And(ndvi.select(f"n{d:03d}").lte(h_thresh))
        )
        for d in search
    ]
    harvest = ee.ImageCollection(harv).min()

    return ee.Image.cat(
        [
            peak_doy.updateMask(crop).rename(f"{key}_peak_doy"),
            harvest.updateMask(crop).rename(f"{key}_harv_doy"),
            peak_ndvi.updateMask(crop).rename(f"{key}_peak_ndvi"),
            crop.rename(f"{key}_crop"),
        ]
    )


def build_image() -> ee.Image:
    ndvi = dekadal_ndvi()
    base = ndvi.reduce(ee.Reducer.percentile([10]))
    parts = [season_metrics(ndvi, base, k, v) for k, v in SEASONS.items()]
    return ee.Image.cat(parts).toFloat().clip(ROI)


def tiles_to_fc(df: pd.DataFrame) -> ee.FeatureCollection:
    feats = [
        ee.Feature(
            ee.Geometry.Point([float(r.lon), float(r.lat)]).buffer(1000).bounds(),
            {"tile_id": int(r.tile_id)},
        )
        for r in df.itertuples(index=False)
    ]
    return ee.FeatureCollection(feats)


def reduce_batch(img: ee.Image, fc: ee.FeatureCollection, scale: int):
    red = (
        ee.Reducer.mean()
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
        .combine(ee.Reducer.count(), sharedInputs=True)
    )
    return img.reduceRegions(fc, red, scale=scale, tileScale=8 if scale < 50 else 4)


def flatten(f: dict) -> dict:
    p = f["properties"]
    row = {"tile_id": p.get("tile_id")}
    for k in SEASONS:
        row[f"{k}_peak_mean"] = p.get(f"{k}_peak_doy_mean")
        row[f"{k}_peak_std"] = p.get(f"{k}_peak_doy_stdDev")
        row[f"{k}_harv_mean"] = p.get(f"{k}_harv_doy_mean")
        row[f"{k}_harv_std"] = p.get(f"{k}_harv_doy_stdDev")
        row[f"{k}_peak_ndvi"] = p.get(f"{k}_peak_ndvi_mean")
        row[f"{k}_crop_share"] = p.get(f"{k}_crop_mean")
        row[f"{k}_n"] = p.get(f"{k}_peak_doy_count")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=100)
    ap.add_argument("--batch", type=int, default=150)
    ap.add_argument("--tiles", type=str, default="")
    ap.add_argument("--tag", type=str, default="province")
    args = ap.parse_args()

    if args.tiles:
        tiles = pd.read_csv(ROOT / args.tiles)
        if "lon" not in tiles.columns:
            tiles = tiles.merge(pd.read_csv(PRED)[["tile_id", "lon", "lat"]], on="tile_id")
    else:
        pred = pd.read_csv(PRED)
        tiles = pred[pred["pred_label"].isin(["A", "B"])]
    tiles = tiles[["tile_id", "lon", "lat"]].sort_values("tile_id").reset_index(drop=True)

    ckpt = ROOT / f"data/jiangsu_phenology/batches_seasonal_{args.tag}_{args.scale}m"
    merged_path = ROOT / f"data/jiangsu_output/phenology_seasonal_{args.tag}_{args.scale}m.csv"
    ckpt.mkdir(parents=True, exist_ok=True)
    done: set[int] = set()
    for p in ckpt.glob("batch_*.csv"):
        done.update(pd.read_csv(p)["tile_id"].tolist())
    todo = tiles[~tiles.tile_id.isin(done)].reset_index(drop=True)
    print(f"tiles={len(tiles)} done={len(done)} todo={len(todo)} scale={args.scale}m", flush=True)

    img = build_image()
    n_batch = (len(todo) + args.batch - 1) // args.batch
    t_start = time.time()
    for i in range(n_batch):
        chunk = todo.iloc[i * args.batch : (i + 1) * args.batch]
        t0 = time.time()
        for attempt in range(4):
            try:
                res = reduce_batch(img, tiles_to_fc(chunk), args.scale).getInfo()
                break
            except Exception as exc:
                print(f"batch {i+1} attempt {attempt+1} failed: {exc}", flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            print(f"batch {i+1} skipped", flush=True)
            continue
        out = pd.DataFrame([flatten(f) for f in res["features"]])
        out.to_csv(ckpt / f"batch_{int(time.time())}_{i:05d}.csv", index=False)
        done_n = (i + 1) * args.batch
        eta = (time.time() - t_start) / done_n * max(len(todo) - done_n, 0) / 60
        print(f"batch {i+1}/{n_batch}: n={len(out)} {time.time()-t0:.0f}s eta={eta:.0f}min", flush=True)

    parts = [pd.read_csv(p) for p in ckpt.glob("batch_*.csv")]
    merged = pd.concat(parts, ignore_index=True).drop_duplicates("tile_id", keep="last")
    merged = tiles[["tile_id"]].merge(merged, on="tile_id", how="left")
    merged.to_csv(merged_path, index=False)
    print(f"wrote {merged_path} n={len(merged)} s2_ok={merged.s2_peak_std.notna().sum()}", flush=True)


if __name__ == "__main__":
    main()
