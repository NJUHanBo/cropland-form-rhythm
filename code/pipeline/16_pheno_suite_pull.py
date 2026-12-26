#!/usr/bin/env python3
"""
Pull an expanded phenology / ag-rhythm metric suite for the stratified A/B sample.

CPI is NOT recomputed here — join existing cpi2023 in the analysis script.

  python 16_pheno_suite_pull.py
  python 16_pheno_suite_pull.py --batch 150
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import ee
import pandas as pd

ee.Initialize(project="ee-lamoitie")

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data/jiangsu_phenology/stratified_sample_AB.csv"
OUT_DIR = ROOT / "data/jiangsu_phenology/batches_suite"
MERGED = ROOT / "data/jiangsu_output/phenology_suite_stratified.csv"

YEAR = 2023
CLOUD = 60
SCALE = 100
MIN_OK = 12
GS_MIN = 0.20
ROI = ee.Geometry.Rectangle([116.2, 30.7, 121.9, 35.1])
DOYS = list(range(1, 361, 10))


def mask_s2(img):
    scl = img.select("SCL")
    return img.updateMask(scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)))


def dekadal_ndvi():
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
        bands.append(col.median().select("B8").mask().rename(f"ok{doy:03d}"))
    return ee.Image.cat(bands).clip(ROI)


def build_suite() -> ee.Image:
    stack = dekadal_ndvi()
    nnames = [f"n{d:03d}" for d in DOYS]
    onames = [f"ok{d:03d}" for d in DOYS]
    ndvi = stack.select(nnames)
    ok = stack.select(onames)
    n_valid = ok.reduce(ee.Reducer.sum()).rename("n_valid")

    # peak via qualityMosaic
    peak_col = []
    for d in DOYS:
        peak_col.append(
            ndvi.select(f"n{d:03d}")
            .rename("ndvi")
            .addBands(ee.Image.constant(d).toFloat().rename("doy"))
        )
    peak = ee.ImageCollection(peak_col).qualityMosaic("ndvi")
    peak_doy = peak.select("doy").rename("peak_doy")
    peak_ndvi = peak.select("ndvi").rename("peak_ndvi")

    p10 = ndvi.reduce(ee.Reducer.percentile([10]))
    vmax = ndvi.reduce(ee.Reducer.max())
    amp = vmax.subtract(p10).rename("amplitude")
    thresh = p10.add(amp.multiply(0.25))

    # SOS = first dekad NDVI >= thresh; EOS = last dekad still >= thresh
    sos_imgs, eos_imgs = [], []
    for d in DOYS:
        nd = ndvi.select(f"n{d:03d}")
        above = nd.gte(thresh)
        sos_imgs.append(ee.Image.constant(d).toFloat().updateMask(above).rename("sos"))
        eos_imgs.append(ee.Image.constant(d).toFloat().updateMask(above).rename("eos"))
    sos = ee.ImageCollection(sos_imgs).min().rename("sos_doy")
    eos = ee.ImageCollection(eos_imgs).max().rename("eos_doy")
    los = eos.subtract(sos).rename("los")

    # greenup / senescence rates (NDVI units per day)
    # approx NDVI at SOS/EOS: use thresh as level crossing value
    greenup = (
        peak_ndvi.subtract(thresh)
        .divide(peak_doy.subtract(sos).max(10))
        .rename("greenup_rate")
    )
    sen = (
        peak_ndvi.subtract(thresh)
        .divide(eos.subtract(peak_doy).max(10))
        .rename("sen_rate")
    )

    # harvest proxy: first post-peak dekad with NDVI < p10 + 0.35*amp
    h_thresh = p10.add(amp.multiply(0.35))
    harv_imgs = []
    for d in DOYS:
        nd = ndvi.select(f"n{d:03d}")
        post = peak_doy.lte(d)
        drop = nd.lte(h_thresh)
        harv_imgs.append(
            ee.Image.constant(d).toFloat().updateMask(post.And(drop)).rename("harv")
        )
    harvest = ee.ImageCollection(harv_imgs).min().rename("harvest_doy")

    # double-crop index: min(spring max, summer max) / annual max
    spring = ndvi.select([f"n{d:03d}" for d in DOYS if 71 <= d <= 151]).reduce(
        ee.Reducer.max()
    )
    summer = ndvi.select([f"n{d:03d}" for d in DOYS if 161 <= d <= 271]).reduce(
        ee.Reducer.max()
    )
    double_idx = (
        spring.min(summer).divide(vmax.max(0.05)).rename("double_idx")
    )

    # pixel temporal CV across dekads
    tmean = ndvi.reduce(ee.Reducer.mean())
    tstd = ndvi.reduce(ee.Reducer.stdDev())
    tcv = tstd.divide(tmean.max(0.05)).rename("tcv")

    # growing-season mean (not CPI; descriptive only)
    gs = ndvi.select([f"n{d:03d}" for d in DOYS if 91 <= d <= 304]).reduce(
        ee.Reducer.mean()
    ).rename("ndvi_gs")

    probes = ee.Image.cat(
        [ndvi.select(f"n{d:03d}").rename(f"probe_{d}") for d in (101, 161, 221, 281)]
    )

    paddy = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(ROI)
        .filterDate(f"{YEAR}-05-15", f"{YEAR}-06-30")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD))
        .map(mask_s2)
        .median()
        .normalizedDifference(["B8", "B11"])
        .rename("paddy_lswi")
    )
    slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003").select("elevation")).rename(
        "slope"
    )

    veg = n_valid.gte(MIN_OK).And(gs.gte(GS_MIN))
    out = ee.Image.cat(
        [
            peak_doy,
            peak_ndvi,
            amp,
            sos,
            eos,
            los,
            greenup,
            sen,
            harvest,
            double_idx,
            tcv,
            gs,
            n_valid,
            probes,
            paddy,
            slope,
        ]
    )
    return out.updateMask(veg).toFloat().clip(ROI)


def tiles_to_fc(df: pd.DataFrame) -> ee.FeatureCollection:
    feats = []
    for r in df.itertuples(index=False):
        geom = ee.Geometry.Point([float(r.lon), float(r.lat)]).buffer(1000).bounds()
        feats.append(
            ee.Feature(
                geom,
                {
                    "tile_id": int(r.tile_id),
                    "county": str(r.county),
                    "prefecture": str(r.prefecture),
                    "pred_label": str(r.pred_label),
                    "prob_A": float(r.prob_A),
                    "prob_B": float(r.prob_B),
                },
            )
        )
    return ee.FeatureCollection(feats)


def reduce_batch(img, fc):
    red = (
        ee.Reducer.mean()
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
        .combine(ee.Reducer.count(), sharedInputs=True)
    )
    return img.reduceRegions(fc, red, scale=SCALE, tileScale=4)


def flatten(f: dict) -> dict:
    p = f["properties"]
    g = lambda k: p.get(k)

    def gf(*keys):
        for k in keys:
            if p.get(k) is not None:
                return p.get(k)
        return None

    row = {
        "tile_id": g("tile_id"),
        "county": g("county"),
        "prefecture": g("prefecture"),
        "pred_label": g("pred_label"),
        "prob_A": g("prob_A"),
        "prob_B": g("prob_B"),
        "peak_doy_mean": g("peak_doy_mean"),
        "peak_doy_std": g("peak_doy_stdDev"),
        "peak_ndvi_mean": g("peak_ndvi_mean"),
        "peak_ndvi_std": g("peak_ndvi_stdDev"),
        "amp_mean": g("amplitude_mean"),
        "amp_std": g("amplitude_stdDev"),
        "sos_mean": g("sos_doy_mean"),
        "sos_std": g("sos_doy_stdDev"),
        "eos_mean": g("eos_doy_mean"),
        "eos_std": g("eos_doy_stdDev"),
        "los_mean": g("los_mean"),
        "los_std": g("los_stdDev"),
        "greenup_mean": g("greenup_rate_mean"),
        "greenup_std": g("greenup_rate_stdDev"),
        "sen_mean": g("sen_rate_mean"),
        "sen_std": g("sen_rate_stdDev"),
        "harvest_mean": g("harvest_doy_mean"),
        "harvest_std": g("harvest_doy_stdDev"),
        "double_mean": g("double_idx_mean"),
        "double_std": g("double_idx_stdDev"),
        "tcv_mean": g("tcv_mean"),
        "tcv_std": g("tcv_stdDev"),
        "ndvi_gs_mean": g("ndvi_gs_mean"),
        "paddy_lswi": g("paddy_lswi_mean"),
        "slope_mean": g("slope_mean"),
        "pixel_count": g("peak_doy_count"),
    }
    probes = []
    for d in (101, 161, 221, 281):
        v = g(f"probe_{d}_stdDev")
        row[f"probe_{d}_std"] = v
        if v is not None:
            probes.append(v)
    row["ndvi_sstd_mean"] = sum(probes) / len(probes) if probes else None
    if row["amp_mean"] is not None and row["amp_std"] is not None:
        row["amp_cv"] = row["amp_std"] / max(row["amp_mean"], 0.05)
    else:
        row["amp_cv"] = None
    if row["greenup_mean"] is not None and row["greenup_std"] is not None:
        row["greenup_cv"] = row["greenup_std"] / max(abs(row["greenup_mean"]), 1e-4)
    else:
        row["greenup_cv"] = None
    if row["los_mean"] is not None and row["los_std"] is not None:
        row["los_cv"] = row["los_std"] / max(row["los_mean"], 1.0)
    else:
        row["los_cv"] = None
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=150)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    samp = pd.read_csv(SAMPLE)
    if args.limit:
        samp = samp.iloc[: args.limit].copy()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    done = set()
    for p in OUT_DIR.glob("batch_*.csv"):
        done.update(pd.read_csv(p)["tile_id"].tolist())
    todo = samp[~samp.tile_id.isin(done)].reset_index(drop=True)
    print(f"sample={len(samp)} cached={len(done)} todo={len(todo)}")

    img = build_suite()
    n_batch = (len(todo) + args.batch - 1) // args.batch
    for i in range(n_batch):
        chunk = todo.iloc[i * args.batch : (i + 1) * args.batch]
        t0 = time.time()
        try:
            res = reduce_batch(img, tiles_to_fc(chunk)).getInfo()
        except Exception as e:
            print(f"batch {i+1} fail: {e}; retry")
            time.sleep(15)
            res = reduce_batch(img, tiles_to_fc(chunk)).getInfo()
        out = pd.DataFrame([flatten(f) for f in res["features"]])
        path = OUT_DIR / f"batch_{int(time.time())}_{i:04d}.csv"
        out.to_csv(path, index=False)
        print(
            f"batch {i+1}/{n_batch}: n={len(out)} {time.time()-t0:.1f}s "
            f"harv_std null={out['harvest_std'].isna().sum()}"
        )

    parts = list(OUT_DIR.glob("batch_*.csv"))
    merged = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    merged = merged.drop_duplicates("tile_id", keep="last")
    # keep only sample ids
    merged = samp[["tile_id"]].merge(merged, on="tile_id", how="left")
    # fill label cols from sample if missing
    for c in ["county", "prefecture", "pred_label", "prob_A", "prob_B"]:
        if c not in merged.columns or merged[c].isna().any():
            merged = merged.drop(columns=[c], errors="ignore").merge(
                samp[["tile_id", c]], on="tile_id", how="left"
            )
    merged.to_csv(MERGED, index=False)
    print(f"wrote {MERGED} n={len(merged)} peak_std ok={merged.peak_doy_std.notna().sum()}")


if __name__ == "__main__":
    main()
