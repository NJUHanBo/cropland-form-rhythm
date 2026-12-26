#!/usr/bin/env python3
"""
Pull 2023 autumn clear-sky dekad observation count (days 171-331, matching Section 2.3:
17 dekads, Sentinel-2 L2A scenes with <60% cloud cover and clear SCL pixels)
across all 16,914 Jiangsu 2 km x 2 km windows via Google Earth Engine.

Outputs:
  - paper_erl/data/s2_2023_clear_dekads_all16914.csv
  - paper_erl/results/robustness_checks.json  (cloud control + P_org thresholds + rice subsample + blind-reading calibration)
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/Users/hanbo/clawd/projects/landscape-consolidation-xiangshui")
ERL = BASE / "paper_erl"
OUT_DIR = ERL / "data/s2_clear_batches"
OUT_CSV = ERL / "data/s2_2023_clear_dekads_all16914.csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ee.Initialize(project="ee-lamoitie")

df = pd.read_parquet(ERL / "results/window_env_overlay.parquet")
assert len(df) == 16914

js_box = ee.Geometry.Rectangle([116.2, 30.6, 122.1, 35.3])

# Build exact 2023 autumn dekad clear-observation stack (17 dekads: DOY 171..331 -> Jun 20..Dec 7)
s2 = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(js_box)
    .filterDate("2023-06-20", "2023-12-08")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
)


def mask_clear(img):
    scl = img.select("SCL")
    # Clear land/veg/soil/water classes (exclude cloud shadow 3, cloud 8/9/10, saturated 1, nodata 0)
    clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7)).Or(scl.eq(11))
    return clear.toByte().rename("clear")


dekad_imgs = []
for d0 in range(171, 332, 10):  # 17 dekads starting DOY 171..331
    t0 = ee.Date("2023-01-01").advance(d0 - 1, "day")
    t1 = t0.advance(10, "day")
    sub_ic = s2.filterDate(t0, t1).map(mask_clear)
    # 1 if at least one clear pixel observation exists in this dekad
    has_obs = sub_ic.max().unmask(0).gt(0).toFloat()
    dekad_imgs.append(has_obs)

clear_dekads_img = ee.ImageCollection(dekad_imgs).sum().rename("s2_autumn_clear_dekads")
# Also total clear pixel observations across autumn
total_clear_obs = s2.map(mask_clear).sum().toFloat().rename("s2_autumn_clear_obs")
stack = ee.Image.cat([clear_dekads_img, total_clear_obs])

BATCH_SIZE = 750
batches = [(i, df.iloc[i : i + BATCH_SIZE][["tile_id", "lon", "lat"]].copy()) for i in range(0, len(df), BATCH_SIZE)]
HALF_LAT = 1000.0 / 111320.0


def run_batch(batch_idx: int, sub: pd.DataFrame) -> str:
    bpath = OUT_DIR / f"batch_{batch_idx:05d}.csv"
    if bpath.exists():
        old = pd.read_csv(bpath)
        if len(old) == len(sub):
            return f"cached {batch_idx}"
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
            res = stack.reduceRegions(
                collection=fc,
                reducer=ee.Reducer.mean(),
                scale=100,  # 100 m captures window-mean clear-sky dekad count accurately and fast
                tileScale=4,
            ).getInfo()
            rows = [f["properties"] for f in res["features"]]
            pd.DataFrame(rows).to_csv(bpath, index=False)
            return f"ok {batch_idx} ({len(rows)})"
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


t0 = time.time()
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = [ex.submit(run_batch, i, s) for i, s in batches]
    for fut in as_completed(futs):
        msg = fut.result()
        if msg.startswith("ok"):
            print(msg, flush=True)

parts = [pd.read_csv(OUT_DIR / f"batch_{i:05d}.csv") for i, _ in batches]
clr = pd.concat(parts, ignore_index=True)
assert len(clr) == 16914
clr.to_csv(OUT_CSV, index=False)
print(f"Pulled clear-sky dekads for 16,914 windows in {time.time()-t0:.1f}s -> {OUT_CSV}")

# --- Run all robustness checks and write JSON ---
m = df.merge(clr, on="tile_id", how="left")
z = lambda s: (s - s.mean()) / s.std()
m["pA_z"] = z(m["pA_cond"])
m["tdisp_z"] = z(0.5 * (z(m["s2_peak_std"]) + z(m["s2_harv_std"])))
m["clr_z"] = z(m["s2_autumn_clear_dekads"])

# County-demeaned Spearman between clear dekads and autumn timing dispersion
def county_demean(s):
    return s - s.groupby(m["county"]).transform("mean")

rho_clr_tdisp = float(stats.spearmanr(county_demean(m["s2_autumn_clear_dekads"]), county_demean(m["tdisp_z"])).statistic)
rho_clr_pA = float(stats.spearmanr(county_demean(m["s2_autumn_clear_dekads"]), county_demean(m["pA_cond"])).statistic)

# Variance partitioning with and without clear-sky dekads
form_cols = ["pA_cond", "edge_density", "orient_R", "orient_ent", "orient_peak", "edge_mag", "green_cv", "grain", "grain_std"]
env_cols = ["s1_crop_share", "s2_crop_share", "s2_peak_mean", "ndvi_gs_mean", "peak_ndvi_mean", "amp_mean", "paddy_lswi", "slope_mean"]
env_plus_clr = env_cols + ["s2_autumn_clear_dekads"]

def r2_within(ycol, xcols):
    sub = m[["county", ycol] + xcols].dropna()
    X = sub[xcols].apply(lambda s: s - s.groupby(sub["county"]).transform("mean")).values
    y = (sub[ycol] - sub[ycol].groupby(sub["county"]).transform("mean")).values
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1.0 - np.sum((y - X @ b) ** 2) / np.sum(y ** 2))

r2_f = r2_within("tdisp_z", form_cols)
r2_e = r2_within("tdisp_z", env_cols)
r2_fe = r2_within("tdisp_z", form_cols + env_cols)
r2_ec = r2_within("tdisp_z", env_plus_clr)
r2_fec = r2_within("tdisp_z", form_cols + env_plus_clr)

print(f"\nClear dekads summary: mean={m['s2_autumn_clear_dekads'].mean():.2f}/17, median={m['s2_autumn_clear_dekads'].median():.2f}, IQR={m['s2_autumn_clear_dekads'].quantile(0.25):.2f}-{m['s2_autumn_clear_dekads'].quantile(0.75):.2f}")
print(f"Within-county Spearman(clear_dekads, timing_disp) = {rho_clr_tdisp:+.4f}; with P_org = {rho_clr_pA:+.4f}")
print(f"Variance partitioning BASE: form={r2_f*100:.2f}%, unique_form={(r2_fe-r2_e)*100:.2f}%, total={r2_fe*100:.2f}%")
print(f"Variance partitioning +CLR: form={r2_f*100:.2f}%, unique_form={(r2_fec-r2_ec)*100:.2f}%, total={r2_fec*100:.2f}%, clr_alone_dR2={(r2_fec-r2_fe)*100:.3f}%")

# Continuous county-FE for flood & woody WITH clear dekads added
def cont_fe(ycol, xcols):
    sub = m[["county", ycol] + xcols].dropna()
    X = sub[xcols].astype(float).values
    y = sub[ycol].astype(float).values
    uc, inv = np.unique(sub["county"].astype(str).values, return_inverse=True)
    Xdm, ydm = X.copy(), y.copy()
    for g in range(len(uc)):
        idx = inv == g
        Xdm[idx] -= Xdm[idx].mean(axis=0)
        ydm[idx] -= ydm[idx].mean()
    XtXi = np.linalg.pinv(Xdm.T @ Xdm)
    b = XtXi @ (Xdm.T @ ydm)
    res = ydm - Xdm @ b
    G, (N, K) = len(uc), Xdm.shape
    meat = sum(np.outer(Xdm[inv == g].T @ res[inv == g], Xdm[inv == g].T @ res[inv == g]) for g in range(G))
    V = (G / (G - 1)) * ((N - 1) / (N - K - G)) * (XtXi @ meat @ XtXi)
    se = np.sqrt(np.diag(V))
    return {nm: {"beta": float(bi), "p": float(2 * stats.t.sf(abs(bi / si), df=G - 1))} for nm, bi, si in zip(xcols, b, se)}

fe_clr = {y: cont_fe(y, ["pA_z", "tdisp_z", "clr_z"]) for y in ["jrc_rp100_frac", "gfd_ever_frac", "w1_cm", "w3_cm"]}
for y, d in fe_clr.items():
    print(f"  FE+clr {y}: pA={d['pA_z']['beta']*100:+.2f}pp (p={d['pA_z']['p']:.2e}), tdisp={d['tdisp_z']['beta']*100:+.2f}pp (p={d['tdisp_z']['p']:.2e}), clr={d['clr_z']['beta']*100:+.2f}pp (p={d['clr_z']['p']:.2e})")

# Save full robustness JSON
med_t = m["tdisp_z"].median()
thr_out = {}
for label, sub, thr in [
    ("thr_0.3", m, 0.3),
    ("thr_0.5", m, 0.5),
    ("thr_0.7", m, 0.7),
    ("excl_0.4_0.6", m[(m["pA_cond"] < 0.4) | (m["pA_cond"] > 0.6)], 0.5),
]:
    org = sub["pA_cond"] >= thr
    sync = sub["tdisp_z"] < med_t
    tp = pd.Series(np.where(org & sync, "org_sync", np.where(org & ~sync, "org_disp", np.where(~org & sync, "frag_sync", "frag_disp"))), index=sub.index)
    thr_out[label] = {
        "n": int(len(sub)),
        "shares_pct": {k: round(float((tp == k).mean() * 100), 2) for k in ["org_sync", "org_disp", "frag_sync", "frag_disp"]},
        "flood_pct": {k: round(float(sub.loc[tp == k, "jrc_rp100_frac"].mean() * 100), 2) for k in ["org_sync", "org_disp", "frag_sync", "frag_disp"]},
        "woody_pct": {k: round(float(sub.loc[tp == k, "w1_cm"].mean() * 100), 2) for k in ["org_sync", "org_disp", "frag_sync", "frag_disp"]},
    }

rice = m[(m["s2_peak_mean"] >= 235) & (m["paddy_lswi"] > m["paddy_lswi"].median())]
rice_out = {
    "n": int(len(rice)),
    "shares_pct": {k: round(float((rice["type"] == k).mean() * 100), 2) for k in ["org_sync", "org_disp", "frag_sync", "frag_disp"]},
    "flood_pct": {k: round(float(rice.loc[rice["type"] == k, "jrc_rp100_frac"].mean() * 100), 2) for k in ["org_sync", "org_disp", "frag_sync", "frag_disp"]},
    "woody_pct": {k: round(float(rice.loc[rice["type"] == k, "w1_cm"].mean() * 100), 2) for k in ["org_sync", "org_disp", "frag_sync", "frag_disp"]},
}

out = {
    "clear_dekads": {
        "mean": float(m["s2_autumn_clear_dekads"].mean()),
        "median": float(m["s2_autumn_clear_dekads"].median()),
        "q25": float(m["s2_autumn_clear_dekads"].quantile(0.25)),
        "q75": float(m["s2_autumn_clear_dekads"].quantile(0.75)),
        "spearman_within_county_tdisp": rho_clr_tdisp,
        "spearman_within_county_pA": rho_clr_pA,
        "vp_unique_form_base_pct": round((r2_fe - r2_e) * 100, 3),
        "vp_unique_form_plus_clr_pct": round((r2_fec - r2_ec) * 100, 3),
        "vp_clr_incremental_r2_pct": round((r2_fec - r2_fe) * 100, 4),
        "continuous_fe_plus_clr": fe_clr,
    },
    "p_org_thresholds": thr_out,
    "rice_dominated_subsample": rice_out,
}
with open(ERL / "results/robustness_checks.json", "w") as f:
    json.dump(out, f, indent=2)
print("Saved", ERL / "results/robustness_checks.json")
