#!/usr/bin/env python3
"""
Build a properly powered sample for the external-anchor test.

The stratified phenology sample contains only ~145 levelled tiles, so the
controlled test in 23_ could not distinguish a modest effect from zero. Here we
construct a purpose-built sample: every tile with meaningful levelling exposure,
plus never-levelled tiles matched within the same county, and compute image
geometry locally for all of them.

Steps
  1  select levelled tiles (lev_frac > 0.1) and county-matched controls
  2  compute the 8 image-geometry proxies for every selected tile
  3  write the sample so 25_ can pull greenness and phenology from GEE
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
DOSE = ROOT / "data/jiangsu_output/tile_leveling_dose.csv"
PRED = ROOT / "data/jiangsu_output/jiangsu_2km_predictions.csv"
TILES = ROOT / "data/jiangsu_tiles_all"
OUT_SAMPLE = ROOT / "data/jiangsu_output/anchor_matched_sample.csv"
OUT_GEOM = ROOT / "data/jiangsu_output/validation/geom_anchor_matched.csv"

LEV_MIN = 0.10
CONTROLS_PER_TREATED = 2
SEED = 20260809
GEOM_COLS = [
    "orient_R",
    "edge_density",
    "grain",
    "grain_std",
    "green_cv",
    "orient_ent",
    "orient_peak",
    "edge_mag",
]


def geom_proxies(path: Path) -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    gray = 0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2]
    gy, gx = np.gradient(gray)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.arctan2(gy, gx)
    mask = mag > 0.06
    if mask.sum() < 50:
        return np.zeros(8, dtype=np.float32)
    a = ang[mask]
    C, S = np.cos(2 * a).mean(), np.sin(2 * a).mean()
    R = float(np.sqrt(C * C + S * S))
    ed = float(mask.mean())
    small = Image.fromarray((gray * 255).astype(np.uint8)).resize((32, 32))
    g32 = np.asarray(small, dtype=np.float32) / 255.0
    ranges = [
        g32[i : i + 4, j : j + 4].max() - g32[i : i + 4, j : j + 4].min()
        for i in range(0, 32, 4)
        for j in range(0, 32, 4)
    ]
    grain, grain_std = float(np.mean(ranges)), float(np.std(ranges))
    g = img[..., 1]
    green_cv = float(g.std() / (g.mean() + 1e-6))
    hist, _ = np.histogram(((a + np.pi) / (2 * np.pi)), bins=12, range=(0, 1), density=True)
    hist = (hist + 1e-8) / (hist + 1e-8).sum()
    ent = float(-(hist * np.log(hist)).sum())
    peak = float(hist.max())
    return np.asarray(
        [R, ed, grain, grain_std, green_cv, ent, peak, mag.mean()], dtype=np.float32
    )


def main():
    dose = pd.read_csv(DOSE)
    pred = pd.read_csv(PRED)[["tile_id", "filename", "lon", "lat", "utm_x", "utm_y"]]
    d = dose[dose["n_px"] > 0].dropna(subset=["lev_frac", "prob_A"]).copy()

    treated = d[d["lev_frac"] > LEV_MIN].copy()
    treated["arm"] = "levelled"
    never = d[d["lev_frac"] == 0].copy()
    print(f"levelled (lev_frac>{LEV_MIN}): {len(treated):,}; never-levelled pool: {len(never):,}")

    rng = np.random.default_rng(SEED)
    picks = []
    for county, g in treated.groupby("county"):
        pool = never[never["county"] == county]
        k = min(len(pool), CONTROLS_PER_TREATED * len(g))
        if k == 0:
            continue
        idx = rng.choice(pool.index.to_numpy(), size=k, replace=False)
        picks.append(never.loc[idx])
    controls = pd.concat(picks, ignore_index=True)
    controls["arm"] = "never"
    print(f"matched controls drawn: {len(controls):,} across {controls.county.nunique()} counties")

    samp = pd.concat([treated, controls], ignore_index=True)
    samp = samp.merge(pred, on="tile_id", how="left")
    samp = samp[samp["filename"].notna()].reset_index(drop=True)
    samp.to_csv(OUT_SAMPLE, index=False)
    print(f"wrote {OUT_SAMPLE} n={len(samp):,} (levelled {int((samp.arm=='levelled').sum()):,})")

    if OUT_GEOM.exists():
        cached = pd.read_csv(OUT_GEOM)
        have = set(cached["tile_id"])
    else:
        cached, have = None, set()
    todo = samp[~samp["tile_id"].isin(have)]
    print(f"geometry to compute: {len(todo):,}")
    rows = []
    for i, r in enumerate(todo.itertuples(index=False)):
        p = TILES / r.filename
        if not p.exists():
            continue
        rows.append({"tile_id": int(r.tile_id), **dict(zip(GEOM_COLS, geom_proxies(p)))})
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(todo)}")
    new = pd.DataFrame(rows)
    out = pd.concat([cached, new], ignore_index=True) if cached is not None else new
    out = out.drop_duplicates("tile_id", keep="last")
    OUT_GEOM.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_GEOM, index=False)
    print(f"wrote {OUT_GEOM} n={len(out):,}")


if __name__ == "__main__":
    main()
