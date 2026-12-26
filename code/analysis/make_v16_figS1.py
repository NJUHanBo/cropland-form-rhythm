#!/usr/bin/env python3
"""Supplementary Fig. S1: sensitivity of boundary-density results to the gradient threshold.

Recomputes boundary density at five thresholds for every cropland window, then
(a) its county-demeaned Spearman correlation with autumn timing dispersion (20 m),
(b) its association with 2008-2012 leveling (pre-treatment controls).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper_compag/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v11_figure_style import COLORS, configure, panel_label, save_figure  # noqa: E402
import v16_analysis as V  # noqa: E402

OUT = ROOT / "data/jiangsu_output"
THRESH = [0.04, 0.05, 0.06, 0.07, 0.08]
CACHE = OUT / "jag_v16/edge_density_thresholds.csv"


def edge_densities(path: Path) -> list[float]:
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    gray = 0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2]
    gy, gx = np.gradient(gray)
    mag = np.sqrt(gx * gx + gy * gy)
    return [float((mag > t).mean()) for t in THRESH]


def main():
    w = pd.read_csv(OUT / "jag_v16/windows_s20.csv")
    if CACHE.exists():
        ed = pd.read_csv(CACHE)
    else:
        pred = pd.read_csv(OUT / "jiangsu_2km_predictions.csv")[["tile_id", "filename"]]
        t = w[["tile_id"]].merge(pred, on="tile_id")
        vals = [edge_densities(ROOT / "data/jiangsu_tiles_all" / f) for f in t.filename]
        ed = pd.DataFrame(vals, columns=[f"ed_{x}" for x in THRESH])
        ed.insert(0, "tile_id", t.tile_id.values)
        ed.to_csv(CACHE, index=False)
    d = w[["tile_id", "county", "timing_raw", "timing_adj"]].merge(ed, on="tile_id")
    rho_raw, rho_adj = [], []
    for x in THRESH:
        c = f"ed_{x}"
        z = d[c] - d.groupby("county")[c].transform("mean")
        rho_raw.append(stats.spearmanr(z, d.timing_raw)[0])
        rho_adj.append(stats.spearmanr(z, d.timing_adj)[0])

    samp = pd.read_csv(OUT / "anchor_matched_sample.csv")[["tile_id", "lev_frac", "pre_cpi", "county"]]
    ph = pd.read_csv(OUT / "phenology_province.csv")[["tile_id", "slope_mean"]]
    a = samp.merge(ed, on="tile_id").merge(ph, on="tile_id").dropna()
    cols = ["lev_frac", "pre_cpi", "slope_mean"] + [f"ed_{x}" for x in THRESH]
    a = V.county_z(a, cols)
    lev = []
    for x in THRESH:
        f = V.cluster_ols(a[f"ed_{x}_z"], a[["pre_cpi_z", "slope_mean_z", "lev_frac_z"]], a.county)
        b, se = f.params["lev_frac_z"], f.bse["lev_frac_z"]
        lev.append((b, b - 1.96 * se, b + 1.96 * se, f.pvalues["lev_frac_z"]))
    res = pd.DataFrame({"threshold": THRESH, "rho_raw": rho_raw, "rho_adj": rho_adj,
                        "lev_beta": [v[0] for v in lev], "lev_lo": [v[1] for v in lev],
                        "lev_hi": [v[2] for v in lev], "lev_p": [v[3] for v in lev]})
    res.to_csv(OUT / "jag_v16/boundary_threshold_sensitivity.csv", index=False)
    print(res.round(3).to_string(index=False))

    configure()
    fig, axes = plt.subplots(1, 2, figsize=(140 / 25.4, 55 / 25.4))
    ax = axes[0]
    ax.plot(THRESH, rho_raw, "o-", color=COLORS["timing"], ms=3.5, lw=0.9, label="Unadjusted")
    ax.plot(THRESH, rho_adj, "s-", color=COLORS["physical"], ms=3.5, lw=0.9, label="Adjusted")
    ax.axhline(0, color=COLORS["zero"], lw=0.5, ls=(0, (4, 2)))
    ax.axvline(0.06, color=COLORS["neutral_light"], lw=0.8)
    ax.set_xlabel("Gradient threshold")
    ax.set_ylabel("Spearman \u03c1 with autumn\ntiming dispersion")
    ax.legend(fontsize=6.5)
    panel_label(ax, "a", x=-0.3)
    ax = axes[1]
    ax.errorbar(THRESH, res.lev_beta, yerr=[res.lev_beta - res.lev_lo, res.lev_hi - res.lev_beta],
                fmt="o", color=COLORS["neutral"], ms=3.5, lw=0.9, capsize=2)
    ax.axhline(0, color=COLORS["zero"], lw=0.5, ls=(0, (4, 2)))
    ax.axvline(0.06, color=COLORS["neutral_light"], lw=0.8)
    ax.set_xlabel("Gradient threshold")
    ax.set_ylabel("Standardized \u03b2 of leveling\non boundary density")
    panel_label(ax, "b", x=-0.3)
    fig.tight_layout()
    save_figure(fig, ROOT / "paper_jag/figures/v16/figS1_threshold")
    plt.close(fig)


if __name__ == "__main__":
    main()
