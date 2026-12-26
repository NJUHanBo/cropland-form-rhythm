#!/usr/bin/env python3
"""Figures 2-6 of the JAG v16 manuscript from the v16 analysis outputs.

  python make_v16_figures.py --calendar s20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cartopy.crs as ccrs
import frykit.plot as fplt
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper_compag/scripts"))
from v11_figure_style import COLORS, configure, panel_label, save_figure  # noqa: E402

OUT = ROOT / "data/jiangsu_output"
RES = OUT / "jag_v16"
FIG = ROOT / "paper_jag/figures/v16"

TIMING = {"old": ["peak_doy_std", "harvest_std"], "s100": ["s2_peak_std", "s2_harv_std"],
          "s20": ["s2_peak_std", "s2_harv_std"]}
LABEL = {"peak_doy_std": "Peak timing", "harvest_std": "Post-peak timing",
         "s2_peak_std": "Peak-date SD", "s2_harv_std": "Harvest-date SD"}
# Huanghai Farm archive, 2022-2023 (Supplementary Table S1), day of year 2023
OPS = [("Wheat harvest", 159, 159), ("Rice transplanting", 161, 201),
       ("Rice heading", 253, 263), ("Rice harvest", 298, 303)]


def fig2_huanghai(kind: str):
    ts = pd.read_csv(ROOT / "data/huanghai_farm_ndvi_timeseries.csv")
    farm_ids = pd.read_csv(ROOT / "data/huanghai_farm_tiles_correct.csv")[["tile_id"]]
    scale = {"s100": 100, "s20": 20}.get(kind, 20)
    seas = pd.read_csv(OUT / f"phenology_seasonal_province_{scale}m.csv")
    old = pd.read_csv(OUT / "phenology_province.csv")
    farm = farm_ids.merge(seas, on="tile_id").merge(old, on="tile_id")
    prov = seas.merge(old, on="tile_id")
    pred = pd.read_csv(OUT / "jiangsu_2km_predictions.csv")

    fig = plt.figure(figsize=(160 / 25.4, 4.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.55, wspace=0.42)
    ax = fig.add_subplot(gs[0, :])
    m = ts.groupby("doy").ndvi_mean.agg(["mean", "std"]).reset_index().dropna()
    ax.fill_between(m.doy, m["mean"] - m["std"], m["mean"] + m["std"], color=COLORS["physical_light"], lw=0)
    ax.plot(m.doy, m["mean"], color=COLORS["dark"], lw=1.1, marker="o", ms=1.8)
    # labels sit above the plot; neighbouring wheat-harvest and transplanting labels point apart
    anchors = {"Wheat harvest": (157, "right"), "Rice transplanting": (163, "left"),
               "Rice heading": (258, "center"), "Rice harvest": (306, "left")}
    for name, a, b in OPS:
        ax.axvspan(a - 1.5, b + 1.5, color=COLORS["neutral_light"], alpha=0.8, lw=0)
        x, ha = anchors[name]
        ax.text(x, 1.02, name, ha=ha, va="bottom", fontsize=6.5,
                transform=ax.get_xaxis_transform(), color=COLORS["neutral"])
    for k, c, lab in (("s1", COLORS["timing"], "Satellite harvest date, wheat"),
                      ("s2", COLORS["visual"], "Satellite harvest date, rice")):
        ax.axvline(farm[f"{k}_harv_mean"].median(), color=c, ls="--", lw=0.9, label=lab)
    ax.legend(loc="upper left", fontsize=6.5)
    ax.set_xlim(1, 365)
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 91, 182, 274, 335])
    ax.set_xticklabels(["Jan", "Apr", "Jul", "Oct", "Dec"])
    ax.set_ylabel("NDVI")
    panel_label(ax, "a", x=-0.05)

    ax = fig.add_subplot(gs[1, 0:2])
    groups = [("Annual\nmaximum", "peak_doy_std"), ("Wheat\npeak", "s1_peak_std"),
              ("Wheat\nharvest", "s1_harv_std"), ("Rice\npeak", "s2_peak_std"),
              ("Rice\nharvest", "s2_harv_std")]
    pos = np.arange(len(groups))
    for i, (_, col) in enumerate(groups):
        for off, data, c in ((-0.18, prov[col].dropna(), COLORS["neutral"]),
                             (0.18, farm[col].dropna(), COLORS["physical"])):
            bp = ax.boxplot(data, positions=[i + off], widths=0.3, showfliers=False, patch_artist=True)
            for patch in bp["boxes"]:
                patch.set(facecolor="white", edgecolor=c, lw=0.8)
            for el in ("whiskers", "caps", "medians"):
                for line in bp[el]:
                    line.set(color=c, lw=0.8)
    ax.set_xticks(pos)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.5)
    ax.set_ylabel("Within-window SD (days)")
    ax.plot([], [], color=COLORS["neutral"], label="Provincial cropland")
    ax.plot([], [], color=COLORS["physical"], label="Huanghai Farm")
    ax.legend(loc="upper right")
    panel_label(ax, "b", x=-0.08)

    ax = fig.add_subplot(gs[1, 2])
    pred["pA_cond"] = pred.prob_A / (pred.prob_A + pred.prob_B)
    crop = pred[pred.pred_label.isin(["A", "B"])]
    fp = farm_ids.merge(pred, on="tile_id")
    edges = np.linspace(0, 1, 21)
    ax.hist(crop.pA_cond, bins=edges, color=COLORS["neutral_light"],
            weights=np.full(len(crop), 1 / len(crop)), label="Province")
    ax.hist(fp.pA_cond, bins=edges, color=COLORS["visual"], alpha=0.8,
            weights=np.full(len(fp), 1 / len(fp)), label="Farm")
    ax.set_xlabel("P(A | cropland)")
    ax.set_ylabel("Share of windows")
    ax.legend(loc="upper center")
    panel_label(ax, "c", x=-0.25)
    save_figure(fig, FIG / f"fig2_huanghai_{kind}")
    plt.close(fig)


def fig3_scatter(kind: str):
    d = pd.read_csv(RES / f"windows_{kind}.csv")
    fig, ax = plt.subplots(figsize=(80 / 25.4, 72 / 25.4))
    hb = ax.hexbin(d.edge_density_z, d.timing_adj, gridsize=40, mincnt=1, cmap="Greys", bins="log",
                   linewidths=0.1, edgecolors="white", extent=(-3.5, 3.5, -3.5, 3.5))
    ax.axvline(0, color=COLORS["zero"], lw=0.5, ls=(0, (4, 2)))
    ax.axhline(0, color=COLORS["zero"], lw=0.5, ls=(0, (4, 2)))
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_xlabel("Boundary density (county-demeaned z)")
    ax.set_ylabel("Timing dispersion (adjusted z)")
    cb = fig.colorbar(hb, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("Windows (log)")
    save_figure(fig, FIG / f"fig3_scatter_{kind}")
    plt.close(fig)


def _map_panel(ax, lon, lat, vals, cmap, norm, title, lo, hi):
    fplt.add_cn_province(ax, province="江苏省", ec="none", lw=0, fc="#EDEDED")
    sc = ax.scatter(lon, lat, c=vals, cmap=cmap, norm=norm, s=1.0, linewidths=0,
                    transform=ccrs.PlateCarree(), rasterized=True, zorder=2)
    fplt.add_cn_province(ax, province="江苏省", ec="#555555", lw=0.4, fc="none")
    ax.set_extent([116.1, 122.2, 30.5, 35.3], ccrs.PlateCarree())
    ax.set_title(title, fontsize=7, fontweight="bold", pad=3)
    cb = plt.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.06, pad=0.02, aspect=18, shrink=0.85)
    cb.ax.tick_params(labelsize=5.5, length=2, width=0.4)
    cb.ax.text(0.0, -2.4, lo, transform=cb.ax.transAxes, ha="left", va="top", fontsize=6.5, color="#555555")
    cb.ax.text(1.0, -2.4, hi, transform=cb.ax.transAxes, ha="right", va="top", fontsize=6.5, color="#555555")


def fig4_maps(kind: str):
    d = pd.read_csv(RES / f"windows_{kind}.csv")
    xy = pd.read_csv(OUT / "jiangsu_2km_predictions.csv")[["tile_id", "lon", "lat"]]
    d = d.merge(xy, on="tile_id")
    z = lambda s: (s - s.mean()) / s.std()
    t1, t2 = TIMING[kind]
    d["sync"] = -(z(d[t1]) + z(d[t2])) / 2
    d["mis"] = z(d.sync) - z(d.prob_A)
    proj = ccrs.LambertConformal(central_longitude=119, standard_parallels=(31, 34))
    fig, axes = plt.subplots(1, 3, figsize=(150 / 25.4, 58 / 25.4), subplot_kw={"projection": proj})
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.12, top=0.90, wspace=0.05)
    seq = lambda c: mcolors.LinearSegmentedColormap.from_list("s", ["#FFFFFF", c], N=256)
    _map_panel(axes[0], d.lon, d.lat, d.prob_A, seq(COLORS["visual"]), mcolors.Normalize(0, 1),
               "(a) Visual phenotype P(A)", "Low P(A)", "High P(A)")
    lo, hi = np.percentile(d.sync, [2, 98])
    _map_panel(axes[1], d.lon, d.lat, d.sync, seq(COLORS["timing"]), mcolors.Normalize(lo, hi),
               "(b) Timing synchrony", "Dispersed", "Synchronized")
    v = np.percentile(np.abs(d.mis), 95)
    _map_panel(axes[2], d.lon, d.lat, d.mis, plt.cm.RdBu, mcolors.TwoSlopeNorm(-v, 0, v),
               "(c) Layer disagreement", "P(A) higher", "Synchrony higher")
    save_figure(fig, FIG / f"fig4_maps_{kind}")
    plt.close(fig)
    d[["tile_id", "prefecture", "prob_A", "sync", "mis"]].to_csv(RES / f"map_layers_{kind}.csv", index=False)


def fig5_nested(kind: str):
    n = pd.read_csv(RES / f"nested_{kind}.csv")
    n = n[n.weights == "none"]
    outs = TIMING[kind]
    fig, axes = plt.subplots(1, 2, figsize=(150 / 25.4, 55 / 25.4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    models = ["M1", "M2", "M3"]
    names = {"M1": "Geometry", "M2": "+ greenness,\nenvironment,\ncalendar", "M3": "+ composition"}
    for j, (o, c, mk) in enumerate(zip(outs, (COLORS["timing"], COLORS["physical"]), ("o", "s"))):
        sub = n[n.outcome == o].set_index("model").loc[models]
        y = np.arange(len(models)) + (j - 0.5) * 0.25
        ax.errorbar(sub.beta, y, xerr=1.96 * sub.se, fmt=mk, color=c, ms=3.5, lw=0.8, capsize=2, label=LABEL[o])
    ax.axvline(0, color=COLORS["zero"], lw=0.6, ls=(0, (4, 2)))
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([names[m] for m in models], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized \u03b2 of P(A)")
    ax.legend(loc="lower right", fontsize=6.5)
    panel_label(ax, "a", x=-0.35)
    ax = axes[1]
    full = n[n.model == "M3"].set_index("outcome").loc[outs]
    y = np.arange(len(outs))
    ax.barh(y, full.r2_controls, color=COLORS["neutral_light"], label="Controls")
    ax.barh(y, full.dR2, left=full.r2_controls, color=COLORS["visual"], label="P(A)")
    for yi, (r2, dr2) in enumerate(zip(full.r2_controls, full.dR2)):
        ax.text(r2 + dr2 + 0.01, yi, f"\u0394R\u00b2 = {dr2:.3f}", va="center", fontsize=6.5, color=COLORS["visual"])
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[o] for o in outs], fontsize=6.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Explained variance (R\u00b2)")
    ax.legend(loc="lower right", fontsize=6.5)
    panel_label(ax, "b", x=-0.35)
    save_figure(fig, FIG / f"fig5_nested_{kind}")
    plt.close(fig)


def fig6_leveling(kind: str):
    lv = pd.read_csv(RES / f"leveling_{kind}.csv")
    lv = lv[lv.spec == "pre_treatment"]
    order = ["prob_A", "amp_cv", "edge_density", *TIMING[kind]]
    names = {"prob_A": "P(A)", "amp_cv": "Canopy\nnon-uniformity", "edge_density": "Boundary\ndensity",
             **{k: v.replace(" ", "\n", 1) for k, v in LABEL.items()}}
    sub = lv.set_index("outcome").loc[order]
    fig, ax = plt.subplots(figsize=(85 / 25.4, 70 / 25.4))
    y = np.arange(len(order))
    for yi, (b, lo, hi, p) in enumerate(zip(sub.beta, sub.lo, sub.hi, sub.p)):
        c = COLORS["visual"] if p < 0.05 else COLORS["neutral"]
        ax.plot([lo, hi], [yi, yi], color=COLORS["neutral"], lw=0.9)
        ax.plot(b, yi, "o", color=c, ms=4.5)
    ax.axvline(0, color=COLORS["zero"], lw=0.6, ls=(0, (4, 2)))
    ax.set_yticks(y)
    ax.set_yticklabels([names[o] for o in order], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized \u03b2 of 2008\u20132012 leveling")
    ax.text(0.0, -0.22, f"n = {int(sub.n.iloc[0]):,}; {int(sub.counties.iloc[0])} counties",
            transform=ax.transAxes, fontsize=6.5, style="italic", color=COLORS["dark"])
    save_figure(fig, FIG / f"fig6_leveling_{kind}")
    plt.close(fig)


TYPE_COLORS = {"org_sync": "#2E6F9E", "frag_sync": "#7FB3D5", "org_disp": "#E4A16A", "frag_disp": "#B5541C"}
TYPE_NAMES = {"org_sync": "Organized, synchronized", "frag_sync": "Fragmented, synchronized",
              "org_disp": "Organized, dispersed", "frag_disp": "Fragmented, dispersed"}
TYPE_ORDER = ["org_sync", "frag_sync", "org_disp", "frag_disp"]


def fig3_relation(kind: str):
    d = pd.read_csv(RES / f"windows_{kind}.csv")
    import json
    vp = json.loads((RES / f"summary_{kind}.json").read_text())["distinctness"]["variance_partition"]
    fig, axes = plt.subplots(1, 2, figsize=(130 / 25.4, 62 / 25.4), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(wspace=0.55)
    ax = axes[0]
    hb = ax.hexbin(d.pA_cond_z, d.timing_raw, gridsize=40, mincnt=1, cmap="Greys", bins="log",
                   linewidths=0.1, edgecolors="white", extent=(-2.5, 2.5, -3, 3.5))
    ax.axvline(0, color=COLORS["zero"], lw=0.5, ls=(0, (4, 2)))
    ax.axhline(0, color=COLORS["zero"], lw=0.5, ls=(0, (4, 2)))
    ax.set_xlabel("Visual phenotype P(A | cropland)\n(county-demeaned z)")
    ax.set_ylabel("Autumn timing dispersion\n(county-demeaned z)")
    cb = fig.colorbar(hb, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("Windows (log)")
    panel_label(ax, "a", x=-0.28)
    ax = axes[1]
    parts = [("form_unique", "Field form only", COLORS["visual"]),
             ("shared", "Shared", COLORS["visual_light"]),
             ("other_unique", "Composition and\nenvironment only", COLORS["neutral"]),
             ("unexplained", "Unexplained", "#EEEEEE")]
    bottom = 0.0
    for key, lab, c in parts:
        v = vp[key]
        ax.bar(0, v, bottom=bottom, width=0.55, color=c, edgecolor="white", lw=0.6)
        ax.text(0.36, bottom + v / 2, f"{lab.replace(chr(10), ' ')}: {v:.0%}", ha="left", va="center",
                fontsize=6.5, color=COLORS["dark"])
        bottom += v
    ax.set_xlim(-0.4, 1.9)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("Share of variance in\nautumn timing dispersion")
    panel_label(ax, "b", x=-0.6)
    save_figure(fig, FIG / f"fig3_relation_{kind}")
    plt.close(fig)


def fig4_types(kind: str):
    d = pd.read_csv(RES / f"windows_{kind}.csv")
    xy = pd.read_csv(OUT / "jiangsu_2km_predictions.csv")[["tile_id", "lon", "lat"]]
    d = d.merge(xy, on="tile_id")
    proj = ccrs.LambertConformal(central_longitude=119, standard_parallels=(31, 34))
    fig = plt.figure(figsize=(160 / 25.4, 78 / 25.4))
    ax = fig.add_axes([0.0, 0.08, 0.5, 0.88], projection=proj)
    fplt.add_cn_province(ax, province="江苏省", ec="none", lw=0, fc="#EDEDED")
    for t in TYPE_ORDER:
        s = d[d.type == t]
        ax.scatter(s.lon, s.lat, s=1.0, c=TYPE_COLORS[t], linewidths=0, transform=ccrs.PlateCarree(),
                   rasterized=True, zorder=2, label=TYPE_NAMES[t])
    fplt.add_cn_province(ax, province="江苏省", ec="#555555", lw=0.4, fc="none")
    ax.set_extent([116.1, 122.2, 30.5, 35.3], ccrs.PlateCarree())
    ax.legend(loc="lower left", markerscale=6, fontsize=6.5, frameon=False, handletextpad=0.3)
    panel_label(ax, "a", x=0.0, y=1.0)
    ax = fig.add_axes([0.6, 0.12, 0.38, 0.82])
    share = d.groupby("prefecture").type.value_counts(normalize=True).unstack().fillna(0)[TYPE_ORDER]
    share = share.sort_values(["org_sync", "frag_sync"], ascending=True)
    left = np.zeros(len(share))
    for t in TYPE_ORDER:
        ax.barh(share.index, share[t], left=left, color=TYPE_COLORS[t], edgecolor="white", lw=0.4)
        left += share[t].to_numpy()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of cropland windows")
    ax.tick_params(axis="y", labelsize=6)
    panel_label(ax, "b", x=-0.25, y=1.03)
    save_figure(fig, FIG / f"fig4_types_{kind}")
    plt.close(fig)


def fig5_consolidation(kind: str):
    lv = pd.read_csv(RES / f"leveling_{kind}.csv")
    lv = lv[lv.spec == "pre_treatment"].set_index("outcome")
    dose = pd.read_csv(RES / f"leveling_dose_{kind}.csv")
    types = pd.read_csv(RES / f"leveling_types_{kind}.csv", index_col=0)
    fig = plt.figure(figsize=(160 / 25.4, 68 / 25.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.55)
    ax = fig.add_subplot(gs[0])
    order = ["pA_cond", "amp_cv", "edge_density", "s2_peak_std", "s2_harv_std", "s1_peak_std", "s1_harv_std"]
    names = ["P(A | cropland)", "Canopy non-uniformity", "Boundary density", "Autumn peak-date SD",
             "Autumn harvest-date SD", "Summer peak-date SD", "Summer harvest-date SD"]
    for yi, o in enumerate(order):
        r = lv.loc[o]
        c = COLORS["visual"] if r.p < 0.05 else COLORS["neutral"]
        ax.plot([r.lo, r.hi], [yi, yi], color=COLORS["neutral"], lw=0.9)
        ax.plot(r.beta, yi, "o", color=c, ms=4)
    ax.axvline(0, color=COLORS["zero"], lw=0.6, ls=(0, (4, 2)))
    ax.axhline(2.5, color=COLORS["neutral_light"], lw=0.5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(names, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized \u03b2 of leveling")
    panel_label(ax, "a", x=-0.85)
    ax = fig.add_subplot(gs[1])
    bins = ["0", "0-0.3", "0.3-0.6", "0.6-1"]
    for o, c, mk, lab in (("s2_peak_std", COLORS["timing"], "o", "Peak date"),
                          ("s2_harv_std", COLORS["physical"], "s", "Harvest date")):
        s = dose[dose.outcome == o].set_index("bin").loc[bins]
        ax.errorbar(range(4), s["mean"], yerr=1.96 * s["se"], color=c, marker=mk, ms=3.5, lw=0.9,
                    capsize=2, label=lab)
    ax.axhline(0, color=COLORS["zero"], lw=0.5, ls=(0, (4, 2)))
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0", "0\u20130.3", "0.3\u20130.6", "0.6\u20131"], fontsize=6.5, rotation=35, ha="right")
    ax.set_xlabel("Leveled share of window")
    ax.set_ylabel("Autumn SD vs county mean (days)")
    ax.legend(fontsize=6.5, loc="lower left")
    panel_label(ax, "b", x=-0.35)
    ax = fig.add_subplot(gs[2])
    types = types.loc[[b for b in bins if b in types.index], TYPE_ORDER]
    bottom = np.zeros(len(types))
    for t in TYPE_ORDER:
        ax.bar(range(len(types)), types[t], bottom=bottom, color=TYPE_COLORS[t], edgecolor="white", lw=0.4,
               label=TYPE_NAMES[t])
        bottom += types[t].to_numpy()
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels(["0", "0\u20130.3", "0.3\u20130.6", "0.6\u20131"], fontsize=6.5, rotation=35, ha="right")
    ax.set_xlabel("Leveled share of window")
    ax.set_ylabel("Share of windows")
    ax.set_ylim(0, 1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TYPE_COLORS[t]) for t in TYPE_ORDER]
    fig.legend(handles, [TYPE_NAMES[t] for t in TYPE_ORDER], fontsize=6.5, loc="lower center",
               bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False)
    panel_label(ax, "c", x=-0.35)
    save_figure(fig, FIG / f"fig5_consolidation_{kind}")
    plt.close(fig)


def figS_scale():
    a = pd.read_csv(OUT / "phenology_seasonal_province_100m.csv")
    b = pd.read_csv(OUT / "phenology_seasonal_province_20m.csv")
    m = a.merge(b, on="tile_id", suffixes=("_100", "_20"))
    m = m[(m.s2_n_20 >= 500) & (m.s2_n_100 >= 20)].dropna(
        subset=[c + s for c in ("s2_peak_std", "s2_harv_std") for s in ("_100", "_20")])
    fig, axes = plt.subplots(1, 2, figsize=(140 / 25.4, 62 / 25.4))
    for ax, col, lab in zip(axes, ["s2_peak_std", "s2_harv_std"], ["Autumn peak-date SD", "Autumn harvest-date SD"]):
        ax.hexbin(m[col + "_100"], m[col + "_20"], gridsize=40, mincnt=1, cmap="Greys", bins="log",
                  extent=(0, 60, 0, 60))
        ax.plot([0, 60], [0, 60], color=COLORS["timing"], lw=0.7, ls="--")
        from scipy import stats
        r = stats.spearmanr(m[col + "_100"], m[col + "_20"])[0]
        ax.set_title(f"{lab} (days); \u03c1 = {r:.2f}", fontsize=6.5)
        ax.set_xlabel("100 m")
        ax.set_ylabel("20 m")
    fig.tight_layout()
    save_figure(fig, FIG / "figS3_scale")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calendar", choices=["old", "s100", "s20"], default="s20")
    args = ap.parse_args()
    configure()
    FIG.mkdir(parents=True, exist_ok=True)
    fig2_huanghai(args.calendar)
    fig3_relation(args.calendar)
    fig4_types(args.calendar)
    fig5_consolidation(args.calendar)
    figS_scale()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
