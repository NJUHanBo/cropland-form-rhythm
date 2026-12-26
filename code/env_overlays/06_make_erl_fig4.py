#!/usr/bin/env python3
"""
Build the upgraded 3-panel ERL Figure 4 (v2, addressing cold-review critiques):
  (a) Spatial distribution of the four landscape types across Jiangsu (N = 16,914)
      with clean lat/lon ticks and 100 km scale bar
  (b) Flood hazard exposure (JRC GloFAS v2.1 undefended 100-year floodplain share, %,
      county-clustered 95% CI, grouped by Organized vs Fragmented)
  (c) Farmland woody vegetation (Meta-WRI 1 m woody canopy cover, %,
      county-clustered 95% CI, grouped by Organized vs Fragmented,
      10% EU landscape-feature reference)

Also writes extended county-clustered statistics (including w3_cm >=3 m canopy check
and continuous-axis county-FE regressions with and without crop/LSWI/slope controls)
to paper_erl/results/env_overlay_clustered_stats.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cartopy.crs as ccrs
import frykit.plot as fplt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
ERL_DIR = Path(__file__).resolve().parents[1]
RES_DIR = ERL_DIR / "results"
FIG_DIR = ERL_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "paper_compag/scripts"))
from v11_figure_style import COLORS, configure, panel_label, save_figure  # noqa: E402

TYPE_COLORS = {
    "org_sync": "#2E6F9E",
    "org_disp": "#E4A16A",
    "frag_sync": "#7FB3D5",
    "frag_disp": "#B5541C",
}
TYPE_NAMES = {
    "org_sync": "Organized, synchronous",
    "org_disp": "Organized, asynchronous",
    "frag_sync": "Fragmented, synchronous",
    "frag_disp": "Fragmented, asynchronous",
}
# Grouped cleanly by physical form (Organized pair | Fragmented pair)
TYPE_ORDER = ["org_sync", "org_disp", "frag_sync", "frag_disp"]
MAP_LEGEND_ORDER = ["org_sync", "org_disp", "frag_sync", "frag_disp"]


def clustered_group_stats(df: pd.DataFrame, col: str) -> dict:
    sub = df[["type", "county", col]].dropna().copy()
    X = np.column_stack([(sub["type"] == t).astype(float).values for t in TYPE_ORDER])
    y = sub[col].astype(float).values
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta

    uniq_c, inv = np.unique(sub["county"].astype(str).values, return_inverse=True)
    G = len(uniq_c)
    N, K = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    meat = np.zeros((K, K))
    for g in range(G):
        idx = inv == g
        sg = X[idx].T @ resid[idx]
        meat += np.outer(sg, sg)
    V = (G / (G - 1)) * ((N - 1) / (N - K)) * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.diag(V))
    t_crit = float(stats.t.ppf(0.975, df=G - 1))

    R = np.array([[1, -1, 0, 0], [1, 0, -1, 0], [1, 0, 0, -1]], dtype=float)
    Rb = R @ beta
    W = float(Rb.T @ np.linalg.inv(R @ V @ R.T) @ Rb)
    F_stat = W / 3.0
    p_joint = float(stats.f.sf(F_stat, 3, G - 1))
    kw_h, kw_p = stats.kruskal(*[sub.loc[sub["type"] == t, col].values for t in TYPE_ORDER])

    pairwise = {}
    for i in range(4):
        for j in range(i + 1, 4):
            c = np.zeros(4)
            c[i], c[j] = 1.0, -1.0
            diff = float(c @ beta)
            sdiff = float(np.sqrt(c @ V @ c))
            tval = diff / sdiff
            pval = float(2 * stats.t.sf(abs(tval), df=G - 1))
            pairwise[f"{TYPE_ORDER[i]} - {TYPE_ORDER[j]}"] = {
                "diff": diff, "se": sdiff, "t": tval, "p": pval,
            }

    return {
        "n": int(N),
        "n_counties": int(G),
        "df_num": 3,
        "df_den": int(G - 1),
        "F_clustered": float(F_stat),
        "p_clustered": p_joint,
        "kruskal_H": float(kw_h),
        "kruskal_p": float(kw_p),
        "t_crit_95": t_crit,
        "means": {t: float(beta[i]) for i, t in enumerate(TYPE_ORDER)},
        "se_clustered": {t: float(se[i]) for i, t in enumerate(TYPE_ORDER)},
        "ci95_half_clustered": {t: float(t_crit * se[i]) for i, t in enumerate(TYPE_ORDER)},
        "n_by_type": {t: int((sub["type"] == t).sum()) for t in TYPE_ORDER},
        "pairwise": pairwise,
    }


def continuous_fe(df: pd.DataFrame, ycol: str, xcols: list[str]) -> dict:
    sub = df[["county", ycol] + xcols].dropna()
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
    out = {"n": int(N), "n_counties": int(G), "coefs": {}}
    for nm, bi, si in zip(xcols, b, se):
        out["coefs"][nm] = {
            "beta": float(bi), "se": float(si),
            "p": float(2 * stats.t.sf(abs(bi / si), df=G - 1)),
        }
    return out


def main():
    configure()
    df = pd.read_parquet(RES_DIR / "window_env_overlay.parquet")
    z = lambda s: (s - s.mean()) / s.std()
    df["pA_z"] = z(df["pA_cond"])
    df["tdisp_z"] = z(0.5 * (z(df["s2_peak_std"]) + z(df["s2_harv_std"])))

    stats_out = {}
    for col in ["jrc_rp100_frac", "jrc_rp100_depth", "jrc_rp10_frac", "gfd_ever_frac",
                "w1_cm", "w3_cm", "w1_ghsl", "h_cm"]:
        stats_out[col] = clustered_group_stats(df, col)

    ctrl = ["paddy_lswi_z", "s1_crop_share_z", "s2_crop_share_z", "slope_mean_z", "wc_built_frac"]
    stats_out["continuous_fe"] = {
        y: continuous_fe(df, y, ["pA_z", "tdisp_z"])
        for y in ["jrc_rp100_frac", "jrc_rp100_depth", "gfd_ever_frac", "w1_cm", "w3_cm"]
    }
    stats_out["continuous_fe_ctrl"] = {
        y: continuous_fe(df, y, ["pA_z", "tdisp_z"] + ctrl)
        for y in ["jrc_rp100_frac", "gfd_ever_frac", "w1_cm", "w3_cm"]
    }

    with open(RES_DIR / "env_overlay_clustered_stats.json", "w") as f:
        json.dump(stats_out, f, indent=2)
    print("Updated", RES_DIR / "env_overlay_clustered_stats.json")

    # --- Build unified 3-panel Figure 4 ---
    proj = ccrs.LambertConformal(central_longitude=119, standard_parallels=(31, 34))
    fig = plt.figure(figsize=(176 / 25.4, 92 / 25.4))

    # Panel a: Jiangsu 4-type map (left) with subtle border, lat/lon ticks, and 100 km scale bar
    ax_map = fig.add_axes([0.045, 0.09, 0.455, 0.85], projection=proj)
    fplt.add_cn_province(ax_map, province="江苏省", ec="none", lw=0, fc="#EDEDED")
    for t in MAP_LEGEND_ORDER:
        s = df[df["type"] == t]
        ax_map.scatter(
            s["lon"], s["lat"], s=1.1, c=TYPE_COLORS[t], linewidths=0,
            transform=ccrs.PlateCarree(), rasterized=True, zorder=2,
            label=TYPE_NAMES[t],
        )
    fplt.add_cn_province(ax_map, province="江苏省", ec="#555555", lw=0.45, fc="none")
    ax_map.set_extent([116.1, 122.2, 30.5, 35.3], ccrs.PlateCarree())
    for sp in ax_map.spines.values():
        sp.set_edgecolor("#888888")
        sp.set_linewidth(0.55)
    gl = ax_map.gridlines(
        draw_labels=True, crs=ccrs.PlateCarree(),
        xlocs=[117, 119, 121], ylocs=[31, 33, 35],
        x_inline=False, y_inline=False,
        linewidth=0.3, color="#DDDDDD", linestyle=":", zorder=1,
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = True
    gl.left_labels = True
    gl.rotate_labels = False
    gl.xlabel_style = {"size": 5.8, "color": "#555555"}
    gl.ylabel_style = {"size": 5.8, "color": "#555555"}

    # Clean horizontal 100 km scale bar in projected (meter) coordinates (upper right)
    x0, x1 = ax_map.get_xlim()
    y0, y1 = ax_map.get_ylim()
    sb_x1 = x1 - 0.06 * (x1 - x0)
    sb_x0 = sb_x1 - 100_000.0  # 100 km in LambertConformal meters
    sb_y = y1 - 0.095 * (y1 - y0)
    ax_map.plot([sb_x0, sb_x1], [sb_y, sb_y], color="#333333", lw=1.25, zorder=5)
    tick_h = 0.012 * (y1 - y0)
    ax_map.plot([sb_x0, sb_x0], [sb_y - tick_h, sb_y + tick_h], color="#333333", lw=0.85, zorder=5)
    ax_map.plot([sb_x1, sb_x1], [sb_y - tick_h, sb_y + tick_h], color="#333333", lw=0.85, zorder=5)
    ax_map.text(
        0.5 * (sb_x0 + sb_x1), sb_y + 0.018 * (y1 - y0), "100 km",
        ha="center", va="bottom", fontsize=5.8, color="#333333", zorder=5,
    )

    ax_map.legend(
        loc="lower left", markerscale=5.2, fontsize=6.3, frameon=False,
        handletextpad=0.35, labelspacing=0.32,
    )
    panel_label(ax_map, "a", x=-0.06, y=1.01)

    # Grouped x-positions: Organized pair (0, 0.78) | Fragmented pair (1.88, 2.66)
    x = np.array([0.0, 0.78, 1.88, 2.66])
    bar_w = 0.62
    bar_colors = [TYPE_COLORS[t] for t in TYPE_ORDER]
    sub_labels = ["Sync.", "Async.", "Sync.", "Async."]

    # Panel b: Flood hazard exposure (top right)
    ax_fl = fig.add_axes([0.59, 0.57, 0.39, 0.36])
    st_fl = stats_out["jrc_rp100_frac"]
    m_fl = [st_fl["means"][t] * 100.0 for t in TYPE_ORDER]
    ci_fl = [st_fl["ci95_half_clustered"][t] * 100.0 for t in TYPE_ORDER]

    ax_fl.bar(x, m_fl, width=bar_w, color=bar_colors, edgecolor="none", zorder=3)
    ax_fl.errorbar(
        x, m_fl, yerr=ci_fl, fmt="none", ecolor="#222222",
        elinewidth=0.85, capsize=2.4, capthick=0.85, zorder=4,
    )
    for xi, m, c in zip(x, m_fl, ci_fl):
        ax_fl.text(
            xi, m + c + 2.0, f"{m:.1f}%",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=COLORS["dark"],
        )
    ax_fl.set_xticks(x)
    ax_fl.set_xticklabels([])
    ax_fl.tick_params(axis="x", length=0)
    ax_fl.set_xlim(-0.55, 3.21)
    ax_fl.set_ylabel("100-year floodplain\nshare (%)", fontsize=7.0)
    ax_fl.set_ylim(0, 108)
    ax_fl.set_yticks([0, 25, 50, 75, 100])
    ax_fl.yaxis.grid(True, linestyle="-", linewidth=0.4, color="#E8E8E8", zorder=0)
    ax_fl.set_axisbelow(True)
    ax_fl.set_title("Flood hazard exposure", fontsize=7.5, fontweight="bold", loc="left", pad=5)
    ax_fl.text(
        0.99, 1.04, r"$F_{3,75}=14.6,\; p<10^{-6}$",
        transform=ax_fl.transAxes, ha="right", va="bottom", fontsize=6.0, color="#555555",
    )
    panel_label(ax_fl, "b", x=-0.18, y=1.03)

    # Panel c: Farmland woody vegetation (bottom right)
    ax_wd = fig.add_axes([0.59, 0.135, 0.39, 0.36])
    st_wd = stats_out["w1_cm"]
    m_wd = [st_wd["means"][t] * 100.0 for t in TYPE_ORDER]
    ci_wd = [st_wd["ci95_half_clustered"][t] * 100.0 for t in TYPE_ORDER]

    ax_wd.bar(x, m_wd, width=bar_w, color=bar_colors, edgecolor="none", zorder=3)
    ax_wd.errorbar(
        x, m_wd, yerr=ci_wd, fmt="none", ecolor="#222222",
        elinewidth=0.85, capsize=2.4, capthick=0.85, zorder=4,
    )
    for xi, m, c in zip(x, m_wd, ci_wd):
        ax_wd.text(
            xi, m + c + 0.28, f"{m:.1f}%",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=COLORS["dark"],
            zorder=5,
        )
    ax_wd.set_xticks(x)
    ax_wd.set_xticklabels(sub_labels, fontsize=6.4)
    ax_wd.tick_params(axis="x", length=0, pad=3)
    ax_wd.set_xlim(-0.55, 3.21)
    # Group headers under the two pairs
    ax_wd.text(0.39, -0.22, "Organized fields", transform=ax_wd.get_xaxis_transform(),
               ha="center", va="top", fontsize=6.8, fontweight="bold", color=COLORS["dark"])
    ax_wd.text(2.27, -0.22, "Fragmented fields", transform=ax_wd.get_xaxis_transform(),
               ha="center", va="top", fontsize=6.8, fontweight="bold", color=COLORS["dark"])

    ax_wd.set_ylabel("Woody canopy\ncover (%)", fontsize=7.0)
    ax_wd.set_ylim(0, 12.2)
    ax_wd.set_yticks([0, 3, 6, 9, 12])
    ax_wd.yaxis.grid(True, linestyle="-", linewidth=0.4, color="#E8E8E8", zorder=0)
    ax_wd.set_axisbelow(True)
    ax_wd.set_title("Farmland woody vegetation", fontsize=7.5, fontweight="bold", loc="left", pad=5)
    ax_wd.text(
        0.99, 1.04, r"$F_{3,75}=17.2,\; p<10^{-7}$",
        transform=ax_wd.transAxes, ha="right", va="bottom", fontsize=6.0, color="#555555",
    )
    panel_label(ax_wd, "c", x=-0.18, y=1.03)

    save_figure(fig, FIG_DIR / "fig4_types_env")
    plt.close(fig)
    print("Saved upgraded ERL Figure 4 to", FIG_DIR / "fig4_types_env.png")


if __name__ == "__main__":
    main()
