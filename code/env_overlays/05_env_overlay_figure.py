#!/usr/bin/env python3
"""
Clean two-indicator third-party spatial overlay analysis & publication-ready
2-panel figure for the ERL manuscript (N = 16,914 Jiangsu 2 km x 2 km windows):

  Panel a: Flood hazard exposure
           - Primary: JRC CEMS GloFAS Global River Flood Hazard v2.1 (90 m),
             100-year floodplain share (RP100_depth > 0.1 m on non-permanent-water land)
           - SI robustness: RP10/RP20/RP50 share, RP100 mean depth,
             Tellman et al. (2021, Nature) Global Flood Database (250 m, 2000-2018),
             within-county FE (94 counties, county-clustered SEs), flat plains (slope < 1.5 deg)

  Panel b: Farmland woody vegetation
           - Primary: Meta + WRI Global Canopy Height (1 m, Maxar + airborne LiDAR),
             woody canopy cover (>= 1 m) within cropland + 20 m field-margin zone
           - SI robustness: 100% non-Sentinel-2 mask (GHSL + JRC Water), mean canopy height,
             native 1.2 m calibration, within-county FE, flat plains (slope < 1.5 deg)

Outputs:
  paper_erl/results/env_overlay_summary.json
  paper_erl/results/window_env_overlay.parquet
  paper_erl/figures/fig_env_overlay.png
  paper_erl/figures/fig_env_overlay.pdf
  paper_erl/figures/fig_env_overlay.svg
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ERL_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ERL_DIR / "data"
RES_DIR = ERL_DIR / "results"
FIG_DIR = ERL_DIR / "figures"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_IN = RES_DIR / "window_env_metrics.parquet"
FLOOD_CSV = DATA_DIR / "jrc_flood_hazard_all16914.csv"

TYPE_ORDER = ["org_sync", "org_disp", "frag_sync", "frag_disp"]
TYPE_LABELS = {
    "org_sync": "Regular &\nsynchronous",
    "org_disp": "Regular &\nasynchronous",
    "frag_sync": "Fragmented &\nsynchronous",
    "frag_disp": "Fragmented &\nasynchronous",
}
TYPE_COLORS = {
    "org_sync": "#B2182B",
    "org_disp": "#EF8A62",
    "frag_sync": "#2166AC",
    "frag_disp": "#67A9CF",
}


def run_county_fe(
    df: pd.DataFrame,
    y_col: str,
    covs: list[str] | None = None,
    baseline: str = "frag_disp",
) -> dict:
    """OLS with county fixed effects and county-clustered SEs (Cameron-Miller small-sample adj.)."""
    covs = covs or []
    sub = df[["type", "county", y_col] + covs].dropna().copy()
    others = [t for t in TYPE_ORDER if t != baseline]
    X_parts = [(sub["type"] == t).astype(float).values for t in others]
    for c in covs:
        X_parts.append(sub[c].astype(float).values)
    X = np.column_stack(X_parts)
    y = sub[y_col].astype(float).values

    uniq_c, inv = np.unique(sub["county"].astype(str).values, return_inverse=True)
    X_dm = X.copy()
    y_dm = y.copy()
    for g in range(len(uniq_c)):
        idx = inv == g
        X_dm[idx] -= X_dm[idx].mean(axis=0)
        y_dm[idx] -= y_dm[idx].mean()

    XtX_inv = np.linalg.pinv(X_dm.T @ X_dm)
    beta = XtX_inv @ (X_dm.T @ y_dm)
    resid = y_dm - X_dm @ beta

    G = len(uniq_c)
    N, K = X_dm.shape
    meat = np.zeros((K, K))
    for g in range(G):
        idx = inv == g
        sg = X_dm[idx].T @ resid[idx]
        meat += np.outer(sg, sg)
    V = (G / (G - 1)) * ((N - 1) / (N - K - G)) * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.diag(V))

    names = others + covs
    out = {"n": int(N), "n_counties": int(G), "baseline": baseline, "coefs": {}, "contrasts": {}}
    for i, nm in enumerate(names):
        tval = float(beta[i] / se[i])
        out["coefs"][nm] = {
            "beta": float(beta[i]),
            "se": float(se[i]),
            "t": tval,
            "p": float(2 * stats.t.sf(abs(tval), df=G - 1)),
        }

    idx_map = {t: i for i, t in enumerate(others)}
    pairs = [
        ("org_disp - org_sync", "org_disp", "org_sync"),
        ("org_disp - frag_sync", "org_disp", "frag_sync"),
        ("org_disp - frag_disp", "org_disp", None),
        ("org_sync - frag_sync", "org_sync", "frag_sync"),
        ("org_sync - frag_disp", "org_sync", None),
        ("frag_sync - frag_disp", "frag_sync", None),
    ]
    for label, a, b in pairs:
        cvec = np.zeros(K)
        if a is not None:
            cvec[idx_map[a]] += 1.0
        if b is not None:
            cvec[idx_map[b]] -= 1.0
        diff = float(cvec @ beta)
        sdiff = float(np.sqrt(cvec @ V @ cvec))
        tval = diff / sdiff
        out["contrasts"][label] = {
            "diff": diff,
            "se": sdiff,
            "t": float(tval),
            "p": float(2 * stats.t.sf(abs(tval), df=G - 1)),
        }

    base_mean = float(sub.loc[sub["type"] == baseline, y_col].mean())
    out["adj_means"] = {baseline: base_mean, **{t: base_mean + out["coefs"][t]["beta"] for t in others}}
    return out


def make_clean_figure(df: pd.DataFrame):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#333333",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1A1A1A",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.95), dpi=300)
    x = np.arange(4)
    colors = [TYPE_COLORS[t] for t in TYPE_ORDER]
    xlabels = [TYPE_LABELS[t] for t in TYPE_ORDER]

    # --- Panel a: Flood hazard exposure (JRC GloFAS 100-yr floodplain share, %) ---
    ax = axes[0]
    means_a = [df.loc[df["type"] == t, "jrc_rp100_frac"].mean() * 100.0 for t in TYPE_ORDER]
    ci_a = [
        1.96 * df.loc[df["type"] == t, "jrc_rp100_frac"].sem() * 100.0
        for t in TYPE_ORDER
    ]

    ax.bar(
        x, means_a, width=0.58, color=colors, edgecolor="none", zorder=3
    )
    ax.errorbar(
        x, means_a, yerr=ci_a, fmt="none", ecolor="#222222",
        elinewidth=1.0, capsize=2.8, capthick=1.0, zorder=4
    )
    for i, (m, c) in enumerate(zip(means_a, ci_a)):
        ax.text(
            i, m + c + 1.8, f"{m:.1f}%",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1A1A1A"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.3, linespacing=1.18)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_ylabel("100-year floodplain share (%)", fontsize=9.2, labelpad=6)
    ax.set_ylim(0, 96)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.yaxis.grid(True, linestyle="-", linewidth=0.45, color="#E5E5E5", zorder=0)
    ax.set_axisbelow(True)
    ax.text(
        -0.15, 1.045, "a", transform=ax.transAxes,
        fontsize=12.0, fontweight="bold", va="bottom", ha="left"
    )
    ax.set_title("Flood hazard exposure", fontsize=10.2, fontweight="bold", loc="left", pad=11)

    # --- Panel b: Farmland woody vegetation (Meta-WRI woody canopy cover, %) ---
    ax = axes[1]
    means_b = [df.loc[df["type"] == t, "w1_cm"].mean() * 100.0 for t in TYPE_ORDER]
    ci_b = [
        1.96 * df.loc[df["type"] == t, "w1_cm"].sem() * 100.0
        for t in TYPE_ORDER
    ]

    ax.bar(
        x, means_b, width=0.58, color=colors, edgecolor="none", zorder=3
    )
    ax.errorbar(
        x, means_b, yerr=ci_b, fmt="none", ecolor="#222222",
        elinewidth=1.0, capsize=2.8, capthick=1.0, zorder=4
    )
    for i, (m, c) in enumerate(zip(means_b, ci_b)):
        # Keep 9.2% label cleanly below or masked against the 10% reference line
        ax.text(
            i, m + c + 0.14, f"{m:.1f}%",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1A1A1A",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88),
            zorder=5,
        )

    # Subtle 10% farmland habitat reference line
    ax.axhline(10.0, color="#666666", linestyle="--", linewidth=0.9, zorder=2)
    ax.text(
        -0.32, 10.25, "10% habitat target",
        ha="left", va="bottom", fontsize=7.8, color="#555555", style="italic"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.3, linespacing=1.18)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_ylabel("Woody canopy cover (%)", fontsize=9.2, labelpad=6)
    ax.set_ylim(0, 12.0)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.yaxis.grid(True, linestyle="-", linewidth=0.45, color="#E5E5E5", zorder=0)
    ax.set_axisbelow(True)
    ax.text(
        -0.15, 1.045, "b", transform=ax.transAxes,
        fontsize=12.0, fontweight="bold", va="bottom", ha="left"
    )
    ax.set_title("Farmland woody vegetation", fontsize=10.2, fontweight="bold", loc="left", pad=11)

    fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.17, wspace=0.28)
    for ext in ["png", "pdf", "svg"]:
        out = FIG_DIR / f"fig_env_overlay.{ext}"
        fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved clean 2-panel figure to {FIG_DIR / 'fig_env_overlay.png'} (+ pdf, svg)")


def main():
    df = pd.read_parquet(PARQUET_IN)
    fl = pd.read_csv(FLOOD_CSV)
    df = df.merge(fl, on="tile_id", how="left")
    assert len(df) == 16914

    # Report the single 100%-permanent-water window transparently
    n_na_flood = int(df["jrc_rp100_frac"].isna().sum())
    print(f"Merged N = {len(df)} windows (JRC flood valid = {len(df) - n_na_flood}, 100%-perm-water NA = {n_na_flood})")

    metrics = [
        "jrc_rp100_frac", "jrc_rp100_depth", "jrc_rp50_frac", "jrc_rp20_frac", "jrc_rp10_frac",
        "gfd_ever_frac", "gfd_event_cnt",
        "w1_cm", "w1_ghsl", "h_cm",
    ]
    print("\n=== ALL 16,914 WINDOWS: RAW MEANS BY LANDSCAPE TYPE ===")
    tbl = df.groupby("type")[metrics].mean().reindex(TYPE_ORDER)
    print(tbl.round(4).to_string())

    # Threshold summary
    below10 = {t: float((df.loc[df["type"] == t, "w1_cm"] < 0.10).mean()) for t in TYPE_ORDER}
    print("\nShare below 10% woody cover:", {k: round(v * 100, 1) for k, v in below10.items()})

    # Within-county FE checks (pure county FE + county FE with topographic/crop covariates)
    cov_candidates = [c for c in ["slope_mean", "crop_frac", "lswi_paddy", "built_frac"] if c in df.columns]
    print("Available covariates:", cov_candidates)

    fe_pure = {}
    fe_ctrl = {}
    for m in ["jrc_rp100_frac", "jrc_rp100_depth", "jrc_rp10_frac", "gfd_ever_frac", "w1_cm", "w1_ghsl"]:
        fe_pure[m] = run_county_fe(df, m, covs=[])
        if cov_candidates:
            fe_ctrl[m] = run_county_fe(df, m, covs=cov_candidates)

    print("\n=== WITHIN-COUNTY FE CONTRASTS (PURE COUNTY FE, 94 COUNTIES, CLUSTERED SE) ===")
    for m in ["jrc_rp100_frac", "jrc_rp100_depth", "gfd_ever_frac", "w1_cm", "w1_ghsl"]:
        print(f"  {m}:")
        for k, v in fe_pure[m]["contrasts"].items():
            print(f"    {k:22s}: diff={v['diff']:+.4f}, SE={v['se']:.4f}, p={v['p']:.2e}")

    # Flat-plain subsample check (slope < 1.5 deg) if slope column available
    slope_col = next((c for c in ["slope_mean", "slope", "dem_slope"] if c in df.columns), None)
    flat_check = {}
    if slope_col is not None:
        flat = df[df[slope_col] < 1.5].copy()
        print(f"\n=== FLAT PLAINS ONLY ({slope_col} < 1.5 deg, N = {len(flat)}) ===")
        print(flat.groupby("type")[["jrc_rp100_frac", "gfd_ever_frac", "w1_cm"]].mean().reindex(TYPE_ORDER).round(4).to_string())
        for m in ["jrc_rp100_frac", "gfd_ever_frac", "w1_cm"]:
            flat_check[m] = {
                "n": int(len(flat)),
                "raw_means": {t: float(flat.loc[flat["type"] == t, m].mean()) for t in TYPE_ORDER},
                "fe_pure": run_county_fe(flat, m, covs=[]),
            }

    summary = {
        "n_total": int(len(df)),
        "n_flood_valid": int(len(df) - n_na_flood),
        "n_by_type": {t: int((df["type"] == t).sum()) for t in TYPE_ORDER},
        "raw_means": {m: {t: float(df.loc[df["type"] == t, m].mean()) for t in TYPE_ORDER} for m in metrics},
        "raw_se": {m: {t: float(df.loc[df["type"] == t, m].sem()) for t in TYPE_ORDER} for m in metrics},
        "below_10pct_woody": below10,
        "fe_pure": fe_pure,
        "fe_ctrl": fe_ctrl,
        "flat_plains": flat_check,
    }
    with open(RES_DIR / "env_overlay_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    df.to_parquet(RES_DIR / "window_env_overlay.parquet", index=False)

    make_clean_figure(df)


if __name__ == "__main__":
    main()
