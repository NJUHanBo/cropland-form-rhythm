#!/usr/bin/env python3
"""All statistics for the JAG v16 manuscript, from one place.

  python v16_analysis.py --calendar old     # annual-maximum metrics (v15)
  python v16_analysis.py --calendar s100    # season-split metrics, 100 m
  python v16_analysis.py --calendar s20     # season-split metrics, 20 m

Design choices that answer the third review:
  * distinctness and nested models use every cropland window (n ~ 16,900), with
    inverse county-size weights as a sensitivity check; the 1,102-window
    stratified sample is kept only as a robustness check;
  * the leveling models condition on pre-treatment covariates only (CPI_pre,
    slope, county fixed effects); conditioning on 2023 geometry is reported
    separately as an incremental-validity check for P(A);
  * the season-split calendar uses the autumn-harvest season (rice, maize,
    soybean) as the main calendar layer and the summer-harvest season as a check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/jiangsu_output"
RES = OUT / "jag_v16"
RES.mkdir(parents=True, exist_ok=True)

GEOM = ["orient_R", "edge_density", "grain", "grain_std", "green_cv", "orient_ent", "orient_peak", "edge_mag"]
GREEN = ["ndvi_gs_mean", "peak_ndvi_mean", "amp_mean"]
ENV = ["paddy_lswi", "slope_mean"]
RNG = np.random.default_rng(20261024)


# ------------------------------------------------------------------ data

def calendar_table(kind: str) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Return calendar metrics plus (timing, composition, mean-calendar) column names."""
    ph = pd.read_csv(OUT / "phenology_province.csv")
    if kind == "old":
        timing = ["peak_doy_std", "harvest_std"]
        comp = ["double_mean", "double_std", "los_std", "sos_std", "los_mean", "eos_std"]
        cal = ["peak_doy_mean"]
        return ph, timing, comp, cal
    scale = {"s100": 100, "s20": 20}[kind]
    s = pd.read_csv(OUT / f"phenology_seasonal_province_{scale}m.csv")
    # a seasonal SD needs enough cropped pixels: at least 5% of the window
    min_px = int(0.05 * (2000 / scale) ** 2)
    for k in ("s1", "s2"):
        few = s[f"{k}_n"] < min_px
        s.loc[few, [f"{k}_peak_std", f"{k}_harv_std", f"{k}_peak_mean", f"{k}_harv_mean"]] = np.nan
    d = ph.merge(s, on="tile_id", how="left")
    timing = ["s2_peak_std", "s2_harv_std"]
    comp = ["s1_crop_share", "s2_crop_share"]
    cal = ["s2_peak_mean"]
    return d, timing, comp, cal


def county_z(df: pd.DataFrame, cols: list[str], weights: str | None = None) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        r = out[c] - out.groupby("county")[c].transform("mean")
        out[c + "_z"] = (r - r.mean()) / r.std()
    return out


def wrank_corr(x, y, w=None):
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    if w is None:
        return float(np.corrcoef(rx, ry)[0, 1])
    mx, my = np.average(rx, weights=w), np.average(ry, weights=w)
    cov = np.average((rx - mx) * (ry - my), weights=w)
    return float(cov / np.sqrt(np.average((rx - mx) ** 2, weights=w) * np.average((ry - my) ** 2, weights=w)))


def boot_ci(x, y, B=1000):
    n = len(x)
    vals = [stats.spearmanr(x[i], y[i])[0] for i in (RNG.integers(0, n, n) for _ in range(B))]
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def cluster_ols(y, X, groups, w=None):
    Xc = sm.add_constant(X)
    model = sm.WLS(y, Xc, weights=w) if w is not None else sm.OLS(y, Xc)
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups})


# --------------------------------------------------------------- analyses

FORM = "pA_cond"   # P(A | cropland) = P(A) / [P(A) + P(B)], the main form score


def distinctness(kind: str) -> dict:
    cal_df, timing, comp, cal = calendar_table(kind)
    g = pd.read_csv(OUT / "jag_checks/geom_province.csv")
    d = cal_df.merge(g, on="tile_id")
    need = ["prob_A", "prob_B", "amp_cv", *GEOM, *GREEN, *ENV, *comp, *cal, *timing]
    d = d.dropna(subset=need + ["county"]).copy()
    d["pA_cond"] = d.prob_A / (d.prob_A + d.prob_B)
    need = need + ["pA_cond"]
    d = county_z(d, need)
    d["w"] = 1.0 / d.groupby("county").tile_id.transform("size")

    d["timing_raw"] = d[[t + "_z" for t in timing]].mean(axis=1)
    ctrl = [c + "_z" for c in GREEN + ENV + comp + cal]
    for t in timing:
        res = sm.OLS(d[t + "_z"], sm.add_constant(d[ctrl])).fit().resid
        d[t + "_adj"] = res / res.std()
    d["timing_adj"] = d[[t + "_adj" for t in timing]].mean(axis=1)

    out = {"n": int(len(d)), "counties": int(d.county.nunique())}
    pairs = {
        "boundary~timing_raw": ("edge_density_z", "timing_raw"),
        "boundary~timing_adj": ("edge_density_z", "timing_adj"),
        "boundary~" + timing[0]: ("edge_density_z", timing[0] + "_z"),
        "boundary~" + timing[1]: ("edge_density_z", timing[1] + "_z"),
        "ampcv~boundary": ("amp_cv_z", "edge_density_z"),
        "ampcv~timing_raw": ("amp_cv_z", "timing_raw"),
        "ampcv~timing_adj": ("amp_cv_z", "timing_adj"),
        "ampcv~PA": ("amp_cv_z", FORM + "_z"),
        "PA~timing_raw": (FORM + "_z", "timing_raw"),
        "PA~timing_adj": (FORM + "_z", "timing_adj"),
        "PAraw~timing_raw": ("prob_A_z", "timing_raw"),
        "PA~boundary": (FORM + "_z", "edge_density_z"),
    }
    for name, (a, b) in pairs.items():
        x, y = d[a].to_numpy(), d[b].to_numpy()
        r, p = stats.spearmanr(x, y)
        out[name] = {"rho": float(r), "ci": boot_ci(x, y, 500), "p": float(p),
                     "rho_county_weighted": wrank_corr(x, y, d.w.to_numpy())}

    # nested models: timing ~ P(A) + controls
    M1 = [c + "_z" for c in GEOM]
    M2 = M1 + [c + "_z" for c in GREEN + ENV + cal]
    M3 = M2 + [c + "_z" for c in comp]
    nested = []
    for wt in (None, "county"):
        w = d.w if wt else None
        for t in timing:
            for name, X in (("M0", []), ("M1", M1), ("M2", M2), ("M3", M3)):
                full = cluster_ols(d[t + "_z"], d[X + [FORM + "_z"]], d.county, w)
                if X:
                    red = (sm.WLS(d[t + "_z"], sm.add_constant(d[X]), weights=w) if w is not None
                           else sm.OLS(d[t + "_z"], sm.add_constant(d[X]))).fit()
                    r2c = float(red.rsquared)
                else:
                    r2c = 0.0
                nested.append({"weights": wt or "none", "outcome": t, "model": name,
                               "beta": float(full.params[FORM + "_z"]), "se": float(full.bse[FORM + "_z"]),
                               "p": float(full.pvalues[FORM + "_z"]), "r2_controls": r2c,
                               "dR2": float(full.rsquared - r2c)})
    # variance decomposition of the calendar layer (timing_raw)
    y = d.timing_raw
    r2 = lambda X: float(sm.OLS(y, sm.add_constant(d[X])).fit().rsquared)
    formX = [FORM + "_z"] + M1
    otherX = [c + "_z" for c in GREEN + ENV + comp + cal]
    r_form, r_other, r_all = r2(formX), r2(otherX), r2(formX + otherX)
    out["variance_partition"] = {"form_only": r_form, "other_only": r_other, "all": r_all,
                                 "form_unique": r_all - r_other, "other_unique": r_all - r_form,
                                 "shared": r_form + r_other - r_all, "unexplained": 1 - r_all}
    pd.DataFrame(nested).to_csv(RES / f"nested_{kind}.csv", index=False)
    out["nested"] = nested

    # stratified 1,102-window robustness check (same tiles as v15)
    strat = pd.read_csv(OUT / "validation/geom_proxy_stratified.csv")[["tile_id"]]
    s = d.merge(strat, on="tile_id")
    x, y = s.edge_density_z.to_numpy(), s.timing_adj.to_numpy()
    out["stratified_subsample"] = {"n": int(len(s)), "rho_adj": float(stats.spearmanr(x, y)[0]),
                                   "ci": boot_ci(x, y, 500)}

    # four-type typology on province-wide (not county-demeaned) layers
    z = lambda v: (v - v.mean()) / v.std()
    d["disp"] = (z(d[timing[0]]) + z(d[timing[1]])) / 2
    frag = d[FORM] < 0.5
    sync = d.disp < d.disp.median()
    d["type"] = np.select([~frag & sync, frag & ~sync, frag & sync], ["org_sync", "frag_disp", "frag_sync"],
                          default="org_disp")
    typ = {"shares": d.type.value_counts(normalize=True).round(4).to_dict(),
           "frag_sync_of_fragmented": float((frag & sync).sum() / frag.sum()),
           "sync_of_organized": float((~frag & sync).sum() / (~frag).sum()),
           "by_prefecture": d.groupby("prefecture").type.value_counts(normalize=True).unstack().round(3).to_dict()}
    # tercile sensitivity: top/bottom thirds only
    lo, hi = d.disp.quantile([1 / 3, 2 / 3])
    t3 = d[(d.disp <= lo) | (d.disp >= hi)]
    typ["tercile_frag_sync_of_fragmented"] = float(((t3[FORM] < 0.5) & (t3.disp <= lo)).sum() / (t3[FORM] < 0.5).sum())
    out["typology"] = typ
    d.to_csv(RES / f"windows_{kind}.csv", index=False)
    return out


def leveling(kind: str) -> list[dict]:
    cal_df, timing, comp, cal = calendar_table(kind)
    samp = pd.read_csv(OUT / "anchor_matched_sample.csv")[["tile_id", "lev_frac", "pre_cpi", "county"]]
    geom = pd.read_csv(OUT / "validation/geom_anchor_matched.csv")
    d = samp.merge(geom, on="tile_id").merge(
        cal_df.drop(columns=["county"], errors="ignore"), on="tile_id", how="left")
    d["pA_cond"] = d.prob_A / (d.prob_A + d.prob_B)
    season1 = [t.replace("s2_", "s1_") for t in timing] if kind != "old" else []
    outcomes = ["pA_cond", "prob_A", "amp_cv", "edge_density", *timing, *season1]
    need = ["lev_frac", "pre_cpi", "slope_mean", *outcomes, *GEOM]
    d = d.dropna(subset=need + ["county"]).copy()
    d = county_z(d, need)
    rows = []
    specs = {
        "pre_treatment": ["pre_cpi_z", "slope_mean_z"],
        "pre_treatment_plus_geometry": ["pre_cpi_z", "slope_mean_z"] + [c + "_z" for c in GEOM],
    }
    # dose response of the calendar layer (county-demeaned raw SD, days)
    bins = pd.cut(d.lev_frac, [-0.01, 0, 0.3, 0.6, 1.0], labels=["0", "0-0.3", "0.3-0.6", "0.6-1"])
    dose = []
    for o in [*timing, "pA_cond", "amp_cv"]:
        dm = d[o] - d.groupby("county")[o].transform("mean")
        for b, g in dm.groupby(bins, observed=True):
            dose.append({"outcome": o, "bin": str(b), "mean": float(g.mean()),
                         "se": float(g.std() / np.sqrt(len(g))), "n": int(len(g))})
    pd.DataFrame(dose).to_csv(RES / f"leveling_dose_{kind}.csv", index=False)
    if kind != "old":
        w = pd.read_csv(RES / f"windows_{kind}.csv", usecols=["tile_id", "type"])
        t = d[["tile_id", "lev_frac", "county"]].merge(w, on="tile_id")
        t["bin"] = pd.cut(t.lev_frac, [-0.01, 0, 0.3, 0.6, 1.0], labels=["0", "0-0.3", "0.3-0.6", "0.6-1"])
        pd.crosstab(t.bin, t.type, normalize="index").to_csv(RES / f"leveling_types_{kind}.csv")
    for spec, X in specs.items():
        for o in outcomes:
            Xs = [c for c in X if c != o + "_z"]
            if spec != "pre_treatment" and o not in ("prob_A", "pA_cond"):
                continue
            f = cluster_ols(d[o + "_z"], d[Xs + ["lev_frac_z"]], d.county)
            b, se = float(f.params["lev_frac_z"]), float(f.bse["lev_frac_z"])
            rows.append({"spec": spec, "outcome": o, "beta": b, "se": se, "lo": b - 1.96 * se,
                         "hi": b + 1.96 * se, "p": float(f.pvalues["lev_frac_z"]),
                         "n": int(len(d)), "counties": int(d.county.nunique())})
    pd.DataFrame(rows).to_csv(RES / f"leveling_{kind}.csv", index=False)
    return rows


def huanghai(kind: str) -> dict:
    cal_df, timing, _, _ = calendar_table(kind)
    farm = pd.read_csv(ROOT / "data/huanghai_farm_tiles_correct.csv")[["tile_id"]]
    f = farm.merge(cal_df, on="tile_id")
    prov = cal_df.dropna(subset=timing)
    out = {"n_farm": int(len(f))}
    for t in timing:
        out[t] = {"farm_median": float(f[t].median()), "province_median": float(prov[t].median()),
                  "mannwhitney_p": float(stats.mannwhitneyu(f[t].dropna(), prov[t]).pvalue)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calendar", choices=["old", "s100", "s20"], default="old")
    args = ap.parse_args()
    summary = {"calendar": args.calendar,
               "distinctness": distinctness(args.calendar),
               "leveling": leveling(args.calendar),
               "huanghai": huanghai(args.calendar)}
    path = RES / f"summary_{args.calendar}.json"
    path.write_text(json.dumps(summary, indent=1))

    dz = summary["distinctness"]
    print(f"[{args.calendar}] n={dz['n']} counties={dz['counties']}")
    print("  variance partition:", {k: round(v, 3) for k, v in dz["variance_partition"].items()})
    if "typology" in dz:
        t = dz["typology"]
        print("  typology:", t["shares"], "frag_sync|frag =", round(t["frag_sync_of_fragmented"], 3),
              "tercile:", round(t["tercile_frag_sync_of_fragmented"], 3))
    for k in ("boundary~timing_raw", "boundary~timing_adj", "ampcv~boundary", "ampcv~timing_raw",
              "ampcv~timing_adj", "PA~timing_raw", "PA~timing_adj", "PAraw~timing_raw", "PA~boundary"):
        v = dz[k]
        print(f"  {k:22s} rho={v['rho']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] weighted={v['rho_county_weighted']:+.3f}")
    print(f"  stratified 1,102 check: rho_adj={dz['stratified_subsample']['rho_adj']:+.3f} n={dz['stratified_subsample']['n']}")
    nest = pd.DataFrame(dz["nested"])
    print(nest[nest.weights == "none"].pivot(index="model", columns="outcome", values="beta").round(3).to_string())
    print(nest[nest.weights == "none"].pivot(index="model", columns="outcome", values="dR2").round(4).to_string())
    lv = pd.DataFrame(summary["leveling"])
    print(lv[["spec", "outcome", "beta", "lo", "hi", "p"]].round(3).to_string(index=False))
    print("Huanghai:", json.dumps(summary["huanghai"], indent=None))
    print("wrote", path)


if __name__ == "__main__":
    main()
