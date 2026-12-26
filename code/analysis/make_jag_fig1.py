#!/usr/bin/env python3
"""JAG Figure 1: study area (LULC + regions), boundary×timing states, P(A) gradient.

Panel (a) is a geographic context map — not P(A). Land cover is ESA WorldCover
2021; boundaries come from frykit. Elsevier map policy: no locator map larger
than the study-area bounding box, so the China inset of v14 is dropped and the
extent is held to Jiangsu.
"""
from __future__ import annotations

from pathlib import Path
import sys

import cartopy.crs as ccrs
import frykit.plot as fplt
import frykit.shp as fshp
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib import patheffects
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(ROOT / "paper_compag/scripts"))

from v11_figure_style import COLORS, configure, save_figure

MM_PER_INCH = 25.4
FIG_W_MM = 160

# Annotation type — not the toponyms drawn on the map
FS_TITLE = 8
FS_CAPTION = 7
FS_AXIS = 7
FS_LEGEND = 7
FS_PA = 7
FS_ARROW = 7
FS_COORD = 6.5

OUT = ROOT / "data/jiangsu_output"
TILES = ROOT / "data/jiangsu_tiles_all"
FIG_DIR = ROOT / "paper_jag/figures"
LULC_CACHE = ROOT / "paper_compag/figures/v14/cache/jiangsu_lulc.tif"

JS_PROJ = ccrs.AlbersEqualArea(
    central_longitude=119.3,
    central_latitude=33.0,
    standard_parallels=(31.0, 35.0),
)

# ESA WorldCover 2021 → five map classes
# 1 cropland, 2 other vegetation, 3 built-up, 4 water, 5 bare
LULC_REMAP = {
    10: 2, 20: 2, 30: 2,
    40: 1,
    50: 3,
    60: 5,
    80: 4, 90: 4,
}
LULC_COLORS = {
    0: (0, 0, 0, 0),
    1: "#7CB342",   # cropland — mid green
    2: "#1B5E20",   # tree / grass
    3: "#757575",   # built-up
    4: "#5B8FA8",   # water / wetland
    5: "#C8B48A",   # bare
}
LULC_LABELS = [
    (1, "Cropland"),
    (2, "Vegetation"),
    (3, "Built-up"),
    (4, "Water"),
]

NORTH_CITIES = {"连云港市", "徐州市", "淮安市", "盐城市", "宿迁市"}
CENTRAL_CITIES = {"扬州市", "泰州市", "南通市"}
SOUTH_CITIES = {"南京市", "镇江市", "常州市", "无锡市", "苏州市"}

# One window per type of the v16 typology (20 m autumn calendar, P(A | cropland));
# keys keep the old grid positions: left = fragmented-looking, top = synchronized.
PANEL_B_TILES = {
    "sparse_low": 14298,   # fragmented, synchronized (Yancheng)
    "dense_low": 4709,     # organized, synchronized (Xuzhou)
    "sparse_high": 6546,   # fragmented, dispersed (Xuzhou)
    "dense_high": 8399,    # organized, dispersed (Xuzhou)
}
# Values are P(A | cropland) from jiangsu_2km_predictions.csv (checked 2026-10-24).
PANEL_C_TILES = [
    (18382, 0.02),
    (10274, 0.19),
    (18791, 0.41),
    (2886, 0.59),
    (25098, 0.79),
    (20779, 0.98),
]

# Conventional city seats (not municipal-polygon centroids)
CITY_SEATS = {
    "Nanjing": (118.78, 32.06),
    "Yancheng": (120.16, 33.35),
    "Suzhou": (120.62, 31.30),
}

HALO = [patheffects.withStroke(linewidth=2.2, foreground="white")]


def load_tile(tile_id: int) -> np.ndarray:
    path = TILES / f"tile_{tile_id:05d}.png"
    if not path.exists():
        raise FileNotFoundError(f"tile {tile_id} not found")
    return mpimg.imread(path)


def ensure_lulc_cache() -> Path:
    """Mosaic ESA WorldCover 2021 COGs to a ~250 m Jiangsu raster."""
    if LULC_CACHE.exists():
        return LULC_CACHE
    LULC_CACHE.parent.mkdir(parents=True, exist_ok=True)

    west, south, east, north = 115.5, 30.2, 122.7, 35.7
    res = 0.0025
    width = int(round((east - west) / res))
    height = int(round((north - south) / res))
    dst_transform = from_bounds(west, south, east, north, width, height)
    mosaic = np.zeros((height, width), dtype=np.uint8)
    tiles = ["N30E114", "N30E117", "N30E120", "N33E114", "N33E117", "N33E120"]
    for tile in tiles:
        url = (
            "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
            f"v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
        )
        tmp = np.zeros((height, width), dtype=np.uint8)
        with rasterio.open(url, OVERVIEW_LEVEL=3) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
                src_nodata=0,
                dst_nodata=0,
            )
        fill = (mosaic == 0) & (tmp != 0)
        mosaic[fill] = tmp[fill]

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "uint8",
        "crs": "EPSG:4326",
        "transform": dst_transform,
        "compress": "lzw",
    }
    with rasterio.open(LULC_CACHE, "w", **profile) as dst:
        dst.write(mosaic, 1)
    return LULC_CACHE


def mapped_lulc() -> tuple[np.ndarray, list[float]]:
    path = ensure_lulc_cache()
    with rasterio.open(path) as src:
        raw = src.read(1)
        extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
    mapped = np.zeros(raw.shape, dtype=np.uint8)
    for src_val, dst_val in LULC_REMAP.items():
        mapped[raw == src_val] = dst_val
    return mapped, extent


def region_geometries():
    cities = fshp.get_cn_city_geodataframe()
    js = cities[cities["province_name"] == "江苏省"].copy()

    def region_of(name: str) -> str:
        if name in NORTH_CITIES:
            return "north"
        if name in CENTRAL_CITIES:
            return "central"
        if name in SOUTH_CITIES:
            return "south"
        return "other"

    js["region"] = js["city_name"].map(region_of)
    dissolved = js[js["region"] != "other"].dissolve(by="region")
    return dissolved


def panel_a(ax) -> None:
    """Jiangsu land-cover context with subregions and neighbors."""
    ax.set_extent([116.10, 122.00, 30.50, 35.30], crs=ccrs.PlateCarree())
    ax.set_facecolor("#E6EDF2")

    # Ocean (cool gray) vs neighboring land (warmer gray)
    fplt.add_ocean(ax, fc="#E6EDF2", ec="none", zorder=0)
    fplt.add_cn_province(ax, fc="#C8C8C8", ec="#A8A8A8", lw=0.35, zorder=1)

    # Land cover inside Jiangsu only
    mapped, extent = mapped_lulc()
    cmap = ListedColormap([LULC_COLORS[i] for i in range(6)])
    im = ax.imshow(
        mapped,
        origin="upper",
        extent=extent,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=-0.5,
        vmax=5.5,
        interpolation="nearest",
        zorder=2,
    )
    fplt.clip_by_cn_province(im, "江苏省", ax=ax)

    # Region interiors as thin internal borders
    regions = region_geometries()
    for name, color in [("north", "#2B2B2B"), ("central", "#2B2B2B"), ("south", "#2B2B2B")]:
        geom = regions.loc[name].geometry
        fplt.add_geometries(
            ax, geom, crs=ccrs.PlateCarree(),
            fc="none", ec=color, lw=0.65, ls=(0, (3.0, 1.4)), zorder=4,
        )

    # Jiangsu outline on top
    fplt.add_cn_province(ax, "江苏省", fc="none", ec=COLORS["dark"], lw=0.75, zorder=5)

    # Neighbor names sit on the gray fill, not on Jiangsu
    for name, lon, lat in [
        ("Shandong", 118.15, 35.15),
        ("Anhui", 116.55, 32.55),
        ("Zhejiang", 120.15, 30.62),
        ("Shanghai", 121.40, 30.80),
    ]:
        ax.text(
            lon, lat, name, transform=ccrs.PlateCarree(),
            fontsize=6.5, color="#777777", ha="center", va="center",
            style="italic", zorder=6,
        )
    ax.text(
        121.45, 33.90, "Yellow Sea", transform=ccrs.PlateCarree(),
        fontsize=6.5, color="#6A7A88", ha="center", style="italic", zorder=6,
    )

    # Subregion labels
    for text, lon, lat in [
        ("Northern\nJiangsu", 119.15, 34.15),
        ("Central\nJiangsu", 120.35, 32.55),
        ("Southern\nJiangsu", 119.55, 31.55),
    ]:
        ax.text(
            lon, lat, text, transform=ccrs.PlateCarree(),
            fontsize=6.5, color=COLORS["dark"], ha="center", va="center",
            fontweight="bold", linespacing=1.05, path_effects=HALO, zorder=7,
        )

    # City seats — lon/lat, not the old UTM guess
    for name, (lon, lat) in CITY_SEATS.items():
        ax.plot(
            lon, lat, "o", transform=ccrs.PlateCarree(),
            ms=2.8, color="white", mec=COLORS["dark"], mew=0.55, zorder=8,
        )
        dx, dy, ha, va = {
            "Nanjing": (-0.18, 0.12, "right", "bottom"),
            "Yancheng": (-0.22, -0.10, "right", "top"),
            "Suzhou": (0.12, -0.12, "left", "top"),
        }[name]
        ax.text(
            lon + dx, lat + dy, name, transform=ccrs.PlateCarree(),
            fontsize=6.5, color=COLORS["dark"], ha=ha, va=va,
            path_effects=HALO, zorder=8,
        )

    fplt.add_scale_bar(ax, 0.06, 0.22, length=100, units="km")
    fplt.add_compass(ax, 0.07, 0.90, size=11, style="arrow")

    # Land-cover legend (replaces the old P(A) colorbar)
    handles = [
        mpatches.Patch(facecolor=LULC_COLORS[i], edgecolor=COLORS["dark"],
                       linewidth=0.3, label=lab)
        for i, lab in LULC_LABELS
    ]
    leg = ax.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.01),
        fontsize=FS_LEGEND, frameon=False, handlelength=1.0, handleheight=0.75,
        borderpad=0.05, labelspacing=0.25, ncol=2, columnspacing=0.8,
    )
    leg.set_zorder(9)


def panel_b(ax) -> None:
    """2×2 windows at native tile aspect; captions outside; a plain + in the centre."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    sample = load_tile(PANEL_B_TILES["sparse_low"])
    img_aspect = sample.shape[1] / sample.shape[0]
    panel_aspect = _physical_aspect(ax)

    left_gutter, right_pad = 0.12, 0.03
    bot_cap, top_cap = 0.14, 0.20
    gap_x, gap_y = 0.11, 0.10

    avail_w = 1.0 - left_gutter - right_pad - gap_x
    avail_h = 1.0 - top_cap - bot_cap - gap_y
    tile_h = avail_h / 2
    tile_w = tile_h * img_aspect / panel_aspect
    if 2 * tile_w > avail_w:
        tile_w = avail_w / 2
        tile_h = tile_w * panel_aspect / img_aspect

    x0 = left_gutter
    x1 = x0 + tile_w + gap_x
    y_bot = bot_cap
    y_top = y_bot + tile_h + gap_y

    positions = {
        "sparse_low": (x0, y_top),
        "dense_low": (x1, y_top),
        "sparse_high": (x0, y_bot),
        "dense_high": (x1, y_bot),
    }
    captions = {
        "sparse_low": "Fragmented\nsynchronized",
        "dense_low": "Organized\nsynchronized",
        "sparse_high": "Fragmented\ndispersed",
        "dense_high": "Organized\ndispersed",
    }

    for key, (x, y) in positions.items():
        inset = ax.inset_axes([x, y, tile_w, tile_h])
        inset.imshow(load_tile(PANEL_B_TILES[key]), aspect="equal")
        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_linewidth(0.55)
            spine.set_color(COLORS["dark"])

    for key, x in (("sparse_low", x0), ("dense_low", x1)):
        ax.text(
            x + tile_w / 2, y_top + tile_h + 0.02, captions[key],
            ha="center", va="bottom", fontsize=FS_CAPTION, color=COLORS["dark"],
            transform=ax.transAxes, linespacing=1.15,
        )
    for key, x in (("sparse_high", x0), ("dense_high", x1)):
        ax.text(
            x + tile_w / 2, y_bot - 0.02, captions[key],
            ha="center", va="top", fontsize=FS_CAPTION, color=COLORS["dark"],
            transform=ax.transAxes, linespacing=1.15,
        )

    cx = (x0 + tile_w + x1) / 2
    cy = (y_bot + tile_h + y_top) / 2
    arm = 0.048
    arm_x = arm / panel_aspect
    kw = dict(color=COLORS["dark"], lw=0.9, solid_capstyle="butt",
              transform=ax.transAxes, clip_on=False, zorder=4)
    ax.plot([cx - arm_x, cx + arm_x], [cy, cy], **kw)
    ax.plot([cx, cx], [cy - arm, cy + arm], **kw)

    ax.text(
        0.015, cy, "Crop calendar", fontsize=FS_AXIS,
        ha="center", va="center", rotation=90, color=COLORS["dark"],
        transform=ax.transAxes,
    )
    ax.text(
        cx, 1.055, "Field form (visual phenotype)", fontsize=FS_AXIS,
        ha="center", va="center", color=COLORS["dark"],
        transform=ax.transAxes, clip_on=False,
    )


def _physical_aspect(ax) -> float:
    """Width / height of an axes in display pixels."""
    ax.figure.canvas.draw()
    bbox = ax.get_window_extent()
    return float(bbox.width) / float(bbox.height)


def panel_c(ax) -> None:
    """P(A) gradient strip, tiles at native pixel aspect (240 × 200)."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    coords = pd.read_csv(
        OUT / "jiangsu_inside_tiles.csv", usecols=["tile_id", "lon", "lat"]
    ).set_index("tile_id")

    sample = load_tile(PANEL_C_TILES[0][0])
    img_aspect = sample.shape[1] / sample.shape[0]
    panel_aspect = _physical_aspect(ax)

    n = len(PANEL_C_TILES)
    y0 = 0.30
    tile_h = 0.46
    tile_w = tile_h * img_aspect / panel_aspect
    min_gap = 0.014
    max_w = (0.98 - (n + 1) * min_gap) / n
    if tile_w > max_w:
        tile_w = max_w
        tile_h = tile_w * panel_aspect / img_aspect
        y0 = 0.30 + (0.46 - tile_h) / 2

    gap = (1.0 - n * tile_w) / (n + 1)

    for i, (tile_id, pa_val) in enumerate(PANEL_C_TILES):
        x = gap + i * (tile_w + gap)
        inset = ax.inset_axes([x, y0, tile_w, tile_h])
        inset.imshow(load_tile(tile_id), aspect="equal")
        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_linewidth(0.4)
            spine.set_color(COLORS["dark"])
        lon = float(coords.loc[tile_id, "lon"])
        lat = float(coords.loc[tile_id, "lat"])
        ax.text(
            x + tile_w / 2, y0 + tile_h + 0.025,
            f"{lat:.2f}°N\n{lon:.2f}°E",
            ha="center", va="bottom", fontsize=FS_COORD, color=COLORS["dark"],
            transform=ax.transAxes, linespacing=1.15,
        )
        ax.text(
            x + tile_w / 2, y0 - 0.07, f"{pa_val:.2f}",
            ha="center", va="top", fontsize=FS_PA, color=COLORS["dark"],
            transform=ax.transAxes,
        )

    ax.annotate(
        "", xy=(0.94, 0.09), xytext=(0.06, 0.09),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", lw=1.0, color=COLORS["dark"], mutation_scale=10),
    )
    ax.text(0.06, 0.01, "Fragmented", fontsize=FS_ARROW, color=COLORS["dark"],
            ha="left", va="top", transform=ax.transAxes)
    ax.text(0.94, 0.01, "Organized", fontsize=FS_ARROW, color=COLORS["dark"],
            ha="right", va="top", transform=ax.transAxes)


def main() -> None:
    configure()
    fig_w = FIG_W_MM / MM_PER_INCH
    fig_h = fig_w * 0.73
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.12, 1.0],
        height_ratios=[2.15, 1.18],
        left=0.01, right=0.99,
        bottom=0.04, top=0.91,
        wspace=0.06, hspace=0.22,
    )

    ax_a = fig.add_subplot(gs[0, 0], projection=JS_PROJ)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)

    ax_a.set_title("a  Study area", fontsize=FS_TITLE, fontweight="bold",
                   loc="left", pad=4, color=COLORS["dark"])
    ax_b.set_title("b  Four types of cropland organization", fontsize=FS_TITLE,
                   fontweight="bold", loc="left", pad=16, color=COLORS["dark"])
    ax_c.set_title("c  Windows along the visual phenotype P(A | cropland)", fontsize=FS_TITLE,
                   fontweight="bold", loc="left", pad=8, color=COLORS["dark"])

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    save_figure(fig, FIG_DIR / "fig1_framework")
    plt.close(fig)
    print(f"Done → {FIG_DIR / 'fig1_framework'}")


if __name__ == "__main__":
    main()
