# Decoupled form and rhythm in smallholder agricultural landscapes

Code and window-level data for:

> Han, B., Wen, Z., Jin, X. Decoupled form and rhythm in smallholder agricultural landscapes: satellite evidence and environmental implications. Submitted to *Environmental Research Letters*.

This study separates physical field form from within-season crop-calendar rhythm across 16,914 cropland windows (2 km × 2 km grid cells) in Jiangsu Province, China, using 2023 Sentinel-2 imagery. It overlays the resulting four landscape types onto independent global datasets of riverine flood hazard exposure and farmland woody vegetation cover, and evaluates long-term associations with 2008–2012 land-consolidation projects.

## Repository structure

```text
code/pipeline/           Core satellite feature extraction and model training
  08_jiangsu_sample_label_3p5.py    VLM (Gemini 3.5 Flash) labeling of 10,000 windows (requires GEMINI_API_KEY)
  09_jiangsu_train_infer.py         ResNet-18 training and province-wide inference (24,781 windows)
  12c_resnet_spatial_cv_matched.py  5-fold spatial-block and county-grouped cross-validation (35 epochs)
  24_anchor_matched_sample.py       Explicit image-geometry and texture descriptors (boundary density, orient_R, etc.)
  16_pheno_suite_pull.py            Annual NDVI amplitude, canopy variability, LSWI, and slope (100 m)
  40_seasonal_phenology_pull.py     Per-season (summer/autumn) peak and harvest date dispersion (20 m and 100 m)

code/analysis/           Core statistical analyses and main figures (Figs. 1–3, 5, S1–S3)
  v16_analysis.py                   Variance partitioning, Huanghai Farm validation, and consolidation regressions
  make_v16_figures.py               Provincial form–rhythm maps, validation, and consolidation figures
  make_v16_figS1.py                 Boundary-density threshold sensitivity (Fig. S1)
  make_jag_fig1.py                  Conceptual framework diagram (Fig. 1)
  v11_figure_style.py               Shared matplotlib styling utilities

code/env_overlays/       Global environmental overlays, robustness checks, and ERL Fig. 4
  02_pull_meta_wri_chm.py           Meta–WRI Global Canopy Height (1 m) cropland woody cover via GEE
  04_pull_jrc_flood_hazard.py       JRC CEMS GloFAS v2.1 river flood hazard and Tellman et al. (2021) GFD via GEE
  05_env_overlay_figure.py          Environmental overlay summary statistics across the four landscape types
  06_make_erl_fig4.py               County-clustered environmental overlay tests and unified Fig. 4
  07_pull_s2_clear_dekads.py        2023 Sentinel-2 autumn clear-sky dekad audit and Table S3 robustness checks
  08_unify_erl_figures.py           Unified P_org typography and Holm significance styling across main figures

data/windows/            Window-level derived non-archive tables (1 row per 2 km window)
  windows_layers_s20.csv            Main 16,914 cropland windows: form, rhythm, covariates, and four-type typology
  phenology_seasonal_province_20m.csv / _100m.csv   Per-season crop-calendar metrics
  phenology_province.csv            Annual NDVI metrics, greenness, LSWI, and SRTM slope
  geom_province.csv                 Boundary density and seven auxiliary geometry/texture descriptors
  jiangsu_2km_predictions.csv       ResNet-18 four-class probabilities for all 24,781 provincial windows

data/env_overlays/       Window-level global environmental overlay and cloud-audit tables
  jrc_flood_hazard_all16914.csv     JRC GloFAS v2.1 (10/20/50/100-yr) flood hazard and GFD observed floods
  meta_wri_chm_s5p0.csv             Meta–WRI 1 m woody cover (≥1 m, ≥3 m, mean height, WorldCover & GHSL/JRC masks)
  s2_2023_clear_dekads_all16914.csv 2023 Sentinel-2 autumn clear-sky dekad counts per window

data/validation/         Validation benchmarks
  labels_3p5_10k.csv                County-stratified VLM labels (n = 10,000)
  gold_merged_labeled.csv           Blind author visual interpretation of 500 windows (200 repeats)
  cv_resnet_*_e35.csv               Spatial-block and county-grouped cross-validation summaries
  huanghai_farm_tiles_correct.csv   Huanghai Farm windows
  table_s1_huanghai_phenology.csv   Recorded 2022–2023 Huanghai Farm management calendar (Supplementary Table S2)

results/                 Model summaries and clustered statistical outputs backing Tables 2, S1–S5, and Figs. 2–5
```

Window identifiers (`tile_id`) match across all CSV tables in `data/`. Calendar dispersion metrics are in days; `s1` denotes the summer-harvest season (dekads through day 161) and `s2` denotes the autumn-harvest season (days 171–331). `pA_cond` corresponds to the visual regularity score $P_{\text{org}} = P(A) / [P(A) + P(B)]$.

## Data availability and third-party restrictions

- All underlying Earth observation datasets (Sentinel-2 Level-2A, SRTM, JRC CEMS GloFAS Global River Flood Hazard Maps v2.1, Tellman et al. 2021 Global Flood Database, ESA WorldCover 2021, GHSL 2020, JRC Global Surface Water, and Meta–WRI Global Canopy Height) are openly accessible via Google Earth Engine.
- The 2008–2012 land-consolidation project archive was provided by the Jiangsu Provincial Department of Natural Resources and cannot be redistributed by the authors; window-level consolidation share and pre-intervention productivity covariates are therefore omitted from `data/`, while regression outputs are preserved in `results/`.
- Raw Sentinel-2 image chips are omitted for size and can be regenerated directly from Google Earth Engine using the scripts in `code/pipeline/`.

## Licence

Code is released under the MIT License; derived window-level datasets and summary outputs in `data/` and `results/` are released under CC BY 4.0. See `LICENSE`.
