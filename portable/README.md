# Portable weekly MCA precipitation forecast

This folder runs the weekly Dec–Mar precipitation forecast and doesn't need anything else in the repo. It:

1. loads the pre-built MCA weights in `mca_training_artifacts.nc`, which is included here,
2. downloads the latest CPC CFSv2 SST forecast (`glbSSTMon.nc`),
3. writes the forecast to `precip_from_forecast_sst.nc` in this folder.

`plot_forecast.py` is a separate script. It reads that NetCDF and draws the
reference maps, which you can compare against the web map.

It does **not** rebuild the MCA weights. You don't need
`01_build_model_parameters.py`, HadISST, or GPCC data. It also doesn't publish or
copy files anywhere. Whatever calls it picks up the outputs.

## Setup (once)

```bash
conda env create -f environment.yml   # or: pip install -r requirements.txt
conda activate mca-forecast
```

## Run

From any directory:

```bash
python /path/to/portable/perform_forecast.py
# or, for cron/systemd:
PYTHON=/path/to/env/bin/python /path/to/portable/run_weekly.sh

# optional: verification figures from the NetCDF just written
python /path/to/portable/plot_forecast.py
```

The winter is picked from today's date. In Mar–Dec it is the coming Nov–Feb SST
season and Dec–Mar precip. In Jan–Feb it is the current winter. To choose the
winter yourself, use `--season-start-year 2026`, which means Nov 2026–Feb 2027 SST
and Dec 2026–Mar 2027 precip.

The first run also downloads the HUC8 shapefile (about 350 MB) and the Census
county/state shapefiles into `shapefiles/`. Later runs reuse them.

## Outputs (overwritten each run, relative to this folder)

- `precip_from_forecast_sst.nc` contains forecast z-scores on the grid and averaged
  by HUC8, county and state (`*_mean_z`), the category codes (`*_cat`), the SST
  z-scores used as input (`sst_pred_z`), and the standardized MCA mode scores
  (`sst_mode_score_z`). Its global attributes record the season (`season_start_year`,
  `precip_season`, …).
- `figures/*.png` is written only by `plot_forecast.py`. The script's docstring
  lists each figure.

Categories use the precipitation z-scores directly. The bins are
`(-0.75, -0.25, 0.25, 0.75)` and give Far below / Below / Near / Above / Far above
average. The z-scores are not converted to percent of average.

Downloaded SST forecasts are cached in `sst/cfs_cpc_sst/glbSSTMon_YYYY_MM_DD.nc`.

## Updating the weights

`mca_training_artifacts.nc` only changes when the model is retrained. That is done
upstream, and a new copy of the file is committed here.
