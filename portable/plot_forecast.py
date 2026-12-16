"""
Illustrative / verification plots for the portable MCA precipitation forecast.

Reads precip_from_forecast_sst.nc (written by perform_forecast.py) and
mca_training_artifacts.nc, and draws the reference figures into figures/.
Compare them against the web map built from the same NetCDF.

    python plot_forecast.py                      # uses ./precip_from_forecast_sst.nc
    python plot_forecast.py --nc /path/to/file.nc

Figures (figures/precip_from_forecast_sst_*.png unless noted):
  huc_plot, county_plot, state_plot  categories from huc/county/state_mean_z
  latlon_plot                        gridded categorical forecast (grid_pr_pred_z)
  sst_plot                           SST z-score input, with the standardized mode scores
  sst_coefficients                   MCA SST loadings, modes 1 and 2
  mode2_sst_scatter                  SST loadings vs SST z-scores, modes 1 and 2
  figures/sst_alignment.png          SST z-scores with the loading contours on top
"""
import argparse
import os

os.environ.setdefault("MPLBACKEND", "Agg")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--nc", default=None,
                    help="Forecast NetCDF to plot (default: precip_from_forecast_sst.nc next to this script).")
args = parser.parse_args()
# Resolve before importing perform_forecast, which changes into the script folder.
nc_path = os.path.abspath(args.nc) if args.nc else None

import xarray as xr
import perform_forecast as pf

nc_path = nc_path or os.path.join(pf.root_dir, "precip_from_forecast_sst.nc")
if not os.path.exists(nc_path):
    raise FileNotFoundError(f"{nc_path} not found; run perform_forecast.py first.")

with xr.open_dataset(nc_path) as ds:
    season_end_year = int(ds.attrs["season_end_year"]) if "season_end_year" in ds.attrs else None
    sst_mode_scores_z = ds["sst_mode_score_z"].load() if "sst_mode_score_z" in ds else None
    sst_z = xr.DataArray(
        ds["sst_pred_z"].values,
        coords={"lat": ds["lat_sst"].values, "lon": ds["lon_sst"].values},
        dims=("lat", "lon"),
        name="sst_z",
    )

gdf_huc = pf.fetch_huc8_shapefiles()
gdf_state, gdf_county = pf.fetch_county_and_state_shapefiles()
sst_coeff = pf.load_mca_artifacts(pf.root_dir)["sst_coeff"]

base = "precip_from_forecast_sst"
pngs = pf.plot_from_netcdf(
    nc_path, method="forecast SSTs", gdf_huc=gdf_huc, gdf_county=gdf_county, gdf_state=gdf_state,
    out_base=base, season_end_year=season_end_year, sst_mode_scores_z=sst_mode_scores_z,
)
extra = {
    f"figures/{base}_sst_coefficients.png": lambda p: pf.plot_sst_coefficients(sst_coeff, output_path=p),
    f"figures/{base}_mode2_sst_scatter.png": lambda p: pf.plot_sst_scatter(sst_coeff, sst_z, output_path=p),
    "figures/sst_alignment.png": lambda p: pf.plot_sst_alignment(sst_coeff, sst_z, output_path=p),
}
for path, plot in extra.items():
    plot(path)
    pngs.append(path)

for path in pngs:
    print(f"[plot_forecast] Wrote {os.path.join(pf.root_dir, path)}")
