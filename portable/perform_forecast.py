"""
Portable weekly MCA precipitation forecast.

Loads the pre-built MCA weights (mca_training_artifacts.nc, shipped next to this
script), downloads the latest CPC CFSv2 SST forecast, and writes the Dec-Mar
precipitation forecast to precip_from_forecast_sst.nc. It never rebuilds the MCA
weights. Run plot_forecast.py afterwards for verification figures.

All inputs/outputs are relative to this script's folder, so it can be run from
any working directory (cron, systemd timers, etc.). See README.md.
"""
#%%
import argparse
import calendar
from datetime import datetime, timedelta, timezone as dt_timezone
import os

_script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = _script_dir
# Figure paths below are relative ("figures/..."), so anchor them to this folder.
os.chdir(root_dir)

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.util as cutil
from scipy.ndimage import gaussian_filter
import matplotlib.patches as mpatches
import requests
from io import BytesIO
import zipfile
import geopandas as gpd
import shapely
from shapely.geometry import Point
import pandas as pd
import netCDF4
import xarray as xr

#%%
# shared category constants for precipitation z-score bins
CATEGORY_THRESHOLDS = (-0.75, -0.25, 0.25, 0.75)
CATEGORY_LABELS = (
    "Far below average",
    "Below average",
    "Near average",
    "Above average",
    "Far above average",
)
CATEGORY_COLORS = ("#8C510A", "#DFC27D", "#FFFFFF", "#74C476", "#006D2C")
WESTERN_STATES = ["WA", "OR", "CA", "NV", "ID", "UT", "AZ", "NM", "CO", "WY", "MT"]
MAP_EXTENT = (-125.5, -101.5, 31.0, 49.5)

def load_mca_artifacts(root_dir: str):
    """Load MCA training artifacts from NetCDF and normalize key variable dims."""
    print("[load_mca_artifacts] Loading MCA artifacts from", os.path.join(root_dir, "mca_training_artifacts.nc"))
    artifacts_path = os.path.join(root_dir, "mca_training_artifacts.nc")
    art = xr.open_dataset(artifacts_path)
    mca_res = {
        "sst_coeff": art["sst_coeff"].rename({"lat_sst": "lat", "lon_sst": "lon"}),
        "precip_coeff": art["precip_coeff"].rename({"lat_pr": "lat", "lon_pr": "lon"}),
        "pr_on_sst_slope": art["pr_on_sst_slope"],
        "pr_on_sst_intercept": art["pr_on_sst_intercept"],
        "sst_score_mean": art.get("sst_score_mean"),
        "sst_score_std": art.get("sst_score_std"),
        "pr_mean_dt": art["pr_mean_dt"].rename({"lat_pr": "lat", "lon_pr": "lon"}),
        "sst_mean_raw": art["sst_mean_raw"].rename({"lat_sst": "lat", "lon_sst": "lon"}),
        "pr_std_dt": art["pr_std_dt"].rename({"lat_pr": "lat", "lon_pr": "lon"}),   
        "sst_mean_dt": art["sst_mean_dt"].rename({"lat_sst": "lat", "lon_sst": "lon"}),
        "sst_std_dt": art["sst_std_dt"].rename({"lat_sst": "lat", "lon_sst": "lon"}),
        "sst_coef": art["sst_polyfit_coefficients"].rename({"lat_sst": "lat", "lon_sst": "lon"}),
    }
    if mca_res["sst_score_mean"] is None or mca_res["sst_score_std"] is None:
        training_path = os.path.join(root_dir, "sst_novfeb_z.nc")
        if not os.path.exists(training_path):
            raise RuntimeError(
                "MCA artifacts lack SST score statistics and sst_novfeb_z.nc is unavailable. "
                "Rerun 01_build_model_parameters.py to rebuild the artifacts."
            )
        with xr.open_dataset(training_path) as training_ds:
            sst_training = normalize_latlon(next(iter(training_ds.data_vars.values())))
            sst_training = sst_training.sortby("lat").sel(lat=slice(-10, 70))
            sst_grid = mca_res["sst_coeff"].isel(mode=0, drop=True)
            sst_training = sst_training.reindex(lat=sst_grid["lat"], lon=sst_grid["lon"])
            weighted_sst = sst_training * _area_weights(sst_training["lat"])
            x_da = weighted_sst.stack(space=("lat", "lon")).transpose("year", "space")
            u_da = mca_res["sst_coeff"].sel(lat=sst_training["lat"]).stack(
                space=("lat", "lon")
            ).transpose("space", "mode")
            training_scores = xr.DataArray(
                x_da.fillna(0.0).values @ u_da.fillna(0.0).values,
                dims=("year", "mode"),
                coords={"year": sst_training["year"], "mode": u_da["mode"]},
            )
            mca_res["sst_score_mean"] = training_scores.mean("year").rename("sst_score_mean")
            mca_res["sst_score_std"] = training_scores.std("year").rename("sst_score_std")
        print("[load_mca_artifacts] Derived SST score statistics from historical SST data")
    return mca_res

def normalize_latlon(ds: xr.Dataset | xr.DataArray):
    """Standardize latitude/longitude dimension and coordinate names to 'lat'/'lon'."""
    print("[normalize_latlon] Normalizing lat/lon dimension and coordinate names")
    # Rename latitude/longitude dims/coords naming convention to 'lat'/'lon'
    dd = ds
    if "latitude" in dd.dims: dd = dd.rename({"latitude": "lat"})
    if "longitude" in dd.dims: dd = dd.rename({"longitude": "lon"})
    if "Latitude" in getattr(dd, "dims", {}): dd = dd.rename({"Latitude": "lat"})
    if "Longitude" in getattr(dd, "dims", {}): dd = dd.rename({"Longitude": "lon"})
    if isinstance(dd, xr.Dataset):
        if "latitude" in dd.coords: dd = dd.rename({"latitude": "lat"})
        if "longitude" in dd.coords: dd = dd.rename({"longitude": "lon"})
    return dd

def _wrap_lon_0360(obj: xr.Dataset | xr.DataArray):
    """Wrap longitude values to [0, 360) and sort by 'lon'."""
    print("[_wrap_lon_0360] Wrapping longitude to [0, 360) and sorting")
    if "lon" not in obj.coords:
        return obj
    wrapped = obj.assign_coords(lon=(obj["lon"] % 360))
    return wrapped.sortby("lon")

def _pad_lon_periodic(da: xr.DataArray, lon_dim: str = "lon") -> xr.DataArray:
    """Pad a DataArray cyclically across longitude so interpolation across dateline/meridian has no gaps."""
    da_0360 = da.assign_coords({lon_dim: (da[lon_dim] % 360)}).sortby(lon_dim)
    left = da_0360.isel({lon_dim: -1}).assign_coords({lon_dim: float(da_0360[lon_dim].values[-1]) - 360.0})
    right = da_0360.isel({lon_dim: 0}).assign_coords({lon_dim: float(da_0360[lon_dim].values[0]) + 360.0})
    return xr.concat([left, da_0360, right], dim=lon_dim).sortby(lon_dim)

def _area_weights(lat_da: xr.DataArray) -> xr.DataArray:
    """Compute simple area weights proportional to cos(latitude)."""
    print("[_area_weights] Computing area weights from latitude")
    # Compute area weights based on latitude
    w = np.sqrt(np.cos(np.deg2rad(lat_da)))
    return xr.where(w > 0, w, 0.0)

def build_sst_novfeb_for_year(hadsst_path: str, season_end_year: int) -> xr.DataArray:
    """Compute Nov–Feb seasonal mean SST for a given season_end_year."""
    print(f"[build_sst_novfeb_for_year] Building NDJF mean SST for season ending {season_end_year}")
    # Compute Nov–Feb seasonal mean for a given season_end_year
    ds = xr.open_dataset(hadsst_path)
    ds = normalize_latlon(ds)
    sst = ds["sst"]
    sst = xr.where(sst == -1000, np.nan, sst)
    months = [11, 12, 1, 2]
    sel = sst.sel(time=sst.time.dt.month.isin(months))
    t = sel.time
    season_end = xr.where(t.dt.month >= 11, t.dt.year + 1, t.dt.year)
    sst_season = (
        sel.assign_coords(season_end_year=season_end)
           .groupby("season_end_year")
           .mean("time")
           .sel(season_end_year=season_end_year)
           .rename({"season_end_year": "year"})
           .squeeze(drop=True)
    )
    return sst_season   

def detrend_and_zscore_sst(season_sst: xr.DataArray, season_year: int, 
                           return_anomaly: bool = False, 
                           detrend: bool = False
                           ) -> xr.DataArray | tuple[xr.DataArray, xr.DataArray]:
        """Detrend (optional) and z-score SST field for a given season year.

        Parameters:
            - season_sst: Seasonal SST (lat, lon)
            - season_year: Year used in the linear trend c0 + c1*year when detrending=True
            - return_anomaly: Also return detrended anomaly prior to standardization when True
            - detrend: Apply linear trend removal using MCA coefficients

        Returns:
            - xr.DataArray of z-scored SST, or (z_scored, anomaly) when return_anomaly=True
        """
        print(f"[detrend_and_zscore_sst] Standardizing SST for season {season_year} (detrend={detrend})")
        season_sst = normalize_latlon(season_sst)
        season_sst = season_sst.sortby("lat")
        season_sst = _wrap_lon_0360(season_sst)

        c0 = _wrap_lon_0360(normalize_latlon(mca_res['sst_coef'].sel(degree=0))).sortby("lat")
        c1 = _wrap_lon_0360(normalize_latlon(mca_res['sst_coef'].sel(degree=1))).sortby("lat")
        mean_dt = _wrap_lon_0360(normalize_latlon(mca_res['sst_mean_dt'])).sortby("lat")
        std_dt = _wrap_lon_0360(normalize_latlon(mca_res['sst_std_dt'])).sortby("lat")

        season_sst = season_sst.interp_like(c0)

        sst_anom = season_sst - mean_dt
        if detrend:
            trend = c0 + c1 * season_year
            sst_dt = sst_anom - trend
        else:
            sst_dt = sst_anom

        std_safe = xr.where(np.abs(std_dt) > 1e-6, std_dt, np.nan)
        sst_z = sst_anom / std_safe

        if return_anomaly:
            return sst_z, sst_anom

        return sst_z

def _nan_gaussian_smooth_deg(da: xr.DataArray, sigma_deg: float = 1.0) -> xr.DataArray:
    """NaN-aware Gaussian smoothing using degree-based sigma on 2D lat/lon arrays."""
    print(f"[_nan_gaussian_smooth_deg] Smoothing field with sigma_deg={sigma_deg}")
    if sigma_deg is None or sigma_deg <= 0:
        return da
    assert "lat" in da.dims and "lon" in da.dims
    dlat = float(np.abs(da["lat"].diff("lat").median()))
    dlon = float(np.abs(da["lon"].diff("lon").median()))
    if dlat == 0 or dlon == 0:
        return da
    sig_lat = max(sigma_deg / dlat, 0.0)
    sig_lon = max(sigma_deg / dlon, 0.0)
    data = da.values
    mask_orig = np.isfinite(data).astype(float)
    data0 = np.where(np.isfinite(data), data, 0.0)
    # Use constant padding (cval=0) to avoid wrapping/nearest spreading into NaNs
    num = gaussian_filter(data0, sigma=(sig_lat, sig_lon), mode="constant", cval=0.0)
    den = gaussian_filter(mask_orig,   sigma=(sig_lat, sig_lon), mode="constant", cval=0.0)
    # require a non-trivial denominator to accept a smoothed value
    den_thresh = 1e-2  # increase if you want more conservative masking near edges
    out = np.full_like(num, np.nan)
    np.divide(num, den, out=out, where=den > den_thresh)
    # restore original land/sea mask: anywhere original was NaN remain NaN
    out = np.where(mask_orig > 0.5, out, np.nan)
    return xr.DataArray(out, dims=da.dims, coords=da.coords, name=da.name)

def aggregate_huc_county_state_to_netcdf(pr_pred_z: xr.DataArray,
                             huc_gdf: gpd.GeoDataFrame,
                             county_gdf: gpd.GeoDataFrame,
                             state_gdf: gpd.GeoDataFrame,
                             sst_z: xr.DataArray | None = None,
                             out_path: str = "precip_forecasts.nc",
                             thresholds: tuple = CATEGORY_THRESHOLDS,
                             sigma_deg: float = 0.1) -> xr.Dataset:
    """Aggregate gridded z-score forecast to HUC polygons and write NetCDF.

    Produces per-HUC mean z, categorical code, and labels, returned as xr.Dataset
    and saved to `out_path`.
    """
    print(f"[aggregate_hucs_to_netcdf] Aggregating forecast to HUC polygons -> {out_path}")
    # Prepare grid point GeoDataFrame
    pr_pred_z = pr_pred_z.assign_coords(lon=(((pr_pred_z["lon"] + 180) % 360) - 180)).sortby("lon")

    lats = pr_pred_z["lat"].values
    lons = pr_pred_z["lon"].values
    lon2d, lat2d = np.meshgrid(lons, lats)
    vals = pr_pred_z.transpose("lat", "lon").values

    # Create smoothed grid and categorical grid on lat/lon
    pr_s = _nan_gaussian_smooth_deg(pr_pred_z, sigma_deg=sigma_deg)
    vals_smoothed = pr_s.transpose("lat", "lon").values
    # Categorize smoothed values using thresholds; preserve NaNs
    bins = list(thresholds)
    cat_grid = np.full_like(vals_smoothed, fill_value=np.nan, dtype=float)
    valid = np.isfinite(vals_smoothed)
    if valid.any():
        cat_vals = np.digitize(vals_smoothed[valid], bins=bins)
        cat_grid[valid] = cat_vals
    # Convert category grid to int8 with FillValue for NaNs
    cat_grid_int = np.full(cat_grid.shape, np.int8(-127), dtype=np.int8)
    finite_idx = np.isfinite(cat_grid)
    cat_grid_int[finite_idx] = cat_grid[finite_idx].astype(np.int8)

    flat_lon = lon2d.ravel()
    flat_lat = lat2d.ravel()
    flat_val = vals.ravel()

    pts_df = pd.DataFrame({"lon": flat_lon, "lat": flat_lat, "z": flat_val})
    pts_gdf = gpd.GeoDataFrame(pts_df, geometry=[Point(xy) for xy in zip(pts_df.lon, pts_df.lat)], crs="EPSG:4326")

    lon_max = float(lons.max())
    n_hucs = len(huc_gdf)
    mean_z = np.full(n_hucs, np.nan, dtype=float)
    cat_code = np.full(n_hucs, -127, dtype=np.int8)

    huc_bounds = huc_gdf.bounds
    candidate_mask = huc_bounds["minx"] <= lon_max
    candidate_hucs = huc_gdf[candidate_mask].copy()

    if not candidate_hucs.empty:
        try:
            joined = gpd.sjoin(pts_gdf, candidate_hucs, how="left", predicate="within")
        except TypeError:
            joined = gpd.sjoin(pts_gdf, candidate_hucs, how="left", op="within")

        grouped = joined.dropna(subset=["index_right"]).groupby("index_right")
        for idx_right, group in grouped:
            huc_loc = huc_gdf.index.get_indexer_for([idx_right])[0]
            zvals = group["z"].values
            valid = np.isfinite(zvals)
            if valid.any():
                mean_z[huc_loc] = float(np.nanmean(zvals[valid]))

    for i, row in huc_gdf.iterrows():
        if row.geometry.bounds[0] > lon_max:
            continue
        idx_loc = huc_gdf.index.get_indexer_for([i])[0]
        if np.isfinite(mean_z[idx_loc]):
            continue
        centroid = row.geometry.centroid
        ilat = int(np.argmin(np.abs(lats - centroid.y)))
        ilon = int(np.argmin(np.abs(lons - centroid.x)))
        zval = vals[ilat, ilon]
        if np.isfinite(zval):
            mean_z[idx_loc] = float(zval)

    bins = list(thresholds)
    cats = np.full_like(mean_z, -127, dtype=np.int8)
    valid_mean = np.isfinite(mean_z)
    if valid_mean.any():
        cat_vals = np.digitize(mean_z[valid_mean], bins=bins)
        cats[valid_mean] = cat_vals.astype(np.int8)

    huc_codes = huc_gdf.get("HUC8", huc_gdf.index.astype(str))
    huc_names = huc_gdf.get("NAME", huc_gdf.index.astype(str))

    ds = xr.Dataset()
    ds = ds.assign_coords({
        "huc": np.arange(n_hucs),
        "huc_code": ("huc", huc_codes.astype(str).tolist()),
        "huc_name": ("huc", huc_names.astype(str).tolist()),
    })

    ds["huc_mean_z"] = ("huc", mean_z)
    ds["huc_cat"] = ("huc", cats)

    cat_labels = ["Far below average", "Below average", "Average", "Above average", "Far above average"]
    K = len(thresholds) + 1
    cat_labels = cat_labels[:K]
    ds = ds.assign_coords({"category": np.arange(K), "category_label": ("category", cat_labels)})

    cat_label_values = np.full_like(cats, "", dtype=object)
    for i, label in enumerate(cat_labels):
        cat_label_values[cats == i] = label
    ds["huc_cat_label"] = ("huc", cat_label_values)

    ds["huc_mean_z"].attrs.update({"long_name": "HUC mean precipitation anomaly (z)", "units": "z"})
    ds["huc_cat"].attrs.update({"long_name": "HUC categorical precipitation class", "units": "category_code", "_FillValue": np.int8(-127)})
    ds["huc_cat_label"].attrs.update({"long_name": "HUC categorical precipitation label", "units": "category_label"})

    # Load state and county GeoDataFrames (assume they are preloaded or available)
    county_gdf = gpd.read_file(os.path.join(root_dir, "shapefiles", "county_state", "cb_2024_us_county_20m.shp"))
    state_gdf = gpd.read_file(os.path.join(root_dir, "shapefiles", "county_state", "cb_2024_us_state_20m.shp"))

    valid_mask = np.isfinite(flat_val)
    if valid_mask.any():
        lat_valid = flat_lat[valid_mask]
        lon_valid = flat_lon[valid_mask]
        lat_min = float(lat_valid.min())
        lat_max = float(lat_valid.max())
        lon_min = float(lon_valid.min())
        lon_max = float(lon_valid.max())
    else:
        lat_min, lat_max = float(lats.min()), float(lats.max())
        lon_min, lon_max = float(lons.min()), float(lons.max())

    def geom_within_range(geom):
        minx, miny, maxx, maxy = geom.bounds
        return not (maxy < lat_min or miny > lat_max or maxx < lon_min or minx > lon_max)

    def nearest_grid_value(lat_target, lon_target):
        if not valid_mask.any():
            return np.nan
        lat_vals = flat_lat[valid_mask]
        lon_vals = flat_lon[valid_mask]
        val_vals = flat_val[valid_mask]
        dist2 = (lat_vals - lat_target) ** 2 + (lon_vals - lon_target) ** 2
        if dist2.size == 0:
            return np.nan
        idx = int(np.nanargmin(dist2))
        return float(val_vals[idx])

    # Aggregate to state level
    state_mean_z = []
    for _, state in state_gdf.iterrows():
        state_geom = state.geometry
        state_points = pts_gdf[pts_gdf.geometry.within(state_geom)]
        if not state_points.empty:
            state_mean_z.append(state_points["z"].mean())
        else:
            if geom_within_range(state_geom):
                val = nearest_grid_value(state_geom.centroid.y, state_geom.centroid.x)
                state_mean_z.append(val)
            else:
                state_mean_z.append(np.nan)

    # Aggregate to county level
    county_mean_z = []
    for _, county in county_gdf.iterrows():
        county_geom = county.geometry
        county_points = pts_gdf[pts_gdf.geometry.within(county_geom)]
        if not county_points.empty:
            county_mean_z.append(county_points["z"].mean())
        else:
            if geom_within_range(county_geom):
                val = nearest_grid_value(county_geom.centroid.y, county_geom.centroid.x)
                county_mean_z.append(val)
            else:
                county_mean_z.append(np.nan)

    # Add state and county data to the dataset
    ds = ds.assign_coords({
        "state": np.arange(len(state_gdf)),
        "state_name": ("state", state_gdf["NAME"].tolist()),
        "county": np.arange(len(county_gdf)),
        "county_name": ("county", county_gdf["NAME"].tolist()),
    })

    ds["state_mean_z"] = ("state", state_mean_z)
    ds["county_mean_z"] = ("county", county_mean_z)

    ds["state_mean_z"].attrs.update({"long_name": "State mean precipitation anomaly (z)", "units": "z"})
    ds["county_mean_z"].attrs.update({"long_name": "County mean precipitation anomaly (z)", "units": "z"})

    # Compute categorical forecasts for states
    state_cats = np.full(len(state_mean_z), -127, dtype=np.int8)
    valid_state_mean = np.isfinite(state_mean_z)
    if valid_state_mean.any():
        state_cats[valid_state_mean] = np.digitize(np.array(state_mean_z)[valid_state_mean], bins=bins).astype(np.int8)

    # Compute categorical forecasts for counties
    county_cats = np.full(len(county_mean_z), -127, dtype=np.int8)
    valid_county_mean = np.isfinite(county_mean_z)
    if valid_county_mean.any():
        county_cats[valid_county_mean] = np.digitize(np.array(county_mean_z)[valid_county_mean], bins=bins).astype(np.int8)

    # Add categorical forecasts to the dataset
    ds["state_cat"] = ("state", state_cats)
    ds["county_cat"] = ("county", county_cats)

    ds["state_cat"].attrs.update({"long_name": "State categorical precipitation class", "units": "category_code", "_FillValue": np.int8(-127)})
    ds["county_cat"].attrs.update({"long_name": "County categorical precipitation class", "units": "category_code", "_FillValue": np.int8(-127)})

    # Include raw gridded forecast z and smoothed/category grids on lat/lon
    ds = ds.assign_coords({
        "lat": lats,
        "lon": lons,
    })
    ds["grid_pr_pred_z"] = (("lat", "lon"), vals)
    ds["grid_pr_pred_z_smoothed"] = (("lat", "lon"), vals_smoothed)
    ds["category_grid"] = (("lat", "lon"), cat_grid_int)
    ds["grid_pr_pred_z"].attrs.update({
        "long_name": "Forecast precipitation anomaly (z) on lat/lon grid",
        "units": "z",
    })
    ds["grid_pr_pred_z_smoothed"].attrs.update({
        "long_name": "Smoothed forecast precipitation anomaly (z) on lat/lon grid",
        "units": "z",
        "smoothing_sigma_deg": sigma_deg,
    })
    ds["category_grid"].attrs.update({
        "long_name": "Categorical precipitation class on lat/lon grid",
        "units": "category_code",
        "_FillValue": np.int8(-127),
        "thresholds": np.array(thresholds),
    })

    if sst_z is not None:
        sst_z_norm = normalize_latlon(sst_z)
        sst_lats = sst_z_norm["lat"].values
        sst_lons = sst_z_norm["lon"].values
        ds = ds.assign_coords({
            "lat_sst": sst_lats,
            "lon_sst": sst_lons,
        })
        ds["sst_pred_z"] = (("lat_sst", "lon_sst"), sst_z_norm.transpose("lat", "lon").values)
        ds["sst_pred_z"].attrs.update({
            "long_name": "Standardized SST anomaly (z) used in MCA forecast",
            "units": "standardized anomaly (z)",
        })

    encoding = {
        "huc_mean_z": {"dtype": "float32", "zlib": True, "complevel": 4},
        "huc_cat": {"dtype": "int8", "zlib": True, "complevel": 1},
    }
    encoding.update({
        "state_mean_z": {"dtype": "float32", "zlib": True, "complevel": 4},
        "county_mean_z": {"dtype": "float32", "zlib": True, "complevel": 4},
        "state_cat": {"dtype": "int8", "zlib": True, "complevel": 1},
        "county_cat": {"dtype": "int8", "zlib": True, "complevel": 1},
        "grid_pr_pred_z": {"dtype": "float32", "zlib": True, "complevel": 4},
        "grid_pr_pred_z_smoothed": {"dtype": "float32", "zlib": True, "complevel": 4},
        "category_grid": {"dtype": "int8", "zlib": True, "complevel": 1},
    })
    if sst_z is not None:
        encoding["sst_pred_z"] = {"dtype": "float32", "zlib": True, "complevel": 4}
    # Log variables being saved for verification
    try:
        print(f"[aggregate_hucs_to_netcdf] Writing {out_path} with variables: {list(ds.data_vars)}")
    except Exception:
        pass
    # Attempt to write; handle permission issues by fallback into outputs/ directory
    try:
        # If file exists and we have permissions, remove to avoid append/lock issues
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except Exception:
                pass
        ds.to_netcdf(out_path, encoding=encoding)
    except PermissionError:
        fallback_dir = os.path.join(root_dir, "outputs")
        os.makedirs(fallback_dir, exist_ok=True)
        fname = os.path.basename(out_path)
        fallback_path = os.path.join(fallback_dir, fname)
        print(f"[aggregate_hucs_to_netcdf] Permission denied for {out_path}. Writing to {fallback_path} instead.")
        ds.to_netcdf(fallback_path, encoding=encoding)
        out_path = fallback_path

    return ds

def _setup_map_canvas(ax, extent=MAP_EXTENT, state_gdf=None):
    """Apply professional ocean/land basemap styling, background states, and gridlines."""
    ax.set_facecolor("#E8F1F6")  # Soft clean oceanic hue

    # Background land for Canada, Mexico, etc.
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F4F3EF", edgecolor="none", zorder=1)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#E8F1F6", edgecolor="none", zorder=2)

    # Background non-forecast US states
    if state_gdf is not None:
        other_states = state_gdf[~state_gdf["STUSPS"].isin(WESTERN_STATES)]
        other_states.plot(ax=ax, facecolor="#F4F3EF", edgecolor="#C8C7C0", linewidth=0.5, transform=ccrs.PlateCarree(), zorder=3)

    # Lakes
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="#E8F1F6", edgecolor="#7C9CAE", linewidth=0.5, zorder=18)

    # Natural Earth Country borders & Coastlines
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#666666", linewidth=0.6, zorder=19)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="#1A1A1A", linewidth=0.9, zorder=19)

    # Subtle gridlines
    gl = ax.gridlines(draw_labels=True, dms=False, x_inline=False, y_inline=False,
                      color="#D0D0D0", alpha=0.6, linestyle="--", zorder=30)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 8.5, "color": "#555555"}
    gl.ylabel_style = {"size": 8.5, "color": "#555555"}

    ax.set_extent(extent, crs=ccrs.PlateCarree())

def _add_forecast_legend(ax, colors=CATEGORY_COLORS, labels=CATEGORY_LABELS, title="Precipitation Anomaly", loc="lower left", bbox=(0.02, 0.02)):
    """Add a modern publication-quality legend box."""
    patches = [
        mpatches.Patch(facecolor=colors[i], edgecolor="#333333", linewidth=0.6, label=labels[i])
        for i in range(len(labels))
    ]
    lg = ax.legend(
        handles=patches[::-1],
        title=title,
        loc=loc,
        bbox_to_anchor=bbox,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#D0D0D0",
        fontsize=8.5,
        title_fontsize=9.0,
        labelspacing=0.55,
        borderpad=0.5,
        handletextpad=0.6,
        handlelength=1.3,
        handleheight=0.9,
    )
    if lg.get_title() is not None:
        lg.get_title().set_fontweight("bold")
        lg.get_title().set_color("#222222")
    lg.set_zorder(50)
    return lg

def categorical_z_map(pr_pred_z: xr.DataArray,
                      sigma_deg: float = 0.45,
                      thresholds: tuple = CATEGORY_THRESHOLDS,
                      labels: tuple = CATEGORY_LABELS,
                      colors: tuple = CATEGORY_COLORS,
                      extent: tuple = MAP_EXTENT,
                      title: str | None = None,
                      output_path: str | None = None):
    """Create a high-resolution, smooth categorical z-score map clipped cleanly to Western US land."""
    print("[categorical_z_map] Building high-resolution categorical precipitation map")
    state_gdf = gpd.read_file(os.path.join(root_dir, "shapefiles", "county_state", "cb_2024_us_state_20m.shp"))
    west_gdf = state_gdf[state_gdf["STUSPS"].isin(WESTERN_STATES)]
    west_union = west_gdf.union_all()

    # Standardize longitudes to [-180, 180]
    pr_da = pr_pred_z.copy()
    if (pr_da.lon.values > 180).any():
        pr_da = pr_da.assign_coords(lon=(((pr_da["lon"] + 180) % 360) - 180)).sortby("lon")

    # Interpolate to a fine grid for silky smooth meteorological contouring
    fine_lons = np.linspace(extent[0] - 1.0, extent[1] + 1.0, 500)
    fine_lats = np.linspace(extent[2] - 1.0, extent[3] + 1.0, 380)
    pr_fine = pr_da.interp(lon=fine_lons, lat=fine_lats, method="linear")

    # Apply NaN-aware Gaussian smoothing
    pr_s = _nan_gaussian_smooth_deg(pr_fine, sigma_deg=sigma_deg)

    # Mask strictly to the Western US land geometry
    LON_FINE, LAT_FINE = np.meshgrid(fine_lons, fine_lats)
    in_west = shapely.contains_xy(west_union, LON_FINE, LAT_FINE)
    Z_vals = pr_s.transpose("lat", "lon").values
    Z_masked = np.where(in_west, Z_vals, np.nan)

    # Discretize categories
    cmap = mcolors.ListedColormap(colors)
    levels = [-10.0] + list(thresholds) + [10.0]
    bnorm = mcolors.BoundaryNorm(levels, cmap.N)

    # Plot
    fig, ax = plt.subplots(figsize=(8.5, 7.5), subplot_kw=dict(projection=ccrs.PlateCarree()))
    _setup_map_canvas(ax, extent=extent, state_gdf=state_gdf)

    # Contour filled categories
    cf = ax.contourf(
        fine_lons, fine_lats, Z_masked,
        levels=levels, cmap=cmap, norm=bnorm,
        transform=ccrs.PlateCarree(), extend="neither",
        alpha=0.95, zorder=10
    )
    # Thin contour category borders
    cs = ax.contour(
        fine_lons, fine_lats, Z_masked,
        levels=thresholds, colors="#555555",
        linewidths=0.5, linestyles="-",
        transform=ccrs.PlateCarree(), zorder=12
    )

    # Overlay western state boundaries
    west_gdf.boundary.plot(ax=ax, color="#333333", linewidth=0.8, transform=ccrs.PlateCarree(), zorder=20)
    gpd.GeoDataFrame(geometry=[west_union], crs=state_gdf.crs).boundary.plot(
        ax=ax, color="#1A1A1A", linewidth=1.3, transform=ccrs.PlateCarree(), zorder=21
    )

    if title is not None:
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#222222")

    _add_forecast_legend(ax, colors=colors, labels=labels, title="Precipitation Anomaly", loc="lower left", bbox=(0.02, 0.02))

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    return pr_s, fig, ax

def plot_huc_level(huc_gdf: gpd.GeoDataFrame, huc_mean_z: xr.DataArray, title: str = None, legend_kwds: dict = None, output_path: str = None):
    """Plot HUC polygons colored by categorical bins of mean z-scores."""
    print("[plot_huc_level] Plotting HUC categorical map")
    state_gdf = gpd.read_file(os.path.join(root_dir, "shapefiles", "county_state", "cb_2024_us_state_20m.shp"))
    west_gdf = state_gdf[state_gdf["STUSPS"].isin(WESTERN_STATES)]
    west_union = west_gdf.union_all()

    huc_gdf = huc_gdf.copy()
    huc_gdf["mean_z"] = huc_mean_z.values

    bins = [-float("inf")] + list(CATEGORY_THRESHOLDS) + [float("inf")]
    huc_gdf["category"] = pd.cut(huc_gdf["mean_z"], bins=bins, labels=range(len(CATEGORY_LABELS)), include_lowest=True)
    huc_gdf["category_plot"] = huc_gdf["category"].astype(float)

    cmap = mcolors.ListedColormap(CATEGORY_COLORS)
    norm = mcolors.BoundaryNorm(np.arange(-0.5, len(CATEGORY_COLORS) + 0.5, 1.0), cmap.N)

    fig, ax = plt.subplots(figsize=(8.5, 7.5), subplot_kw=dict(projection=ccrs.PlateCarree()))
    _setup_map_canvas(ax, extent=MAP_EXTENT, state_gdf=state_gdf)

    # Plot unforecasted HUCs in neutral tone
    unforecasted = huc_gdf[huc_gdf["category_plot"].isna()]
    if not unforecasted.empty:
        unforecasted.plot(ax=ax, facecolor="#F4F3EF", edgecolor="#C8C7C0", linewidth=0.2, transform=ccrs.PlateCarree(), zorder=8)

    # Plot forecasted HUCs
    forecasted = huc_gdf[huc_gdf["category_plot"].notna()]
    if not forecasted.empty:
        forecasted.plot(
            column="category_plot",
            cmap=cmap,
            norm=norm,
            legend=False,
            ax=ax,
            edgecolor="#333333",
            linewidth=0.25,
            transform=ccrs.PlateCarree(),
            zorder=10
        )

    # Overlay western state boundaries
    west_gdf.boundary.plot(ax=ax, color="#333333", linewidth=0.8, transform=ccrs.PlateCarree(), zorder=20)
    gpd.GeoDataFrame(geometry=[west_union], crs=state_gdf.crs).boundary.plot(
        ax=ax, color="#1A1A1A", linewidth=1.3, transform=ccrs.PlateCarree(), zorder=21
    )

    if title is not None:
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#222222")

    _add_forecast_legend(ax, colors=CATEGORY_COLORS, labels=CATEGORY_LABELS, title="Precipitation Anomaly", loc="lower left", bbox=(0.02, 0.02))

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

def plot_county_level(ds: xr.Dataset, variable: str, title: str, output_path: str = "county_plot.png", extent=MAP_EXTENT):
    """Plot county-level categorical data from the dataset with state outlines."""
    print(f"[plot_county_level] Plotting {variable} at county level...")
    county_gdf = gpd.read_file(os.path.join(root_dir, "shapefiles", "county_state", "cb_2024_us_county_20m.shp"))
    state_gdf = gpd.read_file(os.path.join(root_dir, "shapefiles", "county_state", "cb_2024_us_state_20m.shp"))
    west_gdf = state_gdf[state_gdf["STUSPS"].isin(WESTERN_STATES)]
    west_union = west_gdf.union_all()

    county_gdf[variable] = ds[variable].values
    bins = [-np.inf] + list(CATEGORY_THRESHOLDS) + [np.inf]
    county_gdf["category_plot"] = (
        pd.cut(county_gdf[variable], bins=bins, labels=range(len(CATEGORY_LABELS)), include_lowest=True)
        .astype(float)
    )

    # Restrict active county forecasting to western states
    west_fips = west_gdf["STATEFP"].tolist()
    county_gdf["is_west"] = county_gdf["STATEFP"].isin(west_fips)

    fig, ax = plt.subplots(figsize=(8.5, 7.5), subplot_kw={"projection": ccrs.PlateCarree()})
    _setup_map_canvas(ax, extent=extent, state_gdf=state_gdf)

    cmap = mcolors.ListedColormap(CATEGORY_COLORS)
    bounds = np.arange(-0.5, len(CATEGORY_COLORS) + 0.5, 1)
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    # Other counties in neutral tone
    other_counties = county_gdf[~county_gdf["is_west"]]
    if not other_counties.empty:
        other_counties.plot(ax=ax, facecolor="#F4F3EF", edgecolor="#C8C7C0", linewidth=0.25, transform=ccrs.PlateCarree(), zorder=8)

    # Forecasted western counties
    west_counties = county_gdf[county_gdf["is_west"]]
    if not west_counties.empty:
        west_counties.plot(
            column="category_plot",
            ax=ax,
            cmap=cmap,
            norm=norm,
            edgecolor="#444444",
            linewidth=0.25,
            missing_kwds={"color": "#F4F3EF"},
            transform=ccrs.PlateCarree(),
            zorder=10
        )

    # Overlay western state boundaries
    west_gdf.boundary.plot(ax=ax, color="#1A1A1A", linewidth=1.1, transform=ccrs.PlateCarree(), zorder=20)

    if title is not None:
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#222222")

    _add_forecast_legend(ax, colors=CATEGORY_COLORS, labels=CATEGORY_LABELS, title="Precipitation Anomaly", loc="lower left", bbox=(0.02, 0.02))

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

def plot_state_level(ds: xr.Dataset, variable: str, title: str, output_path: str = "state_plot.png", extent=MAP_EXTENT):
    """Plot state-level categorical data from the dataset with state outlines."""
    print(f"[plot_state_level] Plotting {variable} at state level...")
    state_gdf = gpd.read_file(os.path.join(root_dir, "shapefiles", "county_state", "cb_2024_us_state_20m.shp"))
    state_gdf[variable] = ds[variable].values

    bins = [-np.inf] + list(CATEGORY_THRESHOLDS) + [np.inf]
    state_gdf["category_plot"] = (
        pd.cut(state_gdf[variable], bins=bins, labels=range(len(CATEGORY_LABELS)), include_lowest=True)
        .astype(float)
    )

    state_gdf["is_west"] = state_gdf["STUSPS"].isin(WESTERN_STATES)

    fig, ax = plt.subplots(figsize=(8.5, 7.5), subplot_kw={"projection": ccrs.PlateCarree()})
    _setup_map_canvas(ax, extent=extent, state_gdf=None)

    cmap = mcolors.ListedColormap(CATEGORY_COLORS)
    bounds = np.arange(-0.5, len(CATEGORY_COLORS) + 0.5, 1)
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    # Non-western states in neutral tone
    other_states = state_gdf[~state_gdf["is_west"]]
    if not other_states.empty:
        other_states.plot(ax=ax, facecolor="#F4F3EF", edgecolor="#C8C7C0", linewidth=0.6, transform=ccrs.PlateCarree(), zorder=8)

    # Forecasted western states
    west_states = state_gdf[state_gdf["is_west"]]
    if not west_states.empty:
        west_states.plot(
            column="category_plot",
            ax=ax,
            cmap=cmap,
            norm=norm,
            edgecolor="#1A1A1A",
            linewidth=1.2,
            missing_kwds={"color": "#F4F3EF"},
            transform=ccrs.PlateCarree(),
            zorder=10
        )

    if title is not None:
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#222222")

    _add_forecast_legend(ax, colors=CATEGORY_COLORS, labels=CATEGORY_LABELS, title="Precipitation Anomaly", loc="lower left", bbox=(0.02, 0.02))

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

def plot_sst_anomaly(sst_z: xr.DataArray,
                     title: str | None = None,
                     output_path: str = "figures/sst_anomaly_plot.png",
                     extent: tuple = (-180, 180, -20, 80),
                     central_longitude: float = 205.0,
                     vmin: float = -6.0,
                     vmax: float = 6.0,
                     sst_mode_scores_z: xr.DataArray | None = None):
    """
    Plot standardized SST anomalies across all longitudes (20°S to 80°N).

    Parameters:
        sst_z (xr.DataArray): Standardized SST anomaly field (lat, lon).
        title (str | None): Plot title.
        output_path (str): Filepath to save the figure.
        extent (tuple): Lon/lat bounding box [lon_min, lon_max, lat_min, lat_max] in degrees.
        central_longitude (float): Projection center (205° places North America / Pacific / Atlantic in view).
        vmin, vmax (float): Colorbar saturation limits in z-score units (default ±6σ for dynamic range).
    """
    print(f"[plot_sst_anomaly] Plotting standardized SST anomaly map -> {output_path}")
    sst_da = normalize_latlon(sst_z.copy())
    sst_da = sst_da.sortby("lat")
    # Wrap coordinates to continuous [0, 360) so the central Pacific crosses the dateline smoothly
    sst_0360 = sst_da.assign_coords(lon=(sst_da["lon"] % 360)).sortby("lon")

    # Add cyclic longitude point across 0..360 to eliminate any seam at 0°/360°
    raw_vals = sst_0360.transpose("lat", "lon").values
    raw_lons = sst_0360["lon"].values
    lats = sst_0360["lat"].values
    data_cyclic, lons_cyclic = cutil.add_cyclic_point(raw_vals, coord=raw_lons)
    Zm = np.ma.masked_invalid(data_cyclic)

    fig = plt.figure(figsize=(11, 6.1))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree(central_longitude=central_longitude))
    fig.subplots_adjust(bottom=0.29)

    # Base oceanic background
    ax.set_facecolor("#EBF2F7")

    # Balanced diverging contour levels avoiding over-saturation
    levels = np.linspace(vmin, vmax, 25)
    cmap = plt.cm.RdBu_r

    cf = ax.contourf(
        lons_cyclic, lats, Zm,
        levels=levels,
        cmap=cmap,
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=5,
    )

    # Zero contour line for neutral boundary
    ax.contour(
        lons_cyclic, lats, Zm,
        levels=[0.0],
        colors="#555555",
        linewidths=0.5,
        linestyles="--",
        transform=ccrs.PlateCarree(),
        zorder=6,
    )

    # Land and geographic overlays
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#EFEFEF", edgecolor="#888888", linewidth=0.5, zorder=10)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="#EBF2F7", edgecolor="#AAAAAA", linewidth=0.4, zorder=11)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="#222222", linewidth=0.7, zorder=12)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#999999", linewidth=0.4, linestyle=":", zorder=13)

    # Gridlines with degree formatting
    gl = ax.gridlines(
        draw_labels=True,
        dms=False,
        x_inline=False,
        y_inline=False,
        color="#CCCCCC",
        alpha=0.6,
        linestyle="--",
        zorder=15,
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 8.5, "color": "#444444"}
    gl.ylabel_style = {"size": 8.5, "color": "#444444"}

    # A full 360-degree span preserves all longitudes with the shifted projection.
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    if title is None:
        title = "Standardized Sea Surface Temperature Anomaly (NDJF)\nInput to MCA Precipitation Forecast Model"
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color="#1A1A1A")

    # Horizontal colorbar underneath the map
    cbar = fig.colorbar(
        cf,
        ax=ax,
        orientation="horizontal",
        pad=0.08,
        fraction=0.05,
        shrink=0.55,
        aspect=28,
        ticks=np.linspace(vmin, vmax, 7),
    )
    cbar.set_label(r"Standardized SST Anomaly ($\sigma$)", fontsize=9, fontweight="medium", color="#222222")
    cbar.ax.tick_params(labelsize=8)

    if sst_mode_scores_z is not None:
        mode1_score = float(sst_mode_scores_z.sel(mode=1).values)
        mode2_score = float(sst_mode_scores_z.sel(mode=2).values)

        def score_label(mode: int, score: float) -> str:
            if not np.isfinite(score):
                return f"MCA Mode {mode}: standardized SST score unavailable"
            return f"MCA Mode {mode}: standardized SST score (${score:+.2f}\\sigma$)"

        fig.text(0.5, 0.095, score_label(1, mode1_score),
                 ha="center", va="center", fontsize=9, color="#222222")
        fig.text(0.5, 0.055, score_label(2, mode2_score),
                 ha="center", va="center", fontsize=9, color="#222222")

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fig, ax

def plot_sst_coefficients(sst_coeff: xr.DataArray, output_path: str | None = None):
    """Plot the SST coefficient fields for MCA modes 1 and 2 side by side."""
    coeffs = sst_coeff.sel(mode=[1, 2]).transpose("mode", "lat", "lon")
    limit = float(np.nanmax(np.abs(coeffs.values)))
    if not np.isfinite(limit) or limit == 0:
        raise ValueError("SST coefficients for MCA modes 1 and 2 must contain finite, nonzero values.")

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 5.5),
        subplot_kw={"projection": ccrs.PlateCarree(central_longitude=-100)},
        constrained_layout=True,
    )
    image = None
    for ax, mode in zip(axes, (1, 2)):
        field = coeffs.sel(mode=mode)
        lon = ((field["lon"].values + 180) % 360) - 180
        order = np.argsort(lon)
        lon = lon[order]
        field_values = field.values[:, order]
        field_values, lon = cutil.add_cyclic_point(field_values, coord=lon)
        image = ax.pcolormesh(
            lon,
            field["lat"].values,
            field_values,
            transform=ccrs.PlateCarree(),
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            shading="auto",
        )
        ax.set_extent([-180, 180, -30, 70], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#EFEFEF", zorder=2)
        ax.coastlines(resolution="50m", linewidth=0.7, zorder=3)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.4, zorder=3)
        ax.set_title(f"MCA Mode {mode}: SST coefficients", fontweight="bold")
        gridlines = ax.gridlines(
            draw_labels=True,
            x_inline=False,
            y_inline=False,
            color="#CCCCCC",
            alpha=0.6,
            linestyle="--",
        )
        gridlines.top_labels = False
        gridlines.right_labels = False

    fig.colorbar(
        image,
        ax=axes,
        orientation="horizontal",
        fraction=0.07,
        pad=0.08,
        label="SST coefficient",
    )
    if output_path:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fig, axes

def plot_sst_alignment(sst_coeff: xr.DataArray, sst_z: xr.DataArray,
                       output_path: str = "figures/sst_alignment.png"):
    """Overlay sparse, smoothed MCA loading contours on standardized SST anomalies."""
    anomaly = _wrap_lon_0360(normalize_latlon(sst_z)).sortby("lat").transpose("lat", "lon")
    coeffs = _wrap_lon_0360(normalize_latlon(sst_coeff.sel(mode=[1, 2]))).sortby("lat")
    anomaly_values, anomaly_lon = cutil.add_cyclic_point(
        anomaly.values, coord=anomaly["lon"].values
    )
    smoothed = []
    for mode in (1, 2):
        field = coeffs.sel(mode=mode, drop=True).transpose("lat", "lon")
        # Repeat the globe so smoothing is periodic across the longitude seam.
        padded = xr.concat(
            [field.assign_coords(lon=field.lon - 360), field,
             field.assign_coords(lon=field.lon + 360)],
            dim="lon",
        )
        smooth = _nan_gaussian_smooth_deg(padded, sigma_deg=3.0).isel(
            lon=slice(field.sizes["lon"], 2 * field.sizes["lon"])
        )
        limit = float(np.nanmax(np.abs(smooth.values)))
        if not np.isfinite(limit) or limit == 0:
            raise ValueError(f"Mode {mode} has no finite, nonzero smoothed SST loadings.")
        smoothed.append((smooth, limit))

    fig, axes = plt.subplots(
        2, 1, figsize=(13, 9), constrained_layout=True,
        subplot_kw={"projection": ccrs.PlateCarree(central_longitude=205)},
    )
    for ax, mode, (smooth, limit) in zip(axes, (1, 2), smoothed):
        image = ax.contourf(
            anomaly_lon, anomaly.lat.values, np.ma.masked_invalid(anomaly_values),
            levels=np.linspace(-6, 6, 25), cmap="RdBu_r", extend="both",
            transform=ccrs.PlateCarree(),
        )
        loading_values, loading_lon = cutil.add_cyclic_point(
            smooth.values, coord=smooth.lon.values
        )
        levels = limit * np.array([-0.75, -0.5, -0.25, 0.25, 0.5, 0.75])
        contours = ax.contour(
            loading_lon, smooth.lat.values, np.ma.masked_invalid(loading_values),
            levels=levels, colors="#222222", linewidths=1.0,
            linestyles=["--", "--", "--", "-", "-", "-"],
            transform=ccrs.PlateCarree(), zorder=5,
        )
        ax.clabel(contours, fmt="%.3f", fontsize=7, inline=True)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#EFEFEF", zorder=6)
        ax.coastlines(resolution="50m", linewidth=0.6, zorder=7)
        ax.set_extent((-180, 180, -20, 80), crs=ccrs.PlateCarree())
        gridlines = ax.gridlines(
            draw_labels=True, x_inline=False, y_inline=False,
            color="#AAAAAA", alpha=0.4, linestyle=":",
        )
        gridlines.top_labels = False
        gridlines.right_labels = False
        ax.set_title(f"SST anomalies with MCA Mode {mode} loading contours")
    fig.colorbar(
        image, ax=axes, orientation="horizontal", fraction=0.045, pad=0.04,
        shrink=0.65, label=r"Standardized SST anomaly ($\sigma$)",
    )
    fig.supxlabel(
        "Loadings: solid positive; dashed negative | Gaussian smoothing: 3 degrees\n"
        "Contour magnitudes: 25%, 50%, 75% of each mode's maximum absolute smoothed loading",
        fontsize=9,
    )
    if output_path:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fig, axes

def plot_sst_scatter(sst_coeff: xr.DataArray, sst_z: xr.DataArray,
                     output_path: str | None = None):
    """Plot mode-1 and mode-2 loadings against SST anomalies at matching locations."""
    coeffs = _wrap_lon_0360(normalize_latlon(sst_coeff.sel(mode=[1, 2])))
    anomaly = _wrap_lon_0360(normalize_latlon(sst_z)).reindex_like(
        coeffs.isel(mode=0, drop=True)
    )
    x = coeffs.transpose("mode", "lat", "lon").values
    y = anomaly.transpose("lat", "lon").values
    valid = np.isfinite(x) & np.isfinite(y)
    for index, mode in enumerate((1, 2)):
        if not valid[index].any():
            raise ValueError(f"No matching finite mode-{mode} coefficients and SST anomalies to plot.")

    lon = coeffs["lon"].values
    pacific = (lon >= 120) & (lon < 290)
    atlantic = (lon >= 290) | (lon < 20)
    regions = (
        ("Other longitudes", ~(pacific | atlantic), "#888888"),
        ("Pacific (120E-70W)", pacific, "#2166AC"),
        ("Atlantic (70W-20E)", atlantic, "#D95F02"),
    )
    south_of_40 = np.broadcast_to(coeffs["lat"].values[:, np.newaxis] < 40, y.shape)
    sizes = np.where(south_of_40, 14.0, 1.0)
    opacity = np.where(south_of_40, 0.5, 0.08)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True,
                             constrained_layout=True)
    fig.supxlabel("Large dots: south of 40N; tiny, faint dots: at or north of 40N")
    for index, (ax, mode) in enumerate(zip(axes, (1, 2))):
        mask = valid[index]
        for label, region, color in regions:
            region_mask = mask & region[np.newaxis, :]
            ax.scatter(x[index][region_mask], y[region_mask],
                       s=sizes[region_mask], alpha=opacity[region_mask],
                       linewidths=0, color=color, label=label)
        ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
        ax.axvline(0, color="#555555", linewidth=0.8, linestyle="--")
        ax.set_xlabel(f"MCA Mode {mode} SST coefficient")
        ax.set_title(f"MCA Mode {mode}: coefficient vs. SST anomaly\n{mask.sum():,} grid locations")
        ax.legend(loc="upper left", markerscale=2)
    axes[0].set_ylabel(r"Standardized SST anomaly ($\sigma$)")
    if output_path:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fig, axes

def fetch_huc8_shapefiles(url: 
    str = "https://www.hydroshare.org/resource/b832a6c2f96541808444ec9562c5247e/data/contents/HUC8_CONUS/HUC8_US.shp",
                          
                    dest_dir: str | None = None,
                    force_download: bool = False) -> gpd.GeoDataFrame:
    """Ensure HUC8 shapefile exists locally and return as GeoDataFrame (EPSG:4326)."""
    print("[fetch_huc8_shapefiles] Preparing/Downloading HUC8 shapefile")
    if dest_dir is None:
        dest_dir = os.path.join(root_dir, "shapefiles", "huc8")
    os.makedirs(dest_dir, exist_ok=True)

    # look for existing shapefile in dest_dir
    shp_files = [p for p in os.listdir(dest_dir) if p.lower().endswith('.shp')]
    if shp_files and not force_download:
        shp_path = os.path.join(dest_dir, shp_files[0])
        gdf = gpd.read_file(shp_path)
        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=4326)
        return gdf.to_crs(epsg=4326)

    # download
    resp = requests.get(url)
    resp.raise_for_status()
    content = resp.content

    # If it's a zip file, extract
    if content[:4] == b'PK\x03\x04':
        with zipfile.ZipFile(BytesIO(content)) as zf:
            zf.extractall(dest_dir)
    else:
        # try saving the content as a .shp and attempt to fetch companions
        base_name = os.path.basename(url)
        if not base_name.lower().endswith('.shp'):
            # save as provided name
            shp_name = base_name
        else:
            shp_name = base_name
        shp_path = os.path.join(dest_dir, shp_name)
        with open(shp_path, 'wb') as f:
            f.write(content)

        # try common companions
        base_url_noext = url.rsplit('.', 1)[0]
        for ext in ('.dbf', '.shx', '.prj', '.cpg'):
            try_url = base_url_noext + ext
            try:
                r2 = requests.get(try_url)
                if r2.status_code == 200:
                    with open(os.path.join(dest_dir, os.path.basename(try_url)), 'wb') as f:
                        f.write(r2.content)
            except Exception:
                # ignore companion download failures
                pass

    # find a .shp in dest_dir
    shp_files = [p for p in os.listdir(dest_dir) if p.lower().endswith('.shp')]
    if not shp_files:
        raise FileNotFoundError(f"No .shp found in {dest_dir} after downloading {url}")
    shp_path = os.path.join(dest_dir, shp_files[0])

    gdf = gpd.read_file(shp_path)
    # ensure CRS exists and is WGS84
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    else:
        gdf = gdf.to_crs(epsg=4326)

    return gdf

def fetch_county_and_state_shapefiles():
    """
    Download and unzip county and state shapefiles from the Census Bureau.
    Ensures the required shapefiles are available locally.
    """
    # Define URLs and directories
    counties_url = "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_all_20m.zip"
    shapefiles_dir = os.path.join(root_dir, "shapefiles", "county_state")
    
    # Define the specific files we need
    needed_files = ["cb_2024_us_county_20m.zip", "cb_2024_us_state_20m.zip"]
    # Check if the needed files already exist in the directory
    if not all(os.path.exists(os.path.join(shapefiles_dir, file.replace(".zip", ".shp"))) for file in needed_files):
        print("Required county and state shapefiles are missing. Proceeding to download and extract.")

        # Download the main zip file if not already present
        os.makedirs(shapefiles_dir, exist_ok=True)
        main_zip_path = os.path.join(shapefiles_dir, "cb_2024_us_all_20m.zip")
        if not os.path.exists(main_zip_path):
            print(f"Downloading {counties_url}...")
            response = requests.get(counties_url)
            response.raise_for_status()
            with open(main_zip_path, "wb") as f:
                f.write(response.content)

        # Unzip the main file
        print(f"Unzipping {main_zip_path}...")
        with zipfile.ZipFile(main_zip_path, 'r') as zip_ref:
            zip_ref.extractall(shapefiles_dir)

        # Unzip the needed files
        for file in needed_files:
            file_path = os.path.join(shapefiles_dir, file)
            if os.path.exists(file_path):
                print(f"Unzipping {file_path}...")
                with zipfile.ZipFile(file_path, 'r') as zip_ref:
                    zip_ref.extractall(shapefiles_dir)

        # Delete any .zip files remaining in shapefiles_dir
        for file in os.listdir(shapefiles_dir):
            if file.endswith(".zip"):
                try:
                    os.remove(os.path.join(shapefiles_dir, file))
                    print(f"Deleted: {file}")
                except OSError as e:
                    print(f"Error deleting {file}: {e}")
        
    county_shp = os.path.join(shapefiles_dir, needed_files[0].replace(".zip", ".shp"))
    state_shp = os.path.join(shapefiles_dir, needed_files[1].replace(".zip", ".shp"))

    # Load GeoDataFrames
    gdf_county = gpd.read_file(county_shp).to_crs(epsg=4326)
    gdf_state = gpd.read_file(state_shp).to_crs(epsg=4326)

    return gdf_state, gdf_county

def fetch_latest_forecast_anomaly(
    season_start_year: int | None = None,
    detrend_sst: bool = True,
) -> xr.DataArray:
    """Download latest CPC glbSSTMon.nc and compute NDJF mean standardized SST anomaly.

    If ``season_start_year`` is supplied, it defines the winter start year and the
    season is treated as Nov <season_start_year> through Feb <season_start_year + 1>.
    If ``detrend_sst`` is True, remove the historical linear trend change from the
    CPC anomaly, relative to the midpoint of its climatology period.
    """
    print("[fetch_latest_forecast_anomaly] Fetching latest CPC glbSSTMon and computing NDJF anomaly")
    glb_url = "https://www.cpc.ncep.noaa.gov/products/CFSv2/dataInd1/glbSSTMon.nc"
    today = datetime.utcnow()
    tag = today.strftime("%Y_%m_%d")
    out_dir = os.path.join(root_dir, "sst", "cfs_cpc_sst")
    os.makedirs(out_dir, exist_ok=True)
    fname = f"glbSSTMon_{tag}.nc"
    local_path = os.path.join(out_dir, fname)

    if not os.path.exists(local_path):
        r = requests.get(glb_url, timeout=120)
        if r.status_code != 200:
            raise RuntimeError(f"Failed to download glbSSTMon.nc {glb_url} (status {r.status_code})")
        with open(local_path, "wb") as f:
            f.write(r.content)

    ds = xr.open_dataset(local_path)
    anom = ds["anom"]

    if season_start_year is not None:
        winter_start_year = int(season_start_year)
        winter_end_year = winter_start_year + 1
    elif today.month in [1, 2]:
        # Jan/Feb: winter is Nov last year - Feb this year
        winter_start_year = today.year - 1
        winter_end_year = today.year
    else:
        # Mar-Dec: winter is Nov this year - Feb next year
        winter_start_year = today.year
        winter_end_year = today.year + 1

    # Build list of datetime64 months for NDJF
    months = [
        (winter_start_year, 11),
        (winter_start_year, 12),
        (winter_end_year, 1),
        (winter_end_year, 2),
    ]
    wanted_times = [np.datetime64(f"{y}-{m:02d}-01") for y, m in months]

    # Find which times are available in the file
    available_times = [t for t in wanted_times if t in anom["time"].values]
    if not available_times:
        raise RuntimeError("No NDJF months available in glbSSTMon.nc for current winter.")

    # Average over available months, squeeze to (lat, lon)
    anom_sel = anom.sel(time=available_times).mean("time").squeeze()

    # Interpolate to MCA grid using periodic longitude padding to prevent dateline NaN seams
    anom_padded = _pad_lon_periodic(normalize_latlon(anom_sel), lon_dim="lon")
    std_dt = normalize_latlon(mca_res["sst_std_dt"]).sortby("lat")
    std_0360 = _wrap_lon_0360(std_dt)

    anom_interp_0360 = anom_padded.interp(lat=std_0360["lat"], lon=std_0360["lon"])
    anom_interp = anom_interp_0360.assign_coords(lon=(((anom_interp_0360["lon"] + 180) % 360) - 180)).sortby("lon")

    if detrend_sst:
        climatology_period = anom.attrs.get("climatoloy_period") or anom.attrs.get("climatology_period")
        try:
            climatology_start, climatology_end = map(int, climatology_period.split("-"))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "Cannot detrend CFS SST anomalies: CPC climatology period is missing or invalid."
            ) from exc

        climatology_midpoint = (climatology_start + climatology_end) / 2
        sst_trend_slope = normalize_latlon(mca_res["sst_coef"].sel(degree=1))
        sst_trend_slope = sst_trend_slope.assign_coords(
            lon=(((sst_trend_slope["lon"] + 180) % 360) - 180)
        ).sortby("lat").sortby("lon")
        trend_change = sst_trend_slope * (winter_end_year - climatology_midpoint)
        anom_interp = anom_interp - trend_change
        print(
            f"[fetch_latest_forecast_anomaly] Removed SST trend change for {winter_end_year} "
            f"relative to CPC climatology midpoint {climatology_midpoint:g}"
        )

    std_safe = xr.where(np.abs(std_dt) > 1e-6, std_dt, np.nan)
    anom_z = anom_interp / std_safe
    
    return anom_z

def fetch_and_process_obs_sst(season_end_year: int | None = None):
    """Fetch daily OISST for NDJF and return seasonal mean SST on MCA grid."""
    print(f"[fetch_and_process_obs_sst] Fetching OISST NDJF for season_end_year={season_end_year}")
    # Define the base URL and the target folder
    base_url = "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/"
    target_folder = os.path.join(root_dir, "sst/obs/")

    # Determine the current year and month
    today = datetime.now()

    if season_end_year is None:
        if today.month >= 10:
            season_end_year = today.year + 1
        else:
            season_end_year = today.year

    season_months = (
        (season_end_year - 1, 11),  # November of previous year
        (season_end_year - 1, 12),  # December of previous year
        (season_end_year, 1),       # January of target year
        (season_end_year, 2),       # February of target year
    )

    # Create the target folder if it doesn't exist
    os.makedirs(target_folder, exist_ok=True)

    # List to store the paths of downloaded files
    downloaded_files = []

    # Loop through each forecast month
    for year, month in season_months:
        yyyymm = f"{year:04d}{month:02d}"
        # Construct the URL for the directory
        month_url = f"{base_url}{yyyymm}/"

        # Loop through each valid day of the month.
        days_in_month = calendar.monthrange(year, month)[1]
        for day in range(1, days_in_month + 1):
            # Construct the file name
            day_str = f"{day:02d}"  # Format day as two digits
            base_name = f"oisst-avhrr-v02r01.{yyyymm}{day_str}"
            final_name = f"{base_name}.nc"
            prelim_name = f"{base_name}_preliminary.nc"
            final_url = f"{month_url}{final_name}"
            prelim_url = f"{month_url}{prelim_name}"
            final_path = os.path.join(target_folder, final_name)
            prelim_path = os.path.join(target_folder, prelim_name)

            # Check if the file's date is in the future.
            file_date = datetime.strptime(f"{yyyymm}{day_str}", "%Y%m%d")
            if file_date > datetime.now():
                break  # Stop the loop for this month entirely

            # If final file already on disk, keep it and drop any preliminary copy
            if os.path.exists(final_path):
                downloaded_files.append(final_path)
                if os.path.exists(prelim_path):
                    try:
                        os.remove(prelim_path)
                    except OSError:
                        pass
                continue

            # If preliminary file exists, check if the final version is available
            if os.path.exists(prelim_path):
                try:
                    response_final = requests.get(final_url, timeout=10)
                    if response_final.status_code == 200:
                        with open(final_path, "wb") as f:
                            f.write(response_final.content)
                        downloaded_files.append(final_path)
                        try:
                            os.remove(prelim_path)
                        except OSError:
                            pass
                        print(f"Replaced preliminary with final: {final_name}")
                        continue
                except Exception as e:
                    print(f"Error checking final version for {prelim_name}: {e}")

            # Attempt to download the final (non-preliminary) file
            try:
                response_final = requests.get(final_url, timeout=10)
            except Exception as e:
                response_final = None
                print(f"Error downloading {final_url}: {e}")

            if response_final is not None and response_final.status_code == 200:
                with open(final_path, "wb") as f:
                    f.write(response_final.content)
                downloaded_files.append(final_path)
                if os.path.exists(prelim_path):
                    try:
                        os.remove(prelim_path)
                    except OSError:
                        pass
                print(f"Downloaded: {final_name}")
                continue

            # If final not available, fall back to preliminary
            if os.path.exists(prelim_path):
                downloaded_files.append(prelim_path)
                continue

            try:
                response_prelim = requests.get(prelim_url, timeout=10)
                if response_prelim.status_code == 200:
                    with open(prelim_path, "wb") as f:
                        f.write(response_prelim.content)
                    downloaded_files.append(prelim_path)
                    print(f"Downloaded: {prelim_name}")
                else:
                    print(f"File not available online: {final_url} or {prelim_url}")
            except Exception as e:
                print(f"Error downloading {prelim_url}: {e}")

    # Calculate the arithmetic mean of SST data
    sst_data = []
    for file_path in downloaded_files:
        try:
            # Open the NetCDF file using xarray
            ds = xr.open_dataset(file_path)
            # Extract the SST variable and append to the list
            sst_data.append(ds['anom'])
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    # Combine all SST data and calculate the mean
    if sst_data:
        combined_sst = xr.concat(sst_data, dim="time")  
        season_mean = combined_sst.mean(dim="time").squeeze()

        season_mean = normalize_latlon(season_mean)
        season_mean = season_mean.sortby("lat") 
        season_mean_padded = _pad_lon_periodic(season_mean, lon_dim="lon")

        target_grid = _wrap_lon_0360(normalize_latlon(mca_res["sst_mean_dt"])).sortby("lat")
        season_mean_interp = season_mean_padded.interp(lat=target_grid["lat"], lon=target_grid["lon"])

        return season_mean_interp
    else:
        print("No SST data available to calculate the mean.")
        return None
    
def mca_forecast_precip_from_sst(new_sst_z: xr.DataArray, mca_res: dict, modes=(1, 2)) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Inputs:
      new_sst_z: detrended, z-scored SST Nov–Feb for one season (lat, lon)
                 IMPORTANT: use the same training detrend and z-score stats.
      mca_res:   output from run_mca (must include coeffs and pr_on_sst_*).
      modes:     modes to use in reconstruction (e.g., (1,) or (1,2))
    Returns:
      pr_pred_z: predicted precip anomaly in z-units on MCA precip grid (lat, lon)
      sst_score_obs: projected SST scores for the new season (mode)
      pr_score_pred: predicted precip scores (mode)
    """
    modes = list(modes)
    # Align to MCA SST grid
    sst_coeff = mca_res["sst_coeff"]          # (mode, lat, lon)
    pr_coeff  = mca_res["precip_coeff"]       # (mode, lat, lon)
    sst_grid  = sst_coeff.isel(mode=0, drop=True)
    pr_grid  = pr_coeff.isel(mode=0, drop=True)
    
    X = new_sst_z.reindex_like(sst_grid)

    # Quick diagnostic: plot precip loading (Mode 1) over lon 200â300E
    pr = mca_res["precip_coeff"].isel(mode=1, drop=True).load()
    pr_sub = pr.sel(lon=slice(200, 300), lat=slice(30,60))

  
    # Area weights and stack (ensure (space,) order)
    wx = _area_weights(X["lat"])
    Xw = (X * wx)
    x_da = Xw.stack(space=("lat", "lon")).transpose("space")
    x_vec = x_da.fillna(0.0).values  # (Ns,)

    # Stack eigenvectors with explicit (space, mode) order
    U_da = mca_res["sst_coeff"].stack(space=("lat", "lon")).transpose("space", "mode").fillna(0.0)  # (Ns, K)
    V_da = mca_res["precip_coeff"].stack(space=("lat", "lon")).transpose("space", "mode").fillna(0.0)  # (Np, K)
    U = U_da.values
    V = V_da.values

    # Sanity checks
    assert x_vec.ndim == 1, f"x_vec shape {x_vec.shape}"
    assert U.shape[0] == x_vec.size, f"U first dim {U.shape[0]} != x_vec {x_vec.size}"

    # Project to get observed SST scores for all modes (raw, not z-scored):
    # solve U @ s ≈ x in least squares to handle non-orthonormal loadings
    sst_scores_all = np.linalg.lstsq(U, x_vec, rcond=None)[0]  # (K,)
    sst_score_obs = xr.DataArray(
        sst_scores_all, dims=("mode",), coords={"mode": U_da["mode"]}, name="sst_score_obs"
    )

    # Predict precip scores via per-mode regression
    a = mca_res["pr_on_sst_slope"].sel(mode=modes).values   # (M,)
    b = mca_res["pr_on_sst_intercept"].sel(mode=modes).values
    pr_score_pred_vals = b + a * sst_score_obs.sel(mode=modes).values
    pr_score_pred = xr.DataArray(pr_score_pred_vals, dims=("mode",), coords={"mode": modes}, name="precip_score_pred")

    # Reconstruct precip z-anomaly field on MCA precip domain
    mode_idx = np.array([int(m) - 1 for m in modes])
    V_sub = V[:, mode_idx]  # (Np, M)
    y_vec = V_sub @ pr_score_pred.values  # (Np,)
    pr_pred_partial = xr.DataArray(
        y_vec,
        dims=("space",),
        coords={"space": V_da["space"]},
        name="precip_anom_z_pred"
    ).unstack("space")
    # Ensure outside the forecast domain stays NaN instead of defaulting to zero
    ta = xr.full_like(pr_grid, np.nan)
    pr_pred_on_grid = pr_pred_partial.reindex_like(pr_grid)
    pr_pred_z = ta.where(np.isnan(pr_pred_on_grid), pr_pred_on_grid)

    return pr_pred_z, sst_score_obs, pr_score_pred

def mca_forecast_historical(year: int):
    """
    Perform MCA forecast for a historical year and plot the results.

    Parameters:
        year (int): The target year for the forecast.
    """
    # Load the pre-saved z-scored SST data
    sst_novfeb_z = xr.open_dataset(os.path.join(root_dir, "sst_novfeb_z.nc"))

    # Extract the corresponding year
    if year not in sst_novfeb_z["year"]:
        raise ValueError(f"Year {year} not found in the z-scored SST dataset.")

    new_sst_z = sst_novfeb_z.sel(year=year).squeeze()

    # Extract the DataArray from the Dataset
    if isinstance(new_sst_z, xr.Dataset):
        new_sst_z = new_sst_z["__xarray_dataarray_variable__"]

    # Perform MCA forecast
    pr_pred_z, sst_score_obs, pr_score_pred = mca_forecast_precip_from_sst(new_sst_z, mca_res, modes=(1, 2))
    return pr_pred_z, sst_score_obs, pr_score_pred

def mca_forecast_this_year_from_obs():
    """
    Perform MCA forecast for the current year using observed SST data.

    """
    today = datetime.now()
    if today.month >= 10:  # October to December
        target_year = today.year + 1
    else:  # January to September
        target_year = today.year

    season_sst = fetch_and_process_obs_sst(season_end_year=target_year)
    if season_sst is None:
        raise RuntimeError("Observed SST data unavailable for current season")

    new_sst_z, current_year_obs_sst_anomaly = detrend_and_zscore_sst(
        season_sst, target_year, return_anomaly=True, detrend=True)

    pr_pred_z, sst_score_obs, pr_score_pred = mca_forecast_precip_from_sst(new_sst_z, mca_res, modes=(1, 2))
    
    return pr_pred_z, sst_score_obs, pr_score_pred, current_year_obs_sst_anomaly

def mca_forecast_this_year_from_cfs(
    season_start_year: int | None = None,
    detrend_sst: bool = True,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
    """Wrapper: fetch CFS NDJF SST, detrend/z-score, run MCA, return precip forecast.

    Parameters
    ----------
    season_start_year : int | None
        Optional winter start year. Example: ``season_start_year=2026`` means the
        forecast uses Nov 2026 through Feb 2027.
    detrend_sst : bool
        Remove historical SST trend change relative to the CPC anomaly climatology.

    Returns:
        pr_pred_z: precip anomaly (z) (lat, lon)
        sst_z: detrended/z-scored SST used for forecast
        sst_score_obs: MCA SST scores
        pr_score_pred: predicted precip scores
    """
    sst_z = fetch_latest_forecast_anomaly(
        season_start_year=season_start_year,
        detrend_sst=detrend_sst,
    )
    # Strip extraneous dimensions (e.g., lev, ens) if present
    for dim in ["lev", "ens"]:
        if dim in sst_z.dims and sst_z.sizes[dim] == 1:
            sst_z = sst_z.isel({dim: 0})
    # Ensure only lat/lon remain
    sst_z = sst_z.squeeze()
    pr_pred_z, sst_score_obs, pr_score_pred = mca_forecast_precip_from_sst(sst_z, mca_res, modes=(1,2))

    return pr_pred_z, sst_z, sst_score_obs, pr_score_pred

def make_title(method: str, level: str | None = None, season_end_year: int | None = None) -> str:
    """Create clean, professional plot titles noting period, method, and aggregation level."""
    if season_end_year is not None:
        period = f"Dec {season_end_year - 1} – Mar {season_end_year}"
    else:
        now = datetime.now()
        if now.month >= 10:
            period = f"Dec {now.year} – Mar {now.year + 1}"
        else:
            period = f"Dec {now.year - 1} – Mar {now.year}"
    
    level_str = f" ({level})" if level else ""
    return f"Precipitation Outlook: {period}\nMCA Forecast based on {method}{level_str}"

def aggregate_and_save_forecast(method: str, pr_pred_z: xr.DataArray, gdf_huc: gpd.GeoDataFrame, gdf_county: gpd.GeoDataFrame, gdf_state: gpd.GeoDataFrame, out_base: str, sst_z: xr.DataArray | None = None) -> str:
    """Aggregate an already-computed forecast and save to NetCDF. Returns nc file path."""
    print(f"[aggregate_and_save_forecast] Aggregating forecast for method: {method}")
    nc_path = out_base + ".nc"
    ds = aggregate_huc_county_state_to_netcdf(pr_pred_z, huc_gdf=gdf_huc, county_gdf=gdf_county, state_gdf=gdf_state, sst_z=sst_z, out_path=nc_path)
    # Determine actual path written: prefer provided path if exists, else outputs/fallback
    final_path = nc_path if os.path.exists(nc_path) else os.path.join(root_dir, "outputs", os.path.basename(nc_path))
    print(f"[aggregate_and_save_forecast] Wrote {final_path}")
    return final_path

def plot_from_netcdf(nc_path: str, method: str, gdf_huc: gpd.GeoDataFrame, gdf_county: gpd.GeoDataFrame, gdf_state: gpd.GeoDataFrame, out_base: str, season_end_year: int | None = None, sst_mode_scores_z: xr.DataArray | None = None) -> list[str]:
    """Read aggregated NetCDF and generate plots from it (HUC, county/state, categorical map, SST anomaly)."""
    print(f"[plot_from_netcdf] Reading {nc_path} and generating plots")
    ds = xr.open_dataset(nc_path)
    generated_pngs = []

    # HUC/County/State plots from dataset
    huc_plot = f"figures/{out_base}_huc_plot.png"
    plot_huc_level(gdf_huc, ds["huc_mean_z"], title=make_title(method=method, level="HUC8 Basins", season_end_year=season_end_year), legend_kwds={}, output_path=huc_plot)
    generated_pngs.append(huc_plot)
    county_plot = f"figures/{out_base}_county_plot.png"
    plot_county_level(ds, "county_mean_z", title=make_title(method=method, level="Counties", season_end_year=season_end_year), output_path=county_plot)
    generated_pngs.append(county_plot)
    state_plot = f"figures/{out_base}_state_plot.png"
    plot_state_level(ds, "state_mean_z", title=make_title(method=method, level="States", season_end_year=season_end_year), output_path=state_plot)
    generated_pngs.append(state_plot)

    # Categorical lat/lon plot from saved grid
    if "grid_pr_pred_z" in ds:
        pr_da = xr.DataArray(
            ds["grid_pr_pred_z"].values,
            coords={"lat": ds["lat"].values, "lon": ds["lon"].values},
            dims=("lat", "lon"),
            name="precip_z"
        )
        th = ds.get("category_grid")
        thresholds = CATEGORY_THRESHOLDS
        if th is not None:
            thr = th.attrs.get("thresholds")
            try:
                if thr is not None:
                    thresholds = tuple(np.array(thr).tolist())
            except Exception:
                pass
        latlon_plot = f"figures/{out_base}_latlon_plot.png"
        categorical_z_map(
            pr_da,
            sigma_deg=0.45,
            thresholds=thresholds,
            title=make_title(method=method, season_end_year=season_end_year),
            output_path=latlon_plot,
        )
        generated_pngs.append(latlon_plot)
    else:
        print("[plot_from_netcdf] grid_pr_pred_z not found in dataset; skipping lat/lon categorical plot")

    # SST anomaly plot from saved SST field
    if "sst_pred_z" in ds:
        sst_da = xr.DataArray(
            ds["sst_pred_z"].values,
            coords={"lat": ds["lat_sst"].values, "lon": ds["lon_sst"].values},
            dims=("lat", "lon"),
            name="sst_z"
        )
        sst_period = f"Nov {season_end_year - 1} – Feb {season_end_year}" if season_end_year else "Nov–Feb"
        sst_title = f"Standardized SST Anomaly ({sst_period})\nInput to MCA Forecast Model ({method})"
        sst_plot = f"figures/{out_base}_sst_plot.png"
        plot_sst_anomaly(
            sst_da,
            sst_mode_scores_z=sst_mode_scores_z,
            title=sst_title,
            output_path=sst_plot
        )
        generated_pngs.append(sst_plot)
    else:
        print("[plot_from_netcdf] sst_pred_z not found in dataset; skipping SST anomaly plot")

    return generated_pngs
    
#%% #####################################################
# USE CASE EXAMPLES -------------------------------------
#########################################################

def default_season_start_year(today: datetime | None = None) -> int:
    """Winter start year: Jan/Feb belong to last year's winter, Mar-Dec to this year's."""
    today = today or datetime.now()
    return today.year - 1 if today.month in (1, 2) else today.year


# Simplified CFS forecast case
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season-start-year", type=int, default=None,
                        help="Winter start year (2026 = Nov 2026-Feb 2027 SST, Dec 2026-Mar 2027 precip). "
                             "Default: current winter based on today's date.")
    args = parser.parse_args()

    # read shapefiles, downloading if necessary (first run only)
    gdf_huc = fetch_huc8_shapefiles()
    gdf_state, gdf_county = fetch_county_and_state_shapefiles()

    # Load the pre-built MCA weights; mca_res is a module-level global used by the forecast functions
    mca_res = load_mca_artifacts(root_dir)

    forecast_start_year = args.season_start_year or default_season_start_year()
    print(f"[main] Forecasting winter {forecast_start_year}-{forecast_start_year + 1}")
    detrend_forecast_sst = True
    fcst_da, sst_z, sst_scores, pr_scores = mca_forecast_this_year_from_cfs(
        season_start_year=forecast_start_year,
        detrend_sst=detrend_forecast_sst,
    )
    if not np.isfinite(mca_res["sst_score_std"].values).all() or (mca_res["sst_score_std"].values <= 0).any():
        raise RuntimeError("MCA training SST score standard deviations must be finite and positive.")
    sst_scores_z = (sst_scores - mca_res["sst_score_mean"]) / mca_res["sst_score_std"]
    base = "precip_from_forecast_sst"
    fcst_end_year = forecast_start_year + 1
    nc = aggregate_and_save_forecast(method="forecast SSTs", pr_pred_z=fcst_da, gdf_huc=gdf_huc, gdf_county=gdf_county, gdf_state=gdf_state, out_base=base, sst_z=sst_z)
    # Extra metadata so plot_forecast.py can rebuild every figure from the NetCDF alone
    xr.Dataset({"sst_mode_score_z": sst_scores_z.rename("sst_mode_score_z").assign_attrs(
        long_name="Standardized MCA SST mode scores of the forecast SST field",
        units="z",
    )}).to_netcdf(nc, mode="a")
    with netCDF4.Dataset(nc, "a") as nc_file:
        nc_file.setncatts({
            "season_start_year": np.int32(forecast_start_year),
            "season_end_year": np.int32(fcst_end_year),
            "sst_season": f"Nov {forecast_start_year} - Feb {fcst_end_year}",
            "precip_season": f"Dec {forecast_start_year} - Mar {fcst_end_year}",
            "sst_source": "CPC CFSv2 glbSSTMon.nc",
            "created_utc": datetime.now(dt_timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        })
    print(f"[main] Wrote {os.path.join(root_dir, nc)}")

# %%

# %%
