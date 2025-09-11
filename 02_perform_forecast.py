
import os
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter
import matplotlib.patches as mpatches

root_dir = "/uufs/chpc.utah.edu/common/home/u0660911/github/mca-precip-forecast/"
artifacts_path = os.path.join(root_dir, "mca_training_artifacts.nc")
art = xr.open_dataset(artifacts_path)

# Rebuild MCA package from artifacts
mca_res = {
    "sst_coeff": art["sst_coeff"].rename({"lat_sst": "lat", "lon_sst": "lon"}),
    "precip_coeff": art["precip_coeff"].rename({"lat_pr": "lat", "lon_pr": "lon"}),
    "pr_on_sst_slope": art["pr_on_sst_slope"],
    "pr_on_sst_intercept": art["pr_on_sst_intercept"],
}
# Means/stds for precip (for mm and % anomaly)
pr_mean_dt = art["pr_mean_dt"].rename({"lat_pr": "lat", "lon_pr": "lon"})
pr_std_dt  = art["pr_std_dt"].rename({"lat_pr": "lat", "lon_pr": "lon"})

# Means/stds for SST z-scoring
sst_mean_dt = art["sst_mean_dt"].rename({"lat_sst": "lat", "lon_sst": "lon"})
sst_std_dt  = art["sst_std_dt"].rename({"lat_sst": "lat", "lon_sst": "lon"})
# SST detrend coefs (degree=0 intercept, degree=1 slope vs index)
sst_coef = art["sst_polyfit_coefficients"].rename({"lat_sst": "lat", "lon_sst": "lon"})

def normalize_latlon(ds: xr.Dataset | xr.DataArray):
    dd = ds
    if "latitude" in dd.dims: dd = dd.rename({"latitude": "lat"})
    if "longitude" in dd.dims: dd = dd.rename({"longitude": "lon"})
    if "Latitude" in getattr(dd, "dims", {}): dd = dd.rename({"Latitude": "lat"})
    if "Longitude" in getattr(dd, "dims", {}): dd = dd.rename({"Longitude": "lon"})
    if isinstance(dd, xr.Dataset):
        if "latitude" in dd.coords: dd = dd.rename({"latitude": "lat"})
        if "longitude" in dd.coords: dd = dd.rename({"longitude": "lon"})
    return dd

def _area_weights(lat_da: xr.DataArray) -> xr.DataArray:
    w = np.sqrt(np.cos(np.deg2rad(lat_da)))
    return xr.where(w > 0, w, 0.0)

def build_sst_novfeb_for_year(hadsst_path: str, season_end_year: int) -> xr.DataArray:
    # Compute Nov–Feb seasonal mean for a given season_end_year
    ds = xr.open_dataset(hadsst_path)
    ds = normalize_latlon(ds)
    sst = ds["tos"]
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

def detrend_and_zscore_sst(season_sst: xr.DataArray, season_year: int) -> xr.DataArray:
    # Use saved linear trend coefs (degree=0,1) and training z-score stats
    # Map year to its training index (must be within training range)
    if season_year not in art["year_index"]["year"]:
        raise ValueError(f"Year {season_year} not in training range for detrend.")
    t_idx = float(art["year_index"].sel(year=season_year))
    c0 = sst_coef.sel(degree=0)
    c1 = sst_coef.sel(degree=1)
    trend = c0 + c1 * t_idx
    sst_dt = season_sst.reindex_like(trend) - trend
    sst_z = (sst_dt - sst_mean_dt.reindex_like(sst_dt)) / sst_std_dt.reindex_like(sst_dt)
    return sst_z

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
    sst_grid = sst_coeff.isel(mode=0, drop=True)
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
    pr_pred_z = xr.DataArray(
        y_vec,
        dims=("space",),
        coords={"space": V_da["space"]},
        name="precip_anom_z_pred"
    ).unstack("space").reindex_like(pr_grid)

    return pr_pred_z, sst_score_obs, pr_score_pred

def _nan_gaussian_smooth_deg(da: xr.DataArray, sigma_deg: float = 1.0) -> xr.DataArray:
    """NaN-aware Gaussian smoothing using degree-based sigma (works on 2D lat/lon arrays)."""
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
    out = np.where(den > den_thresh, num / den, np.nan)
    # restore original land/sea mask: anywhere original was NaN remain NaN
    out = np.where(mask_orig > 0.5, out, np.nan)
    return xr.DataArray(out, dims=da.dims, coords=da.coords, name=da.name)



def categorical_z_map(pr_pred_z: xr.DataArray,
                      sigma_deg: float = 1.0,
                      thresholds=( -1.5, -0.5, 0.5, 1.5 ),
                      labels=(
                          "Far below average",
                          "Below average",
                          "Average",
                          "Above average",
                          "Far above average"
                      ),
                      colors=("#7F3B08", "#F2A65A", "#F7F7F7", "#A6D96A", "#006837"),
                      extent=(-130, -100, 30, 50),
                      title: str | None = None):
    """
    Make categorical map of z-scores:
      - pr_pred_z: z-anomaly DataArray (lat, lon)
      - thresholds: tuple of 4 cut points -> 5 categories (symmetric use recommended)
      - returns: (cat_da, fig, ax) where cat_da has integer category codes 0..4 (NaN preserved)
    """
    # Smooth (respecting NaNs)
    pr_s = _nan_gaussian_smooth_deg(pr_pred_z, sigma_deg=sigma_deg)

    # bins -> use np.digitize with bins = thresholds
    bins = list(thresholds)
    data = pr_s.values
    cat = np.full_like(data, fill_value=np.nan, dtype=float)  # float to allow NaN
    valid = np.isfinite(data)
    if valid.any():
        cat_vals = np.digitize(data[valid], bins=bins)  # 0..4
        cat[valid] = cat_vals

    # Build DataArray of integer categories (NaNs preserved)
    cat_da = xr.DataArray(cat, dims=pr_s.dims, coords=pr_s.coords, name="precip_z_cat")

    # Prepare plotting colormap / norm (discrete)
    cmap = mcolors.ListedColormap(colors)
    bounds = np.arange(-0.5, len(colors) + 0.5, 1.0)
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    # Plotting
    fig, ax = plt.subplots(figsize=(9, 6), subplot_kw=dict(projection=ccrs.PlateCarree(central_longitude=-100)))
    # Prepare smooth contouring: use the smoothed continuous field (pr_s) and contour using the thresholds
    # mask invalids so contourf doesn't bleed over NaNs
    levels = [-10.0] + list(thresholds) + [10.0]   # wide endpoints to capture extremes
    cmap = mcolors.ListedColormap(colors)
    bnorm = mcolors.BoundaryNorm(levels, cmap.N)
    Z = pr_s.transpose("lat", "lon").values
    Lon = pr_s["lon"].values
    Lat = pr_s["lat"].values
    Zm = np.ma.masked_invalid(Z)
    # filled contour (smooth boundaries)
    cf = ax.contourf(Lon, Lat, Zm, levels=levels, cmap=cmap, norm=bnorm,
                     transform=ccrs.PlateCarree(), extend="both", alpha=0.95)
    # optional contour lines for category edges
    cs = ax.contour(Lon, Lat, Zm, levels=thresholds, colors="k", linewidths=0.6,
                    transform=ccrs.PlateCarree(), linestyles="-")
    # ensure coastlines/states and axis limits after contouring
    ax.coastlines(resolution="50m")
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.6, edgecolor="black")
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    if title is None:
        title = "Forecast precipitation categories (z-score bins)"
    ax.set_title(title)
    
    # Legend: create patches for category colors/labels
    patches = [mpatches.Patch(facecolor=colors[i], edgecolor="k", label=labels[i]) for i in range(len(labels))]
    # Reverse the order of the legend so wetter (green) is at the top and drier (brown) is at the bottom
    ax.legend(handles=patches[::-1], loc="center left", bbox_to_anchor=(1.02, 0.5), framealpha=0.9)
    plt.tight_layout()
        
    return cat_da, fig, ax

# Example usage: forecast for a season within training range
hadsst_path = os.path.join(root_dir, "HadSST.4.1.1.0_median.nc")
# target_year = int(art["year_index"]["year"].max().item())
target_year = 1983
season_sst = build_sst_novfeb_for_year(hadsst_path, target_year)
new_sst_z = detrend_and_zscore_sst(season_sst, target_year)
pr_pred_z, sst_score_obs, pr_score_pred = mca_forecast_precip_from_sst(new_sst_z, mca_res, modes=(1, 2))



cat_da, fig, ax = categorical_z_map(pr_pred_z,
                                    sigma_deg=0.1,
                                    thresholds=(-.75, -0.25, 0.25, .75),
                                    title=f"Precipitation forecast: Dec {target_year-1} - Mar {target_year}")
plt.savefig('example_forecast.png', dpi=300, bbox_inches="tight")

