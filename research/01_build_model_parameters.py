"""
Script: perform_sst_precip_mca.py

Purpose:
This script performs Maximum Covariance Analysis (MCA) between Sea Surface Temperature (SST) 
and precipitation fields to identify coupled patterns of variability. The results are 
stored in a file called mca_training_artifacts.nc which is used 
to build a forecasting model for precipitation anomalies based on SST data.

Key Features:
- Downloads and preprocesses SST and precipitation datasets.
- Normalizes latitude/longitude dimensions for consistency.
- Computes area weights for latitude-dependent grid cells.
- Detrends and z-scores SST and precipitation fields.
- Runs MCA to extract coupled modes between SST and precipitation.
- Saves MCA training artifacts (e.g., coefficients, means, standard deviations) for use in forecasting.

Functions:
1. `download_file`: Downloads a file from a URL using `wget` with retries and timeout.
2. `zscore_ds`: Computes z-scores for a dataset along the "year" dimension.
3. `normalize_latlon`: Renames latitude/longitude dimensions and coordinates for consistency.
4. `_area_weights`: Computes latitude-based area weights for grid cells.

Usage:
1. Ensure all dependencies are installed and accessible.
2. Set root_dir to be the desired root directory for the computations and files 
3. Run the script to preprocess data, perform MCA, and save training artifacts.
4. Use the saved artifacts for forecasting precipitation anomalies in generate_precip_forecast.py

Court Strong Sep 2025 
https://github.com/courtstrong/
court.strong@utah.edu

"""

import os 
import xarray as xr
import numpy as np
import subprocess
import shutil
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point

# Set the root directory
root_dir = "/uufs/chpc.utah.edu/common/home/u0660911/github/mca-precip-forecast/"

# Check if the root directory exists
if not os.path.exists(root_dir):
    raise ValueError(
        f"The root directory '{root_dir}' does not exist. "
        "Please update the 'root_dir' variable to point to your working directory."
    )


def download_file(url, output_file, tries=3, timeout=60, quiet=True):
    """Download using wget (resume, retries)."""
    if os.path.exists(output_file):
        print(f"File {output_file} already exists.")
        return
    if shutil.which("wget") is None:
        raise RuntimeError("wget not found on PATH")

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    cmd = [
        "wget",
        "-c",  # resume
        f"--tries={tries}",
        f"--timeout={timeout}",
        f"--read-timeout={timeout}",
        "-O", output_file,
        url,
    ]
    if quiet:
        cmd.insert(1, "--no-verbose")  # or use "-q" for fully quiet

    print(f"Downloading {url} -> {output_file}")
    subprocess.run(cmd, check=True)
    print(f"Saved {output_file}")

def zscore_ds(ds):
    mean = ds.mean(dim='year')
    std = ds.std(dim='year')
    zscored = (ds - mean) / std
    return zscored

def normalize_latlon(ds: xr.Dataset | xr.DataArray):
    dd = ds
    if "latitude" in dd.dims: dd = dd.rename({"latitude": "lat"})
    if "longitude" in dd.dims: dd = dd.rename({"longitude": "lon"})
    if "Latitude" in getattr(dd, "dims", {}): dd = dd.rename({"Latitude": "lat"})
    if "Longitude" in getattr(dd, "dims", {}): dd = dd.rename({"Longitude": "lon"})
    if isinstance(dd, xr.Dataset):
        # also fix coord names if present only as coords
        if "latitude" in dd.coords: dd = dd.rename({"latitude": "lat"})
        if "longitude" in dd.coords: dd = dd.rename({"longitude": "lon"})
    return dd


def _area_weights(lat_da: xr.DataArray) -> xr.DataArray:
    w = np.sqrt(np.cos(np.deg2rad(lat_da)))
    return xr.where(w > 0, w, 0.0)

# --- Plot correlation patterns for mode 1 and score series ---
def corr_map(field: xr.DataArray, score: xr.DataArray) -> xr.DataArray:
    # field: (year, lat, lon); score: (year,)
    f = field.sel(year=score["year"])
    fa = f - f.mean("year")
    sa = score - score.mean("year")
    cov = (fa * sa).mean("year")
    std_f = fa.std("year")
    std_s = float(sa.std("year"))
    r = cov / (std_f * std_s)
    return r

def plot_corr(ax, da: xr.DataArray, vmin, vmax, title, extent, add_states=False):
    # wrap to 0-360 and add cyclic point to avoid seam
    if "lon" in da.coords:
        da2 = da.assign_coords(lon=(da["lon"] % 360)).sortby("lon")
        data, lon_cyc = add_cyclic_point(da2.values, coord=da2["lon"].values)
        lats = da2["lat"].values
        m = ax.pcolormesh(lon_cyc, lats, data, transform=ccrs.PlateCarree(),
                          cmap="RdBu_r", vmin=vmin, vmax=vmax, shading="auto")
    else:
        m = da.plot(ax=ax, transform=ccrs.PlateCarree(), cmap="RdBu_r",
                    vmin=vmin, vmax=vmax, add_colorbar=False)
    ax.coastlines(resolution="50m")
    if add_states:
        ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.5, edgecolor="black")
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_title(title)
    return m

def run_mca(sst_z: xr.DataArray, pr_z: xr.DataArray, k: int = 2):
    """
    sst_z: (year, lat, lon) z-scored SST (Nov-Feb)
    pr_z:  (year, lat, lon) z-scored precip (Dec-Mar), already subset to desired region
    Returns dict with scores and patterns.
    """
    # Align years
    years = np.intersect1d(sst_z["year"].values, pr_z["year"].values)
    X = sst_z.sel(year=years)
    Y = pr_z.sel(year=years)

    # Weights
    wx = _area_weights(X["lat"])
    wy = _area_weights(Y["lat"])
    Xw = (X * wx)
    Yw = (Y * wy)

    # Stack space and drop all-NaN columns
    X2 = Xw.stack(space=("lat", "lon")).transpose("year", "space")
    Y2 = Yw.stack(space=("lat", "lon")).transpose("year", "space")
    valid_x = np.isfinite(X2).any("year")
    valid_y = np.isfinite(Y2).any("year")
    X2 = X2.isel(space=valid_x)
    Y2 = Y2.isel(space=valid_y)

    # Guards
    T = X2.sizes.get("year", 0)  # Ensure T is always defined
    if X2.sizes.get("space", 0) == 0 or Y2.sizes.get("space", 0) == 0:
        if T < 2:
            raise ValueError("Need at least 2 seasons to compute MCA.")

    # Matrices
    Xmat = X2.fillna(0.0).values  # (T, Ns)
    Ymat = Y2.fillna(0.0).values  # (T, Np)

    # Cross-covariance and SVD
    C = (Xmat.T @ Ymat) / (T - 1)  # (Ns, Np)
    U, s, Vt = np.linalg.svd(C, full_matrices=False)
    if s.size == 0:
        raise ValueError("SVD failed: cross-covariance has zero rank.")
    k_use = min(k, s.size)
    U_k = U[:, :k_use]         # (Ns, k_use)
    V_k = Vt.T[:, :k_use]      # (Np, k_use)
    s_k = s[:k_use]

    # Scores
    sst_score = Xmat @ U_k     # (T, k_use)
    pr_score  = Ymat @ V_k     # (T, k_use)

    # Unstack patterns back to base grids (align coords)
    modes = np.arange(1, k_use + 1)
    sst_list, pr_list = [], []
    for j in range(k_use):
        tmp_u = xr.DataArray(U_k[:, j], dims=("space",), coords={"space": X2["space"]}).unstack("space")
        tmp_v = xr.DataArray(V_k[:, j], dims=("space",), coords={"space": Y2["space"]}).unstack("space")
        # Align to full base grid (fill missing with NaN)
        tmp_u = tmp_u.reindex(lat=Xw.lat, lon=Xw.lon)
        tmp_v = tmp_v.reindex(lat=Yw.lat, lon=Yw.lon)
        sst_list.append(tmp_u)
        pr_list.append(tmp_v)

    sst_coeff = xr.concat(sst_list, dim=xr.DataArray(modes, dims="mode")).assign_coords(mode=modes).rename("sst_coeff")
    pr_coeff  = xr.concat(pr_list,  dim=xr.DataArray(modes, dims="mode")).assign_coords(mode=modes).rename("precip_coeff")

    # Package scores as xarray
    sst_score_da = xr.DataArray(sst_score, dims=("year", "mode"),
                                coords={"year": years, "mode": modes},
                                name="sst_score")
    pr_score_da  = xr.DataArray(pr_score, dims=("year", "mode"),
                                coords={"year": years, "mode": modes},
                                name="precip_score")
    scf = (s_k**2) / np.sum(s**2)

    # Regress precip scores on SST scores per mode: pr_score = a*sst_score + b
    a_list, b_list = [], []
    for m in modes:
        xs = sst_score_da.sel(mode=m).values
        ys = pr_score_da.sel(mode=m).values
        a, b = np.polyfit(xs, ys, 1)
        a_list.append(a); b_list.append(b)
    slope = xr.DataArray(a_list, dims=("mode",), coords={"mode": modes}, name="pr_on_sst_slope")
    intercept = xr.DataArray(b_list, dims=("mode",), coords={"mode": modes}, name="pr_on_sst_intercept")

    return dict(
        sst_score=sst_score_da,
        precip_score=pr_score_da,
        sst_coeff=sst_coeff,
        precip_coeff=pr_coeff,
        singular_values=s_k,
        scf=scf,
        pr_on_sst_slope=slope,
        pr_on_sst_intercept=intercept,
    )

url = "https://www.metoffice.gov.uk/hadobs/hadsst4/data/data/HadSST.4.1.1.0_median.nc"
output_file = root_dir + "HadSST.4.1.1.0_median.nc"
download_file(url, output_file)

url = "https://downloads.psl.noaa.gov/Datasets/gpcc/full_v7/precip.mon.total.v7.nc"
output_file = root_dir + "precip.mon.total.v7.nc"
download_file(url, output_file)

# SST --> Nov-Feb mean
months = [11, 12, 1, 2]
sst_ds = xr.open_dataset(root_dir + "HadSST.4.1.1.0_median.nc")
sst_ds = normalize_latlon(sst_ds)
sst_da = sst_ds["tos"]
sst_sel = sst_da.sel(time=sst_da.time.dt.month.isin(months))
t = sst_sel.time
season_end_year = xr.where(t.dt.month >= 11, t.dt.year + 1, t.dt.year)  # Nov/Dec -> next year
sst_novfeb = (
    sst_sel
    # .assign_coords(season_end_year=("time", season_end_year))
    .assign_coords(season_end_year=season_end_year)
    .groupby("season_end_year")
    .mean("time")
    .sel(season_end_year=slice(1891, 2019))
)
# SST: Linear detrend then z-score
tidx_sst = xr.DataArray(np.arange(sst_novfeb.sizes["season_end_year"]), dims="season_end_year")
coefs_sst = sst_novfeb.polyfit(dim="season_end_year", deg=1, skipna=True)
trend_sst = xr.polyval(tidx_sst, coefs_sst.polyfit_coefficients)
sst_novfeb_dt = (sst_novfeb - trend_sst).rename({"season_end_year": "year"})
sst_novfeb_z = zscore_ds(sst_novfeb_dt)

# Precip --> Dec-Mar mean
months = [12, 1, 2, 3]
pr_ds = xr.open_dataset(root_dir + "precip.mon.total.v7.nc")
pr_ds = normalize_latlon(pr_ds)
pr_da = pr_ds["precip"]
pr_sel = pr_da.sel(time=pr_da.time.dt.month.isin(months))
t2 = pr_sel.time
season_end_year2 = xr.where(t2.dt.month == 12, t2.dt.year + 1, t2.dt.year)  # only Dec -> next year
pr_decmar = (
    pr_sel
    # .assign_coords(season_end_year=("time", season_end_year2))
    .assign_coords(season_end_year=season_end_year2)
    .groupby("season_end_year")
    .mean("time")
    .sel(season_end_year=slice(1891, 2019))
)

# Precip: Remove linear trend and then z-score
tidx_pr = xr.DataArray(np.arange(pr_decmar.sizes["season_end_year"]), dims="season_end_year")
coefs_pr = pr_decmar.polyfit(dim="season_end_year", deg=1, skipna=True)
trend_pr = xr.polyval(tidx_pr, coefs_pr.polyfit_coefficients)
pr_decmar_dt = (pr_decmar - trend_pr).rename({"season_end_year": "year"})
# Precip z-score over years
pr_decmar_z = zscore_ds(pr_decmar_dt)

# --- Build MCA input domains ---
# SST: 10S–70N (all longitudes)
sst_mca = sst_novfeb_z.sortby("lat").sel(lat=slice(-10, 70))

# Precip: 30S–50N, 125W–100W -> lon 235–260E (wrap to 0–360 first)
pr_mca = pr_decmar_z.assign_coords(lon=(pr_decmar_z["lon"] % 360)).sortby("lon").sortby("lat")
pr_mca = pr_mca.sel(lat=slice(30, 50), lon=slice(235, 260))

# Run MCA with restricted domains
mca_res = run_mca(sst_mca, pr_mca, k=2)

# --- Enforce sign conventions ---
# Mode 1: If SST loading over NiÃ±o3.4 (5Sâ5N, 170Wâ120W -> 190â240E) is negative, flip mode-1
sst_pat1 = mca_res["sst_coeff"].sel(mode=1)
sst_pat1_0360 = sst_pat1.assign_coords(lon=(sst_pat1["lon"] % 360)).sortby("lon")
nino34 = sst_pat1_0360.sel(lat=slice(-5, 5), lon=slice(190, 240))
if np.isfinite(nino34.values).any() and float(np.nanmean(nino34.values)) < 0:
    mca_res["sst_score"].loc[dict(mode=1)]   *= -1
    mca_res["precip_score"].loc[dict(mode=1)]*= -1
    mca_res["sst_coeff"].loc[dict(mode=1)]   *= -1
    mca_res["precip_coeff"].loc[dict(mode=1)]*= -1

# Mode 2: If precip loading over Utah (lat 37â42N, lon 246â251E â 114â109W) is negative, flip mode-2
pr_pat2 = mca_res["precip_coeff"].sel(mode=2)
pr_pat2_0360 = pr_pat2.assign_coords(lon=(pr_pat2["lon"] % 360)).sortby("lon")
utah = pr_pat2_0360.sel(lat=slice(37, 42), lon=slice(246, 251))
if np.isfinite(utah.values).any() and float(np.nanmean(utah.values)) < 0:
    mca_res["sst_score"].loc[dict(mode=2)]   *= -1
    mca_res["precip_score"].loc[dict(mode=2)]*= -1
    mca_res["sst_coeff"].loc[dict(mode=2)]   *= -1
    mca_res["precip_coeff"].loc[dict(mode=2)]*= -1

# Example: print correlations between scores of mode 1 and 2
r1 = np.corrcoef(mca_res["sst_score"].sel(mode=1).values,
                 mca_res["precip_score"].sel(mode=1).values)[0,1]
r2 = np.corrcoef(mca_res["sst_score"].sel(mode=2).values,
                 mca_res["precip_score"].sel(mode=2).values)[0,1]
print(f"MCA score correlations: mode1={r1:.3f}, mode2={r2:.3f}")

# Example: print correlations between scores of mode 1 and 2
r1 = np.corrcoef(mca_res["sst_score"].sel(mode=1).values,
                 mca_res["precip_score"].sel(mode=1).values)[0,1]
r2 = np.corrcoef(mca_res["sst_score"].sel(mode=2).values,
                 mca_res["precip_score"].sel(mode=2).values)[0,1]
print(f"MCA score correlations: mode1={r1:.3f}, mode2={r2:.3f}")

# --- Plot loading patterns (mode 1) and score series ---
def _symm_vlim(da: xr.DataArray):
    m = float(np.nanmax(np.abs(da.values)))
    return (-m, m if m > 0 else 1.0)

# Mode-1 correlation maps (use FULL detrended, z-scored fields)
sst_r1 = corr_map(sst_novfeb_z, mca_res["sst_score"].sel(mode=1))
pr_r1  = corr_map(pr_decmar_z,  mca_res["precip_score"].sel(mode=1))

# Fixed color limits again
vmin_sst, vmax_sst = -1.0, 1.0
vmin_pr,  vmax_pr  = -1.0, 1.0

plt.figure(figsize=(14, 5))
ax1 = plt.subplot(1, 2, 1, projection=ccrs.PlateCarree(central_longitude=-100))
m1 = plot_corr(ax1, sst_r1, vmin_sst, vmax_sst,
               "MCA Mode 1: SST correlation", extent=[-180, 180, -30, 70])
cbar1 = plt.colorbar(m1, ax=ax1, label="r", shrink=0.4)

ax2 = plt.subplot(1, 2, 2, projection=ccrs.PlateCarree(central_longitude=-100))
m2 = plot_corr(ax2, pr_r1, vmin_pr, vmax_pr,
               "MCA Mode 1: Precip correlation (CONUS)", extent=[-130, -65, 22, 52], add_states=True)
cbar2 = plt.colorbar(m2, ax=ax2, label="r", shrink=0.4)
plt.tight_layout()
plt.savefig('MCA1_coeff.png', dpi=300, bbox_inches="tight")

# Mode-1 score series (standardized for comparability)
sst_s1 = mca_res["sst_score"].sel(mode=1)
pr_s1  = mca_res["precip_score"].sel(mode=1)
sst_s1z = (sst_s1 - sst_s1.mean("year")) / sst_s1.std("year")
pr_s1z  = (pr_s1  - pr_s1.mean("year"))  / pr_s1.std("year")
r1 = float(np.corrcoef(sst_s1.values, pr_s1.values)[0, 1])

plt.figure(figsize=(10, 4))
plt.plot(sst_s1z["year"], sst_s1z, label="SST score (z)")
plt.plot(pr_s1z["year"], pr_s1z, label="Precip score (z)")
plt.axhline(0, color="k", lw=0.8)
plt.title(f"MCA Mode 1 scores (r={r1:.2f})")
plt.xlabel("Year")
plt.ylabel("Standardized score")
plt.legend()
plt.tight_layout()
plt.savefig('MCA1_scores.png', dpi=300, bbox_inches="tight")


# Fixed color limits again
vmin_sst, vmax_sst = -0.8, 0.8
vmin_pr,  vmax_pr  = -0.8, 0.8

# Mode-2 correlation maps (use FULL fields)
sst_r2 = corr_map(sst_novfeb_z, mca_res["sst_score"].sel(mode=2))
pr_r2  = corr_map(pr_decmar_z,  mca_res["precip_score"].sel(mode=2))

plt.figure(figsize=(14, 5))
ax1 = plt.subplot(1, 2, 1, projection=ccrs.PlateCarree(central_longitude=-100))
m1 = plot_corr(ax1, sst_r2, vmin_sst, vmax_sst,
               "MCA Mode 2: SST correlation", extent=[-180, 180, -30, 70])
plt.colorbar(m1, ax=ax1, label="r", shrink=0.4)

ax2 = plt.subplot(1, 2, 2, projection=ccrs.PlateCarree(central_longitude=-100))
m2 = plot_corr(ax2, pr_r2, vmin_pr, vmax_pr,
               "MCA Mode 2: Precip correlation (CONUS)", extent=[-130, -65, 22, 52], add_states=True)
plt.colorbar(m2, ax=ax2, label="r", shrink=0.4)
plt.tight_layout()
plt.savefig('MCA2_coeff.png', dpi=300, bbox_inches="tight")

# Mode-2 score series (standardized)
sst_s2 = mca_res["sst_score"].sel(mode=2)
pr_s2  = mca_res["precip_score"].sel(mode=2)
sst_s2z = (sst_s2 - sst_s2.mean("year")) / sst_s2.std("year")
pr_s2z  = (pr_s2  - pr_s2.mean("year"))  / pr_s2.std("year")
r2 = float(np.corrcoef(sst_s2.values, pr_s2.values)[0, 1])

plt.figure(figsize=(10, 4))
plt.plot(sst_s2z["year"], sst_s2z, label="SST score (z)")
plt.plot(pr_s2z["year"], pr_s2z, label="Precip score (z)")
plt.axhline(0, color="k", lw=0.8)
plt.title(f"MCA Mode 2 scores (r={r2:.2f})")
plt.xlabel("Year")
plt.ylabel("Standardized score")
plt.legend()
plt.tight_layout()
plt.savefig('MCA2_scores.png', dpi=300, bbox_inches="tight")

# save MCA results to netCDF
print(f"MCA score correlations: mode1={r1:.3f}, mode2={r2:.3f}")

# --- Save training artifacts for standalone forecasting ---
# Compute training means/std on detrended fields
sst_mean_dt = sst_novfeb_dt.mean("year").rename("sst_mean_dt")
sst_std_dt  = sst_novfeb_dt.std("year").rename("sst_std_dt")
pr_mean_dt  = pr_decmar_dt.mean("year").rename("pr_mean_dt")
pr_std_dt   = pr_decmar_dt.std("year").rename("pr_std_dt")

# Rename dims to avoid clashes inside one Dataset
sst_poly_coefs = coefs_sst.polyfit_coefficients.rename("sst_polyfit_coefficients").rename({"lat":"lat_sst","lon":"lon_sst"})
pr_poly_coefs  = coefs_pr.polyfit_coefficients.rename("pr_polyfit_coefficients").rename({"lat":"lat_pr","lon":"lon_pr"})
sst_mean_dt_r  = sst_mean_dt.rename({"lat":"lat_sst","lon":"lon_sst"})
sst_std_dt_r   = sst_std_dt.rename({"lat":"lat_sst","lon":"lon_sst"})
pr_mean_dt_r   = pr_mean_dt.rename({"lat":"lat_pr","lon":"lon_pr"})
pr_std_dt_r    = pr_std_dt.rename({"lat":"lat_pr","lon":"lon_pr"})
sst_coeff_r    = mca_res["sst_coeff"].rename({"lat":"lat_sst","lon":"lon_sst"})
precip_coeff_r = mca_res["precip_coeff"].rename({"lat":"lat_pr","lon":"lon_pr"})

# Training year index (position used in linear trend fit)
train_year = sst_novfeb_dt["year"]
year_index = xr.DataArray(np.arange(train_year.size), dims=("year",), coords={"year": train_year}).rename("year_index")

artifacts = xr.Dataset(
    data_vars=dict(
        sst_polyfit_coefficients=sst_poly_coefs,
        pr_polyfit_coefficients=pr_poly_coefs,
        sst_mean_dt=sst_mean_dt_r,
        sst_std_dt=sst_std_dt_r,
        pr_mean_dt=pr_mean_dt_r,
        pr_std_dt=pr_std_dt_r,
        sst_coeff=sst_coeff_r,
        precip_coeff=precip_coeff_r,
        pr_on_sst_slope=mca_res["pr_on_sst_slope"],
        pr_on_sst_intercept=mca_res["pr_on_sst_intercept"],
        year_index=year_index,
    )
)
artifacts.attrs.update(
    dict(
        description="MCA training artifacts for SST->precip forecast",
        sst_months="Nov-Feb",
        precip_months="Dec-Mar",
        note="Dims lat_sst/lon_sst for SST fields; lat_pr/lon_pr for precip fields.",
    )
)

artifacts_path = os.path.join(root_dir, "mca_training_artifacts.nc")
artifacts.to_netcdf(artifacts_path)
print(f"Saved MCA training artifacts -> {artifacts_path}")


