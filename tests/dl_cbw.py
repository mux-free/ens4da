
#%%
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

import sys
sys.path.append("/home/maxf/projects/REFORM/src/ensemble4da/data")
from obs_loader import ObsLoader
sys.path.append('/home/maxf/projects/REFORM/src/data')
from load_clean_data import CabauwDataLoader
#%%

foo=xr.open_dataset("/home/maxf/projects/REFORM/data/era5/era5_daily/data_stream-enda_stepType-instant.nc")
for i in foo.number.values:
    foo["M"] = np.hypot(foo["u"], foo["v"])
    foo["M"].sel(pressure_level=750, longitude=5, latitude=52.1, number=i).plot(color='k', alpha=.5) #.isel(valid_time=5)
    plt.ylabel("Wind Speed [m/s]")
# foo["u"].isel(valid_time=5).sel(pressure_level=750, number=1).plot() 



#%%
# --- LOAD CABAUW DATA
tstamp = datetime.strptime("2025041100", "%Y%m%d%H")
cbw_loader = ObsLoader(timestamp=tstamp, extra_days=1)
ds_cbw = cbw_loader.load_cabauw_data()
# ------ PLOT wind-direction at z=200m 
da_d200 = ds_cbw["D"].sel(zf=200)
da_d200 = da_d200.compute()
da_d200_filtered = da_d200#[(da_d200>240) & (da_d200<300)]
fig,ax=plt.subplots(figsize=(20,3))
da_d200_filtered.plot.scatter(x='time', ax=ax)


# --- LOAD CABAUW DATA
tstamp = datetime.strptime("2025050922", "%Y%m%d%H")
obs_loader = ObsLoader(timestamp=tstamp, extra_days=1) #
lidar_dict_raw = obs_loader(load_cabauw_tower=True)

tstamp2 = tstamp+timedelta(hours=0)
tstamp2 = tstamp+timedelta(hours=12)
ds_cbw = ds_cbw.sel(time=slice(tstamp, tstamp2))

t0 = datetime.strptime("2025050800", "%Y%m%d%H")
t1 = datetime.strptime("2025051000", "%Y%m%d%H")
ds_cbw = lidar_dict_raw["CBW"].sel(time=slice(t0,t1))


#%%
# --- LOAD DOPPLER LIDAR DATA
##########################
datadir = "/home/maxf/projects/REFORM/src/data"
fnames = [
    # "20250501_cabauw_wls200s-wind_dca88604.nc",
    # "20250502_cabauw_wls200s-wind_dca88604.nc",
    f"{datadir}/20250508_cabauw_wls200s-wind_dca88604.nc",
    f"{datadir}/20250509_cabauw_wls200s-wind_dca88604.nc"
]

dsdoli = xr.open_mfdataset(fnames)
dsdoli = dsdoli.rename({"height":"zf"})
dsdoli["M"] = np.hypot(dsdoli["uwind"], dsdoli["vwind"])

#%%




def align_tower_to_lidar_time(ds_tower: xr.Dataset, ds_lidar: xr.Dataset) -> xr.Dataset:
    """Align tower time stamps to lidar (hourly)."""
    return ds_tower.reindex(time=ds_lidar.time, method="nearest", tolerance="5min")


def build_target_zf(tower_zf: xr.DataArray, lidar_zf: xr.DataArray) -> xr.DataArray:
    """
    Target zf grid:
      - below overlap: tower levels
      - within overlap: lidar levels (to match exactly for averaging)
      - above tower max: all lidar levels
    """
    tmin, tmax = float(tower_zf.min()), float(tower_zf.max())
    lmin, lmax = float(lidar_zf.min()), float(lidar_zf.max())

    # Overlap band
    overlap_min = max(tmin, lmin)
    overlap_max = min(tmax, lmax)

    # Parts
    below_overlap  = tower_zf.where(tower_zf < overlap_min, drop=True)
    within_overlap = lidar_zf.where((lidar_zf >= overlap_min) & (lidar_zf <= overlap_max), drop=True)
    above_tower    = lidar_zf.where(lidar_zf > tmax, drop=True) 

    parts = [x for x in [below_overlap, within_overlap, above_tower] if x.size > 0]
    if not parts:
        # Fallback: just take the union of all levels
        target_vals = np.unique(np.concatenate([tower_zf.values, lidar_zf.values]))
    else:
        target_vals = np.unique(np.concatenate([p.values for p in parts]))

    return xr.DataArray(np.sort(target_vals).astype(float), dims="zf", name="zf")



def combine_overlap_mean(ds_tower_interp: xr.Dataset, ds_lidar_interp: xr.Dataset) -> xr.Dataset:
    """Average across sources where both have data; carry single source elsewhere."""
    a, b = xr.align(ds_tower_interp, ds_lidar_interp, join="outer")
    stacked = xr.concat([a, b], dim="source")
    out = stacked.mean(dim="source", skipna=True)
    
    # n_sources = stacked.to_array().notnull().sum("source").max("variable")
    # out["n_sources"] = n_sources
    
    out = out.assign_attrs(
        source="tower u lidar; overlap averaged on common zf grid",
        notes="zf grid uses lidar levels within tower range; n_sources ∈ {1,2}.",
    )
    return out


# ---- Usage ----
# 1) Time-align tower to lidar
ds_tower_aligned = align_tower_to_lidar_time(ds_cbw, dsdoli)

# 2) Build a height grid that uses lidar heights in the overlap (e.g., 149, 199, …)
target_zf = build_target_zf(ds_tower_aligned["zf"], dsdoli["zf"])

# 3) Interpolate both datasets to that common zf grid (safe: NaN outside each dataset’s native range)
ds_tower_z = ds_tower_aligned.interp(zf=target_zf)
dsdoli_z = dsdoli.interp(zf=target_zf)

# 4) Combine and average where both exist
ds_combined = combine_overlap_mean(ds_tower_z, dsdoli_z)













#%%

low = ds_cbw["M"]  # first dataset (up to 200 m)
high = dsdoli["M"]  # second dataset (from 149 m upwards)

# Align high-level to low-level time grid
high_interp = high.interp(time=low.time)

# Mask out overlapping levels in high dataset
overlap_heights = high_interp.zf.where(high_interp.zf > low.zf.max(), drop=True)

# Combine: concat along zf and drop duplicates
combined = xr.concat(
    [low, high_interp.sel(zf=overlap_heights)],
    dim="zf"
).sortby("zf")

# Select overlap region from both
low_overlap = low.sel(zf=slice(140, 200))
high_overlap = high_interp.sel(zf=slice(149, 200))

diff = xr.DataArray(low_overlap.values - high_overlap.values, coords=high_overlap.coords, dims=high_overlap.dims)

#%%


fig, ax = plt.subplots(1, 1, figsize=(11,5), sharey=True)

t0 = 0
combined.plot(ax=ax, y="zf", yincrease=True, vmax=12,vmin=4)
ax.set_title("Combined Doppler LiDAR and Tower profile")

ax.set_ylim(0,2500)
ax.axhline(y=200,color='red')
plt.tight_layout()
plt.show()


# %%

fig, ax = plt.subplots(1, 1, figsize=(8,2))
diff.plot(ax=ax, y="zf",)
ax.set_title("Difference in overlap region")
ax.set_ylabel("zf")
ax.set_xlabel("time")
plt.tight_layout()
plt.show()
# %%
