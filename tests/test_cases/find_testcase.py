#%%
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import glob
import sys
sys.path.append('/home/maxf/projects/REFORM/src/data')
from load_clean_data import CabauwDataLoader



#%%
###### ----- LOAD ERA5 DATA
#------------------------------------------------------------------------
def process_era_file(ds):
    ds = ds.rename({"valid_time":"time",})
    ds = ds.interp(longitude=4.927, latitude=51.97)
    ds["M100"] = np.hypot(ds["u100"], ds["v100"])
    return ds
eradir = "/home/maxf/projects/REFORM/data/era5/era5_100mWind"
ds_era_2024 = xr.open_mfdataset(f"{eradir}/2024_era5_CBW_100mWind.nc")
ds_era_2025 = xr.open_mfdataset(f"{eradir}/2025_era5_CBW_100mWind.nc")
ds_era_2024 = process_era_file(ds_era_2024)
ds_era_2025 = process_era_file(ds_era_2025)
ds_era = xr.concat([ds_era_2024, ds_era_2025], dim="time")

#%%


#------------------------------------------------------------------------
#%%
###### ----- LOAD CABAUW DATA
#------------------------------------------------------------------------------------------------
cabauw_dir: Path = Path("/home/maxf/projects/REFORM/data/cabauw/Cabauw_tower_10min/")

cbw_files: list[str] = []
for year in ["2024","2025"]:
    cbw_files += sorted(cabauw_dir.glob(f"cesar_tower_meteo_lc1_t10_v1.0_{year}*.nc"))


tower_loader = CabauwDataLoader([str(p) for p in cbw_files], dataset_type="tower")
ds_cbw = tower_loader.load_and_clean()
if "level" in ds_cbw:
    ds_cbw = ds_cbw.rename({"level":"zf"})

# wind components from direction (D) and speed (M)
spd = ds_cbw["M"]
ds_cbw["u"] = -spd * np.sin(np.deg2rad(ds_cbw["D"]))
ds_cbw["v"] = -spd * np.cos(np.deg2rad(ds_cbw["D"]))

ds_cbw = ds_cbw.interp(zf=100, time=ds_era.time.values)
#------------------------------------------------------------------------------------------------

#%%
cabauw_dir: Path = Path("/home/maxf/projects/REFORM/data/cabauw/Cabauw_tower_10min/")

cbw_files: list[str] = []
for year in ["2024","2025"]:
    cbw_files += sorted(cabauw_dir.glob(f"cesar_tower_meteo_lb1_t10_v1.3_{year}*.nc"))


tower_loader = CabauwDataLoader([str(p) for p in cbw_files], dataset_type="tower")
ds_cbw1 = tower_loader.load_and_clean()
if "level" in ds_cbw1:
    ds_cbw1 = ds_cbw1.rename({"level":"zf"})

# wind components from direction (D) and speed (M)
spd = ds_cbw1["M"]
ds_cbw1["u"] = -spd * np.sin(np.deg2rad(ds_cbw1["D"]))
ds_cbw1["v"] = -spd * np.cos(np.deg2rad(ds_cbw1["D"]))

ds_cbw1 = ds_cbw1.interp(zf=100, time=ds_era.time.values)


#%%
fig,ax = plt.subplots(nrows=2, figsize=(20,4), sharex=True)
ds_cbw["M"].plot(label="lc1_t10", ax=ax[0])
ds_cbw1["M"].plot(label="lb1_t10", ax=ax[1])
ax[1].legend()
# ds_era["M100"].plot()

#%%

WINDDIR, DIR_TOL = 105, 10
MIN_ERROR = 1.5
BIAS_TYPE = "abs" #over, under, abs

diff_2025 = (ds_cbw1["M"].isel(time=slice(None,None)) - ds_era_2025["M100"].isel(time=slice(None,None)))
dir_filter = ( (ds_cbw1["D"] < WINDDIR+DIR_TOL) & (ds_cbw1["D"] > WINDDIR-DIR_TOL) )

if BIAS_TYPE == "over":
    err_filter = ( diff_2025 < -MIN_ERROR )
elif BIAS_TYPE == "under":
    err_filter = ( diff_2025 > MIN_ERROR )
elif BIAS_TYPE == "abs":
    err_filter = ( np.abs(diff_2025) > MIN_ERROR )

out = diff_2025.where(dir_filter & err_filter)

fig,ax=plt.subplots(figsize=(15,2))
out.plot.scatter(ax=ax)
ax.set_ylabel("Wind Bias: CBW - ERA5 [m/s]")


# %%

def longest_non_nan_run(ts, time_dim="time"):
    m = ts.notnull().values  # boolean 1D
    if m.ndim != 1:
        raise ValueError("Provide a 1D time series")
    t = ts[time_dim].values

    # Run-length encode
    edges = np.flatnonzero(np.r_[True, m[1:] != m[:-1], True])
    lengths = np.diff(edges)
    vals = m[edges[:-1]]

    if not vals.any():
        return None  # all NaN

    lengths_true = lengths[vals]
    ends_true = edges[1:][vals]
    k = lengths_true.argmax()
    end = ends_true[k]
    start = end - lengths_true[k]
    return {"start": t[start], "end": t[end-1], "n_steps": int(lengths_true[k])}

# Example:
# ts = diff_2025.sel(zf=100)   # or any 1D DA over time
res = longest_non_nan_run(out.isel(time=slice(1000,None)))
print(res)




# %%

m100 = out.dropna(dim="time").values
times = out.dropna(dim="time").time.values
fig,ax=plt.subplots(figsize=(20,2))
ax.plot(times,np.abs(m100))
ax.set_ylim(2,None)
