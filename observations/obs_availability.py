#%%
%load_ext autoreload
%autoreload 2

#%%
import xarray as xr
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

# --- Own Modules
from obs_loader import ObsLoader


#%%

import random
foo = [3,4,5,6,12,13,14,15,17,18,19,20,21,22,23,24,25,26,27,29,30]
foh = list(np.arange(1,25))

for _ in range(5):
    print(f"Day: {random.choice(foo)}    Hour: {random.choice(foh)}")


#%%

DATE = "2025110100"
DDAYS = 15


t0 = datetime.strptime(DATE, "%Y%m%d%H")

# --- 4.1) Load RAW Observation Data


assim_stations   = ["HKWA", "HKZA", "HKZB", "BSA"] 
# assim_stations = ["K13A", "HKWB", "HKN", "BSB", "EPL", "LEG", "CBW"] 

obs_loader = ObsLoader(timestamp=t0, extra_days=DDAYS, station_names=assim_stations)
lidar_dict_assim = obs_loader()


# valid_stations = ["HKWA", "HKZA", "HKZB", "BSA"] # "L2FA1"
# obs_loader = ObsLoader(timestamp=t0, extra_days=200, station_names=valid_stations)
# lidar_dict_valid = obs_loader()


#%%
def _interp_skipna_1d(y, x, xnew):
    """
    1D linear interp ignoring NaNs in y (and x).
    Returns NaNs if fewer than 2 valid points.
    """
    m = np.isfinite(y) & np.isfinite(x)
    if m.sum() < 2:
        return np.full(xnew.shape, np.nan, dtype=float)

    xv = x[m]
    yv = y[m]

    # ensure increasing x for np.interp
    order = np.argsort(xv)
    xv = xv[order]
    yv = yv[order]

    out = np.interp(xnew, xv, yv, left=np.nan, right=np.nan)
    return out

def interp_zf_skipna(da, zname="zf"):
    z = da[zname]
    return xr.apply_ufunc(
        _interp_skipna_1d,
        da, z, zf_out_da,
        input_core_dims=[[zname], [zname], ["zf_out"]],
        output_core_dims=[["zf_out"]],
        vectorize=True,                # loops over non-core dims (e.g., time)
        output_dtypes=[float],
    ).rename({"zf_out": zname}).assign_coords({zname: zf_out})



lidar_dict = lidar_dict_assim

lidars = list(lidar_dict)
totplot = len(lidars)


if len(assim_stations)==4:
    ncols=2
else:
    ncols = 2
nrows = 2 #totplot // ncols + 1


zf_out = np.array([75, 125, 175, 225, 275], dtype=float) 
zf_out_da = xr.DataArray(zf_out, dims="zf_out", coords={"zf_out": zf_out})

ts = datetime.strptime(DATE, "%Y%m%d%H")
te = ts + timedelta(days=DDAYS)


fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                         figsize=(12*ncols, 4*nrows),
                         sharey=False, sharex=True)
axs = np.atleast_1d(axes).ravel()

for idx, stn in enumerate(lidars):
    if stn.lower()=="cbw":
        continue
    u0 = lidar_dict[stn]["u"].sel(time=slice(ts,te))
    v0 = lidar_dict[stn]["v"].sel(time=slice(ts,te))

    u = interp_zf_skipna(u0.load(), zname="zf")
    v = interp_zf_skipna(v0.load(), zname="zf")

    m = np.hypot(u, v)   # (time, zf) at requested levels
    m.plot(ax=axs[idx], x="time", add_labels=False)
    axs[idx].set_title(stn)

for i in range(idx+1, nrows*ncols):
    axs[i].set_axis_off()




#%%


cp="/home/maxf/projects/REFORM/data/observation/cabauw/Cabauw_tower_10min"
ds=xr.open_dataset(f"{cp}/cesar_tower_meteo_lb1_t10_v1.3_202505.nc")
ds["F"].plot()
# %%
