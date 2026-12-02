#%%
%load_ext autoreload
%autoreload 2

#%%
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

from datetime import datetime, timedelta

import sys
sys.path.append("/home/maxf/projects/REFORM/src/ensemble4da/data")
from dataloader_exp import DataLoader
from obs_loader import ObsLoader
from obs_operator import ObservationOperator


#%%

def unstagger_u_v(ds, xfoffset, yfoffset):
    """
    Unstagger C-grid to full-levels (xf, yf) by interpolating
    to the axis with full grid (xh --> xf  /  yh --> yf)
    """
    ds_new = ds.copy()
    # --- 1) interpolate from staggered xh -> xf (u-wind) AND yh -> yf (v-wind)
    u_destag = ds_new["u"].interp(xh=ds_new["xf"], kwargs={"fill_value":"extrapolate"}).drop_vars("xh")
    v_destag = ds_new["v"].interp(yh=ds_new["yf"], kwargs={"fill_value":"extrapolate"}).drop_vars("yh")
    # --- 2) Replace DataArray in Dataset with destaggered arrays    
    ds_new["u"] = u_destag
    ds_new["v"] = v_destag
    
    # --- 2) Add x-/y-offsets if specified
    if xfoffset:
        ds_new = ds_new.assign_coords({"xf": ds_new["xf"] + float(xfoffset)})
    if yfoffset:
        ds_new = ds_new.assign_coords({"yf": ds_new["yf"] + float(yfoffset)})

    # Return dataset without any xh or yh coords/dims
    return ds_new.drop_vars("xh").drop_vars("yh")



da_run_dir = "da_run"

#%%
#############################################################
########          LOAD OBSERVATION DATA          ############
#############################################################
# ---  Load RAW Observation Data
tstamp = datetime.strptime("2025041423", "%Y%m%d%H")
obs_loader = ObsLoader(timestamp=tstamp, extra_days=1) #
lidar_dict_raw = obs_loader(load_cabauw_tower=True)

#%%
t0,tt = lidar_dict_raw["BSA"].time.values[0], lidar_dict_raw["BSA"].time.values[-1]
t0,tt = "2025-04-14 22:00", "2025-04-15 12:00"

fig,ax =plt.subplots(nrows=2, figsize=(15,5), sharex=True)
for idx, (key, ds) in enumerate(lidar_dict_raw.items()):
    
    ds = ds.sel(time=slice(t0,tt))
    ds["M"].mean(dim="zf").plot(label=key, ax=ax[0])
    ds["D"].mean(dim="zf").plot(ax=ax[1])
ax[0].legend()


ax[1].set_ylim(75, 200)
ax[1].axhline(y=120, c="k", linewidth=4)
ax[1].axhline(y=90, c="k", linewidth=4)


# %%
