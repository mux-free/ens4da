#%%
import xarray as xr
import numpy as np
from pathlib import Path
import os
import gc
from datetime import datetime, timedelta

#%%

# ==================================================================================================
# ----- DEFINE FUNCTIONS -----------
def subselect_shortrun(ds):
    if ds["time"].values.shape == ():
        return ds
    else:   
        return ds.isel(time=-1)

def subselect_longrun(ds, toi):
    return ds.sel(time=toi, method="nearest")

def _collect_encoding(ds):
    """ Preserve existing encodings if available; otherwise let xarray decide defaults """
    enc = {}
    for v in list(ds.data_vars) + list(ds.coords):
        if hasattr(ds[v], "encoding") and ds[v].encoding:
            enc[v] = ds[v].encoding.copy()
    return enc if enc else None

def safe_overwrite(ds, path):
    """ Function that overwrites .nc files """
    # --- Hanlde Paths
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    encoding = _collect_encoding(ds)
    # --- Write to temporary file first
    ds.to_netcdf(tmp_path) #, encoding=encoding
    # --- Replace the original
    os.replace(tmp_path, path)
# ==================================================================================================

BASE_DIR = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble_generation/nmc_method/runs"
#%%
# --- Create list of all dates of interest
STARTDATE="2025010100"
ENDTDATE="2025083100"
DT_DAYS = 6
start_date = datetime.strptime(STARTDATE, "%Y%m%d%H")   
end_date = datetime.strptime(ENDTDATE, "%Y%m%d%H")
step = timedelta(days=DT_DAYS)
dates = []
current = start_date
while current <= end_date:
    dates.append(current.strftime("%Y/%m/%d/%H"))
    datep1 = current+timedelta(days=1)
    dates.append(datep1.strftime("%Y/%m/%d/%H"))
    current += step


###### MAIN LOOP
dates = dates[1:]
for idx, date in enumerate(dates):
    year, month, day, hour = date.split("/")
    print(f"Trim datasets for idx: {idx}    Date:   {year}-{month}-{day}")

    if month=="03" and day=="20":
        print(f"\tSkip date: {year}-{month}-{day}")
        continue
    if month=="03" and day=="27":
        print(f"\tSkip date: {year}-{month}-{day}")
        continue
    if month=="05" and day=="01":
        print(f"\tSkip date: {year}-{month}-{day}")
        continue
    if month=="05" and day=="13":
        print(f"\tSkip date: {year}-{month}-{day}")
        continue
    if month=="06" and day=="25":
        print(f"\tSkip date: {year}-{month}-{day}")
        continue
    if month=="07" and day=="19":
        print(f"\tSkip date: {year}-{month}-{day}")
        continue



    # --- 0) Define File paths
    base_dir_day = f"{BASE_DIR.rstrip('/')}/{year}/{month}/{day}/00"
    p_long   = f"{base_dir_day}/graspOutSimdata.000.nc"
    p_s02    = f"{base_dir_day}/graspOutSimdata.short02.nc"
    p_s08    = f"{base_dir_day}/graspOutSimdata.short08.nc"
    p_s14    = f"{base_dir_day}/graspOutSimdata.short14.nc"
    p_s20    = f"{base_dir_day}/graspOutSimdata.short20.nc"

    # --- 1) Load datasets
    ds_long = xr.open_dataset(p_long)
    short02 = xr.open_dataset(p_s02)
    short08 = xr.open_dataset(p_s08)
    short14 = xr.open_dataset(p_s14)
    short20 = xr.open_dataset(p_s20)

    # --- 2) Extract list with time of interest
    times_of_interest = []
    for ds in [short02,short08,short14,short20]:
        times = ds.time.dt.round("min").values
        if len(times.shape)==0:
            times_of_interest.append(times)
        elif times.shape[0]>1 :
            times_of_interest.append(times[-1])
        else:
            print(f"ERROR time series is: \n{times}")
            raise ValueError()
        

    # --- 3) Subselect temporal dimension of dataset
    ds_longcut  = subselect_longrun(ds_long, times_of_interest)
    short02_cut = subselect_shortrun(short02)
    short08_cut = subselect_shortrun(short08)
    short14_cut = subselect_shortrun(short14)
    short20_cut = subselect_shortrun(short20)

    # --- 4) Save the trimmed datasets
    safe_overwrite(ds_longcut, p_long)
    safe_overwrite(short02_cut,  p_s02)
    safe_overwrite(short08_cut,  p_s08)
    safe_overwrite(short14_cut,  p_s14)
    safe_overwrite(short20_cut,  p_s20)

    # --- 5) Handle memory cleanup
    for _ds in [ds_long, short02, short08, short14, short20,
                ds_longcut, short02_cut, short08_cut, short14_cut, short20_cut]:
        try:
            _ds.close()
        except Exception:
            pass
    del ds_long, short02, short08, short14, short20
    del ds_longcut, short02_cut, short08_cut, short14_cut, short20_cut
    gc.collect()


