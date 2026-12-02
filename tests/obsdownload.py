
#%%
import xarray as xr
import glob



base_dir = "/home/maxf/projects/REFORM/data/observation/NorthSea/processed"
#%%

stations = ["BSA", "BSB", "HKN", "HKWA", "HKWB", "HKZA", "HKZB"]

sdir = "/home/maxf/projects/REFORM/data/observation/NorthSea/processed/nwo_tmp"


datasets = {}
for stn in stations:
    ddir = f"{base_dir}/{stn}/ZephIR_windlidar_{stn}_10min_202511*.nc"
    ds = xr.open_mfdataset(ddir)
    ds = ds.expand_dims(lidar=[stn]) 
    datasets[stn] = ds

    # save to some tmpdir
    outname = f"ephIR_windlidar_{stn}_10min_202511.nc"
    ds.to_netcdf(f"{sdir}/{outname}")


# ds_all = xr.concat(datasets, dim="lidar")

#%%

avg = datasets["BSA"].mean(dim="time")["M"]
std = datasets["BSA"].std(dim="time")["M"]

avg.plot(y="zf")
(avg+std).plot(y="zf", linestyle="--", color="k", alpha=.25)
(avg-std).plot(y="zf", linestyle="--", color="k", alpha=.25)



#%%
datasets["BSA"]["M"].isel(time=slice(1900,2100)).plot(y="zf")


#%%

datasets["BSA"]["M"].isel(time=1930).plot(y="zf")