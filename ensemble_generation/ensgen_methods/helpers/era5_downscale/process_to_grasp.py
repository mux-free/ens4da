#%%
import numpy as np
import xesmf as xe
import xarray as xr
from pathlib import Path
import matplotlib.pyplot as plt
import wrf



#%%
def interpolate_dataset_to_alt(
    ds_ml: xr.Dataset,
    da_gh: xr.DataArray,
    geom_heights, 
    level_name="hybrid",
    member_name="number",
):
    
    # --- 0) Prepare target vertical coord (1D!)
    zcoord_values = np.asarray(geom_heights)
    if zcoord_values.ndim != 1:
        raise ValueError("geom_heights must be 1D")
    if not np.all(np.diff(zcoord_values) > 0):
        raise ValueError("geom_heights must be increasing!")

    z_coord = xr.DataArray(zcoord_values, dims=("z",), name="z",
                           attrs={"standard_name":"height", "units":"m", "positive":"up"})

    # --- 1) Normalize the level dim name for wrf.interplevel expectations
    if level_name != "level":
        if level_name not in ds_ml.dims:
            raise ValueError(f"level_name='{level_name}' not found in ds_ml.dims")
        ds_ml = ds_ml.rename({level_name: "level"})
        if level_name in da_gh.dims:
            da_gh = da_gh.rename({level_name: "level"})

    # --- Sanity: da_gh must include 'level', 'latitude', 'longitude' at least
    for req in ("level", "latitude", "longitude"):
        if req not in da_gh.dims:
            raise ValueError(f"da_gh must have dim '{req}', got {da_gh.dims}")

    out_members = []
    for m in ds_ml[member_name].values:
        # Slice one member → shapes are now 3D (level,lat,lon) or 4D (time,level,lat,lon)
        ds_m = ds_ml.sel({member_name: m})
        out_vars = {}
        for name, da in ds_m.data_vars.items():    
            # 2D fields (e.g., surface) pass through unchanged
            if "level" not in da.dims:
                out_vars[name] = da
                continue
            # --- 2) Put variable into wrf-demanded order
            if "time" in da.dims:
                da_ord = da.transpose("time", "level", "latitude", "longitude")
            else:
                da_ord = da.transpose("level", "latitude", "longitude")
            
            # --- 3) Broadcast da_gh to match this variable exactly (adds 'time' if present)
            da_gh = da_gh.broadcast_like(da_ord)    # If da has time but da_gh doesn't, this will create a time axis via broadcasting.
            da_gh = da_gh.transpose(*da_ord.dims)

            # --- 4) Interpolate
            da_i = wrf.interplevel(da_ord, da_gh, z_coord)

            # Normalize vertical dim name
            da_i = da_i.rename({"level": "z"})
            # Ensure 'z' coord is attached
            da_i = da_i.assign_coords(z=z_coord)
            out_vars[name] = da_i

        ds_out = xr.Dataset(out_vars)
        ds_out = ds_out.expand_dims({member_name: [m]})
        out_members.append(ds_out)

    # --- Concatenate all members along 'number'
    ds_alt = xr.concat(out_members, dim=member_name)

    # --- Remove the old vertical dim if it lingered anywhere
    if "level" in ds_alt.dims:
        ds_alt = ds_alt.drop_dims("level")

    # --- Copy attrs
    ds_alt.attrs.update(ds_ml.attrs)
    return ds_alt



def regrid_to_template(ds_src, ds_tgt, vars_to_regrid, 
                       src_lat='latitude', src_lon='longitude',
                       tgt_lat='lat', tgt_lon='lon',
                       method='bilinear'):
    """
    ds_src: xr.Dataset on regular lat/lon gird
    ds_tgt: xr.Dataset with 2D lon/lat grid (curvilinear)

    vars_to_regrid: list of variable names in ds_src with dims (..., lat, lon)

    Returns: ds_out on ds_tgt's horizontal grid, with the same extra dims
    """
    
    # --- 1) Build XESMF grid dicts based on regular grid
    lon_src_1d = ds_src[src_lon].values
    lat_src_1d = ds_src[src_lat].values
    ds_in = {'lon': np.repeat(lon_src_1d[np.newaxis, :], lat_src_1d.size, axis=0),
             'lat': np.repeat(lat_src_1d[:, np.newaxis], lon_src_1d.size, axis=1)}
             

    # Specify target grid (curvilinear)
    lon_tgt_2d = ds_tgt[tgt_lon].values
    lat_tgt_2d = ds_tgt[tgt_lat].values
    ds_out_grid = {'lon': lon_tgt_2d, 'lat': lat_tgt_2d}

    # --- 2) Construct a single Regridder
    regridder = xe.Regridder(ds_in, ds_out_grid, method=method, reuse_weights=False)

    # --- 3) Regrid each variable, vectorizing over any leading dims (e.g., time, number, alt)
    out = {}
    y_dim, x_dim = ds_tgt[tgt_lat].dims  # e.g., ('y','x')

    for var in vars_to_regrid:
        da = ds_src[var]
        
        # --- Esure last two dims are (lat, lon)
        dims = list(da.dims)
        if dims[-2:] != [src_lat, src_lon]:
            da = da.transpose(*([d for d in dims if d not in (src_lat, src_lon)] + [src_lat, src_lon]))
            dims = list(da.dims)

        lead_dims = dims[:-2]
        arr = da.data 

        # reshape to (Nlead, nlat, nlon)
        nlead = int(np.prod([da.sizes[d] for d in lead_dims])) if lead_dims else 1
        arr_2d = da.data.reshape((nlead, da.sizes[src_lat], da.sizes[src_lon]))

        # apply regridder per-slice
        slabs = []
        for i in range(nlead):
            slabs.append(regridder(arr_2d[i, :, :]))
        data_rg = np.stack(slabs, axis=0)  # (Nlead, y, x)

        # reshape back and attach dims
        if lead_dims:
            new_shape = tuple(da.sizes[d] for d in lead_dims) + (ds_tgt.sizes[y_dim], ds_tgt.sizes[x_dim])
            data_rg = data_rg.reshape(new_shape)
            new_dims = tuple(lead_dims) + (y_dim, x_dim)
        else:
            new_dims = (y_dim, x_dim)

        out[var] = xr.DataArray(data_rg, dims=new_dims, coords={d: ds_src.coords[d] for d in lead_dims})
        # Add target 2D lon/lat as coords
        out[var] = out[var].assign_coords({
            tgt_lon: ((y_dim, x_dim), lon_tgt_2d),
            tgt_lat: ((y_dim, x_dim), lat_tgt_2d),
        })
    # --- 4) Build the output dataset and copy target’s meter coords
    ds_out = xr.Dataset(out)
    # carry the target’s meter coordinates (e.g., x/y in meters from 0°N,0°W)
    for cname in ds_tgt.coords:
        if ds_tgt[cname].dims == (y_dim, x_dim) and np.issubdtype(ds_tgt[cname].dtype, np.floating):
            ds_out = ds_out.assign_coords({cname: ds_tgt[cname]})


    # --- Set the dimension coordinates (meters) to match target
    if y_dim in ds_tgt.coords and ds_tgt[y_dim].ndim == 1:
        ds_out = ds_out.assign_coords({y_dim: ds_tgt[y_dim]})
    if x_dim in ds_tgt.coords and ds_tgt[x_dim].ndim == 1:
        ds_out = ds_out.assign_coords({x_dim: ds_tgt[x_dim]})

    return ds_out



def interpolate_era5ens_to_grasp(ds_ens, graspInNWP, z_coord="agl", z_only=False):
    """
    Takes the downloaded ERA5-ensemble on a regular Lat/Lon grid with hybrid model levels and 10 ensemble members (dim: number).
    Then it interpolates the data onto new vertical coordinate (AboveGroundLevel [m] using 3d-field z_agl) based on heigths from
    graspInNWP and also interpolates from regular lat/lon grid to meters from 0°N/0°W using x/y-coords from graspInNWP.
    Finally it interpolates the ERA5-Ens from a 3h resoultion to the 1h resolution of graspInNWP (bi-linear).

    Inputs:
    -------
        - ds_ens xr.Dataset:        ERA5 ensemble members with dimesnions (time, number, latitude, longitude) and with 3d filed z_agl (or z_asl)!!
        - graspInNWP xr.Dataset:    Whiffle's processed ERA5 file with coors: x,y,z all given in meters

    Output:
    -------
        - ds_era_interp xr.Dataset: Interpoalted dataset with same coords as graspInNWP (all ensemble members are full fields, i.e. NOT perturbations!!)
    
    """
    
    ## --- 1) Funtion argumetn tests
    if not (z_coord=="agl" or z_coord=="asl"):
        raise AttributeError(f"'zcoord' must either be 'agl' or 'asl' not {z_coord}")
    if "t" in ds_ens.data_vars:
        ds_ens = ds_ens.rename({"t":"T"})


    ## --- 2) Interpolate the Era5-ensemble to height above ground 
    z_coord_3d = ds_ens["z_agl"]
    zvals      = graspInNWP["z"].values
    ds_ens_zinterp = interpolate_dataset_to_alt(
        ds_ml=ds_ens, 
        da_gh=z_coord_3d, geom_heights=zvals, 
        level_name="hybrid", member_name="number")
    
    if z_only:
        return ds_ens_zinterp

    ## --- 3) Regrid the hoirzontal coordinates in the from of graspInNWP 
    vars_to_regrid = ["T","u","v","q"]  # Vars to regrid
    ds_ens_interp = regrid_to_template(
        ds_src=ds_ens_zinterp,  # your data already on alt levels if you like
        ds_tgt=graspInNWP,  # holds 2D lon/lat and x/y meters
        vars_to_regrid=vars_to_regrid,
        src_lat="latitude", src_lon="longitude",
        tgt_lat="lat", tgt_lon="lon",
        method="bilinear")


    ## --- 4) Finally, interpolate times (upscaling from 3H --> 1H)
    ds_ens_interp = ds_ens_interp.interp(time=graspInNWP.time.values)
    
    return ds_ens_interp




def add_ensemble_pertubation_to_grasp(ds_ens, graspInNWP, plusminus_pert=True):
    """ 
    Computes ensemble perturbations (x - x_bar) for all ensemble members
    and applies +/- perturbations to graspInNWP to create a new ensemble.
    Expects ds_ens to have dimension "number" and variables u, v, T, q.
    """

    # ******************************** CLEANING AND TESTING *****************************************************************************************
    # --- Replace NaNs with 0 (so missing values contribute no perturbation)
    ds_ens = ds_ens.fillna(0)
    
    # --- Ensure 'q' naming in graspInNWP and "t" --> "T" in era5 ensemble
    if "q" in ds_ens.data_vars:
        ds_ens = ds_ens.rename({"q": "qv"})
    if "t" in ds_ens.data_vars:
        ds_ens = ds_ens.rename({"t":"T"})

    # --- To avoud MergeError, drop lon/lat coords form ds_ens (if rpesent)
    for coord in ["lon","lat"]:
        if coord in ds_ens.coords:
            ds_ens = ds_ens.drop_vars(coord)
    
    # --- ) Ensure that coordinates are the same
    for coord in ["x","y","z","time"]:        
        if not np.all(ds_ens[coord] == graspInNWP[coord]):
            raise ValueError(f"\n\nCoord mismatch for {coord}. \n\tERA5Ens: {ds_ens[coord].values} .VS. \n\tgraspIn: {graspInNWP[coord].values}")
    # *************************************************************************************************************************************************


    # --- Build perturbed members
    perturb_vars = ["u", "v", "T", "qv"]
    pm_perturbations   = ["+", "-"] if plusminus_pert else ["+"]
    
    ds_members  = []
    ds_ens_pert = ds_ens - ds_ens.mean(dim="number")


    for operation in pm_perturbations:
        for ens_id in ds_ens.number.values:
            # --- Cpy graspInNWP.000.nc and select ensemble member from ERA5-ensembles 
            member_ds = graspInNWP.copy(deep=True)
            ds_pert = ds_ens_pert.sel(number=ens_id).drop_vars("number") # drop coord, otherwise it stays

            # --- apply +/- perturbations
            for var in perturb_vars:
                if var not in member_ds:
                    print(f"No perturbation added for variable: {var}")
                    continue    
                # Prrepare DataArrays
                base = member_ds[var]
                pert = ds_pert[var].astype(base.dtype, copy=False)
                # Add/subtract perturbation from graspInNWP.000.nc
                if operation == "+":
                    updated = (base + pert).astype(base.dtype, copy=False)
                else:
                    updated = (base - pert).astype(base.dtype, copy=False)

                # Preserve attrs & encoding explicitly
                updated.attrs = dict(base.attrs)  # keep units, etc.
                enc = dict(base.encoding)         # keep _FillValue, zlib, scale_factor, etc.
                # Reassign while keeping dims/coords intact
                member_ds[var] = updated
                member_ds[var].encoding = enc

            # Also keep global attrs exactly
            member_ds.attrs = dict(graspInNWP.attrs)
            # Append all member datasets to a lsit
            ds_members.append(member_ds)
            # Delete member_ds
            del member_ds

    return ds_members













#%%
## --- TEST TEST TEST
## ====================

if __name__ == "__main__":
    BASEPATH = Path("/home/maxf/projects/REFORM/data/era5/era5_ensemble/netcdf")
    ds_era = xr.open_mfdataset(f"{BASEPATH}/2025/*/P*.nc", combine='nested', concat_dim="time")

    ## --- LOAD graspIn.NWP as comparison 
    ## ====================================
    filepath = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments//spinup_da_run/2025/04/14/16/"
    
    ds_grasp = xr.open_dataset(f"{filepath}/graspInNWP.000.nc")


    ds_era_int = interpolate_era5ens_to_grasp(ds_ens=ds_era, graspInNWP=ds_grasp, z_coord="agl")
    # ds_era_agl = interpolate_era5ens_to_grasp(ds_ens=ds_era, graspInNWP=ds_grasp, z_coord="agl", z_only=True)

    ds_grasp_ens_pm = add_ensemble_pertubation_to_grasp(ds_era_int, ds_grasp, plusminus_pert=True)

#%%
    # TEST COMPARED TO OTHER DATA
    basepath = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/ /spinup_da_run/2025/04/14"
    ds_base = xr.open_dataset(f"{basepath}/16/graspInNWP.000.nc")
    ds_list = []
    for i in range(20):
        label=i+1
        ds = xr.open_dataset(f"{basepath}/16_m{str(i+1).zfill(2)}/graspInNWP.000.nc")
        ds = ds.expand_dims(ens=[label])
        ds_list.append(ds-ds_base)
    ds_ens = xr.concat(ds_list, dim="ens")




    #%%
    xcbw, ycbw = 632303.3, 5759453.4
    ds_grasp_enscbw = ds_grasp_ens.interp(x=xcbw, y=ycbw)

    z0=0
    z1=12

    var = "T"

    avg = ds_grasp_enscbw[var].isel(z=slice(z0,z1), time=10).mean(dim="member")
    std = ds_grasp_enscbw[var].isel(z=slice(z0,z1), time=10).std(dim="member")

    avg.plot(y="z")
    for i in ds_grasp_enscbw.member.values:
        ds_grasp_enscbw[var].isel(z=slice(z0,z1), time=10, member=i-1).plot(color="tab:orange", alpha=0.25, y="z")
    # (avg+std).plot(color="tab:orange", alpha=0.25, y="z")
    # (avg-std).plot(color="tab:orange", alpha=0.25, y="z")


    #%%


    ## Interpolate ERA5-ENS and ERA5-GRASP to Cabauw 
    xcbw, ycbw = 632303.3, 5759453.4
    ds_grasp_cbw = ds_grasp.interp(x=xcbw, y=ycbw)
    ds_erain_cbw = ds_era_int.interp(x=xcbw, y=ycbw)
    # ds_era_cbw_native = ds_era_agl.interp(longitude=5.171, latitude=52.08)




    ds_erain_cbw["M"] = np.hypot(ds_erain_cbw["u"], ds_erain_cbw["v"])
    ds_grasp_cbw["M"] = np.hypot(ds_grasp_cbw["u"], ds_grasp_cbw["v"])

    #%%
    ## PLOTTING --- EVALUATION OF ERA5 ENSEMBLE
    ## ==========================================

    zlow, zhigh = 0, 300


    def plot_era_grasp_vs_ens(zlow, zhigh):
        grasp_cbw_avg300 = ds_grasp_cbw.sel(z=slice(zlow,zhigh)).mean(dim="z")
        era5e_cbw_avg300 = ds_erain_cbw.sel(z=slice(zlow,zhigh)).mean(dim="z")

        era5e_cbw_avg300_avg = era5e_cbw_avg300.mean(dim="number")
        era5e_cbw_avg300_std = era5e_cbw_avg300.std(dim="number")


        fig,ax = plt.subplots(ncols=3, figsize=(10,4))
        for i,var in enumerate(["M", "T", "q"]):
            for membid in era5e_cbw_avg300["number"].values:
                era5e_cbw_avg300[var].sel(number=membid).plot(color="k", alpha=.25, ax=ax[i])
            era5e_cbw_avg300_avg[var].plot(label="ecmwf", color="tab:orange", ax=ax[i])
            if var == "q":
                var="qv"
            grasp_cbw_avg300[var].plot(label="grasp", color="tab:blue", ax=ax[i])

            ax[i].set_title(f"{var} avg between {zlow} and {zhigh}m")

            ax[i].tick_params(axis='x', labelrotation=45)
        fig.tight_layout()


    plot_era_grasp_vs_ens(0,300)
    plot_era_grasp_vs_ens(500,1000)
    plot_era_grasp_vs_ens(1000,2500)
    plot_era_grasp_vs_ens(2000,8000)


    #%%

    ds_graspt0 = ds_grasp.sel(time="2025-04-14 22:00")
    ds_eraint0 = ds_era_int.sel(time="2025-04-14 22:00")

    ds_graspt0["M"] = np.hypot(ds_graspt0["u"], ds_graspt0["v"])
    ds_eraint0["M"] = np.hypot(ds_eraint0["u"], ds_eraint0["v"])



    graspt0_avg300 = ds_graspt0.sel(z=slice(zlow,zhigh)).mean(dim="z")
    era5et0_avg300 = ds_eraint0.sel(z=slice(zlow,zhigh)).mean(dim="z")

    era5et0_avg300_avg = era5et0_avg300.mean(dim="number")
    era5et0_avg300_std = era5et0_avg300.std(dim="number")


    # %%
    vmax=12
    era5et0_avg300_avg["M"].plot(vmax=vmax)
    plt.show()
    graspt0_avg300["M"].plot(vmax=vmax)


    #%%
