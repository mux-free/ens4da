#%%
%load_ext autoreload
%autoreload 2

#%%
import numpy as np
import xarray as xr
import pandas as pd
from datetime import datetime, timedelta
# Plottig
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cartopy.crs as ccrs
from matplotlib.lines import Line2D
from pathlib import Path


# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- Own modules
from ensemble4da.observations.obs_operator import ObservationOperator
import ensemble4da.plot_fct.grasp_on_geomap as geo
from ensemble4da.evaluation.calc_rmse import rmse_conductor
# Spectra
import plotting_analysis.spectral as spectral
# Utils
from utils.util import unstagger_u_v
from utils.utils_OBScoords import get_observation_coords as lidar_coord_dict
from utils.utils_plotting import add_cb

#%%

def load_exp_data(expname, adjust_coords_for_rs=False):
    
    def load_ds(path, xslice=slice(60,196), yslice=slice(72,208), zslice=slice(0,25)):
        ds = xr.open_dataset(path)
        ds = ds.isel(xf=xslice, yf=yslice, zf=zslice)
        return ds
    
    dsda        = load_ds(f"{base_dir}/{expname}/data_assim/run/output/graspOutSimdata.ensemble.nc")
    dsctrl      = load_ds(f"{base_dir}/{expname}/data_assim/run/output/graspOutSimdata.control.nc")

    xvals, yvals = dsda["xf"].values, dsda["yf"].values

    ds_rsi      = load_ds(f"{base_dir}/{expname}/data_assim/run/output/graspRestartIn.ensemble.nc")
    ds_rso      = load_ds(f"{base_dir}/{expname}/data_assim/run/output/graspRestartOut.ensemble.nc")
    ds_rsi_ctrl = load_ds(f"{base_dir}/{expname}/data_assim/run/output/graspRestartIn.control.nc")
    ds_rso_ctrl = load_ds(f"{base_dir}/{expname}/data_assim/run/output/graspRestartOut.control.nc")
    
    if adjust_coords_for_rs:
        ds_rsi["xf"], ds_rsi["yf"] = xvals, yvals
        ds_rso["xf"], ds_rso["yf"] = xvals, yvals
        ds_rsi_ctrl["xf"], ds_rsi_ctrl["yf"] = xvals, yvals
        ds_rso_ctrl["xf"], ds_rso_ctrl["yf"] = xvals, yvals

    return dict(ds_da = dsda, 
                ds_ctrl = dsctrl, 
                ds_rsi = ds_rsi,
                ds_rso = ds_rso,
                ds_rsi_ctrl = ds_rsi_ctrl,
                ds_rso_ctrl = ds_rso_ctrl,
                )


def load_experiments(name_dict:dict, adjust_coords_for_rs:bool) -> dict:
    exp_dict = dict()
    for key, name in name_dict.items():
        exp_data = load_exp_data(name, adjust_coords_for_rs)
        exp_dict[key] = exp_data
    return exp_dict







## PLOT RMSE OVER ALL LIDARS AND RMSE AT CABAUW
def plot_rmse_multiple_stations(
        ens_tpye:list, 
        rmse_dict:dict, 
        spread_dict:xr.DataArray|None=None,
        savefig:bool=False
        ):

    fig,axs=plt.subplots(nrows=1,ncols=1, figsize=(6,5), sharey=False, sharex=True)        
    
    handles = []
    lines = []

    # for rmse_dict in [rmse_lidars,rmse_cabauw]:
    for expname, rmse in rmse_dict.items():


        color=color_exp_dict[expname]
        
        if expname.upper() in ens_tpye:
            rmse["rmse_time_total"].plot(ax=axs, color=color, _labels=False, marker="o", markersize=3)
            lines.append(f"{expname.upper()}:  {rmse['rmse_overall']:.2f}")
            handles.append(Line2D([0],[0], color=color, label=expname.upper()))
        
            # Plot spread 
            if expname!="ctrl":
                da_spread = spread_dict[expname] if spread_dict is not None else None
                if da_spread is not None:
                    da_spread = da_spread.mean(dim=["station","zf"])
                    da_spread.plot(ax=axs, color=color, _labels=False, alpha=0.75, linestyle="--")

        axs.text(
            0.05, 0.03, "\n".join(lines),
            transform=axs.transAxes,
            ha="left", va="bottom",
            fontsize=12,
            bbox=dict(boxstyle="round", fc="linen", ec="0.8", alpha=0.9)
        )
    
    axs.set_ylim(0, None)
    axs.set_ylabel(f"RMSE of Wind Speed [m/s]")
    axs.grid(alpha=.25)

    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.98), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.85))

    if savefig:
        fig.savefig(f'{fig_savedir}/timeseries_rmse_total.png', dpi=400)

    return axs


def plot_rmse_per_station(
        rmse_dict:dict, 
        lidar_list:list, 
        spread_dict:dict|None=None,
        savefig:bool=False
        ):


    totplots = len(list(lidar_list))

    ncols = 4 if totplots>6 else 3
    nrows = int(np.ceil(totplots/ncols))

    ## ---------- PLOT RMSE time-series for each station
    fig,ax=plt.subplots(nrows=nrows,ncols=ncols, figsize=(4*ncols,3*nrows), sharey=False, sharex=True)
    axs=ax.flatten()


    for idx,stn in enumerate(lidar_list):      #["BSA","BSB","HKN","HKWA","HKZA","HKZB"]
        # Plot time-series RMSEs (skip gracefully if a station is missing)
        lines = []
        for exp_type in list(rmse_dict):
            # --- Plot data
            color=color_exp_dict[exp_type]
            rmse_dict[exp_type]["rmse_time_per_station"][stn].plot(ax=axs[idx], color=color, _labels=False)
            # --- Add textbox with scalar RMSEs per station (:.2f)
            lines.append(f"{exp_type.upper()}:   {rmse_dict[exp_type]['rmse_per_station'].sel(station=stn).item():.2f}")        
        

            # Plot spread if desired
            if exp_type!="ctrl":
                da_spread = spread_dict[exp_type] if spread_dict is not None else None
                if da_spread is not None:
                    da_std = da_spread.sel(station=stn).mean(dim="zf")
                    da_std.plot(ax=axs[idx], color=color, alpha=0.75, linestyle="--")
                


        axs[idx].text(
            0.02, 0.03, "\n".join(lines),
            transform=axs[idx].transAxes,
            ha="left", va="bottom",
            fontsize=9,
            bbox=dict(boxstyle="round", fc="linen", ec="0.8", alpha=0.9)
        )

        # --- Rotate time ticks by 45° and right-align
        for label in axs[idx].get_xticklabels():
            label.set_rotation(45)
            label.set_ha("right")
        if idx % 3 == 0: axs[idx].set_ylabel(f"{varname}")
        if idx >= 3: axs[idx].set_xlabel("Time")
        axs[idx].set_ylim(0, None)
        axs[idx].set_title(f"RMSE at {stn}")
        axs[idx].grid(alpha=.25)

    # Shared legend

    handles = []
    for key,value in color_exp_dict.items():
        handles.append(Line2D([0],[0], color=value,   label=key))

    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.93), frameon=False)
    fig.suptitle(f"RMSE time-series over all stations", y=0.98)
    fig.tight_layout(rect=(0,0,1,0.9))


    if savefig:
        fig.savefig(f'{fig_savedir}/timeseries_rmse_per_station.png', dpi=400)



#%%


date = "20250925_17"
date_ymd = date.split("_")[0]

tstamp = datetime.strptime(date, "%Y%m%d_%H")
time_folder = tstamp.strftime('%Y%m%d_%H')

date_folder = f"{date[0:4]}/{date[4:6]}/{date[6:8]}/{int(date[9:11])-4}"

bvnames = {
    "c12V": "bgm_ncyc12_dtcyc1200s_LocVar_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "c4L":  "bgm_ncyc4_dtcyc3600s_LocVar_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "c4V":  "bgm_ncyc4_dtcyc3600s_Loc10_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "c8V":  "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
}

color_exp_dict = {
    "c12V": "tab:blue",
    "c4L":  "cyan",
    "c4V":  "tab:orange",
    "c8V":  "tab:purple",
    "ctrl": "k"
}


base_dir = Path(f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/{date}")


#%%
# ********************************************************************
# --- LOAD DATA
exp_dict = load_experiments(bvnames, adjust_coords_for_rs=True)

# --- Set universal constants (e.g. xf/yf offsets)
ename = list(bvnames)[0]
xf_val, yf_val = exp_dict[ename]["ds_da"]["xf"].values, exp_dict[ename]["ds_da"]["yf"].values

#%%

fig_savedir = Path(f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/experiments/")
fig_savedir.mkdir(parents=True, exist_ok=True)




#%%

## *********** Investigate Analyisis Updates  |  Ensemble Spread  |  I.C. perturbaiton  for all cycles
zlev = 300



## ----------------------------------
## PLOTTING




def plot_ensemble_stats_on_geomap(
        dict_of_methods, 
        pert_type:str, 
        varname:str, 
        vmax=1.5,
        zlev=None,
        prior_spread=False,
        assim_lidars:list|None=None,
        valid_lidars:list|None=None,
        contour:None|float=None,
        savefig:bool=False
        ):


    # Ensure corret perturbation type
    if pert_type == "analysis_update":
        desc = "Analysis update"
    elif "ic_pert" in pert_type:
        desc = "post perturbation"
    elif "prior" in pert_type:
        desc = "prior perturbation"

    elif pert_type == "ens_spread":
        if prior_spread:
            desc = "Ensemble STD (prior)"
        else:
            desc = "Ensemble STD (analysis)"
    else:
        raise ValueError(f"pert_type must be either 'analysis_update', 'ic_pert' or 'ens_spread'. Not {pert_type}")

    # def adjust_coord(da, x, y):
    #     da["xf"] = x
    #     da["yf"] = y
    #     return da

    diff_dict=dict()
    da=xr.DataArray()
    for key, ensdict in dict_of_methods.items():
        da = get_perturbation(ensdict, varname, pert_type=pert_type, zlev=zlev, prior_spread=prior_spread)
        # da = adjust_coord(da, xftrue, yftrue)
        diff_dict[key] = da

    times = da["time"].values[:-1]
    xf_adjust, yf_adjsut = da["xf"].values, da["yf"].values


    # --- PLOTTING
    ## SetUp Map details
    utm31 = ccrs.epsg(32631)   # data CRS
    plate = ccrs.PlateCarree() # lon/lat display CRS

    vmin   = -vmax    if not pert_type == "ens_spread" else 0
    cmap   = "RdBu_r" if not pert_type == "ens_spread" else "afmhot_r"
    extend = "both"   if not pert_type == "ens_spread" else "max"
    
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax+0.01)
    
    ncols = len(list(dict_of_methods))
    nrows = times.shape[0]

    ## START PLOTTING
    fig,ax = plt.subplots(
        ncols=ncols, nrows=nrows, 
        sharey=True, sharex=True,
        figsize=(6*ncols, 4*nrows), 
        subplot_kw={"projection": plate}, dpi=300
        )
    
    for i, time in enumerate(times):
        
        for idx in range(ncols):
            lonlat_box = geo.setup_map(ax=ax[i,idx], crs=plate, draw_domain=True, x_grasp=xf_adjust, y_grasp=yf_adjsut)
        
        for j, (key, da) in enumerate(diff_dict.items()):
            
            
            if contour is not None:   
        
                cs = geo.plot_grasp_geo_coords(
                    ax=ax[i,j],
                    da=da.sel(time=time), 
                    transform=utm31,  
                    contour=contour, 
                    contour_kwargs={"linewidths": 0.8, "colors": "k"},
                    clabel=True)
            
        
            else:
                im = geo.plot_grasp_geo_coords(
                    ax=ax[i,j], 
                    da=da.sel(time=time), 
                    transform=utm31, 
                    cmap=cmap, 
                    norm=norm
                    )

                add_cb(ax[i,j], im, size="2.2%", pad=0.02, extend=extend)   
                ax[i,j].set_title(f"{key} {desc} time: {str(time)[11:16]}")


            # Add obs-stations
            if assim_lidars is not None:
                coord_dict={}
                for key,values in lidar_coord_dict().items():
                    if key in assim_lidars:
                        coord_dict[key] = values
                geo.plot_obs_network(ax=ax[i,j], coord_dict=coord_dict, color="tab:red")
            if valid_lidars is not None:
                coord_dict={}
                for key,values in lidar_coord_dict().items():
                    if key in valid_lidars:
                        coord_dict[key] = values
                geo.plot_obs_network(ax=ax[i,j], coord_dict=coord_dict, color="tab:green")


    if savefig:
        desc = desc.replace(" ", "_").replace("(", "").replace(")", "").lower()
        fig.savefig(f'{fig_savedir}/map_{desc}.png', dpi=400)






def get_perturbation(
    ensdict:dict,
    varname:str,
    pert_type:str,
    zlev:int|None,
    prior_spread:bool=True,
    ):

    if pert_type == "analysis_update":
        da = (ensdict["ds_rsi"][varname+"_avg"] - ensdict["ds_rso"][varname+"_avg"])
    elif "ic_pert" in pert_type:
        da = (ensdict["ds_rsi"][varname+"_avg"] - ensdict["ds_rsi_ctrl"][varname])
    elif "prior" in pert_type:
        da = (ensdict["ds_rso"][varname+"_avg"] - ensdict["ds_rso_ctrl"][varname])
    elif pert_type == "ens_spread":
        if prior_spread:
            da = ensdict["ds_rso"][varname+"_std"]
        else:
            da = ensdict["ds_rsi"][varname+"_std"]
    else:
        raise ValueError(f"pert_type must be either 'analysis_update', 'ic_pert' or 'ens_spread'. Not {pert_type}")
    
    if zlev:
        da = da.sel(zf=zlev,method="nearest")
    
    return da



varname="M"
plot_ensemble_stats_on_geomap(
    exp_dict, "analysis_update", varname, savefig=True, zlev=zlev,
    vmax=20, assim_lidars=list(lidar_dict_assim), valid_lidars=list(lidar_dict_valid), 
    contour=None)

# plot_ensemble_stats_on_geomap(
#     exp_dict, "ens_spread", varname, savefig=True, zlev=zlev,
#     vmax=1.5, assim_lidars=list(lidar_dict_assim), valid_lidars=list(lidar_dict_valid))

# plot_ensemble_stats_on_geomap(
#     exp_dict, "ic_pert", varname, savefig=True, zlev=zlev,
#     vmax=1.5, assim_lidars=list(lidar_dict_assim), valid_lidars=list(lidar_dict_valid))


#%%
plot_ensemble_stats_on_geomap(
    exp_dict, "prior", varname, savefig=True, zlev=zlev,
    vmax=None, assim_lidars=list(lidar_dict_assim), valid_lidars=list(lidar_dict_valid))



#%%
# ---------------------------   
# Load Observations
# ---------------------------   
random_expname = next(iter(bvnames.values()))
obs_path = f"{base_dir}/{random_expname}/obs_data"
ds_assim = xr.open_dataset(f"{obs_path}/assimilated/ds_obs_assim.nc")
ds_valid = xr.open_dataset(f"{obs_path}/validation/ds_os_valid.nc")

lidar_dict_assim = dict()
lidar_dict_valid = dict()
for stn in ds_assim.station.values:
    lidar_dict_assim[str(stn)] = ds_assim.sel(station=stn)
for stn in ds_valid.station.values:
    if stn=="L2FA1":
        continue
    lidar_dict_valid[str(stn)] = ds_valid.sel(station=stn)

#%%
# ---------------------------   
# APPLY Observation Operator
# ---------------------------   

def get_wind_speed_direction(ds):
    try:
        uvar, vvar ="u_avg", "v_avg"
        ds["M"] = np.hypot(ds[uvar], ds[vvar])
    except:
        uvar, vvar ="u", "v"
        ds["M"] = np.hypot(ds[uvar], ds[vvar])

    ds["D"] = (np.degrees(np.arctan2(-ds[uvar], -ds[vvar])) % 360)
    return ds

def apply_obsop(ds, lidar_dict:dict, variables:list, zf_range=None):
    obsop = ObservationOperator(lidar_dict=lidar_dict, zf_range=zf_range, pred_vars=variables)
    ds_oo = obsop(ds)
    ds_oo  = get_wind_speed_direction(ds_oo)
    return ds_oo

# Variables that will be provided at observation-location
variables = ["u_avg","v_avg","u_std","v_std","M_avg","M_std"]

# -- Apply ObsOp to get the model output at observation locations
assim_oo = dict()
valid_oo = dict()
for key, value in exp_dict.items():
    ds = value["ds_da"]
    ds_oo_assim = apply_obsop(ds, lidar_dict_assim, variables)
    ds_oo_valid = apply_obsop(ds, lidar_dict_valid, variables)
    assim_oo[key] = ds_oo_assim
    valid_oo[key] = ds_oo_valid
# Additional ObsOp for control run
variables = ["u","v","M"]
ds = value["ds_ctrl"] # type: ignore
ds_oo_assim = apply_obsop(ds, lidar_dict_assim, variables)
ds_oo_valid = apply_obsop(ds, lidar_dict_valid, variables)
assim_oo["ctrl"] = ds_oo_assim
valid_oo["ctrl"] = ds_oo_valid


#%%

ds_oo = assim_oo["c12V"].resample(time="10min", label="right", closed="right").mean() 

for stn in list(lidar_dict_assim)[0:1]:
    da_pob = ds_oo.sel(station=stn)["M"].sel(zf=200, method="nearest")
    da_obs = lidar_dict_assim[stn]["M"].sel(zf=200, method="nearest")





#%%


#### -------- PLOT RMSE
####################################

def get_spread_dict(ds_oo, varname):
    spread_dict = dict()
    for key, ds in ds_oo.items():
        if key=="ctrl":
            continue
        ds = ds.resample(time="10min", label="right", closed="right").mean() 
        obt_x0t0 = lidar_dict_assim[list(lidar_dict_assim)[1]].isel(time=0)[varname]
        z_valid = obt_x0t0["zf"].where(np.isfinite(obt_x0t0), drop=True).values
        spread_dict[key] = ds.sel(zf=z_valid)[varname+"_std"]

    return spread_dict

# ---  Calculate RMSE dict
varname="M"
rmse_dict_assim = rmse_conductor(assim_oo, lidar_dict_assim, varname, lidar_list=list(lidar_dict_assim)) 
rmse_dict_valid = rmse_conductor(valid_oo, lidar_dict_valid, varname, lidar_list=list(lidar_dict_valid)) 


spread_dict_assim = get_spread_dict(assim_oo, varname="M")
spread_dict_valid = get_spread_dict(valid_oo, varname="M")

# --- plotting
ax1 = plot_rmse_multiple_stations(ens_tpye=list(assim_oo), rmse_dict=rmse_dict_assim, spread_dict=spread_dict_assim, savefig=True)
ax2 = plot_rmse_multiple_stations(ens_tpye=list(assim_oo), rmse_dict=rmse_dict_valid, spread_dict=spread_dict_valid, savefig=True)


ax1.set_ylabel(f"RMSE of {varname}")
ax2.set_ylabel(f"RMSE of {varname}")


#%%


plot_rmse_per_station(rmse_dict=rmse_dict_assim, lidar_list=list(lidar_dict_assim), spread_dict=spread_dict_assim, savefig=True)
plot_rmse_per_station(rmse_dict=rmse_dict_valid, lidar_list=list(lidar_dict_valid), spread_dict=spread_dict_valid,savefig=True)




#%%

exp_list = list(rmse_dict_assim)
for name in exp_list:
    rmse = rmse_dict_assim[name]['rmse_overall']
    rmse_dict_assim[name]["rmse_time_total"].plot(label=f"{name} {rmse:.2f}", color=color_exp_dict[name])
plt.title("Assim")
plt.legend()

#%%
exp_list = list(rmse_dict_assim)
for name in exp_list:
    rmse = rmse_dict_valid[name]['rmse_overall']
    rmse_dict_valid[name]["rmse_time_total"].plot(label=f"{name} {rmse:.2f}", color=color_exp_dict[name])
plt.title("Valid")
plt.legend()











#%%

# --- Inspect Cabauw Data
cdir = "/home/maxf/projects/REFORM/data/observation/cabauw/Cabauw_tower_10min"
cdat = "cesar_tower_meteo_lb1_t10_v1.3_202510.nc"

dsc = xr.open_dataset(f"{cdir}/{cdat}")

dsc["F"].plot(vmax=20)
