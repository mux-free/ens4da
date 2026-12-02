#%%
%load_ext autoreload
%autoreload 2

#%%
import numpy as np
import xarray as xr
import pandas as pd
from datetime import datetime, timedelta

# Plottig
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from pathlib import Path
# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- Own modules
import ensemble4da.evaluation.data_processing.ens4da_loader as load_case

import ensemble4da.evaluation.metrics.forecast_scores as fc
import ensemble4da.evaluation.metrics.innovation_diagnostics as innov_diag

import ensemble4da.evaluation.plotting_func.geomap_plots as geoplot
import ensemble4da.evaluation.plotting_func.metric_plots as metric_plot
import ensemble4da.evaluation.plotting_func.plot_innov_stats as innov_plot
import ensemble4da.evaluation.plotting_func.spectral_plots as specplot


from ensemble4da.plot_fct.plot_style import apply_style
apply_style()

#%%

color_exp_dict = {
    "wn": "#ffae42",    # orange yellow
    "rn": "#CF1601",    # spectrum red
    "nmc": "#808000",   # olive
    "bv": "#0000FF",    # blue
    "era": "#9c52f2",   # aconite violet
    "ctrl": "k",
    # "hybrid": "gold",
    # "hybrid1": "tab:green",
    # "wn2": "darkturquoise"
}

title_ensgen_dict = {
    "wn":   "WhiteNoise",
    "rn":   "RedNoise",
    "nmc":  "NMC",
    "bv":   "Breeding",
    "era":  "ERA5Ens",
    "ctrl": "CTRL",
    # "hybrid": "RN_BV",
    # "hybrid1": "ERA_BV",
    # "hybrid2": "NMC_BV",
}

# --- all possible experiemnt names
EXP_NAME_WN  = "wn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
EXP_NAME_WN2  = "wn_ne20pm_u1Thl0_6qt1_5_Nx256dx2000"
EXP_NAME_RN  = "rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
EXP_NAME_NMC = "nmc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
EXP_NAME_ERA = "era_ne20pm_Nx256dx2000"
EXP_NAME_BV  = "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
# EXP_NAME_RN_BV  = "hybrid_rn_bv"
# EXP_NAME_ERA_BV  = "hybrid_era_bv"

expnames: dict = dict(
    wn=EXP_NAME_WN,
    # wn2=EXP_NAME_WN2,
    rn=EXP_NAME_RN,
    nmc=EXP_NAME_NMC,
    era=EXP_NAME_ERA,
    bv=EXP_NAME_BV,
    # hybrid=EXP_NAME_RN_BV,
    # hybrid1=EXP_NAME_ERA_BV,
    )



#%%

# date = "20250724_02" # with hybrid run

# date = "20250608_10"  # wieringerwerf run
date = "20250128_17"  
date = "20250805_14"  

load_hybrid=False # name of hybrid method


tstamp = datetime.strptime(date, "%Y%m%d_%H")

########          LOAD SIMULATION DATA           ############
#############################################################
time_folder = tstamp.strftime('%Y%m%d_%H')
base_dir =f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/{time_folder}"

fig_savedir = Path(f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/experiments/{time_folder}")
fig_savedir.mkdir(parents=True, exist_ok=True)





#%%
variable = "M"
cutoff_time = tstamp + timedelta(minutes=210)


load_spectra = True
output = load_case.load_case_data_dfinnov(
    date_list=[date],
    expnames=expnames,
    variable=variable,
    obs_type=None,
    adjust_coords_for_rs=True,
    load_simdata_field=True,
    load_predobs=False,
    load_restart_fields=True,
    load_ens_perts=True,
    cutoff_time=cutoff_time,
    x_slice=slice(64, 192),
    y_slice=slice(76, 204),
    z_slice=slice(0,23),
    load_spectra=load_spectra
    )

if load_spectra:
    datadict_fields, _, spectra_dict = output
else:
    datadict_fields, _ = output


datadict_valid, innov_dict_valid_raw = load_case.load_case_data_dfinnov(
    date_list=[date],
    expnames=expnames,
    variable=variable,
    obs_type="obs_valid",
    round_predobs_to="10min",
    load_control=True,
    control_method="rn",
    load_simdata_field=False,
    load_predobs=True,
    load_restart_fields=False,
    load_ens_perts=False,
    x_slice=slice(64, 192),
    y_slice=slice(76, 204),
    z_slice=slice(0,23),
    cutoff_time=cutoff_time,
    load_spectra=False
)


datadict_assim, innov_dict_assim_raw = load_case.load_case_data_dfinnov(
    date_list=[date],
    expnames=expnames,
    variable=variable,
    obs_type="obs_assim",
    round_predobs_to="10min",
    load_control=True,
    control_method="rn",
    load_simdata_field=False,
    load_predobs=True,
    load_restart_fields=False,
    load_ens_perts=False,
    x_slice=slice(64, 192),
    y_slice=slice(76, 204),
    z_slice=slice(0,23),
    cutoff_time=cutoff_time,
    load_spectra=False
)


innov_dict_assim = {}
for key, value in innov_dict_assim_raw.items():
    value["time"] = value["time"] - pd.Timedelta(minutes=5)
    innov_dict_assim[key] = value 

innov_dict_valid = {}
for key, value in innov_dict_valid_raw.items():
    value["time"] = value["time"] - pd.Timedelta(minutes=5)
    innov_dict_valid[key] = value 

#%%

ensgen_dict = {}
for key, value in datadict_fields.items():
    if key in list(expnames):
        ensgen_dict[key] = value

ds_lidar_assim = datadict_fields["obs_assim"]
ds_lidar_valid = datadict_fields["obs_valid"]
assim_lidars = ds_lidar_assim.station.values
valid_lidars = ds_lidar_valid.station.values



#%%

##################################################
###               START PLOTTING               ###
##################################################

keys_to_drop = {"obs_assim", "obs_valid"}
datadict_exp = {k: v for k, v in ensgen_dict.items() if k not in keys_to_drop}

## *********** Investigate Analyisis Updates  |  Ensemble Spread  |  I.C. perturbaiton  for all cycles
zlev = 300


#%%

from ensemble4da.observations.obs_loader import ObsLoader


color_exp_dict = {
    "wn": "#ffae42",    # orange yellow
    "rn": "#CF1601",    # spectrum red
    "nmc": "#808000",   # olive
    "bv": "#0000FF",    # blue
    "era": "#9c52f2",   # aconite violet
    "ctrl": "k",
    # "hybrid": "gold",
    # "hybrid1": "tab:green",
    # "wn2": "darkturquoise"
}

LABEL_FONT = 11

assim_stations = [str(lid) for lid in assim_lidars]
valid_stations = [str(lid) for lid in valid_lidars]

plot_members = False
all_in_one = True

av_switch = "valid"
av_switch = "assim"

stations = assim_stations if av_switch=="assim" else valid_stations
stations = ("LEG", "CBW")

title_dict = {
    "CBW": "Cabauw",
    "LEG": "LEG"
}


obs_loader = ObsLoader(
    timestamp=tstamp,
    extra_days=1,
    station_names=stations
    )
lidar_dict_raw = obs_loader()


def shift_time(da, dt_min=-10):
    da["time"] = da["time"] + pd.Timedelta(minutes=dt_min)
    return da


zlev = 200

fig_savedir_timeseries = fig_savedir / "stations"
fig_savedir_timeseries.mkdir(parents=True, exist_ok=True)


vmins = [9, 5]
vmaxs = [13, 14]

# station = "LEG"

nrows = 1 if all_in_one else len(stations)
ncols = 2 if all_in_one else 5
fig,axes=plt.subplots(
    nrows=nrows, ncols=ncols, 
    figsize=(5*ncols,3.5*nrows), 
    sharey=False, sharex=True
    )


# handles for fig.legend above panel
handle_by_label = {}
       

for i, station in enumerate(stations):
    
    axs=axes.ravel()
    vmax,vmin = 0,np.inf

    for j,(ensgen,c) in enumerate(color_exp_dict.items()):
        
        if ensgen=="wn2":
            continue
        
        # Handle leend handles 
        title_method = title_ensgen_dict.get(ensgen, None)
        label_legend = title_method if title_method is not None else ensgen
        if label_legend not in handle_by_label:
            color = color_exp_dict[ensgen.lower()]
            handle_by_label[label_legend] = Line2D([0], [0], color=color, lw=2, label=label_legend)

        
        idx = i if all_in_one else i*5 + j
    
        if ensgen=="ctrl":
            continue
        da = datadict_assim[ensgen]["ds_po_sd_ens"]["M"].sel(zf=zlev, method="nearest").sel(station=station)
        
        t0,t1 = da.time[0] - pd.Timedelta(minutes=10) , da.time[-1] + pd.Timedelta(minutes=10)
        da_obs = lidar_dict_raw[station]["M"].sel(zf=zlev, method="nearest").sel(time=slice(t0,t1))
        da_obs = da_obs.assign_coords(time=da_obs.time + np.timedelta64(10, "m"))
        da_obs = da_obs.isel(time=slice(None,-2))
        
        
        da_obs_30 = da_obs.resample(time="30min", closed="right", label="right").mean()
        da_obs_30 = da_obs[::3]
        da_obs_30 = da_obs_30.assign_coords(time=da_obs_30.time - np.timedelta64(10, "m"))
        # da_obs_30 = da_obs_30.isel(time=slice(None,-1))

        # --- Handle max and min values
        vmax = vmaxs[i]
        vmin = vmins[i]

        if plot_members:
            if not ensgen=="ctrl":
                for membid in range(20):
                    da.isel(member=membid).plot(
                        color=c, alpha=0.35, linewidth=0.5, ax=axs[idx])


        # --- Control line
        da_ctrl = datadict_assim["rn"]["ds_po_sd_ctrl"]["M"].sel(zf=zlev, method="nearest").sel(station=station)

        # -- Time-shift
        da_ctrl = shift_time(da_ctrl)
        da = shift_time(da)
        da_obs = shift_time(da_obs)


        # --- Plotting
        if j==0:
            da_ctrl.plot(color="k", alpha=0.9, ax=axs[idx], linewidth=2, label="ctrl")
        da.mean(dim="member").plot(color=c, alpha=0.99, ax=axs[idx], linewidth=2)
        da_obs_30[1:].plot(color="tab:green", ax=axs[idx], linewidth=.0005, marker="s", label="Obs", markersize=6)
        # da_obs.plot(color="tab:green", ax=axs[idx], linewidth=.75)

        axs[idx].set_ylim(np.floor(vmin), np.ceil(vmax))

        # --- Aestaetics
        axs[idx].set_title("")
        axs[idx].grid()

        axs[idx].set_title(f"{title_dict[station]}", fontsize=LABEL_FONT+2)

        if idx%ncols==0:
            axs[idx].set_ylabel("Wind Speed [m/s]", fontsize=LABEL_FONT)
        else:
            axs[idx].set_ylabel("")

        axs[idx].set_xlabel("")

        axs[idx].locator_params(axis="y", nbins=5)
        axs[idx].tick_params(axis="y", labelsize=LABEL_FONT)
        axs[idx].tick_params(axis="x", labelsize=LABEL_FONT)


    # Fig-legend

    # Shared legend: merge & deduplicate
    # flat_handles = sum(handles, [])
    # handle_by_label = {h.get_label(): h for h in flat_handles}
    fig.legend(
        handles=list(handle_by_label.values()),
        loc="upper center", ncol=3,  # adjust ncol
        bbox_to_anchor=(0.5, 1.12),
        fontsize=LABEL_FONT+1,
        frameon=False
    )


    # fig.suptitle(f"{station}  zlev: {zlev}")

    # axs[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{fig_savedir_timeseries}/{av_switch}_timeseries_z{zlev}.png", dpi=300)



#%%
## PLOTTING
## ----------------------------------
varname="M"
geoplot.plot_ensemble_stats_on_geomap(
    datadict_exp, "analysis_update", varname, fig_savedir=fig_savedir, zlev=zlev,
    assim_lidars=assim_lidars, valid_lidars=None, 
    contour=None, 
    time_islice=slice(None,None),
    maxval=2.6, 
    )


# geoplot.plot_ensemble_stats_on_geomap(
#     datadict_exp, "ens_spread", varname, fig_savedir=fig_savedir, zlev=zlev,
#     maxval=None, assim_lidars=assim_lidars, valid_lidars=valid_lidars)

#%%
geoplot.plot_ensemble_stats_on_geomap(
    datadict_exp, "ens_spread", varname, fig_savedir=fig_savedir, zlev=zlev,
    maxval=2, assim_lidars=assim_lidars, prior_spread=True,  valid_lidars=valid_lidars)

#%%
#### -------- PLOT RMSE
####################################

time_mode = "absolute"

rmse_dict_assim = fc.calc_rmse(innov_dict_assim, time_axis=time_mode, z_lev="all", station="all")
rmse_dict_valid = fc.calc_rmse(innov_dict_valid, time_axis=time_mode, z_lev="all", station="all")


rmse_dicts = {"Assimil ation Data": rmse_dict_assim, "Validation Data": rmse_dict_valid}

metric_plot.plot_timeseries_metric(
        metric_dict=rmse_dicts,
        metric_name="rmse",
        color_exp_dict=color_exp_dict,
        time_axis=time_mode,
        plot_spread=True,
        fig_savedir=fig_savedir)

#%%

crps_dict_assim = fc.calc_crps(innov_dict_assim, time_axis=time_mode, z_lev="all", station="all")
crps_dict_valid = fc.calc_crps(innov_dict_valid, time_axis=time_mode, z_lev="all", station="all")

crps_dicts = {"Assimilation Data": crps_dict_assim, "Validation Data": crps_dict_valid}


metric_plot.plot_timeseries_metric(
        metric_dict=crps_dicts,
        metric_name="crps",
        color_exp_dict=color_exp_dict,
        time_axis=time_mode,
        plot_spread=False,
        ymin=None,
        fig_savedir=fig_savedir)



#%%
## Rank Histofram
## ----------------

# rank_dict_assim = fc.calc_rankhistogram_for_ensgen(innov_dict_assim, tmax_begin=6, tmin_end=12, nbins=21)
# rank_dict_valid = fc.calc_rankhistogram_for_ensgen(innov_dict_valid, tmax_begin=6, tmin_end=12, nbins=21)

rank_assim = fc.calc_rankhistogram_for_ensgen(innov_dict_assim, nbins=21)
rank_valid = fc.calc_rankhistogram_for_ensgen(innov_dict_valid, nbins=21)


metric_plot.plot_talagrand_hist(rank_assim, fig_savedir=fig_savedir, log_yscale=False, savename="Talagrand_assim")
metric_plot.plot_talagrand_hist(rank_valid, fig_savedir=fig_savedir, log_yscale=False, savename="Talagrand_valid")

#%%
#### -------- PLOT Chi-Sq. + Norm. Rank Histogram
######################################################

res = innov_diag.compute_innov_diagnostics(
    dict_to_use=innov_dict_assim,
    sigma_obs=0.5,
    base_seed=14,
    compute_ranks=True, 
    rank_use_perturbed_ensemble=True,
    return_debug=False,
    expected_steps=6,
)

fig_chi, ax_chi, fig_hist, axs = innov_plot.plot_innov_diagnostics(
    res,
    z_bins=50,
    fig_savedir=fig_savedir,
    color_exp_dict=color_exp_dict
)

#%%
## -------- PLOT Spectra
## ----------------------------------------

specplot.plot_spectra_dataset(
    ds_spectra=spectra_dict[date]["increment"],
    premultiplied=True,
    pert_type="analysis_update",
    fig_savedir=fig_savedir,
    color_exp_dict=color_exp_dict)


if ensgen_dict["bv"]["ds_rso_pert"] is not None:
    specplot.plot_spectra_dataset(
        ds_spectra=spectra_dict[date]["enspert"],
        premultiplied=True,
        pert_type="ensemble_perturbation",
        fig_savedir=fig_savedir,
        color_exp_dict=color_exp_dict)

#%%
## --- PLOT Horizontal Correlation
## ----------------------------------------

if ensgen_dict["wn"]["ds_rso_pert"] is not None:

    specplot.plot_horizontal_correlation(
        dict_of_methods=ensgen_dict,
        ensemble_pert_key="ds_rso_pert",
        variable="M",
        color_exp_dict=color_exp_dict,
        fig_savedir=fig_savedir)

#%%
## --- GEO-PLOTS
## ------------------------
geoplot.annimate_case(
        case_dict=ensgen_dict,
        assim_lidar=assim_lidars,
        valid_lidar=valid_lidars, 
        zlev=200, 
        ms_per_frame=250,
        fig_savedir=fig_savedir,
)
#%%
## --- SYNOP-PLOTS
## ----------------------------------------
geoplot.plot_synop(tstamp, fig_savedir=fig_savedir)


#%%
import ensemble4da.evaluation.spinup_eval as spinup

# --- Spin-Up Plots
# ------------------

# -- Additive Noise (NMC, RN, WN)
for meth in ["wn","wn2","rn","nmc"]:
    fig_savedir_add = fig_savedir / "ensgen" / meth
    fig_savedir_add.mkdir(parents=True, exist_ok=True)
    spinup.plot_spinup_addative_noise(date, pre_multiplied=True, method=meth, method_dict=expnames, fig_savedir=fig_savedir_add)

# -- Dynamic Noise (BV)
fig_savedir_bv = fig_savedir / "ensgen" / "bv"
fig_savedir_bv.mkdir(parents=True, exist_ok=True)
spinup.plot_spinup_breeding(date, pre_multiplied=True, fig_savedir=fig_savedir_bv)

# -- Era5Ensemble
fig_savedir_era = fig_savedir / "ensgen" / "era"
fig_savedir_era.mkdir(parents=True, exist_ok=True)
spinup.plot_spinup_eraens(date=date, pre_multiplied=True, zlev=300, fig_savedir=fig_savedir_era)



#%%

## --- Obs VS Preds Scatter plot
## ----------------------------------------
fig, axs = plt.subplots(ncols=3, nrows=2, figsize=(14, 8))

for i, (key, dfinnov) in enumerate(innov_dict_valid.items()):
    ax = axs.flatten()[i]
    ax, nr_samples = metric_plot.plot_pred_vs_truth(dfinnov, ax, ensgen_key=key)

    if i%3==0:
        ax.set_ylabel("Predicted Wind [m/s]")
    if i >=3:
        ax.set_xlabel("Observed Wind [m/s]")
    
    ax.set_title(f"{key}  |  n={nr_samples}", y=1.3)
    ax.grid(True, alpha=0.25)
fig.tight_layout()

fig.savefig(f"{fig_savedir}/obs_pred_scatter_valid.png", dpi=100)



#%%
fig, axs = plt.subplots(ncols=3, nrows=2, figsize=(14, 8))

for i, (key, dfinnov) in enumerate(innov_dict_assim.items()):
    ax = axs.flatten()[i]
    ax, nr_samples = metric_plot.plot_pred_vs_truth(dfinnov, ax, ensgen_key=key)

    if i%3==0:
        ax.set_ylabel("Predicted Wind [m/s]")
    if i >=3:
        ax.set_xlabel("Observed Wind [m/s]")
    
    ax.set_title(f"{key}  |  n={nr_samples}", y=1.3)
    ax.grid(True, alpha=0.25)
fig.tight_layout()

fig.savefig(f"{fig_savedir}/obs_pred_scatter_assim.png", dpi=100)






#%%

fig, axs = plt.subplots(ncols=3, nrows=2, figsize=(12, 6))
for i, (key, ss_dict) in enumerate(rmse_dict_valid.items()):
    
    ax = axs.flatten()[i]
    if key == "ctrl":
        ax.remove()
        continue

    x,y = ss_dict["spread"], ss_dict["metric"]
    ax.scatter(x,y)
    
    ymin = min(min(x), min(y))
    ymax = max(max(x), max(y))
    ax.set_ylim(max(0, ymin-0.2),ymax+0.1)
    ax.set_xlim(max(0, ymin-0.2),ymax+0.1)
    
    ss_ratio = np.mean(x/y)
    ax.set_title(f"{key} | spread-skill ratio = {ss_ratio:.3f} ")



#%%
# ## ------------------------
# #### Wieringerwer stuff
# ## ------------------------
# import pyproj
# proj2m = pyproj.Proj('EPSG:32631')   # model CRS 32631 ---> Read from graspOutSimdata.000.nc for a simulation with same map extend
    
# lat, lon = 52.81704827953468, 5.0856217468984255
# xcoord, ycoord = proj2m(lon,lat)
# print(xcoord, "    ", ycoord)


# # datasets = ['ds_da', 'ds_ctrl', 'ds_rsi', 'ds_rso', 'ds_rsi_ctrl', 'ds_rso_ctrl']
# datasets = ['ds_da', 'ds_ctrl']

# data_wf = {}
# for ensgen,datadict in datadict_exp.items():
#     data_wf[ensgen] = {}
#     for key in datasets:
#         ds = datadict[key]
#         data_wf[ensgen][key] = ds.interp(xf=xcoord, yf=ycoord, method='linear')


# wf_path = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/wieringerwerf")
# fname11 = f"{wf_path}/20250608_110000_mast.dat"
# fname12 = f"{wf_path}/20250608_120000_mast.dat"
# fname13 = f"{wf_path}/20250608_130000_mast.dat"

# def load_wieringerwerf_dat(fname):

#     df = pd.read_csv(
#         fname,
#         header=1,              # line 2 = column names (0-based index 1)
#         skiprows=[2, 3],       # skip units/qualifier rows
#         parse_dates=["TIMESTAMP"],
#         index_col="TIMESTAMP"
#     )
#     cols = df.columns
#     ws_cols = [col for col in cols if col.startswith("WS")]

#     ws={}
#     for col in ws_cols:
#         da = df[col].to_xarray()
#         da = da.rename({"TIMESTAMP": "time"})
#         # Resample to 10-minute intervals using the end of the window as the label
#         da = da.resample(time="3min", label="right", closed="right").mean()
#         ws[col] = da
#     return xr.Dataset(ws)
# wf11 = load_wieringerwerf_dat(fname11)
# wf12 = load_wieringerwerf_dat(fname12)
# wf13 = load_wieringerwerf_dat(fname13)

# ds_wf = xr.concat([wf11,wf12,wf13], dim="time")

# z_meters = 8
# def get_sd_wrf(ensgen, z_meters, data="ds_da"):
#     da = data_wf[ensgen][data]["M_avg"].isel(time=slice(11,None))
#     da_avg = data_wf[ensgen][data]["M_avg"].isel(time=slice(11,None))
#     da_std = data_wf[ensgen][data]["M_std"].isel(time=slice(11,None))
#     da_avg = da_avg.interp(zf=z_meters, kwargs={"fill_value": "extrapolate"})
#     da_std = da_std.interp(zf=z_meters, kwargs={"fill_value": "extrapolate"})
#     return da_avg,da_std


# tmin = ds_wf.time[0]
# tmax = data_wf["rn"]["ds_ctrl"].time[-1]


# ymin=3.5
# ymax=12.3


# titles=["White-Noise", "Red-Noise", "NMC", "ERA-Ensemble", "Breeding-Vector"]

# fig,axes=plt.subplots(ncols=3,nrows=2, figsize=(15,8))
# ax=axes.ravel()

# ds_wf["WS_ms_D15463_Avg"].sel(time=slice(None,tmax)).plot(c="tab:green",ax=ax[0])
# da_ctrl = data_wf["rn"]["ds_ctrl"].isel(time=slice(11,None))["M"]
# da_ctrl = da_ctrl.interp(zf=z_meters, kwargs={"fill_value": "extrapolate"})
# da_ctrl.plot(c="k", ax=ax[0])
# ax[0].set_ylim(ymin, ymax)
# ax[0].set_title("control")

# ax[0].grid(alpha=.3)

# for i,ensgen in enumerate(ensgen_dict.keys()):
#     i+=1
#     ds_wf["WS_ms_D15463_Avg"].sel(time=slice(None,tmax)).plot(c="tab:green",ax=ax[i])
#     da_avg,da_std = get_sd_wrf(ensgen, z_meters)
#     da_avg.plot(color=color_exp_dict[ensgen],ax=ax[i])
#     ax[i].fill_between(da_avg.time, y1=da_avg-da_std, y2=da_avg+da_std, color=color_exp_dict[ensgen], alpha=.3)
#     ax[i].set_ylabel(None)
#     ax[i].set_title(titles[i-1])
#     ax[i].set_ylim(ymin, ymax)
#     ax[i].grid(alpha=.3)

# ax[0].set_ylabel("Wind Speed [m/s]")
# ax[3].set_ylabel("Wind Speed [m/s]")
# fig.tight_layout()

# # ------------------------------------------------------------
# # Helper functions
# # ------------------------------------------------------------
# def compute_rmse(model: xr.DataArray, obs: xr.DataArray, dim="time") -> float:
#     """
#     Compute RMSE after aligning model and observation on common time stamps.
#     """
#     model_aligned, obs_aligned = xr.align(model, obs, join="inner")

#     rmse = np.sqrt(((model_aligned - obs_aligned) ** 2).mean(dim=dim, skipna=True))

#     return float(rmse.values)


# def add_rmse_box(ax, rmse, unit="m/s"):
#     """
#     Add RMSE annotation box to an axis.
#     """
#     ax.text(
#         0.04,
#         0.93,
#         f"RMSE = {rmse:.2f} {unit}",
#         transform=ax.transAxes,
#         ha="left",
#         va="top",
#         fontsize=10,
#         bbox=dict(
#             boxstyle="round,pad=0.35",
#             facecolor="white",
#             edgecolor="0.65",
#             alpha=0.9,
#         ),
#     )


# def format_axis(ax, title, ymin, ymax):
#     """
#     Apply consistent plot formatting.
#     """
#     ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
#     ax.set_ylim(ymin, ymax)
#     ax.grid(True, alpha=0.25, linewidth=0.8)
#     ax.spines["top"].set_visible(False)
#     ax.spines["right"].set_visible(False)
#     ax.tick_params(axis="both", labelsize=10)
#     ax.set_xlabel(None)


# # ------------------------------------------------------------
# # Settings
# # ------------------------------------------------------------
# tmin = ds_wf.time[0]
# tmax = data_wf["rn"]["ds_ctrl"].time[-1]

# ymin = 3.5
# ymax = 12.3

# titles = ["White-Noise", "Red-Noise", "NMC", "ERA-Ensemble", "Breeding-Vector"]

# obs = ds_wf["WS_ms_D15463_Avg"].sel(time=slice(None, tmax))


# # ------------------------------------------------------------
# # Figure
# # ------------------------------------------------------------
# fig, axes = plt.subplots(
#     ncols=3,
#     nrows=2,
#     figsize=(16, 8.5),
#     sharex=True,
#     sharey=True,
# )

# ax = axes.ravel()


# # ------------------------------------------------------------
# # Panel 0: Control
# # ------------------------------------------------------------
# da_ctrl = data_wf["rn"]["ds_ctrl"].isel(time=slice(11, None))["M"]
# da_ctrl = da_ctrl.interp(zf=z_meters, kwargs={"fill_value": "extrapolate"})

# rmse_ctrl = compute_rmse(da_ctrl, obs)

# obs.plot(
#     ax=ax[0],
#     color="tab:green",
#     linewidth=2.0,
#     label="Obs",
# )

# da_ctrl.plot(
#     ax=ax[0],
#     color="black",
#     linewidth=2.0,
#     label="Control",
# )

# add_rmse_box(ax[0], rmse_ctrl)
# format_axis(ax[0], "Control", ymin, ymax)


# # ------------------------------------------------------------
# # Ensemble generation panels
# # ------------------------------------------------------------
# for i, ensgen in enumerate(ensgen_dict.keys(), start=1):

#     da_avg, da_std = get_sd_wrf(ensgen, z_meters)

#     rmse = compute_rmse(da_avg, obs)

#     obs.plot(
#         ax=ax[i],
#         color="tab:green",
#         linewidth=2.0,
#         label="Observation",
#     )

#     da_avg.plot(
#         ax=ax[i],
#         color=color_exp_dict[ensgen],
#         linewidth=2.2,
#         label="Ensemble mean",
#     )

#     ax[i].fill_between(
#         da_avg.time.values,
#         (da_avg - da_std).values,
#         (da_avg + da_std).values,
#         color=color_exp_dict[ensgen],
#         alpha=0.22,
#         linewidth=0,
#         label="±1 std",
#     )

#     add_rmse_box(ax[i], rmse)
#     format_axis(ax[i], titles[i - 1], ymin, ymax)


# # ------------------------------------------------------------
# # Labels and legend
# # ------------------------------------------------------------
# ax[0].set_ylabel("Wind Speed [m/s]", fontsize=12)
# ax[3].set_ylabel("Wind Speed [m/s]", fontsize=12)

# for j in [1, 2, 4, 5]:
#     ax[j].set_ylabel(None)

# for j in [3, 4, 5]:
#     ax[j].set_xlabel("Time", fontsize=12)

# # # One shared legend
# # handles, labels = ax[1].get_legend_handles_labels()
# # fig.legend(
# #     handles,
# #     labels,
# #     loc="upper center",
# #     ncol=3,
# #     frameon=False,
# #     bbox_to_anchor=(0.5, 1.02),
# #     fontsize=11,
# # )

# # fig.suptitle(
# #     f"Wind-speed comparison at z = {z_meters} m",
# #     fontsize=16,
# #     fontweight="bold",
# #     y=1.06,
# # )

# fig.tight_layout()
# plt.show()




# %%


# --- VibeCoded by chatgpt

import json
from plotly.offline import get_plotlyjs


def save_interactive_profiles_dashboard_reactive(
    datadict_assim,
    datadict_valid,
    assim_stations,
    valid_stations,
    ds_lidar_assim=None,
    ds_lidar_valid=None,
    method_list=("wn", "rn", "nmc", "era", "bv"),
    time_indices=range(6),
    varname="M",
    zmax=350,
    outfile="profiles_dashboard.html",
    nrows=3,
    ncols=4,
    width=1700,
    height=1200,
):
    """
    Save a standalone HTML dashboard with persistent controls:
      - method dropdown
      - plot mode dropdown ("members" / "spread")
      - time-index slider

    This version is smoother than the hidden-traces approach because the
    browser rebuilds only the currently visible traces with Plotly.react().
    """

    station_info = (
        [{"station": s, "kind": "assim"} for s in assim_stations] +
        [{"station": s, "kind": "valid"} for s in valid_stations]
    )

    max_panels = nrows * ncols
    if len(station_info) > max_panels:
        raise ValueError(
            f"Too many stations ({len(station_info)}) for grid {nrows}x{ncols}={max_panels}"
        )

    method_list = list(method_list)
    time_indices = list(time_indices)

    def fmt_time(t):
        try:
            return np.datetime_as_string(np.datetime64(t), unit="m")
        except Exception:
            return str(t)

    def get_sources(kind):
        if kind == "assim":
            return datadict_assim, ds_lidar_assim
        return datadict_valid, ds_lidar_valid if ds_lidar_valid is not None else ds_lidar_assim

    def get_profile_pair(method, station, kind, time_index):
        source_dict, _ = get_sources(kind)

        ds_bg = source_dict[method]["ds_po_rso_ens"]
        ds_an = source_dict[method]["ds_po_rsi_ens"]

        da_bg = (
            ds_bg.isel(time=time_index)
            .sel(station=station, zf=slice(None, zmax))[varname]
        )
        da_an = (
            ds_an.isel(time=time_index)
            .sel(station=station, zf=slice(None, zmax))[varname]
        )
        return da_bg, da_an

    def get_obs_profile(station, kind, valid_time):
        _, ds_lidar = get_sources(kind)
        if ds_lidar is None:
            return None
        try:
            return ds_lidar.sel(station=station, time=valid_time)[varname].sel(zf=slice(None, zmax))
        except Exception:
            return None

    def to_list(a):
        return np.asarray(a).tolist()

    # -------------------------------------------------
    # Prepack all required data into one serializable dict
    # -------------------------------------------------
    packed = {
        "methods": method_list,
        "time_indices": time_indices,
        "varname": varname,
        "zmax": zmax,
        "nrows": nrows,
        "ncols": ncols,
        "stations": [],
        "data": {},
        "xrange": None,
    }

    xmin = np.inf
    xmax = -np.inf

    for idx, info in enumerate(station_info):
        row = idx // ncols + 1
        col = idx % ncols + 1
        packed["stations"].append(
            {
                "station": info["station"],
                "kind": info["kind"],
                "row": row,
                "col": col,
                "panel_index": idx,
            }
        )

    for method in method_list:
        packed["data"][method] = {}
        for t_idx in time_indices:
            packed["data"][method][str(t_idx)] = {}

            for info in station_info:
                stn = info["station"]
                kind = info["kind"]
                key = f"{kind}::{stn}"

                try:
                    da_bg, da_an = get_profile_pair(method, stn, kind, t_idx)
                except Exception:
                    packed["data"][method][str(t_idx)][key] = {"available": False}
                    continue

                z = to_list(da_bg["zf"].values)
                valid_time = da_bg["time"].values
                time_str = fmt_time(valid_time)

                bg_mean = da_bg.mean(dim="member")
                an_mean = da_an.mean(dim="member")
                bg_std = da_bg.std(dim="member")
                an_std = da_an.std(dim="member")

                bg_members = []
                for memb in da_bg["member"].values:
                    arr = np.asarray(da_bg.sel(member=memb).values, dtype=float)
                    bg_members.append(
                        {
                            "member": str(memb),
                            "x": arr.tolist(),
                        }
                    )

                an_members = []
                for memb in da_an["member"].values:
                    arr = np.asarray(da_an.sel(member=memb).values, dtype=float)
                    an_members.append(
                        {
                            "member": str(memb),
                            "x": arr.tolist(),
                        }
                    )

                obs = get_obs_profile(stn, kind, valid_time)
                if obs is not None:
                    obs_dict = {
                        "x": to_list(obs.values),
                        "y": to_list(obs["zf"].values),
                    }
                else:
                    obs_dict = None

                entry = {
                    "available": True,
                    "time_str": time_str,
                    "z": z,
                    "bg_members": bg_members,
                    "an_members": an_members,
                    "bg_mean": to_list(bg_mean.values),
                    "an_mean": to_list(an_mean.values),
                    "bg_std": to_list(bg_std.values),
                    "an_std": to_list(an_std.values),
                    "obs": obs_dict,
                }
                packed["data"][method][str(t_idx)][key] = entry

                arrays_for_range = [
                    np.asarray(bg_mean.values, dtype=float),
                    np.asarray(an_mean.values, dtype=float),
                    np.asarray((bg_mean - bg_std).values, dtype=float),
                    np.asarray((bg_mean + bg_std).values, dtype=float),
                    np.asarray((an_mean - an_std).values, dtype=float),
                    np.asarray((an_mean + an_std).values, dtype=float),
                ]
                for memb in bg_members:
                    arrays_for_range.append(np.asarray(memb["x"], dtype=float))
                for memb in an_members:
                    arrays_for_range.append(np.asarray(memb["x"], dtype=float))
                if obs is not None:
                    arrays_for_range.append(np.asarray(obs.values, dtype=float))

                for arr in arrays_for_range:
                    good = np.isfinite(arr)
                    if np.any(good):
                        xmin = min(xmin, np.nanmin(arr[good]))
                        xmax = max(xmax, np.nanmax(arr[good]))

    if np.isfinite(xmin) and np.isfinite(xmax):
        pad = 0.08 * (xmax - xmin) if xmax > xmin else 1.0
        packed["xrange"] = [float(xmin - pad), float(xmax + pad)]

    # -------------------------------------------------
    # Build HTML
    # -------------------------------------------------
    plotly_bundle = f"<script>{get_plotlyjs()}</script>"
    
    
    data_json = json.dumps(packed)

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Profiles dashboard</title>
{plotly_bundle}
<style>
    body {{
        font-family: Arial, sans-serif;
        margin: 0;
        padding: 0;
        background: #ffffff;
    }}
    .topbar {{
        padding: 14px 18px 8px 18px;
        border-bottom: 1px solid #dddddd;
        position: sticky;
        top: 0;
        background: white;
        z-index: 1000;
    }}
    .controls {{
        display: flex;
        flex-wrap: wrap;
        gap: 18px;
        align-items: center;
        margin-bottom: 8px;
    }}
    .control-block {{
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    label {{
        font-weight: 600;
    }}
    select, input[type="range"] {{
        font-size: 14px;
    }}
    #timeSlider {{
        width: 280px;
    }}
    .subtitle {{
        color: #444;
        font-size: 14px;
        margin-top: 4px;
    }}
    #plot {{
        width: 100%;
        height: 1100px;
    }}
</style>
</head>
<body>
    <div class="topbar">
        <div class="controls">
            <div class="control-block">
                <label for="methodSelect">Method</label>
                <select id="methodSelect"></select>
            </div>

            <div class="control-block">
                <label for="modeSelect">Plot mode</label>
                <select id="modeSelect">
                    <option value="spread">spread</option>
                    <option value="members">members</option>
                </select>
            </div>

            <div class="control-block">
                <label for="timeSlider">Time index</label>
                <input id="timeSlider" type="range" min="0" max="0" step="1" value="0">
                <span id="timeValue"></span>
            </div>
        </div>
        <div class="subtitle" id="subtitle"></div>
    </div>

    <div id="plot" style="width:100%; height:1100px;"></div>

<script>
const DASH = {data_json};

const methodSelect = document.getElementById("methodSelect");
const modeSelect = document.getElementById("modeSelect");
const timeSlider = document.getElementById("timeSlider");
const timeValue = document.getElementById("timeValue");
const subtitle = document.getElementById("subtitle");
const plotDiv = document.getElementById("plot");

for (const m of DASH.methods) {{
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    methodSelect.appendChild(opt);
}}

timeSlider.min = 0;
timeSlider.max = DASH.time_indices.length - 1;
timeSlider.step = 1;
timeSlider.value = 0;
timeValue.textContent = DASH.time_indices[0];

const COLORS = {{
    bg_member: "rgba(40,40,40,0.22)",
    an_member: "rgba(31,119,180,0.35)",
    bg_mean: "rgba(20,20,20,0.95)",
    an_mean: "rgba(31,119,180,1.0)",
    bg_fill: "rgba(40,40,40,0.16)",
    an_fill: "rgba(31,119,180,0.18)",
    obs: "rgba(44,160,44,1.0)"
}};

function axisName(prefix, idx) {{
    return idx === 1 ? prefix : prefix + idx;
}}

function buildLayout(method, mode, timeIndex) {{
    const annotations = [];
    const layout = {{
        width: {width},
        height: {height},
        template: "plotly_white",
        showlegend: true,
        hovermode: "closest",
        margin: {{l: 60, r: 30, t: 110, b: 60}},
        title: {{
            text: `Vertical profiles | method=${{method}} | mode=${{mode}} | time_index=${{timeIndex}}`,
            x: 0.5
        }},
        legend: {{
            orientation: "h",
            x: 0.5,
            xanchor: "center",
            y: 1.04,
            yanchor: "bottom"
        }}
    }};

    const nPanels = DASH.nrows * DASH.ncols;

    for (let i = 0; i < nPanels; i++) {{
        const row = Math.floor(i / DASH.ncols) + 1;
        const col = (i % DASH.ncols) + 1;
        const xax = axisName("xaxis", i + 1);
        const yax = axisName("yaxis", i + 1);

        layout[xax] = {{
            domain: [
                (col - 1) / DASH.ncols + 0.02 / DASH.ncols,
                col / DASH.ncols - 0.02 / DASH.ncols
            ],
            anchor: axisName("y", i + 1),
            showgrid: true,
            zeroline: false,
            title: row === DASH.nrows ? DASH.varname : ""
        }};

        if (DASH.xrange !== null) {{
            layout[xax].range = DASH.xrange;
        }}

        layout[yax] = {{
            domain: [
                1 - row / DASH.nrows + 0.05 / DASH.nrows,
                1 - (row - 1) / DASH.nrows - 0.07 / DASH.nrows
            ],
            anchor: axisName("x", i + 1),
            showgrid: true,
            zeroline: false,
            range: [0, DASH.zmax],
            title: col === 1 ? "zf" : ""
        }};
    }}

    let panelIndex = 0;
    for (const st of DASH.stations) {{
        const key = `${{st.kind}}::${{st.station}}`;
        const entry = DASH.data[method][String(timeIndex)][key];

        let panelTitle = `${{st.station}} [${{st.kind}}]<br>unavailable`;
        if (entry && entry.available) {{
            panelTitle = `${{st.station}} [${{st.kind}}]<br>${{entry.time_str}}`;
        }}

        const row = Math.floor(panelIndex / DASH.ncols);
        const col = panelIndex % DASH.ncols;

        annotations.push({{
            text: panelTitle,
            xref: "paper",
            yref: "paper",
            x: (col + 0.5) / DASH.ncols,
            y: 1 - row / DASH.nrows + 0.02,
            showarrow: false,
            xanchor: "center",
            yanchor: "bottom",
            align: "center",
            font: {{size: 12}}
        }});

        panelIndex += 1;
    }}

    layout.annotations = annotations;
    return layout;
}}

function buildTraces(method, mode, timeIndex) {{
    const traces = [];

    DASH.stations.forEach((st, idx) => {{
        const key = `${{st.kind}}::${{st.station}}`;
        const entry = DASH.data[method][String(timeIndex)][key];
        if (!entry || !entry.available) return;

        const xa = axisName("x", idx + 1);
        const ya = axisName("y", idx + 1);
        const showlegend = idx === 0;

        if (mode === "members") {{
            entry.bg_members.forEach((m, j) => {{
                traces.push({{
                    type: "scatter",
                    mode: "lines",
                    x: m.x,
                    y: entry.z,
                    xaxis: xa,
                    yaxis: ya,
                    line: {{color: COLORS.bg_member, width: 1}},
                    name: "BG members",
                    legendgroup: "bg_members",
                    showlegend: showlegend && j === 0,
                    hovertemplate:
                        `station=${{st.station}}<br>kind=${{st.kind}}<br>method=${{method}}` +
                        `<br>time_index=${{timeIndex}}<br>BG member=${{m.member}}` +
                        `<br>x=%{{x}}<br>zf=%{{y}}<extra></extra>`
                }});
            }});

            entry.an_members.forEach((m, j) => {{
                traces.push({{
                    type: "scatter",
                    mode: "lines",
                    x: m.x,
                    y: entry.z,
                    xaxis: xa,
                    yaxis: ya,
                    line: {{color: COLORS.an_member, width: 1}},
                    name: "AN members",
                    legendgroup: "an_members",
                    showlegend: showlegend && j === 0,
                    hovertemplate:
                        `station=${{st.station}}<br>kind=${{st.kind}}<br>method=${{method}}` +
                        `<br>time_index=${{timeIndex}}<br>AN member=${{m.member}}` +
                        `<br>x=%{{x}}<br>zf=%{{y}}<extra></extra>`
                }});
            }});
        }} else {{
            const bgLow = entry.bg_mean.map((v, i) => v - entry.bg_std[i]);
            const bgHigh = entry.bg_mean.map((v, i) => v + entry.bg_std[i]);
            const anLow = entry.an_mean.map((v, i) => v - entry.an_std[i]);
            const anHigh = entry.an_mean.map((v, i) => v + entry.an_std[i]);

            traces.push({{
                type: "scatter",
                mode: "lines",
                x: bgLow,
                y: entry.z,
                xaxis: xa,
                yaxis: ya,
                line: {{color: "rgba(0,0,0,0)", width: 0}},
                hoverinfo: "skip",
                showlegend: false,
                legendgroup: "bg_spread",
                name: "BG ±1 std"
            }});

            traces.push({{
                type: "scatter",
                mode: "lines",
                x: bgHigh,
                y: entry.z,
                xaxis: xa,
                yaxis: ya,
                line: {{color: "rgba(0,0,0,0)", width: 0}},
                fill: "tonextx",
                fillcolor: COLORS.bg_fill,
                name: "BG ±1 std",
                legendgroup: "bg_spread",
                showlegend: showlegend,
                hovertemplate:
                    `station=${{st.station}}<br>kind=${{st.kind}}<br>method=${{method}}` +
                    `<br>time_index=${{timeIndex}}<br>BG ±1 std` +
                    `<br>x=%{{x}}<br>zf=%{{y}}<extra></extra>`
            }});

            traces.push({{
                type: "scatter",
                mode: "lines",
                x: anLow,
                y: entry.z,
                xaxis: xa,
                yaxis: ya,
                line: {{color: "rgba(0,0,0,0)", width: 0}},
                hoverinfo: "skip",
                showlegend: false,
                legendgroup: "an_spread",
                name: "AN ±1 std"
            }});

            traces.push({{
                type: "scatter",
                mode: "lines",
                x: anHigh,
                y: entry.z,
                xaxis: xa,
                yaxis: ya,
                line: {{color: "rgba(0,0,0,0)", width: 0}},
                fill: "tonextx",
                fillcolor: COLORS.an_fill,
                name: "AN ±1 std",
                legendgroup: "an_spread",
                showlegend: showlegend,
                hovertemplate:
                    `station=${{st.station}}<br>kind=${{st.kind}}<br>method=${{method}}` +
                    `<br>time_index=${{timeIndex}}<br>AN ±1 std` +
                    `<br>x=%{{x}}<br>zf=%{{y}}<extra></extra>`
            }});
        }}

        traces.push({{
            type: "scatter",
            mode: "lines+markers",
            x: entry.bg_mean,
            y: entry.z,
            xaxis: xa,
            yaxis: ya,
            line: {{color: COLORS.bg_mean, width: 2.4}},
            marker: {{size: 4}},
            name: "BG mean",
            legendgroup: "bg_mean",
            showlegend: showlegend,
            hovertemplate:
                `station=${{st.station}}<br>kind=${{st.kind}}<br>method=${{method}}` +
                `<br>time_index=${{timeIndex}}<br>BG mean` +
                `<br>x=%{{x}}<br>zf=%{{y}}<extra></extra>`
        }});

        traces.push({{
            type: "scatter",
            mode: "lines+markers",
            x: entry.an_mean,
            y: entry.z,
            xaxis: xa,
            yaxis: ya,
            line: {{color: COLORS.an_mean, width: 2.8}},
            marker: {{size: 4}},
            name: "AN mean",
            legendgroup: "an_mean",
            showlegend: showlegend,
            hovertemplate:
                `station=${{st.station}}<br>kind=${{st.kind}}<br>method=${{method}}` +
                `<br>time_index=${{timeIndex}}<br>AN mean` +
                `<br>x=%{{x}}<br>zf=%{{y}}<extra></extra>`
        }});

        if (entry.obs !== null) {{
            traces.push({{
                type: "scatter",
                mode: "lines+markers",
                x: entry.obs.x,
                y: entry.obs.y,
                xaxis: xa,
                yaxis: ya,
                line: {{color: COLORS.obs, width: 2.2}},
                marker: {{size: 4, symbol: "square"}},
                name: "Obs",
                legendgroup: "obs",
                showlegend: showlegend,
                hovertemplate:
                    `station=${{st.station}}<br>kind=${{st.kind}}<br>method=${{method}}` +
                    `<br>time_index=${{timeIndex}}<br>Obs` +
                    `<br>x=%{{x}}<br>zf=%{{y}}<extra></extra>`
            }});
        }}
    }});

    return traces;
}}

function renderFigure() {{
    const method = methodSelect.value;
    const mode = modeSelect.value;
    const timeIndex = DASH.time_indices[Number(timeSlider.value)];

    timeValue.textContent = timeIndex;
    subtitle.textContent =
        `Current selection: method=${{method}}, plot_mode=${{mode}}, time_index=${{timeIndex}}`;

    const traces = buildTraces(method, mode, timeIndex);
    const layout = buildLayout(method, mode, timeIndex);

    Plotly.react(plotDiv, traces, layout, {{
        responsive: true,
        displaylogo: false,
        scrollZoom: true
    }});
}}

methodSelect.value = DASH.methods[0];
modeSelect.value = "spread";

methodSelect.addEventListener("change", renderFigure);
modeSelect.addEventListener("change", renderFigure);
timeSlider.addEventListener("input", renderFigure);

renderFigure();
</script>
</body>
</html>
"""

    outfile = Path(outfile)
    outfile.write_text(html, encoding="utf-8")
    return outfile

outfile = save_interactive_profiles_dashboard_reactive(
    datadict_assim=datadict_assim,
    datadict_valid=datadict_valid,
    assim_stations=['K13A', 'HKN', 'BSB', 'EPL', 'LEG', 'CBW'],
    valid_stations=['HKWA', 'HKZA', 'HKZB', 'BSA'],
    ds_lidar_assim=ds_lidar_assim,
    ds_lidar_valid=ds_lidar_valid,
    method_list=["wn", "rn", "nmc", "era", "bv"],
    time_indices=range(6),
    varname="M",
    zmax=350,
    outfile=f"{fig_savedir}/profiles_dashboard.html",
)
print(outfile)











# %%
