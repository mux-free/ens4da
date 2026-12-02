#%%
%load_ext autoreload
%autoreload 2

#%%
import numpy as np
import xarray as xr
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
# Plottig
import matplotlib.pyplot as plt

# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- Own modules
from ensemble4da.observations.obs_operator import ObservationOperator

#%%
# ---- DATA LOADING FUNCTIONS
# **********************************************************************

def load_exp_data(expname, adjust_coords_for_rs=False):
    
    def load_ds(path, xslice=slice(60,196), yslice=slice(72,208), zslice=slice(0,25)):
        ds = xr.open_dataset(path)
        ds = ds.isel(xf=xslice, yf=yslice, zf=zslice)
        return ds
    
    dsda        = load_ds(f"{base_dir}/{expname}/data_assim/run/graspOutSimdata.ensemble.nc")
    dsctrl      = load_ds(f"{base_dir}/{expname}/data_assim/run/graspOutSimdata.control.nc")

    xvals, yvals = dsda["xf"].values, dsda["yf"].values

    ds_rsi      = load_ds(f"{base_dir}/{expname}/data_assim/run/graspRestartIn.ensemble.nc")
    ds_rso      = load_ds(f"{base_dir}/{expname}/data_assim/run/graspRestartOut.ensemble.nc")
    ds_rsi_ctrl = load_ds(f"{base_dir}/{expname}/data_assim/run/graspRestartIn.control.nc")
    ds_rso_ctrl = load_ds(f"{base_dir}/{expname}/data_assim/run/graspRestartOut.control.nc")
    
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



#%%
# --- TIMESTAMP
### ****************************************************************

DATETIME = "20250915_17" 


tstamp = datetime.strptime(DATETIME, "%Y%m%d_%H")
# tstamp = tstamp + timedelta(minutes=30) 
### ****************************************************************



#%%
########          LOAD SIMULATION DATA           ############
#############################################################
time_folder = tstamp.strftime('%Y%m%d_%H')
base_dir =f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/{time_folder}"

fig_savedir = Path(f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/experiments/{time_folder}")
fig_savedir.mkdir(parents=True, exist_ok=True)


## ***** 2025-06-08 11:00 ********
t0 = tstamp.strftime("%Y%m%d%H%M")
fname = f"graspInRestart_{t0}.000.nc"


EXP_NAME_WN  = "wn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
EXP_NAME_RN  = "rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
EXP_NAME_NMC = "nmc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
EXP_NAME_ERA = "era_ne20pm_Nx256dx2000"
EXP_NAME_BV  = "bgm_ncyc4_dtcyc3600s_Loc10FIX_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"  


expnames: dict = dict(
    wn=EXP_NAME_WN,
    rn=EXP_NAME_RN,
    nmc=EXP_NAME_NMC,
    era=EXP_NAME_ERA,
    bv=EXP_NAME_BV
    )

# ********************************************************************
# --- LOAD DATA
exp_dict = load_experiments(expnames, adjust_coords_for_rs=True)

# --- Set universal constants (e.g. xf/yf offsets)
ename = list(expnames)[0]
xf_val, yf_val = exp_dict[ename]["ds_da"]["xf"].values, exp_dict[ename]["ds_da"]["yf"].values

#%%
# ---------------------------   
# Load Observations
# ---------------------------   
random_expname = next(iter(expnames.values()))
obs_path = f"{base_dir}/{random_expname}/obs_data"
ds_assim = xr.open_dataset(f"{obs_path}/assimilated/ds_obs_assim.nc")
ds_valid = xr.open_dataset(f"{obs_path}/validation/ds_os_valid.nc")

lidar_dict_assim = dict()
lidar_dict_valid = dict()
for stn in ds_assim.station.values:
    lidar_dict_assim[str(stn)] = ds_assim.sel(station=stn)
for stn in ds_valid.station.values:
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
# variables = ["u_avg","v_avg","M_avg","u_std","v_std","M_std"]
variables = ["u_avg","v_avg","u_std","v_std"]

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
variables = ["u","v"]
ds = value["ds_ctrl"] # type: ignore
ds_oo_assim = apply_obsop(ds, lidar_dict_assim, variables)
ds_oo_valid = apply_obsop(ds, lidar_dict_valid, variables)
assim_oo["ctrl"] = ds_oo_assim
valid_oo["ctrl"] = ds_oo_valid


# ==============================================================================================================================================
# ==============================================================================================================================================







#%%


def estimate_entropy_1d(values, n_bins=20):
    """
    Estimate discrete entropy H(Z) from 1D samples using a histogram.
    values: 1D np.array
    """
    # Drop NaNs
    values = values[np.isfinite(values)]
    hist, bin_edges = np.histogram(values, bins=n_bins, density=False)
    total = hist.sum()
    p = hist.astype(float) / total

    # Remove empty bins to avoid log(0)
    p = p[p > 0]

    H = -np.sum(p * np.log(p))  # natural log
    return H

def estimate_mutual_information_1d(x, z, n_bins=30):
    """
    Estimate mutual information I(Z;X) between two 1D arrays using 2D histogram.
    x, z: 1D np.array, same length
    """
    mask = np.isfinite(x) & np.isfinite(z)
    x = x[mask]
    z = z[mask]

    # Joint histogram
    joint_hist, x_edges, z_edges = np.histogram2d(x, z, bins=n_bins, density=False)
    total = joint_hist.sum()
    p_xz = joint_hist / total

    # Marginals
    p_x = p_xz.sum(axis=1, keepdims=True)  # sum over z
    p_z = p_xz.sum(axis=0, keepdims=True)  # sum over x

    # Avoid division by zero / log(0)
    nonzero = p_xz > 0

    # Better: broadcast with full arrays, then mask:
    p_x_full = p_x + 1e-16  # small offset to avoid log(0)
    p_z_full = p_z + 1e-16
    # broadcast to joint shape
    p_x_b = np.broadcast_to(p_x_full, p_xz.shape)
    p_z_b = np.broadcast_to(p_z_full, p_xz.shape)

    ratio = p_xz / (p_x_b * p_z_b)
    # Only use cells where p_xz > 0
    mi = np.sum(p_xz[nonzero] * np.log(ratio[nonzero]))

    return mi  # in nats

def coarsen_time(ds, time:str="10min"):
    return ds.resample(time=time, label="right", closed="right").mean()


#%%



# --- 1) Choose X at Obs heights
X_vals = dict()
for key, ds_model in exp_dict.items():
    X_vals[key] = dict()
    for stn, ds_obs in lidar_dict_valid.items():
        ds = valid_oo[key].sel(station=stn).interp(zf=ds_obs.zf.values)
        X_vals[key][stn] = coarsen_time(ds, time="10min")



#%%
# mod_times = valid_oo[list(valid_oo)[0]].time 
t0,t1 = valid_oo[list(valid_oo)[0]].time.values[0], valid_oo[list(valid_oo)[0]].time.values[-1]

Xu,Zu = dict(), dict()
var="u"
for idx, (enstype,stn_dict) in enumerate(X_vals.items()):
    X,Z = [], []
    for stn in list(stn_dict):
        da_model = X_vals[enstype][stn][var+"_avg"]
        X.extend(da_model.values.ravel())
        
        da_obs = lidar_dict_valid[stn][var].sel(time=slice(t0,t1))
        Z.extend( da_obs.values.ravel())
    Xu[enstype] = np.asarray(X)
    Zu[enstype] = np.asarray(Z)


Xv,Zv = dict(), dict()
var="v"
for idx, (enstype,stn_dict) in enumerate(X_vals.items()):
    X,Z = [], []
    for stn in list(stn_dict):
        da_model = X_vals[enstype][stn][var+"_avg"]
        X.extend(da_model.values.ravel())
        
        da_obs = lidar_dict_valid[stn][var].sel(time=slice(t0,t1))
        Z.extend(da_obs.values.ravel())
    Xv[enstype] = np.asarray(X)
    Zv[enstype] = np.asarray(Z)





#%%
def plot_info_fraction_wide(df):
    """
    df: wide DataFrame with index ['u','v'] and columns ['BV','NMC','RN','WN','ERA']
    """

    ensembles = df.columns
    x = np.arange(len(ensembles))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6, 3))

    # ax.bar(x, df.loc["u"], width, label="u")
    ax.bar(x - width/2, df.loc["u"], width, label="u")
    ax.bar(x + width/2, df.loc["v"], width, label="v")

    ax.set_xticks(x)
    ax.set_xticklabels(ensembles)

    ax.set_xlabel("Ensemble type")
    ax.set_ylabel("I(Z;X) / H(Z)")
    ax.set_title("Prior information fraction")

    ax.set_ylim(0,1)

    ax.legend(loc="lower left")
    plt.tight_layout()

    return fig, ax

#%%

# n_bins = 20



for n_bins in [5,10,20,50,100]:

    # Choose number of bins (tune if needed)
    entropy = dict()
    mutal_info = dict()
    info_fraction = dict()

    for enstype in list(exp_dict):
        
        info_fraction[enstype] = dict()
        # Compute entropy of obs and mutal Information:
        H_Z_u = estimate_entropy_1d(Zu[enstype], n_bins=n_bins)
        H_Z_v = estimate_entropy_1d(Zv[enstype], n_bins=n_bins)
        I_ZX_u = estimate_mutual_information_1d(Xu[enstype], Zu[enstype], n_bins=n_bins)
        I_ZX_v = estimate_mutual_information_1d(Xv[enstype], Zv[enstype], n_bins=n_bins)
        # Compute info fraction
        info_fraction[enstype]["u"] = I_ZX_u / H_Z_u
        info_fraction[enstype]["v"] = I_ZX_v / H_Z_v

        print(f"Info fraction u/v for {enstype}:\t  {info_fraction[enstype]["u"]:.4f}   |   {info_fraction[enstype]["v"]:.4f}")


    df_info = pd.DataFrame(info_fraction)
    fig, ax = plot_info_fraction_wide(df_info)
    ax.set_title(f"Bins: {n_bins}")

#%%





#%%


t0_dt = pd.to_datetime(t0) - timedelta(minutes=2)

cycles = 4            
ens_types = ["BV","NMC","ERA","RN","WN"]

info_fraction_u_cycle = {e: [] for e in ens_types}

for e in ens_types:
    for cyc in range(cycles):
        tcyc = t0_dt + timedelta(minutes=30*(cyc+1))
        # collect samples for this cycle only
        Xc, Zc = [], []
        for stn in X_vals[e]:
            Xm = X_vals[e][stn]["u_avg"].sel(time=tcyc).values
            Zo = lidar_dict_valid[stn]["u"].sel(time=tcyc).values
            Xc.extend(Xm.ravel())
            Zc.extend(Zo.ravel())

        Xc = np.asarray(Xc)
        Zc = np.asarray(Zc)

        # compute info fraction
        H = estimate_entropy_1d(Zc, n_bins=n_bins)
        I = estimate_mutual_information_1d(Xc, Zc, n_bins=n_bins)

        info_fraction_u_cycle[e].append(I / H)

# %%
