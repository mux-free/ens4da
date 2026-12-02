#%%
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import glob

from datetime import datetime, timedelta    

import sys
# sys.path.append('/home/maxf/projects/REFORM/src/data')
# from load_clean_data import CabauwDataLoader
sys.path.append("/home/maxf/projects/REFORM/src/ensemble4da/data")
from obs_loader import ObsLoader
from obs_operator import ObservationOperator

#%%
 # DEPRECATED: see version on loca machine!!!!



# ### --- SOME HELPER FUNCTIONS
# def unstagger_u_v(ds, xfoffset, yfoffset):
#     """
#     Unstagger C-grid to full-levels (xf, yf) by interpolating
#     to the axis with full grid (xh --> xf  /  yh --> yf)
#     """
#     ds_new = ds.copy()
#     # --- 1) interpolate from staggered xh -> xf (u-wind) AND yh -> yf (v-wind)
#     u_destag = ds_new["u"].interp(xh=ds_new["xf"], kwargs={"fill_value":"extrapolate"}).drop_vars("xh")
#     v_destag = ds_new["v"].interp(yh=ds_new["yf"], kwargs={"fill_value":"extrapolate"}).drop_vars("yh")
#     # --- 2) Replace DataArray in Dataset with destaggered arrays    
#     ds_new["u"] = u_destag
#     ds_new["v"] = v_destag
    
#     # --- 2) Add x-/y-offsets if specified
#     if xfoffset:
#         ds_new = ds_new.assign_coords({"xf": ds_new["xf"] + float(xfoffset)})
#     if yfoffset:
#         ds_new = ds_new.assign_coords({"yf": ds_new["yf"] + float(yfoffset)})

#     # Return dataset without any xh or yh coords/dims
#     return ds_new.drop_vars("xh").drop_vars("yh")

# def get_zscale(ts):
#     return (ts - np.mean(ts)) / np.std(ts)

# #----------------------------------------------------------------------------------------------------
# #%%

# # --- LOAD MODEL DATA
# # -------------------
# sddir  = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/bgm_2025041422_ncyc5_dtcyc7200_Loc2_20_ne15_FIXu0_6Thl0_3qt0_75_Nx256dx2000/long_run/2025/04/14/12"
# ds_sda = xr.open_dataset(f"{sddir}/graspOutSimdata.000.nc")
# ds_sda = unstagger_u_v(ds=ds_sda, xfoffset=0, yfoffset=0)
# ds_sda["time"] = ds_sda["time"].dt.round("min")
# ds_sda["M"] = np.hypot(ds_sda["u"], ds_sda["v"])
# #----------------------------------------------------------------------------------------------------
# #%% 
# # ---  Load RAW Observation Data
# # -------------------------------

# DATETIME = "2025041422" 
# tstamp = datetime.strptime(DATETIME, "%Y%m%d%H")
# obs_loader = ObsLoader(timestamp=tstamp, extra_days=1, doppler_lidar_available=True) #
# obs_dict_raw   = obs_loader(load_cabauw_tower=True)

# t0,tt = ds_sda["time"].values[0],  ds_sda["time"].values[-1]

# for key, ds in obs_dict_raw.items():
#     obs_dict_raw[key] = obs_dict_raw[key].sel(time=slice(t0,tt))
#     # obs_dict_raw[key]["time"] = obs_dict_raw[key]["time"]["time"].dt.round("min")

# #%%
# ## --- APPLY OBSERVATION OPERATOR
# # ---------------------------------
# loc_of_interest = ["CBW", "HKZB", "HKZA", "HKWA"]

# obs_dict_raw2 = dict()
# for key,ds in obs_dict_raw.items():
#     if key in loc_of_interest:
#         obs_dict_raw2[key] = ds


# zf_range = ds_sda.sel(zf=slice(None,500))["zf"].values 
# variables = ["u","v","M","qt"]
# obsop = ObservationOperator(lidar_dict=obs_dict_raw, zf_range=zf_range, pred_vars=variables)
# ds_sd_oo = obsop(ds_sda)
# #----------------------------------------------------------------------------------------------------

# #%%


# ## --- Define Data
# # mod_dat = ds_sd_oo["M"].sel(zf=slice(50,200)).mean(dim="zf")
# # obs_dat = obs_dict_raw["M"].sel(zf=slice(50,200)).mean(dim="zf")



# ## --- PREPARE DATA -- TIMING -- SCALING
# model_dict, model_dict_zscale = dict(), dict()
# obs_dict, obs_dict_zscale = dict(), dict()

# # --- CABAUW DATA
# model_dict["CBW"] = ds_sd_oo["M"].sel(station="CBW").sel(zf=200, method="nearest")
# obs_dict["CBW"]   = obs_dict_raw["CBW"]["M"].sel(zf=200, method="nearest")

# model_dict_zscale["CBW"] = (model_dict["CBW"] - model_dict["CBW"].mean()) / model_dict["CBW"].std()
# obs_dict_zscale["CBW"]   = (obs_dict["CBW"] - obs_dict["CBW"].mean()) / obs_dict["CBW"].std()

# # --- LiDAR data
# for idx, stn in enumerate(['BSA', 'BSB', 'HKN', 'HKWA', 'HKZA', 'HKZB']):
                   
#     model_dict[stn] = ds_sd_oo["M"].sel(station=stn).sel(zf=200, method="nearest")
#     obs_dict[stn]   = obs_dict_raw[stn]["M"].sel(zf=200, method="nearest").resample(time="10min", label="right", closed="right").mean()
#     model_dict_zscale[stn] = (model_dict[stn] - model_dict[stn].mean()) / model_dict[stn].std()
#     obs_dict_zscale[stn]   = (obs_dict[stn] - obs_dict[stn].mean()) / obs_dict[stn].std()


# #%%

# # --- PLOT WIND SPEED + DIRECTION MAP 
# # ------------------------------------



# ds_simdat = ds_sda.isel(xf=slice(64,192), yf=slice(64,192))
# fig,ax=plt.subplots(ncols=3,nrows=2, figsize=(12,8), sharey=True, sharex=True)
# axs=ax.flatten()

# times = [
#     "20250414 21:00",
#     "20250414 22:00",
#     "20250415 00:00",
#     "20250415 02:00",
#     "20250415 04:00",
#     "20250415 06:00",
#     ]

# def plot_obs_stations(ax):
#     for stn in ["CBW", "HKZB","HKZA","HKWA","HKN","BSA","BSB"]:
#         if stn=="CBW":
#             ax.scatter(obs_dict_raw[stn]["xf"],  obs_dict_raw[stn]["yf"],  s=35, color="tab:purple")
#         else:
#             ax.scatter(obs_dict_raw[stn]["xf"],  obs_dict_raw[stn]["yf"],  s=35, color="tab:red")

# for i, time in enumerate(times):
#     dsfoo = ds_simdat.sel(time=time, method="nearest").sel(zf=slice(50,300)).mean(dim="zf").squeeze()
#     dsfoo["M"].plot(ax=axs[i], zorder=0, vmax=14.5)
#     dsfoo[["u","v"]].plot.streamplot(x="xf",y="yf",u="u",v="v", ax=axs[i], color="k")
#     plot_obs_stations(ax=axs[i])
#     t=dsfoo.time.values
#     axs[i].set_title(f"Time: {str(t)[:-10]}")

# plt.tight_layout()


# #%%

# # --- PLOT BIAS time-series of every station
# # ---------------------------------------------

# obsdict = obs_dict #obs_dict_zscale
# moddict = model_dict #model_dict_zscale


# fig,ax = plt.subplots(nrows=2,ncols=3, figsize=(12,8), sharex=True, sharey=True)
# axs=ax.flatten()

# for idx, stn in enumerate(['BSA', 'BSB', 'HKN', 'HKWA', 'HKZA', 'HKZB']):
#     # Select Simdata at location points
#     da_sd_cbw   = moddict["CBW"]
#     da_sd_lidar = moddict[stn]

#     # Take vertical average of Cabauw Data
#     da_cbw_avg    = obsdict["CBW"]
#     # Resample LiDAR observation data
#     da_lidar_10min = obsdict[stn]


#     diff_cbw   = da_sd_cbw - da_cbw_avg
#     diff_lidar = da_sd_lidar - da_lidar_10min

#     # Normal plots
#     diff_cbw.sel(time=slice("20250414 22:00","20250415 04:00")).plot(label="CBW", ax=axs[idx], color="tab:orange")
#     diff_lidar.sel(time=slice("20250414 22:00","20250415 04:00")).plot(label=stn, ax=axs[idx], color="tab:blue")
    
#     # Scaled time-series
#     dat_cbw = diff_cbw.sel(time=slice("20250414 22:00","20250415 04:00"))
#     dat_lidar = diff_lidar.sel(time=slice("20250414 22:00","20250415 04:00"))

    
    
#     axs[idx].grid()
#     axs[idx].legend()
#     axs[idx].set_title(stn)


# #%%

# # --- PLOT 
# # ------------------------------------
# DT = 600 # seconds
# t0_idx = 59  # START at 22:00
# dt_idx = 36

# # -------------------------- get cabauw error ----------------------------------------
# # --- 1) Select Simdata time-series at Cabauw
# da_sd_cbw = moddict["CBW"]
# # --- 2) Prpeare Cabauw Observation Data
# da_cbw_avg = obsdict["CBW"]
# # --- 3) Calculate difference
# diff_cbw   = da_sd_cbw - da_cbw_avg


# lidar_list = ['HKWA', 'HKZA', 'HKZB']  #'BSA', 'BSB', 'HKN', 

# nrows = 1 if len(lidar_list) <=4 else 2
# ncols = len(lidar_list) if len(lidar_list) <=4 else int(np.ceil(len(lidar_list)/2))

# fig,ax = plt.subplots(nrows=nrows,ncols=ncols, figsize=(4*ncols,4*nrows), sharex=False, sharey=True)
# axs=ax.flatten()
# # -------------------------- get lidar error ----------------------------------------
# for idx, stn in enumerate(lidar_list):  
#     # ======== CALC BIASES    
#     diff_lidar =  moddict[stn] - obsdict[stn]
#     m_lidar = diff_lidar.isel(time=slice(t0_idx,t0_idx+dt_idx))
    
#     corrs, taus = [], []
#     for tau in range(36):
#         # Shift m_cbw by tau
#         m_cbw = diff_cbw.isel(time=slice(t0_idx + tau , t0_idx+dt_idx + tau ))    
#         # Calculate correlation
#         corr = np.corrcoef(m_lidar.values, m_cbw.values)[0,1]

#         corrs.append(corr)
#         taus.append(tau * DT)

#     corrs,taus = np.asarray(corrs), np.asarray(taus)



#     pos_cbw   = np.asarray([obs_dict_raw["CBW"]["xf"].values, obs_dict_raw["CBW"]["yf"].values])
#     pos_lidar = np.asarray([obs_dict_raw[stn]["xf"].values, obs_dict_raw[stn]["yf"].values])
#     distance = np.linalg.norm(pos_cbw-pos_lidar)

#     M_cbw = ds_sd_oo["M"].sel(station="CBW", time="20250414 22:00").sel(zf=200, method="nearest").values
#     t_prop = distance / M_cbw   # hours to travel


#     # PLOT
#     axs[idx].plot(taus, corrs)
#     axs[idx].set_title(stn)
#     axs[idx].set_xlabel("Lag [seconds]")
#     axs[idx].set_ylabel("Correlation [-]")


# #%%


# # --- PLOT 
# # ------------------------------------
# DT = 600 # seconds
# t0_idx = 59  # START at 22:00
# dt_idx = 36

# # -------------------------- get cabauw error ----------------------------------------
# # --- 1) Select Simdata time-series at Cabauw
# da_sd_cbw = moddict["CBW"]
# # --- 2) Prepare Cabauw Observation Data
# da_cbw_avg = obsdict["CBW"]
# # --- 3) Calculate difference
# diff_cbw = da_sd_cbw - da_cbw_avg

# lidar_list = ['HKWA', 'HKZA', 'HKZB']  #'BSA', 'BSB', 'HKN', 

# nrows = 1 if len(lidar_list) <= 4 else 2
# ncols = len(lidar_list) if len(lidar_list) <= 4 else int(np.ceil(len(lidar_list)/2))

# fig, ax = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4*ncols, 4*nrows), sharex=False, sharey=True)
# axs = ax.flatten() if hasattr(ax, "flatten") else np.array([ax])

# # Precompute CBW position for distance calculation
# pos_cbw = np.asarray([obs_dict_raw["CBW"]["xf"].values, obs_dict_raw["CBW"]["yf"].values])

# for idx, stn in enumerate(lidar_list):
#     # ======== CALC BIASES    
#     diff_lidar = moddict[stn] - obsdict[stn]
#     m_lidar = diff_lidar.isel(time=slice(t0_idx, t0_idx + dt_idx))

#     corrs, taus_sec = [], []
#     for tau in range(36):
#         # Shift m_cbw by tau
#         m_cbw = diff_cbw.isel(time=slice(t0_idx + tau, t0_idx + dt_idx + tau))
#         # Calculate correlation
#         corr = np.corrcoef(m_lidar.values, m_cbw.values)[0, 1]
#         corrs.append(corr)
#         taus_sec.append(tau * DT)  # seconds

#     corrs = np.asarray(corrs)
#     taus_sec = np.asarray(taus_sec)
#     taus_min = taus_sec / 60.0  # --- convert to minutes for x-axis

#     # Distance and propagation time
#     pos_lidar = np.asarray([obs_dict_raw[stn]["xf"].values, obs_dict_raw[stn]["yf"].values])
#     distance_m = float(np.linalg.norm(pos_cbw - pos_lidar))
#     distance_km = distance_m / 1000.0

#     # M_cbw likely a speed; comment says hours, so convert hours -> seconds -> minutes for axis
#     M_cbw = ds_sd_oo["M"].sel(station="CBW", time="20250414 22:00").sel(zf=200, method="nearest").values
#     t_prop = ds_sd_oo["M"].sel(station="CBW", time="20250414 22:00").sel(zf=200, method="nearest").values
#     # Keep original variable but compute cleanly:
#     # travel_time_seconds = distance / speed (if M_cbw in m/s); if your original t_prop is hours, convert:
#     # Try to infer from your comment "# hours to travel"
#     t_prop_hours = distance_m / M_cbw / 3600.0
#     t_prop_min = t_prop_hours * 60.0

#     # PLOT
#     axs[idx].plot(taus_min, corrs)
#     axs[idx].axvline(t_prop_min, linestyle='--', linewidth=1.2, alpha=0.7)
#     axs[idx].set_title(stn)
#     axs[idx].set_xlabel("Lag [minutes]")
#     axs[idx].set_ylabel("Correlation [-]")

#     # Text box with distance and approx time
#     txt = f"Distance: {distance_km:.1f} km\n~tₚ: {t_prop_min:.1f} min"
#     axs[idx].text(
#         0.98, 0.02, txt,
#         transform=axs[idx].transAxes,
#         ha='right', va='bottom',
#         fontsize=9,
#         bbox=dict(boxstyle='round' ,pad=0.3, fc='white', ec='0.5', alpha=0.9)
#     )

# plt.tight_layout()






# #%%
