#%%
# ------------------------------
import numpy as np
import xarray as xr
from datetime import datetime, timedelta
from pathlib import Path

# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Typing
from typing import Dict, Tuple

# --- Own modules
from ensemble4da.observations.obs_operator import ObservationOperator


#######################################
#### -------- FUNCTIONS TO CALC RMSE
#######################################


# ******** Align time and vertical levels ********************************
def align_obs_model_pairs(
        da_model: xr.DataArray, 
        da_obs: xr.DataArray,
        ) -> Tuple[xr.DataArray,xr.DataArray]:
    
    # **********************************************
    # --- 1) Time alignement
    def timestep_seconds(da, dim="time"):
        dt = da[dim].diff(dim)
        # if dt is constant, min == max
        dt_min = dt.min().astype("timedelta64[s]").values.astype(int)
        dt_max = dt.max().astype("timedelta64[s]").values.astype(int)
        return dt_min, dt_max

    da_obs["time"]   = da_obs["time"].dt.round(freq="min")
    da_model["time"] = da_model["time"].dt.round(freq="min")
    
    # --- check model timestep ---
    dt_min, dt_max = timestep_seconds(da_model)
    is_10min = (dt_min == 600) and (dt_max == 600)

    if not is_10min:
        da_model = da_model.resample(time="10min", label="right", closed="right").mean()

    # **********************************************
    # --- 2) Vertical Alignement (obs -> model levels)
    zlow_obs, ztop_obs = np.min((da_obs["zf"].values)), np.max(da_obs["zf"].values)
    da_model_clip = da_model.sel(zf=slice(zlow_obs,ztop_obs))

    # Interpolate Obs to model heights
    da_obs_al = da_obs.interp(zf=da_model_clip["zf"].values)

    # Ensure that dimension order is equivalent
    da_model_clip = da_model_clip.transpose("time", "zf")
    da_obs_al     = da_obs_al.transpose("time", "zf")
    return da_model_clip, da_obs_al



# HELPER: Core per-station vertical alignment + squared-error
def _se_per_station(
    da_model: xr.DataArray, 
    da_obs: xr.DataArray,
    ) -> xr.DataArray:
    """
    Returns squared error (time,zf) for a single station, NaN-safe.
    """
    return (da_model - da_obs) ** 2


# ******** RMSE calculations with proper weighting over stations & heights ****************
def compute_rmse_dict(
    model_oo_dict: Dict[str, xr.DataArray], # {station: da(time,zf)}
    obs_dict: Dict[str, xr.DataArray],      # {station: da(time,zf)}
    ):
    """
    Returns:
      - rmse_time_per_station: {station: da(time)} (height-aggregated per station)
      - rmse_time_total:       da(time)            (weighted across stations & heights)
      - rmse_overall:          float               (single weighted scalar)
      - rmse_per_station:      xr.DataArray(station)  (scalar per station, weighted over time & heights)
    """
    # Collect per-station squared errors, sums, counts
    rmse_time_per_station: Dict[str, xr.DataArray] = {}
    rmse_per_station_vals = []  # scalar per station
    station_names         = []

    se_sum_time_all = None   # Sum over stations of
    n_sum_time_all  = None   

    ## Loop over all station and calculate relevant RMSE-scores
    for stn, m_da in model_oo_dict.items():
        # Ensure that station is contained in the model
        if stn not in list(obs_dict):
            raise ValueError(f"Station {stn} not present in observation dataset")
        station_names.append(stn)
        
        # Get xr.DataArray of LiDAR obs --> dimensions: (time,zf)
        obs_da = obs_dict[stn]
        
        # Calculate Squarred-Error
        se = _se_per_station(m_da, obs_da)  # (time,zf)
        
        # Per-station RMSE over time (aggregate over zf)
        rmse_time_per_station[stn] = np.sqrt(se.mean(dim="zf", skipna=True))
        
        # Sum over ZF --> dim: (time,)
        se_sum_t   = se.sum(dim="zf", skipna=True)
        n_sum_t    = se.count(dim="zf")  # counts non-NaN along zf
        # Sum over zf and time --> dim: (,)
        se_sum_all = se_sum_t.sum(dim="time", skipna=True)
        n_sum_all  = n_sum_t.sum(dim="time")

        # Per-station scalar (weighted over time & zf)
        rmse_station = np.sqrt(se_sum_all / xr.where(n_sum_all == 0, np.nan, n_sum_all))

        rmse_per_station_vals.append(rmse_station)


        # Count Squared-Error over all stations, in order to calcualte RMSE over all stations
        se_sum_time_all = se_sum_t if se_sum_time_all is None else se_sum_time_all + se_sum_t
        n_sum_time_all  = n_sum_t  if n_sum_time_all  is None else n_sum_time_all  + n_sum_t

    # Total RMSE over time across all stations (weighted by valid heights per time)
    rmse_time_total = np.sqrt(se_sum_time_all / xr.where(n_sum_time_all == 0, np.nan, n_sum_time_all))

    # Overall scalar RMSE
    assert se_sum_time_all is not None and n_sum_time_all is not None, f"Sum over se over all station is None!!"
    se_sum_all_times = se_sum_time_all.sum(dim="time", skipna=True)
    n_sum_all_times  = n_sum_time_all.sum(dim="time")
    rmse_overall = np.sqrt(se_sum_all_times / xr.where(n_sum_all_times == 0, np.nan, n_sum_all_times))

    rmse_per_station = xr.DataArray(
        rmse_per_station_vals,
        coords={"station": station_names},
        dims=("station",),
        name="rmse_per_station",
    )

    return {
        "rmse_time_per_station": rmse_time_per_station,     # {stn: da(time)}
        "rmse_time_total":       rmse_time_total,           # da(time)
        "rmse_overall":          rmse_overall,              # float
        "rmse_per_station":      rmse_per_station,          # da(station)
    }


# ******** Function that combines all results ****************************************
def rmse_conductor(predobs_dict: dict, ds_lidar:xr.Dataset, varname:str, lidar_list:list[str], ):
    """ Computes different RMSE metrics for all experiemnts"""

    if not isinstance(predobs_dict, dict):
        raise ValueError(f"predobs_dict must be dict where key defines experiement type. Type: {type(predobs_dict)} was passed!")


    rmse_dict = {}
    for key, ds_predobs in predobs_dict.items():


        # --- 1) Create dict for model and observation values
        model_dict, observ_dict = {}, {}
        for stn in lidar_list:
            
            # Select variable (if ensemble calculate ensemble-mean)
            da_predobs = ds_predobs.sel(station=stn)[varname]
            if "member" in da_predobs.dims:
                da_predobs = da_predobs.mean(dim="member")
            
            da_obs = ds_lidar.sel(station=stn)[varname]
            # Align xr.Datasets for current station
            ds_predobs_clip, ds_obs_al = align_obs_model_pairs(da_predobs, da_obs)
            model_dict[stn]  = ds_predobs_clip
            observ_dict[stn] = ds_obs_al

        # --- 2) Calculate RMSE dict per station
        rmse_metrics = compute_rmse_dict(model_dict, observ_dict)
        rmse_dict[key] = rmse_metrics
    
    return rmse_dict



def compute_ensemble_spread_dict(
    predobs_dict: Dict[str, Dict[str, xr.Dataset]],  
    varname:str,
    lidar_list: list[str],
):
    """
    Computes ensemble spread metrics analogous to the RMSE aggregation,
    restricted to stations listed in idar_list.

    Pointwise definition:
        var(t,z) = Var_member( x(t,z,member) )

    Aggregation:
        pooled RMS of variance across heights, times, and stations.

    Returns:
      - spread_time_per_station: {station: da(time)}
      - spread_time_total:       da(time)
      - spread_overall:          xr.DataArray scalar
      - spread_per_station:      xr.DataArray(station)
    """


    spread_dict = {}

    for key, model_ens_dict in predobs_dict.items():

        if key=="ctrl":
            continue

        spread_time_per_station = {}
        spread_per_station_vals = []
        station_names = []

        var_sum_time_all = None
        n_sum_time_all   = None

        for stn in lidar_list:
            if stn not in model_ens_dict.station:
                raise ValueError(f"Station {stn} not present in model ensemble dictionary")

            da = model_ens_dict.sel(station=stn)[varname]
            station_names.append(stn)

            if "member" not in da.dims:
                raise ValueError(f"Station {stn}: expected a 'member' dimension")

            # Pointwise ensemble variance (time, zf)
            var = da.var(dim="member", skipna=True)

            # Per-station spread time series (RMS over zf)
            spread_time_per_station[stn] = np.sqrt(var.mean(dim="zf", skipna=True))

            # Pool variance over heights (time,)
            var_sum_t = var.sum(dim="zf", skipna=True)
            n_sum_t   = var.count(dim="zf")

            # Per-station scalar (pooled over time & zf)
            var_sum_all = var_sum_t.sum(dim="time", skipna=True)
            n_sum_all   = n_sum_t.sum(dim="time")

            spread_station = np.sqrt(
                var_sum_all / xr.where(n_sum_all == 0, np.nan, n_sum_all)
            )
            spread_per_station_vals.append(spread_station)

            # Accumulate pooled totals across stations
            var_sum_time_all = var_sum_t if var_sum_time_all is None else var_sum_time_all + var_sum_t
            n_sum_time_all   = n_sum_t   if n_sum_time_all   is None else n_sum_time_all   + n_sum_t

        # Total spread over time across all selected stations
        spread_time_total = np.sqrt(
            var_sum_time_all / xr.where(n_sum_time_all == 0, np.nan, n_sum_time_all)
        )

        # Overall pooled scalar spread
        var_sum_all_times = var_sum_time_all.sum(dim="time", skipna=True)
        n_sum_all_times   = n_sum_time_all.sum(dim="time")

        spread_overall = np.sqrt(
            var_sum_all_times / xr.where(n_sum_all_times == 0, np.nan, n_sum_all_times)
        )

        spread_per_station = xr.DataArray(
            spread_per_station_vals,
            coords={"station": station_names},
            dims=("station",),
            name="spread_per_station",
        )

        spread_dict_method = {
            "spread_time_per_station": spread_time_per_station,  # {stn: da(time)}
            "spread_time_total":       spread_time_total,        # da(time)
            "spread_overall":          spread_overall,           # xr scalar
            "spread_per_station":      spread_per_station,       # da(station)
            }
    
        spread_dict[key] = spread_dict_method

    return spread_dict 


