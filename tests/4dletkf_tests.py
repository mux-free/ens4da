
#%%
"""
Almost self-contained script...

Only access to pytassim library required

"""

import numpy as np
import xarray as xr
import pandas as pd
import glob

from typing import Dict, Sequence
from datetime import datetime, timedelta
from pathlib import Path

from dataclasses import dataclass, field


## --- Pytassim Modules
import sys
sys.path.append("/home/maxf/projects/REFORM/src/letkf_pyt/torch-assimilate")
from pytassim.localization import GaspariCohn 
from pytassim.interface.letkf import LETKF 




#%%

# =================================================
# =====          OBSERVATION LOADER           =====           
# =================================================
@dataclass
class EnsembleLoader:
    ## Inits
    nmembers: int
    # Paths
    data_folder: str | Path
    # Timing
    timestamp: datetime
    date_string: str = field(init=False)
    
    # staggered-grid
    xh = None
    yh = None

    xf_offset = None
    yf_offset = None

    def __post_init__(self):
        self.date_string = self.timestamp.strftime("%Y%m%d%H%M")

    # def restagger_u_v(self, ds):
    #     ds = util.restagger_u_v(ds, xh=self.xh, yh=self.yh, xf_offset=self.xf_offset, yf_offset=self.yf_offset)
    #     return ds

    def get_coordinate_offset(self):
        """ 
            Restart files are not location sensitive (start at 0 meter North and 0meter West), thus offset needs to be 
            calculated based on Simdata file
        """
        # --- 1) Load Dummy simdata and restart file (all files have same grid by design, thus it doesn't matter which is chosen)
        dummy_simdata_dir = sorted(glob.glob(f"{self.data_folder}/graspOutSimdata*.000.nc"))[0]
        dummy_restart_dir = sorted(glob.glob(f"{self.data_folder}/graspOutRestart*.000.nc"))[0]

        if len(dummy_simdata_dir) == 0:
            print("Warning! Coordinate offset of restart file couldn't be calculated, as no graspOutSimdata file is present!")

        ds_sd = xr.open_dataset(dummy_simdata_dir)
        ds_rs = xr.open_dataset(dummy_restart_dir)

        # --- 2) Store xh/yh values of rs file for later re-interpoaltion to original grid
        self.xh, self.yh = ds_rs["xh"], ds_rs["yh"]

        # --- 3) Calculate offset value for x and y direction (1 value, as offset is the same for all points along x/y direction)
        xf_offset = np.unique((ds_sd["xf"].values - ds_rs["xf"].values))
        yf_offset = np.unique((ds_sd["yf"].values - ds_rs["yf"].values))
        assert len(xf_offset)==1 & len(yf_offset)==1, f"xf or yf-offset are not unique values: \n{xf_offset}\n{yf_offset}"
        self.xf_offset, self.yf_offset = xf_offset[0], yf_offset[0]
        

    def load_ensemble(self, fname):
        """ Load graspOutRestart.000.nc files """
        # --- 1) LOAD RESTART DATA 
        all_members:  list[xr.Dataset] = []
        for i in range(1,self.nmembers+1):
            fdir = f"{self.data_folder}_m{str(i).zfill(2)}/{fname}"
            ds = xr.open_dataset(fdir, engine="h5netcdf")
            
            # If time-dimension is present, round it to next minute! --> S.t. times can be concatenated
            if "time" in ds.sizes:
                ds["time"] = ds["time"].dt.round("min")
            all_members.append(ds)
        ds_rs = xr.concat(all_members, dim="ensemble", join="exact")
        ds_rs["ensemble"] = ds_rs["ensemble"] + 1
        # Store ds_prior as attribute
        self.ds_prior = ds_rs
    

    def save_posterior_ensemble(self, ds_post): 
        """ Save Restart Files of each member (dimension is called 'ensemble') """
        fname  = f"graspInRestart_{self.date_string}.000.nc" 
        print(f"Save files as {fname}")
        for i in range(1,self.nmembers+1):
            fdir = f"{self.data_folder}_m{str(i).zfill(2)}/{fname}"
            ds_member = ds_post.sel(ensemble=i)
            ds_member.to_netcdf(fdir)


    # --- Unstagger u and v wind components
    def unstagger_u_v(self, ds, xfoffset, yfoffset):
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



    def __call__(self, fname_base:str):

        if not (fname_base == "graspOutRestart" or fname_base == "graspOutSimdata"):
            raise ValueError(
                f"Base name of file has to be either 'graspOutRestart' or 'graspOutSimdata'. \n"
                f"But fname-base name passed: {fname_base} is NOT specified"
                )
        
        # --- 1) Load ensemble
        # Define timestep of file
        fname = f"{fname_base}_{self.date_string}.000.nc"
        self.load_ensemble(fname)
        ds = self.ds_prior

        # --- 2) Process ensemble
        # ------- 2.1) Caluclate x-/y offsets for graspOut.RESTART files
        if fname_base == "graspOutRestart":
            self.get_coordinate_offset()
            # Add ensemble timestamp for Restart files, as they don't already have one (Simdata already has time dimension)
            ds = ds.expand_dims(time=[self.timestamp])
        ds = self.unstagger_u_v(ds, xfoffset=self.xf_offset, yfoffset=self.yf_offset)
        return ds


#=====================================================================================================================================================================================
#=====================================================================================================================================================================================
#=====================================================================================================================================================================================


"""
letkf_interface.py
====================
This script is an interface between GRASP-ensemble and Tobias Finn's **pytassim** 
implementation of the Local Ensemble Transform Kalman Filter (LETKF).

Expected Inputs:
    - The prior ensemble [xr.Dataset] in the native grid (with dimensions [zf, yf, xf, ensemble (, time)])
    - Dictionary with Wind-LiDAR measurements (lidar_dict) where key is the station name and value is xr.Dataset
        NOTE: The xf/yf-coords of each LiDAR location must be contained in the xr.Dataset!

It returns:
    - the **analysis** ensemble as an xr.DataArray
    - (optionally) the model-equivalent observations (y_b), in order to inspect innovations.
"""

def stack_state_for_pytassim(
    ds: xr.Dataset,
    state_vars: Sequence[str]
    ) -> xr.DataArray:
    """
    Stacks prior-state (which is a 3d field for each variable with dims z,y,x)

    Parameters:
    -----------
    ds: xr.Dataset      ---> Prior background state (all state vars) with dims (x,y,z)
    state_vars: List    ---> List of variable names that are used as state variables
    
    Returns DataArray with dims (var_name, time, ensemble, grid),
    where grid is a stacked in the order: (zf, yf, xf).
    
    NOTE: Assumes ds already has a 'time' dimension (which is 1d; i.e. only one value)
    """
    missing = [v for v in state_vars if v not in ds.data_vars]
    if missing:
        raise KeyError(f"Variables missing from state: {missing}")

    da = ds[state_vars].to_array(dim="var_name")         # (var_name, time?, ensemble, zf, yf, xf)
    da = da.stack(grid=("zf", "yf", "xf"))
    # Ensure dimension order
    order = [d for d in ("var_name", "time", "ensemble", "grid") if d in da.dims]
    da = da.transpose(*order)
    return da


# ----------------------------------------------------------------------------- #
# Observation operator                                                          #
# ----------------------------------------------------------------------------- #

class LidarObsOp:
    """
    H(x): horizontal interpolation of model grid to observation locations.
    
    Supports 3d and 4d implementation:
      - 3D mode: obs_ds has obs_grid_1 = (variable, station, zf) and time has length 1
      - 4D-obs/3D-state mode: obs_ds has obs_grid_1 = (valid_time, variable, station, zf)
        and time still has length 1 (analysis time). 
        This observation operator uses the provided dataset 'prior_4d' (graspOutSimdata), takes the
        10-min average and computes H(x) at all 'valid_times'.
    """

    def __init__(
            self, 
            lidar_dict:Dict[str, xr.Dataset], 
            method: str,
            t_obs_4d: np.ndarray|None = None,
            t_da: np.datetime64 |None = None, 
            ):
        
        self.lidar_dict  = lidar_dict
        self.lidar_names = list(lidar_dict)
        self.method     = method
        self.t_obs_4d   = t_obs_4d
        self.t_da       = t_da         #analysis_time = obs_ds["observations"]["time"].values

        # Initialise coordinated of Observations
        x_vals, y_vals = [], []
        for _, ds_lidar in self.lidar_dict.items():
            x_vals.append(float(ds_lidar["xf"]))
            y_vals.append(float(ds_lidar["yf"]))
        self.x_series = pd.Series(x_vals, index=self.lidar_names, name="xf")
        self.y_series = pd.Series(y_vals, index=self.lidar_names, name="yf")

        # Optional dataset used for H(x) in 4D-obs mode (e.g. simdata averages)
        self.prior_4d: xr.Dataset | None = None

    def set_4d_prior_state(self, ds: xr.Dataset | None) -> None:
        self.prior_4d = ds


    def _sample_xy(self, da: xr.DataArray) -> xr.DataArray:
        """Horizontal interpolation of DataArray to station coordinates."""
        da_s = da.interp(
            xf=("station", self.x_series.values),
            yf=("station", self.y_series.values),
            method="linear",
        )
        # Add LiDAR-Name to 'station'-dimension   
        da_s = da_s.assign_coords(station=("station", self.lidar_names))
        # Return with correct dimension order
        return da_s.transpose("time", "ensemble", "station", "zf")


    def __call__(
        self, 
        obs_ds: xr.Dataset, 
        state: xr.Dataset | xr.DataArray, 
        ) -> xr.Dataset:
        """
        Return H(x) with dims (time, ensemble, obs_grid_1), with same order as obs_ds['observations'].

        Parameter:
        ----------
        state: xr.Dataset
            Prior-state, based on which predicted observations are evaluated
            NOTE:   If mode=='4d', this state must have a time-dimension where the times are the same
                    when observations are available during the assimilation widnow

                    In 3d method, no time dimension is required, only x,y,z
        """
        

        def _to_ds(st):
            """ Normalize "state" to Dataset (only used for 3D mode) """
            if isinstance(st, xr.DataArray) and "var_name" in st.dims and "grid" in st.dims:
                return st.unstack("grid").to_dataset(dim="var_name")
            if isinstance(st, xr.Dataset):
                return st
            raise TypeError("state must be xr.Dataset or stacked DataArray with 'var_name' and 'grid'.")


        # Variable order from obs MultiIndex (stable)
        mi = obs_ds["observations"].indexes["obs_grid_1"]
        target_vars = list(pd.unique(mi.get_level_values("variable")))

        # Target obs_grid_1 index for alignment
        target_index = obs_ds["observations"].coords["obs_grid_1"]

        # ==============
        # 4D mode
        # ==============
        if "4d" in self.method.lower():

            # --- Ensure piror state (graspOutSimdata.000.nc is provided)
            if self.prior_4d is None:
                raise ValueError(
                    "obs_grid_1 includes 'valid_time' but LidarObsOp.prior_4d is None. "
                    "Set it via op.set_4d_prior_state(ds_prior_4d)."
                )
            if self.t_da is None:
                raise ValueError("t_da cannot be None in 4d mode --> t_da specifies times when assimilation update is done")
            if self.t_obs_4d is None:
                raise ValueError("t_obs_4d cannot be None in 4d mode --> t_obs_4d specifies times when observations are available in 4d-setting")
                # valid_times = np.asarray(pd.Index(mi.get_level_values("valid_time")).unique())
            
            
            # --- 1) Ensure ds_prior_4d covers these times (NOTE: I ensure exact match in a preprocessing step of simdata, 
            #           which handles possible time-resolution differences and interpolates the time to exact 10min windows!!
            self.prior_4d = self.prior_4d.sel(time=self.t_obs_4d)
            assert (self.prior_4d.time.values == self.t_obs_4d).all(), f"T_PredObs =/= T_obs_4d!\nPredobs:{self.prior_4d.time.values}\nT_obs: {self.t_obs_4d}"

            # --- 2) Construct H(x) over window and multiple obs-times, by concat. dataset for each state-var over all simdata-times
            pieces = []
            for var in target_vars:
                if var not in self.prior_4d:
                    raise KeyError(f"Variable '{var}' not found in prior_4d.")
                da_var = self._sample_xy(self.prior_4d[var])  # (time, ensemble, station, zf)
                da_var = da_var.assign_coords(variable=var).expand_dims("variable")
                pieces.append(da_var)

            Hx = xr.concat(pieces, dim="variable")  # (time(valid), ensemble, variable, station, zf)

            # --- 4) Rename time->valid_time before stacking, then stack includes valid_time level
            Hx = Hx.rename(time="valid_time")
            Hx = Hx.stack(obs_grid_1=("valid_time", "variable", "station", "zf"))
            Hx = Hx.expand_dims(time=[self.t_da])

        # ==============
        # 3D mode
        # ==============
        elif "3d" in self.method.lower():
            
            ds = _to_ds(state)
            pieces = []
            for var in target_vars:
                if var not in ds:
                    raise KeyError(f"Variable '{var}' not found in state.")
                da_var = self._sample_xy(ds[var])  # (time, ensemble, station, zf)
                da_var = da_var.assign_coords(variable=var).expand_dims("variable")
                pieces.append(da_var)

            Hx = xr.concat(pieces, dim="variable")  # (time, ensemble, variable, station, zf)
            Hx = Hx.stack(obs_grid_1=("variable", "station", "zf"))

        else:
            raise ValueError(f"method mus either be '3d' or '4d', not: {self.method}")


        # # NOTE: Maybe this is not necessary
        Hx = Hx.sel(obs_grid_1=target_index)  # exact alignment with obs_grid_1 IMPRTANT!
        Hx = Hx.transpose("time", "ensemble", "obs_grid_1")
        return Hx




# ----------------------------------------------------------------------------- #
# Build observation dataset for pytassim                                        #
# ----------------------------------------------------------------------------- #

def time_select_obs(
    lidar_dict: Dict[str, xr.Dataset],
    valid_times: datetime | np.ndarray,
    method:str,
    time_tolerance: str,
    ) -> Dict[str, xr.Dataset]:
    
    """ Select a time of series of times of a dictionary with all lidar observations """
    
    # --- Tolderance where observation could lie
    tol = pd.Timedelta(time_tolerance)

    # --- 1) Normalize valid_times to numpy datetime64 (scalar or 1D array)
    if "3d" in method.lower():
        if not isinstance(valid_times, (datetime, np.datetime64)): 
            raise ValueError(f"For 3d method, time must be specified as datetime or np.datetiem64, not {type(valid_times)}")
        target = np.datetime64(valid_times)
        target_is_scalar = True
    elif "4d" in method.lower():
        target = pd.to_datetime(np.asarray(valid_times)).to_numpy(dtype="datetime64[ns]")
        target_is_scalar = False
    else:
        raise ValueError(f"Mehtod must either be 3d or 4d, not {method}")

    # --- 2) Loop over all LiDAR stations and select time(s)
    lidar_dict_t: Dict[str, xr.Dataset] = {}
    for stn, ds_lidar in lidar_dict.items():
        if "time" not in ds_lidar.coords and "time" not in ds_lidar.dims:
            raise ValueError(f"Station {stn}: dataset has no 'time' coordinate/dimension.")
        if ds_lidar.sizes.get("time", 0) == 0:
            raise ValueError(f"Station {stn}: no data (time dimension length 0).")

        try:
            ds_lidar_t4d = ds_lidar.sel(time=target, method="nearest", tolerance=tol) 
        except KeyError as e:
            raise KeyError(
                f"\nStation {stn}: missing one or more requested times:\n{target}\n within tolerance {tol}.\n"
                f"Available observation times are:\n{ds_lidar.time.values}\n\n"
            ) from e

        # Extra safety: ensure we truly got all requested times back (vector case)
        if not target_is_scalar and ds_lidar_t4d.sizes.get("time", 0) != len(target): 
            raise ValueError(
                f"Station {stn}: not all requested times were matched within tolerance {tol} "
                f"(requested {len(target)}, got {ds_lidar_t4d.sizes.get('time', 0)})." 
            )

        lidar_dict_t[stn] = ds_lidar_t4d
    return lidar_dict_t


# ----------------------------------------------------------------------------- #
# Build observation dataset for pytassim                                        #
# ----------------------------------------------------------------------------- #
def build_obs_ds(
    lidar_dict: dict,
    analysis_time: datetime,
    varnames: Sequence[str] = ("u", "v"),
    R_std: float = 0.5,
    time_tolerance: str = "1min",
    mode: str = "3d",
    valid_times: np.ndarray | None = None,
) -> xr.Dataset:
    """
    Creates a xr.Dataset of observation data (LiDAR) that serves as an API to the pytassim library.

    mode="3d":
      - selects obs nearest to analysis_time (single time)
    mode="4d_flat":
      - uses multiple obs valid_times but folds valid_time into obs_grid_1
      - keeps time dimension length 1 (analysis_time), so state update stays 3D
    """

    # --- 1) Select timesteps of observations that are valid
    if "4d" in mode.lower():
        if valid_times is None:
            raise ValueError(f"Keyword 'valid_times' must be specified for 4D implementation")
        lidar_dict_t = time_select_obs(lidar_dict, valid_times, "4d", time_tolerance)
    elif "3d" in mode.lower():
        lidar_dict_t = time_select_obs(lidar_dict, analysis_time, "3d", time_tolerance)
    else: 
        ValueError(f"Mode: {mode} is unknown. Choose either '3d' or '4d'")

    # --- 2) Stack all obs (over all obs-vars and obs-stations) to one xr.DataArray with dims: (time, obs_grid_1)
    #        where obs_grid_1 is a MultIndex with sub-indices: ("variable", "station", "zf") (ONLY no-NaN)
    da_obs = stack_obs(
        lidar_dict_t=lidar_dict_t, 
        analysis_time=analysis_time,
        varnames=varnames,
        mode=mode
    )

    # --- 3) Combine da_obs (stacked observation over all variables, stations (& times in 4D)) with Obs-Error Cov-matrix
    #           Obs-Error could probabliy be correlated
    n_obs = da_obs.sizes["obs_grid_1"] # Nr of observations left
    cov = xr.DataArray(
        (R_std ** 2) * np.ones(n_obs, dtype=float),
        coords={"obs_grid_1": da_obs["obs_grid_1"]},
        dims=("obs_grid_1",),
        name="covariance",
    )
    ds_obs = xr.Dataset(dict(observations=da_obs, covariance=cov))
    
    
    ds_obs = ds_obs.assign_coords(
        xf=("obs_grid_1", da_obs["xf"].values),
        yf=("obs_grid_1", da_obs["yf"].values),
    )
    
    return ds_obs


def stack_obs(
    lidar_dict_t: dict,
    analysis_time: datetime,
    varnames: Sequence[str],
    mode:str
    ) -> xr.Dataset:
        

    # --- 2) Build observation array (variable, station, zf) if 4D, then also (time)
    #       a)  Loop over all variable
    #       b)      Loop over LiDAR station
    #       --> Variables over all station next to each other: [u(x1,tda),u(x2,tda),...u(xN,tda),v(x1,tda),v(x2,tda),...,v(xN,tda)] 
    obs_blocks = []
    for var in varnames:
        per_station = []
        for stn, ds_lidar in lidar_dict_t.items():
            if var not in ds_lidar:
                raise KeyError(f"Variable '{var}' missing in station '{stn}' observations.")
            # Append LiDAR station name to xr.DataArray
            da = ds_lidar[var].expand_dims({"station": [str(stn)]})  # (zf, station) if 4d: + (time)
            per_station.append(da)
        # Concate assimilation variable over all stations
        obs_block = xr.concat(per_station, dim="station")  # (zf, station) if 4d: + (time)
        # Append variable name dimension to xr.DataArray
        obs_block = obs_block.assign_coords(variable=var).expand_dims("variable")
        obs_blocks.append(obs_block)

    # Concatenate by variable
    da_obs_concat = xr.concat(obs_blocks, dim="variable")  # (variable, station, zf) if 4d: + (time)


    # --- 3) Stack concatenated obs-vector to obs_grid_1=(variable, station, zf)
    if mode=="4d":
        # rename time->valid_time and stack obs_grid_1=(valid_time, variable, station, zf)
        da_obs_concat  = da_obs_concat.rename(time="valid_time")
        da_obs_stacked = da_obs_concat.stack(obs_grid_1=("valid_time", "variable", "station", "zf")).reset_index("obs_grid_1")
    else:
        da_obs_stacked = da_obs_concat.stack(obs_grid_1=("variable", "station", "zf")).reset_index("obs_grid_1")

    # --- 4) Assigning station-coords to da_obs_stacked 
    x_vals, y_vals = [], []
    for stn, ds_lidar in lidar_dict_t.items():
        x_vals.append(ds_lidar["xf"].item())
        y_vals.append(ds_lidar["yf"].item())
    x_series = pd.Series(x_vals, index=list(lidar_dict_t), name="xf")
    y_series = pd.Series(y_vals, index=list(lidar_dict_t), name="yf")

    stn_labels = da_obs_stacked["station"].values
    xf_full = x_series.reindex(stn_labels).to_numpy()
    yf_full = y_series.reindex(stn_labels).to_numpy()

    da_obs_stacked = da_obs_stacked.assign_coords(
        xf=("obs_grid_1", xf_full),
        yf=("obs_grid_1", yf_full),)


    # --- 5) Drop NaNs, set indexes from the mulit-index obs_grid_1
    da_obs_nona = da_obs_stacked.dropna(dim="obs_grid_1")
    if mode=="4d":
        da_obs_nona = da_obs_nona.set_index(obs_grid_1=("valid_time", "variable", "station", "zf"))
    else:
        da_obs_nona = da_obs_nona.set_index(obs_grid_1=("variable", "station", "zf"))

    # Add time dimension (analysis time + bring dims in right order)
    if "time" in da_obs_nona.dims:
        da_obs = da_obs_nona.transpose("time", "obs_grid_1").rename("observations")
    else:    
        da_obs = da_obs_nona.expand_dims(time=[analysis_time]).transpose("time", "obs_grid_1").rename("observations")

    return da_obs


# ----------------------------------------------------------------------------- #
# Localization distance                                                         #
# ----------------------------------------------------------------------------- #
def make_gc_distance(xf_vals: np.ndarray, yf_vals: np.ndarray):
    xf_vals = np.asarray(xf_vals, dtype=float)
    yf_vals = np.asarray(yf_vals, dtype=float)

    def _dist(state_id, _obs_grid_ignored):
        # state_id is stacked as [zf, yf, xf] (per your stack order)
        yf0 = float(state_id[-2])
        xf0 = float(state_id[-1])
        dx = xf0 - xf_vals
        dy = yf0 - yf_vals
        return np.hypot(dx, dy)  # shape (n_obs,)
    return _dist



def run_letkf(
    ds_prior: xr.Dataset,
    lidar_dict: Dict[str, xr.Dataset],
    loc_radius_m: float,
    inflation: float,
    method: str = "4d",
    ds_prior_4d: None | xr.Dataset = None,
    R_std: float = 0.5,
    state_vars: Sequence[str] = ["u", "v", "Thl", "qt"],
    varnames: Sequence[str] = ("u", "v"),
    gpu: bool = True,
    obs_time_tolerance: str = "1min",
) -> xr.Dataset:


    # =======================================================================================
    # --- TESTS --- 
    # Test that time-step of assimialation update is present in instantaneous model state (field that will be updated by assim.)
    if "time" not in ds_prior.dims or ds_prior.sizes["time"] != 1:
        raise ValueError("ds_prior must have a 'time' dim of length 1 (restart snapshot at t1).")

    # Test 4d specification
    if "4d" in method.lower():
        if ds_prior_4d is None:
            raise ValueError(
                f"In 4d setting, ds_prior_4d cannot be None. It was passed as None"
                "ds_prior_4d is the (prior-)model state at times throughout the assimilation window, when observations are available"
                )
        else:
            if "time" not in ds_prior_4d.dims or ds_prior_4d.sizes["time"] < 1:
                raise ValueError("ds_prior_4d must have a non-empty 'time' dimension (e.g. simdata 10-min means).")
    elif "3d" in method.lower():
        pass
    else:
        raise ValueError(f"Method must either be '3d' or '4d")
    # =======================================================================================


    # --- 1) Build observation dataset (3D or 4D-flat)
    analysis_time = np.asarray(ds_prior["time"].values)[0]
    # t_obs_4d are times throughout assim-window where obs are available (e.g. 12:10, 12:20, 12:30)
    if ds_prior_4d is not None:
        t_obs_4d = np.asarray(ds_prior_4d["time"].values)
    else:
        t_obs_4d=None

    obs_ds = build_obs_ds(
        lidar_dict,
        varnames=varnames, 
        R_std=R_std,
        time_tolerance=obs_time_tolerance, 
        mode=method,
        analysis_time=analysis_time,
        valid_times=t_obs_4d,
    )


    # --- 2) Observation operator
    op = LidarObsOp(lidar_dict, method=method, t_obs_4d=t_obs_4d , t_da=analysis_time)
    obs_ds.attrs["operator"] = op
    obs_ds.obs.operator = op

    # -- 2.1) In 4d setting append 4d prior model-output, s.t. H(x) can be computed at t_obs_4d
    op.set_4d_prior_state(ds_prior_4d)


    # --- 3) Localization
    dist_fn = make_gc_distance(obs_ds["xf"].values, obs_ds["yf"].values)
    loc = GaspariCohn((loc_radius_m,), dist_func=dist_fn)

    # --- 4) Pack state for pytassim (Here ds_prior is instantaneous restart field, as this one will be assimilated)
    state_stacked  = stack_state_for_pytassim(ds_prior, state_vars=state_vars)

    # --- 5) Assimilation update
    letkf = LETKF(localization=loc, inf_factor=inflation, gpu=gpu)
    analysis_stacked = letkf.assimilate(state_stacked, (obs_ds,))
    an = analysis_stacked.unstack("grid").to_dataset(dim="var_name")

    for var in varnames:
        if var in ds_prior:
            an[var].attrs.update(ds_prior[var].attrs)

    # WEIRD HACK TO AVOID: "RuntimeError: lazy wrapper should be called at most once"
    try:
        an = an.compute()
    except RuntimeError: 
        an = an.compute()

    return an



#####################################################################################################################################################################################################################
#####################################################################################################################################################################################################################
#####################################################################################################################################################################################################################
#####################################################################################################################################################################################################################

#%%
#############################
##      LOAD DATA          ##
#############################


base_dir = "./rn_ne10pm_u0_5Thl0_3qt0_75_Nx64dx2000"
da_dir = f"{base_dir}/data_assim/run/2025/05/23/12"
t_da = datetime.strptime("202505231230", "%Y%m%d%H%M")

# --- Load ds_prior_4d
t_da_simdata = t_da - timedelta(minutes=30) # NOTE: change this, s.t. simdata timestamp is at the end of the time is spans (right-closed like observations)

# --- Load ds_prior --> This is the instantaneous Restart-Out field and forms the actual prior state for the assimilation update
ens_loader_rs = EnsembleLoader(data_folder=da_dir, timestamp=t_da, nmembers=10)
ens_loader_4d = EnsembleLoader(data_folder=da_dir, timestamp=t_da_simdata, nmembers=10)

ds_prior_rs = ens_loader_rs(fname_base="graspOutRestart")
ds_prior_4d = ens_loader_4d(fname_base="graspOutSimdata")
ds_prior_4d = ds_prior_4d.resample(time="10min", label="right", closed="right").mean() 

# --- Load Observations
obs_dir = f"{base_dir}/obs_data"
ds_obs_assim = xr.open_dataset(f"{obs_dir}/assimilated/ds_obs_assim.nc")
lidar_names = list(ds_obs_assim.station.data)
lidar_dict = {}
for stn in lidar_names:
    lidar_dict[str(stn)] = ds_obs_assim.sel(station=stn)








#%%

ds_post = run_letkf(
    ds_prior: xr.Dataset,
    lidar_dict: Dict[str, xr.Dataset],
    loc_radius_m: float,
    inflation: float,
    method: str = "4d",
    ds_prior_4d: None | xr.Dataset = None,
    R_std: float = 0.5,
    state_vars: Sequence[str] = ["u", "v", "Thl", "qt"],
    varnames: Sequence[str] = ("u", "v"),
    gpu: bool = True,
    obs_time_tolerance: str = "1min") 



#%%
# def OLDrun_letkf(
#     ds_prior: xr.Dataset,
#     lidar_dict: Dict[str, xr.Dataset],
#     loc_radius_m: float,
#     inflation: float = 1.03,
#     R_std: float = 0.5,
#     state_vars: Sequence[str] = ["u", "v", "Thl", "qt"],
#     varnames: Sequence[str] = ("u", "v"),
#     gpu: bool = True,
#     ds_prior_obs: None | xr.Dataset = None,
#     obs_time_tolerance: str = "2min",
# ) -> xr.Dataset:


    # return an

ds_prior = ds_prior_rs
lidar_dict = lidar_dict
loc_radius_m = 50_000
inflation = 1.1
R_std = 0.5
state_vars = ["u", "v"]
varnames = ("u", "v")
gpu = True
ds_prior_obs = ds_prior_4d
obs_time_tolerance: str = "2min"

method = "4d"




#%%







x_hkn = lidar_dict["EPL"].xf.item()
y_hkn = lidar_dict["EPL"].yf.item()

for i in range(ds_prior_small.ensemble.shape[0]):
    da_prior = ds_prior_small["u"].squeeze().isel(ensemble=i).sel(zf=slice(0,500)).sel(xf=x_hkn, yf=y_hkn, method="nearest")
    da_post = an["u"].squeeze().isel(ensemble=i).sel(zf=slice(0,500)).sel(xf=x_hkn, yf=y_hkn, method="nearest")
    da_prior.plot(color="tab:blue", linewidth=3, alpha=.4, y="zf")
    da_post.plot(color="tab:orange", y="zf")



#%%
import matplotlib.pyplot as plt


var = "v"
stn = "HKN"

x_hkn = lidar_dict[stn].xf.item()
y_hkn = lidar_dict[stn].yf.item()


da_prior = ds_prior_small[var].squeeze().sel(zf=slice(0,500)).sel(xf=x_hkn, yf=y_hkn, method="nearest").mean(dim="ensemble")
da_post = an[var].squeeze().sel(zf=slice(0,500)).sel(xf=x_hkn, yf=y_hkn, method="nearest").mean(dim="ensemble")
da_prior.plot(color="tab:blue", linewidth=3, alpha=.5, y="zf")
da_post.plot(color="tab:orange", y="zf")

plt.title(f"{var} {stn}")
plt.scatter(lidar_dict[stn][var].sel(time=analysis_time).values, lidar_dict[stn]["zf"].values, c="tab:green")


#%%
obs_dict_t = {}
for key,value in lidar_dict.items():
    ds_t = value.sel(time=t_da)
    obs_dict_t[key] = ds_t.expand_dims("time")

















