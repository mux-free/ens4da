import sys
import yaml

import numpy as np
import xarray as xr
import pandas as pd

from typing import List
from datetime import datetime, timedelta
from pathlib import Path


# Add .../REFORM/src to sys.path, s.t. i can improt my own modelus!!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

## --- OWN MODULES
from ensemble4da.run_experiments.experiment_context import ExperimentContext
from ensemble4da.observations.ens_loader import EnsembleLoader
from ensemble4da.observations.obs_loader import ObsLoader
from ensemble4da.observations.obs_operator import ObservationOperator
import ensemble4da.observations.clean_lidar_data as clean 
## LETKF MODULES 
from ensemble4da.assimilation.assimilation_nanny import ForwardOperator, AssimilationOperator


class AssimilationConductor:
    """
    Orchestrates control and breeding runs across ensemble members and cycles.
    """
    def __init__(
            self, 
            context: ExperimentContext, 
            save_weights: bool = False,
            gpu: bool = True,
            ):
        
        # --- Context 
        self.ctx = context
        self.gpu = gpu
        self.save_weights = save_weights 

        self.time_res_obs = "10min"

        # --- Paths
        self.simdir_ctrl: Path    = self.ctx.path_dict["simdir"]
        self.experiment_dir:Path  = self.ctx.path_dict["simdir"].parent.parent
        self.path_assim_obs: Path = self.experiment_dir / "obs_data" / "assimilated"
        
        self.checkpoint_file:Path = self.experiment_dir / "checkpoint.yml"
        # --- DA-Obs
        self.da_obs = self.ctx

        # -- Assim specifics
        self.asim_schedule: list = self._create_assim_schedule()


        if save_weights:
            self.weight_save_path = self.experiment_dir / "data_assim" / "letkf_weights"
            self.weight_save_path.mkdir(parents=True, exist_ok=True)



    def _create_assim_schedule(self):
        """ Create a list that stores the times for each simulation (0: before the first run, to the time when the last run is started))"""
        dt_cyc = self.ctx.dt_cycle_da
        n_cycles = self.ctx.n_cycles_da

        init_times = []
        for i in range(n_cycles+1):
            t_cyc = self.ctx.t0_da + i*timedelta(seconds=dt_cyc)
            init_times.append(t_cyc)
        return init_times
    


    def interp_and_bound(self,
                         ds: xr.Dataset,
                         vars=("u", "v"),
                         dim="time",
                         vmin=-100.0,
                         vmax=100.0,
                         ) -> xr.Dataset:
        ds = ds.copy()
        for v in vars:
            da = ds[v]
            # 1) replace out-of-range with NaN (so interpolation can fill them)
            da = da.where((da >= vmin) & (da <= vmax))
            # 2) interpolate NaNs in time
            da = da.interpolate_na(dim=dim, method="linear")
            ds[v] = da

        return ds



    def load_clean_obs(self) -> None:
        """ PREPARE Observation for entrie Period and save to experiment directory """
      
        # Names of all stations (validation and assimilation)
        all_stations = self.ctx.da_obs_names + self.ctx.val_obs_names 

        # --- 4.1) Load RAW Observation Data
        obs_loader = ObsLoader(
            timestamp=self.ctx.t0_da,
            extra_days=1,
            station_names=all_stations
            )
        lidar_dict_raw = obs_loader()

        # Restirct timing
        for key,ds in lidar_dict_raw.items():
            t0,t1 = self.ctx.t0_da.strftime("%Y%m%d %H%M"), self.ctx.tend_pred.strftime("%Y%m%d %H%M")
            try:
                ds = ds.sel(time=slice(t0,t1))
            except KeyError:
                print("\n\nFor DEBUG: print time values of observation ds")
                print(ds["time"].values, "\n\n")
                ds = ds.sel(time=slice(t0,t1))

            lidar_dict_raw[key] = ds


        # --- 4.2) Load Control data and unstagger
        ctrl_dir = self.simdir_ctrl / self.ctx.t0_da.strftime("%Y/%m/%d/%H")

        ctrl_loader = EnsembleLoader(
            data_folder=ctrl_dir, 
            nmembers=self.ctx.n_members_tot, 
            timestamp=self.ctx.t0_da)
        ds_ctrl = ctrl_loader.load_control_simdata()
        z_grasp = ds_ctrl["zf"].isel(zf=self.ctx.z_subdomain_isel).values

        # --- 4.3) Interpolate ds_ctrl to measurements
        obsop = ObservationOperator(
            lidar_dict=lidar_dict_raw, 
            zf_range=z_grasp, 
            pred_vars=["u","v"])
        ds_ctrl_oo = obsop(ds_ctrl)

        # --- 4.4) Clean Wind direction based on model output
        lidar_dict = {}
        for key, ds in lidar_dict_raw.items():
            if key == "CBW":
                ds_out = ds
            else:
                ds_out = clean.correct_180_flip(
                    ds_obs=ds,
                    ds_grasp=ds_ctrl_oo.sel(station=key),
                    time_tol="5min",
                )

            # Interpolate to grasp height
            ds_out = ds_out.interp(zf=z_grasp)

            # Apply interpolation + bounds to every dataset
            ds_out = ds_out.compute()
            ds_out = self.interp_and_bound(
                ds_out, 
                vars=("u", "v"), 
                dim="time",
                vmin=-100, vmax=100,
                )

            lidar_dict[key] = ds_out

        self.lidar_dict_assim = dict()
        self.lidar_dict_valid = dict()
        
        for key, ds in lidar_dict.items():
            if key in self.ctx.da_obs_names:
                self.lidar_dict_assim[key] = ds
            else:
                self.lidar_dict_valid[key] = ds

        # --- 4.5) Save Validation data
        def save_obs(observations:dict, savedir:str):
            datasets: List[xr.Dataset] = [
                ds.expand_dims(station=[station])
                for station, ds in observations.items()
            ]
            ds = xr.concat(datasets, dim="station")
            ds.to_netcdf(f"{savedir}")
        
        savedir = self.experiment_dir / "obs_data"
        save_valid = savedir / "validation"
        save_assim = savedir / "assimilated"
        save_valid.mkdir(parents=True, exist_ok=True)
        save_assim.mkdir(parents=True, exist_ok=True)
        
        save_obs(self.lidar_dict_assim, f"{save_assim}/ds_obs_assim.nc")
        save_obs(self.lidar_dict_valid, f"{save_valid}/ds_os_valid.nc")
        print(f"\nAssimilated LiDARs: \t{list(self.lidar_dict_assim)}")
        print(  f"Validation LiDARs:  \t{list(self.lidar_dict_valid)}\n")

        # --- 4.6 Update config file
        self._modify_available_obs_in_config()




    def _modify_available_obs_in_config(self):
        """ Update available observation stations in config file in experiment directory"""
        def _load_config(ymlpath:Path):
            """ Load config.yml file """
            with ymlpath.open("r") as file:
                return yaml.safe_load(file)
        def _save_config(ymlpath:Path, data):
            with open(ymlpath, 'w') as outfile:
                yaml.safe_dump(data, outfile, default_flow_style=False, sort_keys=False,)
        # --- Load config file
        config = _load_config(self.experiment_dir / "config.yml")
        # --- Modify config entires (config in src directory)
        config["ASSIMILATION"]["OBSERVATIONS"]["assimilation_stations"] = list(self.lidar_dict_assim)
        config["ASSIMILATION"]["OBSERVATIONS"]["validation_stations"]   = list(self.lidar_dict_valid)
        # --- Save Config file back
        _save_config(self.experiment_dir / "config.yml", config)



    def load_da_obs(self, tda_window:datetime, method:str, tstart_window:datetime|None=None) -> dict:
        """ Function selects correct times from dictionary of LiDARs/Tower that will be assimilated """

        # --- 1) Load observation dataset
        ds = xr.open_dataset(f"{self.path_assim_obs}/ds_obs_assim.nc")
        
        if "3d" in method:
            # -- 1) Select time 
            ds = ds.sel(time=tda_window, method="nearest", tolerance="10min")
            ds = ds.expand_dims(time=[tda_window])

        elif "4d" in method:
            if tstart_window is None:
                raise ValueError("For 4d application, start time of assim window must be specified")
            # -- 1) Select times over entire DA window
            ds = ds.sel(time=slice(tstart_window, tda_window))


        # --- 3) Populate observation dict
        observations = dict()                    
        for lidar in self.ctx.da_obs_names:
            if lidar not in list(self.lidar_dict_assim):
                print(f"WARNING --> no data found for station: {lidar}")
                continue
            # Create path for Obs
            ds_lidar = ds.sel(station=lidar)
            # -----------
            observations[lidar] = ds_lidar
        
        return observations



    def init_checkpoint_yml(self) -> None:
        """ Init check-point yml file """
        data = {
            "control_done": False,
            "assim_cyle_done": {"nr_cycle": 0, "t_cyc": None},
        }
        with open(self.checkpoint_file, "w") as f:
            yaml.safe_dump(data, f)

    def update_checkpoint(self, key: str, value):
        with open(self.checkpoint_file) as f:
            data = yaml.safe_load(f)
        data[key] = value
        with open(self.checkpoint_file, "w") as f:
            yaml.safe_dump(data, f)
            


    def __call__(self):


        ## ==========================================================================================================
        ## CHECKPOINT HANDLING
        ## ------------------------------------
        ## Set-Up a checkpoint tracker that tracks progress of data-assim and enables restarts
        if self.checkpoint_file.is_file():
            with open(self.checkpoint_file) as f:
                cfg = yaml.safe_load(f)
            control_done: bool    = cfg.get("control_done", False)
            assim_cyle_done: dict = cfg.get("assim_cyle_done", False)
        else:
            self.init_checkpoint_yml()
            control_done    = False
            assim_cyle_done = {"nr_cycle": 0, "t_cyc": None}

        ## READ checkpoint - data
        da_start_cyc = assim_cyle_done["nr_cycle"]
        t_da_start   = assim_cyle_done["t_cyc"]



        ## ==========================================================================================================
        ## --- 1) RUN CONTROL SIMULATIONS FOR ENTIRE PERIOED
        ## ----------------------------------------------------
        for idx, t_cyc in enumerate(self.asim_schedule):
            ctrl = ForwardOperator(
                context=self.ctx, 
                t_init=t_cyc,
                ensemble_nr=0, 
                save_additional_fields=False
                )
            
            # FORWARD Run control simulation
            if not control_done:
                print(f"Control Run time: {t_cyc.strftime('%Y/%m/%d/%H/%M')}")
                ctrl(dt_cycle=self.ctx.dt_cycle_da)
        
        if control_done:    
            print(f"Control Runs already done -- SKIP!")
        else:
            self.update_checkpoint("control_done", True)
        ## ==========================================================================================================



        ## ==========================================================================================================
        ## --- 2) Load and Clean observations (data-assimilation + validation)
        self.load_clean_obs()
        

        ## ==========================================================================================================
        ## --- 3) RUN ASSIMILATION LOOP
        ## -------------------------------------------
        for idx, t_cyc in enumerate(self.asim_schedule):

            ## ---- First time-step in assimilation schedule is at t0 --> No assim is done
            if idx==0:
                continue

            # --- CHECKPOINT UPDATE --- skip assim-step if it was already done ---
            if idx < da_start_cyc+1:
                print(f"Skip Assimilation Step {idx} at {t_cyc.strftime('%Y%m%d %H:%M')}")
                continue
            else:
                print(f"Assimialtion Step {idx}  at {t_cyc.strftime('%Y/%m/%d/%H/%M')}")
            
            # --- Get time of previous assim-step ---
            t_m1 = self.asim_schedule[idx-1]
    
            # --- Define save_weights path --- if weights should be saved
            if self.save_weights:
                weight_save_file = f"{self.weight_save_path}/letkf_weights_{t_cyc.strftime('%y%m%d%H%M')}.nc"
            else:
                weight_save_file = None




            # --- 3.2 FORWARD Run Members
            for i in range(1, self.ctx.n_members_tot + 1):

                forward = ForwardOperator(
                    context=self.ctx, 
                    ensemble_nr=i, 
                    t_init=t_m1, 
                    save_additional_fields=False)        

                # if idx == da_start_cyc+1:
                #     print(" - - -  SKIP forward run of members")
                # else:
                forward(dt_cycle=self.ctx.dt_cycle_da)

            
            # --- 4D LETKF checks --> If 4D, then load SimData and Obs. at all available observation times throuhout window
            assim_method = self.ctx.mode_4d_3d
            if "4d" in assim_method:
                print(f"-----------\n4D-LETKF\n-----------\n")
                ens_loader = EnsembleLoader(
                    nmembers=self.ctx.n_members_tot,
                    data_folder=self.ctx.da_ctrl_path, 
                    timestamp=t_cyc, 
                    )
                ds_prior_4d = ens_loader(fname_base="graspOutSimdata")
                ds_prior_4d = ds_prior_4d.resample(time=self.time_res_obs, label="right", closed="right").mean() 
                tstart_window = self.asim_schedule[idx-1]
            else:
                ds_prior_4d = None
                tstart_window = None


            # --- 3.3 Prepare Observations at current timestep t or during Assim_window
            print(f"Prepare Observations")
            obs_dict = self.load_da_obs(tda_window=t_cyc, method=assim_method, tstart_window=tstart_window)


            # --- 3.4 Perform ASSIMILATION STEP
            print(f"\nAssimilation step")
            assimilation = AssimilationOperator(
                context=self.ctx,
                t_assim=t_cyc,
                gpu=self.gpu
                )
            
            assimilation(obs_dict=obs_dict, do_assimilation=True, ds_prior_4d=ds_prior_4d, weight_save_path=weight_save_file)
            self.update_checkpoint("assim_cyle_done", dict(nr_cycle=idx, t_cyc=t_cyc.strftime("%Y%m%d %H:%M")))


        ## ==========================================================================================================
        print("\n\n\n\tDONE WITH ASSIMILATION -- START PREDICTION\n\n\n")
        
        
        ## --- 6) RUN PREDICTION 
        print(f"Control Run Predictions at: {self.ctx.t0_pred} for dtpred: {self.ctx.dt_pred_da} secs")
        ctrl = ForwardOperator(
            context=self.ctx, 
            ensemble_nr=0, 
            t_init=self.ctx.t0_pred,
            save_additional_fields=False, 
            )
        ctrl(dt_cycle=self.ctx.dt_pred_da, write_restart=False)

        # --- 5.1 FORWARD Run Members
        print(f"Start time Simulation at: {self.ctx.t0_pred} for dtpred: {self.ctx.dt_pred_da} secs")
        for i in range(1, self.ctx.n_members_tot + 1):
        
            forward = ForwardOperator(
                context=self.ctx, 
                ensemble_nr=i, 
                t_init=self.ctx.t0_pred, 
                save_additional_fields=False,)
            
            forward(dt_cycle=self.ctx.dt_pred_da, write_restart=False)
        ## ==========================================================================================================
