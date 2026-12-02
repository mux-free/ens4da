
import xarray as xr
import numpy as np
import os
import glob
from typing import Dict
from pathlib import Path

from dataclasses import dataclass
from scipy.stats import norm


# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ensemble4da.observations.simloader import load_data
from ensemble4da.observations.obs_operator import ObservationOperator
import ensemble4da.evaluation.plotting_func.spectral_plots as specplot
from utils.util import save_ds





def save_summary_ds(exp_name,                   # name of experiment
                    sim_folder,                 # e.g. "da_run"
                    base_dir,
                    xy_range=[None, None],     
                    z_range=(0, 500),
                    simdata=True,
                    restartin=True,
                    restartout=True,
                    predicted_obs=True,
                    ensemble_pert=True,
                    spectra_analysis=True,
                    spectra_enspert=True,
                    save_vars=["u","v","M","Thl"],
                    ):    
    """ 
    Given a directory with ensemble folders (e.g. /<HH>_m<ID>/), it load all members and calculates mean/std over them 
    for simdata (returns dims x,y,z,time) or restart files.

    """

    def calc_mean_std(ds):
        """ Helper function to calculate mean and standard deviation over ensemble members. Also returns cotnrol """
        # --- Define ensemble members and control
        ds_ctrl    = ds.sel(member=0)
        ds_ens     = ds.drop_sel(member=0)
        ds_summary = xr.Dataset()

        # --- Loop over all variables of interest and create mean + avg
        for var in save_vars:
            da_mean = ds_ens[var].mean(dim="member")
            da_std  = ds_ens[var].std(dim="member")
            ds_summary[var+"_avg"] = da_mean
            ds_summary[var+"_std"] = da_std
        return ds_summary, ds_ctrl


    def calc_ens_perts(ds):
        ds_ens = ds.drop_sel(member=0)
        ds_perts = xr.Dataset()
        for var in save_vars:
            da_mean = ds_ens[var].mean(dim="member")
            ds_perts[var] = ds_ens[var] - da_mean
        return ds_perts


    def set_xf_yf(ds, xvlas, yvals):
        ds["xf"] = xvlas
        ds["yf"] = yvals
        return ds


    def get_predobs(ds, base_dir, exp_name, ztop=400):
        """ Apply observation operator to field """
        # --- Load Observations
        obs_path = f"{base_dir}/{exp_name}/obs_data"
        ds_assim = xr.open_dataset(f"{obs_path}/assimilated/ds_obs_assim.nc")
        ds_valid = xr.open_dataset(f"{obs_path}/validation/ds_os_valid.nc")

        lidar_dict = dict()
        for stn in list(ds_assim.station.values):
            lidar_dict[str(stn)] = ds_assim.sel(station=stn)

        for stn in list(ds_valid.station.values):
            if stn=="L2FA1":
                continue
            lidar_dict[str(stn)] = ds_valid.sel(station=stn)

        # Variables that will be provided at observation-location
        variables = ["u","v","M"]
        # -- Apply ObsOp to get the model output at observation locations
        zs = ds.sel(zf=slice(None,ztop)).zf.values
        obsop = ObservationOperator(lidar_dict=lidar_dict, zf_range=zs, pred_vars=variables)
        ds_oo = obsop(ds)

        # --- Save dataset
        return ds_oo
     
    # ==================================================================================== 
    # LAOD DATA
    # ================

    # CREATE SAVE_PATH
    SAVE_DIR = Path(f"{base_dir}/{exp_name}/{sim_folder}/output")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    ## --- LOAD DATA
    basepath = base_dir + "/" + exp_name + "/" + sim_folder
    data_dict = load_data(
        exp_path=basepath,
        load_rsi=restartin,
        load_rso=restartout,
        load_simdata=simdata,
        load_control=True,
        domain_subset = dict(xy_iboundary=xy_range, z_range=z_range),
    )
    

    # -- Calc offsets, s.t. they can be added to restart files
    xvals = data_dict["simdata"]["xf"].values
    yvals = data_dict["simdata"]["yf"].values

    ## --- SimData summary
    if simdata:
        ds_sd = data_dict["simdata"]
        ds_sd_summary, ds_sd_ctrl = calc_mean_std(ds_sd)
        save_ds(ds_sd_ctrl,    f"{SAVE_DIR}/graspOutSimdata.control.nc")
        save_ds(ds_sd_summary, f"{SAVE_DIR}/graspOutSimdata.ensemble.nc")



    ## --- Calculate statistics
    if predicted_obs:
        ds_simdata = data_dict["simdata"]
        ds_rso = data_dict["restart_out"]
        ds_rsi = data_dict["restart_in"]
        
        # Adjust coordinates
        ds_rso = set_xf_yf(ds_rso, xvlas=xvals, yvals=yvals)
        ds_rsi = set_xf_yf(ds_rsi, xvlas=xvals, yvals=yvals)

        # Create PredObs
        ds_predobs_sd  = get_predobs(ds_simdata, base_dir, exp_name)
        ds_predobs_rso = get_predobs(ds_rso, base_dir, exp_name)
        ds_predobs_rsi = get_predobs(ds_rsi, base_dir, exp_name)
        # Save Datasets
        save_ds(ds_predobs_sd,  f"{SAVE_DIR}/graspOutSimdata.PredObs.nc")
        save_ds(ds_predobs_rso, f"{SAVE_DIR}/graspRestartOut.PredObs.nc")
        save_ds(ds_predobs_rsi, f"{SAVE_DIR}/graspRestartIn.PredObs.nc")
    

    ## --- Save Ensemble Perturbations (Member - EnsMean)
    if ensemble_pert:
        ds_rso = data_dict["restart_out"]
        ds_rsi = data_dict["restart_in"]
        # Adjust coordinates
        ds_rso = set_xf_yf(ds_rso, xvlas=xvals, yvals=yvals)
        ds_rsi = set_xf_yf(ds_rsi, xvlas=xvals, yvals=yvals)

        # Get ensemble perturbation      (time, xf, yf, zf, member)
        ds_perts_rso = calc_ens_perts(ds_rso)
        ds_perts_rsi = calc_ens_perts(ds_rsi)
        # Save
        save_ds(ds_perts_rso, f"{SAVE_DIR}/graspRestartOut.EnsPerts.nc")
        save_ds(ds_perts_rsi,  f"{SAVE_DIR}/graspRestartIn.EnsPerts.nc")





    if restartin:
        ds_rsi = data_dict["restart_in"]
        # --- Adjust coordinates
        ds_rsi = set_xf_yf(ds_rsi, xvlas=xvals, yvals=yvals)

        ds_rsi_ens, ds_rsi_ctrl = calc_mean_std(ds_rsi)
        save_ds(ds_rsi_ctrl, f"{SAVE_DIR}/graspRestartIn.control.nc")
        save_ds(ds_rsi_ens,  f"{SAVE_DIR}/graspRestartIn.ensemble.nc")

    if restartout:
        ds_rso = data_dict["restart_out"]
        # --- Adjust coords
        ds_rso = set_xf_yf(ds_rso, xvlas=xvals, yvals=yvals)
        ds_rso_ens, ds_rso_ctrl = calc_mean_std(ds_rso)
        save_ds(ds_rso_ctrl, f"{SAVE_DIR}/graspRestartOut.control.nc")
        save_ds(ds_rso_ens,  f"{SAVE_DIR}/graspRestartOut.ensemble.nc")





    # ====================================
    # ===  COMPUTE SPECTRA
    # ====================================

    def get_analysis_increment(ds_rsi, ds_rso, varname:str):
        da = (ds_rsi[varname+"_avg"] - ds_rso[varname+"_avg"])
        return da

    if ensemble_pert:
        if spectra_enspert:
            varname="M"
            zlev=200
            # Compute Spectra
            ds_perts_rso = xr.open_dataset(f"{SAVE_DIR}/graspRestartOut.EnsPerts.nc")
            da_spectra_enspert = specplot.compute_spectra(
                ds_perts_rso[varname], 
                varname=varname, 
                zlev=zlev, 
                skip_last_timestep=True)
            # Save spectra
            save_ds(da_spectra_enspert, f"{SAVE_DIR}/spectra_ensemble_perturbation.nc")
            
  
    if spectra_analysis:
        varname="M"
        zlev=200

        ds_rsi = xr.open_dataset(f"{SAVE_DIR}/graspRestartIn.ensemble.nc")
        ds_rso = xr.open_dataset(f"{SAVE_DIR}/graspRestartOut.ensemble.nc")

        da_increment = get_analysis_increment(ds_rsi, ds_rso, varname)
        da_spectra_analysis = specplot.compute_spectra(
            da_increment, 
            varname=varname, 
            zlev=zlev, 
            skip_last_timestep=True)
    
        # Save spectra
        save_ds(da_spectra_analysis, f"{SAVE_DIR}/spectra_analysis_increment.nc")





def cleanup_simdata(basedir, exp_name, sim_folder, fname_pattern:list|tuple):
    """ Remove Simdata files to save space """
    
    if not isinstance(fname_pattern, (list,tuple)):
        fname_pattern = [fname_pattern]

    for pattern in fname_pattern:
        exp_path = f"{basedir}/{exp_name}/{sim_folder}"
        file_list = sorted(glob.glob(f"{exp_path}/20*/**/{pattern}*.nc", recursive=True))
        for f in file_list:
            os.remove(f)



