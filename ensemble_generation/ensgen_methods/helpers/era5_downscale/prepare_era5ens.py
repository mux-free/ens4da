import os
import argparse
import xarray as xr
import pandas as pd

from pathlib import Path

# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from ensemble4da.ensemble_generation.ensgen_methods.helpers.era5_downscale.download_ens import process_era5_ensemble
import ensemble4da.ensemble_generation.ensgen_methods.helpers.era5_downscale.process_to_grasp as era2grasp 


def parse_t0(s: str) -> pd.Timestamp:
    """
    Accepts flexibel formats:
      - '2025-11-12 10:00'
      - '2025-11-12T10:00'
    """
    return pd.Timestamp(s)

def parse_dt(s: str) -> pd.Timedelta:
    """
    Accepts pandas datetime stuff:
      - '6h', '90m', '3600s'
    """
    return pd.to_timedelta(s)



def floor_to_3h(ts: pd.Timestamp) -> pd.Timestamp:
    # keep timezone if present
    base = ts.normalize()
    hour_block = (ts.hour // 3) * 3
    return base + pd.Timedelta(hours=hour_block)

def ceil_to_3h(ts: pd.Timestamp) -> pd.Timestamp:
    f = floor_to_3h(ts)
    return f if f == ts else f + pd.Timedelta(hours=3)

def era3h_window(t0: pd.Timestamp, dt: pd.Timedelta):
    """
    Returns (start_era, end_era) such that:
      start_era = the 3h step AT or  BEFORE t0
      end_era   = the 3h step At or AFTER (t0 + dt)
    """
    prev3 = floor_to_3h(t0)
    t_end = t0 + dt
    next3 = ceil_to_3h(t_end)
    return prev3, next3

def build_era3h_list(t0_str: str, dt_str: str):
    t0 = parse_t0(t0_str)
    dt = parse_dt(dt_str)
    start_era, end_era = era3h_window(t0, dt)
    date_list = list(pd.date_range(start=start_era, end=end_era, freq="3h"))
    return date_list



def check_data_availability(t0_datetime, dt_datetime, data_dir="/home/maxf/projects/REFORM/data/era5/era5_ensemble/netcdf"):
    # --- Get a list of date-hours where era5 data is needed

    print("Spin-up start: ", parse_t0(t0_datetime))
    print("Spin-up end:   ", parse_t0(t0_datetime)+parse_dt(dt_datetime))
    
    # --- 1) Retrieve a lsit with all ERA5-Ens timesteps needed (3hourly)  
    dates_all = build_era3h_list(t0_datetime,dt_datetime)
    
    # --- 2) Check whether dates are avaialble or need to be downloaded
    dates_needed, dates_found = [], []
    for date in dates_all:
        yyyy,mm,dd,hh = date.year, str(date.month).zfill(2), str(date.day).zfill(2), str(date.hour).zfill(2)
        # If this file exists, no need to download it anymore
        file_to_check = f"{data_dir}/{yyyy}/{mm}/P{yyyy}{mm}{dd}_{hh}.nc"
        if os.path.isfile(file_to_check):
            dates_found.append(date)
        else:
            dates_needed.append(date)

    return dates_needed, dates_found


def download_missing_data(dates_needed):
    """ Download missing ERA5Ens files. Input is a list of list of [[yyyy-mm-dd, HH:MM:SS], ...]"""
    datehours = [str(date).split(" ") for date in dates_needed]
    process_era5_ensemble(datehours)




def main(graspInNWP, folder_era5, t0, dt, era5ens_dir, plusminus_pert):

    # --- 1) Check data availability
    dates_needed, dates_found = check_data_availability(t0, dt)
    if len(dates_needed)>0:
        print(f"Missing dates are: {dates_needed}\n\tStart download\n")
        download_missing_data(dates_needed)
        dates_needed, dates_found = check_data_availability(t0, dt)
        assert len(dates_needed)==0, f"FAILED to download all data, dates still needed are: {dates_needed}"
    else:
        print("All ERA5-Ensembles downloaded")

    # --- 2) Load ERA5 Ensemble on lat/lon grid (not interpolated to GRASP)
    flist_eraens = []
    for datehour in dates_found:
        date, hourminute = str(datehour).split(" ")
        hour = hourminute[0:2]
        yyyy,mm,dd = date.split("-")
        flist_eraens.append(f"{era5ens_dir}/{yyyy}/{mm}/P{yyyy}{mm}{dd}_{hour}.nc")
    ds_era = xr.open_mfdataset(flist_eraens, combine='nested', concat_dim="time")
    

    
    # --- 3) Load graspInNWP that serves as a template for ERA5 files
    ds_grasp = xr.open_dataset(graspInNWP)
    
    # --- 4) Process ERA5-Ens to grasp coordinates
    ds_era_int = era2grasp.interpolate_era5ens_to_grasp(ds_ens=ds_era, graspInNWP=ds_grasp, z_coord="agl")
    
    # --- 5) Create an ensemble by adding era5ens perturbation to graspInNWP
    grasp_ens = era2grasp.add_ensemble_pertubation_to_grasp(ds_era_int, ds_grasp, plusminus_pert=plusminus_pert)
    
    # --- 6) Save list of ensemble-members
    for idx,ds in enumerate(grasp_ens):
        ds.to_netcdf(f"{folder_era5}/graspInNWP_m{str(idx+1).zfill(2)}.nc")






if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graspInNWP",  required=True, help="File-path to control NWP-file, ends with: graspInNWP.000.nc")
    ap.add_argument("--folder_era5", required=True, help="Filepath where and how outputfile gets saved (endswith .nc)")
    ap.add_argument("--t0",          required=True, help="First timestep when ERA5-Ens should be ready. String of date (e.g. YYYY/MM/DD)")
    ap.add_argument("--dt",          required=True, help="Time duration how long ERA5-Ens are needed (e.g. '10800s')")
    ap.add_argument("--era5ens_dir", required=True, help="Base-dir where ERA5-Ens are saved")
    ap.add_argument("--zcoord", default="agl", help="If ERA5-Ens is interpolated based of above-ground-level (agl) or above-sea-level (asl)")

    ap.add_argument("--add_negpert", action="store_true", help="Double ensemble size by adding negative perturbation")

    args = ap.parse_args()
    
    graspInNWP=args.graspInNWP
    folder_era5=args.folder_era5
    t0=args.t0
    dt=args.dt
    era5ens_dir=args.era5ens_dir
    plusminus_pert=args.add_negpert



    # Call main function
    main(
        graspInNWP=graspInNWP,
        folder_era5=folder_era5,
        t0=t0,
        dt=dt,
        era5ens_dir=era5ens_dir,
        plusminus_pert=plusminus_pert
        )

