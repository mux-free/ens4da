#%%
%load_ext autoreload
%autoreload 2

#%%

from datetime import datetime, timedelta
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- Own modules
import ensemble4da.evaluation.data_processing.ens4da_loader as load_case
import ensemble4da.evaluation.plotting_func.spectral_plots as specplot
from utils.util import save_ds


fig_savedir = None
variable = "M"
zlev = 200



#%%
# --- LOAD DATA 
# ########################



def get_analysis_increment(ds_rsi, ds_rso, varname:str):
    da = (ds_rsi[varname+"_avg"] - ds_rso[varname+"_avg"])
    return da

#%%

dates = [
    "20250805_14",
]



expname_dict = {
    "wn"  : "wn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "rn"  : "rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "nmc" : "nmc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "era" : "era_ne20pm_Nx256dx2000",
    "bv"  : "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
}


#%%




for i, date in enumerate(dates):


    print(f"Case {i+1:3} of {len(dates)}  |    Date: {date}")

    # ====================================
    # ===  COMPUTE SPECTRA
    # ====================================

    ensgen_list = ['wn', 'rn', 'nmc', 'era', 'bv']
    load_hybrid=False # name of hybrid method

    tstamp = datetime.strptime(date, "%Y%m%d_%H")
    variable = "M"
    cutoff_time = tstamp + timedelta(minutes=210)

    load_spectra = False

    output = load_case.load_case_data_dfinnov(
        expnames=expname_dict,
        date_list=[date],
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
        datadict_fields, innov_dict, spectra_dict = output
    else:
        datadict_fields, innov_dict = output


    ensgen_dict = {}
    for key, value in datadict_fields.items():
        if key in ensgen_list:
            ensgen_dict[key] = value



    base_dir = f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/{date}"

    for method, exp_name in expname_dict.items():

        SAVE_DIR = Path(f"{base_dir}/{exp_name}/data_assim/run/output")
        varname="M"
        zlev=200
        
        
        ds_perts_rso = ensgen_dict[method]["ds_rso_pert"]
        if ds_perts_rso is not None:
            # Compute Spectra
            ds_spectra_enspert = specplot.compute_spectra(
                ds_perts_rso[varname], 
                varname=varname, 
                zlev=zlev, 
                skip_last_timestep=True)
            
            # Save spectra
            save_ds(ds_spectra_enspert, f"{SAVE_DIR}/spectra_ensemble_perturbation.nc")
        else:    
            print(f"\nNo EnsPert field found for date {date}\n")

        ds_rsi = ensgen_dict[method]["ds_rsi"]
        ds_rso = ensgen_dict[method]["ds_rso"]
        da_increment = get_analysis_increment(ds_rsi=ds_rsi, ds_rso=ds_rso, varname=varname)
        ds_spectra_analysis = specplot.compute_spectra(
            da_increment, 
            varname=varname, 
            zlev=zlev, 
            skip_last_timestep=True)

        # Save spectra
        save_ds(ds_spectra_analysis, f"{SAVE_DIR}/spectra_analysis_increment.nc")




#%%


for i, date in enumerate(dates):
    print(f"Case {i+1:3} of {len(dates)}  |    Date: {date}")

    fig_savedir = Path(f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/experiments/{date}")

    base_dir = f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/{date}"

    load_hybrid=False # name of hybrid method

    tstamp = datetime.strptime(date, "%Y%m%d_%H")
    variable = "M"
    cutoff_time = tstamp + timedelta(minutes=210)

    load_spectra = True

    output = load_case.load_case_data_dfinnov(
        date_list=[date],
        expnames=expname_dict,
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
    datadict_fields, innov_dict, spectra_dict = output

    specplot.plot_spectra_dataset(
        ds_spectra=spectra_dict[date]["increment"],
        premultiplied=True,
        pert_type="analysis_update",
        fig_savedir=fig_savedir)
