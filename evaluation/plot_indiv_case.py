#%%

from datetime import datetime, timedelta
import matplotlib.pyplot as plt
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

import ensemble4da.evaluation.spinup_eval as spinup


#%%

color_exp_dict = {
    "wn": "cyan",
    "rn": "tab:red",
    "nmc": "tab:orange",
    "bv": "tab:blue",
    "era": "tab:purple",
    "ctrl": "k"
}

EXP_NAME_WN  = "wn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
EXP_NAME_RN  = "rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
EXP_NAME_NMC = "nmc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
EXP_NAME_ERA = "era_ne20pm_Nx256dx2000"
EXP_NAME_BV  = "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
expnames: dict = dict(
    wn=EXP_NAME_WN,
    rn=EXP_NAME_RN,
    nmc=EXP_NAME_NMC,
    era=EXP_NAME_ERA,
    bv=EXP_NAME_BV
    )




def plot_case(tstamp:datetime):


    date = tstamp.strftime("%Y%m%d_%H")
    

    ########          LOAD SIMULATION DATA           ############
    #############################################################
    time_folder = tstamp.strftime('%Y%m%d_%H')

    fig_savedir = Path(f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/experiments/{time_folder}")
    fig_savedir.mkdir(parents=True, exist_ok=True)



    variable = "M"
    ensgen_list = ['wn', 'rn', 'nmc', 'era', 'bv']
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


    datadict_valid, innov_dict_valid = load_case.load_case_data_dfinnov(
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

    datadict_assim, innov_dict_assim = load_case.load_case_data_dfinnov(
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



    ensgen_dict = {}
    for key, value in datadict_fields.items():
        if key in ensgen_list:
            ensgen_dict[key] = value

    ds_lidar_assim = datadict_fields["obs_assim"]
    ds_lidar_valid = datadict_fields["obs_valid"]
    assim_lidars = ds_lidar_assim.station.values
    valid_lidars = ds_lidar_valid.station.values






    ##################################################
    ###               START PLOTTING               ###
    ##################################################

    keys_to_drop = {"obs_assim", "obs_valid"}
    datadict_exp = {k: v for k, v in ensgen_dict.items() if k not in keys_to_drop}


    ## *********** Investigate Analyisis Updates  |  Ensemble Spread  |  I.C. perturbaiton  for all cycles
    zlev = 200


    ## ----------------------------------
    ## PLOTTING
    varname="M"
    geoplot.plot_ensemble_stats_on_geomap(
        datadict_exp, "analysis_update", varname, fig_savedir=fig_savedir, zlev=zlev,
        assim_lidars=assim_lidars, valid_lidars=valid_lidars, 
        contour=None)
    plt.close()
    geoplot.plot_ensemble_stats_on_geomap(
        datadict_exp, "ens_spread", varname, fig_savedir=fig_savedir, zlev=zlev,
        assim_lidars=assim_lidars, valid_lidars=valid_lidars)
    plt.close()
    
    #### -------- PLOT RMSE
    ####################################

    time_mode = "absolute"

    rmse_dict_assim = fc.calc_rmse(innov_dict_assim, time_axis=time_mode, z_lev="all", station="all")
    rmse_dict_valid = fc.calc_rmse(innov_dict_valid, time_axis=time_mode, z_lev="all", station="all")


    rmse_dicts = {"Assimilation Data": rmse_dict_assim, "Validation Data": rmse_dict_valid}

    metric_plot.plot_timeseries_metric(
            metric_dict=rmse_dicts,
            metric_name="rmse",
            time_axis=time_mode,
            color_exp_dict=color_exp_dict,
            plot_spread=True,
            fig_savedir=fig_savedir)
    plt.close()

    ## Per Station Skill
    ## ------------------
    assim_valid_dict = [innov_dict_assim, innov_dict_valid]
    fc.get_error_barplot(assim_valid_dict, by="obs_station", savefig_dir=None)
    plt.close()


    #### -------- PLOT CRPS
    ####################################
    crps_dict_assim = fc.calc_crps(innov_dict_assim, time_axis=time_mode, z_lev="all", station="all")
    crps_dict_valid = fc.calc_crps(innov_dict_valid, time_axis=time_mode, z_lev="all", station="all")

    crps_dicts = {"Assimilation Data": crps_dict_assim, "Validation Data": crps_dict_valid}


    metric_plot.plot_timeseries_metric(
            metric_dict=crps_dicts,
            metric_name="crps",
            time_axis=time_mode,
            color_exp_dict=color_exp_dict,
            plot_spread=False,
            ymin=None, # type: ignore
            fig_savedir=fig_savedir)
    plt.close()


    #### -------- PLOT Talagrand Hist
    ####################################
    rank_dict_assim = fc.calc_rankhistogram_for_ensgen(innov_dict_assim, tmax_begin=6, tmin_end=12, nbins=21)
    rank_dict_valid = fc.calc_rankhistogram_for_ensgen(innov_dict_valid, tmax_begin=6, tmin_end=12, nbins=21)


    metric_plot.plot_talagrand_hist(rank_dict_valid, fig_savedir=fig_savedir, log_yscale=True, savename="Talagrand_assim")
    metric_plot.plot_talagrand_hist(rank_dict_assim, fig_savedir=fig_savedir, log_yscale=True, savename="Talagrand_valid")
    plt.close()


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
        fig_savedir=fig_savedir
    )


    # ## -------- PLOT Spectra
    # ## ----------------------------------------
    # if load_spectra:
    #     specplot.plot_spectra_dataset(
    #         ds_spectra=spectra_dict[date]["increment"],
    #         premultiplied=True,
    #         pert_type="analysis_update",
    #         color_exp_dict=color_exp_dict,
    #         fig_savedir=fig_savedir)


    #     if ensgen_dict["bv"]["ds_rso_pert"] is not None:
    #         specplot.plot_spectra_dataset(
    #             ds_spectra=spectra_dict[date]["enspert"],
    #             premultiplied=True,
    #             pert_type="ensemble_perturbation",
    #             color_exp_dict=color_exp_dict,
    #             fig_savedir=fig_savedir)

    #     plt.close()
    

    ## --- PLOT Horizontal Correlation
    ## ----------------------------------------

    if ensgen_dict["bv"]["ds_rso_pert"] is not None:

        specplot.plot_horizontal_correlation(
            dict_of_methods=ensgen_dict,
            ensemble_pert_key="ds_rso_pert",
            variable="M",
            fig_savedir=fig_savedir)
        plt.close()

    ####   GEO-PLOTS
    ## ------------------------
    geoplot.annimate_case(
            case_dict=ensgen_dict,
            assim_lidar=assim_lidars,
            valid_lidar=valid_lidars, 
            zlev=200, 
            ms_per_frame=300,
            fig_savedir=fig_savedir,
    )
    plt.close()


    ## --- SYNOP-PLOTS
    ## ----------------------------------------
    geoplot.plot_synop(tstamp, fig_savedir=fig_savedir)
    plt.close()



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
    plt.close()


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
    plt.close()




    # --- Spin-Up Plots
    # ------------------

    # -- Additive Noise (NMC, RN, WN)
    for meth in ["wn","rn","nmc"]:
        fig_savedir_add = fig_savedir / "ensgen" / meth
        fig_savedir_add.mkdir(parents=True, exist_ok=True)
        spinup.plot_spinup_addative_noise(date, pre_multiplied=True, method=meth, fig_savedir=fig_savedir_add)
    
    # -- Dynamic Noise (BV)
    fig_savedir_bv = fig_savedir / "ensgen" / "bv"
    fig_savedir_bv.mkdir(parents=True, exist_ok=True)
    spinup.plot_spinup_breeding(date, pre_multiplied=True, fig_savedir=fig_savedir_bv)

    # -- Era5Ensemble
    fig_savedir_era = fig_savedir / "ensgen" / "era"
    fig_savedir_era.mkdir(parents=True, exist_ok=True)
    spinup.plot_spinup_eraens(date=date, pre_multiplied=True, zlev=300, fig_savedir=fig_savedir_era)



if __name__=="__main__":
    date = "20250509_16"
    
    datedt = datetime.strptime(date, "%Y%m%d_%H")
    plot_case(datedt)




