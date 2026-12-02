#%%
%load_ext autoreload
%autoreload 2

#%%
import numpy as np
import xarray as xr
import pandas as pd
from datetime import datetime, timedelta

import plotly.express as px

# Plottig
import matplotlib.pyplot as plt

from pathlib import Path
# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- Own modules
import ensemble4da.evaluation.data_processing.ens4da_loader as load_case

import ensemble4da.evaluation.metrics.forecast_scores as fc
import ensemble4da.evaluation.metrics.innovation_diagnostics as innov_diag

import ensemble4da.evaluation.plotting_func.taylor_diag as taylor
import ensemble4da.evaluation.plotting_func.metric_plots as metric_plot
import ensemble4da.evaluation.plotting_func.plot_innov_stats as innov_plot
import ensemble4da.evaluation.plotting_func.spectral_plots as specplot

from ensemble4da.plot_fct.plot_style import apply_style
apply_style()

#%%

"""
NOTE for replicators of results in this study:

    - This is the main script that produces figures for all_cases

    - Download the dictionaries of the predicted-observations + observations at assimilation 
    (innov_dict_assim) and  (innov_dict_valid) locations, which can be found in the 4TU repository 
    in the all_cases zip-file that contains two dictionaries of pandas.Dataframes 
    
    - For further detail see README_allcases.md in aforementioned zip file

    - TODO (see below): Specify data_dir, where you save the downloaded dataframes.pkl.gz files

"""

ARE_YOU_REPLICATOR = True



if not ARE_YOU_REPLICATOR:

    base_dir_exp = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments")
    # --- LOAD ALL DATES
    with open(base_dir_exp / "date_list.txt", encoding="utf-8") as f:
        dates = f.read().splitlines()

else:
    # TODO: Link directory where data (.pkl.gz) is stored
    data_dir = "."  





#%%

color_exp_dict = {
    "wn": "cyan",
    "rn": "tab:red",
    "nmc": "tab:orange",
    "bv": "tab:blue",
    "era": "tab:purple",
    "ctrl": "k"
}
color_exp_dict = {
    "wn": "#ffae42",    # orange yellow
    "rn": "#CF1601",    # spectrum red
    "nmc": "#808000",   # olive
    "bv": "#0000FF",    # blue
    "era": "#9c52f2",   # aconite violet
    "ctrl": "k",
}

title_ensgen_dict = {
    "wn":   "WhiteNoise",
    "rn":   "RedNoise",
    "nmc":  "NMC",
    "bv":   "Breeding",
    "era":  "ERA5Ens",
    "ctrl": "CTRL",
    "hybrid": "NMC_BV"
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

fig_savedir = Path(f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/experiments/all_experiments")
fig_savedir.mkdir(parents=True, exist_ok=True)
fig_savedir_ranking = fig_savedir / "ranking"
fig_savedir_ranking.mkdir(parents=True, exist_ok=True)

CUTOFF_TIDX = -3
variable = "M"
zlev = 200


#%%
# --- LOAD DATA 
# ########################
dates = [
    "20250110_10",
    "20250112_14",
    "20250125_00",
    "20250128_06",
    "20250128_17",
    "20250201_11",
    "20250210_20",
    "20250218_09",
    "20250221_20", 
    "20250223_05",
    "20250301_13",
    "20250310_23",
    "20250316_02",
    "20250327_19",
    "20250401_18",
    "20250402_23",
    "20250403_02",
    "20250405_20",
    "20250413_00",
    "20250509_16",
    "20250511_15",
    "20250512_09",
    "20250513_14",
    "20250528_07",
    "20250608_10",
    "20250610_16",
    "20250610_23",
    "20250618_06",
    "20250624_10",
    "20250627_08",
    "20250706_23",
    "20250709_11",
    "20250717_03",
    # "20250722_10",
    "20250724_02",
    "20250727_22",
    "20250801_00", 
    "20250805_14",
    "20250809_12",
    # "20250822_20",
    "20250823_04",
    "20250824_21",
    "20250901_23",
    "20250910_05",
    "20250913_08", # --- All methods became unstable
    "20250913_22",
    "20250915_17",
    "20251003_01",
    "20251003_06",
    "20251024_07",
    "20251028_15",
    "20251029_17",  # --- All methods became unstable --> Weird case
    "20251118_20",
    "20251119_08", # --- All methods became unstable
    "20251105_12",
    "20251127_11",
    "20251121_12",   
    "20251201_15",
    "20251204_21",
    "20251213_04",
    "20251229_23",
    "20251231_02",
    ]


# --- currently running

ensgen_list = ['wn', 'rn', 'nmc', 'era', 'bv']
cutoff_time = timedelta(minutes=210)


output = load_case.load_case_data_dfinnov(
    date_list=dates,
    expnames=expnames,
    variable=variable,
    obs_type=None,
    adjust_coords_for_rs=False,
    cutoff_time=cutoff_time,
    load_simdata_field=False,
    load_predobs=True,
    load_restart_fields=False,
    load_ens_perts=False,
    x_slice=slice(64, 192),
    y_slice=slice(76, 204),
    z_slice=slice(0,23),
    load_spectra=True,
    calc_innov=False

    )


datadict_fields, _, spectra_dict = output


#%%



if not ARE_YOU_REPLICATOR:

    datadict_valid, innov_dict_valid = load_case.load_case_data_dfinnov(
        date_list=dates,
        expnames=expnames,
        variable=variable,
        obs_type="obs_valid",
        round_predobs_to="10min",
        load_control=True,
        control_method="rn",
        cutoff_time=cutoff_time,
        load_simdata_field=False,
        load_predobs=True,
        load_restart_fields=False,
        load_ens_perts=False,
        x_slice=slice(64, 192),
        y_slice=slice(76, 204),
        z_slice=slice(0,23),
        load_spectra=False
    )

    datadict_assim, innov_dict_assim = load_case.load_case_data_dfinnov(
        date_list=dates,
        expnames=expnames,
        variable=variable,
        obs_type="obs_assim",
        round_predobs_to="10min",
        load_control=True,
        control_method="rn",
        cutoff_time=cutoff_time,
        load_simdata_field=False,
        load_predobs=True,
        load_restart_fields=True,
        load_ens_perts=False,
        x_slice=slice(64, 192),
        y_slice=slice(76, 204),
        z_slice=slice(0,23),
        load_spectra=False
    )

else:
    """
    NOTE:  datadict_valid and datadict_assim are NOT provided, as these fields are not necessary for reprodcuing the results
    """

    # Load all DataFrames
    innov_dict_assim = pd.read_pickle(f"{data_dir}/predobs_assim.pkl.gz")
    innov_dict_valid = pd.read_pickle(f"{data_dir}/predobs_valid.pkl.gz")



#%%
## Innovations
# ----------

#d = yv - ybar  # (p,)

y_obs = innov_dict_assim["rn"]["y"]
Hx_bar = innov_dict_assim["rn"]["Hxf_bar"]


dict_innov = {}

for method in ensgen_list:
    innov_dict_assim[method]["inov"] = innov_dict_assim[method]["Hxf_bar"] - innov_dict_assim[method]["y"]
    innov = innov_dict_assim[method].groupby("assim_step")[["inov"]].apply(lambda x: np.sqrt(np.mean(x**2)))
    dict_innov[method] = innov

#%%

for m, data in dict_innov.items():
    data.plot(label=m)
plt.legend()

# d = y_obs.values - Hx_bar.values

# plt.hist(d, bins=100, log=True, density=True, histtype="step");
# plt.xlabel("Innovations")

# from scipy.stats import norm
# x = np.linspace(-10, 10, 500)
# normal_pdf = norm.pdf(x)
# plt.plot(x, normal_pdf, "k-", linewidth=1)
# plt.ylim(1e-4,None)




#%%

# ##################
# # Make a figure about assimilation update of the methods total assim update
# # || X^a - X^f ||^2_2
# ##################

# dict_da_work = {}

# for m in ensgen_list:
#     print(f"\n\n{m}")
#     val_list = []
#     for date in dates:
#         if date=="20250724_02":
#             continue
#         print(date)
#         da_in = datadict_assim[date][m]["ds_rsi"]["M_avg"]
#         da_out = datadict_assim[date][m]["ds_rso"]["M_avg"]
#         da_work = (da_out - da_in)**2
#         val_list.append(da_work.mean(dim=["xf","yf","zf"]).values)
#     dawork = np.asarray(val_list)
#     dict_da_work[m] = dawork.mean(axis=0)

# for m, data in dict_da_work.items():
#     plt.plot(np.arange(1,7), data, label=title_ensgen_dict[m], color=color_exp_dict[m])

# plt.ylabel("$||\mathbf{X}^a - \mathbf{X}^f ||^2_2$")
# plt.xlabel("Assim Cycle$")
# plt.legend()
# # ----------------------------------------

#%%


# Save Datasets for 4TU portal

base_savedir = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/data_folder"


# Save all DataFrames
pd.to_pickle(innov_dict_assim, f"{base_savedir}/all_cases/predobs_assim.pkl.gz")
pd.to_pickle(innov_dict_valid, f"{base_savedir}/all_cases/predobs_valid.pkl.gz")


# %%

#%%
#### -------- PLOT SPECTRA
####################################


specplot.plot_avg_spectra_ds(
    spectra_dict=spectra_dict,
    premultiplied=True,
    methods=["wn","rn","nmc","era","bv"],
    filename= None,
    figsize_per_panel= (6.0, 5.0),
    plot_spread=True,
    time_collapse="mean", #1
    fig_savedir=fig_savedir,
)



#%%
mid_stations = ["HKZA", "HKZB"]
valid_innov_mid = {}
for key, item in innov_dict_valid.items():
    mask = item["obs_station"].isin(mid_stations)
    df = item[mask]
    valid_innov_mid[key] = df



mid_stations = ["BSA", "HKWA"]
valid_innov_da = {}
for key, item in innov_dict_valid.items():
    mask = item["obs_station"].isin(mid_stations)
    df = item[mask]
    valid_innov_da[key] = df





#%%
### ----   PLOT RMSE  ----
### -----------------------

time_mode = "relative"

rmse_dict_assim = fc.calc_rmse(innov_dict_assim, time_axis=time_mode, z_lev="all", station="all")
rmse_dict_valid = fc.calc_rmse(innov_dict_valid, time_axis=time_mode, z_lev="all", station="all") #valid_innov_mid


rmse_dicts = {"Assimilation Data": rmse_dict_assim, "Validation Data": rmse_dict_valid}

metric_plot.plot_timeseries_metric(
        metric_dict=rmse_dicts,
        metric_name="rmse",
        color_exp_dict=color_exp_dict,
        show_avg_metric=False,
        time_axis=time_mode,
        plot_spread=True,
        ymax=2.8,
        fig_savedir=fig_savedir)



#%%
### ----   PLOT CRPS  ----
### ----------------------

crps_dict_assim = fc.calc_crps(innov_dict_assim, time_axis=time_mode, z_lev="all", station="all")
crps_dict_valid = fc.calc_crps(innov_dict_valid, time_axis=time_mode, z_lev="all", station="all")  #innov_dict_valid   |   valid_innov_mid  |  valid_innov_da

crps_dicts = {"Assimilation Data": crps_dict_assim, "Validation Data": crps_dict_valid}


metric_plot.plot_timeseries_metric(
        metric_dict=crps_dicts,
        metric_name="crps",
        color_exp_dict=color_exp_dict,
        time_axis=time_mode,
        show_avg_metric=False,
        plot_spread=False,
        ymin=0.4,
        ymax=1.75,
        fig_savedir=fig_savedir)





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

#%%
fig_chi, ax_chi, fig_hist, axs = innov_plot.plot_innov_diagnostics(
    res,
    z_bins=61,
    ylim_hist=2e-4,
    hist_logsclae=True,
    fig_savedir=fig_savedir,
    color_exp_dict=color_exp_dict,
    xlim=10,
    show_innov=True
)



#%%

# Errors at Cabauw

rmse_cbw = fc.calc_rmse(innov_dict_assim, time_axis=time_mode, z_lev="all", station="CBW")
crps_cbw = fc.calc_crps(innov_dict_assim, time_axis=time_mode, z_lev="all", station="CBW")

rmse_dicts = {"RMSE CBW": rmse_cbw, "CRPS CBW": crps_cbw}

metric_plot.plot_timeseries_metric(
        metric_dict=rmse_dicts,
        metric_name="rmse | crps",
        color_exp_dict=color_exp_dict,
        time_axis=time_mode,
        plot_spread=True,
        fig_savedir=fig_savedir)




#%%

# Taylor Diagram
# ------------------
fig = taylor.plot_taylor_all_models(
    innov_dict_assim, 
    innov_dict_valid,
    color_exp_dict, 
    srange_bounds=None, #[0.9,1.1],
    fig_savedir=fig_savedir, ms=3,)




#%%
# Talagrand Rank-Histograms
# --------------------------
# rank_dict_assim = fc.calc_rankhistogram_for_ensgen(innov_dict_assim, tmax_begin=6, tmin_end=12, nbins=21)
# rank_dict_valid = fc.calc_rankhistogram_for_ensgen(innov_dict_valid, tmax_begin=6, tmin_end=12, nbins=21)

rank_assim = fc.calc_rankhistogram_for_ensgen(innov_dict_assim, nbins=21)
rank_valid = fc.calc_rankhistogram_for_ensgen(innov_dict_valid, nbins=21)

metric_plot.plot_talagrand_hist(rank_assim, fig_savedir=fig_savedir, log_yscale=True, savename="Talagrand_assim")
metric_plot.plot_talagrand_hist(rank_valid, fig_savedir=fig_savedir, log_yscale=True, savename="Talagrand_valid")



#%%

## --- Obs VS Preds Scatter plot
## ----------------------------------------
def plot_obs_pred_scatter(df_innov, fig_savedir, mode):
    fig, axs = plt.subplots(ncols=3, nrows=2, figsize=(14, 8))

    for i, (key, dfinnov) in enumerate(df_innov.items()):
        ax = axs.flatten()[i]
        ax, nr_samples = metric_plot.plot_pred_vs_truth(dfinnov, ax, ensgen_key=key)

        if i%3==0:
            ax.set_ylabel("Predicted Wind [m/s]")
        if i >=3:
            ax.set_xlabel("Observed Wind [m/s]")
        
        # ax.set_title(f"{title_ensgen_dict[key]}  |  Nr. Samples: {nr_samples}", y=1.3)
        ax.set_title(f"{title_ensgen_dict[key]}", y=1.3)
        ax.grid(True, alpha=0.25)
    fig.tight_layout()

    if fig_savedir is not None:
        fig.savefig(f"{fig_savedir}/obs_pred_scatter_{mode}.png", dpi=100)


plot_obs_pred_scatter(innov_dict_valid, fig_savedir, "valid")
plot_obs_pred_scatter(innov_dict_assim, fig_savedir, "assim")



#%%

## Per Station Skill
## ------------------
assim_valid_dict = [innov_dict_assim, innov_dict_valid]
fc.get_error_barplot(assim_valid_dict, by="obs_station", savefig_dir=fig_savedir)




# %%
## =================================================================================================
## Spread Skill relation
# -----------------------
fig_savedir_ss = fig_savedir / "spread_skill"
fig_savedir_ss.mkdir(parents=True, exist_ok=True)
# -----------------------


def spread_skill_summary(df, spread_col="Hxf_std", mean_col="Hxf_bar", obs_col="y"):
    data = df[[spread_col, mean_col, obs_col]].copy()
    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    err = data[mean_col] - data[obs_col]
    rmse = np.sqrt(np.mean(err**2))
    mean_spread = data[spread_col].mean()
    mae = np.mean(np.abs(err))
    corr = np.corrcoef(data[spread_col], np.abs(err))[0, 1]

    return pd.Series({
        "n": len(data),
        "mean_spread": mean_spread,
        "rmse": rmse,
        "mae": mae,
        "spread_skill_ratio": mean_spread / rmse if rmse != 0 else np.nan,
        "corr_spread_abs_err": corr
    })



def compute_spread_skill_bins(
    df,
    spread_col="Hxf_std",
    mean_col="Hxf_bar",
    obs_col="y",
    n_bins=10,
    binning="quantile"
):
    """
    Compute binned spread-skill statistics.

    Returns a dataframe with one row per spread bin:
      - spread_mean
      - rmse
      - mae
      - count
      - spread_min
      - spread_max
    """

    data = df[[spread_col, mean_col, obs_col]].copy()
    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    data["err"] = data[mean_col] - data[obs_col]
    data["abs_err"] = data["err"].abs()
    data["sq_err"] = data["err"] ** 2

    # guard against pathological cases
    if len(data) == 0:
        return pd.DataFrame()

    if binning == "quantile":
        # equally populated bins
        data["spread_bin"] = pd.qcut(
            data[spread_col],
            q=n_bins,
            duplicates="drop"
        )
    elif binning == "uniform":
        data["spread_bin"] = pd.cut(
            data[spread_col],
            bins=n_bins
        )
    else:
        raise ValueError("binning must be 'quantile' or 'uniform'")

    out = (
        data.groupby("spread_bin", observed=True)
        .agg(
            spread_mean=(spread_col, "mean"),
            spread_min=(spread_col, "min"),
            spread_max=(spread_col, "max"),
            rmse=("sq_err", lambda x: np.sqrt(np.mean(x))),
            mae=("abs_err", "mean"),
            count=("err", "size")
        )
        .reset_index(drop=True)
        .sort_values("spread_mean")
    )

    return out

def plot_spread_skill(innov_dict, binning, n_bins, fig_savedir):
    
    fig, ax = plt.subplots(figsize=(5,5))
    all_stats = {}

    for method, df in innov_dict.items():
        stats = compute_spread_skill_bins(df, n_bins=n_bins, binning=binning)
        all_stats[method] = stats
        ax.plot(stats["spread_mean"], stats["rmse"], marker="o", label=method, color=color_exp_dict[method])

    maxval = max(
        max(stats["spread_mean"].max(), stats["rmse"].max())
        for stats in all_stats.values()
    )


    if binning=="quantile":
        ax.set_title(f"Spread-skill relation (bins: {binning} |  nbins: {n_bins})")
    elif binning=="uniform":
        ax.set_title(f"Spread-skill relation (bins: {binning} |  nbins: {n_bins})")
    else:
        raise ValueError(binning)

    ax.plot([0, maxval], [0, maxval], linestyle="--")
    ax.set_xlabel("Mean EnsSpread per bin")
    ax.set_ylabel("RMSE of EnsMean per bin")
    ax.legend()
    ax.grid(True, alpha=0.3)


    if fig_savedir is not None:
        fig.savefig(f"{fig_savedir}/spread_skill_bins_{binning}.png", dpi=200)

    plt.show()



def plot_spread_skill_by_assim_step(
    innov_dict,
    n_bins,
    binning="quantile",
    fig_savedir:None|Path=None
):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharex=False, sharey=False)
    axes = axes.ravel()

    for step in range(1, 7):
        ax = axes[step - 1]

        step_max = 0

        for method, df in innov_dict.items():
            df_step = df[df["assim_step"] == step].copy()
            stats = compute_spread_skill_bins(df_step, n_bins=n_bins, binning=binning)

            if len(stats) == 0:
                continue

            ax.plot(stats["spread_mean"], stats["rmse"], marker="o", label=method, color=color_exp_dict[method])
            step_max = max(step_max, stats["spread_mean"].max(), stats["rmse"].max())

        ax.plot([0, step_max], [0, step_max], linestyle="--", color=color_exp_dict[method])
        ax.set_title(f"Assim step {step}")
        ax.set_xlabel("Mean spread")
        ax.set_ylabel("RMSE")
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels,bbox_to_anchor=(.66, 1), ncol=len(innov_dict))
    fig.suptitle("Spread-skill by assimilation step", y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 1])

    if fig_savedir is not None:
        fig.savefig(f"{fig_savedir}/spread_skill_DAsteps_{binning}.png", dpi=200)
    plt.show()



innov_dict = {
    "wn": innov_dict_valid["wn"],
    "rn": innov_dict_valid["rn"],
    "nmc": innov_dict_valid["nmc"],
    "era": innov_dict_valid["era"],
    "bv": innov_dict_valid["bv"],
}
plot_spread_skill(innov_dict, binning="quantile", n_bins=5, fig_savedir=fig_savedir_ss)
plot_spread_skill_by_assim_step(innov_dict, n_bins=5, binning="quantile", fig_savedir=fig_savedir_ss)




summary_table = pd.DataFrame({
    method: spread_skill_summary(df)
    for method, df in innov_dict.items()
}).T

print(summary_table)







#%%


# IDEA:
# - Measure how many times given ensgen method has best score (rmse / crps)

metric = "RMSE"
metric = "CRPS"
metric = metric.upper()

if metric=="CRPS":
    df_metric = fc.get_metrics_per_method(innov_dict_valid, z_lev="all", station="all", metric="crps", by="time")
elif metric=="RMSE":
    df_metric = fc.get_metrics_per_method(innov_dict_assim, z_lev="all", station="all", metric="rmse", by="time")






#%%
# -----------------------
# -----------------------
# Ranking
# -----------------------
# -----------------------

scores = df_metric.copy()   # rows = timestep-case combinations, cols = methods
methods = scores.columns.tolist()

methods = ["nmc", "era", "rn", "bv", "wn"]
ranks = scores[methods].rank(axis=1, method="average", ascending=True)
# ranks = scores.rank(axis=1, method="average", ascending=True)

# summary = pd.DataFrame({
#     "mean_score": np.round(scores.mean(), 3),
#     "median_score": np.round(scores.median(), 3),
#     "std_score": np.round(scores.std(), 3),
#     "mean_rank": np.round(ranks.mean(), 3),
#     "win_fraction": np.round((ranks == 1).mean(), 3),
# })
# print(summary.sort_values("mean_score"))

rank_counts = (
    ranks.apply(pd.Series.value_counts)
         .fillna(0)
         .astype(int)
         .sort_index()
)

rank_labels = {i: f"{i}" for i in rank_counts.index}
rank_counts.index = [f"Nr. {int(i)}" for i in rank_counts.index]

rank_frac = rank_counts / len(scores)
rank_frac_T = rank_frac.T


fig,ax=plt.subplots()
ax = rank_frac_T.plot(kind="bar", stacked=True, figsize=(6, 3.5), ax=ax)
ax.set_title(f"Ranking all (Simdata 10min output) -- {metric} (n={len(scores)})")
ax.set_ylabel("Fraction of timesteps")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()
fig.savefig(f"{fig_savedir_ranking}/ranking_hist_{metric}.png", dpi=100)
plt.show()


#%%
## --------------------------------------------------------------
## Performance per Difficulty level --- PDF
## --------------------------------------------------------------

methods = ["wn", "rn", "nmc", "era", "bv"]

min_points = 50
bin_width = 0.2

compare_method="fraction"
compare_method="difference"


scores = df_metric.copy()
ranks = scores[methods].rank(axis=1, method="average", ascending=True)

# --- Difficulty relative to ctrl
if compare_method=="fraction":
    difficulty = scores[methods].mean(axis=1) / scores["ctrl"]
elif compare_method=="difference":
    difficulty = scores[methods].mean(axis=1) - scores["ctrl"]
else:
    raise ValueError(compare_method)

# ---- choose fixed bin width
dmin = np.floor(difficulty.min() / bin_width) * bin_width
dmax = np.ceil(difficulty.max() / bin_width) * bin_width

bin_edges = np.arange(dmin, dmax + bin_width, bin_width)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

# assign each point to a bin
bin_id = pd.cut(difficulty, bins=bin_edges, include_lowest=True, labels=False)

# minimum number of points required to show a bin


# win_by_bin = pd.DataFrame(index=range(len(bin_centers)), columns=methods, dtype=float)
# count_by_bin = pd.Series(index=range(len(bin_centers)), dtype=float)

# for b in range(len(bin_centers)):
#     idx = bin_id == b
#     n = idx.sum()
#     count_by_bin.loc[b] = n
    
#     if n < min_points:
#         continue
#     row_ranks = ranks.loc[idx]
#     for m in methods:
#         win_by_bin.loc[b, m] = (row_ranks[m] == 1).mean()


win_by_bin = pd.DataFrame(index=range(len(bin_centers)), columns=methods, dtype=float)
count_by_bin = pd.Series(index=range(len(bin_centers)), dtype=float)
for b in range(len(bin_centers)):
    idx = bin_id == b
    n = idx.sum()
    count_by_bin.loc[b] = n
    
    if n < min_points:
        continue
    row_score = scores.loc[idx]
    # for m in methods:
    #     win_by_bin.loc[b, m] = row_score[m].mean() / row_score["ctrl"].mean()
    for m in methods:
        if compare_method=="fraction":
           win_by_bin.loc[b, m] = row_score[m].mean() / row_score["ctrl"].mean()
        elif compare_method=="difference":
           win_by_bin.loc[b, m] = row_score[m].mean() - row_score["ctrl"].mean()


# --- plotting
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(6.5, 5.5), sharex=True,
    gridspec_kw={"height_ratios": [3, 1]}
)

for m in methods:
    y = win_by_bin[m]
    valid = y.notna()
    ax1.plot(
        bin_centers[valid],
        y[valid],
        marker="o",
        markersize=5,
        label=m,
        color=color_exp_dict[m]
    )

ax1.set_ylabel("Win fraction")
ax1.set_title(f"Win-Rate PDF per forecast difficulty \n(bin width={bin_width}  |  cutoff={min_points}points  |  metric: {metric})")
ax1.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
ax1.grid(alpha=0.3)

ax2.bar(bin_centers, count_by_bin.values, width=bin_width * 0.9, color="0.5")
ax2.axhline(min_points, color="red", linestyle="--", linewidth=1)
ax2.set_ylabel("Points / bin")
# ax2.set_yscale("log")
ax2.grid(alpha=0.3)


if compare_method=="fraction":
    ax1.set_xlim(0.2,1.4)
    ax2.set_xlim(0.2,1.4)
    ax1.axvline(x=1, c="k", linestyle="--", linewidth=1)
    ax2.axvline(x=1, c="k", linestyle="--", linewidth=1)
    ax2.set_xlabel(r"Difficulty: $\overline{\text{CRPS}_\text{methods}}$ / CRPS$_\text{ctrl$}")
    
else:
    # ax1.set_xlim(0.2,1.4)
    # ax2.set_xlim(0.2,1.4)
    ax1.axvline(x=0, c="k", linestyle="--", linewidth=1)
    ax2.axvline(x=0, c="k", linestyle="--", linewidth=1)
    ax2.set_xlabel(r"Difficulty: $\overline{\text{CRPS}_\text{methods}}$ / CRPS$_\text{ctrl}$")


plt.tight_layout()
fig.savefig(f"{fig_savedir_ranking}/pdf_difficulty_{metric}.png", dpi=100)
plt.show()







#%%
## --------------------------------------------------------------
## Performance per Difficulty level --- CDF
## --------------------------------------------------------------

import os
import numpy as np
import matplotlib.pyplot as plt

def plot_tail_performance(
        scores,
        methods,
        ctrl="ctrl",
        min_points=20,
        compare_method="fraction",
        difficulty_stat="mean",
        plot_value="crps",          # "crps" or "winrate"
        smooth_window=15,
        color_dict=None,
        title_dict=None,
        fig_savedir_ranking=None,
        metric="crps"):

    methods = list(methods)

    # --- Compute difficulty
    if difficulty_stat == "mean":
        ensgen_ref = scores[methods].mean(axis=1)
    elif difficulty_stat == "median":
        ensgen_ref = scores[methods].median(axis=1)
    else:
        raise ValueError("difficulty_stat must be 'mean' or 'median'")

    if compare_method == "fraction":
        difficulty = ensgen_ref / scores[ctrl]
        threshold_ref = 1.0
        xlabel = f"Difficulty: {difficulty_stat}(methods) / {ctrl}"
        xlabel = r"Difficulty: $\overline{\text{CRPS}_\text{methods}}$ / CRPS$_\text{ctrl}$"

    elif compare_method == "difference":
        difficulty = ensgen_ref - scores[ctrl]
        threshold_ref = 0.0
        xlabel = f"Difficulty: {difficulty_stat}(methods) - {ctrl}"
        xlabel = r"Difficulty: $\overline{\text{CRPS}_\text{methods}}$ / CRPS$_\text{ctrl}$"

    else:
        raise ValueError("compare_method must be 'fraction' or 'difference'")

    # --- Keep only finite difficulty values
    finite = np.isfinite(difficulty.values)
    difficulty = difficulty.loc[finite]
    scores_valid = scores.loc[difficulty.index]

    # --- Sort from easiest to hardest
    order = np.argsort(difficulty.values)
    x = difficulty.values[order]
    scores_sorted = scores_valid.iloc[order]

    n = len(x)
    if n == 0:
        raise ValueError("No finite difficulty values found.")

    # --- Tail size
    tail_count = np.arange(n, 0, -1)
    valid_tail = tail_count >= min_points

    if not np.any(valid_tail):
        raise ValueError(
            f"min_points={min_points} is larger than the number of valid cases ({n})."
        )

    # --- Cut x-axis where cutoff size is reached
    x_upper = x[np.where(valid_tail)[0][-1]]
    x_upper = np.ceil(x_upper * 5) / 5

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(6.5, 5.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    # --- For win-rate: lower CRPS wins
    if plot_value == "winrate":
        row_min = scores_sorted[methods].min(axis=1)
        wins = scores_sorted[methods].eq(row_min, axis=0).astype(float)

    for m in methods:

        if plot_value == "crps":
            score_m = scores_sorted[m].to_numpy(dtype=float)
            score_c = scores_sorted[ctrl].to_numpy(dtype=float)
            y = score_m / score_c
            
            finite_y = np.isfinite(y)
            y_filled = np.where(finite_y, y, 0.0)

            tail_sum = np.cumsum(y_filled[::-1])[::-1]
            tail_n = np.cumsum(finite_y[::-1])[::-1]

            tail_y = np.divide(
                tail_sum,
                tail_n,
                out=np.full_like(tail_sum, np.nan, dtype=float),
                where=tail_n > 0
            )

            ylabel = r"$\text{CRPS}_\text{method}(difficulty \geq x)$ / $\text{CRPS}_\text{ctrl}(difficulty \geq x)$"
            title = (
                f"Tail mean CRPS by forecast difficulty\n"
                f"E[CRPS | difficulty ≥ x], min tail size = {min_points}"
            )
            save_name = f"tail_crps_difficulty_{metric}.png"

        elif plot_value == "winrate":
            y = wins[m].to_numpy(dtype=float)

            tail_wins = np.cumsum(y[::-1])[::-1]
            tail_y = tail_wins / tail_count
            tail_n = tail_count

            ylabel = "Win fraction in tail"
            title = (
                f"Tail win-rate by forecast difficulty\n"
                f"P(method wins | difficulty ≥ x), min tail size = {min_points}"
            )
            save_name = f"tail_winrate_difficulty_{metric}.png"

        else:
            raise ValueError("plot_value must be 'crps' or 'winrate'")

        valid_method_tail = valid_tail & (tail_n >= min_points)

        plot_x = x[valid_method_tail]
        plot_y = tail_y[valid_method_tail]

        # --- Smooth line
        if smooth_window is not None and smooth_window > 1:
            w = min(smooth_window, len(plot_y))
            kernel = np.ones(w)

            plot_y = np.convolve(
                np.where(np.isfinite(plot_y), plot_y, 0.0),
                kernel,
                mode="same"
            ) / np.convolve(
                np.isfinite(plot_y).astype(float),
                kernel,
                mode="same"
            )

        color = None if color_dict is None else color_dict.get(m, None)
        label = m if title_dict is None else title_dict.get(m, m)

        ax1.plot(
            plot_x,
            plot_y,
            label=label,
            color=color
        )

    ax1.set_title(title)
    ax1.set_ylabel(ylabel)
    ax1.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    ax1.grid(alpha=0.3)

    # --- Tail size panel
    ax2.plot(x, tail_count, color="black")
    ax2.axhline(min_points, color="red", linestyle="--", linewidth=1)

    ax1.axvline(threshold_ref, color="black", linestyle="--", linewidth=1)
    ax2.axvline(threshold_ref, color="black", linestyle="--", linewidth=1)

    ax2.set_ylabel("Cases in tail")
    ax2.set_xlabel(xlabel)
    ax2.grid(alpha=0.3)

    # --- Cut x-axis at cutoff size
    ax1.set_xlim(right=x_upper)

    plt.tight_layout()

    if fig_savedir_ranking is not None:
        os.makedirs(fig_savedir_ranking, exist_ok=True)
        fig.savefig(
            f"{fig_savedir_ranking}/{save_name}",
            dpi=150,
            bbox_inches="tight"
        )

    return fig, (ax1, ax2)




compare_method = "difference"
compare_method = "fraction"

plot_value = "winrate"
plot_value = "crps"


fig, axes = plot_tail_performance(
    scores=df_metric,
    methods=["wn", "rn", "nmc", "era", "bv"],
    ctrl="ctrl",
    min_points=21,
    compare_method=compare_method,
    difficulty_stat="mean",
    plot_value=plot_value,
    smooth_window=25,
    color_dict=color_exp_dict,
    title_dict=title_ensgen_dict,
    fig_savedir_ranking=fig_savedir_ranking,
    metric="crps"
)


#%%

## --------------------------------------------------------------
## Performance PDF for difficults cases  (Difficulty > 1)
## --------------------------------------------------------------
# NOTE:
# - RMSE computed for each timestep -> i.e. not independently for each station & level
#       because in the end I want to know if the method works best over all stations!!
import seaborn as sns


df_relscore = pd.DataFrame()


compare_method="subtraction"
compare_method="fraction"

methods = ["nmc", "era", "wn", "bv", "rn"]
df_relscore["mean"] = df_metric[methods].mean(axis=1)
df_relscore["ctrl"] = df_metric["ctrl"]


for method in methods:
    if compare_method == "fraction":
        df_relscore[method] = df_metric[method] / df_relscore["mean"]
    elif compare_method == "subtraction":
        df_relscore[method] = df_metric[method] - df_relscore["mean"]
    else:
        ValueError(compare_method)

df_difficulty = df_relscore[df_relscore["mean"]>df_relscore["ctrl"]]
npoints = df_difficulty.shape[0]

fig,ax=plt.subplots(figsize=(6,3))
for method in ["wn", "rn", "nmc", "era", "bv"]:
    sns.kdeplot(
        df_difficulty[method],
        color=color_exp_dict[method],
        linewidth=2,
        label=method,
        bw_adjust=0.6
    )


if compare_method=="fraction":
    ax.axvline(x=1, c="k")
    ax.set_xlabel(f"{metric}_method / {metric}_avg")
else:
    ax.axvline(x=0, c="k")
    ax.set_xlabel(f"{metric}_method - {metric}_avg")


ax.legend()
ax.set_title(f"Difficult Cases ({metric}): EnsInit-Avg worse than Ctrl (n={npoints})")
fig.savefig(f"{fig_savedir_ranking}/pdf_difficult_only_{metric}.png", dpi=100)
plt.show()




#%%
## --------------------------------------------------------------
## Win Matrix -- How much does one method win against the other
## --------------------------------------------------------------

win_mat = pd.DataFrame(index=methods, columns=methods, dtype=float)

for m1 in methods:
    for m2 in methods:
        if m1 == m2:
            win_mat.loc[m1, m2] = np.nan
        else:
            valid = scores[[m1, m2]].dropna()
            win_mat.loc[m1, m2] = (valid[m1] < valid[m2]).mean()

fig, ax = plt.subplots(figsize=(4, 4))
im = ax.imshow(win_mat.astype(float), vmin=0, vmax=1)

ax.set_xticks(range(len(methods)))
ax.set_yticks(range(len(methods)))
ax.set_xticklabels(methods, rotation=45, ha="right")
ax.set_yticklabels(methods)
ax.set_title("Pairwise win fraction  (row beats column)")

for i in range(len(methods)):
    for j in range(len(methods)):
        val = win_mat.iloc[i, j]
        if pd.notna(val):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center")

# fig.colorbar(im, ax=ax, label="Win fraction")
plt.tight_layout()
fig.savefig(f"{fig_savedir_ranking}/win_matrix_{metric}.png", dpi=100)
plt.show()




#%%
## --------------------------
## Wind-Direction (Wind-Rose)
## --------------------------



def plot_windrose(zlev, station, fig_savedir:Path|None):
    """ Plot a windorse """
    
    def get_df(ds: xr.Dataset, zlev: int, station: str, variables: list[str] | str):
        """
        Convert selected variables at one station and vertical level to a pandas DataFrame.
        """
        df = (
            ds[variables]
            .sel(station=station)
            .sel(zf=zlev, method="nearest")
            .to_dataframe()
            .reset_index()
            .drop(columns=["member", "xf", "yf"], errors="ignore")
        )
        return df


    def calc_wind_direction(u, v):
        """
        Meteorological wind direction in degrees:
        direction FROM which the wind blows, clockwise from North.
        """
        return (np.degrees(np.arctan2(-u, -v)) + 360) % 360


    df_list = []
    for date in dates:
        ds = datadict_fields[date]["nmc"]["ds_po_sd_ctrl"]
        df = get_df(ds=ds, zlev=zlev, station=station, variables=["u", "v"])
        df_list.append(df)

    df_method = pd.concat(df_list, ignore_index=True)

    z_actual=df["zf"].unique().item()

    # --- vectorized calculations
    df_method["dir_deg"] = calc_wind_direction(
        df_method["u"].to_numpy(),
        df_method["v"].to_numpy()
    )
    df_method["M"] = np.hypot(df_method["u"], df_method["v"])

    # --- direction bins (16 sectors)
    dir_labels = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

    idx = ((df_method["dir_deg"] + 11.25) // 22.5).astype(int) % 16
    df_method["direction"] = pd.Categorical(
        np.array(dir_labels)[idx],
        categories=dir_labels,
        ordered=True
    )

    # --- speed bins
    speed_bins = [0, 2, 4, 6, 8, 10, 15, np.inf]
    speed_labels = ["0-2", "2-4", "4-6", "6-8", "8-10", "10-15", "15+"]

    df_method["speed"] = pd.Categorical(
        pd.cut(
            df_method["M"],
            bins=speed_bins,
            labels=speed_labels,
            right=False,
            include_lowest=True
        ),
        categories=speed_labels,
        ordered=True
    )

    # --- aggregate frequencies
    rose = (
        df_method
        .groupby(["direction", "speed"], observed=False)
        .size()
        .reset_index(name="count")
    )

    rose["freq"] = rose["count"] / rose["count"].sum()
    rose = rose.sort_values(["direction", "speed"])

    # --- plot
    fig = px.bar_polar(
        rose,
        r="freq",
        theta="direction",
        color="speed",
        # template="plotly_dark",
        category_orders={
            "direction": dir_labels,
            "speed": speed_labels
        },
        color_discrete_sequence=px.colors.sequential.Plasma_r
    )

    fig.update_layout(title=f"Wind-Rose modeled data at {station} at {z_actual}",
        legend_title_text="Wind speed"
    )

    if fig_savedir is not None:
        fig.write_image(f"{fig_savedir}/windrose_{station}_{z_actual}m.png")

    fig.show()

plot_windrose(zlev=300, station="CBW", fig_savedir=fig_savedir)



#%%
# -----------------------
# -----------------------
# Cond. Bias (Waked)
# -----------------------
# -----------------------

ensgens = ["wn", "rn", "nmc", "era", "bv"]

free_stns = ["CBW", "EPL", "LEG", "K13A"]
wind_stns = ["HKWB", "HKN", "BSB"]



# Aesthetic / layout controls you may want to tweak
figsize = (8, 16)      # overall figure size
nbins_line = 12         # bins for the mean-bias curve
hex_gridsize = 45       # hexbin resolution
hex_vmax = 100          # color saturation cap
min_points_per_bin = 5  # minimum samples for the conditional mean/std
xpad_frac = 0.03        # small x-padding around data range
fontsize_title = 14
fontsize_panel = 11
dpi_save = 200

# Optional style
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": fontsize_panel,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.titlesize": fontsize_title,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ----------------------------
# Helper
# ----------------------------
def plot_conditional_bias(
    ax,
    obs,
    bias,
    nbins=12,
    min_count=5,
    show_legend=False,
    xlim=None,
    show_xlabel=True,
    line_label="Mean bias",
    method=None
):
    m = np.isfinite(obs) & np.isfinite(bias)
    obs = np.asarray(obs)[m]
    bias = np.asarray(bias)[m]

    if len(obs) == 0:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center", transform=ax.transAxes)
        return

    bins = np.linspace(obs.min(), obs.max(), nbins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])

    mean_bias = np.full(nbins, np.nan)
    std_bias = np.full(nbins, np.nan)

    for i in range(nbins):
        if i < nbins - 1:
            mask = (obs >= bins[i]) & (obs < bins[i + 1])
        else:
            mask = (obs >= bins[i]) & (obs <= bins[i + 1])  # include max in last bin

        if mask.sum() > min_count:
            mean_bias[i] = np.mean(bias[mask])
            std_bias[i] = np.std(bias[mask])

    if method is None:
        color="tab:orange"
    else:
        color=color_exp_dict[method]

    ax.plot(
        centers,
        mean_bias,
        marker="o",
        markersize=4.5,
        linewidth=2.0,
        color=color,
        label=line_label,
        zorder=3,
    )

    ax.fill_between(
        centers,
        mean_bias - std_bias,
        mean_bias + std_bias,
        color=color,
        alpha=0.5,
        linewidth=0,
        zorder=2,
    )

    ax.axhline(0, linestyle="--", linewidth=1.1, color="0.25", zorder=1)

    if xlim is not None:
        ax.set_xlim(*xlim)

    if show_xlabel:
        ax.set_xlabel("Measured wind speed $y$ [m/s]")
    ax.set_ylabel(r"Bias $(\overline{Hxf} - y)$ [m/s]")

    if show_legend:
        ax.legend(frameon=False, loc="upper right")

    ax.set_ylim(-5,5)

all_obs = []
for ensgen in ensgens:
    df = innov_dict_assim[ensgen]
    all_obs.append(df.loc[df["obs_station"].isin(free_stns), "y"].to_numpy())
    all_obs.append(df.loc[df["obs_station"].isin(wind_stns), "y"].to_numpy())

all_obs = np.concatenate(all_obs)
all_obs = all_obs[np.isfinite(all_obs)]

xmin = all_obs.min()
xmax = all_obs.max()
xpad = xpad_frac * (xmax - xmin)
common_xlim = (xmin - xpad, xmax + xpad)


fig, axes = plt.subplots(
    nrows=len(ensgens),
    ncols=2,
    figsize=figsize,
    sharex=False,
    sharey=True,
    constrained_layout=True
)

# in case len(ensgens) == 1
axes = np.atleast_2d(axes)

hb_for_cbar = None

for i, ensgen in enumerate(ensgens):
    df = innov_dict_assim[ensgen]

    df_free = df.loc[df["obs_station"].isin(free_stns)]
    df_wind = df.loc[df["obs_station"].isin(wind_stns)]

    obs_free = df_free["y"].to_numpy()
    bias_free = (df_free["Hxf_bar"] - df_free["y"]).to_numpy()

    obs_wind = df_wind["y"].to_numpy()
    bias_wind = (df_wind["Hxf_bar"] - df_wind["y"]).to_numpy()

    axL = axes[i, 0]
    axR = axes[i, 1]

    hb0 = axL.hexbin(obs_free, bias_free, gridsize=hex_gridsize, bins="log", mincnt=1, cmap="viridis",vmax=hex_vmax)
    hb1 = axR.hexbin(obs_wind, bias_wind, gridsize=hex_gridsize, bins="log", mincnt=1, cmap="viridis", vmax=hex_vmax)

    if hb_for_cbar is None:
        hb_for_cbar = hb1

    plot_conditional_bias(
        axL,
        obs_free,
        bias_free,
        nbins=nbins_line,
        min_count=min_points_per_bin,
        show_legend=(i == 0),   # legend only once
        xlim=common_xlim,
        method=ensgen
    )
    plot_conditional_bias(
        axR,
        obs_wind,
        bias_wind,
        nbins=nbins_line,
        min_count=min_points_per_bin,
        show_legend=False,
        show_xlabel=False,
        xlim=common_xlim,
        method=ensgen
    )

    axL.set_title(f"{ensgen.upper()} - No-wake")
    axR.set_title(f"{ensgen.upper()} - Waked")

fig.tight_layout()
# # One shared colorbar for all panels
# cbar = fig.colorbar(hb_for_cbar, ax=axes, shrink=0.98, pad=0.02)
# cbar.set_label("Counts")

fig.suptitle("Conditional bias across ensemble-generation methods", y=1.02)

if fig_savedir is not None:
    figname = "cond_bias_wakeNOwake.png"
    fig.savefig(f"{fig_savedir}/{figname}", dpi=dpi_save, bbox_inches="tight")

plt.show()















#%%
## --------------------------
## Red-Noise evolution
## --------------------------
# dict_rn = {"rn": innov_dict_assim["rn"]}

# rn_members = {}


# for i in range(1,11):
#     print(i)
#     output = fc.calc_rmse(
#         dict_rn, time_axis=time_mode, 
#         z_lev="all", station="all", get_spread=False, 
#         collapse_method=i)
    
#     rn_members[i] = output["rn"]


# import matplotlib as mpl

# cmap = plt.cm.viridis_r   # choose any colormap you like
# norm = mpl.colors.Normalize(vmin=1, vmax=10)

# fig,ax=plt.subplots()

# for idx, (key, data) in enumerate(rn_members.items()):
#     color = cmap(norm(key))  # <-- map i to color
#     ax.plot(data["time_array"], data["metric"], color=color)
#     print(f"Member {key:2d}: {data["metric_tot"]:.3f}")


# # --- cbar
# sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
# sm.set_array([])

# cbar = fig.colorbar(sm, ax=ax, orientation='vertical')
# cbar.set_label("i")




# %%

#%%
import pandas as pd
import numpy as np


metric = "CRPS"
metric = "RMSE"
metric = metric.upper()


if metric=="CRPS":
    df_metric = fc.get_metrics_per_method(innov_dict_valid, z_lev="all", station="all", metric="crps", by="time")
elif metric=="RMSE":
    df_metric = fc.get_metrics_per_method(innov_dict_assim, z_lev="all", station="all", metric="rmse", by="time")
else:
    raise ValueError(metric)

def add_case_id(
    df,
    time_col="time",
    max_case_duration="4h",
    max_gap="30min",
):
    """
    Assigns a case_id based on contiguous time blocks.

    A new case starts if:
    1. the time gap to the previous row is larger than max_gap, or
    2. the current case would become longer than max_case_duration.
    """

    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(time_col).reset_index(drop=True)

    max_case_duration = pd.Timedelta(max_case_duration)
    max_gap = pd.Timedelta(max_gap)

    case_ids = []
    case_id = 0

    case_start = df.loc[0, time_col]
    previous_time = df.loc[0, time_col]

    for i, current_time in enumerate(df[time_col]):
        if i == 0:
            case_ids.append(case_id)
            continue

        gap = current_time - previous_time
        case_duration = current_time - case_start

        starts_new_case = (
            gap > max_gap or
            case_duration > max_case_duration
        )

        if starts_new_case:
            case_id += 1
            case_start = current_time

        case_ids.append(case_id)
        previous_time = current_time

    df["case_id"] = case_ids

    return df

def score_methods_vs_control_per_case(
    df,
    methods=("wn", "rn", "nmc", "era", "bv"),
    ctrl_col="ctrl",
    time_col="time",
    max_case_duration="4h",
    max_gap="30min",
):
    df = add_case_id(
        df,
        time_col=time_col,
        max_case_duration=max_case_duration,
        max_gap=max_gap,
    )

    # Positive difference only:
    # method worse than control => method - control > 0
    diff_pos = df[list(methods)].sub(df[ctrl_col], axis=0).clip(lower=0)

    penalty_cols = [f"{m}_penalty" for m in methods]
    diff_pos.columns = penalty_cols

    df = pd.concat([df, diff_pos], axis=1)

    # Per-timestep total score
    df["timestep_score"] = diff_pos.sum(axis=1)
    df["n_methods_worse"] = (diff_pos > 0).sum(axis=1)

    # Per-case aggregation
    case_scores = (
        df.groupby("case_id")
        .agg(
            case_start=(time_col, "min"),
            case_end=(time_col, "max"),
            n_timesteps=(time_col, "count"),
            total_score=("timestep_score", "sum"),
            mean_score=("timestep_score", "mean"),
            max_timestep_score=("timestep_score", "max"),
            mean_n_methods_worse=("n_methods_worse", "mean"),
            **{col: (col, "sum") for col in penalty_cols}
        )
        .reset_index()
    )

    case_scores["case_date"] = case_scores["case_start"].dt.date

    case_scores["case_duration_h"] = (
        case_scores["case_end"] - case_scores["case_start"]
    ).dt.total_seconds() / 3600

    # Optional: method with largest accumulated penalty in this case
    case_scores["worst_method"] = (
        case_scores[penalty_cols]
        .idxmax(axis=1)
        .str.replace("_penalty", "", regex=False)
    )

    return case_scores, df

case_scores, df_with_cases = score_methods_vs_control_per_case(df_metric)
case_scores_ranked = case_scores.sort_values("total_score", ascending=False)

case_scores_ranked.head(50)


#%%

date_scores = (
    case_scores
    .groupby("case_date")
    .agg(
        n_cases=("case_id", "count"),
        total_score=("total_score", "sum"),
        mean_case_score=("total_score", "mean"),
        max_case_score=("total_score", "max"),
        worst_case_id=("total_score", "idxmax"),
    )
    .reset_index()
    .sort_values("total_score", ascending=False)
)

date_scores

#%%




def get_worse_dates_per_method(
    case_scores,
    methods=("wn", "rn", "nmc", "era", "bv"),
    date_col="case_date",
):
    """
    For each ensemble generation method, return the dates/cases
    where the method was worse than the control.
    """

    worse_dates = {}

    for method in methods:
        penalty_col = f"{method}_penalty"

        df_method = case_scores.loc[
            case_scores[penalty_col] > 0,
            [
                "case_id",
                "case_date",
                "case_start",
                "case_end",
                "case_duration_h",
                penalty_col,
            ],
        ].copy()

        df_method = df_method.sort_values(penalty_col, ascending=False)

        worse_dates[method] = df_method

    return worse_dates


worse_dates = get_worse_dates_per_method(case_scores)
# %%


for method, df_method in worse_dates.items():
    dates = df_method["case_date"].unique()
    print(method, dates)

worse_dates_only = {
    method: df_method["case_date"].drop_duplicates().tolist()
    for method, df_method in worse_dates.items()
}

worse_cases_per_method = {
    method: df_method[
        ["case_id", "case_start", "case_end", f"{method}_penalty"]
    ].copy()
    for method, df_method in worse_dates.items()
}

summary = []

for method, df_method in worse_dates.items():
    penalty_col = f"{method}_penalty"

    summary.append({
        "method": method,
        "n_worse_cases": len(df_method),
        "n_worse_dates": df_method["case_date"].nunique(),
        "total_penalty": df_method[penalty_col].sum(),
        "mean_penalty_per_worse_case": df_method[penalty_col].mean(),
        "max_penalty": df_method[penalty_col].max(),
    })

summary_df = (
    pd.DataFrame(summary)
    .sort_values("total_penalty", ascending=False)
    .reset_index(drop=True)
)

summary_df


#%%

for method, df_method in worse_dates.items():
    if method=="wn" or method=="bv":
        continue
    
    penalty_col = f"{method}_penalty"

    out = df_method.loc[
        df_method[penalty_col] > 0.5,
        ["case_start", penalty_col]
    ]
    out = out.sort_values(by='case_start')  


    print(f"\n{method.upper()}")
    print(out.to_string(index=False))






#%%

# ========================================
# Lead time analysis
# =======================================

# innov_dict_valid["bv"][["time", "time_index10", "assim_step"]]["assim_step"].isna().sum()

def lead_time_analysis(df_method):

    df_method["assim_step"] = df_method["assim_step"].fillna(7)
    df_method["assim_step"].isna().sum()
    df_method["lead_time"] = df_method["time_index10"] - 3 * (df_method["assim_step"]-1)

    ens_cols = df_method.columns[df_method.columns.str.startswith("Hx_m")]
    Xf = df_method[ens_cols]

    df_method["crps"] = fc.crps_ensemble_1d(x=Xf, y=df_method["y"])

    # Mean CRPS for each assimilation window and lead time
    leadtime_crps = (
        df_method
        .groupby(["assim_step", "lead_time"], as_index=False)
        .agg(mean_crps=("crps", "mean"), n=("crps", "size"))
    )

    leadtime_summary = (
        leadtime_crps
        .groupby("lead_time", as_index=False)
        .agg(
            mean_crps=("mean_crps", "mean"),
            std_crps=("mean_crps", "std"),
            n_windows=("mean_crps", "count")
        )
    )

    leadtime_summary["sem_crps"] = (
        leadtime_summary["std_crps"] / np.sqrt(leadtime_summary["n_windows"])
    )

    return leadtime_summary



#%%



lead_time_summaries_assim = {}
lead_time_summaries_valid = {}

for key in innov_dict_assim.keys(): #
    if key=="ctrl":
        continue
    lt_sum_assim = lead_time_analysis(innov_dict_assim[key])
    lt_sum_valid = lead_time_analysis(innov_dict_valid[key])
    lead_time_summaries_assim[key] = lt_sum_assim
    lead_time_summaries_valid[key] = lt_sum_valid


#%%

fig, ax = plt.subplots(figsize=(7, 5))

linestyles=["-","--"]
linewidths=[2,4]
alphas=[0.99,0.5]



for idx, ld_dict in enumerate([lead_time_summaries_assim, lead_time_summaries_valid]):

    for key in lead_time_summaries_assim.keys():
        
        ld_dict[key]["lead_time_minutes"] = ld_dict[key]["lead_time"] * 10
        ax.errorbar(
            ld_dict[key]["lead_time_minutes"],
            ld_dict[key]["mean_crps"],
            yerr=ld_dict[key]["sem_crps"],
            marker="o",
            capsize=4,
            color=color_exp_dict[key],
            linewidth=linewidths[idx],
            linestyle=linestyles[idx],
            alpha=alphas[idx],
            zorder=1-idx
        )

        ax.set_xlabel("Lead time [min]")
        ax.set_ylabel("Mean CRPS [m/s]")
        ax.set_title("Mean CRPS as a function of lead time")
        ax.grid(True)
        ax.set_xticks([10, 20, 30])

fig.savefig(f"{fig_savedir}/lead_time_analysis.png", dpi=150)
plt.tight_layout()
plt.show()


#%%


method = "era"

df = innov_dict_assim[method].copy()

df = df[df["obs_station"]=="CBW"]

time_series_nmc = (
    df
    .groupby("time_index10", as_index=False)
    .agg(
        Hxf_bar_mean=("Hxf_bar", "mean"),
        obs_mean=("y", "mean"),
    )
)

time_series_nmc.head()


fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    time_series_nmc["time_index10"],
    time_series_nmc["Hxf_bar_mean"],
    marker="o",
    label="Hxf_bar"
)

ax.plot(
    time_series_nmc["time_index10"],
    time_series_nmc["obs_mean"],
    marker="o",
    label="Observation"
)

ax.set_xlabel("time_index10")
ax.set_ylabel("Mean value")
ax.set_title("Mean Hxf_bar and observations over time")
ax.legend()
ax.grid(True)

plt.tight_layout()
plt.show()
# %%
