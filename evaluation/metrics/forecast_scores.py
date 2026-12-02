import numpy as np
import xarray as xr
import pandas as pd

from typing import Dict

# ===============================================================================================
# General functions
# ------------------

def subselect_data(df, zlev:str|int="all", station:str="all"):
    """ Subselect df_innovation based on height or lidar-station name """

    # --- 0) Checks  -----------------------------------
    if not (isinstance(zlev, int) or isinstance(zlev, str)):
        raise ValueError("z_lev must either be an int or a string")
    if isinstance(zlev, str) and zlev != "all":
        raise ValueError("z_lev must be 'all' if given as a string")
    if not isinstance(station, str):
        raise ValueError("station must be string")
    # ------------------------------------------------

    station_names = df["obs_station"].unique()
    if station!="all" and station not in station_names:
        raise ValueError(f"'station' argument {station} must be one of: {station_names}!")

    # --- 1) Select zlevel, if a certain level is chosen z-level
    if isinstance(zlev, int):
        tol = 12.5
        df = df.loc[(df["zf"] >= zlev - tol) & (df["zf"] < zlev + tol)]

    # --- 2) Select station <---> either all or specifice One
    if station.lower() == "all":
        pass
    else:
        df = df.loc[df["obs_station"] == station]
    return df


def get_time_array(df, mode):
    """ 
    Return a time-array that can be used for plotting
    Mode chooses:
        
        - "absolute": Actual date-time of experiments (ONLY possible for single cases)
        
        - "relative": Minutes from t0 (for this a dummy date is chose 1996-01-01)
    """


    if mode == "absolute":
        time_array = df["time"].unique()
    elif mode == "relative":
        start = pd.Timestamp("1996-01-01 00:00")
        time_array = df["time_index10"].unique()
        time_array = start + pd.to_timedelta(time_array * 10, unit="min")
    else:
        raise ValueError("time_axis must be 'time' or 'relative'")

    return time_array
# ===============================================================================================
# ===============================================================================================






def rmse(pred, true):
    """Calc rmse, over given dim if specified"""
    return np.sqrt(np.nanmean((pred-true)**2))

def mbe(pred, true):
    """Calc rmse, over given dim if specified"""
    return np.nanmean(pred-true)

def mae(pred, true):
    """Calc rmse, over given dim if specified"""
    return np.nanmean(np.abs(pred-true))

def rmsd(pred, true):
    true_avg = np.nanmean(true)
    pred_avg = np.nanmean(pred)
    return np.sqrt(np.mean( ((pred - pred_avg) - (true - true_avg)) **2 ))







# ------------------
# RMSE
# ------------------
def calc_rmse(
    innovation_dict: Dict[str, pd.DataFrame],
    z_lev: str | int = "all",
    station: str = "all",
    time_axis: str = "relative",
    get_spread:bool=True,
    collapse_method:str|int|list="mean",
    ) -> Dict[str, pd.DataFrame]:
    """
    Calc RMSE dataframes for desired (sub)set of data, given a dictionary of innovation dataframes.
    The key of the dictionary is the ensemble generation method name and the value the coresponding pd.Dataframe

    Default is that we choose all data.
    But it is possible to select only one z_lev or a specific station
    """

    # ------------------
    # --- 1) Compute RMSE (single panel: all stations aggregated)
    # ------------------
    rmse_dict = {}


    if collapse_method=="mean":
        collaspse_col = "Hxf_bar"
    elif isinstance(collapse_method, str):
        if collapse_method.startswith("Hxf_"):
            collaspse_col = collapse_method
        else:
            raise ValueError(f"If collapse method is string it must either be 'mean' or 'Hx_m<ID>' where <ID> is a two digit int, e.g. 05 or 12")
    elif isinstance(collapse_method, int):
        collaspse_col = f"Hx_m{str(collapse_method).zfill(2)}"
    elif isinstance(collapse_method, list):
        collaspse_col = []
        for memb in collapse_method:
            if isinstance(memb, int):
                collaspse_col.append(f"Hx_m{str(memb).zfill(2)}")
            else:
                raise ValueError(f"If list is passed as collapse method, elements must be of type int, not tpye: {type(memb)}")


    for key, df_innov in innovation_dict.items():

        # --- Data Subselection
        df_innov = subselect_data(df_innov, z_lev, station)

        # --- Get time-array
        time_array = get_time_array(df_innov, time_axis)
        # --- Compute rmse totals
        x = df_innov[collaspse_col].values
        y = df_innov["y"].values
        se = (x - y) ** 2
        rmse_tot = float(np.sqrt(se.mean()))


        if get_spread:
            if key != "ctrl":
                s = df_innov["Hxf_std"].values
                spread_tot = float(np.sqrt((s ** 2).mean()))
            else:
                spread_tot = np.nan

        # Compute time series
        time_groups_innov = df_innov.groupby(by="time_index10")
        rmse_t, spread_t = [], []
        for tidx in df_innov["time_index10"].unique():
            innov_t = time_groups_innov.get_group(tidx)
            x_t = innov_t[collaspse_col].values
            y_t = innov_t["y"].values
            rmse_t.append(float(np.sqrt(((x_t - y_t) ** 2).mean())))

            if key != "ctrl":
                stds = innov_t["Hxf_std"].values
                spread_t.append(float(np.sqrt(np.mean(np.asarray(stds) ** 2))))

        rmse_dict[key] = dict(
            metric_tot=rmse_tot,
            metric=np.asarray(rmse_t),
            spread=np.asarray(spread_t),
            time_array=time_array,
        )
        if get_spread:
            rmse_dict[key]["spread_tot"] = spread_tot

    return rmse_dict






# ===============================================================================================
# ===============================================================================================


# -----------------------------
# CRPS
# -----------------------------
def crps_ensemble_1d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute CRPS for an ensemble forecast at many points (scalar variable).
    
    Ensemble CRPS formula:
      CRPS = (1/K) sum_i |x_i - y| - 1/(2 K^2) * sum_{k}sum{k'} |x_k - x_k'|

    Parameters
    ----------
    x : (N, K) array
        N predictions wiht ensemble of size K
    y : (N,) array
        N verifying observations points.

    Returns
    -------
    crps : (N,) array
        CRPS per observation point.

    
    """
    
    x = np.asarray(x)
    y = np.asarray(y)

    if x.ndim != 2:
        raise ValueError(f"x must be 2D (N,K). Got shape {x.shape}")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError(f"y must be 1D (N,) with same number of obs for x. Got y {y.shape}, x {x.shape}")

    N, K = x.shape

    # --- 1) MAE part of CRPS: (1/K) * sum_k |x_k - y|
    mae = (1 / K) * np.sum(np.abs(x - y[:, None]), axis=1)  # (N,)

    # --- 2) MeanAbsDiff part of CRPS:  1/(2 K^2) * sum_{k} sum{k'} |x_k - x_k'|
    mad = np.zeros(N)
    for n in range(N):
        s = 0.0
        for k in range(K):
            for kp in range(K):
                s += abs(x[n, k] - x[n, kp])
        mad[n] = s / (2.0 * K * K)

    return mae - mad



def calc_average_crps(df_innov):
    """ Calculate average crps at every time-step (average over same lead-time of multiple runs"""
    # --- Group by time-index after t0
    time_groups_innov = df_innov.groupby(by="time_index10")

    # --- Calculate CRPS time-series
    crps_avg, crps_std = [], []
    for tidx in df_innov['time_index10'].unique():
        # -- Choose current time-index (i.e. index after t0)
        innov_t = time_groups_innov.get_group(tidx)
        ens_mask = innov_t.columns.str.contains('Hx*')
        # --- Get data
        yobs = innov_t["y"].values
        Hxf  = innov_t.loc[:,ens_mask].values
        # --- Calculate CRPS per timestep
        crps_vals = crps_ensemble_1d(Hxf, yobs)

        crps_avg.append(np.mean(crps_vals))
        crps_std.append(np.std(crps_vals))
    
    return np.asarray(crps_avg), np.asarray(crps_std)





# def calc_metric_timeseries_alltimes(df_innov, by="time", metric="crps", ctrl_flag:bool=False):
#     """Calculate metric of a time-series, averaging over all obs-stations."""

    
#     grouped = df_innov.groupby(by=by)

#     metric_avg = []
#     group_names = []

#     for name, group in grouped:
#         obs_gr = group["y"].values

#         if metric == "crps":
#             member_id = "Hx_m" if not ctrl_flag else "Hxf_bar"
#             mask = group.columns.str.startswith(member_id)
#             # mask &= group.columns != "Hxf_bar"   # exclude ensemble mean if needed
#             Hxf_t = group.loc[:, mask].values

   
#             metric_val = crps_ensemble_1d(Hxf_t, obs_gr)

#         elif metric == "rmse":
#             Hxf_bar = group.loc[:, "Hxf_bar"].values
#             se = (Hxf_bar - obs_gr) ** 2
#             metric_val = np.sqrt(np.mean(se))

#         else:
#             raise ValueError(f"Metric must either be crps or rmse, not {metric}")

#         metric_avg.append(np.mean(metric_val))
#         group_names.append(name)

#     # Return metric values indexed by the group names, e.g. time stamps
#     metric_series = pd.Series(
#         metric_avg,
#         index=pd.Index(group_names, name=by),
#         name=metric
#     )

#     return metric_series

def calc_metric_timeseries_alltimes(df_innov, by="time", metric="crps", ctrl_flag: bool = False):
    """Calculate metric of a time-series, averaging over all obs-stations.

    `by` can be a single column name or a list/tuple of column names.
    """

    grouped = df_innov.groupby(by=by)

    metric_avg = []
    group_names = []

    for name, group in grouped:
        obs_gr = group["y"].values

        if metric == "crps":
            member_id = "Hx_m" if not ctrl_flag else "Hxf_bar"
            mask = group.columns.str.startswith(member_id)
            Hxf_t = group.loc[:, mask].values

            metric_val = crps_ensemble_1d(Hxf_t, obs_gr)

        elif metric == "rmse":
            Hxf_bar = group.loc[:, "Hxf_bar"].values
            se = (Hxf_bar - obs_gr) ** 2
            metric_val = np.sqrt(np.mean(se))

        else:
            raise ValueError(f"Metric must either be crps or rmse, not {metric}")

        metric_avg.append(np.mean(metric_val))
        group_names.append(name)

    # Build index depending on whether grouping is by one or multiple columns
    if isinstance(by, (list, tuple)):
        if len(by) == 1:
            index = pd.Index(group_names, name=by[0])
        else:
            index = pd.MultiIndex.from_tuples(group_names, names=by)
    else:
        index = pd.Index(group_names, name=by)

    metric_series = pd.Series(
        metric_avg,
        index=index,
        name=metric
    )

    return metric_series



# ===============================================================================================
# ===============================================================================================

# -----------------------------------------
# Talagrand histogram (per point)
# -----------------------------------------
def talagrand_ranks(
    x: np.ndarray,
    y: np.ndarray,
    ) -> np.ndarray:
    """
    Compute Talagrand ranks for many points.

    Parameters
    ----------
    x : (N,K)  Ensemble predictions at N points of K ens. members
    y : (N,)   Observations at N points.

    Returns
    -------
    ranks : (N,) int array
        Rank in {0,1,...,K} (K+1 bins).
    """

    if x.ndim != 2:
        raise ValueError(f"x must be 2D (N,K). Got {x.shape}")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError(f"y must be 1D (N,) matching x. Got y {y.shape}, x {x.shape}")

    # --- 1) Rank = number of ensemble members < y
    ranks = np.sum(x < y[:, None], axis=1).astype(int)  # (N,)
    return ranks







def calc_talagrand_hist(df_innov, nbins: int, tmax_begin:int|None=None, tmin_end:int|None=None):
    def rank_hist_counts(ranks: np.ndarray, nbins: int) -> np.ndarray:
        ranks = np.asarray(ranks, dtype=int)

        if ranks.size == 0:
            return np.zeros(nbins, dtype=int)

        if ranks.min() < 0 or ranks.max() >= nbins:
            raise ValueError(
                f"Ranks outside valid range [0, {nbins-1}]. "
                f"Got min={ranks.min()}, max={ranks.max()}, nbins={nbins}."
            )
        return np.bincount(ranks, minlength=nbins)

    def _hist(ranks_list: list[np.ndarray]) -> np.ndarray:
        if not ranks_list:
            return np.zeros(nbins, dtype=int)
        ranks = np.concatenate(ranks_list).astype(int)
        return rank_hist_counts(ranks, nbins)

    ranks_early = []
    ranks_late = []
    ranks = []
    for tidx, innov_t in df_innov.groupby("time_index10"):
        
        ens_cols = innov_t.columns[innov_t.columns.str.startswith("Hx_m")]
        if len(ens_cols) == 0:
            print(innov_t.columns)
            raise ValueError("No ensemble columns found. Check Hx column naming.")

        yobs = innov_t["y"].to_numpy()
        Hxf = innov_t.loc[:, ens_cols].to_numpy()

        nens = Hxf.shape[1]
        if nbins != nens + 1:
            raise ValueError(
                f"For {nens} ensemble members, nbins must be {nens + 1}, got {nbins}."
            )

        r = talagrand_ranks(Hxf, yobs)

        # if tmax_begin is not None and tmin_end is not None:
        #     if tidx <= tmax_begin:
        #         ranks_early.append(r)

        #     if tidx >= tmin_end:
        #         ranks_late.append(r)
        #     return _hist(ranks_early), _hist(ranks_late)
        # else:
        ranks.append(r)
    return _hist(ranks)



# ===============================================================================================
# ===============================================================================================









# ---------------------------------------------------------------------------------------------------------
# Wrappers / API
# ---------------

def calc_crps(
        innov_dict:Dict[str,pd.DataFrame], 
        time_axis:str="relative",
        z_lev:str|int="all",
        station:str="all",
        ):
    """ Wrapper around function calc_average_crps to calculate it for each ensgen method from an iput dict"""
    crps_dict = {}
    for key, df in innov_dict.items():
        # --- Data Subselection
        df = subselect_data(df, z_lev, station)
        # --- Get time-array
        time_array = get_time_array(df, time_axis)

        # --- Group dataframe by time-index (over all experiments) 
        crps_avg, crps_std = calc_average_crps(df)

        crps_dict[key] = dict(
            metric=crps_avg, 
            spread=crps_std, 
            metric_tot=np.mean(crps_avg),
            spread_tot=np.sqrt((crps_std**2).mean()), 
            time_array=time_array)
    
    return crps_dict



def get_metrics_per_method(
        innov_dict,
        z_lev: str | int = "all",
        station: str = "all",
        metric="crps",
        by="time"
        ):

    metrics_dict = {}

    for key, df in innov_dict.items():
        # --- Data subselection
        df = subselect_data(df, z_lev, station)
        # --- Calculate metric time-series
        ctrl_flag = True if key=="ctrl" else False
        metric_val = calc_metric_timeseries_alltimes(df, metric=metric, by=by, ctrl_flag=ctrl_flag)

        metrics_dict[key] = metric_val

    # Align all methods by the group index, e.g. time
    df_out = pd.DataFrame(metrics_dict)
    # Convert index back to column
    df_out = df_out.reset_index()

    # If by=="time", ensure it's datetime
    if by == "time":
        df_out["time"] = pd.to_datetime(df_out["time"])

    return df_out


def calc_rankhistogram_for_ensgen(
        innov_dict:Dict[str,pd.DataFrame], 
        nbins:int,
        z_lev:str|int="all",
        tmax_begin:int|None=None, 
        tmin_end:int|None=None,
        station:str="all"
        ):
    """ Wrappe around function calc_talagrand_hist to calculate it for each ensgen method from an iput dict"""
    
    rank_dict = {}
    for key, df in innov_dict.items():
        if key=="ctrl":
            continue
        # --- Data Subselection
        df = subselect_data(df, z_lev, station)
        # --- Group dataframe by time-index (over all experiments) 
        rankhist = calc_talagrand_hist(df, nbins=nbins)
        rank_dict[key] = rankhist
        # rankhist_early, rankhist_late = calc_talagrand_hist(df, nbins=nbins, tmax_begin=tmax_begin, tmin_end=tmin_end)
        # rank_dict[key] = dict(early=rankhist_early, late=rankhist_late)
    return rank_dict
    # return rank_dict























def groupby_rmse(df:pd.DataFrame, by:str, collapse_col:str, truth_col:str):
    
    if collapse_col=="mean":
        collapse_col = "Hxf_bar"
    elif isinstance(collapse_col, str):
        if collapse_col.startswith("Hxf_"):
            collapse_col = collapse_col
        else:
            raise ValueError(f"If collapse method is string it must either be 'mean' or 'Hx_m<ID>' where <ID> is a two digit int, e.g. 05 or 12")
    elif isinstance(collapse_col, int):
        collapse_col = f"Hx_m{str(collapse_col).zfill(2)}"
    elif isinstance(collapse_col, list):
        collapse_col = []
        for memb in collapse_col:
            if isinstance(memb, int):
                collapse_col.append(f"Hx_m{str(memb).zfill(2)}")
            else:
                raise ValueError(f"If list is passed as collapse method, elements must be of type int, not tpye: {type(memb)}")

    # --- Ensure 'by' is a column in the dataset
    if by not in df.columns:
        raise ValueError(by)

    # -- GroupBy
    time_groups_innov = df.groupby(by=by)
    
    # -- Loop over groops
    rmse_groups, groups = [], {}
    for group in df[by].unique():
        innov_group = time_groups_innov.get_group(group)
        x = innov_group[collapse_col].values
        y = innov_group["y"].values
        rmse_groups.append(float(np.sqrt(((x - y) ** 2).mean())))


        if groups.get(group,None) is None:
            groups[group] = 0

        groups[group] += x.shape[0]

    return np.asarray(rmse_groups), groups



def get_error_barplot(assim_valid_dict, by="obs_station", savefig_dir=None):

    import matplotlib.pyplot as plt
    color_exp_dict = {
        "wn": "cyan",
        "rn": "tab:red",
        "nmc": "tab:orange",
        "bv": "tab:blue",
        "era": "tab:purple",
        "ctrl": "k",
        # "hybrid": "gold"
    }

    def compute_bar_data(datadict):
        bar_data = {}
        max_val = 0

        for method in color_exp_dict:
            rmse_station, groups = groupby_rmse(
                datadict[method],
                by=by,
                collapse_col="mean",
                truth_col="y"
            )

            rmse_station = np.asarray(rmse_station)
            bar_data[method] = rmse_station

            if len(rmse_station) > 0:
                max_val = max(max_val, np.nanmax(rmse_station))

        return bar_data, list(groups), max_val

    def plot_panel(ax, bar_data, stations, ymax, title):
        methods = list(bar_data.keys())
        n_stations = len(stations)
        n_methods = len(methods)

        ind = np.arange(n_stations)
        width = min(0.8 / n_methods, 0.18)

        for i, method in enumerate(methods):
            data = np.asarray(bar_data[method])
            offset = ind + (i - (n_methods - 1) / 2) * width

            ax.bar(
                offset,
                data,
                width=width,
                color=color_exp_dict[method],
                label=method,
                edgecolor="black",
                linewidth=0.6
            )

        ax.set_xticks(ind)
        ax.set_xticklabels(stations, rotation=30, ha="right")
        ax.set_ylabel("RMSE")
        ax.set_title(title)
        ax.set_ylim(0, np.ceil(ymax * 10) / 10)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

    # compute both datasets independently
    bar_data_assim, stations_assim, max_assim = compute_bar_data(assim_valid_dict[0])
    bar_data_valid, stations_valid, max_valid = compute_bar_data(assim_valid_dict[1])

    # same y-limit for comparison; change this if you want separate scaling
    ymax = max(max_assim, max_valid)

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(9, 5),
        constrained_layout=True
    )

    plot_panel(axes[0], bar_data_assim, stations_assim, ymax, "Assimilation")
    plot_panel(axes[1], bar_data_valid, stations_valid, ymax, "Validation")

    # one legend only
    axes[0].legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False
    )

    if savefig_dir is not None:
        fig.savefig(f"{savefig_dir}/rmse_per_station.png", dpi=120)
