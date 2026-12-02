import pandas as pd
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from typing import Dict, List
from pathlib import Path
import math
import ensemble4da.evaluation.metrics.forecast_scores as fc
from ensemble4da.plot_fct.add_letters import add_panel_letters as add_letters
import sklearn


from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.stats import gaussian_kde



title_ensgen_dict = {
    "wn":   "WhiteNoise",
    "rn":   "RedNoise",
    "nmc":  "NMC",
    "bv":   "Breeding",
    "era":  "ERA5Ens",
    "ctrl": "CTRL",
    "hybrid": "hybrid",
    "hybrid2": "hybrid2",
}
color_exp_dict_default = {
    "wn": "#ffae42",    # orange yellow
    "rn": "#CF1601",    # spectrum red
    "nmc": "#808000",   # olive
    "bv": "#0000FF",    # blue
    "era": "#9c52f2",   # aconite violet
    "ctrl": "k",
    "hybrid": "gold",
    "hybrid2": "tab:green",
}



# ==============================================================================================================
# ==============================================================================================================
# --- Plot metrics that are given as timeseries (RMSE / CRPS) for both validation and assimilation data
# -------------------------------------------------------------------------------------------------------

def panel_timeseries_metric(
    metric_dict: Dict[str, pd.DataFrame],
    metric_name:str,
    color_exp_dict:dict,
    ax=None,
    z_lev: str | int = "all",
    station: str = "all",
    plot_spread: bool = True,
    show_avg_metric: bool = True,
    diff_to_ctrl:bool = False,
    time_axis: str = "relative",
    ymin:float|None=None,
    ymax:float|None=None,
    save_dir: Path | None = None,
    ):
    """
    Plot a metric (RMSE / CRPS) time series into `ax` (single panel). Returns (fig, ax, handles)
    where handles are proxy line handles for a single shared fig.legend.

    Notes
    -----
    - If `ax` is provided: no new figure is created and no fig.legend is drawn.
    - If `ax` is None and station='all': a new (fig, ax) is created.
    - If station='individual' (multi-panels): you'd pass an array of axes; see note at bottom.
    """
    def shift_time(da_time, dt_min=-10):
        return da_time + pd.Timedelta(minutes=dt_min)
        


    # --- Set up axes
    if ax is None:
        print("yass")
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.figure

    # ------------------
    # --- 2) Plot + collect per-panel text lines + global handles
    # ------------------
    # handles for fig.legend above panel
    handle_by_label = {}

    # fixed width for aligned method names inside the panel box
    w = max(len(k.upper()) for k in metric_dict.keys())

    # per-panel lines for ax.text
    lines = []

    lw=2

    for ensgen, metric_vals in metric_dict.items():
        color = color_exp_dict[ensgen.lower()]

        # --- Plot metric
        if diff_to_ctrl:
            diff = metric_vals["metric"] - metric_dict["ctrl"]["metric"]
            ax.plot(metric_vals["time_array"], diff, color=color, marker="o", markersize=4, linewidth=lw)
        else:
            time = shift_time(metric_vals["time_array"], dt_min=-10)
            ax.plot(time, metric_vals["metric"], color=color, marker="o", markersize=4, linewidth=lw)

        # --- Plot spread (but NOT for control data)
        if plot_spread and ensgen != "ctrl":
            ax.plot(
                shift_time(metric_vals["time_array"],-10), 
                metric_vals["spread"], 
                color=color, 
                alpha=0.75, 
                linestyle="--")

        # --- Global legend handles (name and color of ensgen lines)
        label = ensgen.upper()
        
        title_method = title_ensgen_dict.get(ensgen, None)
        label_legend = title_method if title_method is not None else ensgen
        
    
        if label_legend not in handle_by_label:
            handle_by_label[label_legend] = Line2D([0], [0], color=color, lw=2, label=label_legend)

        # in-panel text line
        if plot_spread:
            sprd = f"({metric_vals['spread_tot']:.2f})" if ensgen != "ctrl" else "( - )"
            lines.append(f"{label:<{w}}: {metric_vals['metric_tot']:>5.2f} {sprd}")
        else:
            lines.append(f"{label:<{w}}: {metric_vals['metric_tot']:>5.2f}")


    # ------------------
    # --- 3) In-panel metric-legend  (per panel)
    # ------------------
    if show_avg_metric:
        ncol_leg = 2
        colsep = "    "  # 4 spaces between columns (with monospace this is stable)

        n = len(lines)
        nrow_leg = math.ceil(n / ncol_leg)

        cols = [lines[i * nrow_leg : (i + 1) * nrow_leg] for i in range(ncol_leg)]
        for c in cols:
            c += [""] * (nrow_leg - len(c))

        legend_text = "\n".join(
            colsep.join(cols[j][i] for j in range(ncol_leg)).rstrip()
            for i in range(nrow_leg)
        )

        ax.text(
            0.012, 0.985, legend_text,
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=10,
            family="DejaVu Sans Mono",
            color="0.15",
            linespacing=1.15,
            bbox=dict(
                boxstyle="round,pad=0.22,rounding_size=0.10",
                fc="white",
                ec="none",
                alpha=0.80
            ),
        )

    # ------------------
    # --- 4) cosmetics
    # ------------------
    ax.grid(alpha=0.25)

    # --- Adjust time-axis
    if time_axis == "absolute":
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    elif time_axis == "relative":
        start = pd.Timestamp("1996-01-01 00:00")
        start_num = mdates.date2num(start.to_pydatetime())
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda val, pos: f"{int(round((val - start_num) * 24 * 60))}'")
        )
    else:
        raise ValueError(f"'time_axis' must either be realative or absolute, not {time_axis}")

    from matplotlib.ticker import MultipleLocator
    ax.xaxis.set_minor_locator(MultipleLocator(2))

    # -- Set y-axis limits
    ymin = ymin * 0.8  if ymin is not None else ymin
    if show_avg_metric:
        ymax = ymax * 1.25 if ymax is not None else ymax
    else:
        ymax = ymax
    ax.set_ylim(ymin, ymax)

    # --- Save-FIG LOGIC: Only save if fig created here (i.e if ax is passed <--> avoid overwriting in multipanel workflows)
    if save_dir is not None and ax is not None and ax.figure is fig and ax is fig.axes[0] and len(fig.axes) == 1:
        if isinstance(z_lev, int):
            metric_name += f"_{z_lev}m"
        if station != "all":
            metric_name += f"_{station}"
        fig.savefig(f"{save_dir}/{metric_name}.png", dpi=200)


    return fig, ax, list(handle_by_label.values())




def plot_timeseries_metric(
        metric_dict: Dict[str, Dict[str, pd.DataFrame]],
        metric_name:str,
        color_exp_dict:dict,
        time_axis="relative",
        plot_spread=False,
        show_avg_metric=True,
        diff_to_ctrl=False,
        unit="m/s",
        ymin=0,
        ymax=None,
        add_panel_letters:bool = True,
        figname:str|None=None,
        fig_savedir:Path|None=None,
        ):
    
    LABEL_FONT = 11
    

    # Make sure we can iterate over metric dict
    if not isinstance(metric_dict, Dict):
        raise ValueError("Metric dict must be a dict of a dict. The outer dict's key is the description of the data (e.g. assimilation / validatiomn)")

    if time_axis!="relative" and time_axis!="absolute":
        raise ValueError(f"'time_axis' must either be realative or absolute, not {time_axis}")

    # -- Evaluate maximal axis value
    if ymax is None:
        ymax=0
        for data_type, ensgen_dicts in metric_dict.items():
            for ensgen, df_innov in ensgen_dicts.items():
                ymax_new = df_innov["metric"].max()
                if ymax_new>ymax:
                    ymax=ymax_new
    if ymin is None:
        ymin = np.inf
        for data_type, ensgen_dicts in metric_dict.items():
            for ensgen, df_innov in ensgen_dicts.items():
                ymin_new = df_innov["metric"].min()
                if ymin_new<ymin:
                    ymin=ymin_new

    # ymax += ymax/10

    ncols = len(metric_dict)
    fig, axs = plt.subplots(ncols=ncols, figsize=(5*ncols, 5), sharey=True)

    axs = [axs] if ncols==1 else axs

    
    handles = []
    for i, (data_type, datadict) in enumerate(metric_dict.items()):
        _, _, handle = panel_timeseries_metric(
            datadict, 
            metric_name, 
            time_axis=time_axis, 
            ax=axs[i], 
            plot_spread=plot_spread,
            show_avg_metric=show_avg_metric,
            diff_to_ctrl=diff_to_ctrl,
            ymin=ymin,
            ymax=ymax,
            save_dir=None,
            color_exp_dict=color_exp_dict)
        
        handles.append(handle)

        if i==0:
            axs[0].set_ylabel(f"{metric_name.upper()} [{unit}]", fontsize=LABEL_FONT)
        axs[i].set_title(data_type, y=1.01)

        axs[i].tick_params(axis="y", labelsize=LABEL_FONT)
        axs[i].tick_params(axis="x", labelsize=LABEL_FONT)

    # Shared legend: merge & deduplicate
    flat_handles = sum(handles, [])
    handle_by_label = {h.get_label(): h for h in flat_handles}
    fig.legend(
        handles=list(handle_by_label.values()),
        loc="upper center", ncol=3,  # adjust ncol
        bbox_to_anchor=(0.5, 1.01),
        fontsize=LABEL_FONT,
        frameon=False
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))

    if len(axs) > 1:
        add_letters(axs)

    # --- Saving figure
    if fig_savedir is not None:
        if figname is None:
            figname = f"{metric_name}"

        fig.savefig(f"{fig_savedir}/{figname}.png", dpi=200)






# ==============================================================================================================
# ==============================================================================================================

# --- Plot Histogram Data
# ---------------------------



def plot_talagrand_hist_split(
        rank_histogram: Dict[str, Dict[str, np.ndarray]],
        log_yscale:bool=False,
        savename:str|None=None,
        fig_savedir:Path|None=None,
        color_exp_dict:dict=color_exp_dict_default
        ):


    totplots = len(rank_histogram)

    ncols = 3 if totplots > 3 else totplots
    nrows = int(np.ceil(totplots/ncols))

    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols,
        figsize=(4.8*ncols, 3.0*nrows),
        sharex=True, sharey=True
    )

    axes = axes.flatten()
    for i, (key, hists) in enumerate(rank_histogram.items()):
        ax = axes[i]

        if key=="ctrl":
            ax.remove()
            continue

        c = color_exp_dict.get(key, None)

        # Normalize to probability
        early_p = hists["early"] / hists["early"].sum()
        late_p  = hists["late"]  / hists["late"].sum()

        nbins = early_p.size 
        x = np.arange(nbins)
        width = 0.38

        # early (solid)
        ax.bar(x - width/2, early_p, width=width, color=c, alpha=0.75, label="early")
        # late (same color, hatched)
        ax.bar(x + width/2, late_p, width=width, color=c, alpha=0.75, hatch="//", edgecolor="black", label="late")
        # uniform reference
        ax.axhline(1.0 / nbins, color="k", alpha=0.35, ls="--")

        ax.set_title(key)
        ax.grid(True, axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if log_yscale: 
            ax.set_yscale("log")

        if i % ncols == 0:
            ax.set_ylabel("Probability")
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("Rank Bin")

        # legend only once
        if i == 0:
            ax.legend(frameon=False, loc="upper right")

    # hide unused panels
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        f"{savename.replace("_", " ")}\n"
        "solid = early spin-up, hatched = late / free forecast",
        y=1.02
    )
    fig.tight_layout()

    if fig_savedir is not None:
        if savename is None:
            savename="Talagrand_Histogram"
        fig.savefig(f"{fig_savedir}/{savename}.png")





def plot_talagrand_hist(
        rank_histogram: Dict[str,np.ndarray],
        log_yscale:bool=False,
        savename:str|None=None,
        fig_savedir:Path|None=None,
        color_exp_dict:dict=color_exp_dict_default
        ):


    totplots = len(rank_histogram)

    ncols = 3 if totplots > 3 else totplots
    nrows = int(np.ceil(totplots/ncols))

    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols,
        figsize=(4.8*ncols, 3.0*nrows),
        sharex=True, sharey=True
    )

    axes = axes.flatten()
    for i, (key, hists) in enumerate(rank_histogram.items()):
        ax = axes[i]

        if key=="ctrl":
            ax.remove()
            continue

        c = color_exp_dict.get(key, None)

        # Normalize to probability
        p = hists / hists.sum()
        nbins = p.size 
        x = np.arange(nbins)
        width = 0.75

        # early (solid)
        ax.bar(x, p, width=width, color=c, alpha=0.75)
        
        # uniform reference
        ax.axhline(1.0 / nbins, color="k", alpha=0.35, ls="--")

        ax.set_title(title_ensgen_dict[key])
        ax.grid(True, axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if log_yscale: 
            ax.set_yscale("log")

        if i % ncols == 0:
            ax.set_ylabel("Probability")
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("Rank Bin")

    # hide unused panels
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"{savename.replace("_", " ")}", y=1.02)
    fig.tight_layout()

    if fig_savedir is not None:
        if savename is None:
            savename="Talagrand_Histogram"
        fig.savefig(f"{fig_savedir}/{savename}.png")









def plot_pred_vs_truth(
    df,
    ax,
    ensgen_key,
    pred_col="Hxf_bar",
    obs_col="y",
    bins=40,
    show_scores=True,
    color_exp_dict:dict=color_exp_dict_default
):

    y = np.asarray(df[obs_col], dtype=float)   # truth
    x = np.asarray(df[pred_col], dtype=float)  # pred

    mask = np.isfinite(y) & np.isfinite(x)
    y = y[mask]
    x = x[mask]
    nr_samples = y.size

    # --- Base color for this experiment
    base_color = color_exp_dict[ensgen_key]

    # --- Build a visible gradient from light-tinted base color to full base color
    #     (not fading fully to white, so sparse points remain visible)
    rgb = np.array(to_rgb(base_color))
    light_rgb = 0.35 * rgb + 0.65 * np.ones(3)   # lightened, but still visible
    cmap = LinearSegmentedColormap.from_list(
        f"density_{ensgen_key}",
        [light_rgb, rgb]
    )

    # ---- Density-colored scatter
    if nr_samples > 1:
        xy = np.vstack([y, x])
        z = gaussian_kde(xy)(xy)

        # Sort so dense points are plotted last
        idx = np.argsort(z)
        y_plot = y[idx]
        x_plot = x[idx]
        z_plot = z[idx]

        ax.scatter(y_plot, x_plot, c=z_plot, cmap=cmap, s=8, edgecolors="none", alpha=0.85,)
    else:
        ax.scatter( y, x, s=8, edgecolors="none", color=base_color, alpha=0.85)

    # --- Plot diagonal
    lo = np.nanmin([y.min(), x.min()])
    hi = np.nanmax([y.max(), x.max()])
    pad = 0.03 * (hi - lo) if hi > lo else 1.0
    lo -= pad
    hi += pad
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, alpha=0.7)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")

    # --- LinReg
    slope, intercept = np.polyfit(y, x, 1)

    # Pearson correlation coefficient = \sum_i[(x_i-\overline{x}) (y_i-\overline{y})] / sqrt(\sum_i[((x_i-\overline{x})**2 (y_i-\overline{y})**2])
    pearson_r = np.corrcoef(y, x)[0, 1]

    # r2-score = 1 - RSS/TSS          RSS = sum_i (y_i - \hat{y_i}): Sum of squares of residuals  ||   TSS = sum_i (y_i-\overline{y_i}): total sum of squares
    r2 = sklearn.metrics.r2_score(x, y,)

    x_line = np.linspace(lo, hi, 100)
    ax.plot(
        x_line,
        slope * x_line + intercept,
        color="darkred",
        lw=1,
        alpha=0.5,
        zorder=0,
        linestyle="--",
    )

    # ---- Create axes outside
    divider = make_axes_locatable(ax)
    ax_histx = divider.append_axes("top", size="25%", pad=0.1, sharex=ax)
    ax_histy = divider.append_axes("right", size="25%", pad=0.1, sharey=ax)

    # -- turn-off ticks for histograms
    ax_histx.tick_params(
        axis="both", which="both",
        bottom=False, top=False,
        left=False, right=False,
        labelbottom=False, labelleft=False
    )

    ax_histy.tick_params(
        axis="both", which="both",
        bottom=False, top=False,
        left=False, right=False,
        labelbottom=False, labelleft=False
    )

    # ---- Histograms ----
    ax_histx.hist(y, bins=bins, color="tab:green", alpha=0.5)
    ax_histy.hist(
        x, bins=bins, orientation="horizontal",
        color=base_color, alpha=0.75
    )

    # Remove ticks / spines for clean look
    ax_histx.tick_params(axis="x", labelbottom=False)
    ax_histx.tick_params(axis="y", left=False, labelleft=False)
    ax_histy.tick_params(axis="y", labelleft=False)
    ax_histy.tick_params(axis="x", bottom=False, labelbottom=False)

    for spine in ax_histx.spines.values():
        spine.set_visible(False)
    for spine in ax_histy.spines.values():
        spine.set_visible(False)

    # ---- Scores ----
    if show_scores:
        rmse = fc.rmse(true=y, pred=x)
        rmsd = fc.rmsd(true=y, pred=x)
        mbe = fc.mbe(true=y, pred=x)
        mae = fc.mae(true=y, pred=x)

        txt = (
            f"RMSE = {rmse:.2f}\n"
            # f"RMSD = {rmsd:.2f}\n"
            f"MBE  = {mbe:.2f}\n"
            # f"MAE  = {mae:.2f}\n"
            # f"Slope = {slope:.2f}\n"
            # rf"$\rho$ = {pearson_r:.3f}\n"
            f"$R^2$ = {r2:.3f}\n"
            f"N: {nr_samples}"
        )

        ax.text(
            0.02, 0.98, txt,
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.35",
                fc="white", ec="0.3", alpha=0.9
            ),
        )

    return ax, nr_samples