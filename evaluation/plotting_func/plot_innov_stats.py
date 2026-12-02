from dataclasses import dataclass
import numpy as np

import matplotlib.pyplot as plt
from typing import Dict, Tuple
from scipy.stats import norm
from matplotlib.lines import Line2D

from pathlib import Path

# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- Own modules
import ensemble4da.evaluation.metrics.innovation_diagnostics as innov_diag
from ensemble4da.plot_fct.add_letters import add_panel_letters as add_letters



title_ensgen_dict = {
    "wn":   "WhiteNoise",
    "rn":   "RedNoise",
    "nmc":  "NMC",
    "bv":   "Breeding",
    "era":  "ERA5Ens",
    "ctrl": "CTRL",
    "hybrid": "NMC_BV"
}
color_exp_dict_default = {
    "wn": "cyan",
    "rn": "tab:red",
    "nmc": "tab:orange",
    "bv": "tab:blue",
    "era": "tab:purple",
    "ctrl": "k",
    "hybrid": "gold"
}




# =========================
# Plot function
# =========================

def plot_innov_diagnostics(
    result: innov_diag.InnovDiagnosticsResult,
    chisq_figsize: Tuple[float, float] = (7,3),
    hist_grid: Tuple[int, int] = (2, 3),
    hist_figsize_per_panel: Tuple[float, float] = (6, 4),
    z_bins: int = 101,
    z_xlim: Tuple[float, float] = (-5, 5),
    chisq_logy: bool = False,
    show_gaussian_ref: bool = True,
    hist_logsclae: bool = False,
    fig_savedir:Path|None=None,
    xlim:float|None=None,
    color_exp_dict:dict=color_exp_dict_default,
    hist_range: None | tuple[float, float] = None,
    ylim_hist: float | None = 3e-3,
    show_innov:bool = False,
    add_panel_letters:bool = True,
    ):
    """
    Plot:
      1) normalized chi-square vs assimilation step
      2) pooled whitened innovation histograms per experiment

    Returns
    -------
    (fig_chi, ax_chi, fig_hist, axs_hist_flat)
    """

    # --- Chi-square figure
    fig_chi, ax_chi = plt.subplots(figsize=chisq_figsize)
    
    # handles for fig.legend above panel
    handle_by_label = {}

    for key, chi2_da in result.chisq_dict.items():
        color = color_exp_dict.get(key, "k")
        ax_chi.plot(
            chi2_da["t_assim"].values,
            chi2_da.values,
            alpha=0.8,
            color=color,
            marker="o", markersize=5
        )


        foo = title_ensgen_dict.get(key, None)
        label_legend = foo if foo is not None else key
        color = color_exp_dict.get(key, "k")
        if label_legend not in handle_by_label:
            handle_by_label[label_legend] = Line2D([0], [0], color=color, lw=2, label=label_legend)


    ax_chi.axhline(1.0, color="k", linestyle="--", linewidth=1)
    ax_chi.set_ylabel("$\\chi^2$", fontsize=14)

    ax_chi.tick_params(axis="y", labelsize=10)
    ax_chi.tick_params(axis="x", labelsize=10)
    
    # ax_chi.set_xlabel("Assimilation Step")
    # ax_chi.set_xticks([30, 60, 90, 120, 150, 180, 210])
    ax_chi.set_xticklabels(["0'","30'", "60'", "90'", "120'", "150'", "180'",])

    if chisq_logy:
        ax_chi.set_yscale("log")
    # ax_chi.legend()


    fig_chi.legend(
        handles=list(handle_by_label.values()),
        loc="upper center", ncol=3,  # adjust ncol
        bbox_to_anchor=(0.5, 1.15),
        fontsize=11,
        frameon=False
    )
    # fig_chi.tight_layout(rect=(0, 0, 1, 0.90))
    ax_chi.set_ylim(0,None)

    fig_chi.tight_layout()


    # -------------------------------------------------------------------------------------------------------
    # --- Histogram grid
    nrows, ncols = hist_grid
    fig_hist, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(hist_figsize_per_panel[0] * ncols, hist_figsize_per_panel[1] * nrows),
        sharey=True,
        sharex=True,
    )
    axs = np.array(axes).ravel()

    x = np.linspace(z_xlim[0], z_xlim[1], 500)
    normal_pdf = norm.pdf(x)

    IDX_UNUSED = 2
    TICKLABEL_FONT = 16
    AXISLABEL_FONT = 18
    LEGEND_FONT = 18

    for idx, (key, (z_whitened, _ranks)) in enumerate(result.innov_norm.items()):
                
        if idx >= 2:
            idx += 1

        if idx >= len(axs):
            break
        
        
        if hist_range is None:
            vmin = np.quantile(z_whitened, 0.01)
            vmax = np.quantile(z_whitened, 0.99)
            hist_range = (vmin, vmax)

        color = color_exp_dict.get(key, "k")
        axs[idx].hist(
            z_whitened,
            bins=z_bins,
            density=True,
            histtype="bar",
            linewidth=0.75,
            log=hist_logsclae,
            range=hist_range,
            alpha=0.8,
            edgecolor="white",
            color=color,
        )
    

        if show_gaussian_ref:
            gauss_label = r"$\mathcal{N}(0,1)$" if idx == 0 else None
            axs[idx].plot(x, normal_pdf, "k-", linewidth=1, label=gauss_label)
            axs[idx].legend(frameon=False, fontsize=LEGEND_FONT, loc=2)

        axs[idx].axvline(0, c="k", linewidth=1, alpha=0.75)
        axs[idx].set_xlim(hist_range)
        
        
        axs[idx].xaxis.set_tick_params(labelsize=TICKLABEL_FONT)
        axs[idx].yaxis.set_tick_params(labelsize=TICKLABEL_FONT)



        if idx >= (nrows - 1) * ncols:
            axs[idx].set_xlabel("Innovations", fontsize=AXISLABEL_FONT)
            # axs[idx].set_xlabel("Normalized innovations", fontsize=12)
        if idx % ncols == 0:
            axs[idx].set_ylabel("Relative frequency", fontsize=AXISLABEL_FONT)


        if xlim is not None:
            axs[idx].set_xlim(-xlim,xlim)
    

        # --- Plot text-box with metrics
        stats = (
            # f"N = {z_whitened.size}\n"
            rf"$\mu$  = {np.nanmean(z_whitened):.2f}"+"\n"
            rf"$\sigma$  = {np.nanstd(z_whitened):.2f}"+"\n"
            rf"$\chi^2$ = {np.mean(result.chisq_dict[key]):.2f}"
        )

        axs[idx].text(
            0.95,
            0.95,
            stats,
            transform=axs[idx].transAxes,
            va="top",
            ha="right",
            fontsize=LEGEND_FONT,
            bbox={
                "boxstyle": "round,pad=0.3",
                "alpha": 0.95,
                "facecolor": "white",
                "edgecolor": color,
            },
        )
        if ylim_hist is not None:
            axs[idx].set_ylim(ylim_hist)


        if show_innov:
            innov_raw = result.innov_dict[key]
            axs[idx].hist(
                innov_raw,
                bins=z_bins,
                density=True,
                histtype="step",
                linewidth=5,
                log=hist_logsclae,
                range=hist_range,
                alpha=0.4,
                # edgecolor="white",
                color="k",
            )
        


    # Turn off unused panels
    # used = len(result.innov_norm)
    # for j in range(used, len(axs)):
    #     axs[j].axis("off")
    axs[IDX_UNUSED].axis("off")
    if add_panel_letters and len(axes) > 1:
        axes_new = np.delete(axes, IDX_UNUSED)
        add_letters(axes_new, x=0.02, y=0.98,fontsize=LEGEND_FONT)
    axs[IDX_UNUSED].axis("off")


    fig_hist.tight_layout()

    if fig_savedir is not None:
        fig_hist.savefig(f'{fig_savedir}/innov_norm_rank_hist.png', dpi=200)
        fig_chi.savefig(f'{fig_savedir}/innov_norm_chi_sq.png', dpi=200)

    return fig_chi, ax_chi, fig_hist, axs



