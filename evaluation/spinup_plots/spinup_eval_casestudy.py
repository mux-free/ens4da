
#%%
%load_ext autoreload
%autoreload 2

#%%
 
from dataclasses import dataclass, field
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import matplotlib as mpl
from pathlib import Path
from datetime import datetime, timedelta
from typing import Any, Literal
import warnings

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import ensemble4da.plot_fct.grasp_on_geomap as geo
import ensemble4da.evaluation.plotting_func.spectral_plots as specplot
import plotting_analysis.spectral as spectral 
from utils.utils_plotting import add_cb
from utils.util import unstagger_u_v



from ensemble4da.plot_fct.plot_style import apply_style

apply_style()



#%%

basedir=Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments")

color_exp_dict = {
    "wn": "cyan",
    "rn": "tab:red",
    "nmc": "tab:orange",
    "bv": "tab:blue",
    "era": "tab:purple",
    "ctrl": "k"
}


method_dict_default = {
    "rn": "rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "wn": "wn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "nmc": "nmc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "era": "era_ne20pm_Nx256dx2000",
    "bv": "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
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


#%%
# =============================================================================
# Configuration
# =============================================================================

@dataclass(frozen=True)
class CaseConfig:
    date: str
    basedir: Path
    savedir_base: Path
    method_dirs: dict[str, str]
    n_members: int = 10
    spinup_hours: int = 4
    bv_cycle_minutes: int = 30
    bv_final_cycle: int = 8

    # -- plotting settings
    plot_first: bool = True
    plot_intermediate: bool = True
    plot_final_prior_rescale: bool = True
    plot_final_rescaled: bool = True


    @property
    def date_dt(self) -> datetime:
        return datetime.strptime(self.date, "%Y%m%d_%H")

    @property
    def spinup_start_dt(self) -> datetime:
        return self.date_dt - timedelta(hours=self.spinup_hours)

    @property
    def members(self) -> range:
        return range(1, self.n_members + 1)


@dataclass(frozen=True)
class SpectralPlotConfig:
    dx_m: float = 2000.0
    crop: dict[str, slice] = field(
        default_factory=lambda: {"xf": slice(64, 192), "yf": slice(64, 192)}
    )
    pre_multiplied: bool = True
    ylim: tuple[float, float] = (2e-6, 1e-1)
    xlim: tuple[float, float] | None = None
    grid_alpha: float = 0.4


@dataclass(frozen=True)
class SpectralState:
    name: str
    label: str | None
    source: Literal["restart_ic", "restart_out", "bv_cycle", "simdata_time"]
    linestyle: str = "solid"
    alpha: float = 0.8
    fill_alpha: float = 0.25
    spread: bool = True
    cycle: int | None = None
    time_index: int | None = None
    rescale_sigma: float | None = None
    zorder: int = 2


@dataclass
class SpectrumResult:
    state: SpectralState
    lam_km: np.ndarray
    kvals: np.ndarray
    mean: np.ndarray
    std: np.ndarray | None
    member_spectra: np.ndarray
    mean_field: xr.DataArray | None = None


# =============================================================================
# Path helpers
# =============================================================================

def _spinup_subpath(case: CaseConfig) -> list[str]:
    return case.spinup_start_dt.strftime("%Y/%m/%d/%H").split("/")


def get_method_root(case: CaseConfig, method: str, bv_flag: bool = False) -> Path:
    method_dir = case.method_dirs[method]

    if bv_flag:
        root = case.basedir / case.date / method_dir / "breeding" / "run"
    else:
        root = case.basedir / case.date / method_dir / "data_assim" / "spinup"

    return root.joinpath(*_spinup_subpath(case))


def get_member_dir(base_dir: Path, member: int | None) -> Path:
    if member is None:
        return base_dir
    return Path(f"{base_dir}_m{member:02d}")


def get_simdata_path(case: CaseConfig, method: str, member: int | None = None) -> Path:
    base = get_method_root(case, method, bv_flag=False)
    return get_member_dir(base, member) / "graspOutSimdata.000.nc"


def get_restart_paths(
    case: CaseConfig,
    method: str,
    member: int,
    source: Literal["restart_ic", "restart_out"],
) -> tuple[Path, Path]:
    base = get_method_root(case, method, bv_flag=False)

    if source == "restart_ic":
        fname_ctrl = "graspInRestart_spinup.000.nc"
        fname_memb = "graspInRestart_spinup.000.nc"
    elif source == "restart_out":
        fname_ctrl = "IC_control_t0.000.nc"
        fname_memb = "graspOutRestart.000.nc"
    else:
        raise ValueError(f"Unsupported restart source: {source}")

    ctrl_path = get_member_dir(base, None) / fname_ctrl
    memb_path = get_member_dir(base, member) / fname_memb

    return ctrl_path, memb_path


def get_bv_restart_filename(case: CaseConfig, cycle: int) -> str:
    """
    BV convention used here:

    - cycles 0..7 use graspInRestart_<timestamp>.000.nc
    - final cycle 8 always uses graspIC_t0.000.nc
    """
    if cycle == case.bv_final_cycle:
        return "graspIC_t0.000.nc"

    timing = (
        case.date_dt
        + timedelta(minutes=case.bv_cycle_minutes * cycle)
        - timedelta(hours=case.spinup_hours)
    )
    timestamp = timing.strftime("%Y%m%d%H%M")

    return f"graspInRestart_{timestamp}.000.nc"


def get_bv_restart_paths(
    case: CaseConfig,
    member: int,
    cycle: int,
) -> tuple[Path, Path]:
    base = get_method_root(case, "bv", bv_flag=True)
    fname = get_bv_restart_filename(case, cycle)

    ctrl_path = get_member_dir(base, None) / fname
    memb_path = get_member_dir(base, member) / fname

    return ctrl_path, memb_path


# =============================
# Perturbation helpers
# =============================

def _rescale_da(da: xr.DataArray, sigma: float) -> xr.DataArray:
    std = da.std()

    if float(std) == 0.0:
        raise ValueError("Cannot rescale perturbation with zero standard deviation.")
    return da / std * sigma



def _M_from_dataset(ds: xr.Dataset) -> xr.DataArray:
    ds_unstag = unstagger_u_v(ds, xfoffset=None, yfoffset=None)
    return np.hypot(ds_unstag["u"], ds_unstag["v"]).rename("M")


def _load_M_difference(
    ctrl_path: Path,
    memb_path: Path,
    time_index: int | None = None,
) -> xr.DataArray:
    
    with xr.open_dataset(ctrl_path) as ds_ctrl_raw, xr.open_dataset(memb_path) as ds_memb_raw:
        if time_index is not None:
            ds_ctrl_raw = ds_ctrl_raw.isel(time=time_index)
            ds_memb_raw = ds_memb_raw.isel(time=time_index)

        M_ctrl = _M_from_dataset(ds_ctrl_raw)
        M_memb = _M_from_dataset(ds_memb_raw)

        da_pert = (M_memb - M_ctrl).rename("M_pert")
        da_pert = da_pert.load()

    return da_pert


def load_perturbation(
    case: CaseConfig,
    method: str,
    member: int,
    state: SpectralState,
) -> xr.DataArray:
    if state.source in {"restart_ic", "restart_out"}:
        ctrl_path, memb_path = get_restart_paths(
            case,
            method,
            member,
            source=state.source,
        )

        da = _load_M_difference(ctrl_path, memb_path)

    elif state.source == "bv_cycle":
        if state.cycle is None:
            raise ValueError("BV state requires `cycle`.")

        ctrl_path, memb_path = get_bv_restart_paths(
            case,
            member,
            cycle=state.cycle,
        )

        da = _load_M_difference(ctrl_path, memb_path)

    elif state.source == "simdata_time":
        if state.time_index is None:
            raise ValueError("Simdata state requires `time_index`.")

        ctrl_path = get_simdata_path(case, method, member=None)
        memb_path = get_simdata_path(case, method, member=member)

        da = _load_M_difference(
            ctrl_path,
            memb_path,
            time_index=state.time_index,
        )

    else:
        raise ValueError(f"Unsupported spectral state source: {state.source}")

    if state.rescale_sigma is not None:
        da = _rescale_da(da, sigma=state.rescale_sigma)

    return da


# =============================================================================
# Spectrum computation
# =============================================================================

def compute_spectra(da):

    if "zf" in da.dims:
        bins_list = []
        kvals_ref = None

        for z in da["zf"].values:
            da_z = da.sel(zf=z)
            bins_f, kvals_f = spectral.S_kh(da_z)

            if kvals_ref is None:
                kvals_ref = kvals_f
            elif not np.allclose(kvals_f, kvals_ref):
                raise ValueError("k-values differ between ensemble members, cannot average safely.")

            bins_list.append(bins_f)

        bins_mean = np.mean(np.stack(bins_list, axis=0), axis=0)
        return bins_mean, kvals_ref
    
    else:
        bins_f, kvals_f = spectral.S_kh(da)
        return bins_f, kvals_f


def prepare_for_spectra(
    da: xr.DataArray,
    cfg: SpectralPlotConfig,
) -> xr.DataArray:
    """
    Crop in horizontal space only.

    Vertical levels are untouched, so spectra are computed over
    all height levels.
    """
    indexers: dict[str, slice] = {}

    for dim, slc in cfg.crop.items():
        if dim in da.dims:
            indexers[dim] = slc

    if indexers:
        da = da.isel(indexers)

    return da


def wavelength_from_kvals(
    da_spec: xr.DataArray,
    kvals: np.ndarray,
    dx_m: float,
) -> np.ndarray:
    if "yf" in da_spec.sizes:
        n = da_spec.sizes["yf"]
    elif "y" in da_spec.sizes:
        n = da_spec.sizes["y"]
    else:
        raise ValueError(
            "Could not infer horizontal domain size. Expected dimension `yf` or `y`."
        )

    L_m = n * dx_m
    return (L_m / kvals) / 1000.0


def compute_single_spectrum(
    da: xr.DataArray,
    cfg: SpectralPlotConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    da_spec = prepare_for_spectra(da, cfg)

    bins, kvals = compute_spectra(da_spec)
    bins = np.asarray(bins)
    kvals = np.asarray(kvals)

    lam_km = wavelength_from_kvals(
        da_spec,
        kvals,
        dx_m=cfg.dx_m,
    )

    return bins, kvals, lam_km


def compute_ensemble_spectrum(
    case: CaseConfig,
    method: str,
    state: SpectralState,
    cfg: SpectralPlotConfig,
    *,
    return_mean_field: bool = True,
) -> SpectrumResult:
    member_spectra: list[np.ndarray] = []
    member_fields: list[xr.DataArray] = []

    lam_km_ref: np.ndarray | None = None
    kvals_ref: np.ndarray | None = None

    for member in case.members:
        da = load_perturbation(
            case,
            method,
            member,
            state,
        )

        spectrum, kvals, lam_km = compute_single_spectrum(da, cfg)

        member_spectra.append(spectrum)

        if return_mean_field:
            member_fields.append(da)

        if lam_km_ref is None:
            lam_km_ref = lam_km
            kvals_ref = kvals
        else:
            if not np.allclose(kvals_ref, kvals):
                raise ValueError(
                    f"Inconsistent spectral wavenumbers for method={method}, "
                    f"state={state.name}, member={member}."
                )

    spectra_arr = np.stack(member_spectra, axis=0)

    spectra_mean = np.mean(spectra_arr, axis=0)
    spectra_std = (
        np.std(spectra_arr, axis=0, ddof=1)
        if spectra_arr.shape[0] > 1 and state.spread
        else None
    )

    mean_field = None
    if return_mean_field:
        member_coord = xr.DataArray(
            list(case.members),
            dims="member",
            name="member",
        )
        mean_field = xr.concat(member_fields, dim=member_coord).mean("member")

    assert lam_km_ref is not None
    assert kvals_ref is not None

    return SpectrumResult(
        state=state,
        lam_km=lam_km_ref,
        kvals=kvals_ref,
        mean=spectra_mean,
        std=spectra_std,
        member_spectra=spectra_arr,
        mean_field=mean_field,
    )


# =============================================================================
# State definitions
# =============================================================================

def get_standard_spinup_states(
    before_source: Literal["restart_ic", "simdata_time"] = "restart_ic",
    include_before_spinup: bool = True,
    rescale_sigma: float = 0.5,
    plot_first: bool = True,
    plot_final_prior_rescale: bool = True,
    plot_final_rescaled: bool = True,
) -> list[SpectralState]:

    states: list[SpectralState] = []

    if include_before_spinup and plot_first:
        states.append(
            SpectralState(
                name="before_spinup",
                label="Before SpinUp",
                source=before_source,
                time_index=0 if before_source == "simdata_time" else None,
                linestyle="dotted",
                alpha=0.7,
                fill_alpha=0.3,
                spread=True,
            )
        )

    if plot_final_prior_rescale:
        states.extend(
            [
                SpectralState(
                    name="after_spinup",
                    label="After SpinUp",
                    source="restart_out",
                    linestyle="dashed",
                    alpha=0.8,
                    fill_alpha=0.5,
                    spread=False,
                )
            ]
        )
            
    if plot_final_rescaled:
         states.extend(
            [
                SpectralState(
                    name="after_spinup_rescaled",
                    label="After SpinUp + Rescaled",
                    source="restart_out",
                    linestyle="solid",
                    alpha=0.9,
                    fill_alpha=0.8,
                    spread=True,
                    rescale_sigma=rescale_sigma,
                )
            ]
        )

    return states


def get_bv_states(
    final_cycle: int = 8,
    final_rescale_sigma: float | None = 0.5,
    plot_first: bool = True,
    plot_intermediate: bool = True,
    plot_final_prior_rescale: bool = True,
    plot_final_rescaled: bool = True,
) -> list[SpectralState]:
    
    
    states: list[SpectralState] = []

    for cycle in range(final_cycle + 1):
        is_first = cycle == 0
        is_final = cycle == final_cycle
        is_intermediate = not is_first and not is_final


        if is_first:
            if not plot_first:
                continue
            label = "BV cycle 0" #"BV cycle 0-8"
            linestyle = "dotted"
            spread = True
            alpha = 0.85
            fill_alpha = 0.3
            zorder = 3
            rescale_sigma = None

        elif is_final:
            if not plot_final_prior_rescale:
                continue
            label = "BV final"
            linestyle = "dashed"
            spread = True
            alpha = 0.95
            fill_alpha = 0.5
            rescale_sigma = None
            zorder = 4

        elif is_intermediate:
            if not plot_intermediate:
                continue
            label = None,
            linestyle = "dotted"
            spread = False
            alpha = 0.25 + cycle*0.05
            fill_alpha = 0.0
            rescale_sigma = None
            zorder = 1

        else:
            raise ValueError(f"cycle {cycle} is neither first, intermeidate nor final")

        states.append(
            SpectralState(
                name=f"bv_cycle_{cycle}",
                label=label,
                source="bv_cycle",
                cycle=cycle,
                linestyle=linestyle,
                spread=spread,
                alpha=alpha,
                fill_alpha=fill_alpha,
                rescale_sigma=rescale_sigma,
                zorder=zorder,
            )
        )

    if plot_final_rescaled:
        states.append(
            SpectralState(
                name=f"bv_final_rescaled",
                label="BV final rescaled",
                source="bv_cycle",
                cycle=8,
                linestyle="solid",
                spread=True,
                alpha=0.95,
                fill_alpha=0.8,
                rescale_sigma=final_rescale_sigma,
                zorder=6,
            )
        )


    return states



def get_default_states(
    method: str,
    case: CaseConfig,
    *,
    rescale_sigma: float = 0.5,
    include_before_spinup: bool = True,
) -> list[SpectralState]:

    if method == "bv":
        return get_bv_states(
            final_cycle=case.bv_final_cycle,
            final_rescale_sigma=rescale_sigma,
            plot_first=case.plot_first,
            plot_intermediate=case.plot_intermediate,
            plot_final_prior_rescale=case.plot_final_prior_rescale,
            plot_final_rescaled=case.plot_final_rescaled
            )

        
    before_source = "simdata_time" if method == "era" else "restart_ic"

    return get_standard_spinup_states(
        before_source=before_source,
        include_before_spinup=include_before_spinup,
        rescale_sigma=rescale_sigma,
        plot_first=case.plot_first,
        plot_final_prior_rescale=case.plot_final_prior_rescale,
        plot_final_rescaled=case.plot_final_rescaled
    )

# =============================================================================
# Plotting
# =============================================================================

def plot_spectrum_result(
    ax: plt.Axes,
    result: SpectrumResult,
    cfg: SpectralPlotConfig,
    *,
    color: str | None = None,
) -> None:
    state = result.state

    multiplier = result.kvals if cfg.pre_multiplied else 1.0
    y = multiplier * result.mean

    label = state.label if state.label is not None else "_nolegend_"

    ax.loglog(
        result.lam_km,
        y,
        color="k",
        linestyle=state.linestyle,
        alpha=state.alpha,
        label=label,
        zorder=state.zorder,
    )

    if result.std is not None:
        y_lower = multiplier * (result.mean - result.std)
        y_upper = multiplier * (result.mean + result.std)

        # Avoid invalid values on log axes.
        y_lower = np.where(y_lower > 0, y_lower, np.nan)
        y_upper = np.where(y_upper > 0, y_upper, np.nan)

        ax.fill_between(
            result.lam_km,
            y_lower,
            y_upper,
            color=color,
            alpha=state.fill_alpha,
            zorder=0,
        )


def format_spectrum_axis(
    ax: plt.Axes,
    cfg: SpectralPlotConfig,
    axislabel_fontsize=None,
    ticklabel_fontsize=None
) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")

    if cfg.xlim is not None:
        ax.set_xlim(*cfg.xlim)
    else:
        # Match your previous convention: large wavelengths on the left.
        xmin = 1
        xmax = ax.get_xlim()[1]
        ax.set_xlim(xmax, xmin)

    ax.set_ylim(*cfg.ylim)

    ax.grid(True, alpha=cfg.grid_alpha)
    ax.set_xlabel("Wavelength [km]", fontsize=axislabel_fontsize)

    if cfg.pre_multiplied:
        ax.set_ylabel("k * S(k)", fontsize=axislabel_fontsize)
    else:
        ax.set_ylabel("S(k)", fontsize=axislabel_fontsize)

    if ticklabel_fontsize is not None:
        ax.xaxis.set_tick_params(labelsize=ticklabel_fontsize)
        ax.yaxis.set_tick_params(labelsize=ticklabel_fontsize)


def compute_method_spectra(
    case: CaseConfig,
    method: str,
    cfg: SpectralPlotConfig,
    states: list[SpectralState] | None = None,
    return_mean_fields: bool = True,
    include_before_spinup: bool = True,
    skip_missing: bool = True,
) -> tuple[list[SpectrumResult], dict[str, xr.DataArray]]:

    if states is None:
        states = get_default_states(
            method,
            case,
            include_before_spinup=include_before_spinup,
        )

    results: list[SpectrumResult] = []
    mean_fields: dict[str, xr.DataArray] = {}

    for state in states:
        try:
            result = compute_ensemble_spectrum(
                case,
                method,
                state,
                cfg,
                return_mean_field=return_mean_fields,
            )

        except (FileNotFoundError, OSError) as exc:
            if skip_missing:
                warnings.warn(
                    f"Skipping method={method}, state={state.name}: missing data. "
                    f"Original error: {exc}"
                )
                continue
            raise

        results.append(result)

        if result.mean_field is not None:
            mean_fields[state.name] = result.mean_field

    return results, mean_fields



def plot_method_spectra(
    case: CaseConfig,
    method: str,
    cfg: SpectralPlotConfig,
    states: list[SpectralState] | None = None,
    color_by_method: dict[str, str] | None = None,
    ax: plt.Axes | None = None,
    return_mean_fields: bool = True,
    include_before_spinup: bool = True,
    skip_missing: bool = True,
    axislabel_fontsize=None,
    ticklabel_fontsize=None,
) -> tuple[plt.Figure, plt.Axes, list[SpectrumResult], dict[str, xr.DataArray]]:
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4))
    else:
        fig = ax.figure

    color = None
    if color_by_method is not None:
        color = color_by_method.get(method)

    results, mean_fields = compute_method_spectra(
        case,
        method,
        cfg,
        states=states,
        return_mean_fields=return_mean_fields,
        include_before_spinup=include_before_spinup,
        skip_missing=skip_missing,
    )


    for result in results:
        plot_spectrum_result(
            ax,
            result,
            cfg,
            color=color,
        )

    format_spectrum_axis(ax, cfg, axislabel_fontsize=axislabel_fontsize, ticklabel_fontsize=ticklabel_fontsize)
    ax.legend(loc="best", frameon=False)

    return fig, ax, results, mean_fields


#%%

def get_datadir(method, date, bv_flag=False):
    date_dt = datetime.strptime(date, "%Y%m%d_%H")
    dt_spinup = date_dt - timedelta(hours=4)
    if bv_flag:
        return f"{basedir}/{date}/{method}/breeding/run/{dt_spinup.strftime('%Y/%m/%d/%H')}"
    else:
        return f"{basedir}/{date}/{method}/data_assim/spinup/{dt_spinup.strftime('%Y/%m/%d/%H')}"

def load_simdata(method, date, member:int|None=None):
    mid = "" if member is None else f"_m{str(member).zfill(2)}"
    fdir=get_datadir(method_dict_default[method], date=date) + mid + "/graspOutSimdata.000.nc"
    return xr.open_dataset(fdir)


def get_M_perturb_at_t(ds_memb:xr.Dataset, ds_ctrl:xr.Dataset, t:int, rescale: bool = False):
    dsc = unstagger_u_v(ds_ctrl.isel(time=t), xfoffset=None, yfoffset=None)
    dsm = unstagger_u_v(ds_memb.isel(time=t), xfoffset=None, yfoffset=None)
        
    dsc["M"] = np.hypot(dsc["u"], dsc["v"])
    dsm["M"] = np.hypot(dsm["u"], dsm["v"])
    da_pert = dsm["M"] - dsc["M"]

    if rescale:
        da_pert = _rescale_da(da_pert, sigma=0.5)

    return da_pert


def load_restart_diffs(
        ensgen:str,
        member:int, 
        date:str,
        ic_file=True,
        ):
    if ic_file:
        fname_memb="graspInRestart_spinup.000.nc"
        fname_ctrl=fname_memb
    
    else:
        fname_ctrl="IC_control_t0.000.nc"
        fname_memb="graspOutRestart.000.nc"

    bv_flag = True if ensgen == "bv" else False
    fdir=get_datadir(method_dict_default[ensgen], bv_flag=bv_flag, date=date)
    dc = xr.open_dataset(f"{fdir}/{fname_ctrl}")
    dm = xr.open_dataset(f"{fdir}_m{str(member).zfill(2)}/{fname_memb}")

    dc = unstagger_u_v(dc, xfoffset=None, yfoffset=None)
    dm = unstagger_u_v(dm, xfoffset=None, yfoffset=None)

    dc["M"] = np.hypot(dc["u"], dc["v"])
    dm["M"] = np.hypot(dm["u"], dm["v"])

    # -- Calc difference
    return dm["M"]-dc["M"]


def load_bv_restart_diff(t0_spinup:datetime, bv_cycle:int, member:int, ic_file:bool, last_cycle=False):

    timing = t0_spinup + timedelta(minutes=30*bv_cycle) - timedelta(hours=4)
    timing = timing.strftime("%Y%m%d%H%M")
    date = t0_spinup.strftime("%Y%m%d_%H")


    if ic_file:
        fname = "graspInRestart" #if ic_file else "graspOutRestart"
        fname = f"{fname}_{timing}.000.nc"
    else:
        fname="graspIC_t0.000.nc"

    if last_cycle:
        fname = "graspIC_t0.000.nc"

    fdir=get_datadir(method_dict_default["bv"], bv_flag=True, date=date)
    dc = xr.open_dataset(f"{fdir}/{fname}")
    dm = xr.open_dataset(f"{fdir}_m{str(member).zfill(2)}/{fname}")

    dc = unstagger_u_v(dc, xfoffset=None, yfoffset=None)
    dm = unstagger_u_v(dm, xfoffset=None, yfoffset=None)

    dc["M"] = np.hypot(dc["u"], dc["v"])
    dm["M"] = np.hypot(dm["u"], dm["v"])

    # -- Calc difference
    return dm["M"]-dc["M"]




import string

def add_panel_letters(
    ax,
    labels=None,
    x=0.02,
    y=0.98,
    fontsize=12,
    fontweight="bold",
    va="top",
    ha="left",
    **kwargs,
):
    """
    Add lowercase bold panel letters to one axis or multiple axes.

    Parameters
    ----------
    ax : matplotlib Axes, list/tuple/np.ndarray of Axes
        Single axis or collection of axes.
    labels : list[str], optional
        Custom labels. Default: ['a', 'b', 'c', ...].
    x, y : float
        Position in axis coordinates. (0, 0) is lower left, (1, 1) upper right.
    """

    axes = np.ravel(ax).tolist() if isinstance(ax, (list, tuple, np.ndarray)) else [ax]

    if labels is None:
        labels = list(string.ascii_lowercase[:len(axes)])

    for axi, lab in zip(axes, labels):
        axi.text(
            x,
            y,
            lab,
            transform=axi.transAxes,
            fontsize=fontsize,
            fontweight=fontweight,
            va=va,
            ha=ha,
            zorder=100,
            **kwargs,
        )





#%%





methods = ["wn", "rn", "nmc", "era", "bv"]

def load_grasp_xy(*, method, date, basedir, method_dirs):
    """Load the horizontal GRASP coordinates for one method."""

    method_dir = method_dirs[method]

    sd_file = (
        basedir
        / date
        / method_dir
        / "data_assim"
        / "run"
        / "output"
        / "graspOutSimdata.control.nc"
    )

    with xr.open_dataset(sd_file) as ds_sd:
        xf = ds_sd["xf"].load()
        yf = ds_sd["yf"].load()

    return xf, yf

def plot_standard_spinup(
    ensgen_method,
    axes_geo,
    ax_spectra,
    date,
    case,
    cfg,
    basedir,
    method_dirs,
    color_by_method,
    member=6,
    zlev=500,
    time_indices=(0, 47),
    vmax=1.0,
):
    """
    Plot one standard ensemble-generation method into an existing
    row of axes.

    axes_geo must contain two Cartopy axes.
    """

    if ensgen_method == "bv":
        raise ValueError("Use plot_bv_spinup() for method='bv'.")

    if len(axes_geo) != 2:
        raise ValueError("axes_geo must contain exactly two axes.")

    if len(time_indices) != 2:
        raise ValueError("time_indices must contain exactly two indices.")

    dataset_geo = []

    # --------------------------------------------------------
    # Initial perturbation
    # --------------------------------------------------------

    if ensgen_method == "era":
        ds_memb = load_simdata(
            ensgen_method,
            date=date,
            member=member,
        )
        ds_ctrl = load_simdata(
            ensgen_method,
            date=date,
            member=None,
        )

        da_initial = get_M_perturb_at_t(
            ds_memb,
            ds_ctrl,
            t=1,
        )

    else:
        da_initial = load_restart_diffs(
            ensgen=ensgen_method,
            date=date,
            member=member,
        )

    dataset_geo.append(da_initial)

    # --------------------------------------------------------
    # Final perturbation
    # --------------------------------------------------------

    ds_memb = load_simdata(
        ensgen_method,
        date=date,
        member=member,
    )
    ds_ctrl = load_simdata(
        ensgen_method,
        date=date,
        member=None,
    )

    da_final = get_M_perturb_at_t(
        ds_memb,
        ds_ctrl,
        t=time_indices[1],
        rescale=False,
    )

    dataset_geo.append(da_final)

    # --------------------------------------------------------
    # Coordinates and normalization
    # --------------------------------------------------------

    xf, yf = load_grasp_xy(
        method=ensgen_method,
        date=date,
        basedir=basedir,
        method_dirs=method_dirs,
    )

    norm = mpl.colors.Normalize(
        vmin=-vmax,
        vmax=vmax + 0.01,
    )

    # --------------------------------------------------------
    # Geographical panels
    # --------------------------------------------------------

    for panel_idx, (ax_geo, da) in enumerate(
        zip(axes_geo, dataset_geo)
    ):
        da = da.assign_coords(
            xf=xf,
            yf=yf,
        )

        geo.setup_map(
            ax=ax_geo,
            crs=plate,
            draw_domain=True,
            x_grasp=xf.values,
            y_grasp=yf.values,
        )

        im = geo.plot_grasp_geo_coords(
            ax=ax_geo,
            da=da.sel(zf=zlev, method="nearest"),
            transform=utm31,
            cmap=cmap,
            norm=norm,
        )

        add_cb(
            ax_geo,
            im,
            size="2.2%",
            pad=0.02,
            extend="both",
            nticks=5,
        )

        panel_name = (
            "Initial perturbation"
            if panel_idx == 0
            else "Final perturbation"
        )

        ax_geo.set_title(
            f"{title_ensgen_dict[ensgen_method]} | {panel_name}"
        )

    # --------------------------------------------------------
    # Spectral panel
    # --------------------------------------------------------

    _, _, spectra_results, mean_fields = plot_method_spectra(
        case,
        method=ensgen_method,
        cfg=cfg,
        color_by_method=color_by_method,
        return_mean_fields=True,
        ax=ax_spectra,
    )

    ax_spectra.set_title(
        f"{title_ensgen_dict[ensgen_method]} | spectra"
    )

    return spectra_results, mean_fields


def plot_bv_spinup(
    *,
    axes_geo,
    ax_spectra,
    date,
    case,
    cfg,
    basedir,
    method_dirs,
    color_by_method,
    member=5,
    zlev=350,
    bv_cycles=(0, 2, 5, 8),
    vmax=1.0,
):
    """
    Plot the breeding-vector method into four geographical axes
    and one spectral axis.
    """

    ensgen_method = "bv"

    if len(axes_geo) != len(bv_cycles):
        raise ValueError(
            "The number of geographical axes must match "
            "the number of BV cycles."
        )

    t0_spinup = datetime.strptime(date, "%Y%m%d_%H")
    final_cycle = case.bv_final_cycle

    dataset_geo = []

    # --------------------------------------------------------
    # Load selected BV cycles
    # --------------------------------------------------------

    for bv_cycle in bv_cycles:
        is_final_cycle = bv_cycle == final_cycle

        da_pert = load_bv_restart_diff(
            t0_spinup,
            bv_cycle=bv_cycle,
            member=member,
            ic_file=not is_final_cycle,
            last_cycle=is_final_cycle,
        )

        dataset_geo.append(da_pert)

    xf, yf = load_grasp_xy(
        method=ensgen_method,
        date=date,
        basedir=basedir,
        method_dirs=method_dirs,
    )

    norm = mpl.colors.Normalize(
        vmin=-vmax,
        vmax=vmax + 0.01,
    )

    # --------------------------------------------------------
    # Plot the four BV cycles
    # --------------------------------------------------------

    for ax_geo, da, bv_cycle in zip(
        axes_geo,
        dataset_geo,
        bv_cycles,
    ):
        da = da.assign_coords(
            xf=xf,
            yf=yf,
        )

        geo.setup_map(
            ax=ax_geo,
            crs=plate,
            draw_domain=True,
            x_grasp=xf.values,
            y_grasp=yf.values,
        )

        im = geo.plot_grasp_geo_coords(
            ax=ax_geo,
            da=da.sel(zf=zlev, method="nearest"),
            transform=utm31,
            cmap=cmap,
            norm=norm,
        )

        ax_geo.set_xlabel("")
        ax_geo.set_ylabel("")

        ax_geo.tick_params(
            labelbottom=False,
            labelleft=False,
            labelright=False,
            labeltop=False,
        )

        ax_geo.set_title(f"BV cycle {bv_cycle}")

        add_cb(
            ax_geo,
            im,
            size="2.2%",
            pad=0.02,
            extend="both",
            nticks=5,
        )

    # --------------------------------------------------------
    # Spectral panel
    # --------------------------------------------------------

    _, _, spectra_results, mean_fields = plot_method_spectra(
        case,
        method=ensgen_method,
        cfg=cfg,
        color_by_method=color_by_method,
        return_mean_fields=True,
        ax=ax_spectra,
    )

    ax_spectra.set_title("BV: spectra")

    return spectra_results, mean_fields




#%%



# --- Plot set-up
utm31 = ccrs.epsg(32631)   # data CRS
plate = ccrs.PlateCarree() # lon/lat display CRS
cmap   = "RdBu_r"

DATE = "20250805_14"

savedir_base= Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/experiments")
fig_savedir = Path(f"{savedir_base}/ensgen_spinup")


case = CaseConfig(
    date=DATE,
    basedir=basedir,
    savedir_base=savedir_base,
    method_dirs=method_dict_default,
    n_members=10,
    spinup_hours=4,
    bv_cycle_minutes=30,
    bv_final_cycle=8,
    # ---
    plot_first = True,
    plot_intermediate = True,
    plot_final_prior_rescale = True,
    plot_final_rescaled = True,
    )

cfg = SpectralPlotConfig(
    dx_m=2000.0,
    crop={"xf": slice(64, 192), "yf": slice(76, 204)},
    pre_multiplied=True,
    ylim=(2e-6, 1e-1),
    xlim=(1000, 1),
    )

method_dict_default = {
    "rn": "rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "wn": "wn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "nmc": "nmc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "era": "era_ne20pm_Nx256dx2000",
    "bv": "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
}



vmax = 1.25

# Each standard method needs one row.
# BV needs two rows for its 2 × 2 map arrangement.
n_plot_rows = sum(
    2 if method == "bv" else 1
    for method in methods
)

fig = plt.figure(
    figsize=(19, 4*n_plot_rows),
    dpi=300,
    layout="constrained",
)

gs = fig.add_gridspec(
    nrows=n_plot_rows,
    ncols=3,
    width_ratios=[1, 1, 0.5],
)

all_axes = []
results = {}

current_row = 0



for ensgen_method in methods:

    # ========================================================
    # Breeding-vector method: occupies two rows
    # ========================================================

    if ensgen_method == "bv":
        gs_bv_maps = gs[
            current_row:current_row + 2,
            0:2,
        ].subgridspec(
            nrows=2,
            ncols=2,
        )

        axes_geo = [
            fig.add_subplot(
                gs_bv_maps[0, 0],
                projection=plate,
            ),
            fig.add_subplot(
                gs_bv_maps[0, 1],
                projection=plate,
            ),
            fig.add_subplot(
                gs_bv_maps[1, 0],
                projection=plate,
            ),
            fig.add_subplot(
                gs_bv_maps[1, 1],
                projection=plate,
            ),
        ]

        gs_bv_spectra = gs[
            current_row:current_row + 2,
            2,
        ].subgridspec(
            nrows=3,
            ncols=1,
            height_ratios=[0.5, 1, 0.5],
        )

        ax_spectra = fig.add_subplot(
            gs_bv_spectra[1, 0]
        )

        results["bv"] = plot_bv_spinup(
            axes_geo=axes_geo,
            ax_spectra=ax_spectra,
            date=DATE,
            case=case,
            cfg=cfg,
            basedir=basedir,
            method_dirs=method_dict_default,
            color_by_method=color_exp_dict,
            member=5,
            zlev=350,
            bv_cycles=(0, 2, 5, 8),
            vmax=vmax,
        )

        all_axes.extend(axes_geo)
        all_axes.append(ax_spectra)

        current_row += 2

    # ========================================================
    # Standard method: occupies one row
    # ========================================================

    else:
        axes_geo = [
            fig.add_subplot(
                gs[current_row, 0],
                projection=plate,
            ),
            fig.add_subplot(
                gs[current_row, 1],
                projection=plate,
            ),
        ]

        ax_spectra = fig.add_subplot(
            gs[current_row, 2]
        )

        results[ensgen_method] = plot_standard_spinup(
            ensgen_method,
            axes_geo=axes_geo,
            ax_spectra=ax_spectra,
            date=DATE,
            case=case,
            cfg=cfg,
            basedir=basedir,
            method_dirs=method_dict_default,
            color_by_method=color_exp_dict,
            member=6,
            zlev=500,
            time_indices=(0, 47),
            vmax=vmax,
        )

        all_axes.extend(axes_geo)
        all_axes.append(ax_spectra)

        current_row += 1


add_panel_letters(all_axes)

fig_savedir.mkdir(
    parents=True,
    exist_ok=True,
)

methods_string = "_".join(methods)

output_file = (
    fig_savedir
    / f"combined_spinup.png"
)


fig.savefig(
    output_file,
    dpi=200,
    bbox_inches="tight",
)

#%%





