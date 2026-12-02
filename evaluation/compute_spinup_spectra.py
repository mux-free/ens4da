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
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ensemble4da.plot_fct.grasp_on_geomap as geo
import ensemble4da.evaluation.plotting_func.spectral_plots as specplot
import plotting_analysis.spectral as spectral 
from utils.utils_plotting import add_cb
from utils.util import unstagger_u_v



from ensemble4da.plot_fct.plot_style import apply_style

apply_style()


#%%

DX_LAM = 2_000
DX_NWP = 16_000

Z_LOW = 50
Z_TOP = 500

XF_SLICE = slice(64, 192)
YF_SLICE = slice(76, 204)

#%%

basedir="/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/"

# DATA_SAVE_PATH = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/spinup_spectra")
DATA_SAVE_PATH = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/data/spinup_spectra")


color_exp_dict = {
    "wn": "cyan",
    "rn": "tab:red",
    "nmc": "tab:orange",
    "bv": "tab:blue",
    "era": "tab:purple",
    "ctrl": "k"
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
    dx_lam: float
    dx_nwp: float
    crop: dict[str, slice] = field(
        default_factory=lambda: {"xf": slice(None, None), "yf": slice(None, None)}
    )
    pre_multiplied: bool = True
    ylim: tuple[float, float] = (2e-6, 1e-1)
    xlim: tuple[float, float] | None = None
    grid_alpha: float = 0.4


@dataclass(frozen=True)
class SpectralState:
    name: str
    label: str | None
    source: Literal["restart_ic", "restart_out", "bv_cycle", "simdata_time", "graspInNWP"]
    linestyle: str = "solid"
    alpha: float = 0.8
    fill_alpha: float = 0.25
    spread: bool = True
    cycle: int | None = None
    time_index: int | None = None
    rescale_sigma: float | None = None
    zorder: int = 2
    nwpin_spectra: bool = False


@dataclass
class SpectrumResult:
    state: SpectralState
    wavelength_km: np.ndarray
    kvals: np.ndarray
    mean: np.ndarray
    std: np.ndarray | None
    member_spectra: np.ndarray


# =============================================================================
# Path helpers
# =============================================================================

def _spinup_subpath(case: CaseConfig) -> list[str]:
    return case.spinup_start_dt.strftime("%Y/%m/%d/%H").split("/")


def get_method_root(case: CaseConfig, method: str, *, bv_flag: bool = False) -> Path:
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
    member: int | None,
    source: Literal["restart_ic", "restart_out", "graspInNWP"],
) -> Path: #tuple[Path, Path]:
    base = get_method_root(case, method, bv_flag=False)

    if source == "restart_ic":
        fname_ctrl = "graspInRestart_spinup.000.nc"
        fname_memb = "graspInRestart_spinup.000.nc"
    elif source == "restart_out":
        fname_ctrl = "IC_control_t0.000.nc"
        fname_memb = "graspOutRestart.000.nc"
    elif source == "graspInNWP":
        fname_ctrl = "graspInNWP.000.nc"
        fname_memb = "graspInNWP.000.nc"
    else:
        raise ValueError(f"Unsupported restart source: {source}")

    fname = fname_ctrl if member is None else fname_memb
    filepath = get_member_dir(base, member=member) / fname

    return filepath
    
    
    # ctrl_path = get_member_dir(base, None) / fname_ctrl
    # memb_path = get_member_dir(base, member) / fname_memb
    # return ctrl_path, memb_path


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


# =============================================================================
# Perturbation helpers
# =============================================================================

def _rescale_da(da: xr.DataArray, sigma: float) -> xr.DataArray:
    std = da.std()

    if float(std) == 0.0:
        raise ValueError("Cannot rescale perturbation with zero standard deviation.")

    return da / std * sigma


def _M_from_dataset(ds: xr.Dataset, skip_unstagger=False) -> xr.DataArray:
    if not skip_unstagger:
        ds_unstag = unstagger_u_v(ds, xfoffset=None, yfoffset=None)
    else:
        ds_unstag = ds
    return np.hypot(ds_unstag["u"], ds_unstag["v"]).rename("M")


def _load_M_difference(
    ctrl_path: Path,
    memb_path: Path,
    is_nwpin: bool,
    time_index: int | None = None,
) -> xr.DataArray:
    with xr.open_dataset(ctrl_path) as ds_ctrl_raw, xr.open_dataset(memb_path) as ds_memb_raw:
        if time_index is not None:
            ds_ctrl_raw = ds_ctrl_raw.isel(time=time_index)
            ds_memb_raw = ds_memb_raw.isel(time=time_index)

        M_ctrl = _M_from_dataset(ds_ctrl_raw, skip_unstagger=is_nwpin)
        M_memb = _M_from_dataset(ds_memb_raw, skip_unstagger=is_nwpin)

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
        ctrl_path = get_restart_paths(case, method, None, source=state.source)
        memb_path = get_restart_paths(case, method, member, source=state.source)
        da = _load_M_difference(ctrl_path, memb_path, is_nwpin=state.nwpin_spectra)

    elif state.source == "bv_cycle":
        if state.cycle is None:
            raise ValueError("BV state requires `cycle`.")

        ctrl_path, memb_path = get_bv_restart_paths(
            case,
            member,
            cycle=state.cycle,
        )

        da = _load_M_difference(ctrl_path, memb_path, is_nwpin=state.nwpin_spectra)

    elif state.source in {"simdata_time", "graspInNWP"}:
        if state.time_index is None:
            raise ValueError("Simdata or graspInNWP state require 'time_index'.")

        if state.source == "simdata_time":
            ctrl_path = get_simdata_path(case, method, member=None)
            memb_path = get_simdata_path(case, method, member=member)
        else:
            ctrl_path = get_restart_paths(case, method, member=None, source="graspInNWP")
            memb_path = get_restart_paths(case, method, member=member, source="graspInNWP")

        
        da = _load_M_difference(
            ctrl_path,
            memb_path,
            is_nwpin=state.nwpin_spectra,
            time_index=state.time_index,
        )

        if state.source == "graspInNWP":
            lx = (da["x"].size - da["y"].size) // 2
            return da.isel(x=slice(lx,-lx))
        


    else:
        raise ValueError(f"Unsupported spectral state source: {state.source}")

    if state.rescale_sigma is not None:
        da = _rescale_da(da, sigma=state.rescale_sigma)

    return da


# =============================================================================
# Spectrum computation
# =============================================================================


def compute_single_spectrum(
    da: xr.DataArray,
    cfg: SpectralPlotConfig,
) -> tuple[np.ndarray, np.ndarray]:
    
    def compute_spectra(da):

        if "zf" in da.dims or "z" in da.dims:
            bins_list = []
            kvals_ref = None
            
            # find z_coord
            if "zf" in da.coords:
                z_coord = "zf"
                nwp_flag=False
            elif "z" in da.coords:
                z_coord = "z"
                nwp_flag=True
            else:
                raise ValueError("No z_coord found")

            # -- Crop vertical domain
            z_values = da.sel({z_coord: slice(Z_LOW, Z_TOP)})[z_coord].values

            for z in z_values:
                da_z = da.sel({z_coord: z})

            for z in z_values:
                da_z = da.sel({z_coord: z})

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



    bins, kvals = compute_spectra(da)
    bins = np.asarray(bins)
    kvals = np.asarray(kvals)

    return bins, kvals


def compute_ensemble_spectrum(
    case: CaseConfig,
    method: str,
    state: SpectralState,
    cfg: SpectralPlotConfig,
) -> SpectrumResult:
    
    
    member_spectra: list[np.ndarray] = []

    wavelength_km_ref: np.ndarray | None = None
    kvals_ref: np.ndarray | None = None

    for member in case.members:
        da = load_perturbation(
            case,
            method,
            member,
            state,
        )

        nwp_flag = True if state.source=="graspInNWP" else False
        
        ## Crop graspInSimdata and Restart, but not NWP
        if not nwp_flag:
            indexers: dict[str, slice] = {}
            for dim, slc in cfg.crop.items():
                if dim in da.dims:
                    indexers[dim] = slc
            if indexers:
                da = da.isel(indexers)



        ## --- Compute spectra on (croped) domain
        spectrum, kvals = compute_single_spectrum(da, cfg)

        ## --- Compute 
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
                raise ValueError("Expected dimension yf or y to infer grid-size")
            L_m = n * dx_m
            return (L_m / kvals) / 1000.0
        
        
        resolution = cfg.dx_nwp if nwp_flag else cfg.dx_lam

        wavelength_km = wavelength_from_kvals(
            da,
            kvals,
            dx_m=resolution,
        )

        member_spectra.append(spectrum)



        if wavelength_km_ref is None:
            wavelength_km_ref = wavelength_km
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



    assert wavelength_km_ref is not None
    assert kvals_ref is not None

    return SpectrumResult(
        state=state,
        wavelength_km=wavelength_km_ref,
        kvals=kvals_ref,
        mean=spectra_mean,
        std=spectra_std,
        member_spectra=spectra_arr,
    )


# =============================================================================
# State definitions
# =============================================================================

def _get_standard_spinup_states(
    before_source: Literal["restart_ic", "simdata_time", "graspInNWP"],
    include_before_spinup: bool = True,
    nwpin_spectra: bool = False,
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
                time_index=0 if before_source in {"simdata_time", "graspInNWP"} else None,
                linestyle="dotted",
                alpha=0.7,
                fill_alpha=0.3,
                spread=True,
                nwpin_spectra=nwpin_spectra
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


def _get_bv_states(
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
            spread = False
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
    rescale_sigma: float = 0.5,
    include_before_spinup: bool = True,
    nwpin_spectra: bool = False
) -> list[SpectralState]:

    if method == "bv":
        return _get_bv_states(
            final_cycle=case.bv_final_cycle,
            final_rescale_sigma=rescale_sigma,
            plot_first=case.plot_first,
            plot_intermediate=case.plot_intermediate,
            plot_final_prior_rescale=case.plot_final_prior_rescale,
            plot_final_rescaled=case.plot_final_rescaled
            )

    
    # include_before_spinup = False if method=="era" else True

    source_before_su = "graspInNWP" if method == "era" else "restart_ic"
    nwpin_spectra = True if method=="era" else False

    return _get_standard_spinup_states(
        before_source=source_before_su,
        include_before_spinup=include_before_spinup,
        rescale_sigma=rescale_sigma,
        plot_first=case.plot_first,
        plot_final_prior_rescale=case.plot_final_prior_rescale,
        plot_final_rescaled=case.plot_final_rescaled,
        nwpin_spectra=nwpin_spectra
    )



def compute_method_spectra(
    case: CaseConfig,
    method: str,
    cfg: SpectralPlotConfig,
    states: list[SpectralState] | None = None,
    include_before_spinup: bool = True,
) -> list[SpectrumResult] | None:

    
    if states is None:
        states = get_default_states(
            method,
            case,
            include_before_spinup=include_before_spinup,
        )

    results: list[SpectrumResult] = []



    for state in states:
        # try:
        result = compute_ensemble_spectrum(
            case,
            method,
            state,
            cfg,
        )

        if result is None:
            return None
        results.append(result)
    return results


def convert_spectra_as_ds(date_results, date):
    """ Convert Spectra results to xr.Dataset """
    ds_dict = {}
    
    for key, result in date_results.items():
        
        data_vars = {}

        kvals = None
        wavelength_km = None
        n_members = None

        timestamp = datetime.strptime(date, "%Y%m%d_%H")


        for spec_result in result:
            state_name = spec_result.state.name
            var_name = f"spectra_{state_name}"

            spectra = np.asarray(spec_result.member_spectra)

            # Expected shape: (member, k)
            if spectra.ndim != 2:
                raise ValueError(
                    f"{var_name} should be 2D with shape (member, k), "
                    f"but got shape {spectra.shape}"
                )

            if n_members is None:
                n_members = spectra.shape[0]
            elif n_members != spectra.shape[0]:
                raise ValueError(
                    f"Different number of members for {var_name}: "
                    f"expected {n_members}, got {spectra.shape[0]}"
                )

            if kvals is None:
                kvals = np.asarray(spec_result.kvals)
            elif not np.allclose(kvals, spec_result.kvals):
                raise ValueError("Different wavenumbers")

            if wavelength_km is None:
                wavelength_km = np.asarray(spec_result.wavelength_km)
            elif not np.allclose(wavelength_km, spec_result.wavelength_km):
                raise ValueError("Different wavelength_km")

            if spectra.shape[1] != len(kvals):
                raise ValueError(
                    f"{var_name} has {spectra.shape[1]} spectral bins, "
                    f"but kvals has length {len(kvals)}"
                )

            data_vars[var_name] = (
                ("member", "k"),
                spectra, 
                {"long_name": f"Wind perturbation power spectrum: {state_name}", "units": "m/s"},
            )

            # # Checl for nwp
            # nwp_flag = True if result.state.source == "graspInNWP" else False
            # if nwp_flag:
            #     print("NWP!!!")

        
 
        ds = xr.Dataset(
            data_vars=data_vars,
            coords={
                "member": ("member", np.arange(n_members), {"long_name": "ensemble member"}),
                "wavelength": ( "k", wavelength_km, {"long_name": "wavenumber", "units": "m^-1"}),
                "k": ("k", kvals, {"long_name": "wavelength", "units": "km"}),
                "time": ((), np.datetime64(timestamp), {"long_name": "t0"})},
            
            attrs={
                "title": "Power spectra of 3D wind-perturbation field",
                # "vertical_levels": "model levels 10-40",
                # "subdomain": "describe your subdomain here",
                # "spectrum_method": "describe method here",
            },
        )
        
        ds_dict[key] = ds
    
    
    return ds_dict









#%%
def average_spectrum_results_by_state(
    results_by_state: dict[str, list[SpectrumResult]],
) -> list[SpectrumResult]:
    """
    Average spectra over all stored dates for each state.

    This concatenates all date/member spectra and then computes one final
    mean/std per state. Since each date has the same number of members, this is
    equivalent to averaging over dates and members with equal date weighting.
    """
    averaged_results: list[SpectrumResult] = []

    for state_name, state_results in results_by_state.items():
        if len(state_results) == 0:
            continue

        ref = state_results[0]

        for result in state_results[1:]:
            if not np.allclose(ref.kvals, result.kvals):
                raise ValueError(
                    f"Inconsistent k-values while averaging state={state_name}."
                )

            if not np.allclose(ref.wavelength_km, result.wavelength_km):
                raise ValueError(
                    f"Inconsistent wavelengths while averaging state={state_name}."
                )

        all_spectra = np.concatenate(
            [result.member_spectra for result in state_results],
            axis=0,
        )

        mean_spectrum = np.mean(all_spectra, axis=0)

        std_spectrum = (
            np.std(all_spectra, axis=0, ddof=1)
            if all_spectra.shape[0] > 1 and ref.state.spread
            else None
        )

        averaged_results.append(
            SpectrumResult(
                state=ref.state,
                wavelength_km=ref.wavelength_km,
                kvals=ref.kvals,
                mean=mean_spectrum,
                std=std_spectrum,
                member_spectra=all_spectra,
            )
        )

    return averaged_results


#%%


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
    # "20250327_19",
    "20250401_18",
    "20250402_23",
    "20250403_02",
    # "20250405_20",
    "20250413_00",
    "20250509_16",
    # "20250511_15",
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
    # "20250717_03",
    "20250722_10",
    # "20250724_02",
    "20250727_22",
    "20250801_00", 
    "20250805_14",
    "20250809_12",
    "20250822_20",
    # "20250823_04",
    "20250824_21",
    "20250901_23",
    "20250910_05",
    "20250913_08", # --- All methods became unstable
    "20250913_22",
    # "20250915_17",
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
    # "20251229_23",
    "20251231_02",
    ]



# %%
FONTSIZE = 13
TICKLABEL_SIZE = 12


# METHODS = ["wn", "rn", "era", "nmc", "bv"]
METHODS = ["era"]


create_per_case_fig = False
create_average_fig = False

done_dates = []
missing_dates = []



method_dict_default = {
    "rn": "rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "wn": "wn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "nmc": "nmc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "era": "era_ne20pm_Nx256dx2000",
    "bv": "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
}

basedir = Path(
    "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments"
)

savedir_base = Path(
    "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/experiments"
)

cfg = SpectralPlotConfig(
    dx_lam=DX_LAM,
    dx_nwp=DX_NWP,
    crop={"xf": XF_SLICE, "yf": YF_SLICE},
    pre_multiplied=True,
    ylim=(2e-6, 1e-1),
    xlim=(1000, 1),
)

# Storage:
# all_results[METHOD][STATE_NAME] = list of SpectrumResult, one per successful date
all_results: dict[str, dict[str, list[SpectrumResult]]] = {
    method: {} for method in METHODS
}
#%%

for DATE in dates:
    print(f"\nProcessing date: {DATE}")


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
        plot_first=True,
        plot_intermediate=True,
        plot_final_prior_rescale=True,
        plot_final_rescaled=True,
    )

    # Store this date temporarily.
    # Only add to all_results after all methods for this date succeeded.
    date_results: dict[str, list[SpectrumResult]] = {}
    date_results_nwp = {}


    date_failed = False
    

    for METHOD in METHODS:
        try:
            results = compute_method_spectra(
                case,
                method=METHOD,
                cfg=cfg,
                states=None,
                include_before_spinup=True,
            )

        except (FileNotFoundError, OSError) as exc:
            warnings.warn(
                f"Skipping date={DATE}: missing data for method={METHOD}. "
                f"Original error: {exc}"
            )
            date_failed = True
            break

        if results is None or len(results) == 0:
            warnings.warn(
                f"Skipping date={DATE}: no spectra returned for method={METHOD}."
            )
            date_failed = True
            break

        if METHOD=="era" and len(results)==3:
            era_pre_spinup = [results[0]]
            results.pop(0)
            date_results_nwp[METHOD] = era_pre_spinup

        date_results[METHOD] = results

    dict_result = convert_spectra_as_ds(date_results, DATE)


    # --- Store ds_spectra
    DATA_SAVE_PATH.mkdir(parents=True, exist_ok=True)
    for key, ds in dict_result.items():
        savename = f"{key}_{DATE}"
        ds.to_netcdf(f"{DATA_SAVE_PATH}/{savename}_grasp.nc")

        # --- Convert and save pre-nwp file
        if key == "era":
            dict_nwp = convert_spectra_as_ds(date_results_nwp, DATE)
            ds_presu = dict_nwp[key]
            ds_presu.to_netcdf(f"{DATA_SAVE_PATH}/{savename}_nwp.nc")






#%%


######### ---------
## A test case
######### ---------

DATE = "20250805_14"
print(f"\nProcessing date: {DATE}")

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
    plot_first=True,
    plot_intermediate=True,
    plot_final_prior_rescale=True,
    plot_final_rescaled=True,
)

# Store this date temporarily.
# Only add to all_results after all methods for this date succeeded.
date_results: dict[str, list[SpectrumResult]] = {}
date_results_nwp = {}


date_failed = False


for METHOD in METHODS:
    try:
        results = compute_method_spectra(
            case,
            method=METHOD,
            cfg=cfg,
            states=None,
            include_before_spinup=True,
        )

    except (FileNotFoundError, OSError) as exc:
        warnings.warn(
            f"Skipping date={DATE}: missing data for method={METHOD}. "
            f"Original error: {exc}"
        )
        date_failed = True
        break

    if results is None or len(results) == 0:
        warnings.warn(
            f"Skipping date={DATE}: no spectra returned for method={METHOD}."
        )
        date_failed = True
        break

    if METHOD=="era" and len(results)==3:
        era_pre_spinup = [results[0]]
        results.pop(0)
        date_results_nwp[METHOD] = era_pre_spinup

    date_results[METHOD] = results

dict_result = convert_spectra_as_ds(date_results, DATE)
dict_nwp = convert_spectra_as_ds(date_results_nwp, DATE)
# if METHOD=="era":
#     ds_prespinup = convert_spectra_as_ds(prespinup_nwp, DATE)
#%%

dict_result["era"]
dict_nwp["era"]
#%%

    # state: SpectralState
    # wavelength_km: np.ndarray
    # kvals: np.ndarray
    # mean: np.ndarray
    # std: np.ndarray | None
    # member_spectra: np.ndarray

res = dict_result["era"].spectra_after_spinup
res = dict_nwp["era"].spectra_before_spinup

mu = res.mean(dim="member")
q16 = res.quantile(0.16, dim="member")
q84 = res.quantile(0.84, dim="member")
plt.loglog(res.k, mu)
plt.loglog(res.k, q16)
plt.loglog(res.k, q84)

print(res.wavelength)
#%%

logres = np.log(res)

log_mu = logres.mean(dim="member")
log_std = logres.std(dim="member")

center = np.exp(log_mu)
lower = np.exp(log_mu - log_std)
upper = np.exp(log_mu + log_std)

plt.loglog(res.k, center)
plt.fill_between(res.k, lower, upper, alpha=0.3)


# # --- Store ds_spectra
# DATA_SAVE_PATH.mkdir(parents=True, exist_ok=True)
# for key, ds in ds_dict.items():
#     savename = f"{key}_{DATE}"
#     ds.to_netcdf(f"{DATA_SAVE_PATH}/{savename}.nc")

#%%
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np

# choose one k index
x = res.isel(k=10).values

fig, ax = plt.subplots(1, 2, figsize=(10, 4))

stats.probplot(x, dist="norm", plot=ax[0])
ax[0].set_title("res")

stats.probplot(np.log(x), dist="norm", plot=ax[1])
ax[1].set_title("log(res)")

plt.tight_layout()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))

ax[0].hist(x, bins=20)
ax[0].set_title("res")

ax[1].hist(np.log(x), bins=20)
ax[1].set_title("log(res)")

# %%
