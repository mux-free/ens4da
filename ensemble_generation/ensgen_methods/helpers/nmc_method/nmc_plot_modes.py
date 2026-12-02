#%%
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from pathlib import Path

import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable
import sys
sys.path.append("/home/maxf/projects/REFORM/src/ensemble4da/plot_fct")
import grasp_on_geomap as geo
import cartopy.crs as ccrs

#%%

# mpl.rcParams.update({
#     'font.family'         : 'serif',       # Computer Modern — the default LaTeX font
#     'font.size'           : 10,            # body text size (most journals use 10 pt)
#     'axes.labelsize'      : 10,            # axis-label size matches body text
#     'xtick.labelsize'     : 9,             # tick labels one point smaller
#     'ytick.labelsize'     : 9,
#     'legend.fontsize'     : 9,             # legend text one point smaller
#     'axes.prop_cycle'     : mpl.cycler('color', [   # Okabe–Ito colorblind-safe palette
#         '#0072B2', '#D55E00', '#009E73',
#         '#E69F00', '#CC79A7', '#56B4E9',
#     ]),
#     'lines.linewidth'     : 1.5,           # slightly thicker for print clarity
#     'axes.linewidth'      : 0.8,           # thinner axis frame
#     'xtick.direction'     : 'in',          # inward ticks — journal standard
#     'ytick.direction'     : 'in',
#     'xtick.minor.visible' : True,          # show minor ticks
#     'ytick.minor.visible' : True,
#     'xtick.major.size'    : 4,             # longer than the 3.5 default
#     'ytick.major.size'    : 4,
#     'xtick.minor.size'    : 2,             # half of major — proportional
#     'ytick.minor.size'    : 2,
#     'xtick.major.width'   : 0.8,           # match axes.linewidth
#     'ytick.major.width'   : 0.8,
#     'xtick.minor.width'   : 0.6,           # thinner for visual hierarchy
#     'ytick.minor.width'   : 0.6,
#     'lines.markersize'    : 4,             # smaller markers for print scale
#     'errorbar.capsize'    : 3,             # visible end-caps (default is 0)
#     'axes.xmargin'        : 0.02,          # hug the data (default is 0.05)
#     'axes.ymargin'        : 0.02,
#     'legend.frameon'      : False,         # no legend box
#     'savefig.bbox'        : 'tight',       # tight bounding box by default
#     'savefig.dpi'         : 300,           # publication-quality resolution
#     # **(                                    # LaTeX if installed, else fallback
#     #     {'text.usetex'        : True,              # real LaTeX for all text
#     #      'text.latex.preamble': r'\usepackage{amsmath} \usepackage{amssymb}',
#     #      'pgf.texsystem'     : 'pdflatex',         # consistent PGF export
#     #      'pgf.rcfonts'       : False}               # let LaTeX control fonts
#     #     if __import__('shutil').which('latex') else
#     #     {'text.usetex'        : False,             # no TeX install found
#     #      'mathtext.fontset'  : 'cm'}               # Computer Modern via mathtext
#     # ),
# })


#%%
from matplotlib import ticker


def add_cb(ax, mappable, label=None, size="2.0%", pad=0.02, ticksize=12, nticks=None, extend="both"):
    divider = make_axes_locatable(ax)
    # critical bit: use a normal Axes for the colorbar
    cax = divider.append_axes("right", size=size, pad=pad, axes_class=plt.Axes)
    cb = plt.colorbar(mappable, cax=cax, extend=extend, orientation="vertical")
    

    if nticks is not None:
        tick_locator = ticker.MaxNLocator(nbins=5)
        cb.locator = tick_locator
        cb.update_ticks()
    
    if label:
        cb.set_label(label)
    cb.ax.tick_params(labelsize=ticksize)
    return cb


def plot_eof_modes(
    V_ds,
    modes,
    zilev,
    var_names=("Thl", "qt", "u", "v"),
    cmap="RdBu_r",
    plot_on_geomap=True,
    fig_savedir=None
):
    """
    Plot selected EOF modes at a given vertical level for all variables.

    Parameters
    ----------
    V_ds  : xarray.Dataset containing EOF fields in PHYSICAL units!
    modes : list of int. List of mode indices to plot (e.g. [0, 1, 2]).
    zilev : index of zlevel   
    var_names :  Names of EOF variables in V_ds to plot (columns).
    """

    var_name_dict = {
        "u": "u [m/s]",
        "v": "v [m/s]",
        "Thl": "Thl [K]",
        "qt": "qt [kg/kg]"
    }


    maxvals = {
        "u": 0.65,
        "v": 0.65,
        "Thl": 0.35,
        "qt": 0.0001 
    }

    n_modes = len(modes)
    n_vars  = len(var_names)

    if plot_on_geomap:
        fig, axes = plt.subplots(nrows=n_modes,ncols=n_vars, figsize=(5*n_vars, 3*n_modes), squeeze=False,
                                sharex=True, sharey=True, subplot_kw={'projection': ccrs.PlateCarree()})
        utm31 = ccrs.epsg(32631)   # data CRS
        plate = ccrs.PlateCarree() 
    else:
        fig, axes = plt.subplots(nrows=n_modes,ncols=n_vars, figsize=(4*n_vars, 3.5*n_modes), squeeze=False,)
    
    for i, mode in enumerate(modes):
        for j, vname in enumerate(var_names):
            ax = axes[i, j]

            if isinstance(zilev, int):
                da = V_ds[vname].sel(mode=mode).isel(zf=zilev)
                zlevel = f"z={da.zf.values:.1f}m"
            elif isinstance(zilev, slice):
                da = V_ds[vname].sel(mode=mode).isel(zf=zilev).mean(dim="zf")
                zlevel = f"Avg[{int(V_ds[vname].isel(zf=zilev.start).zf.values)}_{int(V_ds[vname].isel(zf=zilev.stop).zf.values)}]m"
            else:
                raise ValueError(zilev)

            vmax = maxvals[vname]

            if plot_on_geomap:            
                vmin0, vmax0 = -max(abs(da.min()), abs(da.max())), +max(abs(da.min()), abs(da.max()))
                vmin0, vmax0 = -vmax, vmax
                norm0 = mpl.colors.Normalize(vmin=vmin0, vmax=vmax0)
                lonlat_box = geo.setup_map(ax=ax, crs=plate, draw_domain=True, x_grasp=da["xf"].values, y_grasp=da["yf"].values)
                im = geo.plot_grasp_geo_coords(ax=ax, da=da, transform=utm31, cmap=cmap, norm=norm0)
                add_cb(ax, im, size="2.2%", pad=0.02, extend="both", nticks=5, ticksize=12)   
            else:
                da.plot(ax=ax, cmap=cmap, add_labels=False)
            # ax.set_title(f"{vname}  |  EOF-mode {mode+1}") # at {zlevel}
        
        # Label the row by mode index on the left
            if i==0:
                ax.text(
                    0.5, 1.12,
                    var_name_dict[vname],
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=16,
                )
            if j==0:
                ax.text(
                    -0.02, 0.5,
                    f"EOF-mode {mode+1}",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=16,
                )

    plt.tight_layout()
    
    
    if fig_savedir is not None:
        fig_savedir.mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{fig_savedir}/NMC_{n_modes}modes_{zlevel}.png",dpi=250)
        # fig.savefig(f"{fig_savedir}/NMC_{n_modes}modes_{zlevel}.pgf", bbox_inches=None, dpi=250)
    plt.show()



def sample_nmc_ensemble(
    V_ds,
    n_members,
    modes=None,
    var_names=("Thl", "qt", "u", "v"),
):
    """
    Sample ensemble perturbations from NMC EOFs stored in V_ds.

    Assumes EOF-fields in V_ds are in PHYSICAL units and already scaled to
    represent 1sigma variability per mode!!!

    Parameters
    ----------
    V_ds : xarray.Dataset
        Dataset with EOF_Thl, EOF_qt, EOF_u, EOF_v (zf,yf,xf,mode) and eigvals(mode).
    n_members : int
        Number of ensemble members to sample.
    modes : list of int or None.   Which modes to use. If None, use all available modes.
    var_names : tuple of str.    Names of EOF variables in V_ds to perturb.

    Returns
    -------
    ens_ds : xarray.Dataset
        Dataset with ensemble perturbations:
        dThl, dqt, du, dv of shape (member, zf, yf, xf).
    """

    rng = np.random.default_rng(seed=14)

    # Determine modes
    all_modes = V_ds["mode"].values
    if modes is None:
        modes = list(all_modes)
    else:
        modes = list(modes)

    # sanity: restrict to available modes
    modes = [m for m in modes if m in all_modes]

    # Extract coords and shapes
    zf = V_ds["zf"].values
    yf = V_ds["yf"].values
    xf = V_ds["xf"].values
    k  = len(modes)

    # Draw random coefficients: z ~ N(0, 1), shape (member, k)
    coeff = rng.standard_normal(size=(n_members, k))

    data_vars = {}
    for vname in var_names:
        # EOF_var has shape (zf,yf,xf,mode); select subset of modes
        EOF_sel = V_ds[vname].sel(mode=modes).values  # (nz, ny, nx, k)
        # delta_var[m,z,y,x] = sum_i coeff[m,i] * EOF[z,y,x,i]
        delta_var = np.einsum("mk,zyxk->mzyx", coeff, EOF_sel)
        data_vars[vname] = (["member", "zf", "yf", "xf"], delta_var)

    ens_ds = xr.Dataset(
        data_vars=data_vars,
        coords={"member": np.arange(n_members),
                "zf": zf, "yf": yf, "xf": xf,},
                )
    return ens_ds




def scale_perturbations(ds_ensemble, simga_dict):
    """ Scales the perturbatoion to desired sigma-level. sigma_dict has variables as keys and desired standard dev. as value """
    ds_ens_scaled = ds_ensemble.copy(deep=True)
    for var, std in simga_dict.items():
        da_norm = ds_ensemble[var] / ds_ensemble[var].std()
        ds_ens_scaled[var] = da_norm * std
    return ds_ens_scaled



#%%

if __name__=="__main__":
    ## --- LOAD SVD matrices
    # path_to_file="/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/nmc_method/nmc_output/svd"
    # V_svd = np.load(f"{path_to_file}/V_k.npy")
    # U_svd = np.load(f"{path_to_file}/U_k.npy")
    # S_svd = np.load(f"{path_to_file}/S_k.npy")
    # ds_svd = xr.open_dataset(f"{path_to_file}/NMC_eof.nc")
    # plot_eof_modes(V_ds=ds_svd,modes=[0,1], zilev=27, var_names=("Thl", "qt", "u", "v"), cmap="RdBu_r", plot_on_geomap=True)

    path_to_file="/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/nmc_method/nmc_output/covariance_snapshot"
    # V_cov = np.load(f"{path_to_file}/V_k.npy")
    # U_cov = np.load(f"{path_to_file}/U_k.npy")
    # S_cov = np.load(f"{path_to_file}/S_k.npy")
    ds_cov = xr.open_dataset(f"{path_to_file}/NMC_eof.nc")

    #%%

    fig_savedir = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/paper_figs")
    plot_eof_modes(V_ds=ds_cov, 
                   modes=[0,1,2], zilev=slice(0,20), var_names=("u", "v","Thl", "qt"), 
                   cmap="RdBu_r", plot_on_geomap=True, fig_savedir=fig_savedir)
   
 
#%%
def create_nmc_perturbation(
    ds_eof: xr.Dataset,
    var_names=("Thl", "qt", "u", "v"),
    var_max: float | None = 0.80,   # cumulative explained variance target
    k_max: int | None = None,
):
    """
    Create ONE multivariate perturbation field from ds_eof.

    Assumes ds_eof[var] is already in PHYSICAL units and already 1sigma-scaled per mode,
    i.e. each mode field corresponds to sqrt(eigval)*EOF in physical units.

    Choose modes either by var_max (default 0.80) OR by k_max.
    """
    # Random nr genrator
    rng = np.random.default_rng(14)

    # --- Get total amount of variance
    eig = ds_eof["eigvals"].values
    frac = eig / eig.sum()
    cum  = np.cumsum(frac)

    # --- Get how many modes will be used for NMC perturbation filed
    if var_max is not None:
        if not (0.0 < var_max <= 1.0):
            raise ValueError("var_max must be in (0, 1].")
        k = int(np.searchsorted(cum, var_max) + 1)
        if (k_max is not None and k_max<k):
            k = k_max
            print(f"WARNING k (modes) capped at {k_max} not at {k}, that would explain {var_max} of variance")
    elif k_max is not None:
        k = int(k_max)
        if k < 1 or k > eig.shape[0]:
            raise ValueError(f"k_max must be in [1, {eig.shape[0]}].")
    else:
        raise ValueError("Specify exactly one of var_max or k_max.")
    
    # --- Create random numbers, store them in 1D xr.DataArray where mode is dimension
    modes = ds_eof["mode"].values[:k]
    rand_coeff_norm = rng.standard_normal(size=k) / np.sum(rng.standard_normal(size=k))
    coeff = xr.DataArray(
        data=rand_coeff_norm,
        dims=("mode",),
        coords={"mode": modes},
        name="coeff"
    )

    # --- Compute random combination of modes:
    #       delta[var](zf,yf,xf) = sum_mode coeff(mode) * EOF(var,zf,yf,xf,mode)
    out = {}
    for v in var_names:
        ds_eof_modes = ds_eof[v].sel(mode=modes)
        out[v] = (ds_eof_modes * coeff).sum("mode")
    # ---
    ds_pert = xr.Dataset(out, coords={c: ds_eof[c] for c in ("zf","yf","xf")})
    info = {"k_used": k, "cum_var_explained": float(cum[k-1])}

    return ds_pert, info



ds_pert1, info1 = create_nmc_perturbation(ds_eof=ds_cov, var_max=0.8, k_max=50)
# ds_pert, info = one_perturbation_from_ds(ds_eof=ds_cov, var_max=None, k_max=1)
#%%


