#%%
import numpy as np
import xarray as xr
import pandas as pd
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from datetime import datetime, timedelta

# Add .../REFORM/src to sys.path
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- Own modules
import ensemble4da.plot_fct.grasp_on_geomap as geo
sys.path.append("/home/maxf/projects/REFORM/src/plotting_analysis")
import plotting_analysis.spectral as spectral 

from ensemble4da.observations.simloader import load_data
# import spectral_plots

import sys
sys.path.append("/home/maxf/projects/REFORM/src/utils")
from util import unstagger_u_v
from utils.utils_plotting import add_cb

#%%
def load_ic_ensemble(ensgen):

    su_paths = {
        "bv" : "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000/breeding/run",
        "nmc": "nmc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000/data_assim/spinup",
        "era": "era_ne20pm_Nx256dx2000/data_assim/spinup",
        "rn" : "rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000/data_assim/spinup",
        "wn" : "wn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000/data_assim/spinup"
        }

    spinup_paths = su_paths[ensgen.lower()]


    tstamp_su = tstamp - timedelta(hours=4) 
    tfolders = tstamp_su.strftime("%Y/%m/%d/%H")
    fic_name = "graspIC_t0.000.nc" if ensgen=="bv" else "IC_control_t0.000.nc"
    enspath = Path(base_dir) / spinup_paths  / tfolders

    dsdict = {}
    for i in range(11):
        if i == 0:
            ds_ctrl = xr.open_dataset(f"{enspath}/{fic_name}")
            ds_ctrl = unstagger_u_v(ds_ctrl[["u","v","qt"]].isel(zf=slice(None,25)), xfoffset=xf_vals[0], yfoffset=yf_vals[0])
            ds_ctrl["M"] = np.hypot(ds_ctrl["u"], ds_ctrl["v"])
        else:
            mid = str(i).zfill(2)
            ds = xr.open_dataset(f"{enspath}_m{mid}/{fic_name}")
            ds = unstagger_u_v(ds[["u","v","qt"]].isel(zf=slice(None,25)), xfoffset=xf_vals[0], yfoffset=yf_vals[0])
            ds["M"] = np.hypot(ds["u"], ds["v"])
            dsdict[i] = ds - ds_ctrl

    ens_ids = sorted(dsdict.keys())
    ds_ic = xr.concat(
        [dsdict[i] for i in ens_ids], dim=xr.DataArray(ens_ids, dims="ensemble", name="ensemble"))

    return ds_ic

#%%
########          LOAD SIMULATION DATA           ############
#############################################################

### ****************************************************************
# --- TIMESTAMP
date = "20250610_23" 
tstamp = datetime.strptime(date, "%Y%m%d_%H")

base_dir = f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/{date}"


#%%



ds_example = xr.open_dataset(f"{base_dir}/era_ne20pm_Nx256dx2000/data_assim/run/output/graspOutSimdata.control.nc")
xf_vals = ds_example["xf"].values
yf_vals = ds_example["yf"].values

ic_dict = {}
for key in ["wn","rn","nmc","era","bv"]:
    ds_ic = load_ic_ensemble(key)
    ic_dict[key] = ds_ic



#%%

## SetUp Map details
utm31 = ccrs.epsg(32631)   # data CRS
plate = ccrs.PlateCarree() # lon/lat display CRS


ncols = len(list(ic_dict))



cmap   = "RdBu_r"

vmax=1.5
norm = mpl.colors.Normalize(vmin=-vmax, vmax=vmax+0.01)

for idx, (key, ds_ic) in enumerate(ic_dict.items()):
    
    fig,ax = plt.subplots(
        ncols=1, nrows=1, 
        sharey=True, sharex=True,
        figsize=(5, 3), 
        subplot_kw={"projection": plate}, dpi=300
        )


    lonlat_box = geo.setup_map(ax=ax, crs=plate, draw_domain=True, x_grasp=xf_vals, y_grasp=yf_vals)
    # lonlat_box = geo.setup_map(ax=ax[idx], crs=plate, draw_domain=True, x_grasp=xf_vals, y_grasp=yf_vals)

    # da = ds_ic["M"].sel(zf=200, method="nearest").mean(dim="ensemble")
    da = ds_ic["M"].sel(zf=200, method="nearest").isel(ensemble=9)
    
    im = geo.plot_grasp_geo_coords(
        # ax=ax[idx], 
        ax=ax, 
        da=da, 
        transform=utm31, 
        cmap=cmap, 
        norm=norm
        )

    if idx == 4:
        add_cb(ax, im, size="2.2%", pad=0.02, extend="both") 
        # add_cb(ax[idx], im, size="2.2%", pad=0.02, extend="both") 

    # ax[idx].set_title(key)
    ax.set_title(key)
#%%


color_exp_dict = {
    "wn": "cyan",
    "rn": "tab:red",
    "nmc": "tab:orange",
    "bv": "tab:blue",
    "era": "tab:purple",
    "ctrl": "k"
}

title_ensgen_dict = {
    "wn":   "White Noise",
    "rn":   "Red Noise",
    "nmc":  "NMC",
    "bv":   "Breeding Vector",
    "era":  "ERA5Ens",
    "ctrl": "CTRL"
}

def compute_spectra(da):
    if "zf" in da.dims:
        raise NotImplementedError("Spectra can only be computed on specific level")
    bins_f, kvals_f = spectral.S_kh(da)
    return bins_f, kvals_f


def plot_spectra(
        diff_dict,
        varname,
        zlev=200,
        membid=None,
        onefig=False
):
    """ Plot spectra plot based on different perturbations fileds """

    dafoo = diff_dict[list(diff_dict)[0]]
    dy = dafoo["yf"][1]  - dafoo["yf"][0]
    dx = dafoo["xf"][1]  - dafoo["xf"][0]
    Ly = dafoo["yf"][-1] - dafoo["yf"][0] + dy
    Lx = dafoo["xf"][-1] - dafoo["xf"][0] + dx
    assert Lx == Ly, f"Spectra must be computed on SQUARE domain! Lx={Lx}, Ly={Ly}"

    if onefig:
        ## START PLOTTING
        fig,ax = plt.subplots(ncols=1, nrows=1, 
                            sharey=False, sharex=False,
                            figsize=(6, 4), 
                            dpi=150)
        axs = [ax, ax, ax, ax]

    else:
        ncols = 2
        nrows = 2
        fig,axs = plt.subplots(ncols=ncols, nrows=nrows, 
                            sharey=False, sharex=False,
                            figsize=(3*ncols, 3*nrows), 
                            dpi=150)
    
        axs = axs.flatten() 
   
    ## START PLOTTING
    for i, (key, da) in enumerate(diff_dict.items()):

        if key == "wn":
            ax = axs[i]
        else:
            ax = axs[i-1]
        
        da = da.sel(zf=zlev, method="nearest")[varname]

        # Loop over all members to get averaged spectra
        # if "ensemble" in da.dims and len(da.sizes) == 3:
        if membid is None:
            bins_list = []
            kvals_ref = None
            
            for mem in da["ensemble"].values:
                if mem==0:
                    continue
                da_memb = da.sel(ensemble=mem)
                bins_f, kvals_f = compute_spectra(da_memb)
        
                if kvals_ref is None:
                    kvals_ref = kvals_f
                else:
                    # safety: ensure same k-grid
                    if not np.allclose(kvals_f, kvals_ref):
                        raise ValueError("kvals differ between members (unexpected).")

                bins_list.append(bins_f)

            bins_f = np.mean(np.stack(bins_list, axis=0), axis=0)  # (nk,)
            kvals_f = kvals_ref
        else:
            bins_f, kvals_f = compute_spectra(da.sel(ensemble=membid))
            # raise ValueError(f"Extra dimension must have name 'ensemble', not {da.dims}")
                    

        # --- Plotting   
        lam_km = (Lx.item() / kvals_f) / 1000 # Convert wavenumbers to kilometers         
        ax.loglog(
            lam_km, bins_f*kvals_f, 
            label=title_ensgen_dict[key], 
            color=color_exp_dict[key.lower()])
        ax.set_xlim(np.ceil(lam_km.max()/1000)*1000,1)   # robust “flip” on log axis
        ax.grid(alpha=0.25)
        
        ax.set_ylim(None,1e-2)
        
        ax.set_ylabel("k * S(k)")
        if i>0:
            if i==1:
                title = "White Noise & " + title_ensgen_dict[key]
                ax.set_title(title)
            else:
                ax.set_title(title_ensgen_dict[key])
        ax.set_xlabel("Wavelength [km]")
    
    if onefig:
        ax.legend(loc="lower left")

    fig.tight_layout()
    
    



#%%

plot_spectra(diff_dict=ic_dict, varname="M", zlev=200, membid=None, onefig=True)



# %%
