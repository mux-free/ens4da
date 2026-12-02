"""
Left sucht aht plot_indiv_case.py does not break

"""


#%%
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datetime import datetime, timedelta


import ensemble4da.plot_fct.grasp_on_geomap as geo
import cartopy.crs as ccrs
from utils.utils_plotting import add_cb
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# from ensemble4da.observations.simloader import load_data
import ensemble4da.evaluation.plotting_func.spectral_plots as specplot
import plotting_analysis.spectral as spectral 



#%%

basedir="/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/"


## =========================
# General Functions
## =========================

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


def load_restart_diffs(
        fdir:str|Path, 
        member:int, 
        fname:str, 
        varname="u", 
        zlevs:int|slice=200,
        ):




    dc = xr.open_dataset(f"{fdir}/{fname}")
    dm = xr.open_dataset(f"{fdir}_m{str(member).zfill(2)}/{fname}")

    if varname=="u":
        dc = dc[varname].rename({"xh":"xf"})
        dm = dm[varname].rename({"xh":"xf"})
    elif varname=="v":
        dm = dm[varname].rename({"yh":"yf"})
        dc = dc[varname].rename({"yh":"yf"})


    if isinstance(zlevs, slice):
        dc = dc.sel(zf=zlevs)
        dm = dm.sel(zf=zlevs)
    elif isinstance(zlevs, int):
        dc = dc.sel(zf=zlevs, method="nearest")
        dm = dm.sel(zf=zlevs, method="nearest")
    else:
        raise ValueError("zlevs wrong")

    # -- Calc difference
    dd = dm-dc


    return dd


def draw_domain(ax, da, 
                x_idx=(64, 192), 
                y_idx=(76, 204), 
                transform=None,
                **kwargs):

    import matplotlib.patches as patches
    # Extract coordinate values from indices
    x0 = da.xf.isel(xf=x_idx[0]).item()
    x1 = da.xf.isel(xf=x_idx[1]).item()
    y0 = da.yf.isel(yf=y_idx[0]).item()
    y1 = da.yf.isel(yf=y_idx[1]).item()

    # Ensure proper ordering
    xmin, xmax = sorted([x0, x1])
    ymin, ymax = sorted([y0, y1])

    width = xmax - xmin
    height = ymax - ymin

    rect = patches.Rectangle(
        (xmin, ymin),
        width,
        height,
        fill=False,
        edgecolor=kwargs.get("edgecolor", "black"),
        linewidth=kwargs.get("linewidth", 1.5),
        linestyle=kwargs.get("linestyle", "-"),
        alpha=kwargs.get("alpha", 0.7),
        transform=transform
    )

    ax.add_patch(rect)



#%%
## ==============================================================
## SpinUp-Spectra of methods that where a random field is added
## ==============================================================
def plot_spinup_addative_noise(
        date, 
        pre_multiplied=True, 
        method="wn", 
        method_dict:dict|None=None,
        fig_savedir:Path|None=None
        ):


    method_dict_default = {
        "rn": "rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
        "wn": "wn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
        "nmc": "nmc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
        "era": "era_ne20pm_Nx256dx2000"
        }

    if method_dict is None:
        method_dict = method_dict_default

    if method not in list(method_dict):
        raise ValueError(method)

    date_dt = datetime.strptime(date, "%Y%m%d_%H")
    dt_spinup = date_dt - timedelta(hours=4)

    base_folder = f"{basedir}/{date}/{method_dict[method]}/data_assim/spinup/{dt_spinup.strftime('%Y/%m/%d/%H')}"
    fname1="graspInRestart_spinup.000.nc"
    fname2="IC_control_t0.000.nc"


    zlev = 300
    # -------------------
    # --- Spectral Plot
    # ------------------
    ncols, nrows = 2, 1
    fig, ax = plt.subplots(ncols=ncols, nrows=nrows, figsize=(5*ncols,3*nrows), sharey=True)

    # --- define colormap + normalization ---
    cmap = plt.cm.viridis_r   # choose any colormap you like

    if method=="rn":
        iter_list = [2 + ((m_nr+1)/6) for m_nr in range(1,11)]
        lobo = np.ceil(iter_list[0]*10) / 10 
        upbo = np.floor(iter_list[-1]*10) / 10 
        cbar_label=r"Slope $\alpha$ of $k^{-\alpha}$"
    else:
        lobo = 1
        upbo = 10
        iter_list = range(1,11)
        cbar_label="Ensemble Member"


    norm = mpl.colors.Normalize(vmin=lobo, vmax=upbo)

    datasets=[]
    for idx, fn in enumerate([fname1, fname2]):

        dss = []
        for i, alpha in enumerate(iter_list):
            # print(f"i:{i},  alpha: {alpha}")
            

            da = load_restart_diffs(base_folder, i+1, fname=fn, zlevs=zlev)
            
            da_spec = da.isel(xf=slice(64,192), yf=slice(64,192))
            bins_f, kvals_f = compute_spectra(da_spec)

                
            dss.append(da)


            # --- Plot details
            N = da_spec["yf"].shape[0]
            dx_m = 2000.0
            L_m  = N * dx_m
            lam_km = (L_m / kvals_f) / 1000.0
            color = cmap(norm(alpha))  # <-- map i to color


            k = kvals_f if  pre_multiplied else 1
            ax[idx].loglog(lam_km, k*bins_f, color=color)


        # --- Plotting
        ax[idx].set_xlim(np.ceil(lam_km.max() / 1000) * 1000, 1)
        ax[idx].set_ylim(2e-6, 1e-1)
        ax[idx].grid()
        ax[idx].set_xlabel("Wavelength [km]")

        ds_ens = xr.concat(dss, dim="member")
        datasets.append(ds_ens.mean(dim="member"))


    if pre_multiplied:
        ax[0].set_ylabel(f"k * S(k)")
    else:
        ax[0].set_ylabel(f"S(k)")

    ax[0].set_title(f"{method} spectra before spin-up")
    ax[1].set_title(f"{method} spectra after spin-up")

    # --- shared colorbar ---
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar = fig.colorbar(sm, ax=ax, orientation='vertical')
    cbar.set_label(cbar_label)

    if fig_savedir is not None:
        fig.savefig(fig_savedir / f"spectra_spinup_{method}.png", dpi=200, bbox_inches="tight")
    plt.close()    
    

    # -------------
    # -- Geoplot
    # -------------
    zlev=300

    
    ds_start = datasets[0]#.sel(zf=zlev,method="nearest")
    ds_end   = datasets[1]#.sel(zf=zlev,method="nearest")


    # --- Load an example simdata in order to get correct xf and yf arrays
    sd_dir = f"{basedir}/{date}/{method_dict[method]}/data_assim/run/output/"
    ds_sd = xr.open_dataset(f"{sd_dir}/graspOutSimdata.control.nc")
    ds_start["xf"],ds_start["yf"] = ds_sd["xf"], ds_sd["yf"]
    ds_end["xf"],ds_end["yf"] = ds_sd["xf"], ds_sd["yf"]
    


    utm31 = ccrs.epsg(32631)   # data CRS
    plate = ccrs.PlateCarree() # lon/lat display CRS
    cmap   = "RdBu_r"

    vmax = 0.75
    norm = mpl.colors.Normalize(vmin=-vmax, vmax=vmax+0.01)
    xf_adjust, yf_adjsut = ds_start["xf"].values, ds_start["yf"].values


    ncols=2
    fig,ax = plt.subplots(ncols=ncols, nrows=1, 
        sharey=True, sharex=True,
        figsize=(6*ncols, 4), 
        subplot_kw={"projection": plate}, dpi=300
        )


    for i, da in enumerate([ds_start, ds_end]):

        lonlat_box = geo.setup_map(
            ax=ax[i], crs=plate, draw_domain=True, 
            x_grasp=xf_adjust, y_grasp=yf_adjsut)


        im = geo.plot_grasp_geo_coords(
            ax=ax[i], 
            da=da, 
            transform=utm31, 
            cmap=cmap, 
            norm=norm
            )
        
        draw_domain(ax[i], da, transform=utm31, edgecolor="k", linewidth=1.2)


    ax[0].set_title(f"Raw Perturbs (ens-mean)  |  z: {zlev}m")
    ax[1].set_title(f"Spun-Up Perturbs (ens-mean)  |  {method}")

    add_cb(ax[0], im, size="2.2%", pad=0.02, extend="both")   
    add_cb(ax[1], im, size="2.2%", pad=0.02, extend="both") 

    if fig_savedir is not None:
        fig.savefig(fig_savedir / f"ensmean_perts_{method}.png", dpi=200, bbox_inches="tight")
    plt.close()
    




# ======================================================================
# Breeding -- Per member and breeding-cycle plots
# ======================================================================
def plot_spinup_breeding(date, pre_multiplied=True, fig_savedir:Path|None=None):

    # --- Load Spectra data
    ddir=f"{basedir}/{date}/bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000/breeding/run"
    da_rsi_spectra = xr.open_dataset(f"{ddir}/spectra.RsI.enspert.nc")
    lam_km = da_rsi_spectra["wavelength_km"]
    nr_lines_per_plot = da_rsi_spectra["time"].values.shape[0]

    # --- Plotting 1) --> Spectra for each member over all breeding-cycles (one panel per member)
    ncols=5
    nrows=2
    fig, axs = plt.subplots(ncols=ncols, nrows=nrows, figsize=(4*ncols,3.2*nrows), sharey=True, sharex=True)
    ax = axs.ravel()

    cmap = plt.cm.viridis_r   # choose any colormap you like
    norm = mpl.colors.Normalize(vmin=0, vmax=nr_lines_per_plot-1)

    radii_list = [5,5,10,10,10,15,15,15,20,20]
    for i, m in enumerate(da_rsi_spectra["member"].values):
        for j, time in enumerate(da_rsi_spectra["time"].values):
            color = cmap(norm(j))
            
            
            k = da_rsi_spectra["k"] if  pre_multiplied else 1
            ax[i].loglog(lam_km, k*da_rsi_spectra["M"].sel(time=time, member=m), color=color)

        ax[i].set_xlim(np.ceil(lam_km.max() / 1000) * 1000, 1)
        ax[i].set_title(f"Rescale radius: {radii_list[i]}")

        if i >= ncols:
            ax[i].set_xlabel("Wavelength [km]")


    # --- shared colorbar ---
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical')
    cbar.set_label("Breeding Step")



    # --- Plotting 2) --> Avergae Spectra of Ensemble-Perts (all members in 1 panel)
    da_rsi_spectra_ensmean = da_rsi_spectra.mean(dim="member")

    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(5,3))
    for i in range(nr_lines_per_plot):
        da = da_rsi_spectra_ensmean.isel(time=i)
        lam_km = da["wavelength_km"]
        color = cmap(norm(i))
        k = da_rsi_spectra["k"] if  pre_multiplied else 1
        ax.loglog(lam_km, k* da["M"], color=color)
    ax.set_xlim(lam_km.max(), lam_km.min())
    ax.set_xlim(np.ceil(lam_km.max() / 1000) * 1000, 1)
    ax.set_title("Mean of Perturbation-Spectra (BV)")

    if pre_multiplied:
        ax.set_ylabel(f"k * S(k)")
    else:
        ax.set_ylabel(f"S(k)")

    # --- shared colorbar ---
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar = fig.colorbar(sm, ax=ax, orientation='vertical')
    cbar.set_label("Breeding-Cyle")
    ax.set_xlabel("Wavelength [km]")

    # --- Save Dataset
    if fig_savedir is not None:
        fig.savefig(fig_savedir / "spectra_spinup_bvcycles.png", dpi=200, bbox_inches="tight")
    plt.close()


    ## ==============================================================
    ## SpinUp-Evolution of Breeding
    ## ==============================================================
    datasets = [
        "graspRestartIn.control.nc",
        "graspRestartIn.ensemble.nc",
        "graspRestartOut.control.nc",
        "graspRestartOut.ensemble.nc"
    ]

    # --- Load Data
    bvdir = f"{basedir}/{date}/bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000/breeding/run"
    rsi_c = xr.open_dataset(f"{bvdir}/{datasets[0]}")
    rsi_m = xr.open_dataset(f"{bvdir}/{datasets[1]}")
    rso_c = xr.open_dataset(f"{bvdir}/{datasets[2]}")
    rso_m = xr.open_dataset(f"{bvdir}/{datasets[3]}")

    # --- Compute difference
    drsi = rsi_m["M_avg"] - rsi_c["M"]
    drso = rso_m["M_avg"] - rso_c["M"]

    # --- Load an example simdata in order to get correct xf and yf arrays
    sd_dir = f"{basedir}/{date}/bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000/data_assim/run/output/"
    ds_sd = xr.open_dataset(f"{sd_dir}/graspOutSimdata.control.nc")
    drsi["xf"],drsi["yf"] = ds_sd["xf"], ds_sd["yf"]
    drso["xf"],drso["yf"] = ds_sd["xf"], ds_sd["yf"]


    zlev=300
    drsi = drsi.sel(zf=zlev, method="nearest")
    drso = drso.sel(zf=zlev, method="nearest")
    time_steps = drsi.time.values.shape[0]
    
    utm31 = ccrs.epsg(32631)   # data CRS
    plate = ccrs.PlateCarree() # lon/lat display CRS
    cmap   = "RdBu_r"

    vmax = 0.75
    norm = mpl.colors.Normalize(vmin=-vmax, vmax=vmax+0.01)


    xf_adjust, yf_adjsut = drsi["xf"].values, drsi["yf"].values


    nrows=2
    ncols=time_steps
    fig,ax = plt.subplots(
        ncols=ncols, nrows=nrows, 
        sharey=True, sharex=True,
        figsize=(6*ncols, 4*nrows), 
        subplot_kw={"projection": plate}, dpi=300
        )


    for i in range(time_steps):
            
        for j, da in enumerate([drsi, drso]):

            lonlat_box = geo.setup_map(
                ax=ax[j,i], crs=plate, draw_domain=True, 
                x_grasp=xf_adjust, y_grasp=yf_adjsut)


            im = geo.plot_grasp_geo_coords(
                ax=ax[j,i], 
                da=da.isel(time=i), 
                transform=utm31, 
                cmap=cmap, 
                norm=norm
                )
            draw_domain(ax[j,i], da, transform=utm31, edgecolor="k", linewidth=1.2)

        ax[0,i].set_title(f"Start-Cycle: {i+1}  |  z: {zlev}m")
        ax[1,i].set_title(f"End-Cyle: {i+1}")

    add_cb(ax[0,i], im, size="2.2%", pad=0.02, extend="both")   
    add_cb(ax[1,i], im, size="2.2%", pad=0.02, extend="both") 

    # --- Save Dataset
    if fig_savedir is not None:
        fig.savefig(fig_savedir / "ensmean_perts_bvcycles.png", dpi=200, bbox_inches="tight")
    plt.close()

#%%











def plot_spinup_eraens(date, pre_multiplied=True, zlev=300, fig_savedir:Path|None=None, t0_present=False):
    """ Plot Spectra and fields of spun-up era5-ens """
    

    date_dt = datetime.strptime(date, "%Y%m%d_%H")
    dt_spinup = date_dt - timedelta(hours=4)

    base_folder = f"{basedir}/{date}/era_ne20pm_Nx256dx2000/data_assim/spinup/{dt_spinup.strftime('%Y/%m/%d/%H')}"
    
    
    fname1="graspInRestart_spinup.000.nc"
    fname2="IC_control_t0.000.nc"
    if t0_present:
        files = dict(t0=fname1, t1=fname2)
    else:
        files = dict(t1=fname2)

    title_list = {
        "t0": f"ERA5 before spin-up",
        "t1": f"ERA5 after spin-up"
    }


    # -------------------
    # --- Spectral Plot
    # ------------------
    ncols, nrows = len(files), 1
    fig, ax = plt.subplots(ncols=ncols, nrows=nrows, figsize=(5*ncols,3*nrows), sharey=True)

    if len(files)==1:
        ax = [ax]

    # --- define colormap + normalization ---
    cmap = plt.cm.viridis_r   # choose any colormap you like



    lobo = 1
    upbo = 10
    iter_list = range(1,11)
    cbar_label="Ensemble Member"


    norm = mpl.colors.Normalize(vmin=lobo, vmax=upbo)

    datasets={}
    for idx, (key,fn) in enumerate(files.items()):

        dss = []
        for i, alpha in enumerate(iter_list):
            
            da = load_restart_diffs(base_folder, i+1, fname=fn, zlevs=zlev)
            
            da_spec = da.isel(xf=slice(64,192), yf=slice(64,192))
            bins_f, kvals_f = compute_spectra(da_spec)

                
            dss.append(da)


            # --- Plot details
            N = da_spec["yf"].shape[0]
            dx_m = 2000.0
            L_m  = N * dx_m
            lam_km = (L_m / kvals_f) / 1000.0
            color = cmap(norm(alpha))  # <-- map i to color


            k = kvals_f if  pre_multiplied else 1
            ax[idx].loglog(lam_km, k*bins_f, color=color)


        # --- Plotting
        ax[idx].set_xlim(np.ceil(lam_km.max() / 1000) * 1000, 1)
        ax[idx].set_ylim(2e-6, 1e-1)
        ax[idx].grid()
        ax[idx].set_xlabel("Wavelength [km]")
        ax[idx].set_title(title_list[key])

        ds_ens = xr.concat(dss, dim="member")
        datasets[key] = ds_ens.mean(dim="member")


    if pre_multiplied:
        ax[0].set_ylabel(f"k * S(k)")
    else:
        ax[0].set_ylabel(f"S(k)")


    # --- shared colorbar ---
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar = fig.colorbar(sm, ax=ax, orientation='vertical')
    cbar.set_label(cbar_label)

    if fig_savedir is not None:
        fig.savefig(fig_savedir / f"spectra_spinup_eraens.png", dpi=200, bbox_inches="tight")
    
    plt.close()    
    

    # -------------
    # -- Geoplot
    # -------------
    zlev=300



    utm31 = ccrs.epsg(32631)   # data CRS
    plate = ccrs.PlateCarree() # lon/lat display CRS
    cmap   = "RdBu_r"

    vmax = 0.75
    norm = mpl.colors.Normalize(vmin=-vmax, vmax=vmax+0.01)
    


    fig,ax = plt.subplots(ncols=ncols, nrows=1, 
        sharey=True, sharex=True,
        figsize=(6*ncols, 4), 
        subplot_kw={"projection": plate}, dpi=300
        )
    if ncols==1:
        ax=[ax]

    for i, (key,da) in enumerate(datasets.items()):

        # --- Load an example simdata in order to get correct xf and yf arrays
        sd_dir = f"{basedir}/{date}/era_ne20pm_Nx256dx2000/data_assim/run/output/"
        ds_sd = xr.open_dataset(f"{sd_dir}/graspOutSimdata.control.nc")
        # ds_start["xf"],ds_start["yf"] = ds_sd["xf"], ds_sd["yf"]
        da["xf"],da["yf"] = ds_sd["xf"], ds_sd["yf"]
        xf_adjust, yf_adjsut = da["xf"].values, da["yf"].values
        

        lonlat_box = geo.setup_map(
            ax=ax[i], crs=plate, draw_domain=True, 
            x_grasp=xf_adjust, y_grasp=yf_adjsut)


        im = geo.plot_grasp_geo_coords(
            ax=ax[i], 
            da=da, 
            transform=utm31, 
            cmap=cmap, 
            norm=norm
            )
        
        draw_domain(ax[i], da, transform=utm31, edgecolor="k", linewidth=1.2)

        ax[i].set_title(title_list[key])
    

          
        add_cb(ax[i], im, size="2.2%", pad=0.02, extend="both") 

    if fig_savedir is not None:
        fig.savefig(fig_savedir / f"ensmean_perts_era.png", dpi=200, bbox_inches="tight")
    
    






#%%
if __name__ == "__main__":
    savedir_base = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/experiments/")


    
    date = "20250901_23"


    
    print(date)
    # date="20251213_04"
    fig_savedir_era = savedir_base / date / "ensgen" / "era"
    fig_savedir_era.mkdir(parents=True, exist_ok=True)
    plot_spinup_eraens(date, pre_multiplied=True, zlev=300, fig_savedir=fig_savedir_era)


        # plot_spinup_addative_noise(date, pre_multiplied=True, method="era", fig_savedir=None)

    # dates = [
    #     # --- PROBLEM CASES ---
    #     # "20250327_19", ---> Probelm with calculating BV figures (maps)
    #     # "20250405_20", ---> wn : 'graspInRestart_spinup.00.nc'
    #     # "20250511_15", ---> wn : 'graspInRestart_spinup.00.nc'
    #     # "20250717_03", ---> wn : 'graspInRestart_spinup.00.nc'
    #     # "20250724_02", ---> wn : 'graspInRestart_spinup.00.nc'
    #     # "20250823_04", ---> wn : 'graspInRestart_spinup.00.nc'
    #     # "20250915_17", ---> wn : 'graspInRestart_spinup.00.nc'
    #     # -----------------------------------------------------------------------------------------
        
    #     "20251213_04"
    #     ]



    # for date in dates:
    #     print(date)
    #     for meth in ["wn","rn","nmc"]:
    #         fig_savedir_add = savedir_base / date / "ensgen" /meth
    #         fig_savedir_add.mkdir(parents=True, exist_ok=True)
    #         plot_spinup_addative_noise(date, pre_multiplied=True, method=meth, fig_savedir=fig_savedir_add)
        
    #     fig_savedir_bv = savedir_base / date / "ensgen" / "bv"
    #     fig_savedir_bv.mkdir(parents=True, exist_ok=True)
    #     plot_spinup_breeding(date, pre_multiplied=True, fig_savedir=fig_savedir_bv)

    #     plt.close()



#%%






date = "20250901_23"
pre_multiplied=True
zlev=300
t0_present=True
date_dt = datetime.strptime(date, "%Y%m%d_%H")
dt_spinup = date_dt - timedelta(hours=4)

base_folder = f"{basedir}/{date}/era_ne20pm_Nx256dx2000/data_assim/spinup/{dt_spinup.strftime('%Y/%m/%d/%H')}"


fname1="graspInRestart_spinup.000.nc"
fname2="IC_control_t0.000.nc"
if t0_present:
    files = dict(t0=fname1, t1=fname2)
else:
    files = dict(t1=fname2)

title_list = {
    "t0": f"ERA5 before spin-up",
    "t1": f"ERA5 after spin-up"
}


# -------------------
# --- Spectral Plot
# ------------------
ncols, nrows = len(files), 1
fig, ax = plt.subplots(ncols=ncols, nrows=nrows, figsize=(5*ncols,3*nrows), sharey=True)

if len(files)==1:
    ax = [ax]

# --- define colormap + normalization ---
cmap = plt.cm.viridis_r   # choose any colormap you like



lobo = 1
upbo = 10
iter_list = range(1,11)
cbar_label="Ensemble Member"


norm = mpl.colors.Normalize(vmin=lobo, vmax=upbo)

datasets={}
for idx, (key,fn) in enumerate(files.items()):

    dss = []
    for i, alpha in enumerate(iter_list):
        
        da = load_restart_diffs(base_folder, i+1, fname=fn, zlevs=zlev)
        
        da_spec = da.isel(xf=slice(64,192), yf=slice(64,192))
        bins_f, kvals_f = compute_spectra(da_spec)

            
        dss.append(da)


        # --- Plot details
        N = da_spec["yf"].shape[0]
        dx_m = 2000.0
        L_m  = N * dx_m
        lam_km = (L_m / kvals_f) / 1000.0
        color = cmap(norm(alpha))  # <-- map i to color


        k = kvals_f if  pre_multiplied else 1
        ax[idx].loglog(lam_km, k*bins_f, color=color)


    # --- Plotting
    ax[idx].set_xlim(np.ceil(lam_km.max() / 1000) * 1000, 1)
    ax[idx].set_ylim(2e-6, 1e-1)
    ax[idx].grid()
    ax[idx].set_xlabel("Wavelength [km]")
    ax[idx].set_title(title_list[key])

    ds_ens = xr.concat(dss, dim="member")
    datasets[key] = ds_ens.mean(dim="member")


if pre_multiplied:
    ax[0].set_ylabel(f"k * S(k)")
else:
    ax[0].set_ylabel(f"S(k)")


# --- shared colorbar ---
sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

cbar = fig.colorbar(sm, ax=ax, orientation='vertical')
cbar.set_label(cbar_label)

# if fig_savedir is not None:
#     fig.savefig(fig_savedir / f"spectra_spinup_eraens.png", dpi=200, bbox_inches="tight")

plt.close()    


# -------------
# -- Geoplot
# -------------
zlev=300



utm31 = ccrs.epsg(32631)   # data CRS
plate = ccrs.PlateCarree() # lon/lat display CRS
cmap   = "RdBu_r"

vmax = 0.75
norm = mpl.colors.Normalize(vmin=-vmax, vmax=vmax+0.01)



fig,ax = plt.subplots(ncols=ncols, nrows=1, 
    sharey=True, sharex=True,
    figsize=(6*ncols, 4), 
    subplot_kw={"projection": plate}, dpi=300
    )
if ncols==1:
    ax=[ax]

for i, (key,da) in enumerate(datasets.items()):

    # --- Load an example simdata in order to get correct xf and yf arrays
    sd_dir = f"{basedir}/{date}/era_ne20pm_Nx256dx2000/data_assim/run/output/"
    ds_sd = xr.open_dataset(f"{sd_dir}/graspOutSimdata.control.nc")
    # ds_start["xf"],ds_start["yf"] = ds_sd["xf"], ds_sd["yf"]
    da["xf"],da["yf"] = ds_sd["xf"], ds_sd["yf"]
    xf_adjust, yf_adjsut = da["xf"].values, da["yf"].values
    

    lonlat_box = geo.setup_map(
        ax=ax[i], crs=plate, draw_domain=True, 
        x_grasp=xf_adjust, y_grasp=yf_adjsut)


    im = geo.plot_grasp_geo_coords(
        ax=ax[i], 
        da=da, 
        transform=utm31, 
        cmap=cmap, 
        norm=norm
        )
    
    draw_domain(ax[i], da, transform=utm31, edgecolor="k", linewidth=1.2)

    ax[i].set_title(title_list[key])


        
    add_cb(ax[i], im, size="2.2%", pad=0.02, extend="both") 

# if fig_savedir is not None:
#     fig.savefig(fig_savedir / f"ensmean_perts_era.png", dpi=200, bbox_inches="tight")



