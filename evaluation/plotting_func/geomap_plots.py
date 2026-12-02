import numpy as np
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.animation import FuncAnimation, FFMpegWriter

from pathlib import Path
from datetime import datetime, timedelta

# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# --- Own modules
import ensemble4da.plot_fct.grasp_on_geomap as geo
from utils.utils_plotting import add_cb
from utils.utils_OBScoords import get_observation_coords as lidar_coord_dict







# ==============================================================================================================================
# --- HELPERS
# --------------


title_ensgen_dict = {
    "wn":   "WhiteNoise",
    "rn":   "RedNoise",
    "nmc":  "NMC",
    "bv":   "Breeding",
    "era":  "ERA5Ens",
    "ctrl": "CTRL",
    "hybrid": "NMC_BV"
}



def get_robust_max(case_dict:dict, varname:str, zlev: int|None, q:float = 0.995):
    fields = []

    for key, expdict in case_dict.items():
        if "obs" in key:
            continue

        da_da = expdict["ds_da"][f"{varname}_avg"]
        da_ct = expdict["ds_ctrl"][varname]

        # align time/coords defensively (helps if there are small coord mismatches)
        da_da, da_ct = xr.align(da_da, da_ct, join="inner")

        if zlev is not None:
            da_da = da_da.sel(zf=zlev, method="nearest")
            da_ct = da_ct.sel(zf=zlev, method="nearest")

        fields.append(abs(da_da - da_ct))

    if not fields:
        return np.nan

    # concatenate along a new dimension and take quantile over everything
    stack = xr.concat(fields, dim="case")

    # quantile over all non-scalar dims (typically case,time,y,x)
    dims = list(stack.dims)
    vmax = stack.quantile(q, dim=dims)

    return float(vmax.values)
    return max98

def get_perturbation(
    ensdict:dict,
    varname:str,
    pert_type:str,
    zlev:int|None,
    prior_spread:bool=True,
    ):

    if pert_type == "analysis_update": 
        da = (ensdict["ds_rsi"][varname+"_avg"] - ensdict["ds_rso"][varname+"_avg"])
    elif "ic_pert" in pert_type:
        da = (ensdict["ds_rsi"][varname+"_avg"] - ensdict["ds_rsi_ctrl"][varname])
    elif "prior" in pert_type:
        da = (ensdict["ds_rso"][varname+"_avg"] - ensdict["ds_rso_ctrl"][varname])
    elif pert_type == "ens_spread":
        if prior_spread:
            da = ensdict["ds_rso"][varname+"_std"]
        else:
            da = ensdict["ds_rsi"][varname+"_std"]
    else:
        raise ValueError(f"pert_type must be either 'analysis_update', 'ic_pert' or 'ens_spread'. Not {pert_type}")
    
    if zlev:
        da = da.sel(zf=zlev,method="nearest")
    
    return da

# ==============================================================================================================================
# ==============================================================================================================================










# ==============================================================================================================================
# --- PLOT OF VARIOUS DIFFERENCE FIELDS ON GeoMap @ ASSIMILATION UPDATE TIMES
# ==============================================================================================================================
def plot_ensemble_stats_on_geomap(
        dict_of_methods, 
        pert_type:str, 
        varname:str, 
        maxval:float|None=None,
        zlev=None,
        prior_spread=False,
        time_islice=slice(None,None),
        assim_lidars:list|None=None,
        valid_lidars:list|None=None,
        contour:None|float=None,
        fig_savedir:Path|None=None
        ):

    # Ensure corret perturbation type
    if pert_type == "analysis_update":
        desc = "Analysis update"
    elif "ic_pert" in pert_type:
        desc = "post perturbation"
    elif "prior" in pert_type:
        desc = "prior perturbation"

    elif pert_type == "ens_spread":
        if prior_spread:
            desc = "Ensemble Spread (prior)"
        else:
            desc = "Ensemble Spread (analysis)"
    else:
        raise ValueError(f"pert_type must be either 'analysis_update', 'ic_pert' or 'ens_spread'. Not {pert_type}")


    diff_dict=dict()
    da=xr.DataArray()
    for key, ensdict in dict_of_methods.items():
        da = get_perturbation(ensdict, varname, pert_type=pert_type, zlev=zlev, prior_spread=prior_spread)
        da = da.isel(time=time_islice)
        # da = adjust_coord(da, xftrue, yftrue)
        diff_dict[key] = da

    times = da["time"].values[:-1]
    xf_adjust, yf_adjsut = da["xf"].values, da["yf"].values


    # --- PLOTTING
    ## SetUp Map details
    utm31 = ccrs.epsg(32631)   # data CRS
    plate = ccrs.PlateCarree() # lon/lat display CRS


    if maxval is None:
        vmax = get_robust_max(case_dict=dict_of_methods, varname="M", zlev=zlev)
    else:
        vmax = maxval

    vmin   = -vmax    if not pert_type == "ens_spread" else 0
    cmap   = "RdBu_r" if not pert_type == "ens_spread" else "afmhot_r"
    extend = "both"   if not pert_type == "ens_spread" else "max"
    
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax+0.01)
    
    ncols = len(list(dict_of_methods))
    nrows = times.shape[0]


    ## START PLOTTING
    fig,ax = plt.subplots(
        ncols=ncols, nrows=nrows, 
        sharey=True, sharex=True,
        figsize=(6*ncols, 4*nrows), 
        subplot_kw={"projection": plate}, dpi=300
        )
    
    for i, time in enumerate(times):
        
        for idx in range(ncols):
            lonlat_box = geo.setup_map(ax=ax[i,idx], crs=plate, draw_domain=True, x_grasp=xf_adjust, y_grasp=yf_adjsut)
        
        for j, (key, da) in enumerate(diff_dict.items()):
        
            if contour is not None:   
                cs = geo.plot_grasp_geo_coords(
                    ax=ax[i,j],
                    da=da.sel(time=time), 
                    transform=utm31,  
                    contour=contour, 
                    contour_kwargs={"linewidths": 0.8, "colors": "k"},
                    clabel=True)
            
            else:
                im = geo.plot_grasp_geo_coords(
                    ax=ax[i,j], 
                    da=da.sel(time=time), 
                    transform=utm31, 
                    cmap=cmap, 
                    norm=norm
                    )

                add_cb(ax[i,j], im, size="2.2%", pad=0.02, extend=extend)

                method_name = title_ensgen_dict.get(key, None)
                title = method_name if method_name is not None else key
                ax[i,j].set_title(f"{title}  |  Time: {str(time)[11:16]}", fontsize=12)


            # Add obs-stations
            if assim_lidars is not None:
                coord_dict={}
                for key,values in lidar_coord_dict().items():
                    if key in assim_lidars:
                        coord_dict[key] = values
                geo.plot_obs_network(ax=ax[i,j], coord_dict=coord_dict, color="tab:red")
            if valid_lidars is not None:
                coord_dict={}
                for key,values in lidar_coord_dict().items():
                    if key in valid_lidars:
                        coord_dict[key] = values
                geo.plot_obs_network(ax=ax[i,j], coord_dict=coord_dict, color="tab:green")




    ## --- Column titles (once, no time)
    fig.subplots_adjust(top=0.92)  # leave room for column headers
    for j, key in enumerate(diff_dict.keys()):
        pos = ax[0, j].get_position()
        x = (pos.x0 + pos.x1) / 2
        y = pos.y1 + 0.01

        method_name = title_ensgen_dict.get(key, None)
        title = method_name if method_name is not None else key
        fig.text(x, y, f"{title} {desc}", ha="center", va="bottom", fontsize=15)


    if fig_savedir is not None:
        desc = desc.replace(" ", "_").replace("(", "").replace(")", "").lower()
        fig.savefig(f'{fig_savedir}/map_{desc}.png', dpi=400)





# ==============================================================================================================================
# --- ANNIMATION OF EnsMEAN - CONTROL (+ abs. wind-speed of control simulation)
# ==============================================================================================================================
def annimate_case(
        case_dict:dict, 
        fig_savedir:Path, 
        assim_lidar:list|None=None, 
        valid_lidar:list|None=None, 
        zlev=200, 
        vmax_set=None,
        ms_per_frame=300
        ):

    # ===============================================================================
    # --- BASIC Settings
    # ------------------
    # Use the time index from one dataset (they all have the same number of steps)
    randexp = "rn" if "rn" in case_dict.keys() else "wn"
    times = case_dict["rn"]["ds_da"].time
    n_frames = times.size
    # extent for imshow (assumes monotonic 1D coords)
    x = case_dict["rn"]["ds_da"]["xf"].values
    y = case_dict["rn"]["ds_da"]["yf"].values
    da_ctrl = case_dict["rn"]["ds_ctrl"]["M"].sel(zf=zlev, method="nearest")

    # ===============================================================================
    def diff(da_da, da_ct, i):
        return (da_da.isel(time=i).sel(zf=zlev, method="nearest") - da_ct.isel(time=i).sel(zf=zlev, method="nearest"))

    def ctrl_field(da_ct, i):
        return da_ct.isel(time=i).sel(zf=zlev, method="nearest")


    # --- PLOTTING
    ## SetUp Map details
    utm31 = ccrs.epsg(32631)   # data CRS
    plate = ccrs.PlateCarree() # lon/lat display CRS


    max98 = get_robust_max(case_dict=case_dict, varname="M", zlev=zlev)

    if vmax_set is None:
        vmax    = max98
    else:
        vmax = vmax_set
    vmin    = -vmax
    cmap    = "RdBu_r" 
    extend  = "both"
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax+0.01)

    vmax_ct = da_ctrl.quantile(0.9)
    vmin_ct = 0
    cmap_ct = "viridis"
    extend_ct = "max"
    norm_ct = mpl.colors.Normalize(vmin=vmin_ct, vmax=vmax_ct+0.01)
    # Quiver-plot
    q_skip = 10


    ## =============== START PLOTTING ==========================
    ncols = 3
    nrows = 2
    fig,axes = plt.subplots(
        ncols=ncols, nrows=nrows, 
        sharey=True, sharex=True,
        figsize=(6*ncols, 4*nrows), 
        subplot_kw={"projection": plate}, dpi=300
        )
    axs = axes.flatten()

    panels = {}

    for idx, (key, expdict) in enumerate(case_dict.items()):
        
        if "obs" in key:
            continue
        # --- Define Pert-Data
        da_da = expdict["ds_da"]["M_avg"].reindex(time=times, method="nearest", tolerance="1min")
        da_ct = expdict["ds_ctrl"]["M"].reindex(time=times, method="nearest", tolerance="1min")
        da0 = diff(da_da, da_ct, 0)

        time = da0.time.values
        
        # --- Plot control
        if idx==0:
            lonlat_box = geo.setup_map(ax=axs[idx], crs=plate, draw_domain=True, x_grasp=x, y_grasp=y)
            dact = da=ctrl_field(da_ct, 0)
            im_ct = geo.plot_grasp_geo_coords(ax=axs[idx], da=dact, transform=utm31, cmap=cmap_ct, norm=norm_ct)
            add_cb(axs[idx], im_ct, size="2.2%", pad=0.02, extend=extend_ct)   
            axs[idx].set_title(f"Control Wind Speed [m/s]")
            panels["ctrl"] = im_ct
            
            # Quiver (control)
            U0_da = expdict["ds_ctrl"]["u"].isel(time=0).sel(zf=zlev, method="nearest")
            V0_da = expdict["ds_ctrl"]["v"].isel(time=0).sel(zf=zlev, method="nearest")

            # Ensure consistent (yf, xf) order to match your imshow/pcolormesh orientation
            U0_da = U0_da.transpose("yf", "xf")
            V0_da = V0_da.transpose("yf", "xf")

            # Build 2D grid from 1D coords (common case)
            xf = U0_da["xf"].values
            yf = U0_da["yf"].values
            X, Y = np.meshgrid(xf, yf)

            q_ctrl = axs[idx].quiver(
                X[::q_skip, ::q_skip], Y[::q_skip, ::q_skip],
                U0_da.values[::q_skip, ::q_skip], V0_da.values[::q_skip, ::q_skip],
                transform=utm31, scale=400, width=0.003, zorder=10, alpha=.75)
                    
        # --- Plot Pert
        lonlat_box = geo.setup_map(ax=axs[idx+1], crs=plate, draw_domain=True, x_grasp=x, y_grasp=y)
        im = geo.plot_grasp_geo_coords(ax=axs[idx+1], da=da0, transform=utm31, cmap=cmap, norm=norm)
        add_cb(axs[idx+1], im, size="2.2%", pad=0.02, extend=extend)   
        axs[idx+1].set_title(f"{title_ensgen_dict[key]}")
        panels[key] = im

        # --- Add LiDAR-scatters
        if assim_lidar is not None:
            coord_dict={}
            for key,values in lidar_coord_dict().items():
                if key in assim_lidar:
                    coord_dict[key] = values
            geo.plot_obs_network(ax=axs[idx+1], coord_dict=coord_dict, color="tab:red", marker="s", size=6, zorder=6)
        if valid_lidar is not None:
            coord_dict={}
            for key,values in lidar_coord_dict().items():
                if key in valid_lidar:
                    coord_dict[key] = values
            geo.plot_obs_network(ax=axs[idx+1], coord_dict=coord_dict, color="tab:green", marker="o", size=5, zorder=6)



    # initial suptitle
    def fmt_time(i):
        # trim numpy datetime to readable string (adjust as you like)
        return str(times.isel(time=i).values)[:19]

    fig.suptitle(f"Time: {fmt_time(0)}  |  z={zlev}  |  Wind-Speed (Field or EnsMean - Ctrl)")


    # --- updater for annimaton
    def update(i):
        updated_panels = []

        for idx, (key, expdict) in enumerate(case_dict.items()):

            # --- Update Control
            if idx==0:
                da_ct = expdict["ds_ctrl"]["M"].reindex(time=times, method="nearest", tolerance="1min")
                dact = ctrl_field(da_ct, i)
                dact = dact.transpose("yf", "xf")
                # Update panel
                im_ct = panels["ctrl"]
                im_ct.set_data(dact.values)
                updated_panels.append(im_ct)

                # Quiver
                U_da = expdict["ds_ctrl"]["u"].isel(time=i).sel(zf=zlev, method="nearest").transpose("yf", "xf")
                V_da = expdict["ds_ctrl"]["v"].isel(time=i).sel(zf=zlev, method="nearest").transpose("yf", "xf")

                q_ctrl.set_UVC(
                    U_da.values[::q_skip, ::q_skip],
                    V_da.values[::q_skip, ::q_skip]
                )


            # --- Define Pert-Data
            da_da = expdict["ds_da"]["M_avg"].reindex(time=times, method="nearest", tolerance="1min")
            da_ct = expdict["ds_ctrl"]["M"].reindex(time=times, method="nearest", tolerance="1min")
            da = diff(da_da, da_ct, i)
            da = da.transpose("yf", "xf")
            # Update panel
            im = panels[key]
            im.set_data(da.values)
            updated_panels.append(im)
        
    
        fig.suptitle(f"Time: {fmt_time(i)}  |  z={zlev}  |  Wind-Speed (Field or EnsMean - Ctrl)")
        return updated_panels

    ani = FuncAnimation(fig, update, frames=n_frames, interval=ms_per_frame, blit=False)
    ani.save(f"{fig_savedir}/case_annimation_z{zlev}.mp4", writer=FFMpegWriter(fps=1000//ms_per_frame, bitrate=3600))




# ==============================================================================================================================
# --- PLOT SYNOPTIC OVERVIEW BASED ON ERA5EnsMean
# ==============================================================================================================================

def plot_synop(date:datetime, fig_savedir:str|Path):

    def round_to_previous_6h(dt: datetime) -> datetime:
        midnight = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        seconds = (dt - midnight).total_seconds()
        step = 6 * 3600  # 6 hours in seconds

        floored = int(seconds // step) * step
        return midnight + timedelta(seconds=floored)

    t_rounded = round_to_previous_6h(date)

    path_date = t_rounded.strftime("%Y/%m")
    file_date = t_rounded.strftime("%Y%m%d_%H")

    era_path = f"/home/maxf/projects/REFORM/data/era5/era5_ensemble/netcdf/{path_date}"
    ds_era = xr.open_dataset(f"{era_path}/P{file_date}.nc")

    g0 = 9.80665
    Rd = 287.05

    ps = np.exp(ds_era["lnsp"]) 
    z_sfc = ds_era["z"] / g0   


    T0 = ds_era["t"].isel(hybrid=-1)
    q0 = ds_era["q"].isel(hybrid=-1)

    Tv0 = T0 * (1.0 + 0.61 * q0) 

    mslp_approx = ps * np.exp((g0 * z_sfc) / (Rd * Tv0))
    mslp_approx = mslp_approx.rename("msl_approx")
    mslp_approx.attrs.update(units="Pa", long_name="Mean sea level pressure (approx)")


    # Mean over ensemble members, convert Pa -> hPa
    slp = (mslp_approx.mean(dim="number") / 100.0)
    M = np.hypot(ds_era["u"].sel(hybrid=134).mean(dim="number"), ds_era["v"].sel(hybrid=134).mean(dim="number"))

    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(7, 6))
    ax = plt.axes(projection=proj)

    # Set map extent to your data bounds
    ax.set_extent(
        [float(slp.longitude.min()), 10.5,
        44.5, float(slp.latitude.max())],
        crs=proj
    )

    # Coastlines + borders
    ax.coastlines(resolution="50m", linewidth=1.0)
    ax.add_feature(cfeature.BORDERS, linewidth=0.6, alpha=0.8)

    # Gridlines
    gl = ax.gridlines(draw_labels=True, linewidth=0.4, alpha=0.4, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False

    # nice meteorological styling: thin 2 hPa, thick 10 hPa
    lev2  = np.arange(960, 1041, 2)
    lev10 = np.arange(960, 1041, 10)
    lev2 = lev2[lev2 % 10 != 0] 

    # --- Wind Speed field (with colorbar)
    im = M.plot(
        ax=ax,
        vmax=M.quantile(0.95),
        transform=proj,
        cmap="viridis",
        add_colorbar=False
    )
    # Add a slim colorbar matched to the axes height
    cbar = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.035, extend="max", pad=0.02, shrink=0.92, aspect=35)
    cbar.set_label("Wind speed (m/s)")

    # --- Contour Plot (SLP)
    cs2 = ax.contour(slp.longitude, slp.latitude, slp,
                    levels=lev2, linewidths=0.6, colors="k", transform=proj)
    cs10 = ax.contour(slp.longitude, slp.latitude, slp,
                    levels=lev10, linewidths=1.3, colors="k", transform=proj)

    ax.clabel(cs2, fmt="%d", fontsize=7, inline=True, inline_spacing=2)
    ax.clabel(cs10, fmt="%d", fontsize=10, inline=True, inline_spacing=5)


    title = t_rounded.strftime("%Y%m%d %H:%M") + "  |  " + r"SLP + Wind-Speed at z$\approx$200m"
    ax.set_title(title)
    
    fig.tight_layout()

    if fig_savedir is not None:
        fig.savefig(f"{fig_savedir}/synoptic_overview.png", dpi=300)

