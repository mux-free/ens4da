#%%
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib as mpl
import cartopy.crs as ccrs

from pathlib import Path

# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

# -- Own modules
# from ensemble4da.ensemble_generation.ensgen_methods.helpers.era5_downscale.prepare_era5ens import main
import ensemble4da.plot_fct.grasp_on_geomap as geo



#%%
# # "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/test/test_nwpin/runs/20250608_05_long/2025/06/08/0"
# exptest_dir = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/test/test_nwpin/runs/20250608_05_long"

# graspInNWP_file = f"{exptest_dir}/2025/06/08/05/graspInNWP.000.nc"
# folder_ERAGRASP = f"{exptest_dir}/processed_to_grasp/"
# if not os.path.exists(folder_ERAGRASP):
#     os.makedirs(folder_ERAGRASP)
# t0_spinup       = "2025/06/08 05:00"
# dt_spinup       = "10800s"
# era5ens_dir     = "/home/maxf/projects/REFORM/data/era5/era5_ensemble/netcdf"


# # Call main function
# main(
#     graspInNWP_file=graspInNWP_file,
#     folder_ERAGRASP=folder_ERAGRASP,
#     t0_spinup=t0_spinup,
#     dt_spinup=dt_spinup,
#     era5ens_dir=era5ens_dir
#     )

# # --- Load all ensemble members and store them in a list
# nc_files  = sorted(glob.glob(f"{folder_ERAGRASP}/graspInNWP_m*.nc"))
# grasp_ens = [xr.open_dataset(f) for f in nc_files]

# def save_grasp_ensemble(grasp_ensembles, savepath, nr_members=3):
#     """ Save grasp ensemble in each of the newly created directories """

#     # --- 1) Loop over each member of the grasp_ensemble
#     for i in range(min(nr_members,len(grasp_ensembles))):
#         # Define ensemble tag
#         m_id = f"_m{str(i+1).zfill(2)}"
#         # Define & Check savepath
#         save_path = f"{savepath}{m_id}"
#         if not os.path.isdir(save_path):
#             raise ValueError(f"Savepath for graspInNWP ensemble member does NOT exist:  {save_path}\n")
        
#         ds_member = grasp_ensembles[i]
#         # Save member
#         ds_member.to_netcdf(
#             f"{save_path}/graspInNWP.000.nc",
#             engine="netcdf4",
#             format="NETCDF4_CLASSIC",   # match graspInNWP.000.nc format
#         )

# save_grasp_ensemble(grasp_ens, savepath=f"{exptest_dir}/2025/06/08/05", nr_members=3)




#%%
##     TEST REAL ENSEMBLE     ##
## -----------------------------

from mpl_toolkits.axes_grid1 import make_axes_locatable
def add_cb(ax, mappable, label=None, size="2.0%", pad=0.02, ticksize=8, extend="both"):
    divider = make_axes_locatable(ax)
    # critical bit: use a normal Axes for the colorbar
    cax = divider.append_axes("right", size=size, pad=pad, axes_class=plt.Axes)
    cb = plt.colorbar(mappable, cax=cax, extend=extend, orientation="vertical")
    if label:
        cb.set_label(label)
    cb.ax.tick_params(labelsize=ticksize)
    return cb

def plot_on_map(da, ax, cmap, vmin=None, vmax=None):
    vmin0, vmax0 = -max(abs(da.min()), abs(da.max())), +max(abs(da.min()), abs(da.max()))
    if vmin is None:
        vmin=vmin0
    if vmax is None:
        vmax=vmax0
    norm0 = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    lonlat_box = geo.setup_map(ax=ax, crs=plate, draw_domain=True, x_grasp=da["xf"].values, y_grasp=da["yf"].values)
    
    im = geo.plot_grasp_geo_coords(ax=ax, da=da, transform=utm31, cmap=cmap, norm=norm0)
    add_cb(ax, im, size="2.2%", pad=0.02, extend="both")  


BASEDIR = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/era_2025060811_ne10_Nx256dx2000_spinup/spinup_da_run/"
sdens = xr.open_dataset(f"{BASEDIR}/graspOutSimdata.ensemble.nc")
sdctr = xr.open_dataset(f"{BASEDIR}/graspOutSimdata.control.nc")


t = sdens["time"].values[-1]
da_m_ens = sdens["M_avg"].sel(zf=200, method="nearest").sel(time=t)
da_m_crl = sdctr["M"].sel(zf=200, method="nearest").sel(time=t)
da_std   = sdens["M_std"].sel(zf=200, method="nearest").sel(time=t)
                         
utm31 = ccrs.epsg(32631)   # data CRS
plate = ccrs.PlateCarree() 


fig, axes = plt.subplots(ncols=3, sharey=True, figsize=(15,5), subplot_kw={'projection': ccrs.PlateCarree()})


plot_on_map(da_m_ens, ax=axes[0], cmap="viridis",         vmin=0,    vmax=13.8)
plot_on_map((da_m_ens-da_m_crl), ax=axes[1], cmap="RdBu", vmin=-2.2, vmax=2.2)
plot_on_map(da_std, ax=axes[2], cmap="viridis",           vmin=0,    vmax=2.2)


axes[0].set_title("ERA-Ens Mean Wind Speed")
axes[1].set_title("ERA-Ens Mean Perturbation Wind Speed")
axes[2].set_title("ERA-Ens Mean STD Wind Speed")



#%%
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
import matplotlib as mpl
mpl.rcParams['animation.ffmpeg_path'] = "/home/maxf/bin/ffmpeg"

# --- settings ---
zslice = slice(60, 250)
vmin, vmax = -1.6, 1.6     # fixed color scale for stable visuals
interval_ms = 200      # ~5 fps (200 ms per frame)

da_diff = da_thl.sel(zf=zslice).mean(dim="zf")
var="Thl"



# Use the time index from one dataset (they all have the same number of steps)
times = da_M.time
n_frames = times.size



da0 = da_diff.isel(time=0)

# If your dims aren’t ('yf','xf'), adjust the transpose below:
if da0.dims != ("yf", "xf"):
    print(da0.dims)
    # try to reorder heuristically
    ydim = next(d for d in da0.dims if d.lower().startswith("y"))
    xdim = next(d for d in da0.dims if d.lower().startswith("x"))
    da0 = da0.transpose(ydim, xdim)

# extent for imshow (assumes monotonic 1D coords)
x = da0["xf"].values
y = da0["yf"].values
extent = [x.min(), x.max(), y.min(), y.max()]

# --- figure ---
fig, ax = plt.subplots(ncols=1, figsize=(5, 4), sharey=True)
im_diff = ax.imshow(da0.values, vmin=vmin, vmax=vmax, cmap="RdBu_r", origin="lower",
                     extent=extent, animated=True)
ax.set_xlabel("x")
ax.set_ylabel("y")
fig.colorbar(im_diff, ax=ax, fraction=0.046, pad=0.04, extend="both", label="")
def fmt_time(i):
    return str(times.isel(time=i).values)[:19]
fig.suptitle(f"Avg Δ{var} in z∈[{zslice.start},{zslice.stop}] m — {fmt_time(0)}")

# --- updater ---
def update(i):
    da = da_diff.isel(time=i)
    # ensure same ordering as first frame
    if da.dims != ("yf", "xf"):
        xdim = next(d for d in da.dims if d.lower().startswith("x"))
        ydim = next(d for d in da.dims if d.lower().startswith("y"))
        da = da.transpose(ydim, xdim)
    im_diff.set_data(da.values)
    fig.suptitle(f"Avg Δ{var} in z∈[{zslice.start},{zslice.stop}] m — {fmt_time(i)}")
    return im_diff


ani = FuncAnimation(fig, update, frames=n_frames, interval=interval_ms, blit=False)

# --- save (pick one) ---
savedir = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/era5ensemble_tests"
ani.save(f"{savedir}/era5ens_spinup_{var}diff_avg{zslice.start}_{zslice.stop}.mp4", writer=FFMpegWriter(fps=1000//interval_ms, bitrate=3600))






# %%







#%%

def plot_map(da, ax=None, cmap = 'Reds', title=None,vmin=None,vmax=None, colorbar=True):
    if ax is None:
        _, ax = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    if 'time' in da.dims:
        da = da.isel(time=0)

    if vmin is not None and vmax is not None:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        levels = np.linspace(vmin, vmax, 21)
    else:
        norm = None
        levels = 21
    # c = ax.pcolormesh(da.lon, da.lat, da, cmap=cmap, vmin=vmin, vmax=vmax)
    c = ax.contourf(da.lon, da.lat, da, cmap=cmap, norm=norm, levels=levels, vmin=vmin, vmax=vmax, extend='both' )
    ax.set_title(title)
    ax.add_feature(cfeature.COASTLINE, linestyle='-', linewidth=1, color='k')
    ax.set_xticks(np.linspace(da.lon.min().round(1).values, da.lon.max().round(1).values, 5), crs=ccrs.PlateCarree())
    ax.set_yticks(np.linspace(da.lat.min().round(1).values, da.lat.max().round(1).values, 5), crs=ccrs.PlateCarree())
    ax.set_extent([da.lon.min()-0.5, da.lon.max()+0.5, da.lat.min()-0.5, da.lat.max()+0.5])
    if colorbar == True:
        cbar = ax.figure.colorbar(c, ax=ax, fraction=0.03, pad=0.05)
        # cbar = fig.colorbar(c, ax=ax, fraction=0.03, pad=0.05)
    return ax

#%%

graspt0_avg300=graspt0_avg300.assign_coords({"lon": graspt0_avg300["lon"]})
graspt0_avg300=graspt0_avg300.assign_coords({"lat": graspt0_avg300["lat"]})

#%%

# CRSs
plate = ccrs.PlateCarree() # lon/lat display CRS
var ="M"

fig, ax = plt.subplots(ncols=3, figsize=(12, 4), subplot_kw={"projection": plate}, dpi=180)
plot_map(graspt0_avg300[var]    , ax[0], 'viridis', f'{var} NwpIn (22:00)', colorbar=False, vmin=4, vmax=12)
plot_map(era5et0_avg300_avg[var], ax[1], 'viridis', f'{var} Ens Avg'      , colorbar=True,  vmin=4, vmax=12)
plot_map(era5et0_avg300_std[var], ax[2], 'viridis', f'{var} Ens Std.'     , colorbar=True,  vmin=0, vmax=1)
fig.tight_layout()
# %%
