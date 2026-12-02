# %%
import xarray as xr
import numpy as np
import pandas as pd

# Plotting
import pyproj
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import Normalize
from matplotlib import colormaps

import matplotlib.lines as mlines
from matplotlib.lines import Line2D
import matplotlib.patheffects as patheffects

import matplotlib.cm as cm

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from cartopy.mpl.geoaxes import GeoAxes


# Misc
from datetime import datetime, timedelta

# Own modules
import sys
sys.path.append('/home/maxf/projects/REFORM/src/')
from utils.utils_OBScoords import get_observation_coords as lidar_coord_dict
import LLJ.LLJ_filters as llj
import grasp.data_handling.prepare_obsdata_for_aspire as profa 
from obs_loader import ObsLoader

sys.path.append("/home/maxf/projects/REFORM/src/ensemble4da/data")
from ens_loader import EnsembleLoader
from obs_operator import ObservationOperator

import clean_lidar_data as clean 



#%%

## ---- LOAD PresureLevel ERA5 
ddir = "/home/maxf/projects/REFORM/data/era5/case_studies"
ds_era_pl = xr.open_dataset(f"{ddir}/20250608_era5_pl.nc")
ds_era_srfc = xr.open_dataset(f"{ddir}/20250608_era5_srfc.nc")

ds_era_pl = ds_era_pl.rename({"valid_time":"time", "pressure_level":"level"})
ds_era_srfc = ds_era_srfc.rename({"valid_time":"time", "u10":"u", "v10":"v"})

ds_era_pl["M"] = np.hypot(ds_era_pl["u"], ds_era_pl["v"])
ds_era_srfc["M"] = np.hypot(ds_era_srfc["u"], ds_era_srfc["v"])
#%%


# lat_min,lat_max = ds_era_pl["latitude"].min().values, ds_era_pl["latitude"].max().values
# lon_min,lon_max = ds_era_pl["longitude"].min().values, ds_era_pl["longitude"].max().values

# # ds_era_srfc.isel(time=2).sel(longitude=slice(lon_min,lon_max), latitude=slice(lat_max,lat_min)).plot.quiver(x="longitude", y="latitude", u="u10", v="v10")
# ds_era_srfc.isel(time=2).plot.quiver(x="longitude", y="latitude", u="u10", v="v10")
# plt.show()
# ds_era_pl.isel(time=5, level=2).plot.quiver(x="longitude", y="latitude", u="u", v="v")
# plt.show()
# ds_era_srfc.isel(time=2)["msl"].plot()
#%%
## ===========================================================================================================================
## =========================================================
## --- 4) LOAD Observation for entrie Period & CLEAN                FROM seq_letkf.py
## =========================================================
# interesting_dates = ['2025-05-09', '2025-05-01', '2025-04-11', '2025-04-28',]

# --- 4.1) Load RAW Observation Data
DATE = "2025-06-08"
TSTART = 11
DT = 1
tstamp = datetime.strptime(DATE, "%Y-%m-%d") + timedelta(hours=TSTART)
t0 = tstamp 
t1 = t0 + timedelta(hours=DT)

# --- 4.2) Load Control data and unstagger
EXPNAME = "bgm_2025060811_ncyc5_dtcyc7200_Loc2_20_ne10_FIXu0_5Thl0_3qt0_75_Nx256dx2000"
basedir = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments"
ds_ctrl = xr.open_dataset(f"{basedir}/{EXPNAME}/da_run/graspOutSimdata.control.nc")

# --- 4.1) Load RAW Observation Data
obs_loader = ObsLoader(timestamp=tstamp, doppler_lidar_available=False)
lidar_dict_raw = obs_loader(load_cabauw_tower=True)

# --- 4.3) Interpolate ds_ctrl to measurements
cbw_dict=dict(CBW=lidar_dict_raw["CBW"])
obsop = ObservationOperator(lidar_dict=lidar_dict_raw, 
                            zf_range=ds_ctrl.sel(zf=slice(None,3000))["zf"].values, 
                            pred_vars=["u","v"])
ds_ctrl_oo = obsop(ds_ctrl)

# --- 4.4) Clean Wind direction based on model output
lidar_dict = dict()
for idx, (key,ds) in enumerate(lidar_dict_raw.items()):
    if key=="CBW":
        lidar_dict[key] = ds
    else:
        ds_corr = clean.correct_180_flip(
            ds_obs=ds, 
            ds_grasp=ds_ctrl_oo.sel(station=key), 
            time_tol="3min")

        # Assign to observation dictionary
        lidar_dict[key] = ds_corr


print(f"Assimialtion at iter:   ||   Time: {t0}")
print(f"\tPrepare Observations")
t_tol=timedelta(seconds=60)
obs_dict = dict()
for key, ds in lidar_dict.items():
    if key == "CBW" or key == "CBW_doli":
        continue
    ds = ds.sel(time=slice(t0-t_tol, t0+t_tol)).mean(dim="time")
    ds = ds.expand_dims(time=[tstamp])
    obs_dict[key] = ds



















#%%
# --- Polished map for DA experiment (Cartopy + Matplotlib) --------------------



def set_map_extend(ax, lonlat_extent, crs):
    """ Set extend of map"""
    ax.set_extent(lonlat_extent, crs=crs)


def draw_coastlines(ax):
    ax.coastlines(resolution="10m", color="black", linewidth=0.8)

# --------------------------- helpers -----------------------------------------
def scale_bar(ax, length_km=100, location=(0.83, 0.08), linewidth=2.5):
    """
    Draw a scale bar in kilometers inside the map.
    location: (x,y) in axes fraction coordinates.
    """
    # Axis extent in lon/lat
    llx0, llx1, lly0, lly1 = ax.get_extent(crs=ccrs.PlateCarree())
    # Local TM center at the bar's latitude for metric distances
    sblon = (llx0 + llx1) / 2
    sblat = lly0 + (lly1 - lly0) * location[1]
    tmc = ccrs.TransverseMercator(sblon, sblat)

    # Map extent in metric system
    x0, x1, y0, y1 = ax.get_extent(crs=tmc)
    sbx = x0 + (x1 - x0) * location[0]
    sby = y0 + (y1 - y0) * location[1]

    half_len_m = (length_km * 1000) / 2
    xs = [sbx - half_len_m, sbx + half_len_m]

    # Underlay for contrast + bar
    ax.plot(xs, [sby, sby], transform=tmc, color="white",
            linewidth=linewidth + 2.5, solid_capstyle="butt", zorder=10)
    ax.plot(xs, [sby, sby], transform=tmc, color="black",
            linewidth=linewidth, solid_capstyle="butt", zorder=11)
    ax.text(sbx, sby + 3000, f"{int(length_km)} km", transform=tmc,  # ~3 km text lift
            ha="center", va="bottom", fontsize=10,
            path_effects=[patheffects.withStroke(linewidth=3, foreground="white")],
            zorder=12)

def classify_station(name):
    """Cabauw is validation; everything else = assimilated."""
    validation_stations = ["BSA", "HKWA", "HKZA", "HKZB", "L2FA1"]
    return "validation" if name in validation_stations else "assimilated"



def draw_model_domain(ax, model, crs, pad_frac=0.20, linewidth=4, color="tab:blue", label=None):
    """ Draw the edges of GRASP Model"""
    # domain corners in data CRS (meters)
    x = model["xf"].values
    y = model["yf"].values
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    extent_xy = [xmin, xmax, ymin, ymax]

    # transform domain corners to lon/lat for view extent and outline
    transformer = pyproj.Transformer.from_crs(32631, 4326, always_xy=True)
    corners_xy = np.array([[xmin,ymin],[xmin,ymax],[xmax,ymax],[xmax,ymin],[xmin,ymin]])
    lon_ring, lat_ring = transformer.transform(corners_xy[:,0], corners_xy[:,1])
    lon_min, lon_max = lon_ring.min(), lon_ring.max()
    lat_min, lat_max = lat_ring.min(), lat_ring.max()

    def padded_extent(ext, pad_frac):
        lon0, lon1, lat0, lat1 = ext
        dlon = (lon1 - lon0) * pad_frac
        dlat = (lat1 - lat0) * pad_frac
        return [lon0 - dlon, lon1 + dlon, lat0 - dlat, lat1 + dlat]

    lonlat_extent = [lon_min, lon_max, lat_min, lat_max]
    view_extent   = padded_extent(lonlat_extent, pad_frac=pad_frac)  # 20% padding around your domain

    # Plot outline
    ax.set_extent(view_extent, crs=crs)   
    ax.plot(lon_ring, lat_ring, transform=crs, color=color, lw=linewidth, zorder=5, label=label) 

    return extent_xy
# -----------------------------------------------------------------------------



# --------------------------- main plotter -------------------------------------

# ---- 1)
def setup_map(ax, extent=(2.5, 5.7, 51.0, 53.5),
              land_alpha=.5, sea_alpha=.5,
              loc_scale_bar=(0.75, 0.03)):
    # --- Background styling
    ax.set_extent(extent, crs=proj)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#97d0ef", zorder=0, alpha=sea_alpha)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#eac090",
                   edgecolor="0.55", zorder=1, alpha=land_alpha)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="#9fc6dd",
                   edgecolor="#7aaecb", linewidth=0.4, zorder=2, alpha=land_alpha)
    ax.add_feature(cfeature.RIVERS.with_scale("50m"), edgecolor="#439bca",
                   linewidth=0.75, zorder=2, alpha=land_alpha)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.8,
                   edgecolor="0.35", zorder=3)
    # ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.8,
    #                linestyle=":", edgecolor="k", zorder=3)

    # --- Scale bar and locator inset
    scale_bar(ax, length_km=100, location=loc_scale_bar)

    # --- Gridlines
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color="0.6",
                      alpha=0.6, linestyle=":")
    gl.top_labels = False
    gl.right_labels = False
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {"size": 9}
    gl.ylabel_style = {"size": 9}


# ---- 2)
def plot_wind_quiver(ax, ds_era, time_index, level_index=None, loc_legend=(0.8,1.1), add_title=True):
    
    # --- Wind field (quiver)
    if "level" in ds_era.coords:
        ds_now = ds_era.isel(time=time_index, level=level_index)
    else:
        ds_now = ds_era.isel(time=time_index)
    
    quiv = ds_now.plot.quiver(
        x="longitude", y="latitude", u="u", v="v",
        ax=ax, transform=proj, color="k", linewidth=2, width=0.002,
        pivot="middle", alpha=0.5, zorder=5, scale=350  # adjust scale if needed
    )
    ax.set_title("")
    # Reference arrow for magnitude
    ax.quiverkey(quiv, X=loc_legend[0], Y=loc_legend[1], U=10, label="10 m s$^{-1}$",
                 labelpos="E", coordinates="axes")

    # --- Titles
    if add_title:
        if "level" in ds_era.coords:
            wind_level = f"{int(ds_era['level'].values[level_index])}hPa"
        else:
            wind_level = "10m"
        ax.set_title(
            "Observation Network for Data Assimilation\n"
            f"Arrows: ERA5 wind @ {wind_level}",
            fontsize=11, loc="left", pad=10
        )

        try:
            ts = np.datetime_as_string(ds_era["time"].values[time_index], unit="m")
        except Exception:
            ts = f""

        ax.text(0.99, 1.01, f"{ts}                                   ",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9.5, color="0.3")

# ---- 3)
def plot_da_network(ax, coord_dict):
    """
    coord_dict: {name: {'lon': float, 'lat': float}, ...}
    ds_era_pl: xarray Dataset with u,v on coordinates 'longitude','latitude'
    """
    # --- Stations
    pe = [patheffects.withStroke(linewidth=3, foreground="white")]
    for name, c in coord_dict.items():
        role = classify_station(name)
        if role == "validation":
            ax.plot(c["lon"], c["lat"], marker="s", ms=6, mfc="#2f79d0",
                    mec="black", mew=0.6, zorder=6)
        else:
            ax.plot(c["lon"], c["lat"], marker="o", ms=6.5, mfc="#d11d2e",
                    mec="black", mew=0.6, zorder=6)
        
        if name == "BSA":
            lon_offset = 0.08
            lat_offset = -0.02
        elif name == "BSB":
            lon_offset = -0.22
            lat_offset = 0.05
        elif name == "HKZA":
            lon_offset = 0.1
            lat_offset = -0.0
        elif name == "HKZB":
            lon_offset = 0.1
            lat_offset = -0.12
        elif name == "HKWA":
            lon_offset = -0.6
            lat_offset = -0.0
        elif name == "HKWB":
            lon_offset = -0.6
            lat_offset = -0.1
        elif name == "EPL":
            lon_offset = 0.08
            lat_offset = 0.02
        else:
            lon_offset = 0.08
            lat_offset = -0.08

        ax.text(c["lon"]+lon_offset, c["lat"]+lat_offset, name, fontsize=11,
                ha="left", va="bottom", zorder=7, path_effects=pe)
        
    # --- Legend
    handles = [
        Line2D([], [], marker="o", ls="", mfc="#d11d2e", mec="black", mew=0.6, ms=10,
               label="Assimilation Data"),
        Line2D([], [], marker="s", ls="", mfc="#2f79d0", mec="black", mew=0.6, ms=10,
               label="Validation Data"),
    ]
    leg = ax.legend(handles=handles, loc="lower left", frameon=True,
                    fontsize=9, framealpha=0.9)
    for txt in leg.get_texts():
        txt.set_path_effects([patheffects.withStroke(linewidth=3, foreground="white")])


    # plt.tight_layout()
    return fig, ax


from matplotlib.collections import LineCollection
def plot_model_grid(
    ax,
    ds=None,
    x=None, y=None,                   # 1D or 2D arrays; ignored if ds is given
    x_name=None, y_name=None,         # coord names if ds is given (auto-detected if None)
    n=25,                             # draw every n-th grid line
    transform=None,                   # CRS of x/y (e.g., ccrs.PlateCarree() or ccrs.epsg(...))
    color="k", linewidth=0.8, alpha=0.45, zorder=7,
    use_edges=True                    # for 1D coords: draw cell-edge lines instead of centers
):
    """
    Draws grid lines for a structured model grid. For 1D rectilinear coords, draws straight
    vertical/horizontal lines. For 2D curvilinear lon/lat, follows row/column polylines.

    Returns: the two LineCollection artists (columns, rows).
    """
    # --- fetch coordinates
    if ds is not None and (x is None or y is None):
        # try common names or provided names
        cand = [(x_name, y_name),
                ("x", "y"), ("xh", "yh"), ("xm", "ym"),
                ("longitude", "latitude"), ("lon", "lat")]
        for xn, yn in cand:
            if xn is None or yn is None: 
                continue
            if xn in ds.coords and yn in ds.coords:
                x = ds[xn].values
                y = ds[yn].values
                break
        if x is None or y is None:
            # auto-detect by looking for 1D/2D lon/lat or x/y
            for xn, yn in [("longitude","latitude"), ("lon","lat"), ("x","y"), ("xh","yh"), ("xm","ym")]:
                if xn in ds.coords and yn in ds.coords:
                    x = ds[xn].values; y = ds[yn].values; break
            if x is None or y is None:
                raise ValueError("Could not infer x/y coordinates. Provide x,y or x_name/y_name.")
    if x is None or y is None:
        raise ValueError("Provide either ds with coord names or x and y arrays.")

    x = np.asarray(x)
    y = np.asarray(y)

    segments_cols = []
    segments_rows = []

    if x.ndim == 1 and y.ndim == 1:
        # --- rectilinear grid
        X = x
        Y = y
        if use_edges:
            # build cell-edge arrays
            Xc = (X[:-1] + X[1:]) * 0.5
            Xe = np.empty(X.size + 1); Xe[1:-1] = Xc; Xe[0] = X[0] - (Xc[0] - X[0]); Xe[-1] = X[-1] + (X[-1] - Xc[-1])
            Yc = (Y[:-1] + Y[1:]) * 0.5
            Ye = np.empty(Y.size + 1); Ye[1:-1] = Yc; Ye[0] = Y[0] - (Yc[0] - Y[0]); Ye[-1] = Y[-1] + (Y[-1] - Yc[-1])
        else:
            Xe, Ye = X, Y

        # vertical lines at every n-th x-edge
        for i in range(0, Xe.size, n):
            segments_cols.append(np.column_stack([np.full_like(Ye, Xe[i]), Ye]))
        # horizontal lines at every n-th y-edge
        for j in range(0, Ye.size, n):
            segments_rows.append(np.column_stack([Xe, np.full_like(Xe, Ye[j])]))

    else:
        # --- curvilinear grid (2D lon/lat), assume shape (ny, nx)
        if x.shape != y.shape:
            raise ValueError("Curvilinear x and y must have the same 2D shape.")
        ny, nx = x.shape

        # columns (constant i): vary j
        for i in range(0, nx, n):
            segments_cols.append(np.column_stack([x[:, i], y[:, i]]))
        # rows (constant j): vary i
        for j in range(0, ny, n):
            segments_rows.append(np.column_stack([x[j, :], y[j, :]]))

    # --- make collections
    lc_cols = LineCollection(segments_cols, colors=color, linewidths=linewidth, alpha=alpha,
                             transform=transform, zorder=zorder)
    lc_rows = LineCollection(segments_rows, colors=color, linewidths=linewidth, alpha=alpha,
                             transform=transform, zorder=zorder)
    ax.add_collection(lc_cols)
    ax.add_collection(lc_rows)
    return lc_cols, lc_rows

#%%
# --------------------------- usage -------------------------------------------
extent = (2.5, 5.7, 51.0, 53.5)
coord_dict = lidar_coord_dict()

proj = ccrs.PlateCarree()
fig, ax = plt.subplots(figsize=(10, 8), dpi=140,
                        subplot_kw={"projection": proj})


setup_map(ax, extent=extent, land_alpha=0.5, sea_alpha=0.5, loc_scale_bar=(1.3, -0.4))
# plot_wind_quiver(ax, ds_era_srfc, time_index=2, level_index=None, add_title=True, loc_legend=(0.9,1.06))
# plot_da_network(ax, coord_dict)
da_subdomain = ds_ctrl.isel(xf=slice(64,192),yf=slice(76,204))
draw_model_domain(ax, model=da_subdomain, crs=proj, pad_frac=0.05, linewidth=1.5, color="tab:red", label="Assimilation Domain")
draw_model_domain(ax, model=ds_ctrl, crs=proj, pad_frac=0.05, linewidth=3, color="k", label="Simulation Domain")
ax.legend(loc="lower left")


# %%
utm31 = ccrs.epsg(32631)
fig, ax = plt.subplots(subplot_kw={"projection": utm31})
proj = ccrs.PlateCarree()
fig, ax = plt.subplots(figsize=(10, 8), dpi=140, subplot_kw={"projection": proj})
setup_map(ax, extent=extent, land_alpha=0.5, sea_alpha=0.5, loc_scale_bar=(1.3, -0.4))
# Draw your network & domain as before

plot_da_network(ax, coord_dict)
draw_model_domain(ax, model=ds_ctrl, crs=proj, pad_frac=0.05, linewidth=7, color="k")

# # Overlay model grid every 25th line (lon/lat grid)
plot_model_grid(ax, x=ds_ctrl["xf"].values, y=ds_ctrl["yf"].values, n=20, transform=utm31)
# %%






























#%%

######## CHECK FOR DUPLICATES
idx = lidar_dict["BSA"].get_index("time")  # pandas.DatetimeIndex
print("is_unique:", idx.is_unique)
if not idx.is_unique:
    print("duplicates:", idx[idx.duplicated()].unique())

dsds = lidar_dict["BSA"].sortby("time")
idx = dsds.get_index("time")
dsds = dsds.isel(time=~idx.duplicated(keep="first"))


#%%
# ########### PLOT:    RAW - CLEANED (Direction)
# VAR = "D"
# fig,ax = plt.subplots(figsize=(15,8), nrows=2,ncols=3, sharey=True, sharex=True)
# axs = ax.ravel()
# for i, ((key1,ds1), (key2,ds2)) in enumerate(zip(lidar_dict_raw.items(), lidar_dict.items())):
#     # assert that keys are the same of both ds
#     assert key1==key2, f"Key1 ({key1} =!= key2({key2}))"
#     if key1=="CBW" or key1=="CBW_doli":
#         continue
#     # Extract data-array
#     da1 = ds1.sel(time=slice(t0,t1))[VAR]
#     da2 = ds2.sel(time=slice(t0,t1))[VAR]
#     # Take difference and plot
#     (da2-da1).plot(x='time', ax=axs[i])
#     axs[i].set_title(key1, fontsize=12)
# ## Plot speed and direction
# fig,ax = plt.subplots(ncols=2, figsize=(14,5))
# zlev = [100,250]
# for key, ds in lidar_dict.items():
#     if key=="CBW_doli":
#         continue
#     # dat = ds["M"].sel(zf=zlev, method="nearest").sel(time=slice(t0,t1))
#     dat = ds["M"].sel(zf=slice(zlev[0],zlev[1])).sel(time=slice(t0,t1)).mean(dim="zf")
#     dat.plot(label=key, marker='o', markersize=2, ax=ax[0], linewidth=0.2)
# ax[0].legend()
# for key, ds in lidar_dict.items():
#     if key=="CBW_doli":
#         continue
#     # dat = ds["D"].sel(zf=zlev, method="nearest").sel(time=slice(t0,t1))
#     dat = ds["D"].sel(zf=slice(zlev[0],zlev[1])).mean(dim="zf").sel(time=slice(t0,t1))
#     dat.plot(label=key, marker='o', markersize=2, ax=ax[1])
#     ax[1].set_ylim(0,365)
# # Plot model data
# da_u, da_v = ds_ctrl_oo["u"], ds_ctrl_oo["v"]
# D_grasp = (np.degrees(np.arctan2(-da_u, -da_v))) % 360
# D_grasp_cbw = D_grasp.sel(zf=slice(zlev[0],zlev[1])).mean(dim="zf").sel(time=slice(t0,t1)).sel(station=6)
# D_grasp_cbw.plot(ax=ax[1], color="k", linewidth=3)
# ax[0].grid(alpha=.25)
# ax[1].grid(alpha=.25)
# ax[0].set_title(f"WindSpeed at z={zlev}meters")
# ax[1].set_title(f"WindDir at z={zlev}meters")






#%%


date_start = datetime.strptime(DATE, "%Y-%m-%d") + timedelta(hours=TSTART)
date_end   = date_start + timedelta(hours=DT)
variable="M"
zlevs = lidar_dict["BSA"].sel(zf=slice(50, 300)).zf.values
zlow, zhigh = 100,300
arrow_res = "10min"
fig,axs=plt.subplots(ncols=2)

for idx, (key, ds) in enumerate(lidar_dict.items()):
    ds = ds[[variable, 'D']].sel(time=slice(date_start, date_end)).interp(zf=zlevs)
    da_M = ds[variable]
    da_D = ds["D"]

    # --- wind-speed profiles colored by height ---------------------------
    for z in zlevs:
        # color = cmap_z(norm_z(float(z)))
        lw = 1.5 if key == "CBW" else 0.5
        da_M.sel(zf=z, method="nearest").plot(ax=axs[idx], color="k", label=f'{z:.0f}', linewidth=lw)
    axs[idx].set_title(key)


    # --- 1) Determine y-axis extent (unchanged) ---
    ymin, ymax = 1e10, 0
    for _, ds in lidar_dict.items():
        da_M = ds[variable].sel(time=slice(date_start, date_end)).interp(zf=zlevs)
        newmax, newmin = float(da_M.max()), float(da_M.min())
        ymax = max(ymax, newmax)
        ymin = min(ymin, newmin)
    
    
    # --- WIND DIRECTION “top band” --------------------------------------
    strip_h = 0.10 * (ymax - ymin)    # keep ~10% headroom for arrows/bar
    y0      = ymax + 0.5 * strip_h    # vertical position for arrow centers
    axs[idx].set_ylim(np.floor(ymin), ymax + strip_h)

    
    # circular mean across heights (zlow..zhigh), then resample in time
    d = da_D.sel(zf=slice(zlow, zhigh)).dropna('zf', how='all')

    # mean over z (vector mean to treat circular angles)
    rad = np.deg2rad(d)
    u_z = np.cos(rad).mean('zf')
    v_z = np.sin(rad).mean('zf')
    dir_z = (np.rad2deg(np.arctan2(v_z, u_z)) % 360)

    # resample to 10-min (again with vector mean over time)
    u_t = np.cos(np.deg2rad(dir_z)).resample(time=arrow_res).mean()
    v_t = np.sin(np.deg2rad(dir_z)).resample(time=arrow_res).mean()
    dir_10 = (np.rad2deg(np.arctan2(v_t, u_t)) % 360)

    # quiver arrows (pointing TO direction; use -u,-v to show “from”)
    t_num = mdates.date2num(dir_10['time'].values)
    x = t_num
    y = np.full_like(t_num, y0, dtype=float)
    u = np.cos(np.deg2rad(dir_10.values))
    v = np.sin(np.deg2rad(dir_10.values))


    # tune scale/width for your taste & DPI
    axs[idx].quiver(x, y, u, v, scale=30, scale_units='xy',
                    width=0.01, headwidth=3, headlength=4, headaxislength=5) #



    break

#%%


def add_wind_direction_quiver(ax, da_D, y0, z_level, arrow_res="10min"):

    # --- WIND DIRECTION “top band” --------------------------------------    
    # circular mean across heights (zlow..zhigh), then resample in time
    d = da_D.sel(zf=z_level, method="nearest")
    z_actual = d.zf.values

    # mean over z (vector mean to treat circular angles)
    u_z = np.cos(np.deg2rad(d))
    v_z = np.sin(np.deg2rad(d))
    dir_z = (np.rad2deg(np.arctan2(v_z, u_z)) % 360)

    # resample to 10-min (again with vector mean over time)
    u_t = np.cos(np.deg2rad(dir_z)).resample(time=arrow_res).nearest()
    v_t = np.sin(np.deg2rad(dir_z)).resample(time=arrow_res).nearest()
    dir_10 = (np.rad2deg(np.arctan2(v_t, u_t)) % 360)

    # quiver arrows (pointing TO direction; use -u,-v to show “from”)
    t_num = mdates.date2num(dir_10['time'].values)
    x = t_num
    y = np.full_like(t_num, y0, dtype=float)
    u = np.cos(np.deg2rad(dir_10.values))
    v = np.sin(np.deg2rad(dir_10.values))

    # tune scale/width for your taste & DPI
    ax.quiver(x, y, u, v, scale=80, scale_units='xy',
              width=0.008, headwidth=3, headlength=4, headaxislength=3) #

    return z_actual


def plot_stations(lidar_dict, date, zlevs,
                  rolling_avg=None,
                  show_winddir=False,
                  arrow_res='10min',              # <-- NEW: resample step
                  z_level=250):           # used for dir averaging band



    # --- 0) Handle data (unchanged) ---
    date_start = datetime.strptime(date, "%Y-%m-%d") + timedelta(hours=TSTART)
    date_end   = date_start + timedelta(hours=DT)


    # --- 1) Determine y-axis extent (unchanged) ---
    ymin, ymax = 1e10, 0
    for _, ds in lidar_dict.items():
        da_M = ds[variable].sel(time=slice(date_start, date_end)).interp(zf=zlevs)
        newmax, newmin = float(da_M.max()), float(da_M.min())
        ymax = max(ymax, newmax)
        ymin = min(ymin, newmin)

    # --- 2) HEIGHT colormap: 
    cmap_z = cm.get_cmap('plasma_r')              # plasma reversed = yellow→purple
    norm_z = Normalize(vmin=float(np.min(zlevs)), vmax=float(np.max(zlevs)))


    plot_dict = lidar_dict.copy()
    plot_dict.pop("CBW_doli", None)


    fig, ax = plt.subplots(ncols=4, nrows=2, figsize=(20, 7), sharey=False, sharex=False)
    axs = ax.flatten()
    for idx, (key, ds) in enumerate(plot_dict.items()):

        ds = ds[["M", 'D']].sel(time=slice(date_start, date_end)).interp(zf=zlevs)
        da_M, da_D = ds["M"], ds["D"]
        
        
        ## ROLlING MEAN
        if rolling_avg is not None and key != "CBW":
            da_M = da_M.rolling(time=rolling_avg).mean()

        # --- wind-speed profiles colored by height ---------------------------
        for z in zlevs:
            color = cmap_z(norm_z(float(z)))
            lw = 1.5 if key == "CBW" else 0.5
            da_M.sel(zf=z, method="nearest").plot(ax=axs[idx], color=color, label=f'{z:.0f}', linewidth=lw)
        axs[idx].set_title(key)




        if show_winddir:
            # --- WIND DIRECTION “top band” --------------------------------------
            strip_h = 0.2 * (ymax - ymin)    # keep ~10% headroom for arrows/bar
            y0      = ymax + 0.5 * strip_h    # vertical position for arrow centers
            axs[idx].set_ylim(np.floor(ymin), ymax + strip_h)
            z_actual = add_wind_direction_quiver(ax=axs[idx], da_D=da_D, y0=y0, z_level=z_level, arrow_res=arrow_res)
        
        else:
            axs[idx].set_ylim(np.floor(ymin), ymax)     

        # --- axes cosmetics (unchanged) --------------------------------------
        axs[idx].set_ylabel('Wind speed (m/s)')
        axs[idx].xaxis_date()
        axs[idx].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        axs[idx].tick_params(axis='x', rotation=45)
        axs[idx].grid(alpha=0.4)

    # # --- HEIGHT colorbar (legend replacement) --------------------------------
    # # (Right side, vertical.)
    # cax_h = fig.add_axes([0.92, 0.18, 0.02, 0.62])
    # sm_h  = cm.ScalarMappable(cmap=cmap_z, norm=norm_z)
    # sm_h.set_array([])
    # fig.colorbar(sm_h, cax=cax_h, orientation='vertical', label='Height (m)')
    # # one common horizontal colour-bar
    # cax = fig.add_axes([0.25, 0.06, 0.5, 0.02])
    # sm  = plt.cm.ScalarMappable(cmap='hsv', norm=Normalize(0, 360))
    # sm.set_array([])
    # fig.colorbar(sm, cax=cax, orientation='horizontal', label=f'Wind direction (°) avg between {zlow}, {zhigh}m')

    handles, labels = axs[0].get_legend_handles_labels()

    leg = axs[-1].legend(handles, labels, loc="center",
                fontsize="large", frameon=False, ncol=2)
    # Make lines in legend thicker
    for line in leg.get_lines():  
        line.set_linewidth(1.5)
    

    # remove the old line legend (we use the height colorbar now)
    for i in range(idx+1,8):
        axs[i].axis("off")

    # Handle title
    if rolling_avg is None:
        suptitle=f"Date: {DATE}"
    else:
        dt = np.diff(lidar_dict["BSA"].time.values).mean() / np.timedelta64(1, 's')
        dt = np.round(dt/10) * 10
        suptitle=f"Date: {DATE}  |  LiDAR averaged over {int(dt*rolling_avg)}sec"
    if show_winddir:
        suptitle += f"  |  WindDir on {z_actual}m"
    fig.suptitle(suptitle)
    
    plt.tight_layout(rect=[0, 0.08, 0.90, 1]) 
    plt.show()

zlevs = lidar_dict["BSA"].sel(zf=slice(50, 300)).zf.values
plot_stations(
    lidar_dict=lidar_dict, date=DATE, zlevs=zlevs,
    rolling_avg=3,
    show_winddir=True,
    arrow_res='10min', z_level=100 
    )



# %%
