
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import pyproj
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.patheffects as patheffects

import matplotlib as mpl
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.path import Path
from matplotlib.patches import PathPatch



# helper to add a detailed, uncluttered map frame
def setup_map(
        ax, 
        crs, 
        lonlat_box=None, 
        draw_domain=True, 
        x_grasp=None, 
        y_grasp=None, 
        epsg_grasp=32631, epsg_lonlat=4326
        ):
    
    # --- 1) Draw coastlines
    ax.coastlines(resolution="10m", color="black", linewidth=0.8, zorder=5)

    # --- 2) Draw Gridlines
    gl = ax.gridlines(draw_labels=False, x_inline=True, y_inline=True, 
                      linewidth=0.4, alpha=0.6, zorder=0)
    gl.top_labels = False
    gl.right_labels = False

    
    # --- 3) Draw Model domain (optional)
    if draw_domain:
        # domain corners in data CRS (meters)
        x = x_grasp
        y = y_grasp
        xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
        extent_xy = [xmin, xmax, ymin, ymax]
        # transform domain corners to lon/lat for view extent and outline
        transformer = pyproj.Transformer.from_crs(epsg_grasp, epsg_lonlat, always_xy=True)
        corners_xy = np.array([[xmin,ymin],[xmin,ymax],[xmax,ymax],[xmax,ymin],[xmin,ymin]])
        lon_ring, lat_ring = transformer.transform(corners_xy[:,0], corners_xy[:,1])
        lon_min, lon_max = lon_ring.min(), lon_ring.max()
        lat_min, lat_max = lat_ring.min(), lat_ring.max()
        def padded_extent(ext, pad_frac):
            lon0, lon1, lat0, lat1 = ext
            dlon = (lon1 - lon0) * pad_frac
            dlat = (lat1 - lat0) * pad_frac
            return [lon0 - dlon, lon1 + dlon, lat0 - dlat, lat1 + dlat]
        lonlat_box = [lon_min, lon_max, lat_min, lat_max]
        lonlat_box = padded_extent(lonlat_box, pad_frac=0.07)  # 20% padding around your domain
    
    else:
        assert lonlat_box is not None, "If no domain info is passed, lonlat_box must be specified"
    
    # --- 4) PLOTTING
    lonlat_crs = ccrs.PlateCarree()
    ax.plot(lon_ring, lat_ring, transform=lonlat_crs, color="k", lw=1.0, zorder=3)
    ax.set_extent(lonlat_box, crs=lonlat_crs)
    # ax.plot(lon_ring, lat_ring, transform=crs, color="k", lw=1.0, zorder=3)
    # ax.set_extent(lonlat_box, crs=crs)
    
    return lonlat_box




def plot_grasp_geo_coords(
        ax,
        da: xr.DataArray,
        transform,
        cmap="RdBu_r",
        norm=None,
        animated=False,
        vmin=None, vmax=None,
        contour: None | float = None,
        contour_kwargs: dict | None = None,
        clabel: bool = False,
        clabel_kwargs: dict | None = None,
    ):
    """
    Plot an xr.DataArray on a lon/lat axis.

    - If contour is None: plot imshow
    - If contour is int: plot contour lines only, with spacing = contour
    """

    # --- Domain corners in data CRS (meters)
    x = da["xf"].values
    y = da["yf"].values
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    extent_xy = [xmin, xmax, ymin, ymax]

    im = None

    # ==============================
    # 1) CONTOUR-ONLY MODE
    # ==============================
    if contour is not None:

        data = np.asarray(da.values, dtype=float)
        dmin = np.nanmin(data)
        dmax = np.nanmax(data)

        # contour levels: min, min+Δ, ..., max
        levels = np.arange(np.floor(dmin), np.ceil(dmax), contour)

        # mesh in data CRS
        X, Y = np.meshgrid(x, y)

        ck = {} if contour_kwargs is None else dict(contour_kwargs)
        im = ax.contour(
            X, Y, data,
            levels=levels,
            transform=transform,
            **ck
        )
        if clabel:
            lk = {} if clabel_kwargs is None else dict(clabel_kwargs)
            # label every 2nd contour line by default (or use provided levels)
            if "levels" not in lk or lk["levels"] is None:
                lk["levels"] = im.levels[::2]
            ax.clabel(im, **lk)


    # ==============================
    # 2) IMAGE MODE
    # ==============================
    else:
        im = ax.imshow(
            da.values,
            vmin=vmin, vmax=vmax,
            cmap=cmap, norm=norm,
            origin="lower",
            extent=extent_xy,
            transform=transform,
            animated=animated,
            interpolation="nearest",
            regrid_shape=da.shape,
        )
        ax.set_ylabel("")
    


    return im



def plot_obs_network(ax, coord_dict, color="#2f79d0", marker="s", size=7.5, zorder=6):
    """ Plot station location on map """
    for c in coord_dict.values():    
        ax.plot(c["lon"], c["lat"], marker=marker, ms=size, mfc=color,
                mec="black", mew=size/10, zorder=zorder)

