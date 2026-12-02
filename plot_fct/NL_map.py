#%%
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import pyproj
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.patheffects as patheffects

import matplotlib.colors as mcolors

#%%




def draw_inner_domain_box(
    ax,
    da,
    x_name="xf",
    y_name="yf",
    color="black",
    linewidth=2.2,
):
    x = da[x_name].values
    y = da[y_name].values

    dx = np.median(np.diff(x))
    dy = np.median(np.diff(y))

    xmin = x.min() - dx / 2
    xmax = x.max() + dx / 2
    ymin = y.min() - dy / 2
    ymax = y.max() + dy / 2

    xs = [xmin, xmax, xmax, xmin, xmin]
    ys = [ymin, ymin, ymax, ymax, ymin]

    ax.plot(
        xs,
        ys,
        transform=utm31,
        color=color,
        linewidth=linewidth,
        zorder=30,
        path_effects=[
            patheffects.withStroke(linewidth=linewidth + 2.5, foreground="white")
        ],
    )

def get_observation_coords():
    ns_lidar_coords = {
        # KNMI North-Sea LiDARs
        "BSA":  {"lat": 51.69977, "lon": 3.05665},
        "BSB":  {"lat": 51.72636, "lon": 2.96559},
        "HKN":  {"lat": 52.69762, "lon": 4.29344},
        "HWA": {"lat": 52.67963, "lon": 3.80456},
        "HWB": {"lat": 52.61345, "lon": 3.73704},  
        "HZA": {"lat": 52.31940, "lon": 4.04324},
        "HZB": {"lat": 52.25759, "lon": 4.08460},
        # Cabauw
        "CBW":  {"lat":51.97,   "lon":4.926},
        # NWO stations
        "EPL":  {"lat":52.00,      "lon":3.27},
        "K13A": {"lat":53.21786,   "lon":3.2185},
        "LEG":  {"lat":51.9250333, "lon":3.6684333},
    }
    return ns_lidar_coords









def setup_map(ax, proj=ccrs.PlateCarree(),
              extent=(2.5, 5.7, 51.0, 53.5),
              show_ocean_land=False,
              add_scale_bar=False,
              land_alpha=.5, 
              sea_alpha=.5,
              loc_scale_bar=(0.75, 0.03)
              ):
    """ SetUp Background Map """

    # --- Background styling
    ax.set_extent(extent, crs=proj)

    if show_ocean_land:
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#97d0ef", zorder=5, alpha=sea_alpha)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#eac090",
                    edgecolor="0.55", zorder=6, alpha=land_alpha)
        ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="#9fc6dd",
                    edgecolor="#7aaecb", linewidth=0.4, zorder=7, alpha=land_alpha)
        ax.add_feature(cfeature.RIVERS.with_scale("50m"), edgecolor="#439bca",
                    linewidth=0.75, zorder=7, alpha=land_alpha)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.8,
                   edgecolor="0.35", zorder=8)


    if add_scale_bar:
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



## FROM:
## https://stackoverflow.com/questions/32333870/how-can-i-show-a-km-ruler-on-a-cartopy-matplotlib-plot/63494503#63494503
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






#%%

# --- Load Data
ddir="/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/20250805_14/rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000/data_assim/run/output"
ds = xr.open_dataset(f"{ddir}/graspOutSimdata.control.nc")
da = ds["M"].isel(time=0)

#%%

# # CRSs
projection= 32631 # from sidmata
# utm31 = ccrs.epsg(projection)  # UTM zone 31N, meters
plate = ccrs.PlateCarree()



utm31 = ccrs.epsg(32631)
plate = ccrs.PlateCarree()

fig, ax = plt.subplots(
    figsize=(8, 8),
    subplot_kw={"projection": plate}
)



setup_map(
    ax=ax,
    proj=plate,
    extent=(-3, 11, 46.0, 60.0),
    loc_scale_bar=(0.67,0.29),
    show_ocean_land=True,
    add_scale_bar=True,
    land_alpha=0.5,
    sea_alpha=0.5,
)



assim_dict = {
    "CBW":"Cabauw",
    "K13A":"K13A",
    "HWB":"HWB",
    "BSB":"BSB",
    "EPL":"EPL",
    "LEG":"LEG",
    "HKN":"HKN"
    }


def plot_obs_network(ax, coord_dict, add_legend=True):
    """Plot station locations on map."""

    validation_added = False
    assimilation_added = False

    for name, c in coord_dict.items():

        if name not in assim_dict:
            label = "Validation Obs" if not validation_added else None
            validation_added = True

            ax.plot(
                c["lon"], c["lat"],
                marker="s", ms=7.5,
                mfc="#2f79d0", mec="black", mew=0.6,
                transform=ccrs.PlateCarree(),
                linestyle="None",
                zorder=6,
                label=label
            )

        else:
            label = "Assimilation Obs" if not assimilation_added else None
            assimilation_added = True

            ax.plot(
                c["lon"], c["lat"],
                marker="o", ms=6.5,
                mfc="#d11d2e", mec="black", mew=0.6,
                transform=ccrs.PlateCarree(),
                linestyle="None",
                zorder=6,
                label=label
            )

    if add_legend:
        leg = ax.legend(
            loc="upper right",
            facecolor="white",
            framealpha=0.9,
            fontsize=10,
        )
        leg.set_zorder(100)



plot_obs_network(ax, coord_dict=get_observation_coords(), add_legend=True)


draw_inner_domain_box(
    ax,
    ds["M"],
    x_name="xf",
    y_name="yf",
    color="black",
)


def plot_station_labels(ax, coord_dict, fontsize=9, outline_width=3):
    """Add station labels with a white outline and tailored positioning."""

    # Label offsets in points: (horizontal, vertical)
    offsets = {
        "BSA":  (8, 0),
        "BSB":  (-8,0),
        "HKN":  (10, 1),
        "HWA": (-8, 1),
        "HWB": (-6, -0.5),
        "HZA": (8,  0.25),
        "HZB": (8, -0.25),
        "CBW":  (8,   0),
        "EPL":  (-8,  0),
        "K13A": (8,   0),
        "LEG":  (8,   0),
    }

    for name, c in coord_dict.items():
        dx, dy = offsets.get(name, (8, 5))

        # Convert lon/lat to the map's projection
        x, y = ax.projection.transform_point(
            c["lon"], c["lat"], ccrs.PlateCarree()
        )

        ax.annotate(
            name,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx >= 0 else "right",
            va="center" if dy == 0 else ("bottom" if dy > 0 else "top"),
            fontsize=fontsize,
            fontfamily="DejaVu Sans",
            fontweight="normal",
            color="black",
            zorder=25,
            path_effects=[
                patheffects.withStroke(
                    linewidth=outline_width,
                    foreground="white"
                )
            ],
        )

plot_station_labels(
    ax,
    get_observation_coords(),
    fontsize=9,
    outline_width=3,
)


draw_inner_domain_box(
    ax,
    ds["M"].isel(xf=slice(64, 192), yf=slice(76, 204)),
    x_name="xf",
    y_name="yf",
    color="tab:red",
    linewidth=1.8
)

# ------------------------------------------------------------
# 4. FINAL EXTENT
# ------------------------------------------------------------

ax.set_extent([-0.5, 8.25, 49.5, 55], crs=plate)




fig_savedir = f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/figures/experiments/all_experiments"


fig.savefig(f"{fig_savedir}/domain.png", dpi=300)

plt.tight_layout()
plt.show()


# %%

