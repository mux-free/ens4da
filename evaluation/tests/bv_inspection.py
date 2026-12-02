#%%
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from datetime import datetime

from pathlib import Path
import shutil

# Add .../REFORM/src to sys.path, s.t. i can improt my own modelus!!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- OWN MODULES
import utils.util as util
import utils.utils_aspire as utils_aspire




#%%





date = "20250925_17"
date_ymd = date.split("_")[0]

date_folder = f"{date[0:4]}/{date[4:6]}/{date[6:8]}/{int(date[9:11])-4}"

bvnames = {
    "c12V": "bgm_ncyc12_dtcyc1200s_LocVar_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "c4L": "bgm_ncyc4_dtcyc3600s_LocVar_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "c4V": "bgm_ncyc4_dtcyc3600s_Loc10_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "c8V": "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
}

base_dir = Path(f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/{date}")

bv_data = {}
for key, value in bvnames.items():
    bv_data[key] = {}
    bvdir = base_dir / value / f"breeding/run{date_folder}"
    bvdir_avg = base_dir / value / f"breeding/run/graspOutSimdata.ensemble.nc"
    bvdir_ctrl= base_dir / value / f"breeding/run/graspOutSimdata.control.nc"


    ds_ens  = xr.open_dataset(bvdir_avg)
    ds_ctrl = xr.open_dataset(bvdir_ctrl)

    bv_data[key]["ds_ens"] = ds_ens
    bv_data[key]["ds_ctrl"] = ds_ctrl
    bv_data[key]["da_diff"] = ds_ens["M_avg"] - ds_ctrl["M"]




#%%


def plot_exp_ts(exp_name, dataset, varname, tidxs, zilev=8):

    fig,axes = plt.subplots(nrows=2,ncols=4, figsize=(12,6), sharey=True, sharex=True)
    axs = axes.flatten()
    for idx, t in enumerate(tidxs):
        if varname is None:
            da = bv_data[exp_name][dataset].isel(time=int(t)).isel(zf=zilev)
        else:
            da = bv_data[exp_name][dataset][varname].isel(time=int(t)).isel(zf=zilev)
        
        da.plot(ax=axs[idx], add_labels=False, vmax=1)
        axs[idx].set_title(str(da.time.values)[0:16], fontsize=9)
    fig.suptitle(exp_name)

for key, bvdict in bv_data.items():
    tidx = np.linspace(2,23,8, endpoint=True)
    
    # plot_exp_ts(exp_name=key, dataset="ds_ens", varname="M_std", tidxs=tidx, zilev=8)
    plot_exp_ts(exp_name=key, dataset="da_diff", varname=None, tidxs=tidx, zilev=8)


#%%



def S_kh(f):
    """
    Power spectral density of a 2D (x,y) signal as a function of horizontal wavenumber |k|.
    Note that the power of wavenumbers between 1 and sqrt(2) is not included, meaning that the sum of the power spectrum does not completely retrieve the variance

    Parameters
    ----------
    f : 2D array in which both dimensions are equivalen (e.g. x and y, but not x and t.)

    Returns
    -------
    Pbins: 1D array
        The power spectral density
    kvals : array
        The dimensionless wavenumbers.  To convert to wavelength: lambda = L / kvals. To convert to frequency omega = k / T, where T is the time span of the the signal.

    """
    N, N = f.shape
    A = np.fft.fftn(f) / f.size  # the Fourier coefficients
    P = np.abs(A) ** 2  # the Fourier amplitudes
    kx, ky = (
        np.fft.fftfreq(N) * N,
        np.fft.fftfreq(N) * N,
    )  # the dimensionless wavenumbers (1 is one wavelength in the full domain, N/2 is the Nyquist wavelength)
    
    Kx, Ky = np.meshgrid(kx, ky)
    knrm = (Kx**2 + Ky**2) ** 0.5  # the norm of the wavevector (everything becomes positive, so that we only have to define positive bins)
    kbins = np.arange(0.5, N // 2 + 1, 1)  # the wavenumber bins (only positive)
    kvals = 0.5 * (kbins[1:] + kbins[:-1])  # the midpoints of those bins
    Sbins, _, _ = stats.binned_statistic(
        knrm.flatten(), P.flatten(), statistic="mean", bins=kbins
    )  # Power spectrum
    return Sbins, kvals








#%%


bvnames = {
    "c12V": "bgm_ncyc12_dtcyc1200s_LocVar_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "c4L": "bgm_ncyc4_dtcyc3600s_LocVar_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "c4V": "bgm_ncyc4_dtcyc3600s_Loc10_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "c8V": "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000"
}

def load_avg_restart_files(expname):

    hour="17"
    das = []
    for i in range(1,11):
        da = xr.open_dataset(f"{base_dir}/{expname}/breeding/run/{date_folder}_m{str(i).zfill(2)}/graspInRestart_{date_ymd}{hour}00.000.nc")
        da = util.unstagger_u_v(ds=da, xfoffset=None, yfoffset=None)
        da = np.hypot(da["u"], da["v"])
        das.append(da.assign_coords(ensemble=i).expand_dims("ensemble"))
    da_memb = xr.concat(das, dim="ensemble", join="exact")
    return da_memb.mean(dim="ensemble"), da_memb.std(dim="ensemble") 
        



import numpy as np
import scipy.stats as stats
N = 256
dx_m = 2000.0
L_m  = N * dx_m          # 512000 m
L_km = L_m / 1000.0      # 512 km

fig,ax = plt.subplots()

std_dict = {}
for key, bvname in bvnames.items():
    
    da, da_std = load_avg_restart_files(bvname)
    std_dict[key] = da_std


    bins_f, kvals_f = S_kh(da.isel(zf=8))
    lam_km = (L_m / kvals_f) / 1000.0   # == L_km / kvals_f
    ax.loglog(lam_km, bins_f, label=key)
    # ax.set_xlim(lam_km.max(), 1)
    ax.set_xlim(np.ceil(lam_km.max()/1000)*1000, 1)   # robust “flip” on log axis

    # ax.invert_xaxis() 
    ax.set_xlabel("Wavelength [km]")
    ax.set_ylabel("k * Energy density [m^3*s^-2]")
    ax.legend()


    ax.set_xlabel("Wavelength [km]")

#%%




#%%

N = 256
dx_m = 2000.0
L_m  = N * dx_m          # 512000 m
L_km = L_m / 1000.0      # 512 km

fig,ax = plt.subplots()

tidx = 16

for key, expdict in bv_data.items():
    da = expdict["da_diff"].isel(time=tidx).isel(zf=5)
    bins_f, kvals_f = S_kh(da)
    lam_km = (L_m / kvals_f) / 1000.0   # == L_km / kvals_f
    ax.loglog(lam_km, bins_f, label=key)
    # ax.set_xlim(lam_km.max(), 1)
    ax.set_xlim(np.ceil(lam_km.max()/1000)*1000, 1)   # robust “flip” on log axis

    # ax.invert_xaxis() 
    ax.set_xlabel("Wavelength [km]")
    ax.set_ylabel("k * Energy density [m^3*s^-2]")
    ax.legend()


    ax.set_xlabel("Wavelength [km]")

    ax.set_title(f"Time {da.time.values}")




#%%


def get_rmse(da_avg,da_c):
    se = (da_avg-da_c)**2
    return np.sqrt(se.mean(dim=["xf","yf","zf"]))


da_dm1 = bv_data["c4V"]["da_diff"].isel(zf=5)
da_dm2 = bv_data["c4L"]["da_diff"].isel(zf=5)
da_rmse_1 = get_rmse(bv_data["c4V"]["ds_ens"]["M_avg"], bv_data["c4V"]["ds_ctrl"]["M"])
da_rmse_2 = get_rmse(bv_data["c4L"]["ds_ens"]["M_avg"], bv_data["c4L"]["ds_ctrl"]["M"])



da_dm3 = bv_data["c8V"]["da_diff"].isel(zf=5)
da_dm4 = bv_data["c12V"]["da_diff"].isel(zf=5)
da_rmse_3 = get_rmse(bv_data["c8V"]["ds_ens"]["M_avg"], bv_data["c8V"]["ds_ctrl"]["M"])
da_rmse_4 = get_rmse(bv_data["c12V"]["ds_ens"]["M_avg"], bv_data["c12V"]["ds_ctrl"]["M"])



from matplotlib.animation import FFMpegWriter


writer = FFMpegWriter(fps=5, bitrate=1800)
anim = plot_animation(
    da_2d_ax1=da_dm1, 
    da_2d_ax2=da_dm2, 
    da_1d_rmse_ax1=da_rmse_1, 
    da_1d_rmse_ax2=da_rmse_2)

anim.save(
    "/home/maxf/projects/REFORM/grasp/tests/bv_ncyc4ttot4hLocVAR_VS_ncyc4ttot4hLoc10.mp4",
    writer=writer
)

writer = FFMpegWriter(fps=5, bitrate=1800)
anim = plot_animation(
    da_2d_ax1=da_dm3, 
    da_2d_ax2=da_dm4, 
    da_1d_rmse_ax1=da_rmse_3, 
    da_1d_rmse_ax2=da_rmse_4)

anim.save(
    "/home/maxf/projects/REFORM/grasp/tests/bv_ncyc8ttot4hLocVAR_VS_ncyc12ttot4hLocVAR.mp4",
    writer=writer
)





#%%
import xarray as xr
import numpy as np
import sys 

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.animation import FuncAnimation
from matplotlib.animation import FFMpegWriter
import matplotlib.ticker as ticker
import matplotlib.dates as mdates
from matplotlib import colors as mcolors
from matplotlib.colors import TwoSlopeNorm

def plot_animation(da_2d_ax1, 
                   da_2d_ax2, 
                   da_1d_rmse_ax1, 
                   da_1d_rmse_ax2, 
                   ds_wind_ax1=None,
                   ds_wind_ax2=None,
                   da_1d_IC_rmse_ax1=None,
                   da_1d_IC_rmse_ax2=None,
                   labels=["",""],
                   title_appendix="",
                   rdct_ax3_field1 = None,
                   rdct_ax3_field2 = None,
                   ):
    
    # Precompute the y-axis limit for ax3
    max_diff = max(np.max(da_1d_rmse_ax1), np.max(da_1d_rmse_ax2))
    max_diff += max_diff/5

    # Calculate consistent vmin and vmax based on both datasets
    max_val = max(np.quantile(np.abs(da_2d_ax1),0.99), np.quantile(np.abs(da_2d_ax2),0.99))


    # Create the figure and GridSpec
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(nrows=3, ncols=4, figure=fig, 
                  height_ratios=[1, 0.1, 0.4], 
                  width_ratios=[0.2, 1, 1, 0.2], hspace=0.1)
    
    # Subplots
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax2 = fig.add_subplot(gs[0, 2:4], sharey=ax1)
    ax3 = fig.add_subplot(gs[2, 1:3])

    # Add a colorbar axis in the middle of the top row
    cbar_ax = fig.add_axes([0.92, 0.45, 0.015, 0.3])  # [left, bottom, width, height]
    colorbar_height = 0.7
    cbar_ax.set_position([0.92, (0.95 - colorbar_height) / 2, 0.015, colorbar_height])  # [left, bottom, width, height]
    
    
    im1 = da_2d_ax1.isel(time=0).plot(ax=ax1, add_colorbar=False, robust=True, add_labels=False, vmax=max_val)
    im2 = da_2d_ax2.isel(time=0).plot(ax=ax2, add_colorbar=False, robust=True, add_labels=False, vmax=max_val)

    cbar = fig.colorbar(im1, cax=cbar_ax, orientation='vertical', extend='both')
    cbar.set_label("Pert-Ctrl")  # Set a consistent colorbar label

    # # Calc max-cbar sclae
    # maxcbar_scale = np.percentile(np.abs(da_2d_ax1.isel)), 0.98)   

    # Animation update function
    def update(frame):
        # Clear previous plots
        ax1.clear()
        ax2.clear()
        ax3.clear()        

        # Titles
        ax1.set_title(labels[0]+" "+title_appendix)
        ax2.set_title(labels[1]+" "+title_appendix)
        # Add a timestamp title at the top of the figure
        time_label = str(da_2d_ax1.time.values[frame])[:16].replace('T', ' ')  # Format as YYYY-MM-DD HH:MM
        fig.suptitle(f"Time: {time_label}", fontsize=12, y=0.98)

        # Update the upper subplots
        im1 = da_2d_ax1.isel(time=frame).plot(ax=ax1, add_colorbar=False, robust=True, add_labels=False, vmax=max_val)
        im2 = da_2d_ax2.isel(time=frame).plot(ax=ax2, add_colorbar=False, robust=True, add_labels=False, vmax=max_val)
        
        # Plot wind vectors
        if ds_wind_ax1 is not None:
            im1_1 = add_wind_vectors(da_wind=ds_wind_ax1,  time_idx=frame, axis=ax1, step=10)
        if ds_wind_ax2 is not None:
            im2_1 = add_wind_vectors(da_wind=ds_wind_ax2, time_idx=frame, axis=ax2, step=10)


        if frame==0:
            ax3.plot([0,1],[0,1], label='warming-up')
        else:
            # Update the lower plot

            da_1d_rmse_ax1.isel(time=slice(None, frame+1)).plot(label=labels[0], color='royalblue', ax=ax3, alpha=0.9)
            da_1d_rmse_ax2.isel(time=slice(None, frame+1)).plot(label=labels[1], color='#ff9f1c', ax=ax3, alpha=0.9)

            if rdct_ax3_field1 is not None:
                rdct_ax3_field1.isel(time=slice(None, frame+1)).plot(label=labels[0],color='royalblue',ax=ax3, linewidth=0.5, markersize=2)

            if rdct_ax3_field2 is not None:
                rdct_ax3_field2.isel(time=slice(None, frame+1)).plot(label=labels[0],color='#ff9f1c',ax=ax3, linewidth=0.5, markersize=2)


            # plot scater points
            try:
                t_frame = da_1d_rmse_ax1["time"].isel(time=frame+1).dt.round("1h").values
            except IndexError:
                t_frame = da_1d_rmse_ax1["time"].isel(time=frame).dt.round("1h").values
            

            if da_1d_IC_rmse_ax1 is not None:
                pt = da_1d_IC_rmse_ax1.sel(time=slice(None, t_frame))
                ax3.scatter(pt.time.values, pt.values, color='royalblue', s=4)
            if da_1d_IC_rmse_ax2 is not None:
                pt = da_1d_IC_rmse_ax2.sel(time=slice(None, t_frame))
                ax3.scatter(pt.time.values, pt.values, color='#ff9f1c', s=4)


        # Set consistent y-axis limits and x-axis limits
        ax3.set_ylim(0, max_diff)
        ax3.set_xlim(da_2d_ax1.time.values[0], da_2d_ax1.time.values[-1])
        ax3.set_xlabel("Time")
        ax3.set_title("SlabAvgRMS")
        ax3.grid()
        ax3.legend()
        y_label = ""
        try:
            axs_varnames = [da_2d_ax1.name, da_2d_ax2.name]
        except:
            axs_varnames= [""]
            y_label = "not detected"        
        if "u" in axs_varnames or "v" in axs_varnames:
            y_label += "[m/s] "
        if "Thl" in axs_varnames:
            y_label += "& [K]"
        ax3.set_ylabel(y_label)

        return [ax1, ax2, ax3]

    # Create the animation
    frames = len(da_2d_ax1.time)
    anim = FuncAnimation(fig, update, frames=frames, interval=200, blit=False)
    
    return anim









