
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




####################################
## UTILS FUNCTIONS
####################################

def compute_robust_max(da_list, quantile=0.99):
    """Compute a uniform color scale based on the 99th percentile of absolute values."""
    return max(np.quantile(np.abs(da.values), quantile) for da in da_list)

def compute_max_diff(rmse_list, margin=0.2):
    """Compute y-axis limit for RMSE plot with a given margin."""
    max_val = max(np.max(da.values) for da in rmse_list)
    return max_val * (1 + margin)




def add_wind_vectors(da_wind, time_idx, axis=None, z_lev=5, step=10):
    # Add wind vectors
    u = da_wind["u"].isel(time=time_idx)
    v = da_wind["v"].isel(time=time_idx)
    # Define the grid based on provided dimensions
    xh, yf = u['xh'], u['yf']
    xf, yh = v['xf'], v['yh']
    # Create meshgrid for plotting
    X, Y = xr.broadcast(xh, yf)
    U, V = u.values, v.values
    # Subsample data
    X_sub = X[::step, ::step]
    Y_sub = Y[::step, ::step]
    U_sub = U[::step, ::step]
    V_sub = V[::step, ::step]
    # Plot vectors
    if axis:
        axis.quiver(X_sub, Y_sub, U_sub, V_sub, scale=150, color='k', alpha=0.5, zorder=4)
    else:
        plt.quiver(X_sub, Y_sub, U_sub, V_sub, scale=150, color='k', alpha=0.5, zorder=4)






#===================================================================================================================#
#===================================================================================================================#
#                                                                                                                   #
#                                            ANIMATION PLOTTING FUNCTION                                            #
#                                                                                                                   #
#===================================================================================================================#
#===================================================================================================================#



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











def create_animation_figure(ncols):
    """
    Create figure with:
      - Row 0: ncols spatial plots
      - Row 1: ncols horizontal colorbars
      - Row 2: spacer (optional)
      - Row 3: bottom time-series
    Returns fig, top_axes, cbar_axes, bottom_ax.
    """
    fig = plt.figure(figsize=(ncols*5, 6))
    # layout: 4 rows, skip side margins by making ncols+2
    width_ratios = [0.2] + [1]*ncols + [0.2]
    height_ratios = [1, 0.1, 0.05, 0.4]
    gs = GridSpec(nrows=4, ncols=ncols+2, figure=fig,
                  width_ratios=width_ratios,
                  height_ratios=height_ratios,
                  hspace=0.2)
    # Top row (row=0)
    top_axes = []
    for i in range(ncols):
        ax = fig.add_subplot(gs[0, i+1])
        top_axes.append(ax)

    # Colorbar row (row=1)
    cbar_axes = []
    for i in range(ncols):
        cax = fig.add_subplot(gs[1, i+1])
        # for a horizontal bar
        cax.xaxis.set_ticks_position('bottom')
        cbar_axes.append(cax)

    # Bottom row (row=3)
    bottom_ax = fig.add_subplot(gs[3, 1:1+ncols])

    return fig, top_axes, cbar_axes, bottom_ax




def plot_crossec_rmse_annimation(
    da2d_list,
    da1d_rmse_list,
    ds_wind_list=None,
    da1d_ic_rmse_list=None,
    title_appendix="",
    interval=200,
    save_folder=None,
    save_name=None
):
    """
    Plot an animation of multiple 2D fields (top row) with corresponding 1D RMSE time series (bottom).
    
    Parameters
    ----------
    da2d_list : list of xarray.DataArray
        List of 2D fields to animate (one per column).
    da1d_rmse_list : list of xarray.DataArray
        List of RMSE time series (one per column).
    ds_wind_list : list of xarray.Dataset, optional
        Wind vector datasets corresponding to each top panel.
    da1d_ic_rmse_list : list of xarray.DataArray, optional
        IC RMSE scatter points for bottom panel.
    title_appendix : str, default ""
        Suffix to append to each top-panel title.
    interval : int, default 200
        Milliseconds between frames in animation.
    
    Returns
    -------
    matplotlib.animation.FuncAnimation
    """
    
    if save_folder and not save_name:
        raise ValueError("If save_folder is specified, specify name annimation should be saved under")
    
    ncols = len(da2d_list)
    
    # set up figure ONCE
    fig, top_axes, cbar_axes, bottom_ax = create_animation_figure(ncols)

    # compute your static max_diff for the bottom panel
    max_diff = compute_max_diff(da1d_rmse_list)
    
    

    # initial draw: one colorbar per panel
    for i, da2d in enumerate(da2d_list):
        vmax = compute_robust_max(da2d, quantile=0.99)
        im = da2d.isel(time=0).plot(
            ax=top_axes[i],
            add_colorbar=False,
            robust=True,
            add_labels=False,
            vmax=vmax
        )
        # horizontal colorbar in matching cbar_axes[i]
        fig.colorbar(im, cax=cbar_axes[i], orientation='horizontal')
    
        cb = fig.colorbar(im, cax=cbar_axes[i], orientation='horizontal')
        # now shrink width to 80% and height to 50% of the cax, centered
        pos = cbar_axes[i].get_position()
        cbar_axes[i].set_position(pos.shrunk(0.75, 0.4))

    def update(frame):
        # Clear axes
        for ax in top_axes:
            ax.clear()
        bottom_ax.clear()
        
        # Set suptitle with time
        time_str = str(da2d_list[0].time.values[frame])[:16].replace('T', ' ')
        fig.suptitle(f"Time: {time_str}", fontsize=12, y=0.98)
        
        # Plot top panels
        for i, ax in enumerate(top_axes):
            # 2D field
            max_val = compute_robust_max(da2d_list[i], quantile=0.99)

            da2d_list[i].isel(time=frame).plot(
                ax=ax,
                add_colorbar=False,
                robust=True,
                add_labels=False,
                vmax=max_val
            )
            # Wind vectors if provided
            if ds_wind_list and ds_wind_list[i] is not None:
                add_wind_vectors(
                    da_wind=ds_wind_list[i],
                    time_idx=frame,
                    axis=ax,
                    step=10
                )                
            ax.set_title(f"{da2d_list[i].name} {title_appendix}")
        
        # Plot bottom panel
        if frame == 0:
            bottom_ax.plot([0, 1], [0, 1], label='warming-up')
        else:
            
            plt_default_colors = list(mcolors.TABLEAU_COLORS.values())
            for i in range(len(da1d_rmse_list)):

                color = plt_default_colors[i]

                da = da1d_rmse_list[i]
                da.isel(time=slice(None, frame + 1)).plot(
                    color=color,
                    label=da.name,
                    ax=bottom_ax,
                    linewidth=1.5,
                    alpha=0.99)
                    
                # IC scatter
                if da1d_ic_rmse_list and da1d_ic_rmse_list[i] is not None:
                    # Use time rounded to nearest hour
                    try:
                        t_frame = da1d_rmse_list[i]["time"].isel(time=frame + 1).dt.round("10min").values
                    except IndexError:
                        t_frame = da1d_rmse_list[i]["time"].isel(time=frame).dt.round("10min").values
                    pt = da1d_ic_rmse_list[i].sel(time=slice(None, t_frame))
                    bottom_ax.scatter(pt.time.values, pt.values, s=6, alpha=.8)
        
        # Style bottom panel
        bottom_ax.set_ylim(0, max_diff)
        bottom_ax.set_xlim(da2d_list[0].time.values[0], da2d_list[0].time.values[-1])
        bottom_ax.set_xlabel("Time")
        bottom_ax.set_title("SlabAvgRMS")
        bottom_ax.grid()
        bottom_ax.legend()
        # Y-label based on variable names
        varnames = [da.name for da in da2d_list]
        y_label = ""
        if any(v in ["M", "u", "v"] for v in varnames):
            y_label += "[m/s] "
        if any("Thl" in v for v in varnames):
            y_label += "& [K]"
        if any("qt" in v for v in varnames):
            y_label += "& [kg/kg]"
        bottom_ax.set_ylabel(y_label)
        
        return top_axes + [bottom_ax]
    
    frames = len(da2d_list[0].time)
    anim = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)

    # Save the animation
    if save_folder: 
        save_path = f"{save_folder}/{save_name}.mp4"
        writer = FFMpegWriter(fps=5, bitrate=1200)  
        anim.save(save_path, writer=writer)
        return f"Annimation saved under: {save_folder}/{save_name}"
    else:
        return anim





class SingleFieldAnimator:
    """
    Animate one 2D DataArray over time with its own horizontal colorbar.
    """
    def __init__(self, da2d, ax, wind_ds=None, title_appendix="", quantile=0.99, fontsize=12):
        self.da2d = da2d
        self.ax    = ax
        # self.cax = cax
        self.wind  = wind_ds
        self.title_appendix = title_appendix
        self.fontsize = fontsize

        # precompute robust vmax
        self.vmax = np.quantile(np.abs(da2d.values), quantile)

        # draw the very first frame + bar
        im = da2d.isel(time=0).plot(
            ax=self.ax,
            add_colorbar=True,
            robust=True,
            add_labels=False,
            vmax=self.vmax, 
        )
        # cb = self.ax.figure.colorbar(im, cax=self.cax, orientation='horizontal')
        # # shrink & center
        # pos = cax.get_position()
        # cax.set_position(pos.shrunk(0.75, 0.4))

    def update(self, frame):
        self.ax.clear()
        da_slice = self.da2d.isel(time=frame)
        im = da_slice.plot(
            ax=self.ax,
            add_colorbar=False,
            robust=True,
            add_labels=False,
            vmax=self.vmax,
        )
        if self.wind is not None:
            add_wind_vectors(
                da_wind=self.wind,
                time_idx=frame,
                axis=self.ax,
                step=10
            )
        tstr = str(self.da2d.time.values[frame])[:16].replace('T',' ')
        self.ax.set_title(f"{self.da2d.name} {self.title_appendix}\n{tstr}", fontsize=self.fontsize)
        return self.ax



def make_multi_field_animation(
    da2d_list,
    ds_wind_list=None,
    title_appendix="",
    interval=200,
    savefolder=None,
    savename=None,
    rowcol_size=None,
):
    if savefolder:
        if not savename:
            raise ValueError("If savefolder is specified, specify savename")

    if isinstance(da2d_list,list):
        n = len(da2d_list)
        maxcols = 2 if n==4 or n==2 else 3
        maxcols = 4 if n >= 8 else maxcols

        ncols = min(n, maxcols)
        nrows = int(np.ceil(n / ncols))

        print(ncols, nrows)
    else:
        da2d_list = list(da2d_list)
        nrows, ncols = 1, 1

    # build figure & GridSpec
    if rowcol_size:
        figsize=(ncols*(rowcol_size+1), nrows*rowcol_size)
        fontsize=3*rowcol_size
    else:
        figsize=(5*ncols,4*nrows) ##(ncols*4, nrows*4 + 2)
        fontsize=10

    # fig = plt.figure(figsize=figsize)
    fig,axs = plt.subplots(figsize=figsize, nrows=nrows, ncols=ncols, sharey=True, sharex=True)
    # axs = ax.flatten()

    # instantiate one animator per field
    animators = []
    for idx, da in enumerate(da2d_list):
        row = idx // ncols
        col = idx % ncols

        wind = ds_wind_list[idx] if ds_wind_list else None

        if nrows > 1:
            axes = axs[row,col]
        else:
            axes = axs[col]

        animators.append(
            SingleFieldAnimator(da, axes, wind_ds=wind, title_appendix=title_appendix, fontsize=fontsize)
        )

    # Delete empty subplots at the end
    if col < ncols-1:
        for i in range(col+1, ncols):
            fig.delaxes(axs[row][i])

    def update(frame):
        # update each panel
        for anim in animators:
            anim.update(frame)
        return [a.ax for a in animators]

    frames = da2d_list[0].sizes["time"]

    anim = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)

    # Save animation
    if savefolder:
        savepath = f"{savefolder}/{savename}.mp4"
        writer = FFMpegWriter(fps=5, bitrate=1200)  
        anim.save(savepath, writer=writer)
        return f"Annimtation saved under {savepath}"

    return anim












#=============================================================================================================================
#=============================================================================================================================
#=============================================================================================================================








#=============================================================================================================================
#=============================================================================================================================

















# Plot Lyapunov Exponents
def plot_metric_evolution(ds, var_list, ds_rmse_in=None, ds_rmse_out=None, 
                          metric="RMSE", save_folder=None, title=None):
    """ Plot the evolution of either RMSE or Lyapunov exponents """

    colours = plt.cm.tab10(np.arange(len(var_list)))
    
    # Decide wether we plot RMSE (y-axis starts at 0) or Lyapunov (symetric y-axis)
    if metric.upper() == "RMSE":
        name = "rms_bred_pert"
        markersize=2
        ylabel = "RMSE"



    elif metric.lower() == "lyapunov":

        name="LyapExp"
        ylabel="Laypunov Exponent"
        markersize=10

        # Find a common |max| for symmetric y-limits
        maxval = max(np.max(np.abs(ds[v])) for v in var_list) * 1.05


    # Plot every exponent on the same axis
    fig, ax = plt.subplots(figsize=(6, 4))
    for idx, var in enumerate(var_list):
        ds[var].plot(ax=ax, label=var, color=colours[idx], 
                     marker="o", markersize=markersize)
        if ds_rmse_in is not None:
            newvar = var.replace("_rmse", "")
            ds_rmse_in[newvar].plot(ax=ax, linewidth=0.0001, marker="o",
                                            color=colours[idx], markersize=10)
        if ds_rmse_out is not None:
            newvar = var.replace("_rmse", "")
            ds_rmse_out[newvar].plot(ax=ax, linewidth=0.0001, marker="x",
                                     color=colours[idx], markersize=10)





    if metric.lower() == "lyapunov":
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylim(-maxval, maxval)
        ax.set_yscale("symlog", linthresh=1e-5)
    else:
        ax.set_yscale("log")

    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(fontsize="x-small")

    if title is not None:
        ax.set_title(title)

    plt.tight_layout()
    if save_folder:
        fig.savefig(f"{save_folder}/{name}_var_{''.join(var_list)}.png")

    
















# Plot rescaling factors averaged between 0 and 200 meters
def plot_rescaling_factor(ds_scalingfact, var_list, 
                          ic_times=None, save_folder=None):

    if isinstance(var_list, str):
        var_list = [var_list]
        
    tot_plots = len(var_list) * ds_scalingfact["time"].shape[0]

    if len(var_list) == 1:
        ncols = 2 if (tot_plots == 4) or (tot_plots == 2)  else 3
        nrows = int(-np.floor(-tot_plots/ncols)) 
    else:
        ncols = len(var_list)
        nrows = ds_scalingfact["time"].shape[0]
        
    times = np.arange(ds_scalingfact["time"].shape[0])
    if ic_times:
        assert len(ic_times) == ds_scalingfact["time"].shape[0], "Lenght of ic-times and times of plot must match"
        times = ic_times

    vmin = 0.5
    vmax = 2
    vcenter = 1  # The value where the colormap should shift
    norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    cmap = plt.get_cmap('RdYlGn_r')  

    if len(ds_scalingfact["u"].isel(time=0, zf=5).shape) == 2:

        fig, ax = plt.subplots(nrows=nrows, ncols=ncols, figsize=(3*ncols, 2*nrows), sharex=True, sharey=True)
        # ax = ax.flatten()
        for i in range(len(times)):
            for j, var in enumerate(var_list):
                da = ds_scalingfact[var]
                da.isel(time=i).sel(zf=slice(0,1000)).mean(dim='zf').plot(
                    ax=ax[i,j],
                    add_labels=False,
                    norm=norm,
                    cmap=cmap
                )
                ax[i,j].set_title(f"{str(times[i])[0:16]}, {var}")
        fig.suptitle(f"Rescaling factors averaged between 0 and 1000 meters")

    else:
        nrows = 1 if len(var_list)<4 else 2
        ncols = -(-len(var_list) // nrows )

        fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4*ncols, 4*nrows), sharex=True, sharey=True)
        ax = axs.flatten()
        for i, var in enumerate(var_list):
            da = ds_scalingfact[var]
            for j in range(da.time.shape[0]):
                da.isel(time=j).plot(label=str(times[j])[11:16], ax=ax[i], y='zf')
            if i == 0:
                ax[i].set_ylabel("zf [m]")
            else:
                ax[i].set_ylabel("")
            ax[i].set_xlabel(var)

            ax[i].set_xlim(0,None)
            ax[i].grid(alpha=.25)
            
            # ax[i].set_title(f"Variable {var}")
        ax[i].legend()
        fig.suptitle(f"Global Rescaling factors per level")
    
    if save_folder:
        fig.savefig(save_folder+"/rescaling_factors_Avg0to1000.png")
    # plt.close()






























# #===================================================================================================================#
# #===================================================================================================================#
# #                                                                                                                   #
# #                                            SPECTRUM PLOTTING FUNCTION                                             #
# #                                                                                                                   #
# #===================================================================================================================#
# #===================================================================================================================#

# def movingaverage(interval, window_size):
#     window = np.ones(int(window_size)) / float(window_size)
#     return np.convolve(interval, window, 'same')

# #------------------------------------------------------------------------------
# def compute_tke_spectrum_2d(u, lx, ly, smooth):
#     """
#     Computes the 1D power (energy) spectrum of a 2D field `u` by:
#       1. Performing a 2D FFT of `u` (returns uh).
#       2. Computing the 2D energy tkeh = 0.5 * (uh * conj(uh)).
#       3. For each wave number pair (kx, ky), we find its radial distance 
#          rk = sqrt(kx^2 + ky^2). We bin tkeh(kx,ky) by integer-rounded rk.
#       4. The 1D spectrum is the sum over all tkeh(kx,ky) that lie in the same
#          radial bin k = round(rk).

#     Parameters
#     ----------
#     u : 2D array (nx, ny)
#       The scalar field (e.g., temperature perturbation).
#     lx : float
#       Domain size in the x-direction (meters).
#     ly : float
#       Domain size in the y-direction (meters).
#     smooth : boolean
#       If True, apply a simple moving average to smooth the final spectrum.

#     Returns
#     -------
#     knyquist : float
#       The Nyquist wavenumber (highest resolvable wavenumber).
#     wave_numbers : 1D array
#       Array of wave numbers (k).
#     tke_spectrum : 1D array
#       The binned energy spectrum E(k).
#     """
#     nx, ny = u.shape

#     # 1) Normalization factor (total number of points)
#     nt = nx * ny

#     # 2) Compute 2D FFT, normalized by nt
#     uh = np.fft.fftn(u) / nt

#     # 3) Compute 2D energy (magnitude squared)
#     #    0.5 is from standard kinetic energy definition, but for a scalar
#     #    you could keep it as is or omit the 0.5 factor -- depends on convention.
#     tkeh = 0.5 * (uh * np.conj(uh)).real

#     # 4) Compute base wavenumbers in each direction,    e.g. k0x = 2*pi / domain_length
#     k0x = 2.0 * np.pi / lx
#     k0y = 2.0 * np.pi / ly

#     # We define an average "knorm" just as in the 3D code,
#     # or you could pick one direction. We'll mimic their approach:
#     knorm = (k0x + k0y) / 2.0

#     # 5) Maximum integer frequencies we consider
#     kxmax = nx // 2
#     kymax = ny // 2

#     # Make an array for wave_numbers from 0..(max possible bin)
#     n = max(nx, ny)
#     wave_numbers = knorm * np.arange(0, n)

#     # Prepare the 1D spectrum array
#     tke_spectrum = np.zeros(len(wave_numbers))

#     # 6) Accumulate the 2D energy by radial wavenumber
#     for kx in range(nx):
#         rkx = kx
#         if kx > kxmax:
#             rkx = rkx - nx
#         for ky in range(ny):
#             rky = ky
#             if ky > kymax:
#                 rky = rky - ny
#             # radial distance in index-space
#             rk = np.sqrt(rkx**2 + rky**2)
#             # integer bin for the radial distance
#             k = int(np.round(rk))
#             if k < len(tke_spectrum):
#                 tke_spectrum[k] += tkeh[kx, ky]

#     # 7) Optional normalization by knorm
#     tke_spectrum = tke_spectrum / knorm

#     # 8) Optionally smooth the spectrum
#     if smooth:
#         tkespecsmooth = movingaverage(tke_spectrum, 5)  # 5-point moving average
#         # Keep first few values from original
#         tkespecsmooth[0:4] = tke_spectrum[0:4]
#         tke_spectrum = tkespecsmooth

#     # 9) The Nyquist wavenumber in 2D
#     #    Typically ~ k0*(nx/2) if nx==ny
#     knyquist = knorm * min(nx, ny) / 2.0

#     return knyquist, wave_numbers, tke_spectrum
# #------------------------------------------------------------------------------



# def compute_spectra_zfavg(data, u_diff_rdct=None, remove_mean=True, k_trunc=2*1e-3):
#     """ Compute spectrum of an x.DataArray """
    
#     # Define lists that hold spectrum
#     spectra_bred = []
#     if u_diff_rdct is not None: spectra_rdct = []
    
#     output = dict()

#     for zf in data.zf.values:
        
#         u_diff = data.sel(zf=zf)
#         # 1) Remove any mean offset 
#         if remove_mean:
#             u_diff -= u_diff.mean()

#         # 2) Define domain sizes
#         nx, ny = 128,128
#         lx = 2048.0 * nx  # total domain length in x
#         ly = 2048.0 * ny  # total domain length in y

#         # 3) Call the 2D spectrum function
#         knyquist, wave_numbers_bred, spectrum_bred = compute_tke_spectrum_2d(u_diff, lx, ly, smooth=False)        
#         spectra_bred.append(spectrum_bred)

#         # Calc specturm for random control?
#         if u_diff_rdct is not None:    
#             u_diff_rdct -= u_diff_rdct.sel(zf=zf).mean()
#             knyquist, wave_numbers_rdct, spectrum_rdct = compute_tke_spectrum_2d(u_diff_rdct, lx, ly, smooth=False)
#             spectra_rdct.append(spectrum_rdct)
#             assert (wave_numbers_bred == wave_numbers_rdct).all(), "Spectra niet gelijk"

#     spectra_bred = np.asanyarray(spectra_bred)
#     mean_spectrum_bred = np.mean(spectra_bred,axis=0)
    
#     # 4) Truncate the data
#     mask = wave_numbers_bred < (k_trunc)
#     mean_spectrum_bred_trunc = mean_spectrum_bred[mask]
#     wave_numbers_bred_trunc = wave_numbers_bred[mask]
    
#     # Define output
#     output['spectrum_bred'] = mean_spectrum_bred_trunc
#     output['wavenumbers'] = wave_numbers_bred_trunc
#     output['knyquist'] = knyquist
    
#     if u_diff_rdct is not None:
#         spectra_rdct = np.asanyarray(spectra_rdct)
#         mean_spectrum_rdct = np.mean(spectra_rdct,axis=0)
#         mean_spectrum_rdct_trunc = mean_spectrum_rdct[mask]
#         output["spectrum_rdct"] = mean_spectrum_rdct_trunc

#     return output
        
