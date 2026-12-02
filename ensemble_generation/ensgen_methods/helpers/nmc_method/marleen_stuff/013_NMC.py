#%%
import numpy as np
import xarray as xr
import glob
import matplotlib.pyplot as plt
import matplotlib
import cartopy.feature as cfeature
import cartopy.crs as ccrs
import logging
import torch
import warnings
warnings.filterwarnings("ignore")
from functions import *
from functions_atm import *
from functions_sat import *


logger = logging.getLogger(__name__)
rnd    = np.random.RandomState(42)

# Matplotlib font settings
SMALL_SIZE = 16
MEDIUM_SIZE = 20
BIGGER_SIZE = 22

matplotlib.rc('font', size=SMALL_SIZE)          # controls default text sizes
matplotlib.rc('axes', titlesize=MEDIUM_SIZE)    # fontsize of the axes title
matplotlib.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
matplotlib.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
matplotlib.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
matplotlib.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
matplotlib.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

# Define constants and experiment settings
T0 = 273.16 # [K]
g = 9.8 # [m/s^2]
c_p = 1004 # [J/K/kg]
L_v = 2.5e6 # [J/K/kg]
L_i = 2.8e6 # [J/K/kg]


path = f'/home/marleen/013/NMC_runs/'
figurepath = '/home/marleen/Reform/Figures/013/'
path_to_obs='/net/shared-public/observations/Cabauw_data/'

#%% IMPORT DATA 
def find_files_recursive(folder, file_pattern):
    """Find files matching a pattern recursively."""
    pattern = os.path.join(folder, '**', file_pattern)
    return sorted(glob.glob(pattern, recursive=True)), None

def load_and_preprocess(file_pattern, folder=path+'2024/', combine='nested', concat_dim='time', preprocess_func=None, rename_dict=None, cutoff=8):
    file_paths, _ = find_files_recursive(folder, file_pattern)
    file_paths.sort()
    print(file_paths)
    ds = xr.open_mfdataset(file_paths, combine=combine, concat_dim=concat_dim, preprocess=preprocess_func, coords='minimal', join='override')
    ds = ds.sortby(ds[concat_dim])
    if rename_dict:
        ds = ds.rename(rename_dict)
    for var in ds.data_vars:
    # Replace any usage of lbc_xf with xf as the coordinate for each variable
        if ("lbc_xf" in ds[var].coords):
            ds[var] = ds[var].swap_dims({"lbc_xf": "xf", "lbc_yf": "yf"})
    if ("lbc_yf" in ds.dims):
        ds = ds.isel(lbc_xf=slice(cutoff,len(ds.lbc_xf)-cutoff), lbc_yf=slice(cutoff,len(ds.lbc_yf)-cutoff))
    if cutoff > 0:
        ds = ds.isel(xf=slice(cutoff,len(ds.xf)-cutoff), yf=slice(cutoff,len(ds.yf)-cutoff))
    if ("zf" in ds.dims):
        ds = ds.isel(zf=slice(None,len(ds.zf)-cutoff))
    return ds

def add_latlon(ds):
    xf = ds['xf'].values
    yf = ds['yf'].values

    # Create 2D meshgrid
    xf_grid, yf_grid = np.meshgrid(xf, yf)

    # Transformer from UTM zone 31N to WGS84
    transformer = pyproj.Transformer.from_crs("epsg:32631", "epsg:4326", always_xy=True)

    # Transform to lon/lat
    lon_grid, lat_grid = transformer.transform(xf_grid, yf_grid)

    # Assign new variables
    ds['lon'] = (('yf', 'xf'), lon_grid)
    ds['lat'] = (('yf', 'xf'), lat_grid)

    return ds.set_coords({'lon', 'lat'})

def plot_map(da, ax=None, cmap = 'Reds', title=None,vmin=None,vmax=None, colorbar=True):
    if ax is None:
        _, ax = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    if 'time' in da.dims:
        da = da.isel(time=0)
    c = ax.contourf(da.lon, da.lat, da, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.add_feature(cfeature.COASTLINE, linestyle='-', linewidth=1, color='k')
    # ax.set_xticks(np.linspace(da.lon.min().round(1).values, da.lon.max().round(1).values, 5), crs=ccrs.PlateCarree())
    # ax.set_yticks(np.linspace(da.lat.min().round(1).values, da.lat.max().round(1).values, 5), crs=ccrs.PlateCarree())
    ax.set_extent([da.lon.min(), da.lon.max(), da.lat.min(), da.lat.max()])
    if colorbar == True:
        cbar = fig.colorbar(c, ax=ax, fraction=0.1, pad=0.05)
    return ax

# %%
ds_short = load_and_preprocess(f'graspOutSimdata.short*.nc',folder=path, concat_dim='time', preprocess_func=add_latlon)
ds_long = load_and_preprocess(f'graspOutSimdata.long.nc',folder=path, concat_dim='time', preprocess_func=add_latlon)
ds_long['time'] = ds_short.time
ds_long = ds_long.interp(xh=ds_long.xf, yh=ds_long.yf, zh=ds_long.zf) 
ds_short = ds_short.interp(xh=ds_long.xf, yh=ds_long.yf, zh=ds_long.zf)

#%%
spring = [3,4,5]
summer = [6,7,8]
autumn = [9,10,11]
winter = [1,2,12]
year = [1,2,3,4,5,6,7,8,9,10,11,12]

hours = [[9], [12], [15], [9,12,15]]
hour = hours[-1]
month = year

diff = ds_short - ds_long

# for hour in hours[-1]:
for month in [year]: #, spring]: #, summer, autumn, winter]:
    diff = ds_short - ds_long
    # diff = diff.drop(['xf','yf','zf']).rename({'x': 'xf', 'y': 'yf', 'z': 'zf'})
    diff = diff.where((diff.time.dt.hour.isin(hour)) & (diff.time.dt.month.isin(month)), drop=True)

    # zindexarray = [0,10,20,50,120]
    # fig, axs = plt.subplots(2, len(zindexarray), figsize=(6*len(zindexarray), 10), subplot_kw={'projection': ccrs.PlateCarree()})

    # # Thl_var = np.sqrt((diff.Thl**2).mean(dim='time'))
    # # qt_var = np.sqrt((diff.qt**2).mean(dim='time'))
    # Thl_var = abs(diff.Thl).mean(dim='time')
    # qt_var = abs(diff.qt).mean(dim='time')
    # # Thl_var = ds_long.Thl.std(dim='time')
    # # qt_var = ds_long.qt.std(dim='time')

    # for i, zindex in enumerate(zindexarray):
    #     # dThl_max = abs(Thl_var.isel(zf=zindex)).max().values
    #     # dqt_max = abs(qt_var.isel(zf=zindex)).max().values*1000
    #     plot_map(Thl_var.isel(zf=zindex), axs[0, i], 'Reds', f'Thl [K], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=0, vmax=dThl_max)
    #     plot_map(qt_var.isel(zf=zindex)*1000, axs[1, i], 'Blues', f'qt [g/kg], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=0, vmax=dqt_max*1000)

    nz, ny, nx = diff.zf.size, diff.yf.size, diff.xf.size
    grid_shape = (nz, ny, nx)
    var_size = nz * ny * nx

    diff_Thl = diff.Thl.stack(grid = ['zf','yf','xf']).values
    diff_qt = diff.qt.stack(grid = ['zf','yf','xf']).values
    diff_u = diff.u.stack(grid = ['zf','yf','xf']).values
    diff_v = diff.v.stack(grid = ['zf','yf','xf']).values
    diff_w = diff.w.stack(grid = ['zf','yf','xf']).values

    # Stack and convert to Torch
    X = torch.tensor(np.hstack([diff_Thl, diff_qt, diff_u, diff_v, diff_w]), dtype=torch.float32)

    # Center the data
    X_centered = X - X.mean(dim=0, keepdim=True)

    # Use SVD to get low-rank covariance
    U, S, Vt = torch.linalg.svd(X_centered, full_matrices=False)
    eigvals = (S**2) / (X_centered.shape[0] - 1)
    V = Vt.T  # Eigenvectors of B

    n_modes = V.shape[1]
    dThl_modes = V[0:var_size, :].reshape(*grid_shape, n_modes)
    dqt_modes = V[var_size:2*var_size, :].reshape(*grid_shape, n_modes)
    du_modes = V[2*var_size:3*var_size, :].reshape(*grid_shape, n_modes)
    dv_modes = V[3*var_size:4*var_size, :].reshape(*grid_shape, n_modes)
    dw_modes = V[4*var_size:5*var_size, :].reshape(*grid_shape, n_modes)

    template_ds = diff.drop(['qt', 'Thl', 'time', 'dofdif']).copy(deep=True)    

    V_ds = xr.Dataset(
        {
            'V_Thl': (['zf', 'yf', 'xf', 'mode'], dThl_modes),
            'V_qt': (['zf', 'yf', 'xf', 'mode'], dqt_modes),
            'V_u': (['zf', 'yf', 'xf', 'mode'], du_modes),
            'V_v': (['zf', 'yf', 'xf', 'mode'], dv_modes),
            'V_w': (['zf', 'yf', 'xf', 'mode'], dw_modes),
            'eigvals': (['mode'], eigvals),
        }
    )
    V_ds = add_latlon(V_ds.assign_coords({'xf': diff.xf, 'yf': diff.yf, 'zf': diff.zf}))

    (V_ds.eigvals.cumsum()/V_ds.eigvals.sum()).plot(label=month)

    zindexarray = [0,10,20,50,100] #[0,2,10,15,20] #
    fig, axs = plt.subplots(5, len(zindexarray), figsize=(8*len(zindexarray), 20), subplot_kw={'projection': ccrs.PlateCarree()})

    modeindex = 0
    Thl_var = V_ds.V_Thl.isel(mode=modeindex) * V_ds.eigvals.isel(mode=modeindex)
    qt_var = V_ds.V_qt.isel(mode=modeindex) * V_ds.eigvals.isel(mode=modeindex)
    u_var = V_ds.V_u.isel(mode=modeindex) * V_ds.eigvals.isel(mode=modeindex)
    v_var = V_ds.V_v.isel(mode=modeindex) * V_ds.eigvals.isel(mode=modeindex)
    w_var = V_ds.V_w.isel(mode=modeindex) * V_ds.eigvals.isel(mode=modeindex)

    for i, zindex in enumerate(zindexarray):
        dThl_max = abs(Thl_var.isel(zf=zindex)).max().item()
        dqt_max = abs(qt_var.isel(zf=zindex)).max().item()*1000
        du_max = abs(u_var.isel(zf=zindex)).max().item()
        dv_max = abs(v_var.isel(zf=zindex)).max().item()
        dw_max = abs(w_var.isel(zf=zindex)).max().item()
        plot_map(Thl_var.isel(zf=zindex), axs[0, i], 'RdBu_r', f'Thl [K], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=-dThl_max, vmax=dThl_max)
        plot_map(qt_var.isel(zf=zindex)*1000, axs[1, i], 'RdBu', f'qt [g/kg], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=-dqt_max, vmax=dqt_max)
        plot_map(u_var.isel(zf=zindex), axs[2, i], 'RdBu_r', f'u [m/s], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=-du_max, vmax=du_max)
        plot_map(v_var.isel(zf=zindex), axs[3, i], 'RdBu_r', f'v [m/s], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=-dv_max, vmax=dv_max)
        plot_map(w_var.isel(zf=zindex), axs[4, i], 'RdBu_r', f'w [m/s], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=-dw_max, vmax=dw_max)
V_ds['Thl_clim'] = abs(ds_long.Thl).mean(dim='time')
V_ds['qt_clim'] = abs(ds_long.qt).mean(dim='time')
V_ds['u_clim'] = abs(ds_long.u).mean(dim='time')
V_ds['v_clim'] = abs(ds_long.v).mean(dim='time')
V_ds['w_clim'] = abs(ds_long.w).mean(dim='time')
save_file(V_ds, path, 'NMC_vecsvals.nc')
#%%
def generate_ensemble_perturbations(V, eigvals, k, n_members, template_ds):
    ensemble = []
    for _ in range(n_members):
        z = torch.randn(k)
        p = (V[:, :k] * eigvals[:k].sqrt()) @ z
        dThl = p[0:var_size].reshape(grid_shape).numpy()
        dqt = p[var_size:2*var_size].reshape(grid_shape).numpy()
        du = p[2*var_size:3*var_size].reshape(grid_shape).numpy()
        dv = p[3*var_size:4*var_size].reshape(grid_shape).numpy()
        dw = p[4*var_size:5*var_size].reshape(grid_shape).numpy()
        perturbed_ds = template_ds.copy(deep=True)
        perturbed_ds['dThl'] = (['zf', 'yf', 'xf'], dThl)
        perturbed_ds['dqt'] = (['zf', 'yf', 'xf'], dqt)
        perturbed_ds['du'] = (['zf', 'yf', 'xf'], du)
        perturbed_ds['dv'] = (['zf', 'yf', 'xf'], dv)
        perturbed_ds['dw'] = (['zf', 'yf', 'xf'], dw)
        ensemble.append(perturbed_ds)
    ensemble_ds = xr.concat(ensemble, dim='member')
    return ensemble_ds



# Build perturbations
k = 5  # Number of modes to retain
N_ensemble = 10  # Number of ensemble members

ensemble_ds = generate_ensemble_perturbations(V, eigvals, k, N_ensemble, template_ds)

# %% Plot ensemble perturbations horizontal slices
memberindex=1
zindexarray = [0,10,20,50,100]
# fig, axs = plt.subplots(2, len(zindexarray), figsize=(8*len(zindexarray), 10), subplot_kw={'projection': ccrs.PlateCarree()})
fig, axs = plt.subplots(5, len(zindexarray), figsize=(8*len(zindexarray), 20), subplot_kw={'projection': ccrs.PlateCarree()})
Thl_var = ensemble_ds.dThl.isel(member=memberindex)
qt_var = ensemble_ds.dqt.isel(member=memberindex)
u_var = ensemble_ds.du.isel(member=memberindex)
v_var = ensemble_ds.dv.isel(member=memberindex)
w_var = ensemble_ds.dw.isel(member=memberindex)
# Thl_var = V_ds.V_Thl.isel(mode=1)
# qt_var = V_ds.V_qt.isel(mode=1)

for i, zindex in enumerate(zindexarray):
        dThl_max = abs(Thl_var.isel(zf=zindex)).max().item()
        dqt_max = abs(qt_var.isel(zf=zindex)).max().item()*1000
        du_max = abs(u_var.isel(zf=zindex)).max().item()
        dv_max = abs(v_var.isel(zf=zindex)).max().item()
        dw_max = abs(w_var.isel(zf=zindex)).max().item()
        plot_map(Thl_var.isel(zf=zindex), axs[0, i], 'RdBu_r', f'Thl [K], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=-dThl_max, vmax=dThl_max)
        plot_map(qt_var.isel(zf=zindex)*1000, axs[1, i], 'RdBu', f'qt [g/kg], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=-dqt_max, vmax=dqt_max)
        plot_map(u_var.isel(zf=zindex), axs[2, i], 'RdBu_r', f'u [m/s], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=-du_max, vmax=du_max)
        plot_map(v_var.isel(zf=zindex), axs[3, i], 'RdBu_r', f'v [m/s], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=-dv_max, vmax=dv_max)
        plot_map(w_var.isel(zf=zindex), axs[4, i], 'RdBu_r', f'w [m/s], {int(diff.zf[zindex].values)} m', colorbar=True, vmin=-dw_max, vmax=dw_max)

# %% Plot ensemble perturbations vertical slices
memberindex=1
fig, axs = plt.subplots(2,2, figsize=(15, 15))
xindex = 50
yindex = 50
# Ensure symmetric color range around zero
dThl_max = abs(ensemble_ds.dThl).max().item()/2
dqt_max = abs(ensemble_ds.dqt).max().item()*1000/2

# dThl_max = abs(ensemble_ds.dThl.isel(zf=zindex, member=memberindex)).max().item()
# dqt_max = abs(ensemble_ds.dqt.isel(zf=zindex, member=memberindex)).max().item()*1000
cf_thl_1 = axs[0, 0].contourf(ensemble_ds.lat.isel(xf=xindex), ensemble_ds.zf,ensemble_ds.dThl.isel(xf=xindex, member=memberindex), cmap='RdBu_r', vmin=-dThl_max, vmax=dThl_max)
axs[0, 0].set_title(f'Thl [K], {int(diff.xf[xindex].values)} m')
cf_qt_1 = axs[1, 0].contourf(ensemble_ds.lat.isel(xf=xindex), ensemble_ds.zf,ensemble_ds.dqt.isel(xf=xindex, member=memberindex)*1000, cmap='RdBu_r', vmin=-dqt_max, vmax=dqt_max)
axs[1, 0].set_title(f'qt [g/kg], {int(diff.xf[xindex].values)} m')
axs[0, 1].contourf(ensemble_ds.lon.isel(yf=yindex), ensemble_ds.zf,ensemble_ds.dThl.isel(yf=yindex, member=memberindex), cmap='RdBu_r', vmin=-dThl_max, vmax=dThl_max)
axs[0, 1].set_title(f'Thl [K], {int(diff.yf[yindex].values)} m')
axs[1, 1].contourf(ensemble_ds.lon.isel(yf=yindex), ensemble_ds.zf,ensemble_ds.dqt.isel(yf=yindex, member=memberindex)*1000, cmap='RdBu_r', vmin=-dqt_max, vmax=dqt_max)
axs[1, 1].set_title(f'qt [g/kg], {int(diff.yf[yindex].values)} m')

# Add shared colorbars
cbar_thl = fig.colorbar(cf_thl_1, ax=axs[0, :], orientation='vertical', fraction=0.05, pad=0.08)
cbar_thl.set_label('Thl [K]')

cbar_qt = fig.colorbar(cf_qt_1, ax=axs[1, :], orientation='vertical', fraction=0.05, pad=0.08)
cbar_qt.set_label('qt [g/kg]')

fig.supylabel('Height [m]')
axs[1, 0].set_xlabel('Latitude')
axs[1, 1].set_xlabel('Longitude')


















#%%

### OT USED:
# %%
def perturb_NWP(NWP, N_ens, path, multiplier = 1):
    V_ds = xr.open_dataset('/home/marleen/013/NMC_runs/NMC_vecsvals.nc').drop(['lat', 'lon'])
    k = ((V_ds.eigvals.cumsum()/V_ds.eigvals.sum()) > 0.8).argmax().values # Modes that explain 80% of the variance        

    NWP_t = NWP #.sel(time=slice(mod_time-datetime.timedelta(seconds=3600), mod_time+datetime.timedelta(seconds=dt+3600))).copy(deep=True)
    NWP_t['Thl'] = NWP_t.T - T0 +g*NWP_t.z /c_p - L_v*NWP_t.ql/c_p - L_i*NWP_t.qi/c_p
    NWP_t['qt'] = NWP_t.qv + NWP_t.ql + NWP_t.qi
    # save_file(NWP_t, f'{path}', f'graspInNWP.{mod_time.hour}u_0.nc')

    V_interp = V_ds.interp(xf=NWP_t.x, yf=NWP_t.y, zf=NWP_t.z, method='nearest',kwargs={"fill_value": "extrapolate"} )

    for n in range(N_ens-1):
        weights = xr.DataArray(
            np.random.randn(k) * np.sqrt(V_interp.eigvals[:k]),  # still using NumPy for random, but just as input
            dims=['mode'],
            coords={'mode': V_interp.mode[:k]}
        )
        new_NWP = NWP_t.copy(deep=True)
        for var, nwpvar in zip(['Thl', 'qt', 'u', 'v', 'w'], ['T', 'qv', 'u', 'v', 'w']):
            if f'V_{var}' not in V_ds:
                raise ValueError(f"Variable {var} not found in V_ds. Available variables: {list(V_ds.data_vars)}")

            dvar = xr.dot(V_interp[f'V_{var}'].isel(mode=slice(0, k)), weights, dims='mode')
            dvar_w = multiplier * dvar * (abs(NWP_t[var].max(dim=['time', 'x', 'y'])) / V_interp[f'{var}_clim'].mean(dim=['x','y'])).clip(min=0, max=1)
            new_NWP[nwpvar] = new_NWP[nwpvar] + dvar_w

        new_NWP['qv'] = (new_NWP['qv']).clip(min=0)

        save_file(new_NWP, path, f'graspInNWP.00{n+1}.nc')