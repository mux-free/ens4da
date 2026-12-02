#%%
import numpy as np
import xarray as xr
import dask
import matplotlib.pyplot as plt
import subprocess 
from functions import *
from functions_atm import *
from functions_sat import *

import logging
import datetime
import time
from typing import Union, Iterable, List, Callable

# External modules
import xarray as xr
import numpy as np
import dask

# Internal modules
import sys
sys.path.insert(1, '/home/marleen/torch-assimilate')

# import pytassim
from pytassim.interface import LETKF
from pytassim.localization import GaspariCohn
from pytassim.obs_ops.base_ops import BaseOperator

logger = logging.getLogger(__name__)

rnd = np.random.RandomState(42)

#%% IMPORT DATA 

def load_and_preprocess(file_pattern, folder=path+'2024/', combine='nested', concat_dim='time', preprocess_func=None, rename_dict=None, cutoff=8):
    file_paths, _ = find_files_recursive(folder, file_pattern)
    file_paths.sort()
    ds = xr.open_mfdataset(file_paths, combine=combine, concat_dim=concat_dim, preprocess=preprocess_func, coords='minimal', join='override')
    if rename_dict:
        ds = ds.rename(rename_dict)
    for var in ds.data_vars:
    # Replace any usage of lbc_xf with xf as the coordinate for each variable
        if ("lbc_xf" in ds[var].coords):
            ds[var] = ds[var].swap_dims({"lbc_xf": "xf", "lbc_yf": "yf"})
    if ("lbc_yf" in ds.dims):
        ds = ds.isel(lbc_xf=slice(cutoff,len(ds.lbc_xf)-cutoff), lbc_yf=slice(cutoff,len(ds.lbc_yf)-cutoff))
    ds = ds.isel(xf=slice(cutoff,len(ds.xf)-cutoff), yf=slice(cutoff,len(ds.yf)-cutoff))
    if ("zf" in ds.dims):
        ds = ds.isel(zf=slice(None,len(ds.zf)-cutoff))
    return ds

def open_meso_rad(
        path: str,
        exp_str: str,
        concat_dim: Union[None, str] = 'ensemble',
    ) -> xr.Dataset:

    meso = load_and_preprocess(f'graspOutRestart.{exp_str}',folder=path, concat_dim=concat_dim)
    rad = load_and_preprocess(f'graspOutSimdata1.{exp_str}',folder=path, concat_dim=concat_dim)
    rad['radiance'] = xr.concat([rad.spectral_radiance_up_lw_toa.rename({'band_lw_1':'band'}), rad.spectral_radiance_up_sw_toa.rename({'band_sw_3':'band'})], dim='band')
    rad['radiance_clear'] = xr.concat([rad.spectral_radiance_up_lw_clear_toa.rename({'band_lw_0':'band'}), rad.spectral_radiance_up_sw_clear_toa.rename({'band_sw_2':'band'})], dim='band')
    rad = transform_coord(rad, xdim='xf', ydim='yf')

    meso['cot'] = meso.codl + meso.codi

    time_indices = np.arange(meso.Presf.values.shape[0])[:, None, None]
    cloudtop_index = len(meso.zf) - (meso['ql']>1e-5).isel(zf=slice(None,None,-1)).argmax(dim='zf') - 1

    ctp = meso.Presf.values[time_indices, cloudtop_index.values] /100

    meso['ctp'] = xr.where((cloudtop_index==len(meso.zf)-1) & (meso['ql'].isel(zf=len(meso.zf)-1) < 1e-5), np.nan, ctp)
    meso['liwp'] = meso.lwp + meso.iwp
    meso['xf'] = rad.xf; meso['yf'] = rad.yf
    meso = xr.merge([meso,rad[['radiance', 'radiance_clear']]])
    meso = calc_CSI_CBH_CTH(meso, location)

    rad_min = meso.radiance.min(dim=['xf', 'yf', 'time'])
    rad_max = meso.radiance.max(dim=['xf', 'yf', 'time'])

    # Normalize to [0, 1]
    meso['radiance_norm'] = (meso.radiance - rad_min) / (rad_max - rad_min)

    return meso

# %% 
def aspire(nml_dir: str, 
           nml_expnr: str = "000",
           container_image: str = "/home/marleen/aspkit-devel_13.5.0.sif", 
           verbose: int = 1) -> None:
    """
    Runs aspire within Singularity container.

    Args:
        nml_dir (str): Directory containing `graspIn.000.nml`.
        verbose (int, optional): Verbosity. Defaults to 1.
    """
    # Compose command to run aspire
    if verbose > 0: print(f"Running aspire: {nml_dir}/graspIn.{nml_expnr}.nml")
    
    singularity_exec_cmd = [
        "singularity", "exec", "--nv", container_image, "aspire", "--license-key", "H3KA-YX2Q-APEJ-YGAS", f"{nml_dir}/graspIn.{nml_expnr}.nml",
    ]
    # Run command (if verbose >= 2, print aspire to output/terminal)

    try:
        # Always capture output so that errors can be reported, but do not print if successful.
        subprocess.run([f'rm {nml_dir}/graspOut*.{nml_expnr.split("_")[0]}.nc'], shell=True)
        subprocess.run([f'rm {nml_dir}/graspOut*.{nml_expnr}.nc'], shell=True)
        subprocess.run(singularity_exec_cmd, check=True, cwd=nml_dir, capture_output=True)
    except subprocess.CalledProcessError as e:
        stdout = e.stdout.decode("utf-8") if e.stdout else ""
        stderr = e.stderr.decode("utf-8") if e.stderr else ""
        print(
            f"\n\nAspire command failed with return code {e.returncode}.\n"
            f"Standard output:\n{stdout}\n"
            f"Standard error:\n{stderr}"
        )
        raise

def cloudplot_3d(dsplot, case = '', vmax=None):
    liquid_water = dsplot.ql.transpose('xf','yf','zf')*1000
    ice_water = dsplot.qi.transpose('xf','yf','zf')*1000
    # Assuming `liquid_water` is an xarray DataArray with dimensions (x, y, z)

    # Define a threshold for the liquid water content to visualize the cloud
    threshold = 0.01  # Adjust based on your data

    # Create a 3D plot
    fig = plt.figure(figsize=(20, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Set the color of the plotting panes (inside the axes) to sky blue
    sky_blue = (0.5, 0.7, 1, 0.5)  # RGBA color for a sky-blue background with some transparency

    # Customize the background color of each pane inside the 3D plot
    ax.xaxis.set_pane_color(sky_blue)
    ax.yaxis.set_pane_color(sky_blue)
    ax.zaxis.set_pane_color('peru', alpha=0.5)

    lat_grid = dsplot.lat.expand_dims({'zf':dsplot.zf}).transpose('xf','yf','zf').values
    lon_grid = dsplot.lon.expand_dims({'zf':dsplot.zf}).transpose('xf','yf','zf').values
    z_grid = dsplot.zf.expand_dims({'xf':dsplot.xf, 'yf':dsplot.yf}).transpose('xf','yf','zf').values/1000

    # Plot the isosurface for the cloud based on the threshold
    # Only show points where liquid water content exceeds the threshold
    cloud = (liquid_water.values > threshold)
    icecloud = (ice_water.values > threshold)

    if vmax == None:
        vmax = max(liquid_water.max().values, ice_water.max().values)
    # Plot each point as a scatter point in 3D
    sc1 = ax.scatter(
    lon_grid[cloud], lat_grid[cloud], z_grid[cloud],
    c=liquid_water.values[cloud],      # Set cloud color to white
    alpha=0.3,      # Add transparency to make it look wispy
    s=10,            # Adjust point size for density
    vmin=0, vmax = vmax,
    cmap='Blues',
    edgecolors="none"  # No edge color for a soft cloud look
    )
    sc2 = ax.scatter(
        lon_grid[icecloud], lat_grid[icecloud], z_grid[icecloud],
        c=ice_water.values[icecloud],      # Set cloud color to white
        alpha=0.3,      # Add transparency to make it look wispy
        s=10,
        vmin=0, vmax = vmax,
        cmap='Reds',            # Adjust point size for density
        edgecolors="none"  # No edge color for a soft cloud look
    )

    # Add first colorbar for scatter plot 1
    cbar1 = fig.colorbar(sc1, ax=ax, orientation='horizontal', pad=0, shrink=0.3)  # Position on the left
    cbar1.set_label('Cloud water [g/kg]')

    # # Add second colorbar for scatter plot 2
    # cbar2 = fig.colorbar(sc2, ax=ax, orientation='horizontal', fraction=0.05, pad=0.15, shrink=0.5)  # Position on the right
    # cbar2.set_label('Ice [g/kg]')

    # Set the view to look from below
    ax.view_init(elev=10, azim=-45)  # Elevation -20 (below), Azimuth 30 (rotate left/right)

    # Customize the plot
    ax.set_xlabel("longitude", labelpad=15)
    ax.set_ylabel("latitude", labelpad=15)
    ax.set_zlabel("Z [km]", labelpad=15)

    ax.set_xlim([lon_grid.min(), lon_grid.max()])
    ax.set_ylim([lat_grid.min(), lat_grid.max()])
    ax.set_zlim([z_grid.min(), z_grid.max()])           

    return fig, ax

def distance_func_3d(x_grid, y_grid):
    # Dimensions (time, grid)
    # Select only grid information for distance estimation
    print(x_grid)
    print(y_grid)


    tuples1 = np.array(x_grid.tolist())
    tuples2 = y_grid.values[:,np.array([0,2,3])]
    print('x:', tuples1)
    print('y:', tuples2)
    dist = np.linalg.norm(tuples1 - tuples2, axis=1)
    
    # dist = np.abs(x_grid[1]-y_grid["obs_grid_1"].values)
    return dist

def distance_func_1d(x_grid, y_grid):
    # Dimensions (time, grid)
    # Select only grid information for distance estimation
    print(x_grid)
    print(y_grid)


    tuples1 = np.array(x_grid.tolist())
    tuples2 = y_grid.values #[:,np.array([1])]
    print('x:', tuples1)
    print('y:', tuples2)
    dist = np.linalg.norm(tuples1 - tuples2, axis=1)
    
    # dist = np.abs(x_grid[1]-y_grid["obs_grid_1"].values)
    return dist


class IdentityOperator(BaseOperator):
    def __init__(self, obs_grid, var_name):
        super().__init__(len_grid=len(obs_grid.values))
        self._obs_grid = obs_grid.values
        self._var_name = var_name

    @property
    def obs_grid(self):
        return self._obs_grid
    @property
    def var_name(self):
        return self._var_name

    def obs_op(self, in_array, *args, **kwargs):
        if 'var_name' in in_array.dims:
            in_array = in_array.sel(var_name=self.var_name)
        obs_state = in_array.sel(grid=self.obs_grid)
        return obs_state

def get_state_data(dataset=None, len_grid=10000, ens_size=50):
    if dataset is None:
        grid_range = np.arange(len_grid)
        ens_range = np.arange(ens_size)
        data = rnd.normal(size=(1, 1, ens_size, len_grid))
    else:
        ens_range = dataset.ensemble.values
        grid_range = dataset.indexes["grid"]
        data = dataset.values.reshape(1,1,len(ens_range), len(grid_range))
    state_array = xr.DataArray(
        data=data,
        coords={
            'var_name': ['x', ],
            'time': [datetime.datetime(1992, 12, 25, 8), ],
            'ensemble': ens_range,
            'grid': grid_range
        },
        dims=['var_name', 'time', 'ensemble', 'grid']
    )
    return state_array

def get_truth(truthdataset=None, len_grid=10000):
    if truthdataset is None:
        data = rnd.normal(size=(1, len_grid))
        grid_range = np.arange(len_grid)
    else:
        grid_range = truthdataset.indexes["grid"]
        data = truthdataset.values.reshape(1,len(grid_range))
    truth = xr.DataArray(
        data,
        coords={
            'time': [datetime.datetime(1992, 12, 25, 8), ],
            'grid': grid_range
        },
        dims=['time', 'grid']
    )
    return truth

def get_obs_data(truth: xr.DataArray, nr_obs=1000, R_scale=10, seed=42):
    np.random.seed(seed)
    if nr_obs is None:
        nr_obs = truth.grid.shape[0]
    grid_range = np.random.choice(truth.indexes["grid"], size=nr_obs, replace=False)
    obs_data = truth.sel(grid=grid_range).sortby(truth.grid)
    obs_data = obs_data.rename({"grid": "obs_grid_1"})
    obs_cov = xr.DataArray(
        data=[obs_data.mean().values/R_scale, ] * nr_obs,
        coords={
            'obs_grid_1': obs_data.indexes["obs_grid_1"]
        },
        dims=['obs_grid_1']
    )
    observations = xr.Dataset(
        {
            'observations': obs_data,
            'covariance': obs_cov
        }
    )
    return observations

def run_letkf(back_state, observations, pseudo_state = None, loc_radius=20, num_workers=1, gpu=True):
    len_grid = back_state.grid.shape[0]
    
    for o, obs_state in enumerate(observations):
        obs_operator = IdentityOperator(obs_grid=obs_state['obs_grid_1'], var_name=obs_state['var_name'].values)
        obs_state.obs.operator = obs_operator
        observations[o] = obs_state

    localization = GaspariCohn(length_scale=loc_radius, dist_func=distance_func_1d)
    letkf = LETKF(localization=localization, inf_factor=1, gpu=gpu)
    
    logging.basicConfig(level=logging.INFO)
    start_time = time.time()
    # client = Client()
    with dask.config.set(num_workers=num_workers):
        analysis = letkf.assimilate(back_state, observations, pseudo_state)
        # analysis = analysis.persist().compute()

    duration = time.time() - start_time
    logger.info(f'Assimilation duration: {duration:.2f} s')

    # Compute RMSE
    # bg_rmse = np.sqrt(((pseudo_state.mean("ensemble") - obs_state) ** 2).mean())
    # ana_rmse = np.sqrt(((analysis.mean("ensemble") - obs_state) ** 2).mean())

    # logger.info(f"Background RMSE: {bg_rmse.values:.4f}")
    # logger.info(f"Analysis RMSE: {ana_rmse.values:.4f}")

    return analysis

#%%
class MesoProcessor:
    def __init__(self, coarse_hor: int = 1, coarse_vert: int = 1):
        self.coarse_hor = coarse_hor
        self.coarse_vert = coarse_vert

    def preprocess(self, meso_ds: xr.Dataset, assim_vars: Iterable[str], grid_dims: Iterable[str]) -> xr.DataArray:
        avail_vars, not_avail_vars = self._filter_variables(meso_ds, assim_vars)
        if not_avail_vars:
            logger.warning(f"Following variables are not found! {', '.join(not_avail_vars)}")
        
        assim_ds = meso_ds[avail_vars]
        coarse_ds = self._coarsen_data(assim_ds)
        prepared_data = self._reshape_and_stack(coarse_ds, avail_vars, grid_dims, meso_ds)
        return prepared_data

    def postprocess(self, prepared_data: xr.DataArray, original_ds: xr.Dataset, grid_dims: Iterable[str]) -> xr.Dataset:
        try:
            unstacked_data = prepared_data.unstack('grid')
        except:
            unstacked_data = prepared_data
        if 'ensemble' in unstacked_data.dims and unstacked_data.sizes['ensemble'] == 1:
            unstacked_data = unstacked_data.squeeze(dim='ensemble', drop=True)
        
        restored_vars = self._restore_variables(unstacked_data, original_ds, grid_dims)
        restored_ds = xr.Dataset(restored_vars)

        return self._interpolate_data(restored_ds, original_ds)


    def _filter_variables(self, ds: xr.Dataset, assim_vars: Iterable[str]):
        avail_vars = [var for var in assim_vars if var in ds.data_vars]
        not_avail_vars = list(set(assim_vars) - set(avail_vars))
        return avail_vars, not_avail_vars

    def _coarsen_data(self, ds: xr.Dataset) -> xr.Dataset:
        isel_dict = {}
        for dim, factor in zip(["xf", "yf", "zf"], [self.coarse_hor, self.coarse_hor, self.coarse_vert]):
            if dim in ds.dims:
                idx = np.r_[0: ds[dim].size-1: factor, ds[dim].size-1]
                isel_dict[dim] = idx
        return ds.isel(**isel_dict)

    def _reshape_and_stack(self, ds: xr.Dataset, avail_vars: Iterable[str], grid_dims: Iterable[str], meso_ds: xr.Dataset) -> xr.DataArray:
        expanded_vars = []
        for var in avail_vars:
            if 'time' not in ds[var].dims:
                ds[var] = ds[var].expand_dims({'time': meso_ds.time})
            stack_dims = list(set(ds[var].dims) - set(grid_dims) - {'time', 'ensemble'})
            if stack_dims:
                stacked_var = ds[var].stack(obs_dim=stack_dims)
                for h in stacked_var['obs_dim'].values:
                    new_var_name = f"{var}_{int(np.round(h))}"
                    expanded_vars.append(stacked_var.sel(obs_dim=h).reset_coords(drop=True).assign_coords(var_name=new_var_name))
            else:
                expanded_vars.append(ds[var].reset_coords(drop=True).assign_coords(var_name=var))
        unified_data = xr.concat(expanded_vars, dim='var_name')
        stacked_data = unified_data.stack(grid=grid_dims) if len(grid_dims) > 1 else unified_data.rename({grid_dims[0]: 'grid'})
        if 'ensemble' not in stacked_data.dims:
            stacked_data = stacked_data.expand_dims(dim='ensemble')
        if 'ensemble' in stacked_data.dims and 'ensemble' not in stacked_data.coords:
            stacked_data = stacked_data.assign_coords(ensemble=np.arange(stacked_data.sizes['ensemble']))
        transpose_dims = [d for d in ['var_name', 'time', 'ensemble', 'grid'] if d in stacked_data.dims]
        return stacked_data.transpose(*transpose_dims)

    # def _restore_variables(self, unstacked_data: xr.DataArray):
    #     var_names = unstacked_data['var_name'].values
    #     restored_vars = {}
    #     for var in np.unique([v.split('_')[0] for v in var_names]):
    #         matching_vars = [v for v in var_names if v.startswith(var)]
    #         if len(matching_vars) > 1:
    #             var_data = [unstacked_data.sel(var_name=v) for v in matching_vars]
    #             heights = [int(v.split('_')[-1]) for v in matching_vars]
    #             restored_vars[var] = xr.concat(var_data, dim='zf').assign_coords(zf=heights).drop('var_name')
    #         else:
    #             restored_vars[var] = unstacked_data.sel(var_name=var)
    #     return restored_vars
    
    def _restore_variables(self, unstacked_data: xr.DataArray, original_ds: xr.Dataset, grid_dims: Iterable[str]):
        var_names = unstacked_data['var_name'].values
        restored_vars = {}
        
        for var in np.unique([v.rsplit('_', 1)[0] for v in var_names]):
            matching_vars = [v for v in var_names if v.startswith(var + '_')]
            
            if len(matching_vars) > 1:
                var_data = []
                coord_name = (list(set(original_ds[var].dims) - set(grid_dims) - {'time', 'ensemble'}))[0]

                for v in matching_vars:
                    coord_value = v.rsplit('_', 1)[-1]
                    
                    if coord_name:
                        coord_values = original_ds[coord_name]
                        var_data.append(unstacked_data.sel(var_name=v).assign_coords({coord_name: coord_values.sel({coord_name:float(coord_value)}, method='nearest')}))
                    else:
                        var_data.append(unstacked_data.sel(var_name=v))
                
                restored_vars[var] = xr.concat(var_data, dim=coord_name).drop('var_name')
            else:
                restored_vars[var] = unstacked_data.sel(var_name=var)
        
        return restored_vars

    def _interpolate_data(self, restored_ds: xr.Dataset, original_ds: xr.Dataset) -> xr.Dataset:
        interp_dims, sel_dims = {}, {}
        posterior = original_ds.copy()
        for dim in ["xf", "yf", "zf"]:
            if dim in restored_ds.dims:
                if original_ds[dim].size == 1:
                    sel_dims[dim] = original_ds[dim]
                else:
                    interp_dims[dim] = original_ds[dim]
        
        interp_ds = restored_ds.sel(**sel_dims, method='nearest')
        interp_ds = interp_ds.interp(**interp_dims, method='linear', kwargs={"fill_value": "extrapolate"})
        return xr.merge([restored_ds, posterior], compat='override')

def preprocess_meso(
        meso_ds: xr.Dataset,
        assim_vars: Iterable[str],
        grid_dims: Iterable[str],
        coarse_hor: int = 1,
        coarse_vert: int = 1,
) -> xr.DataArray:
    """
    This function can be used to pre-process meso ASPIRE data. There are different
    pre-processing steps included:

    1. Select variables to assimilate with `assim_vars`
    2. Stack horizontal and vertical grid to one single dimension
    3. Transpose dimensions such that the resulting state array is valid

    Parameters
    ----------
    cosmo_ds : :py:class:`xarray.Dataset`
        From this COSMO dataset selected variables are extracted and this
        dataset is converted into a :py:class:`xarray.DataArray`. This dataset
        needs `vcoord` as data variable to determine the vertical coordinates of
        COSMO.
    assim_vars : iterable(str)
        These variables are included in the resulting and prepared array. If a
        variable cannot be found within the data, a warning will be raised.
    grid_dims : iterable(str)
        These dimensions are stacked into one grid. 
    coarse_hor : int
        The factor by which the horizontal grid is coarsened
    coarse_vert : int
        The factor by which the vertical grid is coarsened
    Returns
    -------
    prepared_data : :py:class:`xarray.DataArray`
        This array is prepared such that it could be assimilate by any
        assimilation algorithm within this package. The vertical grid is unified
        and stack together with the horizontal grid. The dataset with the
        selected variables is converted into this array, where 'var_name'
        indicates the variable axis.
    """
    avail_vars = [var for var in assim_vars if var in meso_ds.data_vars]
    not_avail_vars = list(set(assim_vars) - set(avail_vars))
    if not_avail_vars:
        logger.warning('Following variables are not found! {0:s}'.format(
            ', '.join(not_avail_vars)
        ))


    assim_ds = meso_ds[avail_vars]
    # Initialize selection dictionary
    isel_dict = {}

    # Check if each dimension exists before applying subsampling
    if "xf" in assim_ds.dims:
        xf_idx = np.r_[0 : assim_ds.xf.size-1 : coarse_hor, assim_ds.xf.size-1]
        isel_dict["xf"] = xf_idx

    if "yf" in assim_ds.dims:
        yf_idx = np.r_[0 : assim_ds.yf.size-1 : coarse_hor, assim_ds.yf.size-1]
        isel_dict["yf"] = yf_idx

    if "zf" in assim_ds.dims:
        zf_idx = np.r_[0 : assim_ds.zf.size-1 : coarse_vert, assim_ds.zf.size-1]
        isel_dict["zf"] = zf_idx

    # Apply isel only to existing dimensions
    coarse_ds = assim_ds.isel(**isel_dict)

    # Extract height levels if they exist and create new variable names
    expanded_vars = []
    for var in avail_vars:
        if 'time' not in coarse_ds[var].dims:
            coarse_ds[var] = coarse_ds[var].expand_dims({'time':meso_ds.time})
        stack_dims = list(set(coarse_ds[var].dims) - set(grid_dims) - set(['time', 'ensemble']))
        if len(stack_dims) > 0:
            stacked_var = (coarse_ds[var].stack(obs_dim = stack_dims))
            for h in stacked_var['obs_dim'].values:
                new_var_name = f"{var}_{int(np.round(h))}"
                expanded_vars.append(stacked_var.sel(obs_dim=h).reset_coords(drop=True).assign_coords(var_name=new_var_name))
        else:
            expanded_vars.append(coarse_ds[var].reset_coords(drop=True).assign_coords(var_name=var))
        
    unified_data = xr.concat(expanded_vars, dim='var_name')
    if len(grid_dims) == 1:
        stacked_data = unified_data.rename({grid_dims[0]:'grid'})
    else:
        stacked_data = unified_data.stack(grid=grid_dims)
    if 'ensemble' not in stacked_data.dims:
        stacked_data = stacked_data.expand_dims(dim='ensemble')
    if 'ensemble' in stacked_data.dims and 'ensemble' not in stacked_data.coords:
        stacked_data = stacked_data.assign_coords(ensemble=np.arange(stacked_data.sizes['ensemble']))
    transpose_dims = ['var_name', 'time', 'ensemble', 'grid']
    transpose_dims = [d for d in transpose_dims if d in stacked_data.dims]
    prepared_data = stacked_data.transpose(*transpose_dims)

    return prepared_data

def postprocess_meso(
        prepared_data: xr.DataArray,
        original_ds: xr.Dataset,
) -> xr.Dataset:
    """
    Reverse the transformations applied by preprocess_meso to restore the original dataset structure.

    Parameters
    ----------
    prepared_data : :py:class:`xarray.DataArray`
        The processed data that needs to be converted back into its original dataset structure.
    original_dims : iterable(str)
        The original dimensions before stacking, used to unstack the grid.
    height_levels : :py:class:`xarray.DataArray`
        The height levels associated with the original dataset.
    coarse_hor : int
        The factor by which the horizontal grid was coarsened.
    coarse_vert : int
        The factor by which the vertical grid was coarsened.

    Returns
    -------
    restored_ds : :py:class:`xarray.Dataset`
        The dataset with its original structure restored.
    """
    # Unstack grid back into original dimensions
    unstacked_data = prepared_data.unstack("grid")
    
    # If 'ensemble' was artificially added, remove it if it has size 1
    if 'ensemble' in unstacked_data.dims and unstacked_data.sizes['ensemble'] == 1:
        unstacked_data = unstacked_data.squeeze(dim='ensemble', drop=True)
    
    # Separate variables by height levels if needed
    var_names = unstacked_data['var_name'].values
    restored_vars = {}
    
    for var in np.unique([v.split('_')[0] for v in var_names]):
        matching_vars = [v for v in var_names if v.startswith(var)]
        
        if len(matching_vars) > 0:
            # Variables with different height levels, reconstruct them
            var_data = []
            heights = []
            for v in matching_vars:
                height = int(v.split('_')[-1])  # Extract height from name
                heights.append(height)
                var_data.append(unstacked_data.sel(var_name=v))
            
            restored_vars[var] = xr.concat(var_data, dim='zf').assign_coords(zf=heights).drop('var_name')
        # else:
        #     restored_vars[var] = unstacked_data.sel(var_name=var)
    
    # Combine variables into a dataset
    restored_ds = xr.Dataset(restored_vars)
    
    # Restore coarse-graining if applied
    interp_dims = {}
    sel_dims = {}
    posterior = original_ds.copy()
    for dim in ["xf", "yf", "zf"]:
        if original_ds[dim].size == 1:
            sel_dims[dim] = original_ds[dim]  # Use .sel() for single-coordinate dims
        else:
            interp_dims[dim] = original_ds[dim]  # Use .interp() otherwise
            interp_method = 'linear'

    # Apply selection for single-coordinate dims
    interp_ds = restored_ds.sel(**sel_dims, method='nearest')

    # Apply interpolation for remaining dims
    interp_ds = interp_ds.interp(**interp_dims, method=interp_method, kwargs={"fill_value": "extrapolate"})

    for var in restored_ds.data_vars:
        posterior[var] = ((interp_ds[var].isel(time=0).dims), interp_ds[var].isel(time=0).values)

    return posterior


#%% Test set
if __name__ == "__main__":
    len_grid=100
    nr_obs=100
    ens_size=50
    loc_radius=2
    num_workers=1
    covscale=100

    truth = get_truth(None, len_grid)
    back_state = get_state_data(None,len_grid, ens_size)
    pseudo_state = back_state.copy(deep=True) #get_state_data(None,len_grid, ens_size)
    obs_state = get_obs_data(truth, nr_obs, covscale)
    obs_state['var_name'] = 'x'
    observations = [obs_state]

    len_grid = back_state.grid.shape[0]
    
    for o, obs_state in enumerate(observations):
        obs_operator = IdentityOperator(obs_grid=obs_state['obs_grid_1'], var_name=obs_state['var_name'].values)
        obs_state.obs.operator = obs_operator
        observations[o] = obs_state

    localization = GaspariCohn(length_scale=loc_radius, dist_func=distance_func_1d)
    letkf = LETKF(localization=localization, inf_factor=1, gpu=True)
    
    logging.basicConfig(level=logging.INFO)
    start_time = time.time()

    analysis = letkf.assimilate(back_state, observations, pseudo_state)
    try:
        analysis = analysis.sel(ensemble=0).compute()
    except:
        analysis = analysis.sel(ensemble=0).compute()
    duration = time.time() - start_time
    logger.info(f'Assimilation duration: {duration:.2f} s')
    scatter(truth, back_state.isel(var_name=0, ensemble=0), title='Prior')
    scatter(truth, analysis.isel(var_name=0), title='Posterior')
# %%
