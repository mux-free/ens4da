
import numpy as np
import xarray as xr
import glob
import torch
from pathlib import Path
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

import sys
sys.path.append("/home/maxf/projects/REFORM/src/utils")
import util



def pca_svd(
    X: torch.Tensor,
    var_threshold: float = 0.8,
    center: bool = True,
    dtype: torch.dtype = torch.float32,
):
    """
    Perform multivariate EOF/PCA using SVD on the anomaly matrix X.

    Parameters
    ----------
    X : torch.Tensor
        Data matrix of shape (N_samples, D_state). Rows = samples, columns = stacked state.
        Should already be z-scaled per variable; can optionally be centered here.
    var_threshold : float
        Cumulative explained-variance threshold to choose number of modes k.
    center : bool
        If True, remove the column-wise mean from X before SVD.
    dtype : torch.dtype, optional
        Floating dtype to use internally (float64 recommended).

    Returns
    -------
    eigvals : (N,)
        Eigenvalues of the covariance matrix (variances along EOFs).
    var_exp : (N,)
        Fraction of variance explained by each EOF.
    cum_var_exp : (N,)
        Cumulative explained variance.
    U_k : (N_samples, k)
        Left singular vectors (PCs / temporal patterns) for the retained modes.
    S_k : (k,)
        Singular values corresponding to the retained modes.
    V_k : (D_state, k) tensor
        Right singular vectors (EOFs / spatial patterns) for the retained modes.
    """

    # Cast to chosen dtype
    X = X.to(dtype)

    N, D = X.shape

    # --- 1) Center (in case caller didn't do it already)
    if center:
        X = X - X.mean(dim=0, keepdim=True)

    # --- 2) Direct SVD of X (economic)
    U, S, Vt = torch.linalg.svd(X, full_matrices=False)

    # --- 3) Eigenvalues of covariance B = X^T X / (N-1)
    eigvals = (S**2) / (N-1)

    # --- 4) Explained variance diagnostics
    total_var = eigvals.sum()
    var_exp   = eigvals / total_var
    cum_var_exp = torch.cumsum(var_exp, dim=0)

    # --- 5) Choose k from cumulative variance threshold
    # first index where cum_var_exp >= var_threshold
    idx = (cum_var_exp >= var_threshold).nonzero(as_tuple=True)[0][0]
    k = int(idx.item() + 1)  # +1 because index 0 = first mode

    # 6) Truncate to k modes
    U_k = U[:, :k]          # (N, k)   PCs / temporal EOFs
    S_k = S[:k]             # (k,)     singular values
    V_k = Vt[:k, :].T       # (D, k)   EOFs / spatial modes

    return dict(eigenvals=eigvals, 
                var_explained=var_exp, 
                cum_var_exp=cum_var_exp, 
                U_k=U_k, 
                S_k=S_k, 
                V_k=V_k
                )




def pca_snapshots(
    X: torch.Tensor,
    var_threshold: float = 0.8,
    center: bool = True,
    dtype: torch.dtype = torch.float64,
):
    """
    Multivariate EOF/PCA using the 'method of snapshots' (sample-space covariance).

    Parameters
    ----------
    X : torch.Tensor
        Data matrix of shape (N_samples, D_state). Rows = samples (time),
        columns = stacked state (all vars, all grid points), already z-scaled.
    var_threshold : float, optional
        Cumulative explained-variance threshold to choose number of modes k.
    center : bool, optional
        If True, remove the column-wise mean from X before forming covariance.
    dtype : torch.dtype, optional
        Internal floating dtype (float64 recommended).

    Returns
    -------
    eigvals : (N,) tensor
        Eigenvalues of the covariance in feature space (variances along EOFs).
    var_exp : (N,) tensor
        Fraction of total variance explained by each EOF.
    cum_var_exp : (N,) tensor
        Cumulative explained variance.
    U_k : (N_samples, k) tensor
        Temporal EOFs (left singular vectors / PCs).
    S_k : (k,) tensor
        Singular values of X corresponding to retained modes.
    V_k : (D_state, k) tensor
        Spatial EOFs (right singular vectors) in z-scaled units.
    """

    X = X.to(dtype)
    N, D = X.shape

    # --- 1) Center in feature space
    if center:
        X = X - X.mean(dim=0, keepdim=True)

    # --- 2) Small covariance in sample space
    B_small = (X @ X.T) / (N - 1)

    # --- 3) Eigen-decomposition (B_small is symmetric)
    eigvals_unsorted, U = torch.linalg.eigh(B_small)  # ascending by default
    # sort in descending order
    idx = torch.argsort(eigvals_unsorted, descending=True)
    eigvals = eigvals_unsorted[idx]
    U = U[:, idx]   # (N, N)

    # --- 4) Explained variance
    total_var = eigvals.sum()
    var_exp = eigvals / total_var
    cum_var_exp = torch.cumsum(var_exp, dim=0)

    # --- 5) Determine k from variance threshold    # first index where cum_var_exp >= threshold
    idx_k = (cum_var_exp >= var_threshold).nonzero(as_tuple=True)[0][0]
    k = int(idx_k.item()+1) 

    # --- 6) Truncate
    eigvals_k = eigvals[:k]     # (k,)
    U_k = U[:, :k]              # (N, k) temporal patterns

    # --- Singular values S_i of X: S_i^2 = (N-1) * eigvals_i
    S_k = torch.sqrt(torch.clamp(eigvals_k * (N-1), min=0.0))  # (k,)

    # --- 7) Spatial EOFs in feature space (z-scaled)
    V_k = (X.T @ U_k) / S_k.unsqueeze(0)   # (D, k)

    return dict(eigenvals=eigvals, 
                var_explained=var_exp, 
                cum_var_exp=cum_var_exp, 
                U_k=U_k, 
                S_k=S_k, 
                V_k=V_k
                )




def eof_modes_to_xarray(
    V_k: torch.Tensor,
    eigvals: torch.Tensor,
    zscale_std: dict,
    nz: int, ny: int, nx: int,
    zf: np.ndarray, yf: np.ndarray, xf: np.ndarray,
    var_names = ("Thl", "qt", "u", "v"),
):
    """
    Reshape stacked EOFs into 3D fields per variable and build an xarray Dataset.

    Parameters
    ----------
    V_k : (D_state, k) tensor   Spatial EOFs in z-scaled units.
    eigvals : (>=k,)   tensor   Eigenvalues (variances) corresponding to each EOF in z-space.
    zscale_std : dict   Mapping from var_name -> std used in z-scaling, e.g. {"Thl": std_thl, ...}.
    nz, ny, nx : Grid dimensions in z, y, x.
    zf, yf, xf : Coordinates for the zf, yf, xf dimensions.
    var_names  : tuple  Order of variables in the stacked state vector.

    Returns
    -------
    ds : xarray.Dataset
        Dataset with EOFs per variable and eigenvalues, coords (zf,yf,xf,mode).
    """

    V_k_np = V_k.detach().cpu().numpy()      # (D_state, k)
    eigvals_np = eigvals.detach().cpu().numpy()
    k = V_k_np.shape[1]

    var_size = nz * ny * nx
    assert len(var_names) * var_size == V_k_np.shape[0], "State dimension mismatch"

    # 1-sigma amplitude per mode
    amp = np.sqrt(eigvals_np[:k])  # (k,)


    data_vars = {}
    for i, vname in enumerate(var_names):
        start = i * var_size
        end   = (i + 1) * var_size
        block = V_k_np[start:end, :]               # (var_size, k)
        block = block.reshape(nz, ny, nx, k)       # (nz, ny, nx, k)

        # Scale to phyiscal perturbation fields (correct unit with respective std)
        std = zscale_std[vname]               # scalar
        block = block * std * amp[np.newaxis, np.newaxis, np.newaxis, :]
        
        data_vars[vname] = (["zf","yf","xf","mode"], block)

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={"zf":zf, "yf":yf, "xf":xf, "mode": np.arange(k)},
    )
    ds["eigvals"] = ("mode", eigvals_np[:k])

    return ds



# savepath="/home/maxf/projects/REFORM/src/ensemble4da/ensgen_methods/nmc_method/nmc_output"
def save_pca(outpath, outdict, ds_eof, ds_template=None):
    """ Save tensors as numpy.ndarrays """
    ds_eof.to_netcdf(f"{outpath}/NMC_eof.nc")
    # Save each tensor
    for key, tensor in outdict.items():
        # Ensure tensor is on CPU
        if isinstance(tensor, torch.Tensor):
            arr = tensor.detach().cpu().numpy()
        else:
            arr = np.array(tensor)
        # Save as numpy array
        np.save(f"{outpath}/{key}.npy", arr)
        
    if ds_template:
        ds_template.to_netcdf(f"{outpath}/ds_template.nc")


def load_preprocess_files(file_list, concat_dim="time", combine="nested"):
    """ LOAD NetCDF files based on list of .nc files """
    def _preprocess_drop_dofdif(ds: xr.Dataset) -> xr.Dataset:
        # Drop as data variable (if present)
        ds = ds.drop_vars(['dofdif'], errors='ignore')
        # Drop as coordinate (if someone saved it as a coord)
        if 'dofdif' in ds.coords:
            ds = ds.reset_coords('dofdif', drop=True)
        # Drop as dimension (this also drops any variables that depend on it)
        if 'dofdif' in ds.dims:
            ds = ds.drop_dims('dofdif')
        return ds
    # --- 1) Load datasets
    # Safer/more automatic combine (no need to pass concat_dim):
    ds = xr.open_mfdataset(
        file_list, combine=combine, concat_dim=concat_dim,
        preprocess=_preprocess_drop_dofdif,
        data_vars='minimal', coords='minimal', compat='override')
    # --- 2) Porcessing steps -> Sort by time and Unstagger U and V wind component
    ds = ds.sortby(ds[concat_dim])
    ds = util.unstagger_u_v(ds, xfoffset=0, yfoffset=0)
    return ds


def stack_and_zscale(da, stack_grid=("zf","yf","xf")):
    # --- 1) Get scaling factors (time anomalies at each grid point + std per variable over time and space)
    mean, std = da.mean(dim="time"), da.std()
    # --- 2) Scale perturbations
    da_scaled = (da - mean) / std
    zscale_factors = dict(mean=mean.values, std=std.values)
    # --- 3) Stack values
    X_var = da_scaled.stack(grid=stack_grid).transpose("time", "grid").values
    return X_var, zscale_factors


def create_datelist(start:str, end:str, delta:int) -> list:
    
    # ---  Create list of all dates of interest
    start_date = datetime.strptime(start, "%Y%m%d%H")   
    end_date   = datetime.strptime(end, "%Y%m%d%H")
    day_step   = timedelta(days=delta)
    dates   = []

    current = start_date
    while current <= end_date: 
        dates.append(current.strftime("%Y/%m/%d/%H"))
        current += day_step

    return dates



def main(include_2024=True, pca_method="snapshot"):

    if pca_method=="svd":
        pca_method="svd"
    elif pca_method=="snapshot":
        pca_method="covariance_snapshot"
    else:
        raise ValueError(f"pca_method '{pca_method}' not found!!!")

    #------------------------------------------------------------------------
    ## --- 1) LOAD DATA
    sim_path = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/nmc_method/runs"

    datelist_2025 = create_datelist(start="2025010100", end="2025083100", delta=6)
    if include_2024:
        print("Include 2024 data")
        datelist_2024 = create_datelist(start="2024090400", end="2024123100", delta=6)
        datelist = datelist_2025 + datelist_2024
    else:
        datelist = datelist_2025

    # Dates to skip  --> SIMULATION CRASHED
    skip_list = [
        "2025/03/20/00",
        "2025/05/01/00",
        "2025/05/13/00",
    ]

    # Retireve a list of all files
    files_long, files_short = [], []
    for date in datelist:
        # Skip dates that didn't run properly
        if date in skip_list:
            print(f"Skip date {date}")
            continue
        # Get Pattern to files
        pattern_short = f"{sim_path}/{date[0:4]}/{date}/graspOutSimdata.short*.nc"
        pattern_long  = f"{sim_path}/{date[0:4]}/{date}/graspOutSimdata.000.nc"
        # Retireve files
        file_short = sorted(glob.glob(pattern_short, recursive=True))
        file_long  = sorted(glob.glob(pattern_long, recursive=True))
        
        files_short.extend(file_short)
        files_long.extend(file_long)

    # Load and process files
    ds_long  = load_preprocess_files(files_long, concat_dim="time")
    ds_short = load_preprocess_files(files_short, concat_dim="time")
    ds_long["time"]  = ds_long["time"].dt.round("min")
    ds_short["time"] = ds_short["time"].dt.round("min")
    #------------------------------------------------------------------------


    #------------------------------------------------------------------------
    ## --- 2) NMC -- computing fastest growing modes
    ZTOP = 3000 # m
    diff = ds_short - ds_long
    diff = diff.sel(zf=slice(None,ZTOP))

    # Normalize data (each variable)!!
    print("Stack and scale fields")
    diff_Thl, zscale_thl = stack_and_zscale(diff["Thl"], stack_grid=["zf","yf","xf"])
    diff_qt, zscale_qt   = stack_and_zscale(diff["qt"],  stack_grid=["zf","yf","xf"])
    diff_u, zscale_u     = stack_and_zscale(diff["u"],   stack_grid=["zf","yf","xf"])
    diff_v, zscale_v     = stack_and_zscale(diff["v"],   stack_grid=["zf","yf","xf"])

    # Create Big prediction-pertrubation matrix of shape [times x states*vars --> e.g. 180 x 5*10^6]
    X = torch.from_numpy(np.hstack([diff_Thl, diff_qt, diff_u, diff_v])).to(torch.float32)

    # 3d field Parameters
    nz, ny, nx = diff.zf.size, diff.yf.size, diff.xf.size
    zscale_std = {
        "Thl": zscale_thl["std"],
        "qt":  zscale_qt["std"],
        "u":   zscale_u["std"],
        "v":   zscale_v["std"],
    }

    print(f"PCA is calcualted via {pca_method}")
    if pca_method=="svd":
        outdict = pca_svd(X, var_threshold=0.8, center=True, dtype=torch.float32)
        ds_eof = eof_modes_to_xarray(
            V_k=outdict["V_k"], eigvals=outdict["eigenvals"],
            nz=nz,ny=ny,nx=nx,zscale_std=zscale_std,
            zf=diff.zf.values, yf=diff.yf.values, xf=diff.xf.values,
            var_names = ("Thl", "qt", "u", "v"),
            )
    elif pca_method=="covariance_snapshot":
        outdict = pca_snapshots(X, var_threshold=0.8, center=True, dtype=torch.float32)
        ds_eof = eof_modes_to_xarray(
            V_k=outdict["V_k"], eigvals=outdict["eigenvals"],
            nz=nz,ny=ny,nx=nx,zscale_std=zscale_std,
            zf=diff.zf.values, yf=diff.yf.values, xf=diff.xf.values,
            var_names = ("Thl", "qt", "u", "v"),
            )    
    else:
        raise ValueError(f"pca_method not found!!!")
    #------------------------------------------------------------------------

    # --- 3) Save output
    print(f"Save output to folder {outdict}")
    savepath=Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/nmc_method/nmc_output") / pca_method
    savepath.mkdir(parents=True, exist_ok=True)
    # template_ds = diff.drop_vars(["u","v",'qt', 'Thl', 'time']).copy(deep=True)        
    save_pca(outpath=savepath, outdict=outdict, ds_eof=ds_eof, ds_template=None)


if __name__=="__main__":
    main(include_2024=True, pca_method="snapshot")




