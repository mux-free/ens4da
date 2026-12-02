import xarray as xr
import numpy as np
import pandas as pd


## ============================================
# CLEAN LiDAR DARA BASED ON MODEL-SIMULATION
## ============================================
def wrap180(deg):
    """Map angles to [-180, 180) in degrees."""
    return ((deg + 180) % 360) - 180



def correct_180_flip(
    ds_obs, 
    ds_grasp,
    time_tol="4min",                # nearest-match tolerance for sparse model         
):

    # --- 1) Align model to obs grid (nearest in time with tolerance, nearest in level)
    # nearest in vertical (no tolerance—change if you need one)
    ds_grasp = ds_grasp.reindex({"zf": ds_obs["zf"]}, method="nearest")

    # nearest in time with tolerance
    ds_grasp = ds_grasp.reindex(
        time=ds_obs.time, method="nearest", tolerance=pd.Timedelta(time_tol)
    )

    da_u, da_v = ds_grasp["u"], ds_grasp["v"]
    D_grasp = (np.degrees(np.arctan2(-da_u, -da_v))) % 360



    # --- 2) Circular difference obs - model in [-180, 180)
    D_obs  = ds_obs["D"]
    dtheta = wrap180(D_obs - D_grasp)

    # --- 3) Flip mask where |Δθ| > 90°
    flip_mask = xr.apply_ufunc(np.abs, dtheta.compute()) > 90

    # don’t flip where model is missing
    flip_mask = flip_mask & np.isfinite(D_grasp)

    # --- 4) Apply flip: add 180° where needed and keep circular [0,360)
    D_corr = (D_obs + 180 * flip_mask.astype(int)) % 360


    # --- 5) Create new dataset with corrected direction
    out = ds_obs.copy(deep=True)

    # Calculate updated u and v components
    theta_corr, M = np.deg2rad(D_corr), ds_obs["M"]
    out["u"] = -M * np.sin(theta_corr)
    out["v"] = -M * np.cos(theta_corr)

    # Return dataset with corrections + diagnostics
    out["D"] = D_corr
    out["D_fliped"] = flip_mask
    out["dtheta_obs_minus_grasp"] = dtheta

    return out


