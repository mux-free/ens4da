from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple

import numpy as np
import xarray as xr
import pandas as pd


"""
Diagnostics pipeline for LETKF predicted observations:
    
    -------------------------------------------------------------------
    
    1) chi-square
    
    2) normalized innovations (histogram, but also QQ-plot possible)

    -------------------------------------------------------------------

    Build full S = R + HPfH^T in obs space and reuses same cholesky factor of S for:
        (a) normalized chi-square: (1/p) d^T S^{-1} d
        (b) whitened innovations z = S^{-1/2} d  

        
    Prerequisites:
        a Predicted observations Hxf as an xr.DataArray with dims:
            ("time", "station", "zf", "member")
        b Aligned observations y_obs as xr.DataArray with dims:
            ("time", "station", "zf")
        c Observation error is R = diag(sigma_obs^2)

"""



@dataclass
class ObsSpaceDiagnostics:
    # Per-time results
    chi2_norm: xr.DataArray            # (time,)
    innovations: xr.DataArray          #
    n_obs: xr.DataArray                # (time,) number of obs used p(t)
    # Pooled across all times (only obs that were used)
    z_whitened: np.ndarray             # concatenated whitened innovations
    ranks: np.ndarray                  # concatenated ranks
    rank_nbins: int                    # = ensemble_size + 1
    debug = None

def _as_vector_sigma(sigma_obs: float | np.ndarray, p: int) -> np.ndarray:
    """Return sigma_obs as shape (p,) vector."""
    if np.isscalar(sigma_obs):
        return np.full(p, float(sigma_obs), dtype=float)
    sigma_obs = np.asarray(sigma_obs, dtype=float)
    if sigma_obs.shape != (p,):
        raise ValueError(f"sigma_obs must be scalar or shape (p,), got {sigma_obs.shape}")
    return sigma_obs


def _flatten_obs_space(
    y_obs_t: xr.DataArray, Hxf_t: xr.DataArray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flatten time-slice obs + predicted obs into:
      y:  (p,)
      Yf: (p, k)

    Requires:
      y_obs_t dims: ("station","zf")
      Hxf_t   dims: ("station","zf","member")
    """
    # Ensure consistent ordering
    y_obs_t = y_obs_t.transpose("station", "zf")
    Hxf_t = Hxf_t.transpose("station", "zf", "member")

    y = y_obs_t.values.reshape(-1)                 # (p,)
    Yf = Hxf_t.values.reshape(-1, Hxf_t.sizes["member"])  # (p,k)
    return y, Yf


def _fill_members_to_mean_and_anomalies(Yf: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Handle NaNs in ensemble members without dropping obs rows:

    - mean per obs computed with nanmean
    - missing member values replaced by mean -> anomaly = 0 for that member
      (so missing members do not contribute to covariance at that obs entry)

    Returns:
      ybar: (p,)
      Yp:   (p,k) anomalies
    """
    ybar = np.nanmean(Yf, axis=1)  # (p,)
    # If an obs row is all-NaN across members, ybar becomes NaN -> handled later by mask
    Yf_filled = np.where(np.isfinite(Yf), Yf, ybar[:, None])
    Yp = Yf_filled - ybar[:, None]
    return ybar, Yp


def _cholesky_S(U: np.ndarray, sigma_vec: np.ndarray) -> np.ndarray:
    """
    Build S = R + U@U.T with diagonal R = diag(sigma_vec**2),
    then return the lower diag L s.t. S = L@L.T

    U has shape (N, K), where U@U.T is the sample forecast covariance
    in observation space.
    sigma_vec has shape (N,) and contains observation-error std devs.
    """
    p = U.shape[0]
    # S = diag(sigma^2) + U U^T
    S = (sigma_vec**2) * np.eye(p) + (U @ U.T)
    # Cholesky
    L = np.linalg.cholesky(S)
    return L


def _solve_cholesky(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve S x = b given S = L L^T."""
    y = np.linalg.solve(L, b)
    x = np.linalg.solve(L.T, y)
    return x


def _whiten(L: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Compute z = S^{-1/2} d using Cholesky S = L L^T -> z = L^{-1} d."""
    return np.linalg.solve(L, d)


def _ranks_perturbed_ensemble(
    y: np.ndarray,
    Yf: np.ndarray,
    sigma_vec: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Rank histogram using "observation-error-perturbed ensemble":
      rank(y among {Yf_i + eps_i}) where eps_i ~ N(0, sigma^2)

    This is typically preferred when comparing to noisy observations.

    Returns ranks in {0,1,...,k} (k+1 bins).
    """
    p, k = Yf.shape
    # Broadcast sigma to (p,k)
    eps = rng.normal(loc=0.0, scale=sigma_vec[:, None], size=(p, k))
    Yp = Yf + eps

    # rank: number of perturbed members less than y
    # If y is NaN, rank will be invalid; caller should mask those.
    ranks = np.sum(Yp < y[:, None], axis=1).astype(int)  # (p,)
    return ranks


def compute_obs_space_diagnostics(
    y_obs: xr.DataArray,
    Hxf: xr.DataArray,
    sigma_obs: float | np.ndarray,
    min_finite_members: int = 2,
    compute_ranks: bool = True,
    rank_use_perturbed_ensemble: bool = True,
    seed: int = 14,
    return_debug: bool = False,
) -> ObsSpaceDiagnostics:
    """
    Main pipeline.

    Parameters
    ----------
    y_obs:
        Observations aligned to model space (time, station, zf), NaNs allowed.
    Hxf:
        Predicted obs ensemble (time, station, zf, member), NaNs allowed.
    sigma_obs:
        Observation error std. Scalar or per-obs vector (p,) **per time-slice**.
    min_finite_members:
        For an obs entry, require at least this many finite ensemble members to include it.
    compute_ranks:
        Whether to compute rank histogram values.
    rank_use_perturbed_ensemble:
        If True, uses perturbed-ensemble ranks (recommended with noisy obs).
    seed:
        RNG seed used for perturbed ranks.
    return_debug:
        Include per-time debug (expensive).

    Returns
    -------
    ObsSpaceDiagnostics with:
      - chi2_norm(time)
      - n_obs(time)
      - pooled z_whitened and ranks across all times
    """
    # Basic sanity on dims
    required_y_dims = {"time", "station", "zf"}
    required_H_dims = {"time", "station", "zf", "member"}
    if set(y_obs.dims) != required_y_dims:
        raise ValueError(f"y_obs dims must be {required_y_dims}, got {y_obs.dims}")
    if set(Hxf.dims) != required_H_dims:
        raise ValueError(f"Hxf dims must be {required_H_dims}, got {Hxf.dims}")

    # Align coordinates explicitly (important!)
    Hxf = Hxf.sel(time=y_obs["time"], station=y_obs["station"], zf=y_obs["zf"])

    times = y_obs["time"].values
    k = Hxf.sizes["member"]
    rng = np.random.default_rng(seed)

    chi2_list = []
    p_list = []
    z_all = []
    ranks_all = []
    debug: Dict[str, Any] = {} if return_debug else None

    for it, t in enumerate(times):
        y_t = y_obs.sel(time=t)
        H_t = Hxf.sel(time=t)

        y, Yf = _flatten_obs_space(y_t, H_t)  # y: (p,), Yf: (p,k)
        p0 = y.shape[0]

        # Mask 1: observation must exist
        obs_ok = np.isfinite(y)

        # Mask 2: need at least min_finite_members in ensemble at that obs entry
        m = np.sum(np.isfinite(Yf), axis=1)
        ens_ok = m >= min_finite_members

        valid = obs_ok & ens_ok

        if not np.any(valid):
            chi2_list.append(np.nan)
            p_list.append(0)
            continue

        yv = y[valid]
        Yfv = Yf[valid, :]
        p = yv.shape[0]

        sigma_vec = _as_vector_sigma(sigma_obs, p)

        # Build d and anomalies (with NaN-safe fill-to-mean)
        ybar, Yp = _fill_members_to_mean_and_anomalies(Yfv)
        # If ybar has NaN (can happen if a row was all-NaN; we filtered by ens_ok so should not)
        if not np.all(np.isfinite(ybar)):
            # extra safety: drop those
            good = np.isfinite(ybar) & np.isfinite(yv)
            yv = yv[good]
            Yp = Yp[good, :]
            p = yv.shape[0]
            sigma_vec = sigma_vec[good]
            ybar = ybar[good]
            if p == 0:
                chi2_list.append(np.nan)
                p_list.append(0)
                continue

        d = yv - ybar  # (p,)

        # U = anomalies scaled so U U^T = HPfH^T
        U = Yp / np.sqrt(k - 1)

        # Full S and Cholesky factor
        L = _cholesky_S(U, sigma_vec)

        # Chi-square normalized
        x = _solve_cholesky(L, d)
        chi2_norm = float((d @ x) / p)

        # Whitened innovations z = S^{-1/2} d
        z = _whiten(L, d)

        # Store pooled diagnostics
        chi2_list.append(chi2_norm)
        p_list.append(p)
        z_all.append(z)

        # Rank histogram
        if compute_ranks:
            if rank_use_perturbed_ensemble:
                r = _ranks_perturbed_ensemble(yv, Yfv, sigma_vec, rng)
            else:
                r = np.sum(Yfv < yv[:, None], axis=1).astype(int)
            ranks_all.append(r)

        if return_debug:
            debug[str(t)] = dict(
                p=p,
                chi2_norm=chi2_norm,
                d=d.copy(),
                z=z.copy(),
                sigma_vec=sigma_vec.copy(),
                finite_members=m[valid].copy(),
            )

    chi2_da = xr.DataArray(
        np.asarray(chi2_list, dtype=float),
        coords={"time": y_obs["time"]},
        dims=("time",),
        name="chi2_norm",
    )
    p_da = xr.DataArray(
        np.asarray(p_list, dtype=int),
        coords={"time": y_obs["time"]},
        dims=("time",),
        name="n_obs",
    )

    z_whitened = np.concatenate(z_all) if len(z_all) else np.array([], dtype=float)
    ranks = np.concatenate(ranks_all) if (compute_ranks and len(ranks_all)) else np.array([], dtype=int)

    # For ranks: bins are 0..k  -> k+1 bins
    rank_nbins = k + 1

    return ObsSpaceDiagnostics(
        chi2_norm=chi2_da,
        n_obs=p_da,
        z_whitened=z_whitened,
        ranks=ranks,
        rank_nbins=rank_nbins,
        innovations=d,
    )


# ---------- Optional helpers for plotting / summarizing ----------

def rank_hist_counts(ranks: np.ndarray, nbins: int) -> np.ndarray:
    """Return counts for bins 0..nbins-1."""
    if ranks.size == 0:
        return np.zeros(nbins, dtype=int)
    return np.bincount(ranks, minlength=nbins)[:nbins]


def normalized_rank_hist(ranks: np.ndarray, nbins: int) -> np.ndarray:
    """Return rank histogram normalized to sum to 1."""
    c = rank_hist_counts(ranks, nbins).astype(float)
    s = c.sum()
    return c / s if s > 0 else c




# =============================================================================================================================
# =============================================================================================================================


# =========================
# Results container
# =========================

@dataclass
class InnovDiagnosticsResult:
    """Diagnostics pooled per experiment + per-assim-step chi-square."""
    chisq_dict: Dict[str, xr.DataArray]                 # key -> (t_assim,) chi2_norm
    innov_norm: Dict[str, Tuple[np.ndarray, np.ndarray]]  # key -> (z_whitened, ranks)
    innov_dict: Dict[str, np.ndarray]
    n_obs_dict: Dict[str, xr.DataArray]                 # key -> (t_assim,) n_obs
    rank_nbins: Dict[str, int]                          # key -> K+1
    debug: Optional[Dict[str, Any]] = field(default=None)




# =========================
# Compute function
# =========================

def compute_innov_diagnostics(
    dict_to_use: Dict[str, pd.DataFrame],
    sigma_obs: float = 0.5,
    base_seed: int = 14,
    compute_ranks: bool = True,
    rank_use_perturbed_ensemble: bool = True,
    return_debug: bool = False,
    assim_step_col: str = "assim_step",
    obs_col: str = "y",
    hx_regex: str = r"^Hx",
    expected_steps: Optional[int] = 6,
    strict_member_nan: bool = True,
    ) -> InnovDiagnosticsResult:
    """
    Compute obs-space diagnostics per experiment:
      - normalized chi-square per assimilation step
      - pooled whitened innovations z = S^{-1/2} d
      - pooled rank histogram ranks 

    Assumptions:
      - Each DataFrame contains columns:
          obs_col (default "y") for observations (1D per row)
          predicted obs ensemble columns starting with Hx (default hx_regex '^Hx')
          assim_step_col marking assimilation windows (1..6); NaN means "not in assim".
      - Observation error covariance R is diagonal with sigma_obs (scalar).

    Parameters
    ----------
    dict_to_use:
        Dict[str, pd.DataFrame], keyed by experiment name.
    sigma_obs:
        Observation error standard deviation (scalar), used for all obs entries.
    base_seed:
        Base RNG seed; per experiment seed becomes base_seed + experiment index.
    compute_ranks:
        Whether to compute innovation rank histogram data.
    rank_use_perturbed_ensemble:
        If True, uses observation-error-perturbed ensemble ranks (recommended).
    return_debug:
        Store per-step debug info (can be large).
    expected_steps:
        If not None, validates that each experiment has exactly this many steps.
    strict_member_nan:
        If True: drop any obs row if ANY member is NaN.
        If False: keep rows where y is finite and at least 2 members finite (not implemented here).

    Returns
    -------
    InnovDiagnosticsResult
    """
    chisq_dict: Dict[str, xr.DataArray] = {}
    innov_dict: Dict[str, np.ndarray] = {}
    innov_norm: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    n_obs_dict: Dict[str, xr.DataArray] = {}
    rank_nbins: Dict[str, int] = {}
    debug_out = {} if return_debug else None

    for exp_idx, (key, df) in enumerate(dict_to_use.items()):
        if key == "ctrl":
            continue

        # Per-experiment RNG (so ranks differ but are reproducible)
        rng = np.random.default_rng(base_seed + exp_idx)

        # Keep only assimilation-window rows
        df_assim = df[df[assim_step_col].notna()]
        if df_assim.empty:
            continue

        groups = df_assim.groupby(assim_step_col, sort=True)
        t_assim = np.array(sorted(groups.groups.keys()), dtype=int)

        if expected_steps is not None and len(t_assim) != expected_steps:
            raise ValueError(
                f"[{key}] Expected {expected_steps} assimilation steps, got {len(t_assim)}: {t_assim}"
            )


        chi2_list: list[float] = []
        p_list: list[int] = []
        z_all: list[np.ndarray] = []
        ranks_all: list[np.ndarray] = []
        debug_this = {}
        
        innovations: list[np.ndarray] = []


        K_ref: Optional[int] = None

        for step in t_assim:
            innov_t = groups.get_group(step)

            ens_mask = innov_t.columns.str.contains(hx_regex, regex=True)
            yobs = innov_t[obs_col].to_numpy()
            Hxf = innov_t.loc[:, ens_mask].to_numpy()

            # Strict validity: y finite and all members finite for that obs entry
            if strict_member_nan:
                valid = np.isfinite(yobs) & np.all(np.isfinite(Hxf), axis=1)
            else:
                # If you ever want a more permissive rule, implement here.
                # E.g. require >=2 finite members and fill missing member values with the mean.
                raise NotImplementedError("strict_member_nan=False not implemented in this compact version.")

            yobs = yobs[valid]
            Hxf = Hxf[valid, :]

            N, K = yobs.shape[0], Hxf.shape[1]
            if K_ref is None:
                K_ref = K
            elif K != K_ref:
                raise ValueError(f"[{key}] Ensemble size K changed across steps: {K_ref} -> {K}")

            if N == 0:
                chi2_list.append(np.nan)
                p_list.append(0)
                continue

            # sigma vector
            sigma_vec = _as_vector_sigma(sigma_obs, N)

            # Mean + anomalies in obs space
            Hxf_bar = Hxf.mean(axis=1, keepdims=True)     # (N,1)
            Yp = Hxf - Hxf_bar                            # (N,K) anomalies

            # innovation
            d = yobs - Hxf_bar[:, 0]                      # (N,)
            U = Yp / np.sqrt(K - 1)                       # (N,K) => U U^T = HPfH^T

            # S = R + HPfH^T and Cholesky
            L = _cholesky_S(U, sigma_vec)

            # normalized chi-square
            x = _solve_cholesky(L, d)
            chi2_norm = float((d @ x) / N)

            # whitened innovations
            z = _whiten(L, d)

            chi2_list.append(chi2_norm)
            p_list.append(N)
            z_all.append(z)
            innovations.append(d)

            if compute_ranks:
                if rank_use_perturbed_ensemble:
                    r = _ranks_perturbed_ensemble(yobs, Hxf, sigma_vec, rng)
                else:
                    # raw-ensemble rank: number of members below observation
                    r = np.sum(Hxf < yobs[:, None], axis=1).astype(int)  # 0..K
                ranks_all.append(r)

            if return_debug:
                debug_this[str(step)] = dict(
                    N=N,
                    K=K,
                    chi2_norm=chi2_norm,
                    d=d.copy(),
                    z=z.copy(),
                    sigma_vec=sigma_vec.copy(),
                )

        if K_ref is None:
            continue

        chi2_da = xr.DataArray(
            np.asarray(chi2_list, dtype=float),
            coords={"t_assim": t_assim},
            dims=("t_assim",),
            name="ChiSq_norm",
        )
        p_da = xr.DataArray(
            np.asarray(p_list, dtype=int),
            coords={"t_assim": t_assim},
            dims=("t_assim",),
            name="n_obs",
        )



        z_whitened = np.concatenate(z_all) if len(z_all) else np.array([], dtype=float)
        innovs = np.concatenate(innovations) if len(innovations) else np.array([], dtype=float)
        ranks = np.concatenate(ranks_all) if (compute_ranks and len(ranks_all)) else np.array([], dtype=int)

        chisq_dict[key] = chi2_da
        n_obs_dict[key] = p_da
        innov_norm[key] = (z_whitened, ranks)
        rank_nbins[key] = K_ref + 1
        innov_dict[key] = innovs

        if return_debug and debug_out is not None:
            debug_out[key] = debug_this

    return InnovDiagnosticsResult(
        chisq_dict=chisq_dict,
        innov_norm=innov_norm,
        n_obs_dict=n_obs_dict,
        rank_nbins=rank_nbins,
        debug=debug_out,
        innov_dict=innov_dict
    )


# ======================================================================================