import xarray as xr
import numpy as np
from pathlib import Path
from datetime import datetime
import sys

# Add .../REFORM/src to sys.path, s.t. i can improt my own modelus!!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- OWN MODULES
import utils.util as util
from ensemble4da.ensemble_generation.member_nanny import MemberNanny




class NMC(MemberNanny):
    """
    Represents one ensemble member that is perturbed with climatological perturbation using the NMC method
    """

    def __init__(self, context, 
                 member_nr: int, 
                 t_init: datetime,
                 verbose: int = 1,
                 ):
        
        super().__init__(context, member_nr,
                         verbose=verbose)

        # Update timing based on the new start-time
        self.update_timing(tstart_window=t_init, dt_run=self.dt_spinup, debug=False)

        # Short-hand 
        self.perturb_dict = self.context.perturb_dict

        ## HARD-CODED paths to covariance matrices
        self.path_covmatrix = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/nmc_method/nmc_output/covariance_snapshot")

        self.rng = np.random.default_rng(14 + int(member_nr))

    # ****************************************************************************************************
    # ***********************************    Create NMC pertrubations      *******************************

    def load_pca_matrices(self) -> xr.Dataset:
        """ Load precomuted Dataset with all physical fields for different modes (and pca matrix if wanted)"""
        ds_cov = xr.open_dataset(f"{self.path_covmatrix}/NMC_eof.nc")
        return ds_cov



    def create_nmc_perturbation(
        self,
        ds_eof: xr.Dataset,
        var_names=("Thl", "qt", "u", "v"),
        var_max: float | None = 0.80,   # cumulative explained variance target
        k_max: int | None = None,
        rescale:bool=True
    ):
        """
        Create ONE multivariate perturbation field from ds_eof.

        Assumes ds_eof[var] is already in PHYSICAL units and already 1sigma-scaled per mode,
        i.e. each mode field corresponds to sqrt(eigval)*EOF in physical units.

        Choose modes either by var_max (default 0.80) OR by k_max.
        """

        # --- Get total amount of variance
        eig = ds_eof["eigvals"].values
        frac = eig / eig.sum()
        cum  = np.cumsum(frac)

        # --- Get how many modes will be used for NMC perturbation filed
        if var_max is not None:
            if not (0.0 < var_max <= 1.0):
                raise ValueError("var_max must be in (0, 1].")
            k = int(np.searchsorted(cum, var_max) + 1)
            if (k_max is not None and k_max<k):
                k = k_max
                print(f"WARNING k (modes) capped at {k_max} not at {k}, that would explain {var_max} of variance")
        elif k_max is not None:
            k = int(k_max)
            if k < 1 or k > eig.shape[0]:
                raise ValueError(f"k_max must be in [1, {eig.shape[0]}].")
        else:
            raise ValueError("Specify exactly one of var_max or k_max.")
        
        # --- Create random numbers, store them in 1D xr.DataArray where mode is dimension
        modes = ds_eof["mode"].values[:k]
        coeff_raw = self.rng.standard_normal(size=k) # TODO: BETTER to choose a value between 0 and 1 ---> here we get negative weights!!!!
        rand_coeff_norm = coeff_raw / coeff_raw.sum()

        coeff = xr.DataArray(
            data=rand_coeff_norm,
            dims=("mode",),
            coords={"mode": modes},
            name="coeff"
        )

        # --- Compute random combination of modes:
        #       delta[var](zf,yf,xf) = sum_mode coeff(mode) * EOF(var,zf,yf,xf,mode)
        out = {}
        for v in var_names:
            ds_eof_modes = ds_eof[v].sel(mode=modes)
            out[v] = (ds_eof_modes * coeff).sum("mode")
        # --- Put pertubred fields back to dataset
        ds_pert = xr.Dataset(out, coords={c: ds_eof[c] for c in ("zf","yf","xf")})
        info = {"k_used": k, "cum_var_explained": float(cum[k-1])}

        # --- Scale perturbations, to prescirbed variance
        if rescale: 
            for var, val in self.perturb_dict.items():
                da = val * ds_pert[var] / ds_pert[var].std() 
                ds_pert = ds_pert.assign({var: da})

        return ds_pert, info



    def initiate_ensemble_member(self, ds_ctrl_ic:xr.Dataset|None):
        """
        Override method to create random noise ensemble member!
        For each ensemble member do following steps:

            1) Create Perturbations / Or load them from somewhere
            2) Add perturbations to control I.C. file
            3) Save ensemble-member I.C. file in member-dir. (as graspInRestart file)
        
        """

        # --- 1) Load data
        ds_eof = self.load_pca_matrices()

        # --- 2) Compute perturbation
        ds_pert, info = self.create_nmc_perturbation(
            ds_eof, 
            var_names=("Thl", "qt", "u", "v"),
            var_max=0.80, 
            k_max=50)
        
        # --- 3) Adjust vertical axis of control simulation
        assert ds_ctrl_ic is not None, "ds_ctrl_ic (Reference control dataset must be specified), but is None!!"
        zf_ctrl = ds_ctrl_ic["zf"]
        ds_pert_on_ctrl = ds_pert.interp(zf=zf_ctrl)  # linear, no extrapolation
        ds_pert_on_ctrl = ds_pert_on_ctrl.fillna(0) 
        

        # --- 4) Add perturbations to IC file:
        ds_pert_ic = self.add_perts_to_IC(ds_ctrl_ic, ds_pert_on_ctrl)
        
        # --- 5) Save ensemble member in spin-up member directory
        member_id  = f"_m{str(self.member_nr).zfill(2)}"
        spinup_dir = self.path_dict["spinup"] / self.t_spinup.strftime("%Y/%m/%d/%H")
        member_dir = f"{spinup_dir}{member_id}"
        fname = "graspInRestart_spinup.000.nc"

        util.save_ds(ds=ds_pert_ic, path=f"{member_dir}/{fname}")

