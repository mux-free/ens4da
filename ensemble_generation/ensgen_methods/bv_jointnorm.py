import numpy as np
import xarray as xr
from scipy.ndimage import convolve
from datetime import datetime, timedelta
from pathlib import Path
import sys
import os

# Add .../REFORM/src to sys.path, s.t. i can improt my own modelus!!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- OWN MODULES
from ensemble4da.run_experiments.experiment_context import BreedingContext
from ensemble4da.ensemble_generation.create_ensemble import EnsembleConductor
from ensemble4da.ensemble_generation.member_nanny import MemberNanny
from ensemble4da.ensemble_generation.ensgen_methods.random_noise import RandomNoise

import utils.util as util
import utils.utils_aspire as utils_aspire
import utils.utils_ensemble as utils_ensemble


"""
HERE ALL THE BREEDING LOGIC IS HANDLED:
    - Single members are managed
    - All breeding cycles are scheduled and run
    - DA files are initialsied
"""


# ------------------------------------------------------------------------
# BreedingMember
# ------------------------------------------------------------------------
class BreedingVector():
    """
    Represents an ensemble member (or control run) with its own perturbation logic.
    """
    def __init__(self, 
                 red_noise,
                 ):
        
        # --- Inits
        self.noise_gen = RandomNoise(red_noise=red_noise)



    def add_refresh_pertrubations(self, da_perturb: xr.DataArray, 
                                  refresh_treshold: float,
                                  sigma_pert: float):
        """
        Refreshes small perturbations by adding additional random noise where perturbation falls below threshold value.
        
        Args:
            da (xr.DataArray): The current perturbation field.
            var_name (str): Variable name to look up sigma.
        
        Returns:
            Tuple: The refreshed DataArray and number of modified points.
        """
        # --- 1) Mask perturbations that are smaller than a given refresh-threshold        
        mask_small_pert = np.abs(da_perturb) < refresh_treshold
        # --- 2) Generate random perturbations (white noise) for entire 3d field
        da_rand_pert = self.noise_gen.generate_perturbation(da_perturb, sigma=sigma_pert)
        # --- 3) Get masked white-noise (Multiply mask with 3d field)
        da_pert_refresh = da_rand_pert * mask_small_pert
        # --- 4) Add maksed and refreshed perturbations to original pertubration & return
        return da_perturb + da_pert_refresh
        


    def get_perturbation_magnitude_per_level(
            self, 
            ds_restart, 
            var_list, 
            save=False, 
            save_path:Path|None=None,
            timetag:str=""
            ) -> xr.Dataset:
        
        """ Function calculates the perturbation magnitude per level """
        ds_perturb_mag = xr.Dataset()
        for var in var_list:
            da = ds_restart[var]
            horizontal_dims = util.get_horizontal_dim_names(da)
            da_std = da.std(dim=horizontal_dims)
            ds_perturb_mag[var] = da_std
        
        if save is not None:
            if save_path is None or not save_path.is_dir():
                raise ValueError(f"Save_path must be specified or alread exist. Path does not exist: {save_path}")
            util.save_ds(ds=ds_perturb_mag, path=f"{save_path}/pert_mag_{timetag}.nc") # type: ignore
        return ds_perturb_mag


    def rescale_perturbations(
            self, 
            da_perturb: xr.DataArray, 
            sigma_pert: str, 
            box_radius:int):
        """
        Main Task of this function is to rescale the perturbation using local/global rescaling
            - Perturbations are rescaled to target magnitude (i.e., sigma of initial perturbation).
            -         
        Args:
            da_perturb (xr.DataArray): The unscaled perturbation field.
            var_name (str): Variable name.
        Returns:
            Tuple containing Scaled-Perturbations, Weighted-RMS, and Scaling-Factors (which is just Target_Magnitude/Weighted_RMS).
        """

        # --- Set perturbation magnitude
        da_pertmag = sigma_pert
        

        # --- Compute the scaling-factors per level and for local boxes with Gaussian weights
        da_weighted_rms = self.calculate_local_weighted_rms(da_perturb, box_radius)
        da_scaling_factor = da_pertmag / da_weighted_rms  # \phi = \sigma_{init} / \sigma_{t,loc}
        return da_scaling_factor






    def calculate_local_weighted_mean(
            self,
            da_field: xr.DataArray,
            box_radius: int | None = None,
            kernel_sigma: float | None = None,
            kernel_mode: str = "gaussian",
            boundary_mode: str = "reflect",
            min_value: float | None = None,
    ) -> xr.DataArray:
        """
        Computes a local Gaussian-weighted horizontal mean.

        Unlike calculate_local_weighted_rms(), this function does not square the input.
        It is therefore suitable for already-squared quantities such as local energy norms.

        Args:
            da_field:
                Input field. Usually a squared perturbation or energy-density field.
            box_radius:
                Radius of the local convolution box. If None or 0, use global horizontal mean.
            kernel_sigma:
                Standard deviation of the Gaussian kernel in grid-cell units.
                If None, defaults to box_radius / 2.
            kernel_mode:
                "gaussian" or "uniform".
            boundary_mode:
                scipy.ndimage.convolve boundary mode.
            min_value:
                Optional lower clipping value.

        Returns:
            xr.DataArray:
                Locally averaged field with the same dimensions as da_field for local mode.
                For global mode, horizontal dimensions are reduced.
        """

        def compute_weights(
                sigma: float,
                box_radius: int,
                mode: str = "gaussian",
        ) -> np.ndarray:
            box_length = box_radius * 2 + 1

            if mode == "gaussian":
                x, y = np.meshgrid(
                    np.linspace(-box_radius, box_radius, box_length),
                    np.linspace(-box_radius, box_radius, box_length),
                )
                g = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
                return g / g.sum()

            if mode == "uniform":
                return np.ones((box_length, box_length)) / float(box_length**2)

            raise ValueError(f"Invalid kernel_mode={mode}. Use 'gaussian' or 'uniform'.")

        def convolve_level(da_level: np.ndarray) -> np.ndarray:
            return convolve(da_level, weights=kernel_weights, mode=boundary_mode)

        horizontal_dims = util.get_horizontal_dim_names(da_field)

        if box_radius:
            if kernel_sigma is None:
                # More localized than your previous sigma=box_radius.
                # With sigma=box_radius, the Gaussian is still ~0.61 at the edge.
                kernel_sigma = max(float(box_radius) / 2.0, 1.0)

            kernel_weights = compute_weights(
                sigma=kernel_sigma,
                box_radius=int(box_radius),
                mode=kernel_mode,
            )

            da_local_mean = xr.apply_ufunc(
                convolve_level,
                da_field,
                input_core_dims=[[horizontal_dims[0], horizontal_dims[1]]],
                output_core_dims=[[horizontal_dims[0], horizontal_dims[1]]],
                vectorize=True,
                dask="parallelized",
            )

        else:
            da_local_mean = da_field.mean(dim=(horizontal_dims[0], horizontal_dims[1]))

        if min_value is not None:
            da_local_mean = da_local_mean.clip(min=min_value, max=None)

        return da_local_mean


    def compute_joint_rescaling_factor(
                self,
                ds_perturb: xr.Dataset,
                perturb_dict: dict[str, float],
                box_radius: int | None,
                norm_config: dict | None = None,
                eps: float = 1e-12,
                alpha_min: float | None = 0.2,
                alpha_max: float | None = 5.0,
        ) -> xr.Dataset:
        """
        Compute one shared local rescaling factor for a multivariate perturbation.

        Supported norm types:
            - "moist_energy":
                Generic moist-energy-like norm for u, v, Thl, qt:
                E = du^2 + dv^2
                    + cp / T_ref * (exner_ref * dThl)^2
                    + moisture_weight * Lv^2 / (cp * T_ref) * dqt^2
                
                alpha = sqrt(E_target / local_mean(E))

        Returns:
            xr.Dataset with:
                - scaling_factor
                - local_norm
                - target_norm
        """

        if norm_config is None:
            norm_config = {}

        norm_variables = norm_config.get("variables", list(perturb_dict.keys()))

        # ------------------------------------------------------------------
        # Safety check: joint norm requires variables to be on the same grid.
        # If u/v are staggered, interpolate them to the common mass grid before this step.
        # ------------------------------------------------------------------
        ref_var = norm_variables[0]
        ref_dims = ds_perturb[ref_var].dims

        for var in norm_variables:
            if ds_perturb[var].dims != ref_dims:
                raise ValueError(
                    "Joint norm requires all variables to have identical dimensions. "
                    f"Variable {var} has dims {ds_perturb[var].dims}, "
                    f"but reference variable {ref_var} has dims {ref_dims}. "
                    "Interpolate staggered variables to a common grid before joint rescaling."
                )

        u_var = norm_config.get("u_var", "u")
        v_var = norm_config.get("v_var", "v")
        thl_var = norm_config.get("thl_var", "Thl")
        qt_var = norm_config.get("qt_var", "qt")

        cp = float(norm_config.get("cp", 1004.0))              # J kg-1 K-1
        lv = float(norm_config.get("lv", 2.5e6))               # J kg-1
        t_ref = float(norm_config.get("t_ref", 280.0))         # K
        exner_ref = float(norm_config.get("exner_ref", 1.0))   # approx. T / theta
        moisture_weight = float(norm_config.get("moisture_weight", 0.3))

        energy = xr.zeros_like(ds_perturb[ref_var])
        target_norm = 0.0

        if u_var in norm_variables:
            energy = energy + ds_perturb[u_var] ** 2
            target_norm += float(perturb_dict[u_var]) ** 2

        if v_var in norm_variables:
            energy = energy + ds_perturb[v_var] ** 2
            target_norm += float(perturb_dict[v_var]) ** 2

        if thl_var in norm_variables:
            thl_weight = cp / t_ref
            energy = energy + thl_weight * (exner_ref * ds_perturb[thl_var]) ** 2
            target_norm += thl_weight * (exner_ref * float(perturb_dict[thl_var])) ** 2

        if qt_var in norm_variables:
            qt_weight = moisture_weight * lv**2 / (cp * t_ref)
            energy = energy + qt_weight * ds_perturb[qt_var] ** 2
            target_norm += qt_weight * float(perturb_dict[qt_var]) ** 2

        if target_norm <= 0.0:
            raise ValueError(
                "target_norm is zero. Check norm_variables and perturb_dict."
            )

        local_norm = self.calculate_local_weighted_mean(
            energy,
            box_radius=box_radius,
            kernel_sigma=norm_config.get("kernel_sigma", None),
            kernel_mode=norm_config.get("kernel_mode", "gaussian"),
            boundary_mode=norm_config.get("boundary_mode", "reflect"),
            min_value=eps,
        )

        scaling_factor = np.sqrt(target_norm / (local_norm + eps))


        if alpha_min is not None or alpha_max is not None:
            scaling_factor = scaling_factor.clip(min=alpha_min, max=alpha_max)

        ds_out = xr.Dataset()
        ds_out["scaling_factor"] = scaling_factor
        ds_out["local_norm"] = local_norm
        ds_out["target_norm"] = xr.full_like(scaling_factor, float(target_norm))

        return ds_out







    def calculate_local_weighted_rms(
            self, 
            da_perturbations: xr.DataArray,
            box_radius:int|None=None) -> xr.DataArray:
        """
        Computes local RMS using a convolution for each horizontal level.
            Convolution works as  rolling average --> kernel (box_size^2) is moved over entire field. 
            Kernel weights can be specified either as Gaussian or Uniform. Uniform corresponds to a normal average over the kernel 
                and Gaussian computes a Gaussian weighted averageze.
        
        Args:
            da_perturbations (xr.DataArray): Perturbation field.
        
        Returns:
            xr.DataArray: Local RMS values.
        """
        ## -----------------------------------------------------------------------------------------------------------
        ## Subfunction 1) Compute kernel size and weights within kernel
        def compute_weights(sigma, box_radius:int, mode='gaussian', avg_type="arithmetic"):
            """ This function computes the weights for the """    
            # --- Define Box-length based on Box Radius
            box_length = box_radius * 2 + 1
            if mode == 'gaussian':
                x, y = np.meshgrid(np.linspace(-box_radius, box_radius, box_length),  # self.box_length = self.box_radius*2+1
                                   np.linspace(-box_radius, box_radius, box_length))
                g = np.exp(-(x**2 + y**2) / (2 * sigma**2))
                
                if avg_type == "arithmetic":
                    return g / g.sum()
                elif avg_type == "geometric":
                    raise NotImplementedError("Geometric mean cannot be used yet")
                    # return g / 2 / g.sum() 
            
            elif mode == 'uniform':
                return np.ones((box_length, box_length)) / (box_length**2)
            else:
                raise ValueError("Invalid mode. Choose 'gaussian' or 'uniform'.")
        ## -----------------------------------------------------------------------------------------------------------
        ## Subfunction 2) Apply convolution to perturbation field based on weights 
        def convolve_level_rmse(da_perturb_level):
            """ 
            2d convolution over image with kernel given by weights (2d np.ndarray) 
                NOTE:
                - Much faster than xr.rolling !!     (achieves same result <-- ?Also @ boundaries?)
                - TODO: --> Check behaviour at boundaries, i.e. check which parameter should be choesen for "mode" !!!!
                            "reflect":  (d c b a | a b c d | d c b a)
                            "nearest":  (a a a a | a b c d | d d d d)
                            "constant": (k k k k | a b c d | k k k k)  -> specify k using the cval parameter
            """
            return convolve(da_perturb_level, weights=kernel_weights, mode='reflect')
        ## -----------------------------------------------------------------------------------------------------------
        
        ## START MAIN function body:
 
        # --- 1) Squarre pertrubations
        da_pert_squared = da_perturbations**2        
        # Calcualte rescaling factor for every level seperately
        horizontal_dims = util.get_horizontal_dim_names(da_perturbations)
        

        if box_radius:
            ##===============================================================================================================
            ##  LOCAL RESCALING ---> box radisu is provided, rescaling based on convolution with kernel-size=box-size
            ##-----------------
            kernel_weights = compute_weights(sigma=box_radius, # The std of the kernel is equal to the radius of the kernel-size
                                             box_radius=box_radius,
                                             mode='gaussian', avg_type="arithmetic")
            
            da_weighted_rms = xr.apply_ufunc(convolve_level_rmse, da_pert_squared,
                                               input_core_dims=[[horizontal_dims[0], horizontal_dims[1]]],
                                               output_core_dims=[[horizontal_dims[0], horizontal_dims[1]]],
                                               vectorize=True, dask="parallelized")
            if (da_weighted_rms < 1e-15).any():
                print(f"\tWARNING!!!!  Very small da_weighted_rms encountered; clipping minimum values.")
                da_weighted_rms = da_weighted_rms.clip(min=1e-15, max=None)
            return np.sqrt(da_weighted_rms)
        
        else:
            ##===============================================================================================================
            ##  GLOBAL RESCALING --> global rescale factors are evaluated!!
            ##------------------
            return np.sqrt(da_pert_squared.mean(dim=(horizontal_dims[0], horizontal_dims[1])))






class BVCycle(MemberNanny):
    """
    Represents an ensemble member (or control run) with its own perturbation logic.
    """
    def __init__(self, 
                 context, 
                 member_nr: int, 
                 t_init: datetime,
                 save_additional_fields:bool, 
                 verbose=1):
        
        super().__init__(context, 
                         member_nr,
                         save_additional_fields=save_additional_fields,
                         verbose=verbose)

        # --- Timing
        self.t0_bv: datetime = context.t0_bv
        self.t_cyc: datetime = t_init
        self.dt_cycle_bv: float = context.dt_cycle_bv
        self.update_timing(tstart_window=t_init, dt_run=self.dt_cycle_bv)
        self.member_id: str = f"_m{str(member_nr).zfill(2)}" if member_nr>0 else ""


        # --- Paths
        self.control_path:Path = context.path_dict["simdir"] / self.t0_bv.strftime("%Y/%m/%d/%H")
        self.member_path: Path = Path(f"{self.control_path}{self.member_id}")

        # --- Breeding Stuff
        bv_section = context.config["ENSEMBLE_GENERATION"]["BV"]
        self.perturb_dict: dict           = context.perturb_dict
        self.refresh_factor: float | None = bv_section["refresh_factor"]

        self.GW_LOCAL_RESCALING  = bv_section["GW_LOCAL_RESCALING"]
        self.hori_domain_size    = [self.context.config["DOMAIN"]["N"][0], self.context.config["DOMAIN"]["N"][1]]
        self.box_radius:int|list = bv_section["GW_LOCAL_RESCALING"]["kernel_size"]
        self.bv = BreedingVector(red_noise=False)
        




    def load_save_return_control_restart(self):
        """ 
        Copy restart file between breeding cycles (no action needed)!

            "graspOutRestart_<t>.000.nc" -->  "graspInRestart_<t>.000.nc"
        """
        # --- file-name
        fname_old = f"graspOutRestart_{self.timetag_next}.000.nc"
        fname_new = f"graspInRestart_{self.timetag_next}.000.nc"
        # --- Load file
        ds_ic = xr.open_dataset(f"{self.control_path}/{fname_old}")
        # --- Store file with new name
        util.save_ds(ds=ds_ic, path=f"{self.control_path}/{fname_new}") # type: ignore
        return ds_ic



    def bv_rescaling(self, control_flag: bool, ens_id:int|None=None):
        """
        Runs the breeding cycle: 
            1) Run Aspire
            2) Compute and scale perturbations
            3) Save input files for new cycle (and additional statistics)

        Paramters:
        ----------
            control_flag (bool): Specifies if it is a control run (in that case, the restart-file only has to be renamed)
        """
              
        # --- 1) In case of control simulation --> RestartOut(t) = RestartIn(t+1)
        if control_flag:
            ds_ctrl_restart = self.load_save_return_control_restart()
            return ds_ctrl_restart
        

        # --- 2) Load the perturbed and control Restart file at current timestep
        ds_bgm_restart  = xr.open_dataset(f"{self.member_path}/graspOutRestart_{self.timetag_next}.000.nc")
        ds_ctrl_restart = xr.open_dataset(f"{self.control_path}/graspOutRestart_{self.timetag_next}.000.nc")
                
        ## Set-up xr.Datasets to store relevant data
        ds_bgm_ic         = ds_ctrl_restart.copy()
        ds_scaled_perturbs= xr.Dataset()
        ds_scaling_factor = xr.Dataset()        
    

        # Select box-radius
        if isinstance(self.box_radius, list):
            if ens_id is not None and len(self.box_radius)==self.n_members:
                kernel_radius = int(self.box_radius[ens_id-1])
            else:
                raise ValueError(f"List with kernel_radii could not be processed. Here is the list that was passed: {self.box_radius}")
        else:
            kernel_radius = int(self.box_radius)
        print(f" Kernel-radius: {kernel_radius}")



        # --- 3) Compute Rescale-Factors for each Variable (Loop over all perturbed variables)
        for var in list(self.perturb_dict):
            
            # --- 3.1) Petrubation field for variable <var>
            da_perturb = ds_bgm_restart[var] - ds_ctrl_restart[var]
            # --- 3.2) Add refresh perturbation (if a refresh threshold is specified for the current variable)
            if self.refresh_factor is not None:
                # Define inner-domain that is subject to refresh (--> NO REFRESH ON BOUNDARIES)
                da_perturb_inner, dimdict = self.define_subdomain(ds=da_perturb)
                da_perturb_inner = self.bv.add_refresh_pertrubations(
                    da_perturb=da_perturb_inner, 
                    refresh_treshold=self.refresh_factor,
                    sigma_pert=self.perturb_dict[var]
                    )
                da_perturb = self.assign_subdomain(da_orig=da_perturb, da_new=da_perturb_inner, dimdict=dimdict)
 
            # --- 3.3) Calculate Scaling factor & Rescale perturbation
            da_perturb_inner, dimdict = self.define_subdomain(ds=da_perturb)
            da_scaling_factor = self.bv.rescale_perturbations(
                da_perturb_inner, 
                sigma_pert=self.perturb_dict[var],
                box_radius=kernel_radius
                )
           
            # --- Define rescaling factors on Inner subdomain
            da_scaled_perturbs_inner = da_perturb_inner * da_scaling_factor
            # --- Rescale std AGAIN!! (NOTE this fixes a weird bug, where the std was sometimes too small for the local rescaling) 
            std_pert = da_scaled_perturbs_inner.std()
            std_wish = self.perturb_dict[var]
            da_scaled_perturbs_inner = da_scaled_perturbs_inner / std_pert * std_wish
            
            # --- 3.4) Add perturbations to inner-domain
            ds_zeros = xr.zeros_like(da_perturb)
            da_scaled_perturbs = self.assign_subdomain(da_orig=ds_zeros, da_new=da_scaled_perturbs_inner, dimdict=dimdict)

            # --- 3.5) Create new restart file by Adding perturbations to control 
            ds_bgm_ic[var] = ds_ctrl_restart[var] + da_scaled_perturbs
            ds_scaled_perturbs[var] = da_scaled_perturbs
            # Record fields of interest
            ds_scaling_factor[var] = da_scaling_factor
         

        # --- 4) Save rescaled Perturbation
        if self.extra_dir is not None:
            util.save_ds(ds=ds_scaling_factor, path=f"{self.extra_dir}/BV_ScalingFactor_{self.timetag_next}.nc") # type: ignore

        util.save_ds(ds=ds_bgm_ic, path=f"{self.member_path}/graspInRestart_{self.timetag_next}.000.nc") # type: ignore
        # util.save_ds(ds=ds_scaled_perturbs, path=f"{self.member_path}/graspOutPerturbations_{self.timetag_next}.000.nc") # type: ignore
        
        return ds_bgm_ic


    # -----------------------------------------------------------------------------------------------------------------------------------
    def __call__(self, control_flag, save_rms_pert_ds:bool=True, runa=True, counter:int|None=None):
        """
        Handles breeding cycle run for control and members (each instance is one member/ctrl)

            1) Update timing
            
            2) Update namelist --> Timing | Restart-Logic & In/Out file-names 

            3) Run aspire of current cycle

            4) Rename file-names

            5) Apply breeding rescaling

            6) Collect breeding statisitcs (optional)

        """
        
        # --- 1) Update timing variables according to new cycle (using t_init and dt_cycle)
        self.update_timing(tstart_window=self.t_cyc, dt_run=self.dt_cycle_bv)
        # --- 2) Modify and save new namelist file according to timing vaariables
        self.modify_namelist_file(
            namelist_dir=self.member_path,
            tstart=self.tstart_window, 
            tend=self.tend_window,
            dtwrite_restart=f"{self.dt_cycle_bv}s",
            read_active=1,
            write_active=1)
        

        nml_file = self.member_path
    
        # --- 3) Run Aspire
        if runa:
            utils_aspire.aspire(nml_dir=str(nml_file), singularity_image=self.context.aspire_image, verbose=1)
            # --- 4) Rename output graspOut-files --> Add timetag to the files 
            self.rename_output_files()
            
            # --- 5) Run breeding cycles (& for ctrl-run, just return restart-file) -- NOTE: Function already SVAES the files as graspINRestart
            ds_restart_ic = self.bv_rescaling(control_flag, ens_id=counter)
        
            # --- 7) Return (rescaled) restart file
            return ds_restart_ic
        else: 
            return None
    # -----------------------------------------------------------------------------------------------------------------------------------




class BVConductor(EnsembleConductor):
    def __init__(
            self,
            bv_context: BreedingContext
            ) -> None:
        

        self.save_additional_fields = True

        self.context = bv_context
        # Get short-hand for important facts
        self.t0_bv: datetime         = bv_context.t0_bv
        self.t0_da: datetime         = bv_context.t0_da
        self.t_spinup_bv:datetime    = bv_context.t_spinup
        self.ncycles_bv: int         = bv_context.n_cycles_bv
        self.dtcycle_bv: float       = bv_context.dt_cycle_bv # given in seconds
        self.perturb_dict: dict      = bv_context.perturb_dict
        self.n_members: int          = bv_context.n_members
        self.plusminus_members: bool = bv_context.plusminus_members
        

        self.perturb_dict:dict = bv_context.perturb_dict

        # Paths
        self.bv_simdir_dir: Path = bv_context.path_dict["simdir"] / self.t0_bv.strftime("%Y/%m/%d/%H")
        self.bv_spinup_dir: Path = bv_context.path_dict["spinup"] / self.t_spinup_bv.strftime("%Y/%m/%d/%H")
        self.folder_da_ctrl:Path = bv_context.folder_da_ctrl
        self.da_spinup_dir: Path = bv_context.folder_da_spinup
        # Initialise breeding-cycle schedule
        self.sim_schedule = self._get_sim_schedule()


    def _get_sim_schedule(self):
        """ 
        Create a list that stores the times for each simulation 
        (0: before the first run, to the time when the last run is started))
        """
        init_times = []        
        for icyc in range(self.ncycles_bv):
            t_cyc = self.t0_bv + icyc*timedelta(seconds=self.dtcycle_bv)
            init_times.append(t_cyc)
        return init_times



    def perturb_ic_with_noise(self, ic_file:Path, red_noise:bool=False) -> None:
        """ 
        Add random noise to initial I.C. of each ensemble member
        
        Method creates random noise and saves back I.C. in correct folder
        """
        # --- 1) Init Class that helps to create Random White noise
        rand_gen = RandomNoise(red_noise=red_noise)

        # --- 2) Load member Restart file
        ds_ic = xr.open_dataset(ic_file)

        # --- 3) Loop over each variable
        for var, sigma in self.perturb_dict.items():
            # Create WhiteNoise
            da_noise = rand_gen.generate_perturbation(
                da_shapelike=ds_ic[var],
                sigma=sigma)
            # Add noise to variable
            ds_ic = ds_ic.assign({var: ds_ic[var] + da_noise})

        # --- 4) Save perturbed I.C.
        util.save_ds(ds=ds_ic, path=ic_file) # type: ignore



    def _get_perturb(self, bv_ens_file:Path, bv_ctrl_file:Path) -> xr.Dataset:
        """ 
        Obtain breeding perutrbations per member (3d filed for all variables)        
        --> These will then be added to the I.C. file of the control of the data-assimilation run
        """
        # Load files
        ds_m = xr.open_dataset(bv_ens_file)
        ds_c = xr.open_dataset(bv_ctrl_file)
        # Init perturb dataset
        ds_perturb = ds_c.copy(deep=True)
    
        # Only calc perturbation from breeding variables
        perturb_vars = list(self.perturb_dict)
        ds_perturb[perturb_vars] = ds_m[perturb_vars] - ds_c[perturb_vars]

        return ds_perturb

    def _add_bv_perturb_to_data_assim_IC(self, ds_perturb:xr.Dataset, file_ctrl_da:Path, minus_pert:bool, rescale:bool=True) -> xr.Dataset:
        """ Adds bv-perturbation to the I.C. file of the control of the data-assimilation run"""

        # Load Control dataset
        ds_c_da  = xr.open_dataset(file_ctrl_da)
        ds_da_ic = ds_c_da.copy(deep=True)
        
        
        # Add / Subtract perturbation from da_control 
        ds_da_ic = ds_c_da.copy(deep=True)
        
        for var, sigma in self.perturb_dict.items():
            da_pert = ds_perturb[var]
            if rescale:
                da_pert = da_pert / da_pert.std() * sigma
            if minus_pert:
                ds_da_ic[var]  = ds_c_da[var] - da_pert
            else:
                ds_da_ic[var]  = ds_c_da[var] + da_pert
        
        return ds_da_ic




    def initial_condition_transfer(
            self, 
            path_bv_ctrl:Path,
            path_da_ctrl:Path,
            member_nr:int,
            fname_out_bv:str,
            fname_in_da:str,
            create_pm_pert:bool,
            rename_ic_file:bool=True,
            rescale:bool=True,
            verbose:int=0
            ) -> None:
        """ 
        Define I.C. of each member.
        I.C. is composed of BV-perturbation (x', where x' = x_memb - breeding_ctrl; in .../breeding/run/...), 
        then added to the data_assim_ctrl in .../data_assim/run/... 

        The difference between breeding_ctrl and data_assim_ctrl is simply that the data_assim_ctrl was initialised dt_spinup hours later.
        
        Optional: Compute data_assim_ctrl +/- x' 
        """

        # --- Handle Paths
        path_bv_memb = Path(f"{path_bv_ctrl}_m{str(member_nr).zfill(2)}")
        path_da_memb = Path(f"{path_da_ctrl}_m{str(member_nr).zfill(2)}")
        
        # Control and Member file in breeding folder
        file_ctrl_bv = path_bv_ctrl / fname_out_bv
        file_memb_bv = path_bv_memb / fname_out_bv
        # Control and Member file in data-assim folder
        file_ctrl_da = path_da_ctrl / fname_out_bv
        file_memb_da = path_da_memb / fname_in_da
        
        # --- 1) Ensure that data-assim control and the breeding-mmember files exist!
        if not file_memb_bv.is_file():
            raise ValueError(f"Src file does not exist: {file_memb_bv}")

        if not file_ctrl_da.is_file():
            raise ValueError(f"Src file does not exist: {file_ctrl_da}")


        # --- 2) Copy file from BV to DA
        ds_pertrub = self._get_perturb(bv_ens_file=file_memb_bv, bv_ctrl_file=file_ctrl_bv)


        # --- 3) CREATE DATA_ASSIM I.C. files and save (data_assim_member) = data_assim_control +/- breeding_member
        ds_da_ic_plus = self._add_bv_perturb_to_data_assim_IC(ds_perturb=ds_pertrub, file_ctrl_da=file_ctrl_da, minus_pert=False, rescale=rescale)
        if verbose:
            print(f"Save I.C. (+) with ID: {member_nr}")
        util.save_ds(ds=ds_da_ic_plus, path=f"{file_memb_da}")

        # --- 3) If desired copy negaative perturbed restart file 
        if create_pm_pert:
            # Create Paths
            neg_id           = member_nr + self.n_members
            file_memb_da_neg = Path(f"{path_da_ctrl}_m{str(neg_id).zfill(2)}")
            # Create negative perturbation and save
            ds_da_ic_neg = self._add_bv_perturb_to_data_assim_IC(ds_perturb=ds_pertrub, file_ctrl_da=file_ctrl_da, minus_pert=True, rescale=rescale)
            if verbose:
                print(f"Save I.C. (-) with ID: {neg_id}")
            util.save_ds(ds=ds_da_ic_neg, path=f"{file_memb_da_neg}/{fname_in_da}")

        # --- 4) Rename last resart file, s.t. it won't be deleted
        if rename_ic_file:

            old_file = path_bv_memb / file_memb_bv
            new_file = path_bv_memb / "graspIC_t0.000.nc"
            os.rename(old_file, new_file)



    def __call__(self):
        """ 
        Conduct breeding method:

            1) Run Spin-Up / Copy Restart File to reference folder of breeding-run

            2) Initialise Ensemble folders (by copying reference run folder)
            
            3) Loop over all members:
                3.1) Add random Noise to First ensemble member

            4) Loop over all breeding cyles (cycle-schdeule)   
                4.1) 

        """

        # --- 1) Run SpinUp Simlation (for Control and Members)
        # ------------------------------------------------------
        file_time_dest = self.t0_bv.strftime("%Y%m%d%H%M")
        filename_dest  = f"graspInRestart_{file_time_dest}.000.nc"
        src_ctrl_nml  = Path(f"{self.bv_spinup_dir}")
        dest_ctrl_nml = Path(f"{self.bv_simdir_dir}")


        # --- 1.2) Run Control SpinUp simulation + Copy restart file to Data-Assimilation directory
        print(f"\nRun Control Spin-Up for BV start at: {self.t_spinup_bv.strftime('%Y%m%d %H:%M')}")    
        self.run_spinup_simulation(src_nml_file=src_ctrl_nml, nml_fname="graspIn.000.nml")
        
        # --- 1.3) Copy graspOutRestart file as graspInRestart from spin-up to run directory
        fname_src = "graspOutRestart.000.nc"
        self._copy_restart_file(
            srcdir=src_ctrl_nml, 
            destdir=dest_ctrl_nml,
            filename_src=fname_src,
            filename_dest=filename_dest)
 

        # --- 2) Initialsie ensemble
        print("\nInitialise breeding Ensembele-folders (copy control in <<.../breeding/run/...>>)")
        self.initalise_ensemble_folders(
            control_nml_folder=self.bv_simdir_dir, 
            n_members=self.n_members,
            plusminus_perturbation=False)


        # --- 3) Loop over all ensemble merbers and run breeding cycles
        print()
        for i in range(1,self.n_members+1):           
            # === 3.1) Add WhiteNoise to every I.C. field
            memb_id = f"_m{str(i).zfill(2)}"
            path_ic_file = Path(f"{self.bv_simdir_dir}{memb_id}/graspInRestart_{file_time_dest}.000.nc")
            print(f"Add WhiteNoise to I.C. of {self.bv_simdir_dir}{memb_id}")
            self.perturb_ic_with_noise(path_ic_file)


        # --- 4) RUN Breeding CYCLES (--> Loop over all breeding cycles; loop over all members)
        for idx, t_cyc in enumerate(self.sim_schedule):
            print(f"\n\nRun cycle nr: {idx+1:02d} at time: {t_cyc.strftime('%y%m%d %H:%M')}:")
            print("-------------------------------")

            # == 4.1) Instantiate Class that handles breeding Cycle Control Run
            bv_ctrl = BVCycle(
                context=self.context,
                member_nr=0,
                t_init=t_cyc,
                save_additional_fields=self.save_additional_fields, 
                verbose=1
                )
            _ = bv_ctrl(control_flag=True, runa=True)

            for i in range(1, self.n_members+1):

                # == 4.1) Instantiate Class that handles breeding Cycle Control Run
                bv_member = BVCycle(
                    context=self.context,
                    member_nr=i,
                    t_init=t_cyc,
                    save_additional_fields=self.save_additional_fields, 
                    verbose=1,
                    )
                _ = bv_member(control_flag=False, runa=True, counter=i)

        # ==========================================================================================================
        # --- 5) Initialsie ensemble in Data-Assim directory
        # ----------------------------------------------
        print("\nInitialise data-assim Ensembele-folders (copy control in <<.../data_assim/run/...>>)")
        self.initalise_ensemble_folders(
            control_nml_folder=self.folder_da_ctrl, 
            n_members=self.n_members,
            plusminus_perturbation=self.plusminus_members)
        
        # ==========================================================================================================
        # --- 6) Run spinup to create data_assim control I.C.
        # ----------------------------------------------
        print("\nInitialise Ensembele fodlers by copying control")
        
        # --- 6.1) Define names and directories
        t0_da_ic    = self.t0_da.strftime("%Y%m%d%H%M")
        fname_ic_da = f"graspInRestart_{t0_da_ic}.000.nc"
        bv_dir_ctrl_nml = self.da_spinup_dir
        da_dir_ctrl_nml = self.folder_da_ctrl

        
        # --- 6.1) Run Control SpinUp simulation + Copy restart file to Data-Assimilation directory
        self.run_spinup_simulation(src_nml_file=bv_dir_ctrl_nml, nml_fname="graspIn.000.nml")
        
        # --- 6.3) Copy graspOutRestart file as graspInRestart for control directoroy
        fname_src = "graspOutRestart.000.nc"
        self._copy_restart_file(
            srcdir=bv_dir_ctrl_nml, 
            destdir=da_dir_ctrl_nml,
            filename_src=fname_src,
            filename_dest=fname_ic_da)

        # --- 6.4) Rename graspOutRestart.000.nc s.t. it is easily findable for later purposes
        #               and won't get deleted by clean-up function (that deletes all files starting with grasp...)
        rename_graspOutRestart:str="IC_control_t0.000.nc"
        if rename_graspOutRestart is not None:
            fname_befor = bv_dir_ctrl_nml / fname_src
            fname_after = bv_dir_ctrl_nml / rename_graspOutRestart
            fname_befor.rename(fname_after) 
        

        # ==========================================================================================================
        # --- 7) Copy Restart file of each member to data_assim/run folder
        # ----------------------------------------------
        print(f"\n\nInitialise ensemble members in <<.../data_assim/run/...>>:")
        print("----------------------------------------------------------")
        for m_nr in range(1, self.n_members+1):
    
            # Save file in designated folder
            self.initial_condition_transfer(
                path_bv_ctrl=self.bv_simdir_dir,
                path_da_ctrl=self.folder_da_ctrl,
                member_nr=m_nr,
                fname_out_bv=fname_ic_da,
                fname_in_da=fname_ic_da,
                create_pm_pert=self.plusminus_members,
                verbose=1,
                rescale=True,
                rename_ic_file=True
            )


        # --- Rename last graspInRestart (control)
        old_file = self.bv_simdir_dir / fname_ic_da
        new_file = self.bv_simdir_dir / "graspIC_t0.000.nc"
        os.rename(old_file, new_file)

        
        # --- 6) Save summary of dataset
        self.save_summary_ds(simdata=False, spectra_enspert=True)
        self.cleanup_simdata(base_dir_run=str(self.bv_simdir_dir), fname_pattern="graspOut")
