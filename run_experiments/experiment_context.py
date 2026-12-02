from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd


valid_experimetns_dict = {
    "BV":"BV", 
    "NMC":"NMC", 
    "ERA5Ens":"ERA5Ens", 
    "RedNoise":"RedNoise", 
    "WhiteNoise":"WhiteNoise", 
    "DA":"DA",
    "HYBRID_NMC_BV":"Hybrid_NMC_BV",
    "HYBRID_ERA_BV":"Hybrid_ERA_BV",
    "HYBRID_RN_BV":"HYBRID_RN_BV",
    } 





@dataclass(frozen=True, slots=True)  # Note slots=True, helps to make datalcass faster int erms of attribute acess
class ExperimentContext:
    """
    Immutable container for all constants of the EnsGen methods 
    that both the EnsembleConductor and every MemberNanny need.
    """
    config: dict = field(repr=False)


    # ----------------------------
    # -- Set all the attributes
    # ----------------------------
    
    # --- 1) experiment type 
    exptype: str        = field(init=False)     # [BV, RAND(white/red), NMC, ERA5], [DA]
    VALID_EXPERIMENTS   = valid_experimetns_dict
    perturb_dict:dict   = field(init=False)

    # --- 2) Run specification
    n_members: int         = field(init=False)
    n_members_tot: int     = field(init=False)
    plusminus_members:bool = field(init=False)
    
    # --- 3) Timing
    dt_spinup: int    = field(init=False)
    t0_da:   datetime = field(init=False)   # TIMING.t0_da from YAML
    tstart:  datetime = field(init=False)   # TIMING.t0_da from YAML
    n_cycles_da: int  = field(init=False)
    dt_cycle_da:float = field(init=False)
    dt_pred_da: float = field(init=False)    
    t0_pred: datetime = field(init=False)
    tend_pred:datetime= field(init=False)
    
    # Paths
    path_dict: dict    = field(init=False) # dict that holds directories for sim & spinup (Either for DataAssim or BV)
    aspire_image: Path = field(init=False) # singularity image
    da_ctrl_path: Path = field(init=False)

    # ----------------------------------------------
    # --- 2) DA specifics
    radius: int       = field(init=False)
    vert_loc:int|None = field(init=False)
    inflation: float  = field(init=False)
    mode_4d_3d: str   = field(init=False)
    r2: float         = field(init=False)
    rtpp: float|bool  = field(init=False)
    state_vars: list  = field(init=False)
    da_obs_names:list = field(init=False)
    val_obs_names:list= field(init=False)

    # --- 4) Domain
    x_subdomain_isel: slice = field(init=False)
    y_subdomain_isel: slice = field(init=False)
    z_subdomain_isel: slice = field(init=False)



    # ----------------------------
    # -- Actual initisation --> As data-class is frozen, use __setattr__
    # ----------------------------
    def __post_init__(self):
        config = self.config
        # --- 1) experiment type 
        ensgen_method = config["ENSEMBLE_GENERATION"]["ensgen_method"]
        if ensgen_method not in self.VALID_EXPERIMENTS:
            raise ValueError(f"Invalid experiment type: {ensgen_method}")
        exptype      = self.VALID_EXPERIMENTS[ensgen_method]
        perturb_dict = config["ENSEMBLE_GENERATION"]["PERTURBATION"]["pert_values"]

        # --- 2) Run specification
        n_members = config["RUN"]["n_members"]
        plusminus_members = config["RUN"]["plusminus_members"]
        n_members_tot = 2*n_members if plusminus_members else n_members

        # --- 3) TIMING
        dt_spinup   = pd.Timedelta(config["RUN"]["dt_spinup"]).total_seconds()
        t0_da       = datetime.strptime(config["TIMING"]["t0"], "%Y/%m/%d/%H")
        n_cycles_da = config["ASSIMILATION"]["n_cycles"]
        dt_cycle_da = pd.Timedelta(config["ASSIMILATION"]["dt_cycle"]).total_seconds()
        dt_pred_da  = pd.Timedelta(config["ASSIMILATION"]["dt_pred"]).total_seconds()
        t0_pred     = t0_da + timedelta(seconds=n_cycles_da*dt_cycle_da)
        tend_pred   = t0_pred + timedelta(seconds=dt_pred_da)
        
        # --- 4) Paths
        path_dict = dict(
            simdir = Path(self.config["PATHS"]["experiment_dir"]) / "data_assim" / "run",
            spinup = Path(self.config["PATHS"]["experiment_dir"]) / "data_assim" / "spinup"
            )
        da_ctrl_path = Path(self.config["PATHS"]["experiment_dir"]) / "data_assim" / "run" / t0_da.strftime("%Y/%m/%d/%H")

        # --- 5) DA specifications
        radius        = config["ASSIMILATION"]["LETKF"]["loc_radius"]
        vert_loc      = config["ASSIMILATION"]["LETKF"]["loc_vertical"]
        inflation     = config["ASSIMILATION"]["LETKF"]["inflation"]
        mode_4d_3d    = config["ASSIMILATION"]["LETKF"]["mode_4d_3d"]
        state_vars    = config["ASSIMILATION"]["LETKF"]["state_vars"]
        rtpp          = config["ASSIMILATION"]["LETKF"]["rtpp"]
        r2            = config["ASSIMILATION"]["OBSERVATIONS"]["R2"]
        da_obs_names  = config["ASSIMILATION"]["OBSERVATIONS"]["assimilation_stations"]
        val_obs_names = config["ASSIMILATION"]["OBSERVATIONS"]["validation_stations"]
    
        # --- 6) Domain
        x_subdomain_isel = slice(*config["ASSIMILATION"]["LETKF"]["DOMAIN"]["x_subdomain_isel"])
        y_subdomain_isel = slice(*config["ASSIMILATION"]["LETKF"]["DOMAIN"]["y_subdomain_isel"])
        z_subdomain_isel = slice(*config["ASSIMILATION"]["LETKF"]["DOMAIN"]["z_subdomain_isel"])


        # --- 6)  __init__             Set fields as attribtues (must be done in this way, as we specify contex to be immmutable dataclass)
        object.__setattr__(self, "exptype",           exptype)
        object.__setattr__(self, "n_members",         n_members)
        object.__setattr__(self, "n_members_tot",     n_members_tot)
        object.__setattr__(self, "perturb_dict",      perturb_dict)        
        object.__setattr__(self, "plusminus_members", plusminus_members)
        object.__setattr__(self, "n_cycles_da",       n_cycles_da)
        object.__setattr__(self, "dt_cycle_da",       dt_cycle_da)
        object.__setattr__(self, "dt_pred_da",        dt_pred_da)
        object.__setattr__(self, "dt_spinup",         dt_spinup)
        object.__setattr__(self, "t0_da",             t0_da)
        object.__setattr__(self, "tstart",            t0_da)
        object.__setattr__(self, "t0_pred",           t0_pred)
        object.__setattr__(self, "tend_pred",         tend_pred)
        object.__setattr__(self, "path_dict",         path_dict)
        object.__setattr__(self, "da_ctrl_path",      da_ctrl_path)
        object.__setattr__(self, "aspire_image",      Path(self.config["PATHS"]["singularity_image"]))
        # -- DA specifics
        object.__setattr__(self, "radius",            radius)
        object.__setattr__(self, "vert_loc",          vert_loc)
        object.__setattr__(self, "inflation",         inflation)
        object.__setattr__(self, "mode_4d_3d",        mode_4d_3d)
        object.__setattr__(self, "state_vars",        state_vars)
        object.__setattr__(self, "rtpp",              rtpp)
        object.__setattr__(self, "r2",                r2)
        object.__setattr__(self, "da_obs_names",      da_obs_names)
        object.__setattr__(self, "val_obs_names",     val_obs_names)
        object.__setattr__(self, "x_subdomain_isel",  x_subdomain_isel)
        object.__setattr__(self, "y_subdomain_isel",  y_subdomain_isel)
        object.__setattr__(self, "z_subdomain_isel",  z_subdomain_isel)




@dataclass(frozen=True, slots=True)
class BreedingContext:
    """
    Immutable container for all constants of the EnsGen methods 
    that both the EnsembleConductor and every MemberNanny need.
    """
    config: dict = field(repr=False)
    
    # --- 1) Run specification
    n_members: int         = field(init=False)
    plusminus_members:bool = field(init=False)  
    
    # --- 2) Breeding run specifications
    dt_cycle_bv: int = field(init=False)
    n_cycles_bv: int = field(init=False)
    red_noise: bool  = field(init=False)

    norm: str = field(init=False)
    
    kernel_size: int|list[int] = field(init=False)
    fix_kernel_size: bool      = field(init=False)
    

    # --- 3) Timing
    dt_spinup: int    = field(init=False)
    t0_bv:   datetime = field(init=False)   # start of first breeding cycle
    t0_da:   datetime = field(init=False)   # TIMING.t0_da from YAML
    tstart:  datetime = field(init=False)   # TIMING.t0_da from YAML
    t_spinup:datetime = field(init=False)
    
    # --- 4) Paths
    path_dict: dict     = field(init=False)   # dict that holds directories for sim & spinup (Either for DataAssim or BV)
    folder_da_ctrl:Path = field(init=False)   # dict that holds directories for sim & spinup (Either for DataAssim or BV)
    folder_da_spinup:Path = field(init=False) # dict that holds directories for sim & spinup (Either for DataAssim or BV)
    aspire_image: Path  = field(init=False)   # singularity image
    
    # --- 5) perturbations specifics
    perturb_dict: dict = field(init=False)


    # Actually init stuff here
    def __post_init__(self):
        config = self.config    
        
        # --- 1) Run specification
        n_members         = config["RUN"]["n_members"]
        plusminus_members = config["RUN"]["plusminus_members"]
        
        # --- 2) Breeding run specifications
        dt_cycle_bv = pd.Timedelta(config["ENSEMBLE_GENERATION"]["BV"]["dt_cycle"]).total_seconds()
        n_cycles_bv = config["ENSEMBLE_GENERATION"]["BV"]["n_cycles"]

        norm = config["ENSEMBLE_GENERATION"]["BV"]["norm"]

        ## Handle variable kernel_size
        kernel_size = config["ENSEMBLE_GENERATION"]["BV"]["GW_LOCAL_RESCALING"]["kernel_size"] 
        fix_kernel_size = True if isinstance(kernel_size, list) else False

        # --- 3) TIMING
        dt_spinup = pd.Timedelta(config["RUN"]["dt_spinup"]).total_seconds()
        t0_da     = datetime.strptime(config["TIMING"]["t0"], "%Y/%m/%d/%H")
        t_su_da   = t0_da - timedelta(seconds=dt_spinup) 
        t0_bv     = t0_da - timedelta(seconds=dt_cycle_bv*n_cycles_bv)
        t_spinup  = t0_bv - timedelta(seconds=dt_spinup) 
        
        # --- 4) Paths
        path_dict = dict(
            simdir = Path(self.config["PATHS"]["experiment_dir"]) / "breeding" / "run",
            spinup = Path(self.config["PATHS"]["experiment_dir"]) / "breeding" / "spinup",
            )
        folder_da_ctrl   = Path(self.config["PATHS"]["experiment_dir"]) / "data_assim" / "run" / t0_da.strftime("%Y/%m/%d/%H")
        folder_da_spinup = Path(self.config["PATHS"]["experiment_dir"]) / "data_assim" / "spinup" / t_su_da.strftime("%Y/%m/%d/%H")
        
        # --- Perturbation deetails
        perturb_dict = config["ENSEMBLE_GENERATION"]["PERTURBATION"]["pert_values"]
        red_noise    = config["ENSEMBLE_GENERATION"]["BV"]["red_noise"]
        
        #######   __init__    Set fields as attribtues (must be done in this way, as we specify contex to be immmutable dataclass)
        object.__setattr__(self, "dt_spinup",         dt_spinup)
        object.__setattr__(self, "t_spinup",          t_spinup)
        object.__setattr__(self, "dt_cycle_bv",       dt_cycle_bv)
        object.__setattr__(self, "n_cycles_bv",       n_cycles_bv)
        object.__setattr__(self, "norm",              norm)
        object.__setattr__(self, "kernel_size",       kernel_size)
        object.__setattr__(self, "fix_kernel_size",   fix_kernel_size)
        object.__setattr__(self, "t0_da",             t0_da)
        object.__setattr__(self, "tstart",            t0_bv)
        object.__setattr__(self, "t0_bv",             t0_bv)
        object.__setattr__(self, "n_members",         n_members)
        object.__setattr__(self, "plusminus_members", plusminus_members)
        object.__setattr__(self, "path_dict",         path_dict)
        object.__setattr__(self, "folder_da_ctrl",    folder_da_ctrl)
        object.__setattr__(self, "folder_da_spinup",  folder_da_spinup)
        object.__setattr__(self, "perturb_dict",      perturb_dict)
        object.__setattr__(self, "red_noise",         red_noise)
        object.__setattr__(self, "aspire_image",      Path(self.config["PATHS"]["singularity_image"]))
        

