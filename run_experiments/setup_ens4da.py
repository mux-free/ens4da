import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import sys

# --- Own Modules
from create_exp_name import create_experiment_name
from aspforge_handler import AspforgeHandler
sys.path.append("/home/maxf/projects/REFORM/src/utils")
import utils_aspire


#=========================================================================================================================#
"""
Responsibilities of this script:
--------------------------------

    1) Create experiment folder ( .exp_dir / date / exp_name / )
    
    2) Read config file (where i specify exp details), extract info and tranlsate to aspfore (for simulation and spinup)
        2.1) For breeding method also create bv folder 
        2.2) Addiitonal aspforge file for spinup and simulation of breeding runs
    
    3) Whiffle task run <all-aspfore-files>

"""
#=========================================================================================================================#

class BaseSetUp:
    def __init__(self, yml_path: Path):

        # --- Load Config file
        self.yml_path = Path(yml_path)
        self.config   = utils_aspire.load_yml(yml_file=self.yml_path)
        
        # --- Extract info from config file
        self.ensgen_method = self._extract_experiment_type()
                
        # ---- Get date and name of experiment 
        self.experiment_date = self.config["TIMING"]["t0"].replace("/","")
        self.experiment_id   = create_experiment_name(config=self.config, ensgen_method=self.ensgen_method)

        # ---- Extract timing (that is always true --> i.e. for breeding and DA)
        self.t0_da     = datetime.strptime(self.config["TIMING"]["t0"], "%Y/%m/%d/%H")
        self.dt_spinup = pd.Timedelta(self.config["RUN"]["dt_spinup"]).total_seconds() 
        
        # ---- Hanlde directroy names
        self._extract_directories() 

    ## *******************************************************************************************
    ## -- Init methods
    ## -------------
    def _extract_experiment_type(self):
        """ Note which type experiment it is (BV or Assimilation or NMC or Red/White-Noise) """
        valid_methods = {"BV"        : "BV",
                         "WHITENOISE": "WhiteNoise",
                         "REDNOISE"  : "RedNoise",
                         "NMC"       : "NMC",
                         "ERA5ENS"   : "ERA5Ens"
                         }
        # Check if specified EnsGen Method is valid
        ensgen_method = self.config["ENSEMBLE_GENERATION"]["ensgen_method"].upper()
        if ensgen_method not in valid_methods:
            raise ValueError(f"Invalid experiment type: {ensgen_method} in {self.yml_path}. "
                             f"Valid types: {list(valid_methods.keys())}")
        # If method is valid, return standardized name
        return valid_methods[ensgen_method]

    def _extract_directories(self):
        """ Get all important directories """
        # --- Get paths for folders
        self.base_dir          = Path(self.config["PATHS"]["base_dir"])
        self.experiment_dir    = self._create_experiment_directory(self.base_dir)
        self.dir_defaultfolder = Path(__file__).resolve().parent / "default_folder"
        
        # --- Update config file with experiment directory
        self.config["PATHS"]["experiment_dir"] = self.experiment_dir
        

    ## *********************************************************************************************
    ## -- Handle folder initialsation (copy default folder to right location and give correct name)
    ## ------------
    def _create_experiment_directory(self, base_dir:Path):
        yyyymmdd_hh = self.experiment_date[:-2] + "_" + self.experiment_date[-2:]
        return base_dir / "experiments" / yyyymmdd_hh / self.experiment_id


    ## *********************************************************************************************
    ## -- ASPFORGE manipulation -- basics
    ## ------------
    # --- Specify domain-dict
    def get_domain_dict(self):
        return self.config["DOMAIN"]
    
    # --- Specify microphysics
    def get_microphysics_switch(self):
        self.mp_switch = self.config["RUN"]["MICROPHYSICS"]
    
    # --- Fucntion API to Whiffle Task Run Aspforge file
    def taskrun_aspforge(self, folders, fname):
        faspforge = self.experiment_dir / folders / fname
        utils_aspire.aspforge_task_run(aspforge_file=faspforge)
#==================================================================================================================

class DataAssimilationSetUp(BaseSetUp):
    """Provides methods to process aspforge.yml files and run aspire."""

    def __init__(self, yml_path):
        super().__init__(yml_path)
        # Get timing for simulations
        self._extract_timing()

    ## *******************************************************************************************
    ## -- Init methods
    ## -------------
    def _extract_timing(self):
        """ Extract timing variables from config file information"""
        
        # --- 1) Extract ensgen details: cycle length (IN SECONDS!)
        assim_info = self.config["ASSIMILATION"]
        self.n_cycles = assim_info["n_cycles"]
        self.dt_cycle = pd.Timedelta(assim_info["dt_cycle"]).total_seconds()
        self.dt_pred  = pd.Timedelta(assim_info["dt_pred"]).total_seconds()
        
        # --- 2) Define total time of assimilation + prediction-step
        self.ttot_da = self.dt_cycle * self.n_cycles + self.dt_pred
        
        # --- 3) Extract spinup timing
        self.t0_spinup_da = self.t0_da - timedelta(seconds=self.dt_spinup)
        self.dt_spinup    = pd.Timedelta(self.config["RUN"]["dt_spinup"]).total_seconds() 


    ## *******************************************************************************************
    ## -- Aspforge Modification
    ## -------------
    def _get_aspforge_timing_da(self, spinup_flag:bool=False) -> dict:
        """ Retrieves timing of simulations """
        timing_dict = {}
        if spinup_flag:
            timing_dict["t_start"]      = self.t0_spinup_da
            timing_dict["total_time_s"] = int(self.dt_spinup)
        else:
            timing_dict["t_start"]      = self.t0_da
            timing_dict["total_time_s"] = int(self.ttot_da)
        return timing_dict
        

    def update_aspforge_simulation_da(self, spinup_flag:bool):
        """ Stears aspforge handler for simulations runs (not spin-up) """
        
        # SavePath
        folder = "spinup" if spinup_flag else "run"
        save_dir = self.experiment_dir / "data_assim" / folder
        save_dir.mkdir(parents=True, exist_ok=True)
        # Aspforge-defailt file
        f_aspforge = self.dir_defaultfolder / "aspforge.yml"

        # Init API to aspforge.yml
        aspforge_handler = AspforgeHandler(out_dir=save_dir, aspforge_dir=f_aspforge)

        ## --- 1) Collect Information
        # -- Timing
        timing_dict = self._get_aspforge_timing_da(spinup_flag)
        # -- Simdata
        if spinup_flag:
            simdata_dict = {"dtav": 60, "dtwrite": 1800, "lactive": 1, "var": "u[0,0,0]"}
        else:
            simdata_dict = self.config["ASSIMILATION"]["STATSIMDATA"]
        # -- Restart Logic
        rs_dtcycle = self.dt_spinup if spinup_flag else self.dt_cycle
        read_rs    = 0 if spinup_flag else 1
        # -- Aspforge Name
        fname = "spinup" if spinup_flag else "da"
        
        # --- 2) Update domain + MicroPhysics
        aspforge_handler.update_domain(self.get_domain_dict())

        # --- 3) Update Rest
        aspforge_handler.update_aspforge(
            t_start=timing_dict["t_start"],
            total_time_s=timing_dict["total_time_s"],
            statsimdata_dict=simdata_dict,
            read_restart_active=read_rs,
            dtwrite_restart=int(rs_dtcycle),
            yml_filename_appendix=fname
        )


    ## *****************************************************************************************************************************************
    ## -- Call 
    ## ------------
    def __call__(self):
                
        # --- 1) Save config file
        yml_file = self.config
        
        # --- 2) Update aspforge 
        self.update_aspforge_simulation_da(spinup_flag=True)
        self.update_aspforge_simulation_da(spinup_flag=False)

        # --- 3) Process aspforge files (whiffle task run ...)
        print("DA spin-up:")
        self.taskrun_aspforge(folders="data_assim/spinup", fname="aspforge_spinup.yml")
        print("DA run:")
        self.taskrun_aspforge(folders="data_assim/run", fname="aspforge_da.yml")

        # --- 4) Save config file to experiment folder
        utils_aspire.save_yml(data=yml_file, 
                              save_path=self.experiment_dir, 
                              fname="config.yml")



class BreedingSetup(BaseSetUp):
    """ 
    If the ensemble is generated by breeding, additional simulations are necessary to create the BV perturbations.

    This class must be called after DataAssimilationSetup(). It will then initialise a breeding folder and set-up the correct aspforge file there!
    """

    def __init__(self, yml_path):
        super().__init__(yml_path)
        # --- Update timing based on breeding cycle
        self._extract_bv_timing()
        

    def _extract_bv_timing(self):
        """ Extract timing variables from config file information"""
        # --- 1) Extract section wiht Breeding Info from config file
        bv_details = self.config["ENSEMBLE_GENERATION"]["BV"]

        # --- 2) Extract BV timing: cycle length and number of cycles
        self.dt_cycle_bv = pd.Timedelta(bv_details["dt_cycle"]).total_seconds()
        self.n_cycles_bv = bv_details["n_cycles"]  

        # --- 3) Calculate breeding start-time and total breeding period
        self.ttot_bv = self.dt_cycle_bv * self.n_cycles_bv
        self.t0_bv   = self.t0_da + timedelta(seconds=-self.ttot_bv)

        # --- 4) Extract spinup timing
        self.t0spinup_bv = self.t0_bv - timedelta(seconds=self.dt_spinup)


    ## *******************************************************************************************
    ## -- Aspforge Modification
    ## -------------
    def _get_aspforge_timing_bv(self, spinup_flag:bool=False) -> dict:
        """ Retrieves timing of simulations """
        timing_dict = {}
        if spinup_flag:
            timing_dict["t_start"]      = self.t0spinup_bv
            timing_dict["total_time_s"] = int(self.dt_spinup)
        else:
            timing_dict["t_start"]      = self.t0_bv
            timing_dict["total_time_s"] = int(self.ttot_bv)
        return timing_dict
        
    def update_aspforge_simulation_bv(self, spinup_flag:bool):
        """ Stears aspforge handler for simulations runs (not spin-up) """
        
        # SavePath
        folder = "spinup" if spinup_flag else "run"
        save_dir = self.experiment_dir / "breeding" / folder
        save_dir.mkdir(parents=True, exist_ok=True)

        # Aspforge-defailt file
        f_aspforge = self.dir_defaultfolder / "aspforge.yml"

        aspforge_handler = AspforgeHandler(out_dir=save_dir, aspforge_dir=f_aspforge)

        ## --- 1) Collect Information
        # -- Timing
        timing_dict = self._get_aspforge_timing_bv(spinup_flag)
        # -- Simdata
        if spinup_flag:
            simdata_dict = {"dtav": 60, "dtwrite": 1800, "lactive": 1, "var": "u[0,0,0]"}
        else:
            simdata_dict = self.config["ENSEMBLE_GENERATION"]["BV"]["STATSIMDATA"]
        # -- Restart Logic
        rs_dtcycle = self.dt_spinup if spinup_flag else self.dt_cycle_bv
        read_rs    = 0 if spinup_flag else 1
        # -- Aspforge Name
        fname = "spinup" if spinup_flag else "bv"
        
        # --- 2) Update domain + MicroPhysics
        aspforge_handler.update_domain(self.get_domain_dict())

        # --- 3) Update Rest
        aspforge_handler.update_aspforge(
            t_start=timing_dict["t_start"],
            total_time_s=timing_dict["total_time_s"],
            statsimdata_dict=simdata_dict,
            read_restart_active=read_rs,
            dtwrite_restart=int(rs_dtcycle),
            yml_filename_appendix=fname
        )

    ## *****************************************************************************************************************************************
    ## -- Call 
    ## ------------
    def __call__(self):
        # --- 1) Update aspforge 
        self.update_aspforge_simulation_bv(spinup_flag=True)
        self.update_aspforge_simulation_bv(spinup_flag=False)
        # --- 2) SetUp simulations by running aspforge files
        print("BV spin-up:")
        self.taskrun_aspforge(folders="breeding/spinup", fname="aspforge_spinup.yml")
        print("BV run:")
        self.taskrun_aspforge(folders="breeding/run", fname="aspforge_bv.yml")




if __name__ == "__main__":

    # Configs for EnsGen and DA
    print("\n**************************************************")
    print(f"SETUP ENSEMBLE GENERATION METHOD AND SPIN-UP LOGIC")
    print("**************************************************")

    # --- 1) Load Config
    base_dir    = Path("/home/maxf/projects/REFORM/src/ensemble4da/run_experiments")
    config_file = base_dir / "config.yml"

    # --- 2) SetUp DataAssimilation / Prediction Runs
    sim_setup = DataAssimilationSetUp(config_file)
    sim_setup()
    
    # --- 3) If method is breeding, additional setup must be run
    if sim_setup.ensgen_method == "BV":
        bv_setup = BreedingSetup(config_file)
        bv_setup()


    print("\n\t=======================================================")
    print("\t###                  End of script                  ###")
    print("\t=======================================================\n")
    


