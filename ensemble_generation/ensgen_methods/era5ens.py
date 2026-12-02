import xarray as xr
import numpy as np

from datetime import datetime
from pathlib import Path
import subprocess
import glob
import os

# Add .../REFORM/src to sys.path, s.t. i can improt my own modelus!!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# --- OWN MODULES
from ensemble4da.ensemble_generation.member_nanny import MemberNanny



class ERA5Ens(MemberNanny):
    """
    Represents one ensemble member that is perturbed with ERA5-Ensemble Perturbation
    """
    def __init__(self, 
                 context, 
                 member_nr: int, 
                 t_init: datetime,
                 ):
        
        super().__init__(context, member_nr)

        # Inits and short-hands
        self.experiment_dir: Path        = Path(self.context.config["PATHS"]["experiment_dir"])
        self.folder_era5ens_on_grasp:str = f"{self.experiment_dir}/era5ens_on_grasp/"
        self.t0_spinup: datetime  = t_init
        self.spinup_dir: Path     = self.context.path_dict["spinup"] / t_init.strftime("%Y/%m/%d/%H")
    

        # Update timing based on the new start-time
        self.update_timing(tstart_window=self.t0_spinup, dt_run=self.dt_spinup)

        # Set paths where era5ens are stored
        self.era5ens_dir = Path(context.config["PATHS"]["era5ens_dir"])
        self.add_negpert = False # Add plus-minus perturbations


    @staticmethod
    def call_prepare_era5ens(
            graspInNWP:str|Path, 
            folder_era5:str|Path, 
            t0:datetime, 
            dt:int,
            era5ens_dir:str|Path, 
            add_negpert:bool,
            env_name="ecmwf_env"
            ) -> None:
        """ 
        This function runs a script that prepares the ERA5 ensemble.
        It checks whether data as reuqested time is available, else, data is downloaded via cdsapi

        Parameters:
        -----------
        graspInNWP (str):     Path to the refereence graspInNWP.000.nc which ERA5Ens should be interpolated to
        folder_era5 (str):    Folder where all ensemble members are stored
        t0          (str):    YYYY-MM-DD HH:MM or YYYY-MM-DDTHH:MM  Start-time, first ERA5Ens step
        dt           (str):   3h OR 600s ect.       Duration needed for ERA5Ens
        era5ens_dir (str):    Base path where era5 ens is saved 
        
        Retruns:
        -------
        - xr.Dataset fo all era5ens members inteprolated to graspInNWP timing and gird
        """

        # --- Get path of curent script
        BASE_DIR = Path(__file__).resolve().parent

        # --- Build relative path to target script
        get_era5_py = BASE_DIR / "helpers" / "era5_downscale" / "prepare_era5ens.py"

        # --- Get conda-env name that can handle ecmwf operations (i entered dependency-hell when i tried to install cdsapi in my usual virtual env)
        conda = os.environ.get("CONDA_EXE", "conda")
        # --- Create command
        cmd = [
            conda, "run", "-n", env_name,
            "python", str(get_era5_py),
            "--graspInNWP", str(graspInNWP),
            "--t0", t0.strftime("%Y/%m/%d/%H"),
            "--dt", f"{dt}s",
            "--folder_era5", str(folder_era5),
            "--era5ens_dir", str(era5ens_dir),
            "--zcoord", "agl",
        ]
        if add_negpert:
            cmd.append("--add_negpert")
        # --- Run command to create ensemble ds
        subprocess.run(cmd, check=True)


    def call_era5ens_prepare(self): 
        """
        Function that prepares entire ERA5-Ensemble

        ONLY call once!!!
        """
        # --- 1) Specify where interpolated ERA5-Ensemble should be saved
        if not os.path.exists(self.folder_era5ens_on_grasp):
            os.makedirs(self.folder_era5ens_on_grasp)
        
        # --- 2) Load graspInNWP
        ds_graspInNWP = f"{self.spinup_dir}/graspInNWP.000.nc"

        # --- 3) Call function to create interpolated ERA5 Ensemble
        ERA5Ens.call_prepare_era5ens(
            graspInNWP=ds_graspInNWP, 
            folder_era5=self.folder_era5ens_on_grasp,
            t0=self.t0_spinup, 
            dt=self.dt_spinup,
            add_negpert=self.add_negpert,
            era5ens_dir=self.era5ens_dir
            )


    def save_era5_ensemble_on_grasp(self):
        """ Add Perturbations from ERA5-ensemble to graspInNWP """

        # --- 1) Extract current member ID
        m_id = f"_m{str(self.member_nr).zfill(2)}"

        # --- 1) Load all ensemble members and store them in a list
        ds_era5ens = xr.open_dataset(f"{self.folder_era5ens_on_grasp}/graspInNWP{m_id}.nc")

        member_folder = f"{self.spinup_dir}{m_id}"
        # Save member
        ds_era5ens.to_netcdf(
            f"{member_folder}/graspInNWP.000.nc",
            engine="netcdf4",
            format="NETCDF4_CLASSIC"
        )




    def initiate_ensemble_member(self, ds_ctrl_ic:xr.Dataset|None):
        """
        Override method to create random noise ensemble member!
        For each ensemble member do following steps:

            1) Create Perturbations / Or load them from somewhere
            2) Add perturbations to control I.C. file
            3) Save ensemble-member I.C. file in member-dir. (as graspInRestart file)
        
        """

        print(f"\t\tEnter function to create era5 perts")

        # --- 1) Check if ERA5Ens is alread prepared
        # LOGIC: First era5ens_on_grasp folder must exist, then there must be as many .nc files as we have ens-members
        era5ens_setup = False
        # -- 1.1) Folder exists
        if not Path(self.folder_era5ens_on_grasp).is_dir():
            era5ens_setup = True
        else:
            nc_files = sorted(glob.glob(f"{self.folder_era5ens_on_grasp}/*.nc"))
            if len(nc_files) != self.n_members:
                era5ens_setup = True
            else:
                print("ERA5 Ensemble already prepared and ready")

        print(f"\t\tStart downloading era5ens")
        # --- 2) In first run, prepare ERA5Ensemble
        if era5ens_setup:
            self.call_era5ens_prepare()

        # --- 3) For current member, update graspIn.NWP file
        self.save_era5_ensemble_on_grasp()

        




