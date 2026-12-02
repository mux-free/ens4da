import yaml
from pathlib import Path
from datetime import datetime
from typing import List

# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# -- Own Modules
from experiment_context import ExperimentContext
import setup_ens4da as setup
from ensemble4da.ensemble_generation.create_ensemble import create_ensemble
from ensemble4da.assimilation.assimilation_conductor import AssimilationConductor
from ensemble4da.run_experiments.calc_summary import save_summary_ds, cleanup_simdata

from ensemble4da.evaluation.plot_indiv_case import plot_case

import argparse


## ==============================================================================================================
## FUNCTIONS:
## ----------

## --- Load and save config file
def _load_config(ymlpath:Path):
    """ Load config.yml file """
    with ymlpath.open("r") as file:
        return yaml.safe_load(file)

def _save_config(ymlpath:Path, data):
    with open(ymlpath, 'w') as outfile:
        yaml.safe_dump(data, outfile, default_flow_style=False, sort_keys=False,)


# --- SetUp checkpoint file for each date:
def init_checkpoint_yml(
        checkpoint_file:Path, 
        ensemble_types:List[str]=["BV", "NMC", "ERA5Ens","RedNoise", "WhiteNoise"]
        ) -> None:
    """ Init check-point yml file """

    # Create parent directories if they do not exist
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)

    data = {}
    data["date_done"] = False
    for ens_type in ensemble_types:
        data[ens_type] = {
            "setup_done": False,
            "ensgen_done": False,
            "assim_done": False,
            "saved_and_clean": False
        }
    
    with open(checkpoint_file, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)



def update_checkpoint_experiment(checkpoint_file:str|Path, ens_type:str, stage:str, value:bool=True):
    """ Update a checkpoint file """
    with open(checkpoint_file, "r") as f:
        data = yaml.safe_load(f)
    # Update
    data[ens_type][stage] = bool(value)
    
    with open(checkpoint_file, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

def update_checkpoint_date(checkpoint_file:str|Path, value:bool=True):
    """ Update a checkpoint file """
    with open(checkpoint_file, "r") as f:
        data = yaml.safe_load(f)
    data["date_done"] = bool(value)
    with open(checkpoint_file, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
## ==============================================================================================================




# --- PATHS
base_dir_src = Path("/home/maxf/projects/REFORM/src/ensemble4da/run_experiments")
base_dir_exp = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments")


# --- Default CONFIG file:
config_path  = base_dir_src / "config.yml"
config = _load_config(config_path)


# --- LOAD ALL DATES
with open(base_dir_exp / "date_list.txt", encoding="utf-8") as f:
    dates = f.read().splitlines()



# --- Make functionality to reverse date-list
#       NOTE: This is because i can work on two sperate machine, one works from start->end, other works from end->start to avoid double computations
parser = argparse.ArgumentParser()
parser.add_argument(
    "--reverse_dates",
    type=lambda x: x.lower() == "true",
    default=False,
    help="Set to true or false (default: false)"
)
args = parser.parse_args()

dates = dates[::-1] if args.reverse_dates else dates
# ************************************************************************


# *****************************************************************
# *** LOOP OVER ALL DATES
# *****************************************************************
ENSGEN_METHODS = ["BV"]
ENSGEN_METHODS = ["BV", "NMC", "ERA5Ens", "RedNoise", "WhiteNoise"]

# dates = ["2025/02/01/11"]
dates = ["2025/08/05/14"]

for date in dates:
    # --- Create checkpoint-file if not exists
    timestamp = datetime.strptime(date, "%Y/%m/%d/%H")
    exp_date  = timestamp.strftime("%Y%m%d_%H")
    checkpoint_file = base_dir_exp / exp_date / "checkpoint.yml"
    if not checkpoint_file.is_file():
        init_checkpoint_yml(checkpoint_file)

    # --- Load checkpoint file & if date has been processed, continue
    cfg = _load_config(checkpoint_file)

    
    date_done: bool = cfg.get("date_done", False)
    if date_done:
        print(f"Date {exp_date} has already been processed, continue ...")
        continue
    
    
    print(f"\nPROCESSING DATA: {date}\n**********************************")

    # *************************************************************
    # *** LOOP OVER ALL Ensemble Generation Methods
    # *************************************************************
    for ensgen_method in ENSGEN_METHODS:
        
        # --- Check progress of current file
        checkpoints = cfg[ensgen_method]
        setup_done: bool  = checkpoints.get("setup_done", False)
        ensgen_done: bool = checkpoints.get("ensgen_done", False)
        assim_done: bool  = checkpoints.get("assim_done", False)
        saved_and_clean: bool = checkpoints.get("saved_and_clean", False)


        # --- Modify config entires (config in src directory)
        config = _load_config(config_path)
        config["TIMING"]["t0"] = date
        config["ENSEMBLE_GENERATION"]["ensgen_method"] = ensgen_method
        # --- Save Config file back
        config_path_tmp = base_dir_src / "config_tmp.yml"
        _save_config(config_path_tmp, config)
    

        # **********************************************************************************************************
        # #######        STEP 1: SETUP ASPFORGE STUFF AND SIMULATIONS              ##############
        # **********************************************************************************************************
        # Configs for EnsGen and DA
        ensgen_method = config["ENSEMBLE_GENERATION"]["ensgen_method"]
        print("\n---------------------------------------")
        print(f"Ensemble Gneration method: {ensgen_method}")
        print("---------------------------------------\n")
        # --- 1) Run setup (aspforge taskruns)
        sim_setup = setup.DataAssimilationSetUp(config_path_tmp)        
        if not setup_done:
            print("\n**************************************************")
            print(f"SETUP ENSEMBLE GENERATION METHOD AND SPIN-UP LOGIC")
            print("**************************************************")
            sim_setup()

        # --- 2) If BV is run, we need a second setup procedure
        if ensgen_method == "BV":
            bv_setup = setup.BreedingSetup(config_path_tmp)
            if not setup_done:
                bv_setup()



        if not setup_done:
            print("Ensemble alread SetUp. Continue ...")

        # --- 3)  Extract unqiue experiment name/ID
        id_experiment = sim_setup.experiment_id    
        t0_experiment = sim_setup.t0_da.strftime("%Y%m%d_%H")

        # --- 4) Update checpoint fiel
        update_checkpoint_experiment(checkpoint_file, ensgen_method, "setup_done", True)

        # --- 5) Delete CONFIG from src/ensemble4da, it's no longer needed
        del config
        # **********************************************************************************************************


        ## --- LOAD Ensemble specifc config file
        base_dir = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments"
        config_path = Path(f"{base_dir}/{t0_experiment}/{id_experiment}")
        if not config_path.is_dir(): 
            raise ValueError(f"Config path not found: {config_path}")
        config_path = config_path / "config.yml"
        config = _load_config(config_path)


        # **********************************************************************************************************
        # #######        STEP 2: CREATE PERTURBATION FIELDS              ##############
        # **********************************************************************************************************
        if not ensgen_done:
            print("\n**************************************************")
            print(f"CTEATE ENSEMBLE PERTURBATIONS")
            print("**************************************************")

            # --- 1) Create ensemble
            create_ensemble(config)

            # --- 2) Update checpoint fiel
            update_checkpoint_experiment(checkpoint_file, ensgen_method, "ensgen_done", True)

        # **********************************************************************************************************
        if not assim_done:
            print("\n**************************************************")
            print(f"START DATA ASSIMILATION")
            print("**************************************************")

            ## --- 1) Setup context instance with all info
            da_context   = ExperimentContext(config)
            da_conductor = AssimilationConductor(da_context, save_weights=False, gpu=True)
            da_conductor()
            # --- 2) Update checpoint file
            update_checkpoint_experiment(checkpoint_file, ensgen_method, "assim_done", True)



        if not saved_and_clean:
            print("\n**************************************************")
            print(f"SAVE DATASET")
            print("**************************************************")
            
            base_dir = f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/{t0_experiment}"
            save_summary_ds(exp_name=id_experiment, 
                            sim_folder=f"data_assim/run", 
                            xy_range=[None,None],
                            base_dir=base_dir,
                            ensemble_pert=True,
                            save_vars=["u","v","M"])


            del_patterns = [
                    "graspInRestart",
                    "graspOutRestart",
                    "graspOutSimdata",
                ]
            del_patterns = []

            cleanup_simdata(basedir=base_dir,
                            exp_name=id_experiment,
                            sim_folder="data_assim/run",
                            fname_pattern=del_patterns)


            update_checkpoint_experiment(checkpoint_file, ensgen_method, "saved_and_clean", True)


        print("\t- - - - - - - - - - - - - - - - - ")
        print( f"\t- -     {ensgen_method} DONE    ")
        print("\t- - - - - - - - - - - - - - - - - \n")


    print("**************************************")
    print("**           Create Plots           **")
    print("**************************************")
    plot_case(timestamp)
    
    
    # ***********************************************************
    # --- UPDATE checkpoint file for date-done
    update_checkpoint_date(checkpoint_file, True)
    


    print("\n**************************************************")
    print(f"DONE WITH DATE {date}")
    print("**************************************************\n")

print("\n\t=======================================================")
print("\t###                  End of script                  ###")
print("\t=======================================================\n")