import yaml
from pathlib import Path
from datetime import datetime

# Add .../REFORM/src to sys.path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# -- Own Modules
import setup_bvtest as setup
from ensemble4da.ensemble_generation.create_bvtest import create_bv

## --- Load and save config file
def _load_config(ymlpath:Path):
    """ Load config.yml file """
    with ymlpath.open("r") as file:
        return yaml.safe_load(file)

def _save_config(ymlpath:Path, data):
    with open(ymlpath, 'w') as outfile:
        yaml.safe_dump(data, outfile, default_flow_style=False, sort_keys=False,)


# --- PATHS
base_dir = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/bv_test")


# --- Default CONFIG file:
config_path  = base_dir / "config.yml"
config = _load_config(config_path)




    
date = "2025/04/05/20"
ensgen_method = "BV"
# --- Create checkpoint-file if not exists
timestamp = datetime.strptime(date, "%Y/%m/%d/%H")
exp_date  = timestamp.strftime("%Y%m%d_%H")

    
    

# --- Modify config entires (config in src directory)
config["TIMING"]["t0"] = date
config["ENSEMBLE_GENERATION"]["ensgen_method"] = ensgen_method
# --- Save Config file back
config_path_tmp = base_dir / "config_tmp.yml"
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

# print("\n**************************************************")
# print(f"SETUP ENSEMBLE GENERATION METHOD AND SPIN-UP LOGIC")
# print("**************************************************")
# sim_setup = setup.DataAssimilationSetUp(config_path_tmp)        
# sim_setup()

bv_setup = setup.BreedingSetup(config_path_tmp)
bv_setup()


# --- 3)  Extract unqiue experiment name/ID
id_experiment = "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_"
t0_experiment = "20250405_20"



## --- LOAD Ensemble specifc config file
config_path = base_dir / t0_experiment / id_experiment
if not config_path.is_dir(): 
    raise ValueError(f"Config path not found: {config_path}")
config_path = config_path / "config.yml"
config = _load_config(config_path)




# **********************************************************************************************************
# #######        STEP 2: CREATE PERTURBATION FIELDS              ##############
# **********************************************************************************************************
print("\n**************************************************")
print(f"CTEATE ENSEMBLE PERTURBATIONS")
print("**************************************************")

# --- 1) Create ensemble
create_bv(config)


