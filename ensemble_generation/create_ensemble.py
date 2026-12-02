import yaml
import shutil
from pathlib import Path

# Add .../REFORM/src to sys.path, s.t. i can improt my own modelus!!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# -- Own modules
from ensemble4da.run_experiments.experiment_context import ExperimentContext, BreedingContext
from ensemble4da.ensemble_generation.ensemble_conductor import EnsembleConductor


def copy_da_run(src, dst, overwrite):
    """ Copy da_run folder as da_run_clean (This helps to run multiple analysises with the same setup!) """
    if overwrite: 
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copytree(src, dst, dirs_exist_ok=False)


def create_ensemble(config, config_path:Path|None=None):

    if config is None:
        with open(f"{config_path}/config.yml") as conf:
            config = yaml.safe_load(conf)

    # --- 2) Create experiment context from config file
    method = config["ENSEMBLE_GENERATION"]["ensgen_method"]

    if method== "BV":
        context_bv = BreedingContext(config)
        conductor  = EnsembleConductor(context_bv)      

    else:
        context   = ExperimentContext(config) 
        conductor = EnsembleConductor(context)      

    # --- 3) Create instance of ensemble conductor, that will create set-up for all ensembles etc.

    # --- 4) Depending on experiment type, run different ensemble gceneration function
    if method.lower()=="rednoise" or method.lower()=="rn":
        print("Ensemble generation using RedNoise")
        conductor.setup_randomnoise_ensemble(red_noise=True)
    
    elif method.lower()=="whitenoise" or method.lower()=="wn":
        print("Ensemble generation using WhiteNoise")
        conductor.setup_randomnoise_ensemble(red_noise=False)
    
    elif method.lower()=="nmc":
        conductor.setup_nmc_ensemble()
    
    elif method.lower()=="era5" or method.lower()=="era5ens":
        conductor.setup_era5_ensemble()
    
    elif method == "BV":
        print("Ensemble generation using Breeding Method")
        conductor.setup_bv_ensemble()

    
    else:
        raise ValueError(f"The experiemtns: {method} is NOT a valid experiment type!")


    print("********************************")
    print("\tCreate empty da_run folder")
    print("********************************")
    # Copy da_run folder to use in multiple DataAssimilation experiments
    src = str(conductor.context.config['PATHS']['experiment_dir']) + "/data_assim/run"
    dst  = src + "_empty/"
    copy_da_run(src, dst, overwrite=True)


    print("\n\t=======================================================")
    print(  "\t###            End of ENSEMBLE CREATION             ###")
    print(  "\t=======================================================\n")



