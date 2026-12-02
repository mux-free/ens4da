

def create_experiment_name(config, ensgen_method, add_date=False):
    """ 
        Create a unique name for Breeding Vector method 
    """        
    
    
    # --- Date
    # ---------
    date = config['TIMING']['t0'].replace("/","")
    # Nr. Ens.Members
    n_ens = config["RUN"]['n_members']
    pm_pert: bool = config["RUN"]['plusminus_members']
    ne = f"{2*n_ens}pm" if pm_pert else f"{n_ens}"
    
    
    if ensgen_method=="BV":
        # Nr_cycles
        n_cycles = config["ENSEMBLE_GENERATION"]["BV"]['n_cycles']
        # Cycle length
        dt_cycle = config["ENSEMBLE_GENERATION"]["BV"]['dt_cycle']
    else:
        n_cycles, dt_cycle = "",""

    # --- Perturbation characterisitc
    # --------------------------------
    pert_values   = list(config["ENSEMBLE_GENERATION"]["PERTURBATION"]["pert_values"].keys())
    pert_string=""
    for pert_var in pert_values:
        if "u" in pert_values and pert_var == "v":
            continue
        pertval  = config["ENSEMBLE_GENERATION"]["PERTURBATION"]["pert_values"][pert_var]
        if pert_var == "qt": 
            pertval *= 1000
        pert_val = str(pertval).replace(".","_")
        pert_string += pert_var+pert_val


    # --- Local/Glob rescaling characterisitc
    # ----------------------------------------
    if ensgen_method=="BV":
        kernel_size = config["ENSEMBLE_GENERATION"]["BV"]["GW_LOCAL_RESCALING"]["kernel_size"]
           
        if isinstance(kernel_size,str):
            kernel_size = "Glob"
        else:
            kernel_size = "Loc"
    
    # For NoN-BV method skip this part
    else:
        kernel_size = ""


    # --- Domain size
    # ----------------
    domain_size_dict = {
        "N": config["DOMAIN"].get("N", [256, 256, None]),
        "L": config["DOMAIN"].get("L", [None, None, 5000]),
        "d": config["DOMAIN"].get("d", [2000, 2000, 25]),
        "c": config["DOMAIN"].get("c", [4.926, 51.97]),       # Default is centered at Cabauw
        }
    # ASSUMPTION, square doman with same resolution in x and y
    Nx, dx = domain_size_dict["N"][0], domain_size_dict["d"][0]
    domsize = f"Nx{Nx}dx{dx}" if (Nx != 128) or (dx!=2000) else "" 

    
    date = f"_{date}" if add_date else ""

    # --- Final Experiment name
    # -------------------------
    if ensgen_method == "BV":
        exp_name = f"bgm{date}_ncyc{n_cycles}_dtcyc{dt_cycle}_{kernel_size}_ne{ne}_{pert_string}_{domsize}"
    elif "white" in ensgen_method.lower():
        exp_name = f"wn{date}_ne{ne}_{pert_string}_{domsize}"
    elif "red" in ensgen_method.lower():
        exp_name = f"rn{date}_ne{ne}_{pert_string}_{domsize}"
    elif "nmc" in ensgen_method.lower():
        exp_name = f"nmc{date}_ne{ne}_{pert_string}_{domsize}"
    elif "era5" in ensgen_method.lower():
        exp_name = f"era{date}_ne{ne}_{domsize}"
    else:
        raise ValueError("Experiment type must either be BV, WhiteNoise, RedNoise or ERA5ENS")

    return exp_name