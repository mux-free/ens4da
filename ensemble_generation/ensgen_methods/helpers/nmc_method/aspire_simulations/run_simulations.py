#%%
import yaml
import shutil
import sys
from pathlib import Path
from datetime import datetime, timedelta
import f90nml

sys.path.append("/home/maxf/projects/REFORM/src/utils")
import utils

#%%
def update_aspforge_timing(aspforge, date_list:list[str], t_start:int, t_end):
    """ This function updates the timing of the aspforge file, by adding a date list with all simulation dates and the start and endtime"""
    aspforge['timing']['start_wrt_init'] = f'{t_start}S'
    aspforge['timing']['end_wrt_init']   = f'{t_end}S'
    aspforge['timing']['inits']          = date_list
    return aspforge

def update_simdata_timing(aspforge, t_run=86400):
    """ This function updates the timing of the aspforge file, by adding a date list with all simulation dates and the start and endtime"""
    simdata = aspforge["simulations"]["000"]["extend_grasp_template"]["STATSIMDATA"] 
    simdata["dtwrite"] = t_run
    simdata["dtav"]    = t_run
    return aspforge


def _load_config(yml_path):
    yml_path = Path(yml_path)
    with yml_path.open("r") as file:
        return yaml.safe_load(file)


#%% 
####### CHANGE HERE #######
# STARTDATE="2025010100"
STARTDATE="2024090400"
ENDTDATE="2024123100"
###########################

# --- Create list of all dates of interest
DT_DAYS = 6

start_date = datetime.strptime(STARTDATE, "%Y%m%d%H")   
end_date = datetime.strptime(ENDTDATE, "%Y%m%d%H")
step = timedelta(days=DT_DAYS)
dates = []
current = start_date
while current <= end_date:
    dates.append(current.strftime("%Y/%m/%d/%H"))
    datep1 = current+timedelta(days=1)
    dates.append(datep1.strftime("%Y/%m/%d/%H"))
    current += step


############################
######  DOWNSAMPLE!!! ######
dates = dates[::2]    ######
############################


# ================================================================================================
# ================================================================================================

# %% ====== LOAD, MODIFY, SAVE AND RUN ASPFORGE 
# ================================================
# Load aspforge configcd 
default_dir = "/home/maxf/projects/REFORM/src/ensemble4da/ensgen_methods/nmc_method/NMC_setup/"
TARGET_DIR = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/nmc_method/runs/2024"

aspforge = _load_config(f"{default_dir}/aspforge.yml")

# --- Update aspforge file
aspforge_updated = update_aspforge_timing(aspforge=aspforge, date_list=dates, t_start=0, t_end=int(24*3600))
t_short = 4*3600
aspforge_updated = update_simdata_timing(aspforge=aspforge_updated, t_run=t_short)

print(f"Save updated aspforge file")
with open(f"{TARGET_DIR}/aspforge.yml", 'w') as asp:
    yaml.safe_dump(aspforge, asp)

whiffle_env = "/home/maxf/whiffle_env/whiffle_env25/bin/activate"
utils.aspforge_task_run(aspforge_file=f"{TARGET_DIR}/aspforge.yml", whiffle_env=whiffle_env, overwrite=False)

# ================================================================================================
# ================================================================================================


#%% ===== RUN ASPIRE =================================
# ======================================================

singularity_image = "/home/maxf/singularity/images/aspkit-devel_17.1.0.sif"
def modify_safe_namelist(nml, date, tstart, tend):
    """ Chnage simulation period within namelist files """
    # --- 1) Create the new timing for short-runs
    dt_start = datetime.strptime(date, "%Y/%m/%d/%H") + timedelta(hours=tstart)
    dt_end   = datetime.strptime(date, "%Y/%m/%d/%H") + timedelta(hours=tend)
    dofdif = [dt_start.year, dt_start.month, dt_start.day, dt_start.hour, dt_start.minute, dt_start.second, dt_start.second]
    doldif = [dt_end.year, dt_end.month, dt_end.day, dt_end.hour, dt_end.minute, dt_end.second, dt_end.second]

    # --- 2) Overwrite namelist entrie   
    dofdif_str = f"    dofdif = {', '.join(str(x) for x in dofdif)}\n"
    doldif_str = f"    doldif = {', '.join(str(x) for x in doldif)}\n"

    # Load Namelist file, overwirte dofdif, doldif entries and save as short namelist file
    with open(f'{TARGET_DIR}/{date}/graspIn.000.nml', 'r') as f:
        lines = f.readlines()
    with open(f'{TARGET_DIR}/{date}/graspIn.short{str(tstart).zfill(2)}.nml', 'w') as f:
        for line in lines:
            if line.strip().lower().startswith('dofdif'):
                f.write(dofdif_str)
            elif line.strip().lower().startswith('doldif'):
                f.write(doldif_str)

            else:
                f.write(line)
    return nml



## --- LOOP over all dates and run all five simulations
for date in dates:
    print(date)
    # Load namelist file
    nml = f90nml.read(f'{TARGET_DIR}/{date}/graspIn.000.nml')
    
    # Modify namelist file
    nml1 = modify_safe_namelist(nml=nml, date=date, tstart=2, tend=6)
    nml2 = modify_safe_namelist(nml=nml, date=date, tstart=8, tend=12)
    nml3 = modify_safe_namelist(nml=nml, date=date, tstart=14, tend=18)
    nml4 = modify_safe_namelist(nml=nml, date=date, tstart=20, tend=24)

    utils.aspire(nml_dir=f'{TARGET_DIR}/{date}/graspIn.000.nml', singularity_image=singularity_image, verbose=1)
    utils.aspire(nml_dir=f'{TARGET_DIR}/{date}/graspIn.short02.nml', singularity_image=singularity_image, verbose=1)
    utils.aspire(nml_dir=f'{TARGET_DIR}/{date}/graspIn.short08.nml', singularity_image=singularity_image, verbose=1)
    utils.aspire(nml_dir=f'{TARGET_DIR}/{date}/graspIn.short14.nml', singularity_image=singularity_image, verbose=1)
    utils.aspire(nml_dir=f'{TARGET_DIR}/{date}/graspIn.short20.nml', singularity_image=singularity_image, verbose=1)

# %%
