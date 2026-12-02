#%%
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import shutil
import sys
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import yaml

import sys
sys.path.append("/home/maxf/projects/REFORM/src/utils")
from util import unstagger_u_v

# Add .../REFORM/src to sys.path
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- Own modules
from experiment_context import ExperimentContext
from ensemble4da.assimilation.assimilation_conductor import AssimilationConductor
from ensemble4da.run_experiments.calc_summary import save_summary_ds, cleanup_simdata

sys.path.append("/home/maxf/projects/REFORM/src/plotting_analysis")
import plotting_analysis.spectral as spectral 

#%%


# ===============================
# == Choices
DATE = "20250805_14"
DATE = "20250128_17"
# breeders = ["rn","bv"]
breeders = ["era","bv"]
# ===============================




# --- Make use of empty_run folder and copy first ten members of both into new directory
hybrid_name = f"hybrid_{breeders[0]}_{breeders[1]}"
ensgen_methods = {
    "bv": "bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "rn": "rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "nmc": "nmc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000",
    "era": "era_ne20pm_Nx256dx2000"
}

base_dir    = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/")
basedir_exp = base_dir / DATE

timestamp = datetime.strptime(DATE, "%Y%m%d_%H")
t0_str = timestamp.strftime("%Y/%m/%d/%H")


# --- 1) Copy first then folders to new dir
def copy_ensemble_folders(method, first_half:bool, copy_ctrl:bool=False, nr_members=10):

    ensgen = ensgen_methods[method]
    src = basedir_exp / ensgen / "data_assim/run_empty"
    dst = basedir_exp / hybrid_name / "data_assim/run" 
    
    # Mkae hybrid-dir if not alread exists
    dst.mkdir(parents=True, exist_ok=True)
    
    if copy_ctrl:
        src_ctrl = src / t0_str 
        dst_ctrl = dst / t0_str
        # --- Copy sim-folder
        try:
            shutil.copytree(src_ctrl, dst_ctrl, dirs_exist_ok=False)
        except FileExistsError:
            print(f"WARNING: control file already exists!! ")

        # --- Copy files in src to dest
        for item in src.iterdir():
            if item.name == "2025":
                continue

            dest = dst / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=False)
            else:
                shutil.copy2(item, dest)

    for i in range(1,nr_members+1):
        mid_src = str(i).zfill(2)
        mid_dst = mid_src if first_half else str(i+nr_members).zfill(2)

        print(f"Copy {method} folder {mid_src} to {mid_dst}")
        src_member = f"{src}/{t0_str}_m{mid_src}"
        dst_member = f"{dst}/{t0_str}_m{mid_dst}"
        

        try:
            shutil.copytree(src_member, dst_member, dirs_exist_ok=False)
        except FileExistsError:
            print(f"WARNING: Member {mid_dst} already exists!!")


#%%

copy_ensemble_folders(breeders[0], first_half=True, copy_ctrl=True)
copy_ensemble_folders(breeders[1], first_half=False, copy_ctrl=False) # first half false indicates that in DST folder members will be from 10to20


#%%

t0_experiment = timestamp.strftime("%Y%m%d_%H")
id_experiment = ensgen_methods[breeders[0]]

## --- Load and save config file
def _load_config(ymlpath:Path):
    """ Load config.yml file """
    with ymlpath.open("r") as file:
        return yaml.safe_load(file)
  
def _save_config(ymlpath:Path, data):
    with open(ymlpath, 'w') as outfile:
        yaml.safe_dump(data, outfile, default_flow_style=False, sort_keys=False,)  



experiment_dir = base_dir / DATE / hybrid_name


# --- Default CONFIG file:
base_dir_src = Path("/home/maxf/projects/REFORM/src/ensemble4da/run_experiments")
src_config  = base_dir_src / "config.yml"
config = _load_config(src_config)

# --- Modify config entires (config in src directory)
config["TIMING"]["t0"] = t0_str
config["ENSEMBLE_GENERATION"]["ensgen_method"] = hybrid_name.upper()
config["PATHS"]["experiment_dir"] = str(experiment_dir)

# --- Save Config file back
dst_config = experiment_dir / "config.yml"
_save_config(dst_config, config)




#%%

print("\n**************************************************")
print(f"START DATA ASSIMILATION")
print("**************************************************")

## --- 1) Setup context instance with all info
da_context   = ExperimentContext(config)
da_conductor = AssimilationConductor(da_context, save_weights=False, gpu=True)
da_conductor()
# # --- 2) Update checpoint file
# update_checkpoint_experiment(checkpoint_file, ensgen_method, "assim_done", True)
 


print("\n**************************************************")
print(f"SAVE DATASET")
print("**************************************************")
save_summary_ds(exp_name=hybrid_name, 
                sim_folder=f"data_assim/run", 
                xy_range=[None,None],
                base_dir= str(base_dir / t0_experiment),
                ensemble_pert=True,
                save_vars=["u","v","M"])





# del_patterns = [
#         "graspInRestart",
#         "graspOutRestart",
#         "graspOutSimdata",
#     ]
# cleanup_simdata(basedir=base_dir / t0_experiment,
#                 exp_name=hybrid_name,
#                 sim_folder="data_assim/run",
#                 fname_pattern=del_patterns)


# update_checkpoint_experiment(checkpoint_file, ensgen_method, "saved_and_clean", True)






#%%
# --------------------------------------------------
# --- PLOTTING
# --------------------------------------------------

# food = f"{basedir_exp}/hybrid_rn_bv/data_assim/run/{t0_str}"

# fname = f"graspInRestart_{DATE.replace('_','')+'00'}.000.nc"

# dscrl = xr.open_dataset(f"{food}/{fname}")
# dsm01 = xr.open_dataset(f"{food}_m01/{fname}")
# dsm05 = xr.open_dataset(f"{food}_m05/{fname}")
# dsm09 = xr.open_dataset(f"{food}_m09/{fname}")

# da01 = dsm01["u"] - dscrl["u"]
# da05 = dsm05["u"] - dscrl["u"]
# da09 = dsm09["u"] - dscrl["u"]


# dsm11 = xr.open_dataset(f"{food}_m11/{fname}")
# dsm15 = xr.open_dataset(f"{food}_m15/{fname}")
# dsm19 = xr.open_dataset(f"{food}_m19/{fname}")

# da11 = dsm11["u"] - dscrl["u"]
# da15 = dsm15["u"] - dscrl["u"]
# da19 = dsm19["u"] - dscrl["u"]







# #%%

# foo = "/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/20250128_17/rn_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000/data_assim/run_empty/2025/01/28/17"

# da="202501281700"
# dsc = xr.open_dataset(f"{foo}/graspInRestart_{da}.000.nc")
# ds4 = xr.open_dataset(f"{foo}_m04/graspInRestart_{da}.000.nc")
# ds9 = xr.open_dataset(f"{foo}_m09/graspInRestart_{da}.000.nc")
# ds19 = xr.open_dataset(f"{foo}_m19/graspInRestart_{da}.000.nc")

# (ds4["u"]-dsc["u"]).isel(zf=5).plot()
# plt.show()
# (ds9["u"]-dsc["u"]).isel(zf=5).plot()


#%%

# dir_ic = base_dir / DATE / hybrid_name / "data_assim/run" / f"{t0_str}" 
# fic_name = "graspInRestart_202507240200.000.nc"

# dsdict = {}
# for i in range(21):
#     if i == 0:
#         ds_ctrl = xr.open_dataset(f"{dir_ic}/{fic_name}")
#         ds_ctrl = unstagger_u_v(ds_ctrl[["u","v","qt"]].isel(zf=slice(None,25)), xfoffset=None, yfoffset=None)
#         ds_ctrl["M"] = np.hypot(ds_ctrl["u"], ds_ctrl["v"])
#     else:
#         mid = str(i).zfill(2)
#         ds = xr.open_dataset(f"{dir_ic}_m{mid}/{fic_name}")
#         ds = unstagger_u_v(ds[["u","v","qt"]].isel(zf=slice(None,25)), xfoffset=None, yfoffset=None)
#         ds["M"] = np.hypot(ds["u"], ds["v"])
#         dsdict[i] = ds - ds_ctrl

# ens_ids = sorted(dsdict.keys())
# ds_ic = xr.concat(
#     [dsdict[i] for i in ens_ids], dim=xr.DataArray(ens_ids, dims="ensemble", name="ensemble"))


# fdir = base_dir / DATE / hybrid_name / "data_assim/run" / "output" 
# fname_c = "graspOutSimdata.control.nc"
# fname_m = "graspOutSimdata.ensemble.nc"

# ds_c = xr.open_dataset(f"{fdir}/{fname_c}")
# ds_m = xr.open_dataset(f"{fdir}/{fname_m}")


# #%%

# ds_ic["M"].isel(zf=5, ensemble=5).plot()
# plt.show()
# ds_ic["M"].isel(zf=5, ensemble=15).plot()




# #%%

# color_exp_dict = {
#     "wn": "cyan", "rn": "tab:red", "nmc": "tab:orange", "bv": "tab:blue",
#     "era": "tab:purple", "ctrl": "k", "avg": "k"
# }

# def compute_spectra_2d(da2d):
#     if "zf" in da2d.dims:
#         raise ValueError("Pass a 2D field (select zf first).")
#     bins_f, kvals_f = spectral.S_kh(da2d)
#     return np.asarray(bins_f), np.asarray(kvals_f)

# def plot_spectra(ds_ic, varname, zlev=200):
#     da = ds_ic[varname].sel(zf=zlev, method="nearest")

#     # domain size (must be square)
#     dy, dx = float(da.yf[1] - da.yf[0]), float(da.xf[1] - da.xf[0])
#     Ly, Lx = float(da.yf[-1] - da.yf[0] + dy), float(da.xf[-1] - da.xf[0] + dx)
#     assert np.isclose(Lx, Ly), f"Need square domain: Lx={Lx}, Ly={Ly}"

#     def spec(member_da):
#         bins, k = compute_spectra_2d(member_da)
#         lam_km = (Lx / k) / 1000.0
#         return lam_km, bins * k

#     fig, ax = plt.subplots(figsize=(6, 4), dpi=150)

#     specs = {}
#     for m in da.ensemble.values:
#         if m == 0:  # keep your convention
#             continue
#         label = "bv" if m > 10 else "nmc"
#         lam_km, y = spec(da.sel(ensemble=m))
#         specs[int(m)] = (lam_km, y, label)
#         ax.loglog(lam_km, y, color=color_exp_dict[label], alpha=0.25, lw=1)

#     # stack spectra on the same k-grid (they should match; we check lam grid)
#     lam0 = next(iter(specs.values()))[0]
#     Y = np.stack([y for lam, y, _ in specs.values() if np.allclose(lam, lam0)], axis=0)

#     # averages: all, NMC, BV
#     ax.loglog(lam0, Y.mean(0), color=color_exp_dict["avg"], lw=2.5, label="avg(all)")
#     ax.loglog(lam0, Y[[m <= 10 for m in specs]].mean(0), color=color_exp_dict["nmc"], lw=2.5, label="avg(NMC)")
#     ax.loglog(lam0, Y[[m > 10 for m in specs]].mean(0), color=color_exp_dict["bv"],  lw=2.5, label="avg(BV)")

#     ax.set_xlim(np.ceil(lam0.max() / 1000) * 1000, 1)  # flip on log axis
#     ax.grid(alpha=0.25)
#     ax.set_xlabel("Wavelength [km]")
#     ax.set_ylabel("k * S(k)")
#     ax.legend(loc="lower left")
#     fig.tight_layout()
#     return fig, ax
    





# #%%

# plot_spectra(ds_ic=ds_ic, varname="M", zlev=200)



# #%%


# fig,ax=plt.subplots(ncols=3, figsize=(10,3), sharey=True)
# ds_ic["M"].sel(zf=200, method="nearest").sel(ensemble=slice(1,10)).mean(dim="ensemble").plot(ax=ax[0], vmax=1.15, add_colorbar=False, add_labels=False)
# ds_ic["M"].sel(zf=200, method="nearest").sel(ensemble=slice(11,20)).mean(dim="ensemble").plot(ax=ax[1], vmax=1.15, add_colorbar=False, add_labels=False)
# ds_ic["M"].sel(zf=200, method="nearest").mean(dim="ensemble").plot(ax=ax[2], vmax=1.15)

# ax[0].set_title("NMC")
# ax[1].set_title("BV")
# ax[2].set_title("Hybrid")






# %%
