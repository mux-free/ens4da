
#%%
from pathlib import Path
# Add .../REFORM/src to sys.path, s.t. i can improt my own modelus!!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ensemble4da.observations.simloader import load_data as load_data_fct
import ensemble4da.evaluation.plotting_func.spectral_plots as specplot
from utils.util import save_ds



# TODO
dates = [
    ]


zlev=300
domain_slice = slice(64,192)
for date in dates:
# date = "20250401_18"

    print(date)
    experiment_folder = f"/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/{date}/bgm_ncyc8_dtcyc1800s_Loc_ne20pm_u0_5Thl0_3qt0_75_Nx256dx2000/breeding/run/"
    ## --- LOAD DATA
    data_dict = load_data_fct(
        exp_path=experiment_folder,
        load_rsi=True,
        load_rso=False,
        load_simdata=False,
        load_control=True,
        domain_subset = dict(xy_iboundary=None, z_range=None),
    )

    def _slice_to_string(slc):
        if slc is None:
            return "None"
        if isinstance(slc, slice):
            return f"{slc.start}:{slc.stop}:{slc.step}"
        return str(slc)

    def get_spcetra(ds, zlev:int, variable:str="M", hori_slice=slice(64,192)):
        dsc = ds.sel(member=0)
        dsm = ds.drop_sel(member=0)
        da = dsm[variable] - dsc[variable]
        da = da.isel(xf=hori_slice, yf=hori_slice)

        da_spec = specplot.compute_spectra(da_rsi, zlev=zlev, varname=variable, skip_last_timestep=False, return_each_member=True)
        
        # del da_spec.attrs['zlev']
        # del da_spec[variable].attrs['zlev']  
        
        return da_spec

    ds_rsi = data_dict["restart_in"]
    ds_rsi_c = ds_rsi.sel(member=0)
    ds_rsi = ds_rsi.drop_sel(member=0)
    da_rsi = ds_rsi["M"] - ds_rsi_c["M"]

    ds_rsi = data_dict["restart_in"]

    if domain_slice is None:
        nxf = ds_rsi.sizes["xf"]
        if nxf > 250:
            domain_slice = slice(64, 192)
        elif nxf > 120:
            domain_slice = slice(16, 112)
        else:
            domain_slice = slice(None, None)

    ds_rsi_spec = get_spcetra(ds_rsi, zlev=zlev, hori_slice=domain_slice)
    ds_rsi_spec.attrs["horizontal_slice"] = _slice_to_string(domain_slice)                    
    # Save spectra
    save_ds(ds_rsi_spec, f"{experiment_folder}/spectra.RsI.enspert.nc")

#%%