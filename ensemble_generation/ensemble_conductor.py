
from __future__ import annotations
from collections.abc import Callable

import numpy as np
import xarray as xr
import shutil
from pathlib import Path
from datetime import datetime, timedelta


# Add .../REFORM/src to sys.path, s.t. i can improt my own modelus!!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# --- OWN MODULES
import utils.util as util
import utils.utils_aspire as utils_aspire

from ensemble4da.observations.simloader import load_data
from ensemble4da.run_experiments.experiment_context import ExperimentContext, BreedingContext

from ensemble4da.ensemble_generation.member_nanny import MemberNanny
from ensemble4da.ensemble_generation.ensgen_methods.nmc import NMC
from ensemble4da.ensemble_generation.ensgen_methods.era5ens import ERA5Ens
from ensemble4da.ensemble_generation.ensgen_methods.random_noise import RandomNoiseEnsemble
import ensemble4da.evaluation.plotting_func.spectral_plots as specplot

from utils.util import save_ds




class EnsembleConductor:
    """
    Orchestrates control and breeding runs across ensemble members and cycles.
    """
    def __init__(
            self, 
            context: ExperimentContext | BreedingContext, 
            verbose: int = 1
            ):
        
        self.context = context
        self.verbose = verbose
        
        # -- Member specifics
        self.pm_perturb:bool = context.plusminus_members
        self.n_members: int  = context.n_members      
    
        self.perturb_dict:dict = context.perturb_dict

        self.t0_da : datetime = context.t0_da
        self.dt_spinup: int   = context.dt_spinup
        
        self.t0_su_da = self.t0_da - timedelta(seconds=self.dt_spinup)



    # ***********************************************************
    # --- Spin-Up and Ensemble Initialisation methods
    # -------------

    def initalise_ensemble_folders(
            self, 
            control_nml_folder:Path, 
            n_members:int,
            plusminus_perturbation:bool):
        """ 
        Copy the reference folder /YYYY/MM/DD/HH/ for all ensemble members (HH_m01, HH_m02,...)

        TODO: if folder already exists, skip!!
        """
        # --- Create original folder
        if not control_nml_folder.is_dir():
            raise ValueError(f"Control folder: \n{control_nml_folder}\nDOES NOT EXIST")

        # --- If perturbations are added +/- to reference --> add double number of folders
        nr_folders = 2*n_members if plusminus_perturbation else n_members

        for i in range(1,nr_folders+1):
            # --- 1) Define ensemble member ID --> [_m01, _m02, ... , _m<NrMembers>]
            member_folder = f"{control_nml_folder}_m{str(i).zfill(2)}"
            # --- 2) Copy folder with basic-requirements for simulation (control path) without graspInRestart-file
            util.copy_folder(infolder=str(control_nml_folder), outfolder=member_folder, verbose=1, overwrite=False) # type: ignore



    @staticmethod
    def _copy_restart_file(srcdir: Path, destdir: Path, filename_dest: str, 
                           filename_src: str="graspOutRestart.000.nc", verbose=0) -> None:
        """ 
        Helper method to copy 'graspOutRestart.000.nc' from SpinupDir 
        to SimDir as 'graspInRestart_<t0>.000.nc'. 
        """
        if destdir.is_dir():
            shutil.copyfile(f"{srcdir}/{filename_src}", f"{destdir}/{filename_dest}")
            if verbose > 0:
                print(f"Copied restart: {srcdir}/{filename_src} -> {destdir}/{filename_dest}")
        else:
            raise NameError(f"Directory {destdir} does not exist.")



    def run_spinup_simulation(
            self,
            src_nml_file: Path,
            nml_fname: str = "graspIn.000.nml"
            ) -> None:
        
        """ Run Aspire simulation for spin-up file """
        # --- Run aspire spin-up simulation
        nml_file_spinup = f"{src_nml_file}/{nml_fname}"

        utils_aspire.aspire(nml_dir=nml_file_spinup, aspire_version="newest", verbose=1)



    # def run_spinup_copy_restart_file(
    #         self, 
    #         folder_src:Path, 
    #         folder_dest:Path,
    #         filename_dest:str,
    #         rename_graspOutRestart:str|None="graspIC_t0.000.nc"
    #         ):
        
    #     """ 
    #     ASPIRE run spinup file and copy restart file to simulation folder (given by parent-folder) 
        
    #     Parameters:
    #     -----------
    #         t0_src:datetime         --> Provide timing for folder
    #         t0_dest:datetime, 
    #         src_run_folder:Path, 
    #         dest_run_folder:Path,
    #         member_id:str,
    #         filename_dest:str 
        
    #     """
        
        # ------------> TAKEN CARE OF BY SEPERATE FUNCTION
        # # --- Run aspire spin-up simulation
        # nml_file_spinup = f"{folder_src}/graspIn.000.nml"
        # utils_aspire.aspire(nml_dir=nml_file_spinup, aspire_version="newest", verbose=1)
        
        # # --- Copy Restart file from 
        # fname_src = "graspOutRestart.000.nc"
        # self._copy_restart_file(srcdir=folder_src, 
        #                         destdir=folder_dest, 
        #                         filename_src=fname_src,
        #                         filename_dest=filename_dest)
        
        # # --- Rename graspOutRestart.000.nc file 
        # if rename_graspOutRestart is not None:
        #     src_rename = folder_src / fname_src
        #     dst_rename = folder_src / rename_graspOutRestart
        #     src_rename.rename(dst_rename) 
        
    # ***************************************************************************    



    def setup_ensemble_folders_run_control(
            self, 
            gen_factory: Callable[[int], MemberNanny], 
            perturb_meso:bool=True,
            rename_graspOutRestart:str|None="IC_control_t0.000.nc",
            stop_return_dummy_meso=False
            ) -> xr.Dataset | None:
            
            """
            Initialsie and Run SpinUP control & before run, initialse Ensemble-folders
            """
            # --- 1) Initialise generation_factory with correct ens-gen method
            member            = gen_factory(0)
            folder_spinup_run = member.path_dict["spinup"]
            folder_da_run     = member.path_dict["simdir"]
            t0_spinup         = member.t_spinup
            t0_da             = member.context.t0_da

            # --- 2) Create RestartIn-file in spin-up dir
            nml_folder = folder_spinup_run / t0_spinup.strftime("%Y/%m/%d/%H")
            if perturb_meso:
                member.dummy_run_to_create_restart_4_spinup(nml_folder=nml_folder, 
                                                            t_start_sim=t0_spinup, 
                                                            dt_sim_true=self.dt_spinup)
            
            # --- 3) SetUp ensemble member folders in spin-up dir!!
            print("Initialise Ensemble folders In SpinUp Directory")
            control_nml_folder = folder_spinup_run / t0_spinup.strftime("%Y/%m/%d/%H")
            self.initalise_ensemble_folders(
                control_nml_folder=control_nml_folder, 
                n_members=self.n_members,
                plusminus_perturbation=False)
            
            
            # --- 3.2) SetUp Ensemble folders in Data-Assimilation directory
            print("Initialise Ensemble folders In DataAssimilation Directory")
            control_nml_folder_da = folder_da_run / t0_da.strftime("%Y/%m/%d/%H")
            self.initalise_ensemble_folders(
                control_nml_folder=control_nml_folder_da, 
                n_members=self.n_members,
                plusminus_perturbation=True)    


            
            # --- 4) Run SpinUp simulation
            # -----------------------------
            
            # --- 4.1) Set-up all names and directories
            fname_timing_dest = t0_da.strftime("%Y%m%d%H%M")
            filename_dest     = f"graspInRestart_{fname_timing_dest}.000.nc"
            member_id         = ""
            src_control_nml   = folder_spinup_run / f"{t0_spinup.strftime('%Y/%m/%d/%H')}{member_id}"
            dest_control_nml  = folder_da_run     / f"{t0_da.strftime('%Y/%m/%d/%H')}{member_id}"
            
            # --- 4.2) Run Control SpinUp simulation + Copy restart file to Data-Assimilation directory
            self.run_spinup_simulation(src_nml_file=src_control_nml, nml_fname="graspIn.000.nml")


            # --- 4.3) Copy graspOutRestart file as graspInRestart for control directoroy
            fname_src = "graspOutRestart.000.nc"
            self._copy_restart_file(
                srcdir=src_control_nml, 
                destdir=dest_control_nml,  #
                filename_src=fname_src,
                filename_dest=filename_dest, verbose=1)

            # --- 4.4) Rename graspOutRestart.000.nc s.t. it is easily findable for later purposes
            #               and won't get deleted by clean-up function (that deletes all files starting with grasp...)
            if rename_graspOutRestart is not None:
                src_rename = src_control_nml / fname_src
                dst_rename = src_control_nml / rename_graspOutRestart
                src_rename.rename(dst_rename) 


            # --- 5) Load and Return SpinUp-I.C. file of control simulation!!
            if perturb_meso and not stop_return_dummy_meso:
                ds_ctrl_ic = xr.open_dataset(f"{nml_folder}/graspInRestart_spinup.000.nc")
                return ds_ctrl_ic
            else:
                return None



    def _calc_perturbations(self, ds_ctrl_rs: xr.Dataset, ds_memb_rs: xr.Dataset) -> xr.Dataset:
        """
        Calculate perturbations of ensemble member as differenc: Ensemble - Control (for all state-variables)
        """
        # --- Copy of the control
        ds_pert = ds_ctrl_rs.copy(deep=True)
        # --- Calculate pert. as Ensemble-Control
        perturb_vars = list(self.perturb_dict)
        ds_pert[perturb_vars] = ds_memb_rs[perturb_vars] - ds_ctrl_rs[perturb_vars]
        return ds_pert


    def _get_spunup_perturbations(self, src_contrl:Path, src_member:Path, fname_ctrl:str, fname_memb:str):
            """ Calcualte the ensemble perturbation (difference to control run) at the end of spin-up cycle and return differences"""
            
            # --- 1) Load Restart Files
            ds_ctrl_rs  = xr.open_dataset(f"{src_contrl}/{fname_ctrl}")
            ds_memb_rs  = xr.open_dataset(f"{src_member}/{fname_memb}")
            # --- 2) Calculate Perturbations
            ds_perts = self._calc_perturbations(ds_ctrl_rs=ds_ctrl_rs, ds_memb_rs=ds_memb_rs)

            return ds_perts


    def _rescale_perturbations(self, ds_perts:xr.Dataset):
        """ 
        Rescale perturbations --> Adjust standard-deviation to specified level in perturbation dict
        """
        
        ds_scaled = ds_perts.copy(deep=True)
        # Loop over all scale variables and scale them
        for var, sigma in self.perturb_dict.items():
            da_p = ds_perts[var]
            # Scale perts to unit variance
            da_pnorm = da_p / da_p.std()
            # Multiply by desired variance level
            print(f"\tRescale {var} from {da_p.std():.2f} to {sigma:.2f}")
            ds_scaled[var] = da_pnorm * sigma

        return ds_scaled


    def _create_perturbed_ic(
            self, 
            src_contrl:Path, 
            fname_ctrl:str, 
            ds_scaled_perts:xr.Dataset,
            plusminus_perturbation:bool
            ):
        """ Add scaled perturbations to control file """
        
        pert_vars = list(self.perturb_dict)
        # --- 1) Load Control Restart Files
        ds_ctrl_rs = xr.open_dataset(f"{src_contrl}/{fname_ctrl}")
        ds_ic_pert_pos = ds_ctrl_rs.copy(deep=True)
        
        # --- 2) Create Perturbed IC
        ds_ic_pert_pos[pert_vars] = ds_ctrl_rs[pert_vars] + ds_scaled_perts[pert_vars]
        if plusminus_perturbation:
            ds_ic_pert_neg = ds_ctrl_rs.copy(deep=True)
            ds_ic_pert_neg[pert_vars] = ds_ctrl_rs[pert_vars] - ds_scaled_perts[pert_vars]
            return ds_ic_pert_pos, ds_ic_pert_neg
        else:
            return ds_ic_pert_pos, None
            




    def create_ensemble(
            self, 
            gen_factory: Callable[[int], MemberNanny], 
            plusminus_perturbation:bool,
            perturb_meso:bool=True,
            rename_graspOutRestart:str="IC_control_t0.000.nc",
            stop_return_meso=False
            ):
        """ 
        In this function, Red/White-Noise, NMC and ERA5 ensembles are created. 
        
        The following functionalities are performed:
            - create perturbation files for each member. 
        These files will then be added to the control restart file
        """


        # --------  INITIALSIE AND RUN Control SPIN-UP -------------
        #           -->   Return spun-up control file at <t0> (end spin-up / start DA-period)
        
        print("\nDEBUG --- Run control spinup")
        
        ds_ctrl_spinup_ic = self.setup_ensemble_folders_run_control(gen_factory, perturb_meso, stop_return_dummy_meso=stop_return_meso)

        print("\nDEBUG --- Loop over all members...")

        # --------- LOOP OVER ALL MEMBERS, INITIALSIE ENSEMBLE AND RUN SPIN-UP -------------
        for i in range(1,self.n_members+1):

            # --- 1) Initialise generation_factory with correct ens-gen method
            member            = gen_factory(i)
            folder_spinup_run = member.path_dict["spinup"]
            folder_da_run     = member.path_dict["simdir"]
            t0_spinup         = member.t_spinup
            t0_da             = member.context.t0_da


            # --- 2) Create Member  --> Add characterisitc Perturbations created by ensgen scripts to (dummy)-graspInRestart of spin-up dir  
            # -----------------------
            ds_ctrl_spinup_IC = ds_ctrl_spinup_ic if perturb_meso else None       # For ERA5-Ens, i do NOT perturb meso but graspIn.WNP!! (all other methods this is true [note breeding is handled by different ensembel-conductor])
            member.initiate_ensemble_member(ds_ctrl_ic=ds_ctrl_spinup_IC)


            # --- 3) Run SpinUp Simlation (for Members)
            # --------------------------
            # --- 3.1) SetUp all names
            fname_timing_dest = t0_da.strftime("%Y%m%d%H%M")            
            filename_dest     = f"graspInRestart_{fname_timing_dest}.000.nc"
            member_id         = f"_m{str(i).zfill(2)}"
            src_member_nml    = folder_spinup_run / f"{t0_spinup.strftime('%Y/%m/%d/%H')}{member_id}"
            src_control_nml   = folder_spinup_run / f"{t0_spinup.strftime('%Y/%m/%d/%H')}"
            
            # --- 3.2) Run SpinUp simulation of current member
            self.run_spinup_simulation(src_nml_file=src_member_nml, nml_fname="graspIn.000.nml")
            
        

            # --- 4) Create perturbed I.C.         for DataAssim run (by ctrl +/- rescaled_perturbations )
            # ----------------------------------------------
            # -- 4.1) Create perturbaation file
            ds_perturb = self._get_spunup_perturbations(
                src_contrl=src_control_nml, 
                fname_ctrl=rename_graspOutRestart,
                src_member=src_member_nml,  
                fname_memb="graspOutRestart.000.nc")
            
            # -- 4.2) Rescale perturbation
            ds_pscaled = self._rescale_perturbations(ds_perts=ds_perturb)  

            # -- 4.3) Create perturbed I.C. files
            ds_ic_pos, ds_ic_neg = self._create_perturbed_ic(
                src_contrl=src_control_nml, 
                fname_ctrl=rename_graspOutRestart, 
                ds_scaled_perts=ds_pscaled, 
                plusminus_perturbation=plusminus_perturbation)
         

            # --- 5) Save Perturbed I.C. to DataAssim directory (& to spinup dir for later use)
            dir_DA_member_nml_pos = folder_da_run / f"{t0_da.strftime('%Y/%m/%d/%H')}{member_id}"
            util.save_ds(ds=ds_ic_pos, path=f"{dir_DA_member_nml_pos}/{filename_dest}")
            msg = f"Saved Perturbed-I.C. for {member_id}"
            
            # -- 5.1) Do same for negative Pert-Member        
            if plusminus_perturbation:
                m_id_neg = f"_m{str(i+self.n_members).zfill(2)}"
                dir_DA_member_nml_neg = folder_da_run / f"{t0_da.strftime('%Y/%m/%d/%H')}{m_id_neg}"
                util.save_ds(ds=ds_ic_neg, path=f"{dir_DA_member_nml_neg}/{filename_dest}")
                msg += f" + {m_id_neg}"

            print(msg)

            # --- 6) Save perturbed I.C. to spin-up with different name for later use
            util.save_ds(ds=ds_ic_pos, path=f"{src_member_nml}/{rename_graspOutRestart}")




    # ==================================
    # Red / White Noise Ensemble
    # ==================================
    def setup_randomnoise_ensemble(self, red_noise: bool) -> None:
        """
        Create and initialise a Random-Noise ensemble (Red or White) and pass it to
        create_ensemble() for member-wise generation.
        """
        
        # --- Ensure correct time and member-ID handling
        t_add_noise = self.t0_su_da
        noisetype = "Red" if red_noise else "White"
        print(f"Add {noisetype}Noise at t: {t_add_noise}")

        # --- Prepares a factory for creating RandomNoise ensemble members.
        def rand_factory(member_nr: int) -> MemberNanny:
            return RandomNoiseEnsemble(
                context=self.context,
                member_nr=member_nr,
                red_noise=red_noise,
                t_init=t_add_noise,
                verbose=1,
            )        
        # --- Actual ensemble creation
        self.create_ensemble(rand_factory, plusminus_perturbation=self.pm_perturb, perturb_meso=True)



    # ==================================
    # NMC Ensemble
    # ==================================
    def setup_nmc_ensemble(self) -> None:
        """
        Create and initialise a NMC ensemble and pass it to
        create_ensemble() for member-wise generation.
        """
        
        # --- Ensure correct time and member-ID handling
        t_add_noise = self.t0_su_da

        # --- Prepares a factory for creating RandomNoise ensemble members.
        def nmc_factory(member_nr: int) -> MemberNanny:
            return NMC(
                context=self.context,
                member_nr=member_nr,
                t_init=t_add_noise,
                verbose=1,
            )        
        # --- Actual ensemble creation
        self.create_ensemble(nmc_factory, plusminus_perturbation=self.pm_perturb, perturb_meso=True)



    # ==================================
    # ERA5-Ensembel -> perturb NWP-file
    # ==================================
    def setup_era5_ensemble(self) -> None:
        """
        Create and initialise ERA5-Ensemble (perturb graspIn.NWP) and pass it to
        create_ensemble() for member-wise generation.
        """
        
        # --- Ensure correct time and member-ID handling
        t_add_noise = self.t0_su_da

        # --- Prepares a factory for creating RandomNoise ensemble members.
        def era_factory(member_nr: int) -> MemberNanny:
            return ERA5Ens(
                context=self.context,
                member_nr=member_nr,
                t_init=t_add_noise,
            )        
        # --- Actual ensemble creation
        self.create_ensemble(
            era_factory, 
            plusminus_perturbation=self.pm_perturb, 
            perturb_meso=True, 
            stop_return_meso=True
            )


    # ===================================
    # Breeding ensemble (different logic)
    # ===================================
    def setup_bv_ensemble(self) -> None:
        from ensemble4da.ensemble_generation.ensgen_methods.breeding_vector import BVConductor
        if not isinstance(self.context, BreedingContext):
            raise ValueError(f"In order to run Breeding method, Breeding context must be passed")
        
        # --- initialsie Breeding Runner
        bv_runner = BVConductor(self.context)
        bv_runner()



    # ===================================
    # SAVE SUMMARIZED SIM-OUTPUT
    # ===================================
    def save_summary_ds(self,                   # name of experiment
                        xy_range=[None, None],     
                        z_range=(0, 500),
                        simdata=True,
                        restartin=True,
                        restartout=True,
                        spectra_enspert=False,
                        ):    
        """ 
        Given a directory with ensemble folders (e.g. /<HH>_m<ID>/), it load all members and calculates mean/std over them 
        for simdata (returns dims x,y,z,time) or restart files.

        """


        experiment_folder = self.context.path_dict["simdir"]

        ## --- LOAD DATA
        data_dict = load_data(
            exp_path=experiment_folder,
            load_rsi=restartin,
            load_rso=restartout,
            load_simdata=simdata,
            load_control=True,
            domain_subset = dict(xy_iboundary=xy_range, z_range=z_range),
        )
        

        def calc_mean_std(ds):
            """ Helper function to calculate mean and standard deviation over ensemble members. Also returns cotnrol """
            # --- Define ensemble members and control
            ds_ctrl    = ds.sel(member=0)
            ds_ens     = ds.drop_sel(member=0)
            ds_summary = xr.Dataset()
            # --- Loop over all variables of interest and create mean + avg
            for var in ["u","v","M","Thl","qt"]:
                if var in ds_ens.data_vars:
                    da_mean = ds_ens[var].mean(dim="member")
                    da_std  = ds_ens[var].std(dim="member")
                    ds_summary[var+"_avg"] = da_mean
                    ds_summary[var+"_std"] = da_std
            return ds_summary, ds_ctrl

        


        ## --- Calculate statistics
        if simdata:
            ds_sd = data_dict["simdata"]
            ds_sd_summary, ds_sd_ctrl = calc_mean_std(ds_sd)
            ds_sd_ctrl.to_netcdf(f"{experiment_folder}/graspOutSimdata.control.nc")
            ds_sd_summary.to_netcdf(f"{experiment_folder}/graspOutSimdata.ensemble.nc")
        
        if restartin:
            ds_ri = data_dict["restart_in"]
            ds_ri_summary, ds_ri_ctrl = calc_mean_std(ds_ri)
            ds_ri_ctrl.to_netcdf(f"{experiment_folder}/graspRestartIn.control.nc")
            ds_ri_summary.to_netcdf(f"{experiment_folder}/graspRestartIn.ensemble.nc")
        
        if restartout:
            ds_ro = data_dict["restart_out"]    
            ds_ro_summary, ds_ro_ctrl = calc_mean_std(ds_ro)
            ds_ro_ctrl.to_netcdf(f"{experiment_folder}/graspRestartOut.control.nc")
            ds_ro_summary.to_netcdf(f"{experiment_folder}/graspRestartOut.ensemble.nc")



        # --- Calculate spectra of ensemble-perturbation
        if spectra_enspert:
            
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

            nxf = ds_rsi.sizes["xf"]
            if nxf > 250:
                horislice = slice(64, 192)
            elif nxf > 120:
                horislice = slice(16, 112)
            else:
                horislice = slice(None, None)

            ds_rsi_spec = get_spcetra(ds_rsi, zlev=300, hori_slice=horislice)
            ds_rsi_spec.attrs["horizontal_slice"] = _slice_to_string(horislice)                    
            # Save spectra
            save_ds(ds_rsi_spec, f"{experiment_folder}/spectra.RsI.enspert.nc")




    # ---- Delete files in order to save memory
    def cleanup_simdata(self, base_dir_run:str, fname_pattern:str="graspOutSimdata"):
        """ Remove Simdata files to save space """
        import glob
        import os
        # file_list = sorted(glob.glob(f"{exp_path}/20*/**/{fname_pattern}*.nc", recursive=True))
        file_list = sorted(glob.glob(f"{base_dir_run}*/{fname_pattern}*.nc"))
    
        for f in file_list:
            os.remove(f)




