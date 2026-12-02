import f90nml # type: ignore
import shutil
import pandas as pd
import xarray as xr
from pathlib import Path
from datetime import datetime, timedelta

from abc import abstractmethod

# Add .../REFORM/src to sys.path, s.t. i can improt my own modelus!!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# OWN MODULES
import utils.util as util
import utils.utils_aspire as utils_aspire

from ensemble4da.run_experiments.experiment_context import ExperimentContext



class MemberNanny:
    """
    Performs operations on ONE ensemble member. Context is loaded that provides gloabal (immutable) attributes.
    Responsibility of class:
        - Initialise ensemble folders (.../data_assim/run/yyyy/mm/dd/hh_<ID>) as copy of reference
        - Run (aspire) spinup for all ensemble members (incl. control)
    """

    def __init__(self, 
                 context: ExperimentContext,
                 member_nr: int | str | None,
                 save_additional_fields: bool = True, 
                 verbose: int = 0) -> None:

        # --- reference the shared context ───────────────────────────────
        self.context = context
        self.verbose = verbose
        self.member_nr  = member_nr
        self.member_id = self._retireve_ensemble_tag()
        self.save_additional_fields = save_additional_fields

        # --- Perturbations
        perturb = self.context.config["ENSEMBLE_GENERATION"]["PERTURBATION"]
        self.perturb_dict = perturb["pert_values"]
        self.perturb_vars = list(perturb["pert_values"])

        # --- Define inner domain corridor where no perturbations are added
        self.xy_boundary = self.context.config["DOMAIN"]["boundary_nopert_corridor"]["xy"]
        self.z_boundary  = self.context.config["DOMAIN"]["boundary_nopert_corridor"]["z"]

        # --- Ensemble shortcuts
        self.n_members         = context.n_members

        # --- shortcuts for the fields your methods already use 
        self.dt_spinup         = context.dt_spinup
        self.singularity_image = context.aspire_image

        self.dt_cycle_da:float = pd.Timedelta(self.context.config["ASSIMILATION"]["dt_cycle"]).total_seconds()

        # --- Handle timing of simulation
        self.tstart: datetime   = context.tstart        
        self.t_spinup: datetime = self.tstart + timedelta(seconds=-self.dt_spinup)
        self.start_minute: str  = "00"


        # --- Member-specific stuff (control and member directory)
        
        self.path_dict: dict = context.path_dict
        self.ctrl_dir: Path  = self.path_dict["simdir"] / f"{self.tstart.strftime('%Y/%m/%d/%H')}"
        self.member_dir:Path = self.path_dict["simdir"] / f"{self.tstart.strftime('%Y/%m/%d/%H')}{self.member_id}"


        # --- Define directroy for additional fields (e.g. rescaling factor etc.) in each ensemble member subdir
        if save_additional_fields:
            self.save_fields = True
            extra_dir = Path(self.member_dir) / "additional_fields"
            extra_dir.mkdir(parents=False, exist_ok=True)
            self.extra_dir = extra_dir
        else:
            self.extra_dir=None



    def _retireve_ensemble_tag(self):
        """ 
        Return the ensemble ID 
        Logic: ensemble have an integer as member id, 
        while control have string (e.g. 'ctrl')
        """
        if isinstance(self.member_nr, int) and self.member_nr>0:
            tag = f"_m{int(self.member_nr):02d}" 
        elif isinstance(self.member_nr, str) and (self.member_nr.lower()=="ctrl" or self.member_nr.lower()=="ref"):
            tag = "" 
        elif self.member_nr==0:
            tag = ""
        else:
            raise ValueError(f"ERROR 404: Member-ID {self.member_nr} not found")
        return tag



    def _ensure_presence_first_restartfile(self):
        """ Tests if first restart file is present """
        memb_dir_files = [p.name for p in self.member_dir.glob("*")]
        tstart = self.tstart.strftime("%y%m%d%H%M")

        expected = f"graspInRestart_{tstart}.000.nc"

        if expected not in memb_dir_files:
            raise FileExistsError(
                f"First Restart-File does not exist.\n"
                f"Expected: {expected}\n"
                f"Directory: {self.member_dir}"
            )

    def update_timing(self, tstart_window: datetime, dt_run:float, debug:bool=False):
        """ 
        Updates attributes accodring to current time step of ensemble 
            --> Method is called at every new time-step if it is an iterative scheme (like breeding)
            --> Based on this, restart-files are renamed to make their name time-aware

        NOTE: Important function, test for bugs
        """

        if not isinstance(tstart_window, datetime):
            self.tstart_window = datetime.strptime(tstart_window, "%Y/%m/%d/%H/%M")
        else:
            self.tstart_window = tstart_window
        
        # Length of current cycle    
        dtcycle = int(dt_run)
       
        # --- 2) Get End-Date (start-date + cycle-length)
        self.tend_window            = tstart_window + timedelta(seconds=dtcycle)
        self.tstart_previous_window = tstart_window - timedelta(seconds=dtcycle)

        # --- 3) Get string timetag in format YYYYmmDDHHMM
        self.timetag:str          = tstart_window.strftime('%Y%m%d%H%M')
        self.timetag_next:str     = self.tend_window.strftime('%Y%m%d%H%M')
        self.timetag_previous:str = self.tstart_previous_window.strftime('%Y%m%d%H%M')

        if debug:
            print()
            print(f"Timetag (now): {self.timetag}")
            print(f"timetag (t-1): {self.timetag_previous}")
            print(f"Timetag (t+1): {self.timetag_next}")
            print()




    # ====================================================================================================================

    @abstractmethod
    def initiate_ensemble_member(self, ds_ctrl_ic:xr.Dataset|None) -> None:
        """
        In this function the ensemble member is generated, which contains the following steps:
            1) Create Perturbations / Or load them from somewhere
            2) Add perturbations to control I.C. file
            3) Save ensemble-member I.C. file in member-dir. (as graspInRestart file)
        
        """
        ...


    def add_perts_to_IC(self, ds_ctrl_ic:xr.Dataset, ds_pert:xr.Dataset):
        """
        Function adds the "raw" perturbations to the contorl file
        Input:
            ds_pert: xr.Dataset: "raw" pertrubations
        Returns:
            ds_pert_ic: xr.Dataset: Perturbed control file
        --------

        """

        ds_pert_ic = ds_ctrl_ic.copy(deep=True)
        
        for var in self.perturb_vars:
            ctrl, pert = ds_ctrl_ic[var], ds_pert[var]
            err = f"Dimension mismatch fo Variable {var} --> Ctrl: {ctrl.shape}  |  Pert: {pert.shape} "
            assert ctrl.shape == pert.shape, err
            ds_pert_ic = ds_pert_ic.assign({var: ctrl + pert.values})
        return ds_pert_ic

    # ====================================================================================================================


    def modify_namelist_file(
            self, 
            namelist_dir:Path,
            tstart:datetime, 
            tend:datetime, 
            dtwrite_restart:str, 
            read_active:int=1, 
            write_active:int=1,
            restart_input:str|None=None
            ):
        """ 
        This function modifies graspIn.000.nml files in the following ways:
            - Change start datetime of simulation (dofdif)      --> t_start
            - Change end datetime of simulation (doldif)        --> t_start + dt_iter
            - Change name of read-restart file  --> graspInRestart_<YYYYMMDDHHmm>.000.nc according to dofdif
        """
        def _get_datelist(t:datetime):
            """ Return list of date constituents; from year to seconds based on DATETIME """
            return [t.year, t.month, t.day, t.hour, t.minute, t.second, 0]
        
        # Ensure that timing exists
        if not isinstance(tstart, datetime) or not isinstance(tend, datetime):
            raise ValueError(f"Time of start/end (tstart_window/tend_window) simulation must be of type datetime!!")
        
        # --- 1) Handle timing
        dtwrite    = pd.Timedelta(dtwrite_restart).total_seconds()
        t_previous = tstart - timedelta(seconds=dtwrite)

        timetag_now  = tstart.strftime('%Y%m%d%H%M')
        timetag_prev = t_previous.strftime('%Y%m%d%H%M')
        # Set default
        if restart_input is None and read_active==1:
            restart_input = f"graspInRestart_{timetag_now}.000.nc"


        # --- 2) Create patch dict that replaces parts of graspIn.000.nml 
        patch = {
            'RUN': {'dofdif': _get_datelist(tstart), 
                    'doldif': _get_datelist(tend)},
            'WRITERESTART': {'dtwrite': int(dtwrite), 
                             'lactive': write_active},
            'READRESTART' : {'file':    restart_input,
                             'lactive': read_active}
                    }

        # --- 2) Apply changes to namelist file
        nml_file = namelist_dir / "graspIn.000.nml"
        tmp_file = namelist_dir / "graspIn_TMP.000.nml"
        f90nml.patch(nml_file, patch, tmp_file)

        # --- 3) Rename new nml-file  and save old namelist files for debugging purposes
        archive_name = namelist_dir / f"graspIn_{timetag_prev}.000.nml"
        nml_file.rename(archive_name)
        tmp_file.rename(nml_file)



    def dummy_run_to_create_restart_4_spinup(self, 
                                             nml_folder:Path,
                                             t_start_sim: datetime,
                                             dt_sim_true:int
                                             ) -> None:
        """ 
        NOTE: ONLY Run this for the Control-SpinUP runs BEOFRE creating ensemble folders
        
        1) Modify namelist:
            - Change runtime to 1 second & write restart file after 1 second (dummy run)
        2) RUN ASPIRE
        3) Change name of graspOutRestart.000.nc to graspInRestart.000.nc
        4) Modify namelist:
            - Correct runtime (e.g. 4hours)
            - Read-Restart file
            - Write Restart file at end of spin-up

        --> This is solely applied to the reference folder. After function is applied, reference spin-up 
            folder can be copied to create ensemble-members
        """
        if self.member_id == "":
            
            # --- 1) Modify namelist file
            dt_dummy = 1
            tend_dummy = t_start_sim + timedelta(seconds=1)
            self.modify_namelist_file(
                namelist_dir=nml_folder,
                tstart=t_start_sim, 
                tend=tend_dummy,
                dtwrite_restart=f"{dt_dummy}s",
                read_active=0,
                write_active=1)
            
            # --- 2) Run dummy aspire
            print("Run Dummy Aspire")
            utils_aspire.aspire(nml_dir=str(nml_folder))

            # --- 3) Rename restart-file
            outfile = nml_folder / "graspOutRestart.000.nc"
            newname = nml_folder / "graspInRestart_spinup.000.nc"
            outfile.rename(newname)

            # --- 4) Modify Namelist-file to run-over entire spinup period
            print("Change namelist file back to normal")
            tend_spinup = t_start_sim + timedelta(seconds=dt_sim_true)
            self.modify_namelist_file(
                namelist_dir=nml_folder,
                tstart=t_start_sim, tend=tend_spinup,
                dtwrite_restart=f"{dt_sim_true}s",
                read_active=1,
                write_active=1,
                restart_input="graspInRestart_spinup.000.nc")
        else:
            print(f"WARNING: Trying to setup dummy spinup for member {self.member_id} --> THIS IS IGNORED!!")





    def rename_output_files(self, debug=False):
        """ Rename graspOutRestart and graspOutSimdata """
        # Create old fild-names and path (that will be changed)
        member_dir = Path(self.member_dir)
        restart_plane = member_dir / "graspOutRestart.000.nc"
        simdata_plane = member_dir / "graspOutSimdata.000.nc"
        # Rename Files
        simdata_plane.rename(member_dir / f"graspOutSimdata_{self.timetag_next}.000.nc")
        restart_plane.rename(member_dir / f"graspOutRestart_{self.timetag_next}.000.nc")

        # For control runs, copy graspOut to graspIn rest
        if self.member_id == "":  # Identifier for control run
            shutil.copy(
                member_dir / f"graspOutRestart_{self.timetag_next}.000.nc",
                member_dir / f"graspInRestart_{self.timetag_next}.000.nc"
            )

        if debug:
            print(f"Rename file: {member_dir}/graspOutSimdata_{self.timetag_next}.000.nc")
            print(f"Rename file: {member_dir}/graspOutRestart_{self.timetag_next}.000.nc")




  
    def save(self, ds:xr.Dataset, fname:str, add_timetag:bool=True):
        """ 
        Saves dataset (either perturbation or restart file)

        fname is either "graspOutPerturbations" or "graspInRestart"
        """
        app = f"_{self.timetag}" if add_timetag else ""
        savepath = self.member_dir / f"{fname}{app}.000.nc" 
        
        util.save_ds(ds, path=savepath)




    # **************************************************************************************************************************
    # ****************************************** TODO test this stuff that it properly works ***********************************
    def define_subdomain(self, ds):
        """ 
        Selects a inner-subdomain that is xy_boundary gird-points away from the 
        later lateral and z_boundary gridpoints away from the bottom/top boundary.

        Parameter:
        ----------
            ds: xr.Dataset OR xr.DataArray that will be subslected
            xy_boundary: int, indices how many gridpoints away from lateral boundary
            z_boundary: int, indices how many gridpoints away from bottom/top boundary
        
        Returns:
        --------
            - Same shape as input (ds) --> xr.Dataset or xr.DataArray but only inner boundary
              I.e. Domain is on hori-dims 2*xy_boundary smaller and vertical 2*z_boundary smaller.
            - Dict with dimensions-slices

        """
        ds_inner = ds.copy(deep=True)  # DO NOT WORK ON COPY OF ds
        # --- 2.1) Create a dictionary with dimension as key and inner domain indices as value
        hori_dims = util.get_horizontal_dim_names(ds_inner)
        dimdict = dict((d,slice(self.xy_boundary,-self.xy_boundary)) for d in hori_dims)
        dimdict["zf"] = slice(self.z_boundary,-self.z_boundary)
        return ds_inner.isel(dimdict), dimdict
    

    def assign_subdomain(self, da_orig: xr.DataArray, da_new: xr.DataArray, dimdict: dict, debug:bool=False) -> xr.DataArray:
        """
        Replace the inner subdomain of da_orig with da_new, where 'dimdict' are gridpoint (indices) slices.
        """
        # --- 1) Build a boolean mask (all False) with same shape as da_orig
        mask = xr.zeros_like(da_orig, dtype=bool)

        # --- 2) Flip the inner region to True using positional indexing.
        mask_inner = mask.isel(dimdict)
        mask_inner.data[...] = True  # in-place fill

        # --- 3) Ensure da_new aligns in dimension order, then broadcast to full size only where mask is True
        da_new_aligned = da_new.transpose(*da_orig.dims, missing_dims="ignore")
        da_replaced = xr.where(mask, da_new_aligned.broadcast_like(da_orig), da_orig)
        return da_replaced


    def add_zero_boundaries(self, da_new):
        """
        Return `da_new` with zeros at the boundaries.

        Parameters
        ----------
        da_new  : xr.Dataset    Input data on the *full* grid.
        Returns
        -------
            Input data with zeros at the boundaries.
        """
        # --- 1) Boolean mask: False everywhere
        mask = xr.zeros_like(da_new, dtype=bool)

        # --- 2) Create a dictionary with dimension as key and inner domain indices as value
        hori_dims = util.get_horizontal_dim_names(da_new)
        dimdict = dict((d,slice(self.xy_boundary,-self.xy_boundary)) for d in hori_dims)

        # 2) Build inner slices from dimdict
        inner_slices = {}
        for dim, idx in dimdict.items():
            inner_slices[dim] = idx
            
        # 3) Mark inner region as True (in-place on the view)
        mask_inner = mask.isel(**inner_slices)
        mask_inner.data[...] = True

        # 4) Keep values inside mask, zero outside
        zeros = xr.zeros_like(da_new)
        return xr.where(mask, da_new, zeros)


