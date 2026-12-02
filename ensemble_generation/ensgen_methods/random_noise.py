
import numpy as np
import xarray as xr
import random

# Add .../REFORM/src to sys.path, s.t. i can improt my own modelus!!
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# OWN MODULES
from ensemble4da.ensemble_generation.member_nanny import MemberNanny
import utils.util as util


class RandomNoise():
    """ Class that handles the creation of random Noise (Red or White) """
    def __init__(self,
                 red_noise:bool,
                 member_nr:int|None=None,
                 ) -> None:
        """ 
        Class that creates White or Red Noise.

        Parameter:
        ----------
        red_noise : bool
            RedNoise (true) or WhiteNoise (false)
        
        member_nr : int | None
            If int, random slope generation of spectrum: alpha is then between 2 and 3. If None is specified, I take a default value of 2.5
            Also, the seed will be used to specify the random seed. If it is None, a completely random (unreproducible) seed is chosen, otherwise I choose a seed 14*member_nr

        alpha : float
            Power spectrum slope: P(k) ~ k^{-alpha}
        """
        # --- Inits
        self.red_noise = red_noise
        if member_nr is None:
            seed = random.randrange(2**32)
            self.alpha = 2 
        else:
            seed = 14*member_nr
            self.alpha= 2 + ((member_nr+1)/6)
            # self.alpha= 2 + (member_nr+1) * member_nr             # WRONGGGGG --> But had good results sometime
        
        self.rng = np.random.default_rng(seed=seed)


    def generate_perturbation(
            self, 
            da_shapelike: xr.DataArray, 
            sigma: float, 
            ) -> xr.DataArray:
        """
        Generates a perturbation field. Either white Noise or spatially correlated.
        
        Args:
            da (xr.DataArray): Reference field which gives size of perturbation field (values of da do not matter).
            sigma (float): Scaling factor for noise. This is the desired standard-deviation of the field
        
        Returns:
            xr.DataArray: Perturbation field.
        """
        # ---------------------------------------------
        # --- RedNoise ---
        if self.red_noise:
            nz = da_shapelike.sizes[[d for d in da_shapelike.dims if d.startswith("z")][0]]
            ny = da_shapelike.sizes[[d for d in da_shapelike.dims if d.startswith("y")][0]]
            nx = da_shapelike.sizes[[d for d in da_shapelike.dims if d.startswith("x")][0]]
            noise = self.create_rednoise(nz, ny, nx, normalize_amplitude=True) # Perturbations are already scaled
        # --- WhiteNoise ---
        else:
            # Generate 3d White-Noise field
            noise = self.rng.normal(loc=0.0, scale=1.0, size=da_shapelike.shape)
        
        # --- Rescale field to unit variance ---
        noise_norm = noise / np.std(noise)
        # ---------------------------------------------
        
        # --- 1) Convert perturbation np.ndarray to xr.DataArray
        da_noise_norm = xr.DataArray(data=noise_norm, dims=da_shapelike.dims, coords=da_shapelike.coords)
        
        # --- 2) Scale standard deviation to desired level (sigma)
        da_pert = da_noise_norm * sigma    # Scale to desired standard-deviation 

        # Return perturbation array
        return da_pert


    # =======================================================================================
    # -----------------------                RED NOISE                -----------------------
    # =======================================================================================

    def create_rednoise(self, nz, ny, nx, normalize_amplitude:bool=True):
        """
        Generate isotropic 3D red noise with z,y,x ordering.
    
        Inputs:
        nz, ny, nx : int
            Grid sizes in z, y, x order

        Returns:
        field : ndarray, shape (nz, ny, nx)
            Real-valued red-noise field with unit variance
        """
        
        kz = np.fft.fftfreq(nz)
        ky = np.fft.fftfreq(ny)
        kx = np.fft.fftfreq(nx)
        kz, ky, kx = np.meshgrid(kz, ky, kx, indexing="ij")
    
        # Isotropic wavenumber magnitude
        k = np.sqrt(kz**2 + ky**2 + kx**2)
        k[0, 0, 0] = np.inf
    
        amplitude = k ** (-self.alpha / 2)
    
        noise_hat = self.rng.normal(size=amplitude.shape) + 1j * self.rng.normal(size=amplitude.shape)
    
        # Inverse FFT to physical space
        field = np.fft.irfftn(noise_hat * amplitude, s=(nz, ny, nx))
    
        # Normalize RMS amplitude
        if normalize_amplitude:
            field = field / field.std()
        return field






class RandomNoiseEnsemble(MemberNanny):
    """
    Represents one ensemble member that is perturbed with random noise (Red or White)
    """
    def __init__(self, 
                 context, 
                 member_nr:int|None,
                 red_noise:bool, 
                 t_init,
                 verbose: int = 1,
                 ):
        
        super().__init__(context, 
                         member_nr,
                         verbose=verbose)


        # --- Innit perturbation generation class
        self.randnoise = RandomNoise(red_noise=red_noise, member_nr=member_nr)
        # --- Specify type of Noise
        self.red_noise:bool = red_noise
        # --- Update timing based on the new start-time
        self.update_timing(tstart_window=t_init, dt_run=self.dt_spinup, debug=False)

        



    def _create_random_perturbation(self, da_shapelike, pert_sigma):
        """ 
        This function takes a xr.DataArray as input that serves as the ba blueprint for the shape.
        Returns 
        """
        
        # --- 1) Create a dictionary with dimension as key and inner domain indices as value
        da_shapelike_inner, dimdict = self.define_subdomain(da_shapelike)
        # --- 2) Create (Red/White) perturbations in inner domain

        da_pert_inner = self.randnoise.generate_perturbation(
            da_shapelike=da_shapelike_inner, 
            sigma=pert_sigma, 
            )
        # --- 3) Insert inner xr.DataArray to xr.DataArray (OF DULL DIMENSION SIZE!!!)
        ds_zeros = xr.zeros_like(da_shapelike)
        da_pert  = self.assign_subdomain(da_orig=ds_zeros, da_new=da_pert_inner, dimdict=dimdict)
        return da_pert





    def create_perturb_ds(self, ds_shapelike:xr.Dataset):
        """
        Creates a dataset of perturbations (Red / White) based on perturbation_dict that is specified in config.

        Returns:
            ds_pert_ic: xr.Dataset: dataset with number of vars as specified in config. Fields are perturbations 
        """
        
        # --- 1) Load initial graspInRestart file (after spin-up or reference file from BV)
        ds_pert = ds_shapelike.copy(deep=True)
        
        # # --- 2) Restagger perturbation back to C-grid (with xh, yh)
        # xh, yh = ds_ctrl_ic["xh"].values, ds_ctrl_ic["yh"].values
        # ds_pert = util.restagger_u_v(ds_pert, xh, yh, xf_offset=0, yf_offset=0):

        # --- 3) Add initial random perturbations to control I.C. field        
        for var, sigma_var in self.perturb_dict.items():
            da_pert = self._create_random_perturbation(
                da_shapelike=ds_pert[var], 
                pert_sigma=sigma_var)
            ds_pert = ds_pert.assign({var: da_pert})
        
        return ds_pert
    



    def initiate_ensemble_member(self, ds_ctrl_ic:xr.Dataset|None):
        """
        Override method to create random noise ensemble member!
        
        Function does following steps:
            1) Create Perturbations field
            2) Add perturbations to control I.C. file
            3) Save ensemble-member I.C. file in member-dir. (as graspInRestart file)
        
        """
        assert ds_ctrl_ic is not None, "ds_ctrl_ic (Control I.C) must be specified, but was None!!"

        # --- 1) Create Perturbation ds (raw perturbations)
        ds_pert = self.create_perturb_ds(ds_ctrl_ic)

        # --- 2) Add perturbations to control
        ds_pert_ic = self.add_perts_to_IC(ds_ctrl_ic, ds_pert)

        # --- 3) Save ensemble member in spin-up member directory
        member_id  = f"_m{str(self.member_nr).zfill(2)}"
        spinup_dir = self.path_dict["spinup"] / self.t_spinup.strftime("%Y/%m/%d/%H")
        member_dir = f"{spinup_dir}{member_id}"
        fname = "graspInRestart_spinup.000.nc"
        util.save_ds(ds=ds_pert_ic, path=f"{member_dir}/{fname}")










