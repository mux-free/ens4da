#%%
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import math
from scipy.ndimage import gaussian_filter
import scipy.stats as stats
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ensemble4da.ensemble_generation.ensgen_methods.random_noise import RandomNoiseEnsemble


#%%
rng = np.random.default_rng()

def generate_perturbation(
        da_shapelike: xr.DataArray, 
        sigma: float, 
        scale_factor=0.5,
        max_scale=128
        ) -> xr.DataArray:
    """
    Generates a perturbation field. Either white Noise or spatially correlated.
    
    Args:
        da (xr.DataArray): Reference field which gives size of perturbation field (values of da do not matter).
        sigma (float): Scaling factor for noise. This is the desired standard-deviation of the field
    
    Returns:
        xr.DataArray: Perturbation field.
    """
    # --- 1) Generate 3d White-Noise field
    
    noise = rng.normal(loc=0.0, scale=1.0, size=da_shapelike.shape)
    noise = create_rednoise(shape=da_shapelike.shape, scale_factor=scale_factor, max_scale=max_scale)
    
    # --- 3) Scale perturbation, s.t. variance == 1
    noise /= np.std(noise)
    # --- 4) Convert perturbation numpy-array to xr.DataArray
    da_noise = xr.DataArray(data=noise, dims=da_shapelike.dims, coords=da_shapelike.coords)
    # --- 5) Scale standard deviation to desired level (sigma)
    da_pert = da_noise * sigma    # Scale to desired standard-deviation 
    # Return perturbation array
    return da_pert



# ==========================================================================================
# -------------                          RED NOISE               ---------------------------
# ==========================================================================================
def create_rednoise( 
        shape, 
        scale_factor=0.5,
        max_scale=128):
    """ Spatially correlate noise over different scales """
    
    
    # Define superpos for spatially correlated noise
    max_power = np.round(math.log(max_scale ,2)) # Log_2 of grid-points
    
    # spatial_corr_scales = [0,1,2,3,5,10,12,18,24,32,64,128] 
    spatial_corr_scales = [2**n for n in range(int(max_power))]

    w = rng.normal(0.0, 1.0, size=shape)

    perturbations = []
    for scale in spatial_corr_scales:
        # Apply Gaussian filter for the current spatial-scale
        filtered_noise = gaussian_filter(w, sigma=scale, mode='reflect')
        # Scale filtered noise to unit variance
        filtered_noise /= np.std(filtered_noise)
        
        # NOTE: Decreasing weight of larger scales, otherwise they dominate (visually)
        weight = 1.0 - scale_factor * scale/np.max(spatial_corr_scales)
        perturbations.append(filtered_noise * weight)

    # Superimpose all scale components
    final_perturbation = np.sum(perturbations, axis=0)
    return final_perturbation


    # def create_rednoise(
    #     self,
    #     shape,
    #     sigmas_h=(1, 2, 4, 8, 16, 32, 64, 128),
    #     beta=2,
    #     mode="reflect",
    #     normalize="std",
    #     sigma_z=2,              # correlation in vertical layers (1–4 is typical)
    # ):
    #     """
    #     Create a multiscale 'red' noise field on a 2D grid using Gaussian band-pass components.

    #     Parameters
    #     ----------
    #     shape : tuple
    #         Grid shape, e.g. (256, 256).
    #     sigmas : sequence
    #         Increasing Gaussian sigmas in grid points (dyadic scales work well).
    #     beta : float
    #         Controls redness. Rough intuition:
    #         beta ~ 0   -> whiter
    #         beta ~ 1   -> mildly red
    #         beta ~ 2   -> quite red (often a good start)
    #         (This is an approximate spectral control, not an exact FFT power-law.)
    #     mode : str
    #         Boundary condition for gaussian_filter. Use "reflect" for non-periodic fields.
    #     normalize : {"std","none"}
    #         If "std", normalize final field to unit standard deviation.

    #     Returns
    #     -------
    #     field : ndarray
    #         Correlated noise field (float64) of given shape.
    #     """
    #     nz, ny, nx = shape
    #     rng = np.random.default_rng(14)

    #     sigmas_h = np.asarray(sigmas_h, dtype=float)
    #     if np.any(sigmas_h <= 0) or np.any(np.diff(sigmas_h) <= 0):
    #         raise ValueError("sigmas_h must be strictly increasing and positive")

    #     out = np.zeros(shape, dtype=float)

    #     # --- multiscale horizontal bands ---
    #     for s0, s1 in zip(sigmas_h[:-1], sigmas_h[1:]):
    #         w = rng.normal(0.0, 1.0, size=shape)

    #         # anisotropic filtering: (z, y, x)
    #         low0 = scipy.ndimage.gaussian_filter(w, sigma=(sigma_z, s0, s0), mode=mode)
    #         low1 = scipy.ndimage.gaussian_filter(w, sigma=(sigma_z, s1, s1), mode=mode)

    #         band = low1 - low0
    #         band -= band.mean()

    #         std = band.std()
    #         if std > 0:
    #             band /= std

    #         # weight: larger scales dominate when beta > 0
    #         s_mid = np.sqrt(s0 * s1)
    #         weight = s_mid ** (beta / 2) if beta != 0 else 1

    #         out += weight * band

    #     # --- add largest-scale residual ---
    #     w = rng.normal(0.0, 1.0, size=shape)
    #     smooth = scipy.ndimage.gaussian_filter(w, sigma=(sigma_z, sigmas_h[-1], sigmas_h[-1]), mode=mode)
    #     smooth -= smooth.mean()
    #     sstd = smooth.std()
    #     if sstd > 0:
    #         smooth /= sstd

    #     out += (sigmas_h[-1] ** (beta / 2.0) if beta != 0 else 1.0) * smooth

    #     # --- final normalization ---
    #     out -= out.mean()
    #     if normalize:
    #         ostd = out.std()
    #         if ostd > 0:
    #             out /= ostd

    #     return out








#%%


def perturb_3dfield(nz, ny, nx, A, seed=42, alpha=2.0):
    """
    Generate isotropic 3D red noise with z,y,x ordering.
 
    Parameters
    ----------
    nz, ny, nx : int
        Grid sizes in z, y, x order
    alpha : float
        Power spectrum slope: P(k) ~ k^{-alpha}
    A : float
        RMS amplitude of the field
 
    Returns
    -------
    field : ndarray, shape (nz, ny, nx)
        Real-valued red-noise field
    """
    np.random.seed(seed)
    
    kz = np.fft.fftfreq(nz)
    ky = np.fft.fftfreq(ny)
    kx = np.fft.fftfreq(nx)
    kz, ky, kx = np.meshgrid(kz, ky, kx, indexing="ij")
 
    # Isotropic wavenumber magnitude
    k = np.sqrt(kz**2 + ky**2 + kx**2)
    k[0, 0, 0] = np.inf  # remove mean
 
    amplitude = k ** (-alpha / 2)
 
    noise_hat = np.random.normal(size=amplitude.shape) + 1j * np.random.normal(
        size=amplitude.shape
    )
 
    # Inverse FFT to physical space
    field = np.fft.irfftn(noise_hat * amplitude, s=(nz, ny, nx))
 
    
    # Normalize RMS amplitude
    field -= field.mean()
    field = A * field / field.std()
    return field






#%%

def S_kh(f):
    """
    Power spectral density of a 2D (x,y) signal as a function of horizontal wavenumber |k|.
    Note that the power of wavenumbers between 1 and sqrt(2) is not included, meaning that the sum of the power spectrum does not completely retrieve the variance

    Parameters
    ----------
    f : 2D array in which both dimensions are equivalen (e.g. x and y, but not x and t.)

    Returns
    -------
    Pbins: 1D array
        The power spectral density
    kvals : array
        The dimensionless wavenumbers.  To convert to wavelength: lambda = L / kvals. To convert to frequency omega = k / T, where T is the time span of the the signal.

    """
    N, N = f.shape
    A = np.fft.fftn(f) / f.size  # the Fourier coefficients
    P = np.abs(A) ** 2  # the Fourier amplitudes
    kx, ky = (
        np.fft.fftfreq(N) * N,
        np.fft.fftfreq(N) * N,
    )  # the dimensionless wavenumbers (1 is one wavelength in the full domain, N/2 is the Nyquist wavelength)
    
    Kx, Ky = np.meshgrid(kx, ky)
    knrm = (Kx**2 + Ky**2) ** 0.5  # the norm of the wavevector (everything becomes positive, so that we only have to define positive bins)
    kbins = np.arange(0.5, N // 2 + 1, 1)  # the wavenumber bins (only positive)
    kvals = 0.5 * (kbins[1:] + kbins[:-1])  # the midpoints of those bins
    Sbins, _, _ = stats.binned_statistic(
        knrm.flatten(), P.flatten(), statistic="mean", bins=kbins
    )  # Power spectrum
    return Sbins, kvals



#%%
shape_like = (256,256,1)
L_km = shape_like[0] * 2.0


da_shape = xr.DataArray(
    data=np.zeros(shape_like), 
    dims=("x","y","z"), 
    coords=dict(
        z=np.arange(1,shape_like[2]+1),
        y=np.arange(1,shape_like[1]+1),
        x=np.arange(1,shape_like[0]+1),
        )
    )





#%%


pert_sigma = 1


fig,axs=plt.subplots(ncols=5,nrows=2, figsize=(15,5))
ax = axs.flatten()
fig2,ax2 = plt.subplots()

for i in range(10):
    da_rn_gaus = generate_perturbation(da_shapelike=da_shape, sigma=pert_sigma, scale_factor=i, max_scale=128)
    da_rn_gaus.squeeze().plot(ax=ax[i], vmax=3.1)

    # Spectrum
    bins_f, kvals_f = S_kh(da_rn_gaus.squeeze())
    spectrum_val = kvals_f*bins_f
    ax2.plot(kvals_f,bins_f)
    # ax2.plot(kvals_f,spectrum_val)
    ax2.loglog()




#%%





fig,axs=plt.subplots(ncols=5,nrows=2, figsize=(12,6))
ax = axs.flatten()

fig2,ax2 = plt.subplots()

for i in range(10):
    # alpha=1.5+i*0.2
    alpha= 1.5 + (i+2)
    alpha= 1.5 + ((i+1)/6)
    print(alpha)
    rn_four    = perturb_3dfield(nz=shape_like[2], ny=shape_like[1], nx=shape_like[0], A=pert_sigma, alpha=alpha, seed=42)
    da_rn_four = xr.DataArray(
        data=rn_four, 
        # dims=("x","y","z"), 
        dims=("z","y","x"), 
        coords=dict(x=np.arange(1,shape_like[0]+1),
                    y=np.arange(1,shape_like[1]+1),
                    z=np.arange(1,shape_like[2]+1))
        )
    da_rn_four.squeeze().plot(ax=ax[i], vmax=3.1)
    ax[i].set_title(f"alpha = {alpha}")

    
    bins_f, kvals_f = S_kh(da_rn_four.squeeze())

    ax2.invert_xaxis() 
    ax2.set_xlabel("Wavelength [km]")
    ax2.set_ylabel("k * Energy density [m^3*s^-2]")
    ax2.legend()


    N = 256
    dx_m = 2000.0
    L_m  = N * dx_m          # 512000 m
    L_km = L_m / 1000.0      # 512 km

    lam_km = (L_m / kvals_f) / 1000.0   # == L_km / kvals_f

    ax2.loglog(lam_km, bins_f, label=alpha)
    ax2.set_xlim(lam_km.max(), lam_km.min())   # robust “flip” on log axis
    ax2.set_xlabel("Wavelength [km]")

    # k, E = isotropic_energy_spectrum_2d(da_rn_four.squeeze().values, dx_m=2000.0)

    # lam_km = (2*np.pi / k) / 1000.0  # km

    # ax2.loglog(lam_km, E)
    # ax2.set_xlim(lam_km.max(), lam_km.min())   # reliable “flip” on log axis
    # ax2.set_xlabel("Wavelength [km]")
    # ax2.set_ylabel("E(k) [m^3 s$^{-2}$]")      # for u or v in m/s
        

#%%


