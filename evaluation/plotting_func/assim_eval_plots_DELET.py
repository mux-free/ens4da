
# import numpy as np
# import matplotlib.pylot as plt
# import scipy.stats as stats

# from pathlib import Path

# # Add .../REFORM/src to sys.path
# import sys
# sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# import ensemble4da.evaluation.metrics.innovation_diagnostics as innov_diag



# color_exp_dict = {
#     "wn": "cyan",
#     "rn": "tab:red",
#     "nmc": "tab:orange",
#     "bv": "tab:blue",
#     "era": "tab:purple",
#     "ctrl": "k"
# }

# title_ensgen_dict = {
#     "wn":   "White Noise",
#     "rn":   "Red Noise",
#     "nmc":  "NMC",
#     "bv":   "Breeding Vector",
#     "era":  "ERA5Ens",
#     "ctrl": "CTRL"
# }





# #### -------- PLOT Innovation statistics --> CHI_square & Norm. Rank Histogram
# #################################################################################

# def plot_chi_sq(innov_dict:dict):

#     fig,ax = plt.subplots(figsize=(7, 3))

#     for ensgen, diag in innov_dict.items():
#         plt.plot(
#             diag.chi2_norm["time"],
#             diag.chi2_norm,
#             label=ensgen,
#             alpha=0.8,
#             color=color_exp_dict[ensgen]
#         )

#     ax.axhline(1.0, color="k", linestyle="--", linewidth=1)
#     ax.set_ylabel(r"normalized $\chi^2$")
#     ax.set_xlabel("time")
#     ax.set_yscale("log")
#     ax.legend()
#     fig.tight_layout()


#     nrows=2
#     ncols=3
#     fig,axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(3*ncols, 2*nrows), sharey=True, sharex=True)
#     axs=axes.flatten()
#     # x-grid for Gaussian
#     x = np.linspace(-4, 4, 400)
#     gauss = stats.norm.pdf(x)

#     for idx, (ensgen, diag) in enumerate(innov_dict.items()):
#         z = diag.z_whitened
#         # z = z[np.isfinite(z)]

#         axs[idx].hist(z, bins=40, density=True, histtype="step", linewidth=2, label=ensgen, color=color_exp_dict[ensgen])
#         axs[idx].plot(x, gauss, "k-", linewidth=1)
#         axs[idx].legend()
        
#         if idx > 3:
#             axs[idx].set_xlabel(r"whitened innovation $z = S^{-1/2}d$")
#         if idx % 3 == 0:
#             axs[idx].set_ylabel("probability density")

#     for j in range(len(innov_dict), nrows*ncols):
#         axs[j].axis("off")

#     fig.tight_layout()

#     nrows=2
#     ncols=3
#     fig,axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(3*ncols, 2*nrows))
#     axs=axes.flatten()

#     for idx, (ensgen, diag) in enumerate(innov_dict.items()):
        
#         z = diag.z_whitened
#         z = z[np.isfinite(z)]
#         stats.probplot(z, dist="norm", plot=axs[idx])

#         axs[idx].plot([-3, 3], [-3, 3], "k--", linewidth=1)
        
#         axs[idx].set_title(title_ensgen_dict[ensgen])
#         if idx%3==0:
#             axs[idx].set_xlabel("theoretical quantiles")
        
#         if idx >= 3:
#             axs[idx].set_ylabel("sample quantiles")
        
#     fig.tight_layout()

