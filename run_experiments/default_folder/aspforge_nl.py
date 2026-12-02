"""
This script runs only on whiffle servers
"""

import warnings
import pandas as pd
import whipy as wp
import aspforge

args = wp.processor.parse_command_line_args()


def do_invariant_steps():
    if aspforge.utils.include_step("lbc", args["include"], args["exclude"]):
        aspforge.graspInLBC.create_invariant(
            dm,
            land_sea_mask="default",
            land_use="default",
            preset="nwp",
            fname=f"{exp_path}/graspInLBCInvariant.{simid}.nc",
        )

    if aspforge.utils.include_step("obstacles", args["include"], args["exclude"]):
        aspforge.graspInObstacles.create_invariant(
            dm,
            dtm="default",
            dsm="default",
            #chm="default",
            fname=f"{exp_path}/graspInObstacles.{simid}.nc",
        )


def do_variant_steps(init):
    tree = f"{init.year:04d}/{init.month:02d}/{init.day:02d}"

    if aspforge.utils.include_step("nwp", args["include"], args["exclude"]):
        aspforge.graspInNWP.create(
            dm,
            "era5an_pl",
            init,
            start_wrt_init,
            end_wrt_init,
            fname=f"{exp_path}/{tree}/graspInNWP.{simid}.nc",
            do_radiation=False,
        )

    if aspforge.utils.include_step("lbc", args["include"], args["exclude"]):
        aspforge.graspInLBC.create_variant(
            wp.open_netcdf(f"{exp_path}/graspInLBCInvariant.{simid}.nc"),
            dm,
            "era5an_pl",
            init,
            start_wrt_init,
            end_wrt_init,
            preset="nwp",
            ds_nwp=wp.open_netcdf(f"{exp_path}/{tree}/graspInNWP.{simid}.nc"),
            fname=f"{exp_path}/{tree}/graspInLBC.{simid}.nc",
            albedo="modis_albedo_spectral",
            finalize_kwargs={"keep": []}, 
         )


    if aspforge.utils.include_step("fill_template", args["include"], args["exclude"]):
        aspforge.graspNamelist.fill_meta_namelist_for_nwp(
            init,
            dm,
            "nwp:meso:online_radiation:diagnose_abl_height",
            f"{exp_path}/{tree}/graspIn.{simid}.nml",
            fname_nwp=f"{exp_path}/{tree}/graspInNWP.{simid}.nc",
            fname_lbc=f"{exp_path}/{tree}/graspInLBC.{simid}.nc",
            fname_obstacles=f"{exp_path}/graspInObstacles.{simid}.nc",
            start_wrt_init=start_wrt_init,
            end_wrt_init=end_wrt_init,
            set_items={
                "LBC.lmalbedo": True,  # boolean to load multiwavelength albedo
                "STATSIMDATA.lactive": True,
                "STATSIMDATA.dtav": 10800,
                "STATSIMDATA.dtwrite": 10800,
                "STATSIMDATA.var": "'codl[:,:],codi[:,:],lwp[:,:],iwp[:,:],wvp[:,:],Ts[:,:]'",
                "STATSIMDATA2.lactive": True,
                "STATSIMDATA2.dtav": 10800,
                "STATSIMDATA2.dtwrite": 10800,
                "STATSIMDATA2.var": "'Ts[8:248, 8:248], qt[:, 8:248, 8:248], qi[:, 8:248, 8:248], TC[:, 8:248, 8:248], ql[:, 8:248, 8:248], qr[:, 8:248, 8:248], rhohydrof[:, 8:248, 8:248]'",
                "OSSE_MSG.lactive": True,
                "OSSE_MSG.laspecrad": True,
                "OSSE_MSG.tstart": 32400,  # specific to Cabauw, depends on lattitude. Should make this solve itself
                "OSSE_MSG.dt_doit": 10800,
                "EXTRADIAGNOSTICS.lactive": True,
                "EXTRADIAGNOSTICS.var": "'zi_Thl,qlf,qif,codl,qsat,esat,rh,codl,codi,lwp,iwp,wvp,cbh,cth,ctt,cc,cf,adv_fluxes,sgs_fluxes,rhohydrof,phydrof'",
                "PHYSICS.radiation_method": 1,
                "MICROPHYSICS.imicro": 5,
            },
        )

    #if aspforge.utils.include_step("load_satellite", args["include"], args["exclude"]):
    #    aspforge.graspInSat.create_satfile(
    #        domains["meso"],
    #        init,
    #        start_wrt_init,
    #        end_wrt_init,
    #        time_between_obs=pd.to_timedelta(
    #            "3h"
    #        ),  # if 0 take all observations between start and end
    #        remove_raw=True,
    #        dest_dir=f"{exp_path}/satellite_data",  # just the directory to store the raw satellite data
    #        fname=f"{exp_path}/{tree}/satellite_data.{simid}.nc",  # automatically handles multiple #sources
    #        data_source="MSG",
    #    )

    aspecrad_yml = (
        {
            "lspectral": True,
            #"varswrite": ["albedo_dir", "albedo_dif", "emiss"],
            "spectral_choice": "MSG",
            "lMdep_sea_albedo": True,
            "lQsoildep_emis": True,
            "nbins": 100,
            "droplet_dispersion_modifier": 1.0
        },
    )
    wp.to_yaml(aspecrad_yml, f"{exp_path}/{tree}/aspecrad.yml")
    aspconfig_yml = {"plugins": ["${ASPECRAD_LIB}/libaspecrad.so"]}
    wp.to_yaml(aspconfig_yml, f"{exp_path}/{tree}/aspconfig.yml")


exp_path = "./cabauw/"

start_wrt_init = "0h"
end_wrt_init = "16h"

#days = [1, 4, 7, 10, 13, 16, 19, 25, 28]
days = [1] #, 7, 13, 19, 25]

dates = [
    pd.Timestamp(year=2024, month=month, day=day)
    for month in range(1, 13)
    for day in days
]
inits = pd.DatetimeIndex(dates)

#inits = pd.to_datetime(['2024/01/22/00']) #, '2024/02/22/00', '2024/03/22/00', '2024/04/22/00','2024/05/22/00', '2024/06/22/00','2024/07/22/00','2024/08/22/00', '2024/9/22/00', '2024/10/22/00', '2024/11/22/00', '2024/12/22/00'] )

domains = {
#    "meso": wp.suggest_domain(
#        c=(4.9262, 51.9703),
#        d=(2000, 2000, 50),
#        N=(256, 256, 128),
#        L=(None, None, 20000),
#    ),
    "les": wp.suggest_domain(
        c=([4.9262, 51.9703]),
        d=(100, 100, 25),
        N=(128, 128, 256),
        L=(None, None, 15000),
    ),
#    "les2": wp.suggest_domain(
#        c=([153.6, -28.84]),
#        d=(100, 100, 25),
#        N=(256, 256, 256),
#        L=(None, None, 19900),
#    ),
#    "les3": wp.suggest_domain(
#        c=([151.7, -29.68]),
#        d=(100, 100, 25),
#        N=(256, 256, 256),
#        L=(None, None, 19900),
#    ),
}

for simid in domains:
    dm = domains[simid]
    do_invariant_steps()
    for i in range(len(inits)):
        do_variant_steps(inits[i])
