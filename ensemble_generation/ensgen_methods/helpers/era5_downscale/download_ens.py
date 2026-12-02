
import cfgrib
import cdsapi
import xarray as xr
import subprocess, sys
from pathlib import Path



def load_grib_return_ds(fn):
    """ 
    Load grib files using xarray and return dataset -- return list of groups if required 
        - NOTE: if grib given in spherical harmonics, use: << cdo sp2gpl output era5_ml_t_gridpoint.nc >>
    """
    # groups  = cfgrib.open_datasets(fn)
    
    # added 29-08-2026:
    groups  = cfgrib.open_datasets(fn, backend_kwargs={"read_keys": ["pv"]})
    
    if len(groups)==1:
        return groups[0]
    else:
        ds_list = []
        for i, g in enumerate(groups):
            print(f"Group Number{i}\t\tAttributes:{g.attrs}")
            ds_list.append(g)
        ds = xr.merge(ds_list, compat="no_conflicts", join="exact")
        return ds



# Path to store files
RE = 6_371_229  # Radius of earth (perfect sphere) [m]
G0 = 9.80665    # Standard gravity [ms^-2]


###################################
###        ERA5 SETTINGS        ###
###################################
"""
================================================================================================
||  UPPER-LEVEL:                            |     SURFACE:                                    ||          
||  ------------                            |     --------                                    ||              
||  129: Geopotential (z)       (netcdf)    |     134: p (srfc pressure)      (NETCDF)        ||          
||  130: Temp (t)               (netcdf)    |                                                 ||          
||  131: U                      (netcdf)    |                                                 ||              
||  132: V                      (netcdf)    |                                                 ||  
||  133: q                      (netcdf)    |                                                 ||      
||  135: W                      (netcdf)    |                                                 ||          
||  138: relative Vorticity     (netcdf)    |                                                 ||                  
||  152: lnsp                   (GRIB only) |                                                 ||
||  155: Divergence             (netcdf)    |                                                 ||
================================================================================================
"""
# List of parameters
PARAM_LIST_ML = "129/130/131/132/133/152" #"129/130/131/132/133/135/138/152/155"

# LonLat-BOX
LON_W,LON_E = -5, 15
LAT_S,LAT_N = 40,60

# Hybrid-levels   <-->   NOTE: level 1 MUST be included (surface pressure and geopot. are stored there; needed for 3d geopt. calculations) !!!
levelist = "1/80/81/82/83/84/85/86/87/88/89/90/91/92/93/94/95/96/97/98/99/100/101/102/103/104/105/106/107/108/109/110/111/112/113/114/115/116/117/118/119/120/121/122/123/124/125/126/127/128/129/130/131/132/133/134/135/136/137"


# -----------------------------------------------------------------------------

# All available times for ERA5 ensemble
hourlist = ["00:00:00", "03:00:00", "06:00:00", "09:00:00", "12:00:00", "15:00:00", "18:00:00", "21:00:00"]
dates = [
    "2025-04-14",
    "2025-04-15"
]


datehours = [
    ["2025-04-14", "03:00:00"],
    ["2025-04-14", "06:00:00"],
    ["2025-04-14", "09:00:00"],
]

#------------------------------------------------------------------------------------------------------------------------------
## --- MAIN LOOP:
#       - Download GRIB files
#       - Compute geopotential heights
#------------------------------------------------------------------------------------------------------------------------------

def process_era5_ensemble(
    datehours,
    basepath=Path("/home/maxf/projects/REFORM/data/era5/era5_ensemble/"),
    PARAM_LIST_ML=PARAM_LIST_ML,
    levelist=levelist,
    LON_W=LON_W,
    LON_E=LON_E,
    LAT_S=LAT_S,
    LAT_N=LAT_N,
):

    """Download ERA5 ensemble, compute geopotential heights and save NetCDF."""
    c = cdsapi.Client()


    for datehour in datehours:
        date,hour = datehour
        # -- Specify Path (create new one if encessary)
        yyyy,mm,dd = date.split("-")
        savepath = basepath / "grib" / yyyy / mm
        # Check if Path exists else create it
        if not savepath.is_dir():
            savepath.mkdir(parents=True, exist_ok=False)
        # -- specify save-path for file
        pfile = savepath / f"P{date.replace('-','')}_{hour[0:2]}.grib" 
        gfile = savepath / f"G{date.replace('-','')}_{hour[0:2]}.grib" 

        print(f"\nDownload ERA5-ensemble for {date} {hour[0:5]}",
            "\n--------------------------------------------")
        # -- Download ERA5 ensemble
        c.retrieve(
            "reanalysis-era5-complete",
            {
                "class"   : "ea",
                "stream"  : "enda",                             # ensemble analysis
                "type"    : "an",
                "expver"  : "1",
                "date"    : date,
                "time"    : hour,
                "levtype" : "ml",
                "levelist": levelist,
                "number"  : "0/1/2/3/4/5/6/7/8/9",              # ensemble members
                "param"   : PARAM_LIST_ML,
                "grid"    : "0.25/0.25",                        # force regular lat/lon output (NOTE: actual output of era5 ens is 63km --> cloer to 0.5°)
                "area"    : f"{LAT_N}/{LON_W}/{LAT_S}/{LON_E}", # N/W/S/E  
                "format"  : "grib",
            },
            pfile    
        )



        print("Compute geopotential on hybrid-levels")
        
        # Build relative path to the target script
        base_path = Path(__file__).resolve().parent
        path_compute_geopot_py = base_path / "compute_geopotential_on_ml.py"
        
        cmd = [
            sys.executable,
            str(path_compute_geopot_py),
            str(pfile),
            str(pfile),
            "-o", str(gfile),
            "-l", levelist
        ]
        # -- RUN ECMWF script to compute_geopotential_on_ml.py with flags (input-files; levellist; out-file)
        subprocess.run(cmd, check=True)



        # -- Specify Path (create new one if encessary)
        savepath = basepath / "netcdf" / yyyy / mm
        if not savepath.is_dir():       # Check if Path exists else create it
            savepath.mkdir(parents=True, exist_ok=False)
        pfile = savepath / f"P{date.replace('-','')}_{hour[0:2]}.nc" 

        ds_era = load_grib_return_ds(fn=f"{basepath}/grib/{yyyy}/{mm}/P{yyyy}{mm}{dd}_{hour[0:2]}.grib")
        ds_geo = load_grib_return_ds(fn=f"{basepath}/grib/{yyyy}/{mm}/G{yyyy}{mm}{dd}_{hour[0:2]}.grib")


        # Add geometric height alt=Re∗h/(Re−h) (Re: raidus of the earth || h: geopotneital height)
        H_sfc = ds_era["z"].isel(number=0) / G0   # NOTE: All members have same geopotential 
        H_ml  = ds_geo["z"] / G0                    # geopotential height (m)

        # Get Geometric Height (Above.Sea.Level)
        z_asl      = (RE * H_ml) / (RE - H_ml)      # geometric height ASL (m)
        # Get Geometric height (Above.Ground.Level)
        z_sfc      = (RE * H_sfc) / (RE - H_sfc)  
        alt_sfc_3d = z_sfc.broadcast_like(z_asl)    # (number, level, lat, lon)
        z_agl      = z_asl - alt_sfc_3d  

        # Attach to ds_era with correct dims and attributes
        ds_era["z_asl"] = z_asl
        ds_era["z_agl"] = z_agl

        # Save dataset
        print(f"Save as NetCDF as: {pfile}\n")
        ds_era.to_netcdf(pfile)









