#%%
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import xarray as xr

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Iterable

# --- Own modules
import sys
sys.path.append('/home/maxf/projects/REFORM/src/')
from data.load_clean_data import CabauwDataLoader
sys.path.append('/home/maxf/projects/REFORM/src/utils/')
from utils_OBScoords import get_lidar_naming_pattern_dict, get_observation_coords
from utils_projection import lonlat_to_xy
import util
#%%

# --- helper
def _ensure_dt(ts) -> datetime:
    if isinstance(ts, datetime):
        return ts
    raise ValueError(f"Timestamp should be datetime instance, BUT was of type: {type(ts)}")


@dataclass
class ObsLoader:
    # --- Required input --> Dates (start and number of days)
    timestamp: datetime | Iterable[datetime]
    extra_days: int = 0                           
    station_names: list | str = "all"

    # --- Data sources
    lidar_coord_dict: dict = field(default_factory=dict)
    netcdf_folder: Path    = Path("/home/maxf/projects/REFORM/data/observation/NorthSea/processed")
    cabauw_dir: Path       = Path("/home/maxf/projects/REFORM/data/observation/cabauw/Cabauw_tower_10min/")
    cbw_flag:bool = False
    # --- Initialise empty list and dict
    datelist: list[str] = field(init=False)
    obs_dict: dict[str, xr.Dataset] = field(init=False, default_factory=dict)

    # --- Reference list for vertical heights --> If passed, all observations are interpolated to this height!
    z_ref: list | None = None


    # ------------ Innit logic ------------
    def __post_init__(self):
        # Load lidar dictupdate_timing
        self.lidar_coord_dict:dict = get_observation_coords()
        if self.station_names == "all":
            self.station_names = list(self.lidar_coord_dict) 
        
        # normalize timestamp
        self.timestamp = _ensure_dt(self.timestamp)
        if self.extra_days < 0:
            raise ValueError("extra_days must be >= 0")
        # Get start/end of time-period
        start= self.timestamp.date()
        end  = start + timedelta(days=self.extra_days)
        span = (end-start).days + 1  # Count number of day inclusive end
        self.datelist = [(start + timedelta(days=i)).strftime("%Y%m%d") for i in range(span)]

        # Record start, end time as attribute
        self.tbegin, self.tend = start, end


    # ------------ utils ------------
    def add_lonlat_coord(self, ds:xr.Dataset, station:str):
        # --- Get dict with correct lon/lat values for current station 
        coord = get_observation_coords()[station]
        lon,lat = coord["lon"], coord["lat"]
        # --- Assign lon lat as coordinate values
        return ds.assign_coords(
            lon=xr.DataArray(float(lon), attrs={"standard_name": "longitude", "units": "degrees_east"}),
            lat=xr.DataArray(float(lat), attrs={"standard_name": "latitude", "units": "degrees_north"}),
        )
    
    def add_xy_coord(self, ds: xr.Dataset) -> xr.Dataset:
        """Add xf/yf (metres) computed from lon/lat."""
        xf, yf = lonlat_to_xy(lon=ds["lon"], lat=ds["lat"], model_crs="EPSG:32631")
        return ds.assign_coords(xf=xf, yf=yf)

    def interpolate_time(self, ds, ref_time) -> xr.Dataset | xr.DataArray:
        out = ds.interp(time=ref_time)
        #  Make sure to keep zf as an explicit index otheriwse !!BUG!!!
        if "zf" in out.coords and "zf" not in out.indexes:
            out = out.set_xindex("zf")
        return out
    

    def _preprocess(self, ds: xr.Dataset) -> xr.Dataset:
        """ Preprocess function for loading multiple stations with potentially different zf values """
        if self.z_ref is not None:
            # Interpolate each file to z_ref BEFORE concatenation
            ds = ds.interp(zf=self.z_ref)
        else:
            # Just align and sort indices, leaving NaNs where heights are missing
            ds = ds.sortby("zf")
            # remove any duplicate levels if necessary
            if ds.zf.to_index().has_duplicates:
                ds = ds.isel(zf=~ds.zf.to_series().duplicated().values)
        return ds


    # ------------ loaders ------------
    def load_lidar_station(self, station_name: str) -> xr.Dataset | None:
        """ Load observation station and process (add lon/lat, add xf/yf and round time)"""        
        
        # --- 1) Extract files corresponding to date and load dataset
        fname = get_lidar_naming_pattern_dict()[station_name]["fname"]
        
        files, missing_dates = [], []
        for date in self.datelist:
            f = self.netcdf_folder / station_name / f"{fname}_{date}.nc"
            if not f.is_file():
                print(f"WARNING:  File not found for {station_name} at {date}")
                missing_dates.append((station_name, date))
            else:
                files.append(f)
        
        files = [str(p) for p in sorted(files)]

        missing_files = [f for f in files if not Path(f).exists()]
        if missing_files:
            raise FileNotFoundError("The following input files are missing:\n" + "\n".join(missing_files))

        if len(files)==0:
            return None, missing_dates

        try:
            ds = xr.open_mfdataset(
                files,
                combine="nested",
                concat_dim="time",
                join="outer",
                preprocess=self._preprocess,
                coords="minimal",
                data_vars="all",
                parallel=False,
                engine="netcdf4",
                chunks={},
            )
        except Exception as e:
            print(f"\nError while loading station {station_name}")
            print(f"Number of files: {len(files)}")
            raise

        # --- 3) Post-process loaded observations
        ds["time"] = ds["time"].dt.round("s")
        ds = self.add_lonlat_coord(ds, station_name) 
        ds = self.add_xy_coord(ds)
    
        return ds, missing_dates
    
        


    def load_lidar_data(self):
        """
        Load all LiDAR stations. Optionally smooth around self.timestamp.
        """
        for name in self.station_names:
            if name.lower()=="cabauw" or name.lower()=="cbw":
                self.cbw_flag = True
                ds = self.load_cabauw_data()
            else:
                ds, missing_dates = self.load_lidar_station(name)

            # Check if ds is not NONE    
            if ds:
                try:
                    self.obs_dict[name] = ds
                except RuntimeError as e:
                    print(f"\n\nError occured for station {name}")
                    raise e
        
        return self.obs_dict


    def load_cabauw_data(self):
        """
        Load Cabauw tower files for the months covered by self.datelist.
        """
        # collect months as YYYYMM
        months = sorted({d[:6] for d in self.datelist})  # from 'YYYYMMDD' → 'YYYYMM'
        cbw_files: list[str] = []
        for ym in months:
            
            if ym == "202511":
                cbw_file = "cesar_tower_meteo_la1_t10_v1.3"
            else:
                cbw_file = "cesar_tower_meteo_lb1_t10_v1.3"
        
            cbw_files += sorted(self.cabauw_dir.glob(f"{cbw_file}_{ym}*.nc"))
            # if len(cbw_files)==0:
            #     print(f"No files found for {ym} tower_meteo_lb1_t10_v1.3, looking for lc1 v.1.0")
            #     cbw_files += sorted(self.cabauw_dir.glob(f"cesar_tower_meteo_lc1_t10_v1.0_{ym}*.nc"))
            #     if len(cbw_files)==0:
            #         cbw_files += sorted(self.cabauw_dir.glob(f"cesar_tower_meteo_lc1_t10_v1.1_{ym}*.nc"))
            #         print(f"No files found for {ym} tower_meteo_lc1_t10_v1.0, looking for lc1 v.1.1")
            if len(cbw_files)==0:
                raise ValueError(f"NO FILES FOUND FOR DATE: {ym}")


        tower_loader = CabauwDataLoader([str(p) for p in cbw_files], dataset_type="tower")
        ds_cbw = tower_loader.load_and_clean()
        
        # wind components from direction (D) and speed (M)
        dir_radians = np.deg2rad(ds_cbw["D"])
        ucbw,vcbw = util.calc_wind_components(mag=ds_cbw["M"], angle_radians=dir_radians)
        ds_cbw["u"] = ucbw
        ds_cbw["v"] = vcbw

        # add fixed coords and xy
        ds_cbw = self.add_lonlat_coord(ds_cbw, station="CBW")
        ds_cbw = self.add_xy_coord(ds_cbw)
        return ds_cbw


    # ----------------- Call function -----------------
    def __call__(self):
        # --- 1) Load LiDAR dataset
        data_dict = self.load_lidar_data()

        if self.cbw_flag:
            rand_station = list(data_dict)[0]
            t0,t1 = data_dict[rand_station].time.values[0], data_dict[rand_station].time.values[-1]
            data_dict["CBW"] = data_dict["CBW"].sel(time=slice(t0,t1))
        
        return data_dict













# -------------------------------------------------------------------------
# -------------------------------------------------------------------------
# -------------------------------------------------------------------------
## combine tower and doppler-lidar profiles


# if self.doppler_lidar_available and load_cabauw_doli:
#     # --- 2.1 Load DopLidar data
#     ds_doli = self.load_doppler_lidar()
#     # --- 2.2 Combine DoLi with Cabauw dataset
#     ds_cbw_doli = self.combine_tower_doli(data_dict["CBW"], ds_doli)
#     # --- 2.3 Add to dict
#     data_dict["CBW_doli"] = ds_cbw_doli


    # def load_doppler_lidar(self):
    #     """
    #     Load DopplerLidar data
    #     """
    #     yyyy,mm,dd = self.timestamp.strftime("%Y"), self.timestamp.strftime("%m"), self.timestamp.strftime("%d")
    #     dl_dir1 = f"/home/maxf/projects/REFORM/data/cabauw/Cabauw_DopplerLidar/{yyyy}{mm}/{yyyy}{mm}{dd}_cabauw_wls200s-wind_dca88604.nc"
    #     ds_dl = xr.open_dataset(dl_dir1)
    #     ds_dl = ds_dl.rename({"height":"zf", "uwind":"u", "vwind":"v"}).sel(zf=slice(0,3000))
    #     ds_dl["M"] = np.hypot(ds_dl["u"],ds_dl["v"])
    #     return ds_dl

    # def align_tower_to_lidar_time(self, ds_tower: xr.Dataset, ds_lidar: xr.Dataset) -> xr.Dataset:
    #     """Align tower time stamps to lidar (hourly)."""
    #     return ds_tower.reindex(time=ds_lidar.time, method="nearest", tolerance="5min")

    # def build_target_zf(self, tower_zf: xr.DataArray, lidar_zf: xr.DataArray) -> xr.DataArray:
    #     """
    #     Target zf grid:
    #     - below overlap: tower levels
    #     - within overlap: lidar levels (to match exactly for averaging)
    #     - above tower max: all lidar levels
    #     """
    #     tmin, tmax = float(tower_zf.min()), float(tower_zf.max())
    #     lmin, lmax = float(lidar_zf.min()), float(lidar_zf.max())

    #     # Overlap band
    #     overlap_min = max(tmin, lmin)
    #     overlap_max = min(tmax, lmax)

    #     # Parts
    #     below_overlap  = tower_zf.where(tower_zf < overlap_min, drop=True)
    #     within_overlap = lidar_zf.where((lidar_zf >= overlap_min) & (lidar_zf <= overlap_max), drop=True)
    #     above_tower    = lidar_zf.where(lidar_zf > tmax, drop=True) 

    #     parts = [x for x in [below_overlap, within_overlap, above_tower] if x.size > 0]
    #     if not parts:
    #         # Fallback: just take the union of all levels
    #         target_vals = np.unique(np.concatenate([tower_zf.values, lidar_zf.values]))
    #     else:
    #         target_vals = np.unique(np.concatenate([p.values for p in parts]))

    #     return xr.DataArray(np.sort(target_vals).astype(float), dims="zf", name="zf")

    # def combine_overlap_mean(self, ds_tower_interp: xr.Dataset, ds_lidar_interp: xr.Dataset) -> xr.Dataset:
    #     """Average across sources where both have data; carry single source elsewhere."""
    #     a, b = xr.align(ds_tower_interp, ds_lidar_interp, join="outer")
    #     stacked = xr.concat([a, b], dim="source")
    #     out = stacked.mean(dim="source", skipna=True)
        
    #     # n_sources = stacked.to_array().notnull().sum("source").max("variable")
    #     # out["n_sources"] = n_sources
        
    #     out = out.assign_attrs(
    #         source="tower u lidar; overlap averaged on common zf grid",
    #         notes="zf grid uses lidar levels within tower range; n_sources ∈ {1,2}.",
    #     )
    #     return out
    
    # def combine_tower_doli(self, ds_tower, ds_lidar):
    #     # 1) Time-align tower to lidar
    #     ds_tower_aligned = self.align_tower_to_lidar_time(ds_tower, ds_lidar)

    #     # 2) Build a height grid that uses lidar heights in the overlap (e.g., 149, 199, …)
    #     target_zf = self.build_target_zf(ds_tower_aligned["zf"], ds_lidar["zf"])

    #     # 3) Interpolate both datasets to that common zf grid (safe: NaN outside each dataset’s native range)
    #     ds_tower_z = ds_tower_aligned.interp(zf=target_zf)
    #     ds_lidar_z = ds_lidar.interp(zf=target_zf)

    #     # 4) Combine and average where both exist
    #     ds_combined = self.combine_overlap_mean(ds_tower_z, ds_lidar_z)
    #     return ds_combined
