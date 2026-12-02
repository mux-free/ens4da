#%%
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import xarray as xr
import pandas as pd

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Iterable
from pyproj import Proj


import sys
sys.path.append('/home/maxf/projects/REFORM/src/data')
from load_clean_data import CabauwDataLoader

#%%

# --- helper
def _ensure_dt(ts) -> datetime:
    if isinstance(ts, datetime):
        return ts
    # If a list/iterable is passed, take the first (you can change to raise instead)
    raise ValueError(f"Timestamp should be datetime instance, BUT was of type: {type(ts)}")


@dataclass
class ObsLoader:
    # --- required
    timestamp: datetime | Iterable[datetime]
    extra_days: int = 0                           
    # exact_date: bool

    # --- data sources
    lidar_names: tuple[str, ...] = ("BSA", "BSB", "HKN", "HKWA", "HKZA", "HKZB")
    lidar_folder: Path = Path("/home/maxf/projects/REFORM/data/observation/NorthSea/LiDAR_raw1s/nc_1s/nc_files_2025/")
    lidar_fname: str = "ZephIR_windlidar"
    cabauw_dir: Path = Path("/home/maxf/projects/REFORM/data/observation/cabauw/Cabauw_tower_10min/")

    # --- projection
    _proj_native: Proj = field(default_factory=lambda: Proj("EPSG:32631"))

    # --- computed/filled at init
    datelist: list[str] = field(init=False)
    lidar_dict: dict[str, xr.Dataset] = field(init=False, default_factory=dict)
    ds_cbw: xr.Dataset = field(init=False, default_factory=xr.Dataset)

    def __post_init__(self):
        # normalize timestamp
        self.timestamp = _ensure_dt(self.timestamp)

        if self.extra_days < 0:
            raise ValueError("extra_days must be >= 0")
        start = self.timestamp.date()
        end = start + timedelta(days=self.extra_days)
        span = (end - start).days + 1  # inclusive
        self.datelist = [(start + timedelta(days=i)).strftime("%Y%m%d") for i in range(span)]


    # ----------------- utils -----------------
    def _lonlat_to_xy(self, lon: np.ndarray, lat: np.ndarray):
        """Lon/lat -> metres (EPSG:32631)."""
        return self._proj_native(lon, lat)

    def add_xy_coord(self, ds: xr.Dataset) -> xr.Dataset:
        """Add xf/yf (metres) computed from lon/lat."""
        lon, lat = ds["lon"], ds["lat"]
        xf, yf = self._lonlat_to_xy(lon, lat)
        return ds.assign_coords(xf=xf, yf=yf)

    def interpolate_time(self, ds, ref_time) -> xr.Dataset | xr.DataArray:
        out = ds.interp(time=ref_time)
        #  Make sure to keep zf as an explicit index otheriwse !!BUG!!!
        if "zf" in out.coords and "zf" not in out.indexes:
            out = out.set_xindex("zf")
        return out
    
    # ----------------- loaders -----------------
    def load_lidar_station(self, park_name: str) -> xr.Dataset:
        """ Load given LiDAT station and return ds"""
        # Extract files corresponding to date and load dataset
        files = [self.lidar_folder / f"{self.lidar_fname}_{park_name}_{date}_v1.nc" for date in self.datelist]
        ds = xr.open_mfdataset([str(p) for p in sorted(files)])
        # fix lat/lon if they’re time-varying arrays
        if ds["lat"].size > 1:
            ds = ds.assign_coords(lat=ds["lat"].mean())
        if ds["lon"].size > 1:
            ds = ds.assign_coords(lon=ds["lon"].mean())
        return ds


    def load_lidar_data(self):
        """
        Load all LiDAR stations. Optionally smooth around self.timestamp.
        """
        ref_time = None
        for i, name in enumerate(self.lidar_names):
            # Load dataset for current lidar station and date-list
            ds = self.load_lidar_station(name)
            # Align/round to 10 s
            if i == 0:
                ref_time = ds.time.dt.round("5s").values
            ds = self.interpolate_time(ds, ref_time)
            # Add x/y coordiante based on lon/lat values
            ds = self.add_xy_coord(ds)
            self.lidar_dict[name] = ds
        # Return dict
        return self.lidar_dict


    def load_cabauw_data(self):
        """
        Load Cabauw tower files for the months covered by self.datelist.
        """
        # collect months as YYYYMM
        months = sorted({d[:6] for d in self.datelist})  # from 'YYYYMMDD' → 'YYYYMM'
        cbw_files: list[str] = []
        for ym in months:
            cbw_files += sorted(self.cabauw_dir.glob(f"cesar_tower_meteo_lc1_t10_v1.0_{ym}*.nc"))
            if len(cbw_files)==0:
                print(f"No files found for {ym} tower_meteo_lc1_t10_v1.0, looking for v.1.1")
                cbw_files += sorted(self.cabauw_dir.glob(f"cesar_tower_meteo_lc1_t10_v1.1_{ym}*.nc"))
                if len(cbw_files)==0:
                    print(f"No files found for {ym} tower_meteo_lc1_t10_v1.1, looking for v.1.3")
                    cbw_files += sorted(self.cabauw_dir.glob(f"cesar_tower_meteo_lb1_t10_v1.3_{ym}*.nc"))
                    if len(cbw_files)==0:
                        raise ValueError(f"NO FILES FOUND FOR DATE: {ym}")



        tower_loader = CabauwDataLoader([str(p) for p in cbw_files], dataset_type="tower")
        ds_cbw = tower_loader.load_and_clean()
        if "level" in ds_cbw:
            ds_cbw = ds_cbw.rename({"level":"zf"})

        # wind components from direction (D) and speed (M)
        spd = ds_cbw["M"]
        ds_cbw["u"] = -spd * np.sin(np.deg2rad(ds_cbw["D"]))
        ds_cbw["v"] = -spd * np.cos(np.deg2rad(ds_cbw["D"]))

        # add fixed coords and xy
        lon_cbw, lat_cbw = 4.926, 51.97
        ds_cbw = ds_cbw.assign_coords(
            lon=xr.DataArray(float(lon_cbw), attrs={"standard_name": "longitude", "units": "degrees_east"}),
            lat=xr.DataArray(float(lat_cbw), attrs={"standard_name": "latitude", "units": "degrees_north"}),
        )
        ds_cbw = self.add_xy_coord(ds_cbw)
        self.ds_cbw = ds_cbw
        return self.ds_cbw


    

    def __call__(self, load_cabauw_tower:bool, load_cabauw_doli:bool=False):
        # --- 1) Load LiDAR dataset
        data_dict = self.load_lidar_data()
        # --- 2) If desired, load Cabauw tower data
        if load_cabauw_tower:
            data_dict["CBW"] = self.load_cabauw_data()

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
