# obs_operator.py
import xarray as xr
import pyproj


class ObservationOperator:
    """
    Broadcast-capable LiDAR operator:
        (member, zf, yf, xf)  -->  (member, station,  zf)
    """
    def __init__(self,
                 lidar_dict,
                 zf_range,
                 pred_vars = ["u","v"],
                 proj2m    = pyproj.Proj('EPSG:32631')   # model CRS 32631 ---> Read from graspOutSimdata.000.nc for a simulation with same map extend
                 ):    # {"plat": ds, …}
        
        # Define certain values
        self.proj2m = proj2m
        self.lidar_dict = lidar_dict
        self.zf_range = zf_range
        self.pred_vars = pred_vars

        # ── station names 
        self.stn_names = list(lidar_dict)


    # -----------------------------------------------------------------
    def _interp_xy(self, ds: xr.Dataset, xcoord, ycoord) -> xr.Dataset:
        """ Interpolate ensemble to obs-locations """
        return ds.interp(xf=xcoord, yf=ycoord, method='linear')

    # -----------------------------------------------------------------
    def _interp_z(self, ds: xr.Dataset) -> xr.Dataset:
        """ Interpolate ensemble to prescribed vertical levels (zf_range) """
        return ds.interp(zf=self.zf_range, method='linear')

    # -----------------------------------------------------------------
    def __call__(self, ds_zf) -> xr.Dataset:
        # --- 1) Select predicted variables
        ds_zf = ds_zf[self.pred_vars]
        # --- 2) Loop over each station and find corresponding column by interpolation
        predobs_dict = dict()
        for name in self.stn_names:
            print(name)
            # Convert Lon/Lat value as x,y coords (NOTE it's easier than converting model output to lon/lat grid)
            lon,lat = float(self.lidar_dict[name]['lon']), float(self.lidar_dict[name]['lat'])
            xcoord, ycoord = self.proj2m(lon, lat)
            # Find model column corresponding to observation location
            ds = self._interp_xy(ds=ds_zf, xcoord=xcoord, ycoord=ycoord)
            # Interpolate vertical range and append to dict
            if self.zf_range is not None:
                ds = self._interp_z(ds)
            predobs_dict[name] = ds

        # --- 3) Concatenate dict to dataset with dims (station, member, zf)
        # ds_hz = xr.concat([predobs_dict[k][self.pred_vars] for k in self.stn_names], dim='station')
        ds_hz = xr.concat(
            [predobs_dict[k][self.pred_vars] for k in self.stn_names],
            dim=xr.DataArray(self.stn_names, dims="station", name="station")
        )
        return ds_hz
    
    


