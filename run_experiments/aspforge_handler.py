from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import copy
import yaml

YamlDict = Dict[str, Any]




# ---------- Generic YAML handle ----------
@dataclass
class YamlHandler:
    path: Optional[Path] = None
    data: YamlDict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "YamlHandler":
        path = Path(path)
        with path.open("r") as f:
            data = yaml.safe_load(f)
        return cls(path=path, data=data)

    def save(self, path: Optional[Path] = None) -> None:
        out = Path(path) if path is not None else self.path
        if out is None:
            raise ValueError("No output path specified for saving YAML.")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            yaml.safe_dump(self.data, f, sort_keys=False, default_flow_style=False)



# ---------- ASPFORGE document with hard-coded structure ----------
@dataclass
class AspforgeManager(YamlHandler):
    """
    Object holds ASPFORGE.yml 
    Strucutre of file is FIX! thus layout is hard-coded!!
    """

    # Short-cuts
    @property
    def _sim000(self) -> YamlDict:
        return self.data["simulations"]["000"]
    
    @property
    def _extnd_tmpl(self) -> YamlDict:
        return self._sim000["extend_grasp_template"]

    # --- Timing ---
    def set_timing(self, start_wrt_init:str, end_wrt_init:str, inits:List[str]) -> None:
        # Timing Update        
        timing = self.data["timing"]
        timing["start_wrt_init"] = start_wrt_init
        timing["end_wrt_init"] = end_wrt_init
        timing["inits"] = inits

    def update_timing(self, t_start: datetime, t_tot_seconds: int) -> None:
        # String representation of datetime
        time_string = t_start.strftime("%Y/%m/%d/%H")
        self.set_timing(start_wrt_init="0S", end_wrt_init=f"{t_tot_seconds}S", inits=[time_string])

    # --- Domain ---
    def update_domain(self, N:int, L:float, d:float, c:float) -> None:
        domain = self._sim000["domain"]
        domain["N"] = N
        domain["L"] = L
        domain["d"] = d
        domain["c"] = c

    # --- Microphysics ---
    def set_microphysics_enabled(self, enabled: bool) -> None:
        imicro = 1 if enabled else 0
        self._extnd_tmpl["MICROPHYSICS"]["imicro"] = imicro

    # --- STATSIMDATA ---
    def update_statsimdata(self, var: List[str], dtav: int, dtwrite: int) -> None:
        """
        var can be a list or single var, depending on specification
        """
        statsimdata = self._extnd_tmpl["STATSIMDATA"]
        statsimdata["var"]     = var
        statsimdata["dtav"]    = dtav
        statsimdata["dtwrite"] = dtwrite

    # ---- Restart flags ----
    def set_restart_logic(self, read_active: int, write_active: int, dtwrite: int) -> None:
        # Get read / write section
        read_restart  = self._extnd_tmpl["READRESTART"]
        write_restart = self._extnd_tmpl["WRITERESTART"]
        # Set read / write Logic
        read_restart["lactive"]  = read_active
        write_restart["lactive"] = write_active
        write_restart["dtwrite"] = dtwrite



@dataclass
class AspforgeHandler:
    
    # Required Input
    out_dir: Path
    aspforge_dir: Path
    # Default Input
    aspforge_base:YamlHandler  = field(init=False)

    def __post_init__(self) -> None:
        self.out_dir     = Path(self.out_dir)
        self.aspforge_dir = Path(self.aspforge_dir)
        self.aspforge_base = AspforgeManager.load(self.aspforge_dir)


    # --- 1) Basics: domain + microphysics ----
    def update_domain(self, domain_dict) -> None:
        self.aspforge_base.update_domain(
            N=domain_dict["N"],
            L=domain_dict["L"],
            d=domain_dict["d"],
            c=domain_dict["c"],
        )

    def microphysics_switch(self, mp_switch=True):
        self.aspforge_base.set_microphysics_enabled(mp_switch)


   
    # --- 2) Update Aspforge file (Everything: DataAssim / Breeding / Runs & SpinUp) ----
    def update_aspforge(
            self, 
            t_start: datetime, 
            total_time_s: int,
            statsimdata_dict: dict,
            read_restart_active,
            dtwrite_restart: int,
            yml_filename_appendix:str,
            ) -> Path:
        
        # --- Copy of (basic-updated) aspforge template
        aspforge = AspforgeManager(data=copy.deepcopy(self.aspforge_base.data))

        # --- Timing
        aspforge.update_timing(t_start=t_start, t_tot_seconds=total_time_s)

        # --- Specify Stat-Simdata 
        aspforge.update_statsimdata(var=statsimdata_dict["var"],
                                    dtav=statsimdata_dict["dtav"],
                                    dtwrite=statsimdata_dict["dtwrite"])

        # --- Restart handling
        aspforge.set_restart_logic(
            read_active=read_restart_active,
            write_active=1,
            dtwrite=dtwrite_restart,
        )

        # --- Save updated aspforge<ID>.yml
        out_path = self.out_dir / f"aspforge_{yml_filename_appendix}.yml"
        aspforge.save(out_path)
        return out_path



