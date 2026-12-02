#%%
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta, date
import random


"""
DATE PICKER FOR EXPERIMENT LIST:
================================

Method:
--------
- Select each month. 
- From each month pick randomlly 8 days and hours
- Ensure that times are not overlapping!! (each experiment +/- 6h)

!! Respect NO-PICk periods !! (due to bad data availability)
    - 2025-01-14 t0 2025-01-24
    - 2025-02-11 to 2025-02-16
    - 2025-03-04
    - 2025-03-24
    - 2025-04-09 to 2025-04-12
    - 2025-04-21 to 2025-04-26
    - 2025-05-16 to 2025-05-22
    - 2025-05-29 to 2025-06-06
    - 2025-06-11 to 2025-06-16
    - 2025-07-02 to 2025-07-03
    - 2025-07-11 to 2025-07-15

"""


#%%

START, END = datetime(2025, 1, 1), datetime(2025, 9, 1)  # END is exclusive (so includes Aug 31)
GAP = timedelta(hours=6)


exp_dir = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments")

FORBIDDEN = [
    (date(2025,1,14), date(2025,1,24)),
    (date(2025,2,11), date(2025,2,16)),
    (date(2025,3,4),  date(2025,3,4)),
    (date(2025,3,24), date(2025,3,24)),
    (date(2025,4,9),  date(2025,4,12)),
    (date(2025,4,21), date(2025,4,26)),
    (date(2025,5,16), date(2025,5,22)),
    (date(2025,5,29), date(2025,6,6)),
    (date(2025,6,11), date(2025,6,16)),
    (date(2025,7,2),  date(2025,7,3)),
    (date(2025,7,11), date(2025,7,15)),
]

def allowed_day(d):
    return all(not (a <= d <= b) for a, b in FORBIDDEN)

# Candidate datetimes at exact hours
hours = int((END - START).total_seconds() // 3600)
cands = [START + timedelta(hours=h) for h in range(hours) if allowed_day((START + timedelta(hours=h)).date())]

def sample_datetimes(n=70):
    pool = cands[:]
    picks = []
    while len(picks) < n:
        if not pool:
            raise RuntimeError("Not enough available slots to satisfy the 6-hour rule.")
        dt = random.choice(pool)
        picks.append(dt)
        lo, hi = dt - GAP, dt + GAP
        pool = [c for c in pool if c <= lo or c >= hi]  # keep only >= 6h away
    return sorted(picks)


date_list = []
for dt in sample_datetimes(58):
    date_list.append(dt.strftime("%Y/%m/%d/%H"))

## **************************************************
## APPEND ALREADY RUN EXPERIMENTS
date_list.append("2025/08/01/00")
date_list.append("2025/08/05/14")

#%%
date_list = sorted(date_list)
for d in date_list:
    print(d)


#%%

with open(exp_dir / "date_list.txt", "w") as f:
    f.write("\n".join(date_list))


#%%
file_path = Path("/home/maxf/projects/REFORM/grasp/data_assimilation/ensemble4da/experiments/date_list.txt")
with open(file_path, encoding="utf-8") as f:
    dates = f.read().splitlines()
dates