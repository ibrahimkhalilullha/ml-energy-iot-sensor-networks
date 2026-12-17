"""Merge the partial runs of train_eval.py (per variable, or per variable and error bound)
into results/*.csv."""
import glob

import pandas as pd

from common import RES

for name in ["per_mote", "tuning", "model_cost", "onestep", "cl_iterations"]:
    files = sorted(f for f in glob.glob(str(RES / f"{name}_*.csv")) if "_quick" not in f)
    parts = []
    for f in files:
        try:
            parts.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:
            pass
    df = pd.concat(parts, ignore_index=True)
    if name == "tuning":
        df = df.drop_duplicates()
    df.to_csv(RES / f"{name}.csv", index=False)
    print(name, len(df))
