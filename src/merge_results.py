"""Merge the per-variable runs of train_eval.py (temp, hum) into results/*.csv."""
import pandas as pd

from common import RES

for name in ["per_mote", "tuning", "model_cost", "onestep", "cl_iterations"]:
    parts = [pd.read_csv(RES / f"{name}_{v}.csv") for v in ["temp", "hum"] if (RES / f"{name}_{v}.csv").exists()]
    pd.concat(parts, ignore_index=True).to_csv(RES / f"{name}.csv", index=False)
    print(name, sum(len(p) for p in parts))
