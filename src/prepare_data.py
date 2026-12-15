"""
Step 1 - Data preparation for the Intel Berkeley Research Lab (IBRL) trace.

Input : data/raw/data.txt  (original 2,313,682-line file, Bodik et al., 2004)
Output: data/processed/{temp,hum}.csv.gz  (1-min grid, rows = time, cols = mote id)
        data/processed/split.json           (train/val/test boundaries and kept motes)

Every cleaning rule below is reported in the paper (Section IV-A).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "data.txt"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

START, END = pd.Timestamp("2004-02-28 01:00"), pd.Timestamp("2004-03-21 00:00")
TRAIN_END = pd.Timestamp("2004-03-06 00:00")   # 7 days train  (Feb 28 - Mar 5)
VAL_END = pd.Timestamp("2004-03-09 00:00")     # 3 days validation (Mar 6 - Mar 8)
#                                                12 days test (Mar 9 - Mar 20)
GRID = "1min"          # resampling period
MAX_GAP_MIN = 10       # gaps <= 10 min are linearly interpolated
MIN_TEST_COVERAGE = 0.6
RANGES = {"temp": (5.0, 50.0), "hum": (0.0, 100.0)}


def hampel(s: pd.Series, window: int = 11, k: float = 5.0) -> pd.Series:
    """Remove isolated spikes: |x - rolling median| > k * 1.4826 * rolling MAD."""
    med = s.rolling(window, center=True, min_periods=3).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=3).median()
    bad = (s - med).abs() > k * 1.4826 * mad.clip(lower=1e-3)
    return s.mask(bad)


def main():
    cols = ["date", "time", "epoch", "mote", "temp", "hum", "light", "volt"]
    d = pd.read_csv(RAW, sep=r"\s+", names=cols, header=None, engine="c")
    stats = {"raw_rows": int(len(d))}
    d = d.dropna(subset=["mote", "temp", "hum"])
    d = d[(d.mote >= 1) & (d.mote <= 54)]
    d["mote"] = d["mote"].astype(int)
    d["ts"] = pd.to_datetime(d["date"] + " " + d["time"], format="mixed", errors="coerce")
    d = d[(d.ts >= START) & (d.ts < END)]
    stats["rows_in_window"] = int(len(d))

    grid = pd.date_range(START, END, freq=GRID, inclusive="left")
    out = {}
    for var, (lo, hi) in RANGES.items():
        v = d[(d[var] > lo) & (d[var] < hi)]
        stats[f"{var}_rows_in_range"] = int(len(v))
        frames = {}
        for m, g in v.groupby("mote"):
            s = g.set_index("ts")[var].sort_index()
            s = s.resample(GRID).mean().reindex(grid)
            s = hampel(s)
            s = s.interpolate(limit=MAX_GAP_MIN, limit_area="inside")
            frames[m] = s
        out[var] = pd.DataFrame(frames).sort_index(axis=1)

    # keep motes with enough coverage for BOTH variables in train and test
    keep = []
    for m in range(1, 55):
        ok = True
        for var in RANGES:
            if m not in out[var]:
                ok = False
                break
            s = out[var][m]
            for a, b in [(START, TRAIN_END), (VAL_END, END)]:
                if s[(s.index >= a) & (s.index < b)].notna().mean() < MIN_TEST_COVERAGE:
                    ok = False
        if ok:
            keep.append(m)
    for var in RANGES:
        df = out[var][keep]
        df.columns = [str(c) for c in df.columns]
        df.to_csv(OUT / f"{var}.csv.gz")
        stats[f"{var}_valid_fraction"] = float(df.notna().values.mean())

    split = {
        "start": str(START), "train_end": str(TRAIN_END), "val_end": str(VAL_END),
        "end": str(END), "grid": GRID, "max_gap_min": MAX_GAP_MIN,
        "motes": keep, "n_motes": len(keep), "stats": stats,
    }
    (OUT / "split.json").write_text(json.dumps(split, indent=2))
    print(json.dumps(split, indent=2))


if __name__ == "__main__":
    main()
