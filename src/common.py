"""Shared helpers: data loading, splits, training-window construction."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dps import NF, P

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

EPS = {"temp": [0.05, 0.1, 0.2, 0.3, 0.5], "hum": [0.25, 0.5, 1.0, 2.0]}
UNITS = {"temp": "°C", "hum": "%RH"}


def load(var):
    split = json.loads((PROC / "split.json").read_text())
    df = pd.read_csv(PROC / f"{var}.csv.gz", index_col=0, parse_dates=True)
    return df, split


def time_feats(index):
    m = index.hour * 60 + index.minute
    ang = 2 * np.pi * np.asarray(m, dtype=float) / 1440.0
    return np.sin(ang), np.cos(ang)


def period(df, split, name):
    a = {"train": split["start"], "val": split["train_end"], "test": split["val_end"]}[name]
    b = {"train": split["train_end"], "val": split["val_end"], "test": split["end"]}[name]
    return df[(df.index >= pd.Timestamp(a)) & (df.index < pd.Timestamp(b))]


def windows(df, noise=0.0, rng=None):
    """Supervised samples from fully observed windows of length P+1.
    Features mirror dps._features.
    If noise>0 the history is perturbed with U(-noise, noise) (noise-aware
    training: the sink-side history differs from the truth by at most eps)."""
    s, c = time_feats(df.index)
    X_all, y_all = [], []
    for col in df.columns:
        x = df[col].to_numpy()
        n = len(x)
        idx = np.arange(P, n)
        # window x[t-P .. t] all valid
        valid = ~np.isnan(x)
        cs = np.concatenate([[0], np.cumsum(valid)])
        ok = (cs[idx + 1] - cs[idx - P]) == P + 1
        idx = idx[ok]
        hist = np.stack([x[idx - 1 - k] for k in range(P)], axis=1)  # hist[:,0] most recent
        if noise > 0:
            hist = hist + rng.uniform(-noise, noise, size=hist.shape)
        # open-loop setting: every past reading is known, i.e. just transmitted
        age = np.zeros(len(idx))
        slope = hist[:, 0] - hist[:, 1]
        dtx = np.zeros(len(idx))
        feats = np.concatenate([hist[:, 1:] - hist[:, :1], s[idx, None], c[idx, None],
                                np.log1p(age)[:, None], slope[:, None], dtx[:, None]], axis=1)
        assert feats.shape[1] == NF
        X_all.append(feats)
        y_all.append(x[idx] - hist[:, 0])
    return np.concatenate(X_all), np.concatenate(y_all)
