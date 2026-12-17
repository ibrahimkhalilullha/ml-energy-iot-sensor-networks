"""
Step 2 - Train predictors, tune all hyper-parameters on the validation period,
and run the dual-prediction simulation on the test period for every error bound.

Methods
  Last-Value   send-on-delta (zero predictor)                     baseline
  NLMS         normalised LMS adaptive filter                     baseline
  DBP          derivative-based prediction (Raza et al. 2015)     baseline
  Ridge-OL     ridge AR model, open-loop trained (lags)           ML baseline
  MLP-OL       1-hidden-layer MLP, open-loop trained (lags)       ML baseline
  Ridge-CL     ridge, closed-loop trained, all features           proposed (linear)
  MLP-CL       MLP,   closed-loop trained, all features           proposed
  *-CL-lag     closed-loop trained, lag features only             ablation
  MLP-CL-int8  MLP-CL with int8 weights                           deployment check

Outputs (results/): tuning.csv, per_mote.csv, model_cost.csv, onestep.csv,
                    cl_iterations.csv
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from common import EPS, RES, load, period, time_feats, windows
from dps import LAG_COLS, NF, simulate_dbp, simulate_model, simulate_nlms

SEEDS = [0, 1, 2]
N_TRAIN = 150_000          # sub-sample of training rows per model fit
CL_ITERS = 4               # closed-loop data-aggregation rounds
HIDDEN_GRID = [8, 16, 32]
CLIP_GRID = [None, 3.0]    # target clipping at +-k*eps (validation-tuned)
NLMS_GRID = list(itertools.product([4, 8], [0.01, 0.05, 0.1, 0.3, 0.6]))
DBP_GRID = sorted({(m, l) for m in [6, 10, 20, 30] for l in [1, max(1, m // 4)]})
ALL_COLS = list(range(NF))
EMPTY_F, EMPTY_Y = np.zeros((1, NF)), np.zeros(1)


# --------------------------------------------------------------------------- models
class Packed:
    """Model parameters in the flat form expected by dps.simulate_model."""

    def __init__(self, kind, mu, sd, W1, b1, W2, b2, n_params, macs):
        self.kind, self.mu, self.sd = kind, mu, sd
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2
        self.n_params, self.macs = n_params, macs


def last_value():
    return Packed(0, np.zeros(NF), np.ones(NF), np.zeros((NF, 1)), np.zeros(1), np.ones(1),
                  np.zeros(1), 0, 0)


def _prep(X, y, cols, clip):
    if clip is not None:
        y = np.clip(y, -clip, clip)
    mu, sd = np.zeros(NF), np.ones(NF)
    mu[cols], sd[cols] = X[:, cols].mean(0), X[:, cols].std(0) + 1e-9
    return (X[:, cols] - mu[cols]) / sd[cols], y, mu, sd, y.mean(), y.std() + 1e-9


def fit_ridge(X, y, cols=ALL_COLS, clip=None, seed=0):
    Z, y, mu, sd, ym, ys = _prep(X, y, cols, clip)
    r = Ridge(alpha=1.0).fit(Z, (y - ym) / ys)
    W = np.zeros((NF, 1))
    W[cols, 0] = r.coef_ * ys
    return Packed(0, mu, sd, W, np.array([r.intercept_ * ys + ym]), np.ones(1), np.zeros(1),
                  len(cols) + 1, len(cols))


def fit_mlp(X, y, cols=ALL_COLS, clip=None, seed=0, hidden=16):
    Z, y, mu, sd, ym, ys = _prep(X, y, cols, clip)
    m = MLPRegressor(hidden_layer_sizes=(hidden,), activation="relu", solver="adam",
                     learning_rate_init=1e-3, batch_size=512, max_iter=200,
                     early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                     random_state=seed).fit(Z, (y - ym) / ys)
    W1 = np.zeros((NF, hidden))
    W1[cols] = m.coefs_[0]
    n = len(cols) * hidden + 2 * hidden + 1
    return Packed(1, mu, sd, W1, m.intercepts_[0].copy(), m.coefs_[1][:, 0] * ys,
                  np.array([m.intercepts_[1][0] * ys + ym]), n, len(cols) * hidden + hidden)


def quantize_int8(pk):
    """Symmetric per-tensor int8 quantisation of the weight matrices (biases kept
    in 32 bit, as is usual for micro-controller inference)."""
    def q(a):
        s = np.abs(a).max() / 127.0 if np.abs(a).max() > 0 else 1.0
        return np.ascontiguousarray(np.round(a / s).clip(-127, 127) * s)
    return Packed(pk.kind, pk.mu, pk.sd, q(pk.W1), pk.b1, q(pk.W2), pk.b2, pk.n_params, pk.macs)


def sample(X, y, n, seed):
    if len(y) <= n:
        return X, y
    i = np.random.default_rng(seed).choice(len(y), n, replace=False)
    return X[i], y[i]


# --------------------------------------------------------------------------- simulation
def run_series(df, fn):
    s, c = time_feats(df.index)
    return [(col, fn(np.ascontiguousarray(df[col].to_numpy(dtype=float)), s, c))
            for col in df.columns]


def sim_model(df, eps, pk):
    return run_series(df, lambda x, s, c: simulate_model(
        x, s, c, eps, pk.kind, pk.mu, pk.sd, pk.W1, pk.b1, pk.W2, pk.b2, EMPTY_F, EMPTY_Y, False)[0])


def collect(df, eps, pk):
    """Closed-loop data: features actually seen by the predictor under the DPS."""
    s, c = time_feats(df.index)
    Fs, Ys = [], []
    for col in df.columns:
        x = np.ascontiguousarray(df[col].to_numpy(dtype=float))
        F, Y = np.zeros((len(x), NF)), np.zeros(len(x))
        _, r = simulate_model(x, s, c, eps, pk.kind, pk.mu, pk.sd, pk.W1, pk.b1, pk.W2, pk.b2,
                              F, Y, True)
        Fs.append(F[:r]), Ys.append(Y[:r])
    return np.concatenate(Fs), np.concatenate(Ys)


def tr(rows):
    o = np.array([r[1] for r in rows])
    return o[:, 1].sum() / o[:, 0].sum()


def train_closed_loop(train_df, eps, fit, seed, log=None, tag="", val_df=None):
    """Iterative data aggregation: start from Last-Value, simulate the DPS on the
    training period, add the visited (feature, target) pairs to the training
    set, refit, repeat.  This removes the train/deploy mismatch (exposure bias)
    of open-loop training, because at deployment the predictor only sees
    reconstructed - not true - values."""
    pk = last_value()
    FX, FY = [], []
    for it in range(CL_ITERS):
        F, Y = collect(train_df, eps, pk)
        FX.append(F), FY.append(Y)
        pk = fit(*sample(np.concatenate(FX), np.concatenate(FY), N_TRAIN, 1000 * seed + it))
        if log is not None:
            log.append(dict(tag=tag, eps=eps, seed=seed, iteration=it + 1,
                            rows=int(sum(len(y) for y in FY)),
                            train_tr=tr(sim_model(train_df, eps, pk)),
                            val_tr=tr(sim_model(val_df, eps, pk)) if val_df is not None else np.nan))
    return pk


def tune(va_df, fn, grid):
    """Return (best validation TR, config) over a grid; fn(config) -> rows."""
    return min(((tr(fn(cfg)), cfg) for cfg in grid), key=lambda t: t[0])


# --------------------------------------------------------------------------- main
def main(quick=False, only=None, one_eps=None, tune_cache=None):
    t0 = time.time()
    per_mote, tuning, cost, onestep, cl_log = [], [], [], [], []
    variables = ["temp"] if quick else ([only] if only else ["temp", "hum"])
    seeds = [0] if quick else SEEDS
    for var in variables:
        df, split = load(var)
        tr_df, va_df, te_df = (period(df, split, n) for n in ["train", "val", "test"])
        print(f"[{var}] motes={df.shape[1]}  rows train/val/test = "
              f"{len(tr_df)}/{len(va_df)}/{len(te_df)}", flush=True)
        Xol, yol = windows(tr_df)
        eps_grid = EPS[var][2:3] if quick else ([one_eps] if one_eps is not None else EPS[var])
        eps_mid = EPS[var][2]

        cache = None
        if tune_cache:
            import json as _json, os as _os
            cpath = f"{tune_cache}/tune_{var}.json"
            if _os.path.exists(cpath):
                cache = _json.load(open(cpath))
        if cache is None:
            # ---- validation tuning of MLP width / target clipping (closed loop, mid eps, seed 0)
            grid = list(itertools.product(HIDDEN_GRID, CLIP_GRID))
            if quick:
                grid = [(16, None), (16, 3.0)]
            best = None
            for h, k in grid:
                clip = None if k is None else k * eps_mid
                pk = train_closed_loop(tr_df, eps_mid, lambda X, y: fit_mlp(X, y, clip=clip, hidden=h), 0)
                v = tr(sim_model(va_df, eps_mid, pk))
                tuning.append(dict(var=var, method="MLP-CL", config=f"H={h},clip={k}", eps=eps_mid, val_tr=v))
                print(f"  tune MLP-CL H={h} clip={k}: val TR={v:.4f}  ({time.time() - t0:.0f}s)", flush=True)
                if best is None or v < best[0]:
                    best = (v, h, k)
            _, H, K = best
            best = None
            for k in CLIP_GRID:
                clip = None if k is None else k * eps_mid
                pk = train_closed_loop(tr_df, eps_mid, lambda X, y: fit_ridge(X, y, clip=clip), 0)
                v = tr(sim_model(va_df, eps_mid, pk))
                tuning.append(dict(var=var, method="Ridge-CL", config=f"clip={k}", eps=eps_mid, val_tr=v))
                if best is None or v < best[0]:
                    best = (v, k)
            _, KR = best
            if tune_cache:
                _json.dump(dict(H=H, K=K, KR=KR, rows=[r for r in tuning if r['var'] == var]), open(cpath, 'w'))
        else:
            H, K, KR = cache['H'], cache['K'], cache['KR']
            tuning += cache['rows']
        print(f"[{var}] chosen: MLP hidden={H}, MLP clip={K}, ridge clip={KR}", flush=True)

        # ---- one-step forecasting accuracy (open loop) of OL models, for reference
        if one_eps is None or one_eps == EPS[var][0]:
            Xte, yte = windows(te_df)
            for name, pk in [("Last-Value", last_value()),
                             ("Ridge-OL", fit_ridge(*sample(Xol, yol, N_TRAIN, 0), cols=LAG_COLS)),
                             ("MLP-OL", fit_mlp(*sample(Xol, yol, N_TRAIN, 0), cols=LAG_COLS, hidden=H))]:
                z = (Xte - pk.mu) / pk.sd
                h1 = z @ pk.W1 + pk.b1
                d = h1[:, 0] if pk.kind == 0 else np.maximum(h1, 0) @ pk.W2 + pk.b2[0]
                e = yte - d
                onestep.append(dict(var=var, method=name, rmse=float(np.sqrt(np.mean(e ** 2))),
                                    mae=float(np.mean(np.abs(e))), n=len(e)))

        for eps in eps_grid:
            results = {("Last-Value", 0): sim_model(te_df, eps, last_value())}
            cost.append(dict(var=var, eps=eps, method="Last-Value", config="-", params=0, macs=0))

            # NLMS and DBP: per-eps tuning on validation
            v, (o, st) = tune(va_df, lambda g: run_series(va_df, lambda x, s, c: simulate_nlms(x, eps, g[0], g[1])),
                              NLMS_GRID)
            tuning.append(dict(var=var, method="NLMS", config=f"N={o},mu={st}", eps=eps, val_tr=v))
            results[("NLMS", 0)] = run_series(te_df, lambda x, s, c: simulate_nlms(x, eps, o, st))
            cost.append(dict(var=var, eps=eps, method="NLMS", config=f"N={o},mu={st}",
                             params=o, macs=3 * o + 2))
            v, (m, l) = tune(va_df, lambda g: run_series(va_df, lambda x, s, c: simulate_dbp(x, eps, g[0], g[1])),
                             DBP_GRID)
            tuning.append(dict(var=var, method="DBP", config=f"m={m},l={l}", eps=eps, val_tr=v))
            results[("DBP", 0)] = run_series(te_df, lambda x, s, c: simulate_dbp(x, eps, m, l))
            cost.append(dict(var=var, eps=eps, method="DBP", config=f"m={m},l={l}", params=2, macs=1))

            clip_m = None if K is None else K * eps
            clip_r = None if KR is None else KR * eps
            for seed in seeds:
                Xa, ya = sample(Xol, yol, N_TRAIN, seed)
                models = {
                    "Ridge-OL": fit_ridge(Xa, ya, cols=LAG_COLS),
                    "MLP-OL": fit_mlp(Xa, ya, cols=LAG_COLS, seed=seed, hidden=H),
                    "Ridge-CL": train_closed_loop(tr_df, eps, lambda X, y: fit_ridge(X, y, clip=clip_r), seed,
                                                  cl_log, f"{var}/Ridge-CL", va_df),
                    "MLP-CL": train_closed_loop(tr_df, eps, lambda X, y: fit_mlp(X, y, clip=clip_m, seed=seed, hidden=H),
                                                seed, cl_log, f"{var}/MLP-CL", va_df),
                    "Ridge-CL-lag": train_closed_loop(tr_df, eps, lambda X, y: fit_ridge(X, y, cols=LAG_COLS, clip=clip_r), seed),
                    "MLP-CL-lag": train_closed_loop(tr_df, eps, lambda X, y: fit_mlp(X, y, cols=LAG_COLS, clip=clip_m, seed=seed, hidden=H), seed),
                }
                models["MLP-CL-int8"] = quantize_int8(models["MLP-CL"])
                for name, pk in models.items():
                    results[(name, seed)] = sim_model(te_df, eps, pk)
                    if seed == 0:
                        cost.append(dict(var=var, eps=eps, method=name,
                                         config=f"H={H}" if "MLP" in name else "alpha=1",
                                         params=pk.n_params, macs=pk.macs))

            for (method, seed), rows in results.items():
                for mote, o in rows:
                    per_mote.append(dict(var=var, eps=eps, method=method, seed=seed, mote=int(mote),
                                         n=int(o[0]), tx=int(o[1]), sse=o[2], sae=o[3], maxe=o[4],
                                         npred=int(o[5])))
            summ = {k[0]: tr(v) for k, v in results.items() if k[1] == 0}
            print(f"[{var}] eps={eps}: " + "  ".join(f"{k}={v:.4f}" for k, v in summ.items())
                  + f"   ({time.time() - t0:.0f}s)", flush=True)

    sfx = "_quick" if quick else (f"_{only}" if only else "") + (f"_{one_eps}" if one_eps is not None else "")
    pd.DataFrame(per_mote).to_csv(RES / f"per_mote{sfx}.csv", index=False)
    pd.DataFrame(tuning).to_csv(RES / f"tuning{sfx}.csv", index=False)
    pd.DataFrame(cost).to_csv(RES / f"model_cost{sfx}.csv", index=False)
    pd.DataFrame(onestep).to_csv(RES / f"onestep{sfx}.csv", index=False)
    pd.DataFrame(cl_log).to_csv(RES / f"cl_iterations{sfx}.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="temperature, one eps, one seed")
    ap.add_argument("--var", choices=["temp", "hum"], help="run a single variable (for parallel runs)")
    ap.add_argument("--eps", type=float, help="run a single error bound (resumable runs)")
    ap.add_argument("--tune-cache", help="folder to cache the validation tuning per variable")
    a = ap.parse_args()
    main(a.quick, a.var, a.eps, a.tune_cache)
