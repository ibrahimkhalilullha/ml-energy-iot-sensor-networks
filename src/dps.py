"""
Dual Prediction Scheme (DPS) simulators, compiled with numba.

A sensor node and the sink run the same predictor on the same history of
*reconstructed* values (the values the sink knows).  At every sampling instant
the node compares the prediction with its true reading; it transmits the
reading only when |x_t - x_hat_t| > eps.  Otherwise both sides store the
prediction.  Hence the reconstruction error never exceeds eps by construction.

All simulators return per-series counters:
    out[0] number of valid samples
    out[1] number of transmissions
    out[2] sum of squared reconstruction error
    out[3] sum of absolute reconstruction error
    out[4] maximum absolute reconstruction error
    out[5] number of predictor evaluations (for compute-energy accounting)
"""
import numpy as np
from numba import njit

P = 8          # history length kept by both sides (samples)
NF = P + 4     # features, see _features()
LAG_COLS = list(range(P + 1))          # P-1 relative lags + sin/cos time of day
TX_COLS = [P + 1, P + 2, P + 3]        # transmission-aware features


@njit(cache=True)
def _features(hist, s, c, age, slope, dtx, feat):
    """hist[0] is the most recent reconstructed value, hist[P-1] the oldest.
    All inputs are known to BOTH the node and the sink:
      - relative lags of the reconstructed history,
      - time of day (sin, cos),
      - log(1 + samples since the last transmission),
      - slope between the last two transmitted readings (per sample),
      - offset of the current reconstruction from the last transmitted reading."""
    last = hist[0]
    for k in range(1, P):
        feat[k - 1] = hist[k] - last
    feat[P - 1] = s
    feat[P] = c
    feat[P + 1] = np.log1p(age)
    feat[P + 2] = slope
    feat[P + 3] = dtx


@njit(cache=True)
def _push(hist, v):
    for k in range(P - 1, 0, -1):
        hist[k] = hist[k - 1]
    hist[0] = v


@njit(cache=True)
def _account(out, err):
    a = abs(err)
    out[2] += err * err
    out[3] += a
    if a > out[4]:
        out[4] = a


@njit(cache=True)
def simulate_model(x, tsin, tcos, eps, kind, mu, sd, W1, b1, W2, b2, F, Y, rec):
    """Dual-prediction simulation with a learned predictor.
    W1 has shape (NF, H).  kind 0 = linear model (H = 1, identity activation,
    W2 = [1]); kind 1 = one-hidden-layer ReLU MLP.  Inputs are standardised with
    (mu, sd); the output is the predicted increment x_t - x_hat_{t-1}.
    A zero linear model is the Last-Value (send-on-delta) baseline.
    If rec is True, the feature vector and the ideal target of every prediction
    step are written into F / Y (closed-loop training data).
    Returns (counters, number of recorded rows)."""
    out = np.zeros(6)
    hist = np.zeros(P)
    nh = 0
    nf = NF
    feat = np.zeros(nf)
    z = np.zeros(nf)
    H = b1.shape[0]
    r = 0
    tx1_v = 0.0
    tx1_t = 0
    tx2_v = 0.0
    tx2_t = -1
    for t in range(x.shape[0]):
        v = x[t]
        if np.isnan(v):
            nh = 0           # gap: both sides restart (bootstrap)
            continue
        out[0] += 1
        if nh < P:           # bootstrap: transmit until the history is full
            out[1] += 1
            _push(hist, v)
            nh += 1
            tx2_v, tx2_t = tx1_v, tx1_t
            tx1_v, tx1_t = v, t
            if nh == 1:
                tx2_v, tx2_t = v, t - 1
            continue
        _features(hist, tsin[t], tcos[t], t - tx1_t, (tx1_v - tx2_v) / max(1, tx1_t - tx2_t),
                  hist[0] - tx1_v, feat)
        for i in range(nf):
            z[i] = (feat[i] - mu[i]) / sd[i]
        if rec:
            for i in range(nf):
                F[r, i] = feat[i]
            Y[r] = v - hist[0]
            r += 1
        d = b2[0]
        for j in range(H):
            a = b1[j]
            for i in range(nf):
                a += W1[i, j] * z[i]
            if kind == 0 or a > 0.0:   # kind 0: identity (linear), kind 1: ReLU
                d += W2[j] * a
        out[5] += 1
        pred = hist[0] + d
        err = v - pred
        if abs(err) > eps:
            out[1] += 1
            _push(hist, v)
            tx2_v, tx2_t = tx1_v, tx1_t
            tx1_v, tx1_t = v, t
        else:
            _account(out, err)
            _push(hist, pred)
    return out, r


@njit(cache=True)
def simulate_nlms(x, eps, order, step):
    """Normalised LMS adaptive filter on the last `order` reconstructed values
    (Santini & Roemer style).  Weights start at [1,0,...] (= last value) and are
    adapted only when a true value is transmitted, so both sides stay in sync."""
    out = np.zeros(6)
    hist = np.zeros(order)
    w = np.zeros(order)
    nh = 0
    for t in range(x.shape[0]):
        v = x[t]
        if np.isnan(v):
            nh = 0
            continue
        out[0] += 1
        if nh < P:
            out[1] += 1
            for k in range(order - 1, 0, -1):
                hist[k] = hist[k - 1]
            hist[0] = v
            nh += 1
            if nh == P:
                w[:] = 0.0
                w[0] = 1.0
            continue
        # predict on mean-removed window for numerical stability
        m = 0.0
        for k in range(order):
            m += hist[k]
        m /= order
        pred = m
        nrm = eps * eps   # regularisation (delta) of the normalised update
        for k in range(order):
            pred += w[k] * (hist[k] - m)
            nrm += (hist[k] - m) * (hist[k] - m)
        # w initialised to last value: pred = m + (hist0 - m) = hist0
        out[5] += 1
        err = v - pred
        if abs(err) > eps:
            out[1] += 1
            for k in range(order):
                w[k] += step * err * (hist[k] - m) / nrm
            newv = v
        else:
            _account(out, err)
            newv = pred
        for k in range(order - 1, 0, -1):
            hist[k] = hist[k - 1]
        hist[0] = newv
    return out


@njit(cache=True)
def simulate_dbp(x, eps, m, l):
    """Derivative-Based Prediction (Raza et al., 2015).  On every transmission
    the node sends its reading and a slope fitted on its last m *true* readings;
    the sink extrapolates linearly until the next transmission."""
    out = np.zeros(6)
    buf = np.zeros(m)   # last m true readings (node side only)
    nb = 0
    nh = 0
    anchor = 0.0
    slope = 0.0
    steps = 0
    for t in range(x.shape[0]):
        v = x[t]
        if np.isnan(v):
            nh = 0
            nb = 0
            continue
        out[0] += 1
        for k in range(m - 1, 0, -1):
            buf[k] = buf[k - 1]
        buf[0] = v
        if nb < m:
            nb += 1
        if nh < P:
            out[1] += 1
            nh += 1
            anchor = v
            slope = 0.0
            steps = 0
            continue
        steps += 1
        pred = anchor + slope * steps
        out[5] += 1
        err = v - pred
        if abs(err) > eps:
            out[1] += 1
            anchor = v
            steps = 0
            if nb >= m:
                a = 0.0
                b = 0.0
                for k in range(l):
                    a += buf[k]
                    b += buf[m - 1 - k]
                slope = (a / l - b / l) / (m - l)
            else:
                slope = 0.0
        else:
            _account(out, err)
    return out

