"""Week 4: extra fixed per-window features aimed at busy natural backgrounds (no fitting; same code for every window).

Group 'shape' (column prefix shape_), added on top of features.make_features():
  * passage-template fit on the broadband minute energy (linear, divided by the window median):
      best closest-point-of-approach template 1/(1+((t-tc)/tau)^2) over a fixed grid (tc -3..17 min, tau 0.5..8 min)
      and best on/off box template; R^2 of each, the template amplitude's energy share, the CPA width, and
      R^2(CPA) - R^2(box). A passage rises and falls over several minutes; surf, mooring knocks and other bursts
      change from one minute to the next.
  * spikiness: single-minute excursions above both neighbours (> 3 dB, count and largest), the median absolute
      minute-to-minute change, and the temporal peak/range divided by that change (busyness-normalised size).
  * excess spectrum: per-band energy of the 3 loudest minutes minus the 3 quietest (linear), as a spectrum:
      slope, low/mid/high fractions, its correlation with the window's median spectrum (an event with the
      background's own spectrum looks like more of the same soundscape) and the high-band temporal range.
Nothing here is estimated from data; every constant is fixed in the code.
"""
import warnings

import numpy as np
import pandas as pd

from common import N_BAND, N_MIN
from features import HIGH, LOW, MID, make_features

warnings.filterwarnings("ignore", category=RuntimeWarning)
T = np.arange(N_MIN, dtype=float)
CPA_TC = np.arange(-3, 18, 1.0)
CPA_TAU = np.array([0.5, 1.0, 2.0, 4.0, 8.0])


def _templates():
    cpa = [(1.0 / (1.0 + ((T - tc) / tau) ** 2), tau) for tc in CPA_TC for tau in CPA_TAU]
    box = [((T >= a) & (T <= b)).astype(float) for a in range(N_MIN) for b in range(a, N_MIN)
           if not (a == 0 and b == N_MIN - 1)]
    return np.array([c for c, _ in cpa]), np.array([t for _, t in cpa]), np.array(box)


CPA, CPA_W, BOX = _templates()


def _fit(y, obs, G):
    """Least squares y ~ b + a*g for each template g (rows of G), a >= 0, observed minutes only.
    y: (N, 15) with NaN filled by 0, obs: (N, 15) bool. Returns best R^2, its index and amplitude share."""
    o = obs.astype(float)
    n = o.sum(1, keepdims=True)
    sy = (y * o).sum(1, keepdims=True)
    syy = (y * y * o).sum(1, keepdims=True)
    sg = o @ G.T                                  # (N, K)
    sgg = o @ (G * G).T
    sgy = (y * o) @ G.T
    vg = sgg - sg ** 2 / n
    cov = sgy - sg * sy / n
    a = np.clip(cov / np.maximum(vg, 1e-12), 0, None)
    vy = np.maximum(syy - sy ** 2 / n, 1e-12)
    r2 = (2 * a * cov - a * a * vg) / vy
    k = np.argmax(r2, axis=1)
    rows = np.arange(len(y))
    amp = a[rows, k] * sg[rows, k] / np.maximum(sy[:, 0], 1e-12)
    return r2[rows, k], k, amp


def shape_features(X):
    X = np.asarray(X, dtype=np.float64)
    obs = np.isfinite(X).any(axis=2)
    L = np.power(10.0, X / 10.0)
    Ltot = np.nansum(L, axis=2)
    tot = np.where(obs, 10 * np.log10(np.maximum(Ltot, 1e-30)), np.nan)
    med = np.nanmedian(np.where(obs, Ltot, np.nan), axis=1, keepdims=True)
    y = np.where(obs, Ltot / med, 0.0)
    f = {}
    r2c, kc, ampc = _fit(y, obs, CPA)
    r2b, _, ampb = _fit(y, obs, BOX)
    f["shape_cpa_r2"], f["shape_cpa_amp"], f["shape_cpa_tau"] = r2c, ampc, CPA_W[kc]
    f["shape_box_r2"], f["shape_box_amp"] = r2b, ampb
    f["shape_cpa_minus_box"] = r2c - r2b
    # spikiness (minute-scale bursts)
    d = np.diff(tot, axis=1)
    mad = np.nanmedian(np.abs(d), axis=1)
    up = tot[:, 1:-1] - np.fmax(tot[:, :-2], tot[:, 2:])
    f["shape_spike_n3"] = np.nansum(up > 3, axis=1)
    f["shape_spike_max"] = np.nanmax(np.where(np.isfinite(up), up, -99), axis=1)
    f["shape_absdiff_med"] = mad
    peak = np.nanmax(tot, axis=1) - np.nanmedian(tot, axis=1)
    rng_ = np.nanmax(tot, axis=1) - np.nanmin(tot, axis=1)
    f["shape_peak_over_mad"] = peak / (mad + 0.3)
    f["shape_range_over_mad"] = rng_ / (mad + 0.3)
    # excess spectrum: loudest 3 minutes minus quietest 3 minutes, per band, linear
    order = np.argsort(np.where(obs, tot, np.inf), axis=1)            # quiet first, missing last
    nobs = obs.sum(1)
    rows = np.arange(len(X))[:, None]
    q_idx = order[:, :3]
    l_idx = np.take_along_axis(order, np.clip(nobs[:, None] - 1 - np.arange(3)[None, :], 0, None), axis=1)
    Lq = np.nanmean(L[rows, q_idx], axis=1)
    Ll = np.nanmean(L[rows, l_idx], axis=1)
    ex = np.clip(Ll - Lq, 1e-12, None)
    exs = 10 * np.log10(ex)
    exs = exs - exs.mean(axis=1, keepdims=True)
    lf = np.log10(np.arange(N_BAND) + 1.0)
    f["shape_ex_slope"] = (exs * (lf - lf.mean())).sum(1) / ((lf - lf.mean()) ** 2).sum()
    for g, sl in (("low", LOW), ("mid", MID), ("high", HIGH)):
        f[f"shape_ex_frac_{g}"] = ex[:, sl].sum(1) / ex.sum(1)
    medspec = 10 * np.log10(np.nanmedian(L, axis=1))
    ms = medspec - medspec.mean(axis=1, keepdims=True)
    f["shape_ex_corr_bg"] = (exs * ms).sum(1) / np.sqrt((exs ** 2).sum(1) * (ms ** 2).sum(1) + 1e-9)
    f["shape_ex_over_floor_db"] = 10 * np.log10(ex.sum(1) / np.maximum(Lq.sum(1), 1e-30))
    return pd.DataFrame(f)


def make_features_v3(X, with_cells=False):
    return pd.concat([make_features(X, with_cells=with_cells), shape_features(X)], axis=1)
