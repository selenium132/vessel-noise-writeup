"""Fixed per-window features (no fitting; identical code for simulated windows and Test.csv).

Input X: (N, 15, 25) band levels in dB, NaN = missing minute. Output: pandas DataFrame, one row per window.
Groups (used for the ablations in evaluate.py):
  level     band medians and the overall level (what a received-energy baseline sees)
  temporal  how much each band rises above its own floor within the window, and the shape of the
            broadband level over the 15 minutes (a passage rises and falls; wind and waves change slowly)
  spectral  shape of the median spectrum (slope, low/mid/high fractions, flatness)
  excess    "minimum-statistics" share estimates: energy above a per-band floor, divided by total energy
  cells     the 375 cells after subtracting each band's window median (only in the 'full' feature set)
"""
import warnings

import numpy as np
import pandas as pd

from common import N_BAND, N_MIN

warnings.filterwarnings("ignore", category=RuntimeWarning)
LOW, MID, HIGH = slice(0, 9), slice(9, 19), slice(19, 25)       # 31.6-200 Hz, 251-1995 Hz, 2.5-7.9 kHz


def quantile_over_minutes(A, q):
    """q-quantile over axis 1 ignoring NaN (linear interpolation, same as np.nanquantile), vectorised.
    Gaps are whole minutes, so every band of a window has the same number of observed minutes."""
    S = np.sort(A, axis=1)                                          # NaN sorts last
    n = np.isfinite(A).sum(axis=1)                                  # (N, bands)
    pos = q * np.maximum(n - 1, 0)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
    w = pos - lo
    a = np.take_along_axis(S, lo[:, None, :], axis=1)[:, 0]
    b = np.take_along_axis(S, hi[:, None, :], axis=1)[:, 0]
    out = a * (1 - w) + b * w
    out[n == 0] = np.nan
    return out


def excess_share(L, q):
    """Energy above the per-band q-quantile floor over observed minutes / total observed energy."""
    floor = quantile_over_minutes(L, q)[:, None, :]
    ex = np.clip(L - floor, 0, None)
    return np.nansum(ex, axis=(1, 2)) / np.nansum(L, axis=(1, 2))


def make_features(X, with_cells=False):
    X = np.asarray(X, dtype=np.float64)
    L = np.power(10.0, X / 10.0)
    f = {}
    med = quantile_over_minutes(X, 0.5)                             # (N, 25) median over observed minutes
    mn, mx = np.nanmin(X, axis=1), np.nanmax(X, axis=1)
    sd = np.nanstd(X, axis=1)
    tot = 10 * np.log10(np.nansum(L, axis=2))                       # (N, 15) broadband level per minute
    tot[~np.isfinite(X).any(axis=2)] = np.nan
    for b in range(N_BAND):
        f[f"level_med_b{b:02d}"] = med[:, b]
        f[f"temporal_range_b{b:02d}"] = mx[:, b] - mn[:, b]
        f[f"temporal_peak_b{b:02d}"] = mx[:, b] - med[:, b]
        f[f"temporal_sd_b{b:02d}"] = sd[:, b]
    f["level_total_med"] = quantile_over_minutes(tot[:, :, None], 0.5)[:, 0]
    f["temporal_tot_range"] = np.nanmax(tot, axis=1) - np.nanmin(tot, axis=1)
    f["temporal_tot_peak"] = np.nanmax(tot, axis=1) - f["level_total_med"]
    f["temporal_tot_sd"] = np.nanstd(tot, axis=1)
    f["temporal_tot_argmax"] = np.nanargmax(np.where(np.isfinite(tot), tot, -np.inf), axis=1) / (N_MIN - 1)
    d = np.diff(tot, axis=1)
    f["temporal_tot_absdiff"] = np.nanmean(np.abs(d), axis=1)
    f["temporal_tot_smooth"] = f["temporal_tot_absdiff"] / (f["temporal_tot_sd"] + 1e-6)
    t = np.arange(N_MIN) - (N_MIN - 1) / 2
    tot_filled = pd.DataFrame(tot).interpolate(axis=1, limit_direction="both").to_numpy()   # missing minutes: nearest/linear fill
    for name, deg in (("slope", 1), ("curv", 2)):
        f[f"temporal_tot_{name}"] = np.polyfit(t, tot_filled.T, deg)[0]
    # coherence across bands: a passage lifts many bands together
    Z = X - np.nanmean(X, axis=1, keepdims=True)
    zt = tot - np.nanmean(tot, axis=1, keepdims=True)
    num = np.nansum(Z * zt[:, :, None], axis=1)
    den = np.sqrt(np.nansum(Z ** 2, axis=1) * np.nansum(zt ** 2, axis=1)[:, None]) + 1e-9
    corr = num / den
    f["temporal_band_coherence"] = np.nanmean(corr, axis=1)
    for g, sl in (("low", LOW), ("mid", MID), ("high", HIGH)):
        f[f"temporal_coherence_{g}"] = np.nanmean(corr[:, sl], axis=1)
        gl = 10 * np.log10(np.nansum(L[:, :, sl], axis=2)); gl[~np.isfinite(X).any(axis=2)] = np.nan
        f[f"temporal_{g}_range"] = np.nanmax(gl, axis=1) - np.nanmin(gl, axis=1)
    # spectral shape of the median spectrum
    lf = np.log10(np.arange(N_BAND) + 1.0)
    spec = med - np.nanmean(med, axis=1, keepdims=True)
    f["spectral_slope"] = (spec * (lf - lf.mean())).sum(axis=1) / ((lf - lf.mean()) ** 2).sum()
    Lm = np.power(10.0, med / 10.0)
    for g, sl in (("low", LOW), ("mid", MID), ("high", HIGH)):
        f[f"spectral_frac_{g}"] = Lm[:, sl].sum(axis=1) / Lm.sum(axis=1)
    f["spectral_flatness"] = np.exp(np.mean(np.log(Lm), axis=1)) / Lm.mean(axis=1)
    f["spectral_peak_band"] = np.nanargmax(spec, axis=1)
    # minimum-statistics excess energy
    for q in (0.0, 0.1, 0.25, 0.5):
        f[f"excess_q{int(q * 100):02d}"] = excess_share(L, q)
    for g, sl in (("low", LOW), ("mid", MID), ("high", HIGH)):
        f[f"excess_q10_{g}"] = excess_share(L[:, :, sl], 0.1)
    f["missing_minutes"] = (~np.isfinite(X).any(axis=2)).sum(axis=1)
    df = pd.DataFrame(f)
    if with_cells:
        C = (X - med[:, None, :]).reshape(len(X), -1)
        df = pd.concat([df, pd.DataFrame(C, columns=[f"cells_m{m:02d}_b{b:02d}" for m in range(N_MIN)
                                                      for b in range(N_BAND)])], axis=1)
    return df
