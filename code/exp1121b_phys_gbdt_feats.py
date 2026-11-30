import numpy as np, pandas as pd
from features import quantile_over_minutes
LOW, MID, HIGH = slice(0, 9), slice(9, 19), slice(19, 25)

def phys(X):
    X = np.asarray(X, np.float64); L = 10 ** (X / 10)
    obs = np.isfinite(X).any(axis=2)
    f = {"missing_minutes": (~obs).sum(1).astype(float)}
    p10 = quantile_over_minutes(X, .10); p50 = quantile_over_minutes(X, .50); p90 = quantile_over_minutes(X, .90)
    Lp10 = 10 ** (p10 / 10)
    ex = np.clip(L - Lp10[:, None, :], 0, None)
    tot = 10 * np.log10(np.nansum(L, axis=2)); tot[~obs] = np.nan
    tq = lambda q: quantile_over_minutes(tot[:, :, None], q)[:, 0]
    tmax, tmed, t10, t90 = np.nanmax(tot, 1), tq(.5), tq(.1), tq(.9)
    f.update(tot_max=tmax, tot_med=tmed, tot_p10=t10, tot_p90=t90, tot_peak_over_med=tmax - tmed, tot_med_over_floor=tmed - t10,
             tot_range=tmax - np.nanmin(tot, 1), tot_sd=np.nanstd(tot, 1))
    d = np.diff(tot, axis=1)
    f["win_absdiff_med"] = np.nanmedian(np.abs(d), 1); f["win_absdiff_max"] = np.nanmax(np.abs(d), 1)
    h = tot.shape[1] // 2
    f["half_diff"] = np.nanmean(tot[:, h:], 1) - np.nanmean(tot[:, :h], 1)
    f["peak_pos"] = np.where(obs.any(1), np.nanargmax(np.where(np.isfinite(tot), tot, -1e9), 1), 0) / 14.0
    tl = np.nansum(L, axis=(1, 2)); el = ex.sum(axis=(1, 2))
    f["share_q10"] = el / tl
    for nm, s in (("low", LOW), ("mid", MID), ("high", HIGH)):
        Ls, Es, Fs = np.nansum(L[:, :, s], axis=(1, 2)), ex[:, :, s].sum(axis=(1, 2)), Lp10[:, s].sum(1)
        f[f"share_q10_{nm}"] = Es / np.maximum(Ls, 1e-30)
        f[f"pow_frac_{nm}"] = Ls / tl
        f[f"peak_over_p10_{nm}"] = np.nanmean(np.nanmax(X[:, :, s], 1) - p10[:, s], 1)
        f[f"p10_level_{nm}"] = 10 * np.log10(Fs)
        f[f"p50_over_p10_{nm}"] = np.nanmean(p50[:, s] - p10[:, s], 1)
    f["floor_low_mid"] = f["p10_level_low"] - f["p10_level_mid"]; f["floor_mid_high"] = f["p10_level_mid"] - f["p10_level_high"]
    bm = (~np.isfinite(X)) & obs[:, :, None]; f["band_missing_frac"] = bm.any(1).mean(1)
    for b in (15, 20, 23):
        f[f"peak_b{b}"] = np.nanmax(X[:, :, b], 1) - p50[:, b]
    f["p90_over_p10"] = np.nanmean(p90 - p10, 1)
    return pd.DataFrame(f).replace([np.inf, -np.inf], np.nan)

