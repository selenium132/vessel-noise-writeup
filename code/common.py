"""Shared constants and helpers for the Underwater Vessel Noise work.

Band grid and the minute-band power function follow the organisers' starter notebook
(data/maritime_starter_notebook.ipynb, section "Optional: preparing features from external audio").
"""
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORK = ROOT / "work"          # intermediate arrays (not shipped)
RESULTS = ROOT / "results"
WORK.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

N_MIN, N_BAND = 15, 25
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(N_BAND))          # 31.6 Hz ... 7943.3 Hz (starter notebook)
TEST_BAND_LABELS = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5", "199.5", "251.2",
                    "316.2", "398.1", "501.2", "631", "794.3", "1000", "1258.9", "1584.9", "1995.3",
                    "2511.9", "3162.3", "3981.1", "5011.9", "6309.6", "7943.3"]
SA_COLS = [f"TOL_{b}" for b in TEST_BAND_LABELS]           # same labels in the South African parquet files
SEED = 20261022


def db_to_lin(x_db):
    return np.power(10.0, np.asarray(x_db, dtype=np.float64) / 10.0)


def lin_to_db(x_lin):
    return 10.0 * np.log10(np.maximum(np.asarray(x_lin, dtype=np.float64), 1e-30))


def segment_band_power(samples, sample_rate_hz):
    """Starter-notebook conversion, stopped before the per-minute average.

    Returns band mean-square values per non-overlapping 2-second segment, shape (segments, 25).
    Averaging 30 consecutive rows in linear units gives exactly the starter's minute_band_power().
    Keeping the 2-second rows lets the simulator stretch a passage in time before averaging to minutes.
    """
    from scipy.signal import periodogram

    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Use one channel with finite samples.")
    fs = float(sample_rate_hz)
    segment_size = int(2 * fs)
    n_seg = samples.size // segment_size
    if n_seg == 0:
        raise ValueError("Clip shorter than one 2-second segment.")
    segments = samples[:n_seg * segment_size].reshape(-1, segment_size)
    frequency, psd = periodogram(segments, fs=fs, window="hann", detrend="constant",
                                 return_onesided=True, scaling="density", axis=1)
    power = np.full((len(segments), N_BAND), np.nan)
    df = frequency[1] - frequency[0]
    for band, centre in enumerate(CENTRES):
        low, high = centre / 10 ** 0.05, centre * 10 ** 0.05
        bins = (frequency >= low) & (frequency < high)
        if high <= fs / 2 and bins.any():
            power[:, band] = psd[:, bins].sum(axis=1) * df
    return power


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))
