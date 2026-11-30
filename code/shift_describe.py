"""Descriptive comparison of fixed per-window statistics: Test.csv inputs vs our simulated validation set vs
real South African background windows. Nothing is fitted on Test.csv: every number below is a quantile of a
fixed per-window transform (features.py) computed separately per set. Used only to diagnose why the public
score (0.6928) is far below our validation; not used to train, tune or calibrate any model.

Run: nice -n 19 .venv/bin/python code/shift_describe.py  -> results/shift_describe.md
"""
import numpy as np
import pandas as pd

from common import DATA, RESULTS, WORK
from features import make_features

KEYS = ["level_total_med", "temporal_tot_range", "temporal_tot_sd", "temporal_tot_peak", "temporal_band_coherence",
        "excess_q10", "excess_q00", "spectral_slope", "spectral_frac_low", "spectral_frac_high", "missing_minutes",
        "level_med_b00", "level_med_b12", "level_med_b24"]


def band_missing(X):
    obs_min = np.isfinite(X).any(axis=2)                     # observed minutes
    bm = (~np.isfinite(X)) & obs_min[:, :, None]             # cells missing inside observed minutes
    return bm.any(axis=1)                                     # (N, 25) band never observed in an observed minute


def main():
    test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
    Xt = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
    v = np.load(WORK / "sim_val_v2.npz"); Xv, yv = v["X"].astype(np.float64), v["y"]
    bg = np.load(WORK / "sa_windows.npz"); Xb = bg["X"].astype(np.float64)
    sets = {"test": Xt, "val_all": Xv, "val_zero": Xv[yv == 0], "val_nonzero": Xv[yv > 0], "real_bg": Xb}
    F = {k: make_features(x) for k, x in sets.items()}
    lines = ["# Test.csv vs simulated validation vs real backgrounds (descriptive only)", "",
             "Quantiles 10/50/90 % of fixed per-window statistics. n: " +
             ", ".join(f"{k} {len(x)}" for k, x in sets.items()), "",
             "| statistic | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for c in KEYS:
        cells = []
        for k in sets:
            q = np.nanquantile(F[k][c], [0.1, 0.5, 0.9])
            cells.append(" / ".join(f"{x:.2f}" for x in q))
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines += ["", "Share of windows where a band is missing inside observed minutes (band support):", "",
              "| band idx | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    BM = {k: band_missing(x).mean(axis=0) for k, x in sets.items()}
    for b in range(25):
        if max(BM[k][b] for k in sets) > 0.001:
            lines.append(f"| {b} | " + " | ".join(f"{BM[k][b]:.3f}" for k in sets) + " |")
    lines += ["", "Missing whole minutes by position (share of windows):", "",
              "| minute | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for m in range(15):
        lines.append(f"| {m + 1} | " + " | ".join(f"{(~np.isfinite(x[:, m]).all(axis=1)).mean():.3f}" for x in sets.values()) + " |")
    (RESULTS / "shift_describe.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
