"""2026-11-22 physical diagnosis of sim vs Test shift (no labels, no fit on Test; Test only as unlabeled input to descriptive stats).
Per-cell: missing rate by minute/band, floor pile-up (share of cells equal to the window/global minimum), min-level, noise floor
(minute-to-minute |diff| median per band), dynamic range. Compared: sim_train_v3c2 vs Test vs real SA clean backgrounds.
Run: nice -n 19 .venv/bin/python code/exp1122b_physdiag.py  -> results/exp1122b_physdiag.{json,md}"""
import json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd
from common import DATA, RESULTS, WORK
from robust_v3 import load_pool
Xtr, ytr, mtr = load_pool("train_v3c2")
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}); Xte = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
bg = np.load(WORK / "sa_windows_clean.npz")["X"]
def stats(X):
    X = np.asarray(X, np.float64); n = len(X); nan = np.isnan(X)
    gmin = np.nanmin(X); wmin = np.nanmin(X.reshape(n, -1), 1)
    d = np.abs(np.diff(X, axis=1))
    return {"n": n, "miss_cell_rate": float(nan.mean()), "miss_window_share": float((nan.reshape(n, -1).any(1)).mean()),
            "miss_by_minute": np.round(nan.mean((0, 2)), 3).tolist(), "miss_by_band": np.round(nan.mean((0, 1)), 3).tolist(),
            "global_min": float(gmin), "cells_at_global_min": float((X == gmin).mean()),
            "win_min_ties_share": float(np.nanmean([(X[i] == wmin[i]).sum() > 1 for i in range(n)])),
            "level_q": np.round(np.nanquantile(X, [.01, .1, .5, .9, .99]), 2).tolist(),
            "noise_floor_absdiff_med_by_band": np.round(np.nanmedian(d, axis=(0, 1)), 3).tolist(),
            "range_db_med": float(np.nanmedian(np.nanmax(X.reshape(n, -1), 1) - wmin)),
            "n_distinct_vals_per_1000cells": float(len(np.unique(X[~nan])) / max(1, (~nan).sum()) * 1000)}
out = {"sim_train_v3c2": stats(Xtr[:6000]), "test": stats(Xte), "sa_clean_bg": stats(bg[:6000])}
# rank which stats differ most sim vs test (relative)
a, b = out["sim_train_v3c2"], out["test"]; rows = []
for k in a:
    if isinstance(a[k], float): rows.append((k, a[k], b[k]))
json.dump(out, open(RESULTS / "exp1122b_physdiag.json", "w"), indent=1)
with open(RESULTS / "exp1122b_physdiag.md", "w") as f:
    f.write("# exp1122b physical diagnosis (sim vs Test vs SA background)\n\n| stat | sim | test | SA bg |\n|---|---|---|---|\n")
    for k in a:
        if isinstance(a[k], (int, float)): f.write(f"| {k} | {a[k]:.4g} | {b[k]:.4g} | {out['sa_clean_bg'][k]:.4g} |\n")
    for k in ("level_q", "miss_by_minute", "miss_by_band", "noise_floor_absdiff_med_by_band"):
        for nm in out: f.write(f"\n{k} {nm}: {out[nm][k]}\n")
print(open(RESULTS / "exp1122b_physdiag.md").read())
