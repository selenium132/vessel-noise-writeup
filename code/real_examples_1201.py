"""Observed band levels next to the prediction on real South African windows (2026-12-01).

Run: nice -n 19 .venv/bin/python code/real_examples_1201.py   (seconds, CPU)
Picks real windows by rule, not by eye: for station 01 (Richards Bay) the windows at the 10th, 50th, 99th
percentile of predicted share; the station-07 window at its median share (known artefact, Section 8); the
real window with the most missing minutes among those with >= 13 observed minutes. Shares are the submitted
recipe (REF_W2_x0.5), station-held-out (work/real_pred_oof_v3.csv). Writes writeup/v3_1201/figF_real_examples.png
and results/real_examples_1201.json. Nothing from Test.csv.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS, ROOT, WORK
from features import excess_share

OUT = ROOT / "writeup" / "v3_1201"


def pick_quantile(idx, share, q):
    s = share[idx]
    return int(idx[np.argmin(np.abs(s - np.quantile(s, q)))])


def main():
    w = np.load(WORK / "sa_windows_clean.npz", allow_pickle=True)  # local array written by code/sa_windows.py
    o = pd.read_csv(WORK / "real_pred_oof_v3.csv", dtype={"station": str})
    X = w["X"].astype(np.float64); st = w["station"]; t0 = w["t0"]
    share = o["REF_W2_x0.5"].to_numpy()
    ex = excess_share(np.power(10.0, X / 10.0), 0.1)
    nmiss = np.all(np.isnan(X), axis=2).sum(1)
    i01 = np.flatnonzero(st == "01"); i07 = np.flatnonzero(st == "07")
    picks = [("01 p10", pick_quantile(i01, share, 0.10)), ("01 p50", pick_quantile(i01, share, 0.50)),
             ("01 p99", pick_quantile(i01, share, 0.99)), ("07 p50 (artefact)", pick_quantile(i07, share, 0.50)),
             ("most missing", int(np.argmax(nmiss)))]
    fig, ax = plt.subplots(1, len(picks), figsize=(19, 3.9), sharey=True)
    vmin, vmax = np.nanquantile(X, 0.02), np.nanquantile(X, 0.98)
    rec = []
    for a, (lab, i) in zip(ax, picks):
        im = a.imshow(X[i].T, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax)
        a.set_title(f"{lab}\n{t0[i][:16].replace('T', ' ')}\nshare {share[i]:.3f}, excess {ex[i]:.2f}, missing {nmiss[i]}", fontsize=9)
        a.set_xlabel("minute (blank = missing)")
        rec.append(dict(label=lab, index=i, station=str(st[i]), t0=str(t0[i]), share=float(share[i]),
                        excess_q10=float(ex[i]), missing_minutes=int(nmiss[i])))
    ax[0].set_ylabel("band k (centre 10^(1.5+0.1k) Hz)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="band level, dB (export convention)")
    fig.savefig(OUT / "figF_real_examples.png", dpi=130, bbox_inches="tight")
    (RESULTS / "real_examples_1201.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
