"""Draft figures for the write-up (writeup/fig*.png).

Run: nice -n 19 .venv/bin/python code/figures.py --tag v1 --model M1_gbm_all
  fig1_examples.png   background / added passage / mixture for three validation-style examples
  fig2_controls.png   station-held-out RMSE with 95 % cluster-bootstrap intervals (results/eval_<tag>.json)
  fig3_real_map.png   real South African windows: received level vs predicted added-passage-like share,
                      station x hour-of-day (export clock), with window counts
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CENTRES, RESULTS, ROOT, SEED, WORK, db_to_lin, lin_to_db
from simulate import passage_shape

OUT = ROOT / "writeup"
OUT.mkdir(exist_ok=True)


def fig1():
    rng = np.random.default_rng(SEED + 1)
    bg = np.load(WORK / "sa_windows.npz")
    v = np.load(WORK / "vtuad_segments.npz")
    P, off = v["P"].astype(float), v["offsets"]
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True, sharey=True)
    for row, share in enumerate((0.05, 0.3, 0.7)):
        i = int(rng.integers(len(bg["X"]))); c = int(rng.integers(len(off) - 1))
        B = db_to_lin(np.nan_to_num(bg["X"][i], nan=-300.0))
        shape, d = passage_shape(P[off[c]:off[c + 1]], rng)
        g = share * B.sum() / ((1 - share) * shape.sum())
        A = g * shape
        for col, (img, title) in enumerate(((lin_to_db(B), f"background (station {bg['station'][i]})"),
                                            (lin_to_db(A + 1e-30), f"added {v['label'][c]} (cover {d['coverage']:.2f})"),
                                            (lin_to_db(A + B), f"mixture, share {share:.2f}"))):
            ax = axes[row, col]
            im = ax.imshow(img.T, origin="lower", aspect="auto", vmin=40, vmax=130, cmap="viridis")
            ax.set_title(title, fontsize=9)
            if col == 0:
                ax.set_ylabel("band (Hz)")
                ax.set_yticks([0, 8, 16, 24]); ax.set_yticklabels([f"{CENTRES[k]:.0f}" for k in (0, 8, 16, 24)])
            if row == 2:
                ax.set_xlabel("minute in window")
    fig.colorbar(im, ax=axes, shrink=0.6, label="band level (export dB)")
    fig.savefig(OUT / "fig1_examples.png", dpi=130)


def fig2(tag):
    r = json.loads((RESULTS / f"eval_{tag}.json").read_text())["models"]
    names = list(r)
    y = np.arange(len(names))
    est = [r[n]["rmse"] for n in names]
    lo = [r[n]["rmse"] - r[n]["rmse_ci95"][0] for n in names]
    hi = [r[n]["rmse_ci95"][1] - r[n]["rmse"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1))
    ax.errorbar(est, y, xerr=[lo, hi], fmt="o", color="#333", capsize=3)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("RMSE of share_added_vessel, stations held out (95 % cluster bootstrap)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "fig2_controls.png", dpi=130)


def fig3(model):
    oof = WORK / f"real_pred_oof_v2_{model}.csv"          # cross-fitted by station (code/real_map.py)
    d = pd.read_csv(oof if oof.exists() else WORK / f"real_pred_{model}.csv", dtype={"station": str})
    d["hour"] = pd.to_datetime(d["t0"]).dt.hour
    pv = d.pivot_table(index="station", columns="hour", values="pred", aggfunc="mean")
    rv = d.pivot_table(index="station", columns="hour", values="received_db", aggfunc="mean")
    n = d.groupby("station").size()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, M, title, cmap in ((axes[0], rv, "received level (median broadband, export dB)", "magma"),
                               (axes[1], pv, f"predicted added-passage-like share ({model}, out-of-station)", "viridis")):
        im = ax.imshow(M.to_numpy(), aspect="auto", cmap=cmap)
        ax.set_title(title, fontsize=10); ax.set_xlabel("hour of day (export clock, not verified as UTC)")
        ax.set_xticks(range(0, 24, 3)); ax.set_xticklabels(range(0, 24, 3))
        fig.colorbar(im, ax=ax, shrink=0.8)
    axes[0].set_yticks(range(len(pv.index)))
    axes[0].set_yticklabels([f"{s} (n={n[s]})" for s in pv.index])
    fig.tight_layout(); fig.savefig(OUT / "fig3_real_map.png", dpi=130)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="v1"); ap.add_argument("--model", default="M1_gbm_all")
    a = ap.parse_args()
    fig1()
    if (RESULTS / f"eval_{a.tag}.json").exists():
        fig2(a.tag)
    if (WORK / f"real_pred_oof_v2_{a.model}.csv").exists() or (WORK / f"real_pred_{a.model}.csv").exists():
        fig3(a.model)


if __name__ == "__main__":
    main()
