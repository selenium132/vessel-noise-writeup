"""Figure 4 for the write-up: our validation vs the public test (writeup/fig4_gap.png).

Run: nice -n 19 .venv/bin/python code/fig_gap.py
Left: RMSE of four submissions-or-baselines under the rebuilt validation (zero fraction 0.65; all / busy / very
busy backgrounds), next to the public leaderboard RMSE. Right: distribution of one fixed per-window statistic
(SD over the 15 minutes of the broadband level) for Test.csv inputs, the released backgrounds and our simulated
validation windows. Descriptive only; nothing is fitted on Test.csv.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, RESULTS, ROOT, WORK
from features import make_features

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
T = pd.read_csv(RESULTS / "robust_eval_table.csv", index_col=0)
ROWS = [("C0_const_0.1", "constant 0.1", 0.2461),
        ("M2_W0_prev", "M2, first submission", 0.3072),
        ("M1_W2_pi65_busy3", "M1 re-weighted (W2)", 1 - 0.694937),
        ("M1_W2_pi65_busy3|shrink0.5", "W2 x 0.5 (selected)", 1 - 0.809035)]
COLS = [("0.65_all", "validation\nall backgrounds"), ("0.65_dyn50", "validation\nbusy (top 50 %)"),
        ("0.65_dyn75", "validation\nvery busy (top 25 %)"), (None, "public\nleaderboard")]

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
for k, (key, lab, pub) in enumerate(ROWS):
    ys = [T.loc[key, c] if c else pub for c, _ in COLS]
    xs = np.arange(len(COLS)) + (k - 1.5) * 0.12
    a.plot(xs[:3], ys[:3], color=C[k], lw=2)
    a.plot(xs, ys, "o", color=C[k], ms=8, mec="white", mew=2, label=lab)
    a.annotate(f"{ys[3]:.3f}", (xs[3], ys[3]), xytext=((-34 if k == 1 else 8), (4 if k == 1 else -4 if k == 2 else 0)), textcoords="offset points", va="center", fontsize=8, color=INK2)
a.axvline(2.5, color=GRID, lw=1)
a.set_xticks(range(len(COLS))); a.set_xticklabels([l for _, l in COLS], fontsize=8, color=INK2)
a.set_ylabel("RMSE (lower is better)", color=INK2); a.set_ylim(0.13, 0.33)
a.set_title("Only the busy-background validation ranks the four like the leaderboard", fontsize=10, color=INK, loc="left")
a.legend(fontsize=8, frameon=False, loc="upper left")

test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}).drop(columns="ID").to_numpy(float).reshape(-1, 15, 25)
v = np.load(WORK / "sim_val_v2.npz"); bg = np.load(WORK / "sa_windows.npz")
sets = [("Test.csv inputs", make_features(test)["temporal_tot_sd"]),
        ("released backgrounds", make_features(bg["X"].astype(float))["temporal_tot_sd"]),
        ("validation, no addition", make_features(v["X"][v["y"] == 0].astype(float))["temporal_tot_sd"]),
        ("validation, with addition", make_features(v["X"][v["y"] > 0].astype(float))["temporal_tot_sd"])]
for k, (lab, s) in enumerate(sets):
    s = np.sort(s.dropna().to_numpy()); b.plot(s, np.arange(1, len(s) + 1) / len(s), color=C[k], lw=2, label=lab)
b.axvline(1.0, color=GRID, lw=1)
b.set_xscale("log"); b.set_xlim(0.2, 20); b.set_xticks([0.3, 1, 3, 10]); b.set_xticklabels(["0.3", "1", "3", "10"]); b.set_xlabel("SD of broadband level over 15 minutes (dB, log scale)", color=INK2)
b.set_ylabel("share of windows at or below", color=INK2)
b.set_title("Test windows vary more in time than our simulated windows", fontsize=10, color=INK, loc="left")
b.legend(fontsize=8, frameon=False, loc="upper left")
for ax in (a, b):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
fig.tight_layout(); fig.savefig(ROOT / "writeup" / "fig4_gap.png", dpi=150, facecolor="#fcfcfb")
print("ok")
