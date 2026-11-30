"""Figures for writeup/outline_1121b_shift_diagnosis.md (new names; existing figs untouched). Test.csv used only as unlabeled input to descriptive stats."""
import json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import DATA, RESULTS, WORK
from robust_v3 import load_pool
from sim_v3 import clean_transient
from exp1121b_phys_gbdt_feats import phys
W = "writeup/"
Xtr, ytr, _ = load_pool("train_v3c2"); Xte = pd.read_csv(DATA / "Test.csv").drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
bg = np.load(WORK / "sa_windows_clean.npz")["X"]
F = {k: phys(clean_transient(X)[0]) for k, X in (("sim train", Xtr), ("Test inputs", Xte), ("real background", bg))}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, c in zip(F, ("C0", "C3", "C2")):
    ax[0].hist(F[k]["missing_minutes"], bins=np.arange(-.5, 16), alpha=.5, density=True, label=k, color=c)
    ax[1].hist(F[k]["tot_peak_over_med"].dropna(), bins=40, range=(0, 25), alpha=.5, density=True, label=k, color=c)
ax[0].set_xlabel("missing minutes per 15-min window"); ax[1].set_xlabel("window peak over median level (dB)"); ax[0].legend(); fig.tight_layout(); fig.savefig(W + "fig9_shift_missing_peak_1121b.png", dpi=130)
J = json.load(open(RESULTS / "exp1121b_phys_gbdt.json")); T = J["val_worst_table"]
names = ["NL_x1.0", "GBDT_x0.5", "GBDT_x1.0", "HUR_x0.5", "REF_x0.5", "MASK_x0.5"]; lab = ["Physics (non-learned)", "GBDT x0.5", "GBDT x1.0", "HUR x0.5", "REF x0.5", "MASK-CNN x0.5"]
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.barh(lab, [T[n]["worst"] for n in names]); ax.axvline(0.1463, ls="--", c="k"); ax.set_xlabel("worst-of-4-stress weighted RMSE on val_v3c2 (lower is better)"); fig.tight_layout(); fig.savefig(W + "fig10_cnn_vs_physics_vs_gbdt_1121b.png", dpi=130)
tc = pd.read_csv(RESULTS / "cand_exp1121b_GBDT_x0.5.csv")["share_added_vessel"]; w2 = pd.read_csv(RESULTS / "submission_M1_gbm_all_v2_W2_s0.5.csv")["share_added_vessel"]
fig, ax = plt.subplots(figsize=(4.4, 4.2)); ax.scatter(w2, tc, s=3, alpha=.4); ax.set_xlabel("W2 x0.5 prediction (submitted)"); ax.set_ylabel("GBDT x0.5 prediction"); ax.set_title(f"Test prediction corr {np.corrcoef(w2, tc)[0,1]:.3f}"); fig.tight_layout(); fig.savefig(W + "fig11_pred_corr_gbdt_vs_w2_1121b.png", dpi=130)
print("ok")
