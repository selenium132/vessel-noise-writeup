"""Three figures for writeup/diagnosis_draft_1122.md (new names, numbers read from results/*.json|csv; Test.csv = unlabeled inputs only)."""
import json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import RESULTS
W = "writeup/"
adv = json.load(open(RESULTS / "exp1121c_adv_blend.json")); rb = json.load(open(RESULTS / "exp1122e_realbg.json"))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
t = adv["top5"]; ax[0].barh(list(t)[::-1], list(t.values())[::-1]); ax[0].set_xlabel("gain share, simulated vs Test classifier (AUC %.3f)" % adv["auc"])
k = ["sim v3c2\nvs Test H2", "quiet-bg sim\nvs Test H2", "Test H1\nvs H2"]; v = [rb["auc_sim_v3c2_vs_H2"], rb["auc_realbg_vs_H2_heldout"], rb["auc_H1_vs_H2_noisefloor"]]
ax[1].bar(k, v); ax[1].axhline(0.5, ls=":", c="k"); ax[1].set_ylabel("adversarial AUC (5-fold)"); ax[1].set_ylim(0.4, 1)
fig.tight_layout(); fig.savefig(W + "fig12_adversarial_1122.png", dpi=150); plt.close(fig)
S = pd.read_csv(RESULTS / "exp1122d_strata.csv"); S = S[S.stratum.isin(["all", "missing>0", "missing=0", "peak_top10", "peak_bot10", "energy_low10", "energy_top10", "y==0", "y>0.3"])]
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.barh(S.stratum[::-1], S.bias[::-1]); ax.axvline(0, c="k", lw=.8)
ax.set_xlabel("mean (prediction - label) on 3,000 simulated validation windows"); fig.tight_layout(); fig.savefig(W + "fig13_strata_bias_1122.png", dpi=150); plt.close(fig)
b = json.load(open(RESULTS / "exp1122d_strata.json"))["baseline"]["0.3"]["val_wrmse"]
p = json.load(open(RESULTS / "exp1121b_phys_gbdt.json"))["val_worst_table"]; n = json.load(open(RESULTS / "exp1122c_nmf_gbdt.json"))["val_worst_table"]
lab = ["Non-learned\nbaseline", "Physics+GBDT\nx0.5", "NMF+GBDT\nx0.5", "Mask CNN\nx0.5"]
val = [b, p["GBDT_x0.5"]["worst"], n["GBDT_x0.5"]["worst"], p["MASK_x0.5"]["worst"]]
fig, ax = plt.subplots(figsize=(6.4, 3.6)); ax.bar(lab, val); ax.axhline(0.1463, ls="--", c="k"); ax.set_ylabel("worst-of-4-stress weighted RMSE (lower is better)")
fig.tight_layout(); fig.savefig(W + "fig14_models_vs_baseline_1122.png", dpi=150); print("ok", val)
