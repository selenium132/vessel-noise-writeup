"""Split the gap between fig3's source (work/real_pred_oof_v2_M1_gbm_all.csv) and the submitted recipe (REF_W2 x0.5).

Run: nice -n 19 .venv/bin/python code/fig3_decompose.py
Arms (all M1 features, station-held-out folds as in evaluate.FOLDS, applied to real South African windows; nothing from Test.csv):
  A0 old pool (sim_train_v2), no weights, raw real windows            -> should equal fig3's source
  A1 old pool, no weights, real windows with clean_transient           -> effect of cleaning at application time
  A2 old pool cleaned with clean_transient, no weights, cleaned real   -> effect of cleaning in training and application
  REF_W2 (from work/real_pred_oof_v3.csv): old pool, W2 weights, cleaned real; x0.5 = submitted recipe
Writes results/fig3_decompose.csv and results/fig3_decompose.md.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import RESULTS, WORK
from evaluate import FOLDS, LGB_PARAMS, cols, load
from features import make_features
from sim_v3 import clean_transient

Ftr, ytr, mtr = load("train", True, "_v2")
cs = cols(Ftr, ["level", "temporal", "spectral", "excess"])
Xtr = np.load(WORK / "sim_train_v2.npz")["X"]
Ftr_c = make_features(clean_transient(Xtr)[0], with_cells=True)
bg = np.load(WORK / "sa_windows.npz")
st = bg["station"]
Fr_raw = make_features(bg["X"], with_cells=True)
Fr_cl = make_features(clean_transient(bg["X"])[0], with_cells=True)


def run(Ft, Fr):
    p = np.full(len(st), np.nan)
    for fold in FOLDS:
        tr = ~mtr["station"].isin(fold).to_numpy()
        m = lgb.LGBMRegressor(**LGB_PARAMS).fit(Ft.loc[tr, cs], ytr[tr])
        sel = np.isin(st, fold)
        p[sel] = np.clip(m.predict(Fr.loc[sel, cs]), 0, 1)
    return p


arms = {"A0_fig3_source": run(Ftr, Fr_raw), "A1_clean_real": run(Ftr, Fr_cl), "A2_clean_train_and_real": run(Ftr_c, Fr_cl)}
ref = pd.read_csv(WORK / "real_pred_oof_v3.csv", dtype={"station": str})
arms["REF_W2"] = ref["REF_W2"].to_numpy()
arms["REF_W2_x0.5"] = ref["REF_W2_x0.5"].to_numpy()
old = pd.read_csv(WORK / "real_pred_oof_v2_M1_gbm_all.csv", dtype={"station": str})
t = pd.DataFrame({k: pd.Series(v).groupby(st).mean() for k, v in arms.items()})
t["fig3_csv"] = old.groupby("station")["pred"].mean()
t.to_csv(RESULTS / "fig3_decompose.csv")
corr = float(np.corrcoef(arms["A0_fig3_source"], old["pred"].to_numpy())[0, 1])
L = ["# Fig 3 source vs submitted recipe: station means of predicted share (real windows, station-held-out)", "",
     f"A0 vs the saved fig3 source: window-level correlation {corr:.4f}.", "",
     "| station | " + " | ".join(t.columns) + " |", "|---|" + "---:|" * len(t.columns)]
for s, r in t.iterrows():
    L.append(f"| {s} | " + " | ".join(f"{v:.3f}" for v in r) + " |")
m = t.mean()
L.append("| mean over stations | " + " | ".join(f"{v:.3f}" for v in m) + " |")
(RESULTS / "fig3_decompose.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
