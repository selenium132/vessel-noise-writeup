"""2026-11-27 XW x MASK zero-training blend (w in 0.3,0.5; lam 0.5 fixed). Gate: worst<0.14326, dyn75 CI vs MASK x0.5 <0."""
import json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd
from common import RESULTS, WORK
from features import make_features
from features_v3 import shape_features
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS
J = __import__('os').environ.get("ZV_JOBS", "jobs") + "/zindi_vessel/"; R = str(RESULTS) + "/"
o = np.load(RESULTS / "exp1118m_oof.npz"); y = o["y"]; g = np.load(RESULTS / "exp1121c_valpreds.npz")
XWv = pd.read_csv(WORK / "oof_exp1127h_xw.csv")["xent"].to_numpy()
V = {"XW": XWv, "MASK": o["MASK"], "AUG": np.load(J + "q1123a_aug_full/run/out/pred_val.npy"), "HUR": o["HUR"], "GBDT": g["GBDT"]}
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
X, yy, m = load_pool("val_v3c2"); assert np.allclose(yy, y)
bi = m["bg"].to_numpy(); masks = stress_masks(dyn_bg[bi], jump_bg[bi], q); cl = (m["station"] + "_" + m["t0"].str[:10]).to_numpy()
S = {'W2x.5': 'submission_M1_gbm_all_v2_W2_s0.5.csv', 'HUR': 'submission_exp1118_hurdle_x0.5.csv', 'MASK': 'submission_exp1118m_mask_x0.5.csv', 'W2': 'submission_M1_gbm_all_v2_W2.csv', 'M2': 'submission_M2_gbm_all_plus_cells_v2.csv'}
pub = {'W2x.5': 0.809035, 'HUR': 0.808858, 'MASK': 0.801327, 'W2': 0.694937, 'M2': 0.692846}
T = pd.DataFrame({k: pd.read_csv(R + v).set_index('ID').iloc[:, 0] for k, v in S.items()}); ybar = 0.115
A = (T**2).mean(); mm = T.mean(); mse = {k: (1 - pub[k])**2 for k in T}
b = (A['W2'] - A['W2x.5'] - (mse['W2'] - mse['W2x.5'])) / 2; s = mse['W2x.5'] - A['W2x.5'] + 2 * b; vy = s - ybar**2
rhos = {k: ((A[k] + s - mse[k]) / 2 - mm[k] * ybar) / np.sqrt((A[k] - mm[k]**2) * vy) for k in T}; rho_o = float(np.mean(list(rhos.values())))
gt = pd.read_csv(R + "cand_exp1121c_GBDT_x1.0.csv").set_index("ID").iloc[:, 0].reindex(T.index).to_numpy()
Tt = {"XW": 2 * pd.read_csv(R + "submission_exp1127h_xw_x0.5.csv").set_index("ID").iloc[:, 0].reindex(T.index).to_numpy(), "MASK": np.load(J + "q1118m_mask/run/out/pred_test.npy"), "AUG": np.load(J + "q1123a_aug_full/run/out/pred_test.npy"), "HUR": 2 * T["HUR"].to_numpy(), "GBDT": gt}
def implied(p):
    a = float((p**2).mean()); mp = float(p.mean()); vp = a - mp**2
    return float(np.sqrt(a + s - 2 * (rho_o * np.sqrt(vp * vy) + mp * ybar)))
def worst(p): return max(wrmse_sc(y, p, masks[k]) for k in STRESS)
C = {"mean_M_A": (("MASK", "AUG"), None), "mean_M_A_H": (("MASK", "AUG", "HUR"), None), "mean_M_A_H_G": (("MASK", "AUG", "HUR", "GBDT"), None),
     "geo_M_A": (("MASK", "AUG"), "geo"), "geo_M_A_H": (("MASK", "AUG", "HUR"), "geo")}

base = 0.5 * V["MASK"]; res = {"ref": {"MASK_x0.5_worst": worst(base), "MASK_x0.5_implied": implied(0.5 * Tt["MASK"]), "XW_x0.5_worst": worst(0.5*V["XW"]), "XW_x0.5_implied": implied(0.5*Tt["XW"])}}
for w in (0.3, 0.5):
    pv = w*V["XW"]+(1-w)*V["MASK"]; pt = w*Tt["XW"]+(1-w)*Tt["MASK"]
    res[f"XWw{w}"] = dict(worst=worst(0.5*pv), implied=implied(0.5*pt), ci=paired_boot(y, 0.5*pv, base, masks["dyn75"], cl), test_corr_mask=float(np.corrcoef(pt, Tt["MASK"])[0,1]))
print(json.dumps(res, indent=1, default=float)); (RESULTS / "exp1127i_xw_mask_blend.json").write_text(json.dumps(res, indent=1, default=float))
