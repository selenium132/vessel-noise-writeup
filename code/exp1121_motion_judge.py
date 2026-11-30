"""2026-11-21 judge q1121a_mask_motion. Rule fixed beforehand: x0.5 and x1.0 only; worst of 4 stresses on val_v3c2 < 0.1463 and dyn75 paired CI vs MASK below 0; test-side implied RMSE (exp1120_calib identities, rho = mean of the other series' rho) < 0.1889."""
import json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd
from common import DATA, RESULTS, WORK
from features import make_features
from features_v3 import shape_features
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS
J = __import__('os').environ.get("ZV_JOBS", "jobs") + "/zindi_vessel/"
o = np.load(RESULTS / "exp1118m_oof.npz"); y, REF, HUR, MASK = o["y"], o["REF"], o["HUR"], o["MASK"]
MOT = np.load(J + "q1121a_mask_motion/run/out/pred_val.npy"); assert MOT.shape == y.shape and np.isfinite(MOT).all()
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
X, yy, m = load_pool("val_v3c2"); assert np.allclose(yy, y)
bi = m["bg"].to_numpy(); masks = stress_masks(dyn_bg[bi], jump_bg[bi], q); cl = (m["station"] + "_" + m["t0"].str[:10]).to_numpy()
T = {}
for nm, p in (("MASK", MASK), ("MOT", MOT), ("HUR", HUR), ("REF", REF)):
    for lam in (0.5, 1.0):
        r = {s: wrmse_sc(y, lam * p, masks[s]) for s in STRESS}; r["worst"] = max(r.values()); T[f"{nm}_x{lam}"] = r
ci = {f"MOT{l}_vs_MASK": paired_boot(y, l * MOT, 0.5 * MASK, masks["dyn75"], cl) for l in (0.5, 1.0)}
print("val corr", float(np.corrcoef(MASK, MOT)[0, 1]))
# test side
R = str(RESULTS) + "/"
S = {'W2x.5': 'submission_M1_gbm_all_v2_W2_s0.5.csv', 'HUR': 'submission_exp1118_hurdle_x0.5.csv', 'MASK': 'submission_exp1118m_mask_x0.5.csv', 'W2': 'submission_M1_gbm_all_v2_W2.csv', 'M2': 'submission_M2_gbm_all_plus_cells_v2.csv'}
pub = {'W2x.5': 0.809035, 'HUR': 0.808858, 'MASK': 0.801327, 'W2': 0.694937, 'M2': 0.692846}
P = pd.DataFrame({k: pd.read_csv(R + v).set_index('ID').iloc[:, 0] for k, v in S.items()})
ids = P.index; ybar = 0.115
A = (P**2).mean(); mm = P.mean(); mse = {k: (1 - pub[k])**2 for k in P}
b = (A['W2'] - A['W2x.5'] - (mse['W2'] - mse['W2x.5'])) / 2; s = mse['W2x.5'] - A['W2x.5'] + 2 * b; vy = s - ybar**2
rhos = {}
for k in P:
    B = (A[k] + s - mse[k]) / 2; rhos[k] = (B - mm[k] * ybar) / np.sqrt((A[k] - mm[k]**2) * vy)
rho_o = float(np.mean([rhos[k] for k in P]))
tmot = np.load(J + "q1121a_mask_motion/run/out/pred_test.npy"); tmask = np.load(J + "q1118m_mask/run/out/pred_test.npy")
assert len(tmot) == len(ids) and np.allclose(0.5 * tmask, P['MASK'].to_numpy(), atol=1e-5)
imp = {}
for l in (0.5, 1.0):
    p = l * tmot; a = float((p**2).mean()); mp = float(p.mean()); vp = a - mp**2
    for nm, rho in (("rho_mean_others", rho_o), ("rho_MASK", rhos['MASK'])):
        B = rho * np.sqrt(vp * vy) + mp * ybar; imp[f"MOT_x{l}_{nm}"] = float(np.sqrt(a + s - 2 * B))
imp["rhos"] = {k: float(v) for k, v in rhos.items()}; imp["test_means"] = [float(tmot.mean()), float(tmask.mean())]
imp["test_corr_MOT_MASK"] = float(np.corrcoef(tmot, tmask)[0, 1])
out = dict(T=T, ci=ci, implied=imp); (RESULTS / "exp1121_motion_judge.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
