"""Week 4 check of the 10/25 morning lead (results/shape_vs_background.md: v1 passages, W2 weights, output x 0.6
scored 0.174 at pi 0.65 / dyn75 on the old validation, interval overlapping the submitted recipe).
Re-scored here on the cleaned validation of code/robust_v3.py with the same paired cluster bootstrap, for
3 LightGBM seeds. Run: nice -n 19 .venv/bin/python code/robust_v3d.py -> results/robust_v3d.md
"""
import numpy as np, pandas as pd, lightgbm as lgb
from common import RESULTS, SEED, WORK
from evaluate import FOLDS, LGB_PARAMS, cols
from features import make_features
from features_v3 import shape_features
from robust_v3 import PI, STRESS, load_pool, paired_boot, stress_masks, wrmse_sc
from sim_v3 import clean_transient

bgc = np.load(WORK / "sa_windows_clean.npz")
dyn = make_features(bgc["X"])["temporal_tot_sd"].to_numpy(); jump = shape_features(bgc["X"])["shape_absdiff_med"].to_numpy()
q = {"dyn50": np.quantile(dyn, .5), "dyn75": np.quantile(dyn, .75), "jump75": np.quantile(jump, .75)}
Xt, yt, mt = load_pool("train_v3c1"); Xv, yv, mv = load_pool("val_v3c2")
Ft, Fv = make_features(clean_transient(Xt)[0]), make_features(clean_transient(Xv)[0])
cs = cols(Ft, ["level", "temporal", "spectral", "excess"])
masks = stress_masks(dyn[mv["bg"].to_numpy()], jump[mv["bg"].to_numpy()], q)
clusters = (mv["station"] + "_" + mv["t0"].str[:10]).to_numpy()
ref = pd.read_csv(WORK / "oof_v3.csv")["REF_W2_x0.5"].to_numpy()
st = mt["station"].to_numpy(); bt = mt["bg"].to_numpy()
L = ["# v1 + W2 + output x 0.6 on the cleaned validation (3 seeds)", "",
     "| seed | lambda | " + " | ".join(STRESS) + " | worst | paired diff vs W2 x 0.5 at dyn75 (95 %) |", "|---|---|" + "---:|" * 5 + "---|"]
for k in range(3):
    p = np.full(len(yv), np.nan)
    for fold in FOLDS:
        tr = ~np.isin(st, fold); y = yt[tr]; z = y == 0
        w = np.ones(len(y)); w[z] = PI / z.sum(); w[~z] = (1 - PI) / (~z).sum()
        w = w * np.where(dyn[bt[tr]] > q["dyn50"], 3.0, 1.0); w /= w.mean()
        m = lgb.LGBMRegressor(**dict(LGB_PARAMS, random_state=SEED + k)).fit(Ft.loc[tr, cs], y, sample_weight=w)
        va = mv["station"].isin(fold).to_numpy(); p[va] = np.clip(m.predict(Fv.loc[va, cs]), 0, 1)
    for lam in (0.5, 0.6, 1.0):
        r = {s: wrmse_sc(yv, lam * p, masks[s]) for s in STRESS}
        ci = paired_boot(yv, lam * p, ref, masks["dyn75"], clusters, n=1000)
        L.append(f"| {SEED + k} | {lam} | " + " | ".join(f"{r[s]:.3f}" for s in STRESS) + f" | {max(r.values()):.3f} | {ci[0]:+.3f} to {ci[1]:+.3f} |")
    print(L[-3:], flush=True)
L += ["", f"Reference W2 x 0.5 (submitted recipe, v2 passages) on the same validation: worst 0.180."]
(RESULTS / "robust_v3d.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
