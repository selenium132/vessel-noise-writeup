"""2026-11-18 sprint: two candidates on axes not yet tried (model class, target structure), paired against the
submitted recipe (REF_W2_x0.5 in work/oof_v3.csv, same validation order). Rule fixed before the run:
worst case over 4 stresses (pi 0.65, primary val_v3c2) below the reference's AND dyn75 paired (station,day)
bootstrap upper bound < 0. A: ExtraTrees (model class). B: hurdle = P(y>0) classifier x conditional regressor
(target structure). Pool: train_v3c2 + train_v3k2, W1 weights, M1 features, station-held-out folds as robust_v3.
Run: nice -n 19 .venv/bin/python code/exp1118_axes.py  (from products/zindi_vessel_noise_2026/)"""
import json, time, sys
sys.path.insert(0, "code")
import lightgbm as lgb, numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from common import RESULTS, WORK
from evaluate import FOLDS, LGB_PARAMS, cols
from features import make_features
from features_v3 import shape_features
from robust_v3 import (feats, load_pool, stress_masks, wrmse_sc, paired_boot, PI, STRESS, M1_GROUPS)

t0 = time.time()
bgc = np.load(WORK / "sa_windows_clean.npz")
Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
pools = {k: load_pool(k) for k in ["train_v3c2", "train_v3k2", "val_v3c2"]}
F = {k: feats(v[0], False) for k, v in pools.items()}
print("features", round(time.time() - t0), flush=True)
m1 = cols(F["val_v3c2"], M1_GROUPS)
Xv, yv, mv = pools["val_v3c2"]
masks = stress_masks(dyn_bg[mv["bg"].to_numpy()], jump_bg[mv["bg"].to_numpy()], q)
clusters = (mv["station"] + "_" + mv["t0"].str[:10]).to_numpy()
Ft = pd.concat([F["train_v3c2"], F["train_v3k2"]], ignore_index=True)
yt = np.concatenate([pools["train_v3c2"][1], pools["train_v3k2"][1]])
st = np.concatenate([pools["train_v3c2"][2]["station"].to_numpy(), pools["train_v3k2"][2]["station"].to_numpy()])
def w1(y):
    w = np.ones(len(y)); z = y == 0
    w[z] = PI / z.sum(); w[~z] = (1 - PI) / (~z).sum(); return w / w.mean()
P = {"A_extratrees": np.full(len(yv), np.nan), "B_hurdle": np.full(len(yv), np.nan)}
for fold in FOLDS:
    tr = ~np.isin(st, fold); va = mv["station"].isin(fold).to_numpy()
    if not va.any(): continue
    w = w1(yt[tr]); Xtr = Ft.loc[tr, m1]; Xva = F["val_v3c2"].loc[va, m1]
    et = ExtraTreesRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5, n_jobs=2, random_state=0).fit(Xtr, yt[tr], sample_weight=w)
    P["A_extratrees"][va] = np.clip(et.predict(Xva), 0, 1)
    pos = yt[tr] > 0
    clf = lgb.LGBMClassifier(**{k: v for k, v in LGB_PARAMS.items() if k != "objective"}).fit(Xtr, pos.astype(int), sample_weight=w)
    reg = lgb.LGBMRegressor(**LGB_PARAMS).fit(Xtr[pos], yt[tr][pos])
    P["B_hurdle"][va] = np.clip(clf.predict_proba(Xva)[:, 1] * reg.predict(Xva), 0, 1)
    print("fold", fold, round(time.time() - t0), flush=True)
oof = pd.read_csv(WORK / "oof_v3.csv", dtype={"station": str})
assert len(oof) == len(yv) and np.allclose(oof["y"], yv) and (oof["station"].to_numpy() == mv["station"].to_numpy()).all()
ref = oof["REF_W2_x0.5"].to_numpy()
out = {"q": q, "ref_worst": max(wrmse_sc(yv, ref, masks[s]) for s in STRESS), "cands": {}}
paired = {}
for name, p0 in P.items():
    for lam in (1.0, 0.5):
        p = lam * p0; key = f"{name}_x{lam}"
        r = {s: wrmse_sc(yv, p, masks[s]) for s in STRESS}; r["worst"] = max(r.values())
        r["ci_dyn75"] = paired_boot(yv, p, ref, masks["dyn75"], clusters, n=1000)
        out["cands"][key] = r
        # paired per-(station,day) cluster RMSE for eval.json
        d = pd.DataFrame({"c": clusters, "k": masks["dyn75"], "e": (yv - p) ** 2, "e0": (yv - ref) ** 2, "z": yv == 0})
        paired[key] = d
        print(key, {k: (round(v, 4) if not isinstance(v, list) else [round(x, 4) for x in v]) for k, v in r.items()}, flush=True)
out["ref_by_stress"] = {s: wrmse_sc(yv, ref, masks[s]) for s in STRESS}
(RESULTS / "exp1118_axes.json").write_text(json.dumps(out, indent=1))
print("ref", out["ref_worst"], "runtime", round(time.time() - t0))
