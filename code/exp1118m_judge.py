"""(q1118m_mask judge; derived from exp1118_gate.py) 2026-11-18 gate for B_hurdle x0.5 (found in code/exp1118_axes.py; 4 looks = 2 model axes x 2 scales, stated in NOTES).
Candidate: hurdle = LGBM P(y>0) (W1 weights) x LGBM E[y | y>0], M1 features, pool train_v3c2 + train_v3k2, output x0.5.
Reference: submitted recipe REF_W2 x0.5 refitted per fold as in exp126_gate.py. Rule as row 1172: worst below ref on
val_v3c2, dyn75 paired (station,day) bootstrap upper bound < 0, worst below ref on val_v3c1. Writes
results/exp1118_gate.json/.md, results/exp1118_gate_eval.json; if rule passes writes results/submission_exp1118_hurdle_x0.5.csv."""
import hashlib, json, sys, time
sys.path.insert(0, "code")
import lightgbm as lgb, numpy as np, pandas as pd
from common import DATA, RESULTS, WORK
from evaluate import FOLDS, LGB_PARAMS, cols
from features import make_features
from features_v3 import shape_features
from robust_v3 import feats, load_pool, stress_masks, wrmse_sc, paired_boot, PI, STRESS, M1_GROUPS
from sim_v3 import clean_transient

t0 = time.time()
bgc = np.load(WORK / "sa_windows_clean.npz")
Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
pools = {k: load_pool(k) for k in ["train_v3c2", "train_v3k2", "val_v3c2", "val_v3c1"]}
F = {k: feats(v[0], False) for k, v in pools.items()}
old = load_pool("train_v2"); Fold = make_features(old[0]); yo, mo = old[1], old[2]
dyn_old = make_features(np.load(WORK / "sa_windows.npz")["X"])["temporal_tot_sd"].to_numpy(); q50 = np.quantile(dyn_old, .5)
m1 = cols(F["val_v3c2"], M1_GROUPS); cs_old = cols(Fold, M1_GROUPS)
Ft = pd.concat([F["train_v3c2"], F["train_v3k2"]], ignore_index=True)
yt = np.concatenate([pools["train_v3c2"][1], pools["train_v3k2"][1]])
st = np.concatenate([pools[k][2]["station"].to_numpy() for k in ("train_v3c2", "train_v3k2")])
def w1(y):
    w = np.ones(len(y)); z = y == 0; w[z] = PI / z.sum(); w[~z] = (1 - PI) / (~z).sum(); return w / w.mean()
def hurdle(X, y, w, Xp):
    pos = y > 0
    clf = lgb.LGBMClassifier(**{k: v for k, v in LGB_PARAMS.items() if k != "objective"}).fit(X, pos.astype(int), sample_weight=w)
    reg = lgb.LGBMRegressor(**LGB_PARAMS).fit(X[pos], y[pos])
    return lambda Z: np.clip(clf.predict_proba(Z)[:, 1] * reg.predict(Z), 0, 1)

MASK = np.load(__import__('os').environ.get("ZV_JOBS", "jobs") + "/zindi_vessel/q1118m_mask/run/out/pred_val.npy")
vk = "val_v3c2"
X, y, m = pools[vk]; bi = m["bg"].to_numpy(); assert len(MASK) == len(y) and np.isfinite(MASK).all()
masks = stress_masks(dyn_bg[bi], jump_bg[bi], q); Fref = make_features(clean_transient(X)[0]); cl = (m["station"] + "_" + m["t0"].str[:10]).to_numpy()
REF = np.full(len(y), np.nan); HUR = np.full(len(y), np.nan)
for fold in FOLDS:
    tr = ~np.isin(mo["station"].to_numpy(), fold)
    w = w1(yo[tr]) * np.where(dyn_old[mo["bg"].to_numpy()[tr]] > q50, 3.0, 1.0)
    ref = lgb.LGBMRegressor(**LGB_PARAMS).fit(Fold.loc[tr, cs_old], yo[tr], sample_weight=w / w.mean())
    trc = ~np.isin(st, fold); va = m["station"].isin(fold).to_numpy()
    cand = hurdle(Ft.loc[trc, m1], yt[trc], w1(yt[trc]), None)
    REF[va] = np.clip(ref.predict(Fref.loc[va, cs_old]), 0, 1); HUR[va] = cand(F[vk].loc[va, m1])
    print("fold", fold, round(time.time() - t0), flush=True)
np.savez(RESULTS / "exp1118m_oof.npz", REF=REF, HUR=HUR, MASK=MASK, y=y)
out = {}
for nm, p in (("REF", REF), ("HUR", HUR), ("MASK", MASK)):
    for lam in (0.5, 1.0):
        r = {s: wrmse_sc(y, lam * p, masks[s]) for s in STRESS}; r["worst"] = max(r.values()); out[f"{nm}_x{lam}"] = r
ci = {}
for lam in (0.5, 1.0):
    for base in ("REF", "HUR"):
        b = {"REF": REF, "HUR": HUR}[base]
        ci[f"MASK_x{lam}_vs_{base}_x0.5"] = {s: paired_boot(y, lam * MASK, 0.5 * b, masks[s], cl) for s in STRESS}
print(json.dumps(dict(T=out, ci=ci), indent=1))
(RESULTS / "exp1118m_judge.json").write_text(json.dumps(dict(T=out, ci=ci), indent=1))
