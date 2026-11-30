"""2026-11-18 gate for B_hurdle x0.5 (found in code/exp1118_axes.py; 4 looks = 2 model axes x 2 scales, stated in NOTES).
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
vals = {}
for vk in ("val_v3c2", "val_v3c1"):
    X, y, m = pools[vk]; bi = m["bg"].to_numpy()
    vals[vk] = dict(y=y, m=m, masks=stress_masks(dyn_bg[bi], jump_bg[bi], q), Fref=make_features(clean_transient(X)[0]),
                    clusters=(m["station"] + "_" + m["t0"].str[:10]).to_numpy())
pr = {vk: {"REF": np.full(len(V["y"]), np.nan), "CAND": np.full(len(V["y"]), np.nan)} for vk, V in vals.items()}
for fold in FOLDS:
    tr = ~np.isin(mo["station"].to_numpy(), fold)
    w = w1(yo[tr]) * np.where(dyn_old[mo["bg"].to_numpy()[tr]] > q50, 3.0, 1.0)
    ref = lgb.LGBMRegressor(**LGB_PARAMS).fit(Fold.loc[tr, cs_old], yo[tr], sample_weight=w / w.mean())
    trc = ~np.isin(st, fold)
    cand = hurdle(Ft.loc[trc, m1], yt[trc], w1(yt[trc]), None)
    for vk, V in vals.items():
        va = V["m"]["station"].isin(fold).to_numpy()
        if va.any():
            pr[vk]["REF"][va] = np.clip(ref.predict(V["Fref"].loc[va, cs_old]), 0, 1)
            pr[vk]["CAND"][va] = cand(F[vk].loc[va, m1])
    print("fold", fold, round(time.time() - t0), flush=True)
T = {}
for vk, V in vals.items():
    T[vk] = {}
    for nm in ("REF", "CAND"):
        for lam in (0.5, 1.0):
            p = lam * pr[vk][nm]; r = {s: wrmse_sc(V["y"], p, V["masks"][s]) for s in STRESS}; r["worst"] = max(r.values())
            T[vk][f"{nm}_x{lam}"] = r
V = vals["val_v3c2"]; c, r = 0.5 * pr["val_v3c2"]["CAND"], 0.5 * pr["val_v3c2"]["REF"]
ci = {s: paired_boot(V["y"], c, r, V["masks"][s], V["clusters"]) for s in STRESS}
rule = {"a_worst_below_ref": T["val_v3c2"]["CAND_x0.5"]["worst"] < T["val_v3c2"]["REF_x0.5"]["worst"],
        "b_ci_dyn75_below_0": ci["dyn75"][1] < 0,
        "c_secondary_below_ref": T["val_v3c1"]["CAND_x0.5"]["worst"] < T["val_v3c1"]["REF_x0.5"]["worst"]}
passed = all(bool(v) for v in rule.values())
keep, cl = V["masks"]["dyn75"], V["clusters"]; a, b = [], []
for k in np.unique(cl[keep]):
    sel = keep & (cl == k)
    if sel.sum() >= 3:
        a.append(float(np.sqrt(np.mean((V["y"][sel] - c[sel]) ** 2)))); b.append(float(np.sqrt(np.mean((V["y"][sel] - r[sel]) ** 2))))
sha = ""; sub_path = RESULTS / "submission_exp1118_hurdle_x0.5.csv"
if passed:
    full = hurdle(Ft[m1], yt, w1(yt), None)
    test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
    Xt = test.drop(columns="ID").to_numpy(np.float32).reshape(-1, 15, 25)
    pt = 0.5 * full(feats(Xt, False)[m1])
    sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str})
    sub = sample[["ID"]].merge(pd.DataFrame({"ID": test["ID"], "share_added_vessel": pt, "score_added_vessel": pt}), on="ID", how="left")
    assert len(sub) == 1500 and np.isfinite(sub.iloc[:, 1:].to_numpy()).all()
    sub.to_csv(sub_path, index=False); sha = hashlib.sha256(sub_path.read_bytes()).hexdigest()
    print("test pred mean", round(float(pt.mean()), 4))
ev = {"kind": "paired", "metric": "rmse", "direction": "min", "candidate": "hurdle(P(y>0)xE[y|y>0]) x0.5", "baseline": "REF_W2 x0.5 (submitted jBeLTUs5)",
      "candidate_scores": a, "baseline_scores": b, "artifact_sha256": sha, "local_score": float(T["val_v3c2"]["CAND_x0.5"]["worst"]),
      "note": "per-(station,day) cluster RMSE on val_v3c2 dyn75 windows; station-held-out; same construction as exp126_gate_eval.json"}
(RESULTS / "exp1118_gate_eval.json").write_text(json.dumps(ev, indent=1))
(RESULTS / "exp1118_gate.json").write_text(json.dumps(dict(rule={k: bool(v) for k, v in rule.items()}, passed=passed, ci=ci, tables=T, sha=sha, runtime_s=round(time.time() - t0)), indent=1))
print(json.dumps(dict(rule={k: bool(v) for k, v in rule.items()}, ci=ci, T=T, n_clusters=len(a), sha=sha), indent=1))
