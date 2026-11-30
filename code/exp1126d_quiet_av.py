"""2026-11-26: (a) Test file/ID order: is there window-to-window continuity? (b) top-10 adversarial features (band x quantile) real SA no-ship vs Test.
(c) quiet-subset adversarial AUC: windows selected by own-distribution window median level (lowest q) in both classes.
Test is the comparison class only (fixed per-window features); no predictor is fit or calibrated on it."""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import DATA, RESULTS, WORK, SEED, TEST_BAND_LABELS
rng = np.random.default_rng(SEED + 1126 + 4)
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}); ids = test.ID.to_numpy()
Xt = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
out = {}
# (a) continuity
wl = np.nanmedian(Xt.reshape(len(Xt), -1), 1)
def lag1(v): v = v[np.isfinite(v)]; return float(np.corrcoef(v[:-1], v[1:])[0, 1])
o = np.argsort(ids)
out["lag1_corr_window_level_file_order"] = round(lag1(wl), 4)
out["lag1_corr_window_level_id_sorted"] = round(lag1(wl[o]), 4)
out["lag1_corr_shuffled"] = round(lag1(wl[rng.permutation(len(wl))]), 4)
# edge continuity: last minute of window i vs first minute of window j (nearest neighbour vs median pair distance, all-observed windows)
full = np.isfinite(Xt).all(2).all(1); F = Xt[full]
last, first = F[:, -1, :], F[:, 0, :]
d_adj = np.linalg.norm(last[:-1] - first[1:], axis=1)           # file-order neighbour
sub = rng.choice(len(F), min(len(F), 1500), replace=False)
D = np.linalg.norm(last[sub, None, :] - first[None, sub, :], axis=2); np.fill_diagonal(D, np.inf)
out["edge_dist_file_order_median"] = round(float(np.median(d_adj)), 2)
out["edge_dist_random_pair_median"] = round(float(np.median(D[np.isfinite(D)])), 2)
out["edge_dist_best_match_median"] = round(float(np.median(D.min(1))), 2)
out["n_windows_full_obs"] = int(full.sum()); out["n_test"] = int(len(Xt))
# (b),(c)
sa = np.load(WORK / "sa_windows.npz", allow_pickle=True); XS = sa["X"].astype(np.float64); rec = sa["recorder"]
ok = np.isfinite(XS).all(2).sum(1) >= 13; XS, rec = XS[ok], rec[ok]
XT = Xt[np.isfinite(Xt).all(2).sum(1) >= 13]
def feats(X, names=False):
    q = lambda p: np.nanquantile(X, p, axis=1)
    parts = [("med", np.nanmedian(X, 1)), ("p25", q(.25)), ("p75", q(.75)), ("p90", q(.9)), ("p98", q(.98)), ("sd", np.nanstd(X, 1))]
    F = np.concatenate([p[1] for p in parts], 1)
    return F, [f"{n}_{b}Hz" for n, _ in parts for b in TEST_BAND_LABELS]
def av(XA, XB, ra, topk=0):
    n = min(len(XA), len(XB)); XA = XA[rng.choice(len(XA), n, replace=False)]; ra = None if ra is None else None
    return n
def run(XA, ga, XB, topk=0):
    n = min(len(XA), len(XB)); ia = rng.choice(len(XA), n, replace=False); ib = rng.choice(len(XB), n, replace=False)
    A, B = XA[ia], XB[ib]; g = np.r_[pd.factorize(ga[ia])[0], 1000 + np.arange(n)]
    F, nm = feats(np.concatenate([A, B])); F = np.nan_to_num(F, nan=0, posinf=0, neginf=0)
    y = np.r_[np.zeros(n), np.ones(n)]; oof = np.zeros(len(y)); gain = np.zeros(F.shape[1])
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(F, y, g):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=4, importance_type="gain").fit(F[tr], y[tr])
        oof[te] = m.predict_proba(F[te])[:, 1]; gain += m.feature_importances_
    auc = round(float(roc_auc_score(y, oof)), 4)
    top = [(nm[i], round(float(gain[i] / gain.sum()), 4)) for i in np.argsort(-gain)[:topk]]
    # single-feature AUC (sign-free) for the same top list
    sf = {nm[i]: round(float(max(roc_auc_score(y, F[:, i]), 1 - roc_auc_score(y, F[:, i]))), 3) for i in np.argsort(-gain)[:topk]}
    return n, auc, top, sf
n, auc, top, sf = run(XS, rec, XT, 10)
out["all"] = {"n_per_class": n, "auc": auc, "top10_gain_share": top, "top10_single_feature_auc": sf}
lvS = np.nanmedian(XS.reshape(len(XS), -1), 1); lvT = np.nanmedian(XT.reshape(len(XT), -1), 1)
out["level_median_dB_SA_vs_Test"] = [round(float(np.median(lvS)), 1), round(float(np.median(lvT)), 1)]
out["quiet"] = {}
for frac in [0.5, 0.25, 0.1]:
    a = lvS <= np.quantile(lvS, frac); b = lvT <= np.quantile(lvT, frac)
    n, auc, top, _ = run(XS[a], rec[a], XT[b], 3)
    out["quiet"][str(frac)] = {"n_per_class": n, "auc": auc, "top3": top}; print(frac, n, auc, flush=True)
print(json.dumps(out, indent=1)); (RESULTS / "exp1126d_quiet_av.json").write_text(json.dumps(out, indent=1))
