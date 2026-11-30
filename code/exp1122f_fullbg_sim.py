"""2026-11-22 (f) FULL-window bg variant of real_bg_sim (no quiet replacement): backgrounds come from the QUIET minutes of Test windows (unlabeled input statistics only;
no predictor is trained or calibrated on Test; no LB probing). Cross-fit: Test split in halves H1/H2 by window; sim
backgrounds are built from H1 only and the adversarial AUC is measured against H2 (held out), so the AUC is not
inflated by the sim reusing the very windows it is compared to. Also reports the leaky same-window AUC and the
existing sim_val_v3c2 / sim_train_v3c2 baseline against the same H2 windows.
Ship component: same passage_shape + mixing as sim_mask.mix_mask (v2 shapes), NaN rows of the source window kept.
Output: work/gpu_mask_fbg/data.npz (train pool with masks + val_v3c2 + cleaned test) and results/exp1122f_fullbg.json
"""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import simulate
from common import DATA, RESULTS, SEED, WORK, db_to_lin, lin_to_db
from features import make_features
from sim_v3 import clean_transient
simulate.SIM_VERSION = "v2"
rng = np.random.default_rng(SEED + 1122)
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
Xt = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
n = len(Xt); perm = rng.permutation(n); H1, H2 = perm[: n // 2], perm[n // 2:]

def quiet_bg(X, rng, q=0.35):
    """replace loud minutes by random quiet minutes of the same window (keeps NaN rows)"""
    obs = np.isfinite(X).all(1)
    if obs.sum() < 4: return None
    tot = lin_to_db(db_to_lin(X[obs]).sum(1))
    thr = np.quantile(tot, q)
    qi = np.where(obs)[0][tot <= thr]
    out = X.copy()
    for i in np.where(obs)[0]:
        if tot[list(np.where(obs)[0]).index(i)] > thr:
            out[i] = X[rng.choice(qi)]
    return out

v = np.load(WORK / "vtuad_segments.npz")
P, off = v["P"].astype(np.float64), v["offsets"]
P_list = [P[off[i]:off[i + 1]] for i in range(len(off) - 1)]
train_clips = np.where(v["split"] == "train")[0]

def mix(bg_db, rng, p_zero=0.5):
    X = bg_db.copy(); obs = np.isfinite(X)
    B = db_to_lin(np.where(obs, X, -300.0)) * obs
    zero = np.zeros(X.shape, np.float32)
    if rng.random() < p_zero: return np.round(X, 1), zero, 0.0
    shape, _ = simulate.passage_shape(P_list[int(rng.choice(train_clips))], rng)
    A = shape * obs
    if A.sum() <= 0: return np.round(X, 1), zero, 0.0
    r = 10 ** rng.uniform(-2, 1); s = r / (1 + r)
    g = s * B.sum() / ((1 - s) * A.sum()); M = B + g * A
    y = float((g * A).sum() / M.sum())
    m = np.where(obs, g * A / np.maximum(M, 1e-30), 0).astype(np.float32)
    return np.where(obs, np.round(lin_to_db(M), 1), np.nan).astype(np.float32), m, y

def build(idx, reps):
    Xs, Ms, ys = [], [], []
    for _ in range(reps):
        for i in idx:
            b = Xt[i].copy() if np.isfinite(Xt[i]).all(1).sum()>=4 else None
            if b is None: continue
            X, m, y = mix(b, rng); Xs.append(X); Ms.append(m); ys.append(y)
    return np.stack(Xs), np.stack(Ms).astype(np.float16), np.array(ys, np.float32)

def auc(Fa, Fb, seed=0):
    D = pd.concat([Fa, Fb]); lab = np.r_[np.zeros(len(Fa)), np.ones(len(Fb))]; oof = np.zeros(len(D))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(D, lab):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, verbose=-1, n_jobs=2).fit(D.iloc[tr], lab[tr])
        oof[te] = m.predict_proba(D.iloc[te])[:, 1]
    return float(roc_auc_score(lab, oof))

Xs1, Ms1, ys1 = build(H1, 6)
sel = rng.choice(len(Xs1), 3000, replace=False)
F_sim = make_features(Xs1[sel].astype(np.float64)); F_h2 = make_features(Xt[H2])
res = {"n_test_h1": int(len(H1)), "n_test_h2": int(len(H2)), "sim_windows": int(len(Xs1)),
       "sim_zero_frac": float((ys1 == 0).mean()), "sim_y_mean": float(ys1.mean())}
res["auc_realbg_vs_H2_heldout"] = auc(F_sim, F_h2)
# baseline: existing sim vs the same H2 windows
old = np.load(WORK / "sim_train_v3c2.npz")["X"]; oi = rng.choice(len(old), 3000, replace=False)
F_old = make_features(old[oi].astype(np.float64))
res["auc_sim_v3c2_vs_H2"] = auc(F_old, F_h2)
# leaky reference (backgrounds from H2 itself)
Xs2, _, _ = build(H2[:500], 2)
res["auc_realbg_vs_H2_leaky_same_windows"] = auc(make_features(Xs2[:1000].astype(np.float64)), make_features(Xt[H2[:500]]))
# sanity: Test H1 vs H2 (noise floor of the AUC)
res["auc_H1_vs_H2_noisefloor"] = auc(make_features(Xt[H1]), F_h2)
print(json.dumps(res, indent=1)); (RESULTS / "exp1122f_fullbg.json").write_text(json.dumps(res, indent=1))
if res["auc_realbg_vs_H2_heldout"] < 0.70:
    XsA, MsA, ysA = build(np.arange(n), 4)   # full pool for the training data (Test inputs only, no labels)
    va = np.load(WORK / "sim_val_v3c2.npz"); vm = pd.read_csv(WORK / "sim_val_v3c2_meta.csv", dtype={"station": str})
    Xte, _ = clean_transient(test.drop(columns="ID").to_numpy(np.float32).reshape(-1, 15, 25))
    out = WORK / "gpu_mask_fbg"; out.mkdir(exist_ok=True)
    np.savez_compressed(out / "data.npz", Xtr=XsA.astype(np.float32), Mtr=MsA, ytr=ysA,
                        st_tr=np.array(["rbg"] * len(XsA)), Xva=va["X"].astype(np.float32), yva=va["y"].astype(np.float32),
                        st_va=vm["station"].to_numpy().astype(str), Xte=Xte, ids_te=test["ID"].to_numpy().astype(str))
    print("saved", XsA.shape)
