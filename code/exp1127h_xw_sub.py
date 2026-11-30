"""2026-11-27 exp1127d: LightGBM objective/capacity axis (xentropy, shallow, deep) on the 0.809 recipe; Test not read. (derived from exp1127c)\n2026-11-27 (spectral-shape smoothing along the frequency axis; copy of exp1126k with new transforms). Original: 2026-11-26 14:30 three unmeasured post-processing candidates on the 0.809 recipe (REF_W2: old pool sim_train_v2, W2 weights, M1 features, output x0.5), same 5 station folds, same val_v3c2 / val_v3c1.
A: minute-axis moving median of the dB cube (k=3,5) before features, train and val alike. B: per-window per-band floor (p10) subtraction in dB (window-internal; Test has no file context).
C: output aggregation: power vs amplitude space (p^0.5 / p^2 at lam 0.5 fixed, also sqrt-mean blends) and clip bounds (upper 0.4/0.6, lower 0.02/0.05). Transforms fixed before the run; Test not read.
Gate (robust_v3 rule): worst < ref worst, dyn75 paired CI of (cand - ref) < 0, secondary val_v3c1 worst < ref."""
import json, sys, time
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from common import RESULTS, WORK
from evaluate import FOLDS, LGB_PARAMS, cols
from features import make_features
from features_v3 import shape_features
from sim_v3 import clean_transient
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS, PI
t0 = time.time()
G = ["level", "temporal", "spectral", "excess"]
def medfilt(X, k):
    h = k // 2; Xp = np.pad(X, ((0, 0), (h, h), (0, 0)), constant_values=np.nan)
    S = np.stack([Xp[:, i:i + X.shape[1]] for i in range(k)], 0)
    out = np.nanmedian(S, axis=0); out[~np.isfinite(X)] = np.nan; return out
def p10(X): return np.nanquantile(X, 0.1, axis=1)
def fmed(X, k):
    h = k // 2; Xp = np.pad(X, ((0, 0), (0, 0), (h, h)), mode="edge")
    S = np.stack([Xp[:, :, i:i + X.shape[2]] for i in range(k)], 0)
    out = np.nanmedian(S, axis=0); out[~np.isfinite(X)] = np.nan; return out
def fmean3(X):
    Xp = np.pad(X, ((0, 0), (0, 0), (1, 1)), mode="edge")
    out = (Xp[:, :, :-2] + 2 * Xp[:, :, 1:-1] + Xp[:, :, 2:]) / 4; out[~np.isfinite(X)] = np.nan; return out
def tA3(X): return fmed(X, 3)
def tA5(X): return fmed(X, 5)
def tB(X): return fmean3(X)

def bandcorr(X, nb=8):
    """inter-band correlation features on the dB cube (N,T,F); window-internal fixed transform."""
    N, T, Fq = X.shape; e = np.linspace(0, Fq, nb + 1).astype(int)
    B = np.stack([np.nanmean(X[:, :, e[i]:e[i + 1]], axis=2) for i in range(nb)], 2)  # N,T,nb
    out = np.full((N, 5), np.nan)
    for n in range(N):
        b = B[n]; ok = np.isfinite(b).all(1)
        if ok.sum() < 5: continue
        b = b[ok]; d = np.diff(b, axis=1)
        out[n, 0] = np.median(b.std(1)); out[n, 1] = np.median(d.std(1))
        z = b - b.mean(0); sd = z.std(0)
        if (sd > 1e-9).all():
            C = (z.T @ z) / len(z) / np.outer(sd, sd)
            adj = np.diag(C, 1); out[n, 2] = adj.mean(); out[n, 3] = adj.min()
            out[n, 4] = C[np.triu_indices(nb, 2)].mean()
    return pd.DataFrame(out, columns=["spectral_bc_sdband", "spectral_bc_sddiff", "spectral_bc_adjcorr", "spectral_bc_adjmin", "spectral_bc_farcorr"])
GB = None
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
old = load_pool("train_v2"); Xo, yo, mo = old
GB = np.nanmean(p10(Xo), axis=0)
dyn_old = make_features(np.load(WORK / "sa_windows.npz")["X"])["temporal_tot_sd"].to_numpy(); q50 = np.quantile(dyn_old, .5)
V = {}
for vk in ["val_v3c2", "val_v3c1"]:
    X, y, m = load_pool(vk); bi = m["bg"].to_numpy()
    V[vk] = dict(X=clean_transient(X)[0], y=y, m=m, masks=stress_masks(dyn_bg[bi], jump_bg[bi], q), cl=(m["station"] + "_" + m["t0"].str[:10]).to_numpy())
st = mo["station"].to_numpy(); bgo = mo["bg"].to_numpy()
def w1(y):
    w = np.ones(len(y)); z = y == 0; w[z] = PI / z.sum(); w[~z] = (1 - PI) / (~z).sum(); return w / w.mean()
FEATS = {}
def fit_pred(params, hi=1.0):
    if not FEATS:
        FEATS["Ft"] = make_features(Xo); FEATS["Fv"] = {vk: make_features(v["X"]) for vk, v in V.items()}
    Ft, Fv = FEATS["Ft"], FEATS["Fv"]; cs = cols(Ft, G)
    out = {vk: np.full(len(v["y"]), np.nan) for vk, v in V.items()}
    for fold in FOLDS:
        tr = ~np.isin(st, fold)
        w = w1(yo[tr]) * np.where(dyn_old[bgo[tr]] > q50, 3.0, 1.0) * np.where(yo[tr] >= 0.5, hi, 1.0); w /= w.mean()
        mdl = lgb.LGBMRegressor(**params).fit(Ft.loc[tr, cs], yo[tr], sample_weight=w)
        for vk, v in V.items():
            va = v["m"]["station"].isin(fold).to_numpy()
            if va.any(): out[vk][va] = np.clip(mdl.predict(Fv[vk].loc[va, cs]), 0, 1)
    return out
def score(vk, p):
    v = V[vk]; r = {s: wrmse_sc(v["y"], p, v["masks"][s]) for s in STRESS}; r["worst"] = max(r.values()); return r
import hashlib
from common import DATA
PX = dict(LGB_PARAMS, objective="cross_entropy")
P = {"REF": fit_pred(LGB_PARAMS), "XENT": fit_pred(PX, hi=3.0)}
v = V["val_v3c2"]; pr = 0.5 * P["REF"]["val_v3c2"]; pc = 0.5 * P["XENT"]["val_v3c2"]
assert np.abs(pr - pd.read_csv(WORK / "oof_v3.csv")["REF_W2_x0.5"].to_numpy()).max() == 0.0
blk = v["cl"]; y = v["y"]; A, B = [], []
for b in np.unique(blk):
    s = blk == b
    if s.sum() >= 3: A.append(float(np.sqrt(np.mean((y[s] - pc[s]) ** 2)))); B.append(float(np.sqrt(np.mean((y[s] - pr[s]) ** 2))))
A, B = np.array(A), np.array(B); dd = A - B
blk_res = dict(n=len(dd), mean_cand=float(A.mean()), mean_base=float(B.mean()), mean_diff=float(dd.mean()), z=float(dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd)))))
Wf = wrmse_sc
pd.DataFrame({"y": y, "ref": pr, "xent": pc}).to_csv(WORK / "oof_exp1127h_xw.csv", index=False)
# full fit on whole pool, Test predict (fixed per-window features only; nothing fitted on Test)
Ft = FEATS["Ft"]; cs = cols(Ft, G)
w = w1(yo) * np.where(dyn_old[bgo] > q50, 3.0, 1.0) * np.where(yo >= 0.5, 3.0, 1.0); w /= w.mean()
mdl = lgb.LGBMRegressor(**PX).fit(Ft[cs], yo, sample_weight=w)
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}); sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str})
X = make_features(test.drop(columns="ID").to_numpy(np.float32).reshape(-1, 15, 25), with_cells=True)
p = 0.5 * np.clip(mdl.predict(X[cs]), 0, 1)
ref_sub = pd.read_csv(RESULTS / "submission_M1_gbm_all_v2_W2_s0.5.csv", dtype={"ID": str})
sub = sample[["ID"]].merge(pd.DataFrame({"ID": test["ID"], "share_added_vessel": p, "score_added_vessel": p}), on="ID", how="left")
assert len(sub) == 1500 and np.isfinite(sub.iloc[:, 1:].to_numpy()).all() and ((sub.iloc[:, 1:] >= 0) & (sub.iloc[:, 1:] <= 1)).all().all()
out = RESULTS / "submission_exp1127h_xw_x0.5.csv"; sub.to_csv(out, index=False)
rp = ref_sub.set_index("ID").loc[sub["ID"], "share_added_vessel"].to_numpy()
res = dict(blocks=blk_res, A_scores=A.tolist(), B_scores=B.tolist(), sha=hashlib.sha256(open(out, "rb").read()).hexdigest(),
  test_mean_xent=float(p.mean()), test_mean_ref=float(rp.mean()), test_corr=float(np.corrcoef(p, rp)[0, 1]), test_max_xent=float(p.max()), test_max_ref=float(rp.max()),
  val_mean_xent=float(pc.mean()), val_mean_ref=float(pr.mean()), val_ymean=float(y.mean()),
  wr_all=dict(ref=Wf(y, pr, np.ones(len(y), bool)), xent=Wf(y, pc, np.ones(len(y), bool))))
(RESULTS / "exp1127h_xw_pair.json").write_text(json.dumps(res, indent=1, default=float)); print({k: v for k, v in res.items() if k not in ("A_scores", "B_scores")})
