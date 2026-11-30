"""2026-11-23 (d): Train-side SA raw background + ship mix, vs Test windows. Fixed per-window transforms applied identically to both classes
(no fit/calibration/pseudo-label on Test; Test only as the comparison class of the adversarial classifier; no LB probing).
Variants: none / detilt (remove each window's own linear band tilt) / detilt+level (also minus window median) / clip(median+k dB per minute-band).
Reports AUC (5-fold, distinct windows, no duplication) and the top feature gaps. Output results/exp1123d_fixed_tf.json"""
import sys, json
sys.path.insert(0, "code")
src = open("code/exp1123a_nodup_sim.py").read().split("ok2=np.array")[0]
exec(src)
sa = np.load(WORK / "sa_windows.npz", allow_pickle=True); XS = sa["X"].astype(np.float64)
XS = XS[np.isfinite(XS).all(2).sum(1) >= 13]
ti = np.where([np.isfinite(Xt[i]).all(1).sum() >= 4 for i in range(n)])[0]
Xt_ = Xt[ti].copy()
def detilt(X, lvl=False):
    X = X.copy(); b = np.arange(25) - 12.0
    obs = np.isfinite(X).all(1)
    if obs.sum() < 2: return X
    m = X[obs].mean(0); sl = (m * b).sum() / (b * b).sum()
    X = X - sl * b
    if lvl: X = X - np.nanmedian(X[obs])
    return X
def clipk(X, k):
    X = X.copy(); obs = np.isfinite(X).all(1)
    if obs.sum() < 2: return X
    med = np.nanmedian(X[obs], axis=0); return np.where(np.isfinite(X), np.minimum(X, med + k), X)
tfs = {"none": lambda x: x, "detilt": detilt, "detilt_lvl": lambda x: detilt(x, True), "clip6": lambda x: clipk(x, 6.0), "clip10": lambda x: clipk(x, 10.0)}
sel = rng.choice(len(XS), len(ti), replace=False)
Xs = np.stack([mix(XS[i].copy(), rng)[0] for i in sel]).astype(np.float64)
out = {"n_test": int(len(ti))}
for name, tf in tfs.items():
    A = np.stack([tf(x) for x in Xs]); B = np.stack([tf(x) for x in Xt_])
    Fs, Ft = make_features(A), make_features(B); a = auc(Fs, Ft)
    d = ((Fs.median() - Ft.median()).abs() / (Ft.std() + 1e-9)).sort_values(ascending=False).head(6)
    out[name] = {"auc": a, "top": {k: round(float(v), 2) for k, v in d.items()}}; print(name, out[name], flush=True)
(RESULTS / "exp1123d_fixed_tf.json").write_text(json.dumps(out, indent=1))
