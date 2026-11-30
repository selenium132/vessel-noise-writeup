"""2026-11-23 (b): no-duplicate adversarial AUC of ship-mixed sims built from TRAIN-side real SA windows (raw, with peaks) vs Test.
Nothing from Test is used except as the comparison class of the classifier (no predictor trained/calibrated on Test; no LB probing).
Earlier 11/22 variants (exp1122e/f/h) resampled the same H1 windows 3x so CV folds shared duplicates -> AUC inflated;
exp1123a_nodup control (no ships) = 0.487, base 0.639."""
import sys, json
sys.path.insert(0, "code")
src = open("code/exp1123a_nodup_sim.py").read().split("ok2=np.array")[0]
exec(src)
sa = np.load(WORK / "sa_windows.npz", allow_pickle=True); XS = sa["X"].astype(np.float64)
ok = np.isfinite(XS).all(2).sum(1) >= 13
XS = XS[ok]; print("sa windows", XS.shape, flush=True)
ti = np.where([np.isfinite(Xt[i]).all(1).sum() >= 4 for i in range(n)])[0]
F_t = make_features(Xt[ti]); out = {"n_test": int(len(ti))}
for cname, tf in {"raw": lambda x: x, "clean": (lambda x: clean_transient(x[None])[0])}.items():
    sel = rng.choice(len(XS), len(ti), replace=False)  # distinct windows, same count as Test
    bgs = []
    for i in sel:
        b = tf(XS[i].copy()); bgs.append(b)
    for name, (lo, hi, pz) in {"base": (-2, 1, 0.5)}.items():
        RLO, RHI, PZ = lo, hi, pz
        Xs = np.stack([mix(b, rng)[0] for b in bgs]).astype(np.float64)
        Fs = make_features(Xs); a = auc(Fs, F_t)
        d = ((Fs.median() - F_t.median()).abs() / (F_t.std() + 1e-9)).sort_values(ascending=False).head(8)
        out[f"{cname}_{name}"] = {"auc": a, "top": {k: round(float(v), 2) for k, v in d.items()}}
        print(cname, name, out[f"{cname}_{name}"], flush=True)
(RESULTS / "exp1123b_sa_raw_bg.json").write_text(json.dumps(out, indent=1))
