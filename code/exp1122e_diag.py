import sys; sys.argv=['x']
src=open("code/exp1122e_realbg_sim.py").read().split("Xs1, Ms1, ys1 = build(H1, 6)")[0]
exec(src)
Xs1, Ms1, ys1 = build(H1, 2)
Fs = make_features(Xs1[:1500].astype(np.float64)); Fh = make_features(Xt[H2])
D = pd.concat([Fs, Fh]); lab = np.r_[np.zeros(len(Fs)), np.ones(len(Fh))]
m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=2).fit(D, lab)
imp = pd.Series(m.booster_.feature_importance("gain"), D.columns); imp = (imp/imp.sum()).sort_values(ascending=False).head(6)
print(imp.round(3).to_dict())
for c in imp.index[:4]:
    print(c, "sim med", float(Fs[c].median()), "H2 med", float(Fh[c].median()), "sim iqr", float(Fs[c].quantile(.75)-Fs[c].quantile(.25)), "H2 iqr", float(Fh[c].quantile(.75)-Fh[c].quantile(.25)))
