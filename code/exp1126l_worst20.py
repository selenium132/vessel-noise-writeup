"""2026-11-26 worst-20 anatomy of REF_W2_x0.5 (the 0.809 submission model) on val_v3c2 (work/oof_v3.csv). No Test, no training."""
import json, numpy as np, pandas as pd
d = pd.read_csv("work/oof_v3.csv"); m = pd.read_csv("results/window_ids/sim_val_v3c2_meta.csv")
assert len(d) == len(m) == 3000 and np.allclose(d.y, m.y)
PI = 0.65; y = d.y.to_numpy(); p = d.REF_W2_x0_5.to_numpy() if "REF_W2_x0_5" in d else d["REF_W2_x0.5"].to_numpy()
z = y == 0; w = np.where(z, PI / z.sum(), (1 - PI) / (~z).sum()); e = (p - y) ** 2; L = w * e; T = L.sum()
out = {"wrmse": float(np.sqrt(T)), "n": 3000, "n_zero": int(z.sum())}
# classes: zero windows (over-pred); y>0 under-pred; y>0 over-pred
cls = {"y=0 (no vessel) over-prediction": z, "y>0 under-predicted": (~z) & (p < y), "y>0 over-predicted": (~z) & (p >= y)}
out["class_share"] = {k: float(L[v].sum() / T) for k, v in cls.items()}; out["class_n"] = {k: int(v.sum()) for k, v in cls.items()}
# scale part: best per-sample scalar a on y>0 and zero windows jointly (weighted LS through origin)
a = (w * p * y).sum() / (w * p * p).sum(); Ls = w * (a * p - y) ** 2
out["best_scale_a"] = float(a); out["wrmse_after_best_scale"] = float(np.sqrt(Ls.sum())); out["scale_part_of_loss"] = float(1 - Ls.sum() / T)
# worst 20 windows
idx = np.argsort(-L)[:20]; out["top20_share"] = float(L[idx].sum() / T); out["top20_zero_n"] = int(z[idx].sum())
out["top20_class"] = {k: int((v[idx]).sum()) for k, v in cls.items()}
out["top20_rows"] = [dict(i=int(i), rec=m.recorder[i][:14], st=str(m.station[i]), t0=m.t0[i][:16], y=round(float(y[i]), 3), p=round(float(p[i]), 3), share_of_loss=round(float(L[i] / T), 4)) for i in idx]
# percentile concentration
s = np.sort(L)[::-1]; out["top1pct_share"] = float(s[:30].sum() / T); out["top5pct_share"] = float(s[:150].sum() / T); out["top10pct_share"] = float(s[:300].sum() / T)
# blocks: recorder, station-day
m["L"] = L; m["w"] = w; m["e"] = e
g = m.groupby("recorder").agg(n=("L", "size"), loss=("L", "sum"), w=("w", "sum")); g["loss_share"] = g.loss / T; g["w_share"] = g.w / w.sum(); g["ratio"] = g.loss_share / g.w_share
g["rmse_w"] = np.sqrt(g.loss / g.w); g = g.sort_values("loss_share", ascending=False)
out["recorders"] = [dict(rec=k[:14], n=int(r.n), loss_share=round(float(r.loss_share), 4), weight_share=round(float(r.w_share), 4), rmse=round(float(r.rmse_w), 4)) for k, r in g.iterrows()]
m["day"] = m.station.astype(str) + "_" + m.t0.str[:10]; gd = m.groupby("day").agg(n=("L", "size"), loss=("L", "sum")).sort_values("loss", ascending=False)
out["top5_stationday_share"] = float(gd.loss.head(5).sum() / T); out["n_stationday"] = int(len(gd)); out["top5_stationday"] = [(k, int(r.n), round(float(r.loss / T), 4)) for k, r in gd.head(5).iterrows()]
# leave-out the worst recorder: wrmse without it
worst = g.index[0]; k = m.recorder != worst; out["worst_recorder_removed_wrmse"] = float(np.sqrt((L[k]).sum() / w[k].sum()))
# by true-share bin
bins = [0, 1e-9, .05, .2, .5, 1.01]; bl = ["0", "(0,.05)", "[.05,.2)", "[.2,.5)", ">=.5"]; b = pd.cut(y, bins, labels=bl, right=False)
out["by_y_bin"] = {str(k): dict(n=int((b == k).sum()), loss_share=round(float(L[(b == k)].sum() / T), 4), mean_y=round(float(y[b == k].mean()), 3), mean_p=round(float(p[b == k].mean()), 3)) for k in bl}
json.dump(out, open("results/exp1126l_worst20.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("top20_rows",)}, indent=1)); print(*out["top20_rows"], sep="\n")
