"""Figure 6 (new 2026-11-13): RMSE of the submitted model (REF_W2_x0.5) on the rebuilt validation set,
split by coverage, time-stretch, vessel class (clip_label) and envelope. Inputs: work/oof_v3.csv (rows aligned
with results/window_ids/sim_val_v3c2_meta.csv; y columns checked equal). 95 % intervals: 1000 resamples of
(station, day) blocks. Run: .venv/bin/python code/fig6_error_breakdown.py
Out: writeup/fig6_error_breakdown.png, results/fig6_error_breakdown.md"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = __import__('os').environ.get("ZV_ROOT", ".") + "/"
o = pd.read_csv(R + "work/oof_v3.csv", dtype={"station": str})
m = pd.read_csv(R + "results/window_ids/sim_val_v3c2_meta.csv", dtype={"station": str})
assert len(o) == len(m) and np.allclose(o["y"], m["y"]) and (o["station"] == m["station"]).all()
d = m.copy(); d["pred"] = o["REF_W2_x0.5"]; d["c0"] = o["C0_const_0.1"]
d["se"] = (d.pred - d.y) ** 2; d["se0"] = (d.c0 - d.y) ** 2
d["day"] = d.station + "_" + d.t0.str[:10]
d["cov_bin"] = pd.cut(d.coverage, [-.01, .2, .5, .8, 1.0])
d["stretch_bin"] = pd.cut(d.stretch, [0, 1, 2, 4.01])
d["share_bin"] = pd.cut(d.y, [-.01, 0, .05, .2, .5, 1.0])
codes = d.day.astype("category").cat.codes.values; nd = codes.max() + 1
rng = np.random.default_rng(20261113)
W = rng.multinomial(nd, np.ones(nd) / nd, size=1000)  # block weights
def rmse(mask, col):
    s = np.bincount(codes[mask], weights=d[col].values[mask], minlength=nd)
    n = np.bincount(codes[mask], minlength=nd).astype(float)
    pt = np.sqrt(s.sum() / n.sum())
    bs = np.sqrt((W @ s) / np.maximum(W @ n, 1e-9))
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(n.sum())
rows = []
for var in ["cov_bin", "stretch_bin", "clip_label", "envelope", "share_bin"]:
    for k in sorted(d[var].dropna().unique(), key=str):
        mask = (d[var] == k).values
        if mask.sum() < 30: continue
        a = rmse(mask, "se"); b = rmse(mask, "se0")
        rows.append((var, str(k), a[3], a[0], a[1], a[2], b[0]))
t = pd.DataFrame(rows, columns=["split", "bin", "n", "rmse", "lo", "hi", "const0.1_rmse"])
allr = rmse(np.ones(len(d), bool), "se")
fig, ax = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
for a_, var in zip(ax, ["cov_bin", "stretch_bin", "clip_label", "envelope"]):
    s = t[t.split == var]; x = np.arange(len(s))
    a_.bar(x, s.rmse, yerr=[s.rmse - s.lo, s.hi - s.rmse], color="#4477aa", capsize=3)
    a_.scatter(x, s["const0.1_rmse"], color="#cc6677", zorder=3, label="constant 0.1")
    a_.set_xticks(x); a_.set_xticklabels(s.bin, rotation=30, ha="right", fontsize=8); a_.set_title(var, fontsize=9)
    a_.axhline(allr[0], color="k", lw=.7, ls=":")
ax[0].set_ylabel("RMSE (95 % day-block interval)"); ax[0].legend(fontsize=8)
fig.suptitle("Submitted model (W2 x 0.5) on the rebuilt validation set, 3,000 windows, unweighted (28 %% zero); dotted = overall %.3f" % allr[0], fontsize=10)
fig.tight_layout(); fig.savefig(R + "writeup/fig6_error_breakdown.png", dpi=130)
with open(R + "results/fig6_error_breakdown.md", "w") as f:
    f.write("# Fig 6 error breakdown (work/oof_v3.csv REF_W2_x0.5, meta sim_val_v3c2_meta.csv)\n\nOverall RMSE %.3f (%.3f-%.3f), n=%d. UNWEIGHTED: 28 %% of windows are zero, so this is not comparable with the zero-fraction-0.65 weighted 0.168 in results/robust_v3.md.\n\n" % allr)
    f.write("```\n" + t.round(3).to_string() + "\n```\n")
print(t.round(3).to_string()); print(allr)
