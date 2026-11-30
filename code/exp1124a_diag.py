"""2026-11-24 diagnostics for writeup outline (CPU, seconds). Numbers read from results json / fixed per-window transforms.
Test.csv: only descriptive quantiles of fixed per-window transforms (no fit/calibration/pseudo-label). Errors by target band use
val_v3c2 simulated windows only (Test labels do not exist). Public RMSEs are read from results/exp1120_ruler.json['public']."""
import json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import DATA, RESULTS, WORK
from features import make_features
PI = 0.65
Xt = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}).drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
v = np.load(WORK / "sim_val_v3c2.npz"); Xv, yv = v["X"].astype(np.float64), v["y"]
Xb = np.load(WORK / "sa_windows.npz")["X"].astype(np.float64)
P = np.load(RESULTS / "exp1121c_valpreds.npz"); pub = json.load(open(RESULTS / "exp1120_ruler.json"))["public"]
sets = {"test": Xt, "val_sim": Xv, "real_bg": Xb}; F = {k: make_features(x) for k, x in sets.items()}
out = {"public_rmse": {"GBDT_all_strengths": pub[0], "const0.1": pub[4], "MASK_x0.5_and_others": pub[1:4]}}
# A. input pressure distribution (window-median level per band, total), mean/sd/quantiles
stat = {}
for c in ["level_total_med", "level_med_b00", "level_med_b06", "level_med_b12", "level_med_b18", "level_med_b24", "temporal_tot_sd", "temporal_tot_peak"]:
    stat[c] = {k: dict(mean=float(np.nanmean(F[k][c])), sd=float(np.nanstd(F[k][c])), **{f"q{int(q*100):02d}": float(np.nanquantile(F[k][c], q)) for q in (.05, .25, .5, .75, .95)}) for k in sets}
    s1, s2 = np.sort(F["test"][c].dropna().values), np.sort(F["val_sim"][c].dropna().values)
    g = np.sort(np.concatenate([s1, s2])); out.setdefault("ks_test_vs_val", {})[c] = float(np.abs(np.searchsorted(s1, g, side="right") / len(s1) - np.searchsorted(s2, g, side="right") / len(s2)).max())
out["input_stats"] = stat
# B. error decomposition by target band on val sim (same weights PI=0.65 for zero/non-zero)
cands = {"const0.1": np.full_like(yv, 0.1), "GBDT": np.clip(P["GBDT"], 0, 1), "MASK_x0.5": np.clip(P["MASK"] * .5, 0, 1), "MASK_x1.0": np.clip(P["MASK"], 0, 1)}
bands = [("y=0", yv == 0), ("0<y<=0.05", (yv > 0) & (yv <= .05)), ("0.05<y<=0.15", (yv > .05) & (yv <= .15)), ("0.15<y<=0.3", (yv > .15) & (yv <= .3)), ("0.3<y<=0.6", (yv > .3) & (yv <= .6)), ("y>0.6", yv > .6)]
z, nz = yv == 0, yv > 0; w = np.where(z, PI / z.sum(), (1 - PI) / nz.sum())
out["by_target_band"] = {}
for bn, m in bands:
    out["by_target_band"][bn] = {"n": int(m.sum()), **{cn: dict(rmse=float(np.sqrt(((p - yv)[m] ** 2).mean())), bias=float((p - yv)[m].mean()), mse_share=float((w * (p - yv) ** 2)[m].sum() / (w * (p - yv) ** 2).sum())) for cn, p in cands.items()}}
out["total_weighted_rmse"] = {cn: float(np.sqrt((w * (p - yv) ** 2).sum())) for cn, p in cands.items()}
# C. by frequency band: strata of window level in low/mid/high band (terciles of val) + spectral_frac_low terciles
out["by_freq_stratum"] = {}
for c in ["level_med_b00", "level_med_b12", "level_med_b24", "spectral_frac_low"]:
    f = F["val_sim"][c].values; qs = np.nanquantile(f, [1/3, 2/3]); lab = np.digitize(f, qs)
    out["by_freq_stratum"][c] = {}
    for i, nm in enumerate(["low", "mid", "high"]):
        m = (lab == i) & np.isfinite(f); sub = {"n": int(m.sum()), "mean_y": float(yv[m].mean()), "test_share_in_stratum": float(np.mean(np.digitize(F["test"][c].values, qs) == i))}
        for cn, p in cands.items(): sub[cn] = float(np.sqrt(((p - yv)[m] ** 2).mean()))
        out["by_freq_stratum"][c][nm] = sub
json.dump(out, open(RESULTS / "exp1124a_diag.json", "w"), indent=1)
# tables
L = ["# Diagnostic tables 2026-11-24 (numbers: results/exp1124a_diag.json)", "", "## 1. Input level distribution, Test vs simulated validation vs real background (dB, fixed per-window medians)", "", "| statistic | set | mean | sd | q05 | q25 | q50 | q75 | q95 |", "|---|---|---|---|---|---|---|---|---|"]
for c, d in stat.items():
    for k, s in d.items(): L.append(f"| {c} | {k} | {s['mean']:.2f} | {s['sd']:.2f} | {s['q05']:.2f} | {s['q25']:.2f} | {s['q50']:.2f} | {s['q75']:.2f} | {s['q95']:.2f} |")
L += ["", "KS distance Test vs val_sim: " + ", ".join(f"{k} {v_:.3f}" for k, v_ in out["ks_test_vs_val"].items()), "",
      "## 2. Error by target band (val_v3c2 sim, RMSE; mse_share of PI=0.65 weighted MSE)", "", "| band | n | " + " | ".join(f"{c} RMSE (share)" for c in cands) + " |", "|---|---|" + "---|" * len(cands)]
for bn, d in out["by_target_band"].items(): L.append(f"| {bn} | {d['n']} | " + " | ".join(f"{d[c]['rmse']:.3f} ({d[c]['mse_share']:.2f})" for c in cands) + " |")
L += ["", "Weighted RMSE on val: " + ", ".join(f"{k} {v_:.4f}" for k, v_ in out["total_weighted_rmse"].items()), f"Public RMSE (Test): const 0.1 = {pub[4]:.4f}, all-strength GBDT = {pub[0]:.4f}.", "",
      "## 3. Error by spectral stratum (val RMSE; test_share = share of Test windows falling in the val tercile)", "", "| feature | stratum | n | mean y | test share | " + " | ".join(cands) + " |", "|---|---|---|---|---|" + "---|" * len(cands)]
for c, d in out["by_freq_stratum"].items():
    for nm, s in d.items(): L.append(f"| {c} | {nm} | {s['n']} | {s['mean_y']:.3f} | {s['test_share_in_stratum']:.2f} | " + " | ".join(f"{s[k]:.3f}" for k in cands) + " |")
open("writeup/sec_diag_1124.md", "w").write("\n".join(L) + "\n")
# figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for k, X in sets.items(): ax[0].plot(np.nanmedian(np.nanmedian(X, axis=1), axis=0), label=k)
ax[0].set_xlabel("frequency band index"); ax[0].set_ylabel("median level (dB)"); ax[0].legend(); ax[0].set_title("median spectrum per set")
for k, X in sets.items():
    rel = np.nanmedian(X - np.nanmedian(X, axis=1, keepdims=True), axis=0)  # relative pressure map: minute x band, minus window-band median
    if k == "test": im = ax[1].imshow(rel.T, aspect="auto", origin="lower", cmap="coolwarm", vmin=-3, vmax=3); ax[1].set_title("relative pressure map, Test (median over windows)"); ax[1].set_xlabel("minute"); ax[1].set_ylabel("band")
    if k == "val_sim": ax[2].imshow(rel.T, aspect="auto", origin="lower", cmap="coolwarm", vmin=-3, vmax=3); ax[2].set_title("same, simulated validation"); ax[2].set_xlabel("minute")
fig.colorbar(im, ax=ax[2], label="dB vs window-band median"); fig.tight_layout(); fig.savefig("writeup/fig17_input_shift_1124.png", dpi=140)
fig, ax = plt.subplots(1, 2, figsize=(11, 4)); xs = np.arange(len(bands)); wd = .2
for i, cn in enumerate(cands): ax[0].bar(xs + i * wd, [out["by_target_band"][b][cn]["rmse"] for b, _ in bands], wd, label=cn)
ax[0].set_xticks(xs + .3); ax[0].set_xticklabels([b for b, _ in bands], rotation=25); ax[0].set_ylabel("RMSE (val sim)"); ax[0].legend()
ax[1].bar(["const0.1", "GBDT all"], [pub[4], pub[0]], color=["gray", "C3"]); ax[1].axhline(np.sqrt(0.5), ls=":", c="k", lw=0); ax[1].set_ylabel("public RMSE"); ax[1].set_title("public RMSE (Test): baseline vs GBDT")
fig.tight_layout(); fig.savefig("writeup/fig18_error_by_target_1124.png", dpi=140)
print(L[-30:])
