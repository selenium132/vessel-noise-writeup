"""2026-11-25 diagnosis: (1) overlap structure of train/val/Test windows, (2) why the local ruler (val sim) and public 0.809 disagree.
CPU seconds. Test.csv is read only for descriptive structure of fixed per-window quantities (row hashes, missing pattern, counts);
nothing is fitted, calibrated or pseudo-labelled on it. Public RMSEs come from results/exp1120_ruler.json and submission CSVs we produced.
Run from the project dir: .venv/bin/python3 code/diag_gap_1125.py  -> results/diag_gap_1125.json"""
import json, sys, hashlib
sys.path.insert(0, "code")
import numpy as np, pandas as pd
from common import DATA, RESULTS
W = RESULTS / "window_ids"; out = {}
tr = pd.read_csv(W / "sim_train_v2_meta.csv", dtype={"station": str}); va = pd.read_csv(W / "sim_val_v3c2_meta.csv", dtype={"station": str})
bgall = pd.read_csv(W / "sa_background_windows.csv", dtype={"station": str})
for n, d in (("train", tr), ("val", va)):
    d["day"] = d["t0"].str[:10]; vc = d["bg"].value_counts()
    out[f"{n}_windows"] = int(len(d)); out[f"{n}_unique_bg"] = int(d["bg"].nunique()); out[f"{n}_max_windows_per_bg"] = int(vc.max())
    out[f"{n}_share_windows_on_reused_bg"] = float(d["bg"].map(vc).gt(1).mean())
    out[f"{n}_stations"] = d["station"].value_counts().sort_index().to_dict()
    out[f"{n}_station_day_clusters"] = int(d.groupby(["station", "day"]).ngroups)
    out[f"{n}_windows_per_station_day_median"] = float(d.groupby(["station", "day"]).size().median())
    out[f"{n}_windows_per_station_day_max"] = int(d.groupby(["station", "day"]).size().max())
    out[f"{n}_zero_fraction"] = float((d["y"] == 0).mean()); out[f"{n}_y_mean"] = float(d["y"].mean())
    if n == "train": out["train_clip_reuse_max"] = int(d[d["clip"] >= 0]["clip"].value_counts().max())
out["bg_overlap_train_val"] = int(len(set(tr["bg"]) & set(va["bg"])))
out["station_day_overlap_train_val"] = int(len(set(zip(tr["station"], tr["day"])) & set(zip(va["station"], va["day"]))))
out["bg_pool_windows"] = int(len(bgall)); out["bg_pool_unique_station_day"] = int(bgall.assign(day=bgall["t0"].str[:10]).groupby(["station", "day"]).ngroups)
# Test: IDs are hashes (no station/time). Structure only.
T = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}); X = T.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
out["test_windows"] = int(len(T)); out["test_unique_ids"] = int(T["ID"].nunique())
obs = ~np.isnan(X).all(axis=2); out["test_observed_minutes_mean"] = float(obs.sum(1).mean()); out["test_minute1_missing"] = int((~obs[:, 0]).sum()); out["test_minute15_missing"] = int((~obs[:, 14]).sum())
def rowhash_dups(X):
    seen = {}; n = 0
    for i in range(len(X)):
        for m in range(15):
            r = X[i, m]
            if np.isnan(r).all(): continue
            h = hashlib.md5(np.round(np.nan_to_num(r, nan=-1), 3).tobytes()).hexdigest(); seen.setdefault(h, set()).add(i)
    return sum(1 for s in seen.values() if len(s) > 1), len(seen)
d, u = rowhash_dups(X); out["test_minute_vectors_shared_by_2plus_windows"] = d; out["test_unique_minute_vectors"] = u
xw = np.load("work/sim_val_v3c2.npz")["X"].astype(np.float64)
d2, u2 = rowhash_dups(xw[:, :, :]); out["val_minute_vectors_shared_by_2plus_windows"] = d2; out["val_unique_minute_vectors"] = u2
# Window-level near-duplicates: window median per band (fixed transform), nearest neighbour distance inside Test vs inside val
def nn(Xs):
    Z = np.nanmedian(Xs, axis=1); Z = np.nan_to_num(Z, nan=np.nanmean(Z)); idx = np.random.default_rng(0).choice(len(Z), min(1500, len(Z)), replace=False); Z = Z[idx]
    D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf); return D.min(1)
for nme, Xs in (("test", X), ("val", xw)):
    m = nn(Xs); out[f"nn_dist_{nme}"] = {q: float(np.quantile(m, v)) for q, v in (("q05", .05), ("q50", .5), ("q95", .95))}
# Gap: local ruler vs public
pub = json.load(open(RESULTS / "exp1120_ruler.json"))["public"]; cal = json.load(open(RESULTS / "exp1120_calib.json"))
o = np.load(RESULTS / "exp1118m_oof.npz"); y = o["y"]; z = y == 0; PI = 0.65; w = np.where(z, PI / z.sum(), (1 - PI) / (~z).sum())
def wr(p): return float(np.sqrt((w * (p - y) ** 2).sum()))
def wcorr(p):
    mp = (w * p).sum(); my = (w * y).sum(); return float((w * (p - mp) * (y - my)).sum() / np.sqrt((w * (p - mp) ** 2).sum() * (w * (y - my) ** 2).sum()))
g = {"val_y_mean_unweighted": float(y.mean()), "val_y_mean_weighted_65zero": float((w * y).sum()), "val_weighted_rmse_const0.1": wr(np.full_like(y, .1)), "public_rmse_const0.1": pub[4]}
for k, pk in (("MASK", "MASK"), ("HUR", "HUR")):
    p = o[k]; g[f"{k}_x0.5"] = {"val_weighted_rmse": wr(.5 * p), "val_weighted_corr": wcorr(p), "public_rmse": cal[k]["cur_rmse"], "public_implied_corr_rho": cal[k]["rho"], "gap_rmse": cal[k]["cur_rmse"] - wr(.5 * p)}
g["reading"] = ("The constant 0.1 matches (val 0.2468 vs public 0.2461): the target mean and spread of val and Test agree at 65 % zeros. "
                "Models differ: val correlation with y is about 0.9, the public-implied one 0.64-0.69; most of the gap fits a lower correlation on real-background Test windows; a level error adds a smaller part (an affine rescale of the public-implied fit reaches 0.178 to 0.188, results/exp1120_calib.json). Not tested: why the correlation is lower.")
out["gap"] = g
json.dump(out, open(RESULTS / "diag_gap_1125.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str)[:6000])
