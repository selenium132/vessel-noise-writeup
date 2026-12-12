"""Audit 2026-12-10 (no training, Test used only for format). Writes results/audit_1210.json."""
import json, sys, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from common import WORK, RESULTS, DATA
from features import make_features
PI = 0.65
FOLDS = [["01"], ["05"], ["13", "10"], ["07", "03", "06"], ["02", "04", "09"]]
out = {}

# 1. submission format (all latest candidates)
ss = pd.read_csv(DATA / "sample_submission.csv")
for name in ["submission_exp1208_tfmaug55.csv", "submission_exp1207c_gru55.csv", "submission_exp1207_logit_x0.5.csv"]:
    s = pd.read_csv(RESULTS / name)
    v = s["share_added_vessel"].to_numpy(float)
    out[name] = dict(rows=len(s), cols=list(s.columns), cols_equal=list(s.columns) == list(ss.columns),
                     id_same_order=bool((s["ID"].to_numpy() == ss["ID"].to_numpy()).all()),
                     id_unique=bool(s["ID"].is_unique), finite=bool(np.isfinite(s.iloc[:, 1:].to_numpy(float)).all()),
                     share_min=float(v.min()), share_max=float(v.max()), share_mean=float(v.mean()),
                     in_0_1=bool(((v >= 0) & (v <= 1)).all()),
                     score_col_min=float(s.iloc[:, 2].min()), score_col_max=float(s.iloc[:, 2].max()))
te = pd.read_csv(DATA / "Test.csv", usecols=["ID"])
out["test_ids_equal_sample"] = bool((te["ID"].to_numpy() == ss["ID"].to_numpy()).all())

# 2. metric: dyn75 recomputed from stored OOF vs recorded 0.1804; relation to plain RMSE
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"])
dyn_bg = Fb["temporal_tot_sd"].to_numpy(); q75 = float(np.quantile(dyn_bg, .75))
m = pd.read_csv(WORK / "sim_val_v3c2_meta.csv", dtype={"station": str}); d = np.load(WORK / "sim_val_v3c2.npz"); y = d["y"]
ref = pd.read_csv(WORK / "oof_v3.csv"); p = ref["REF_W2_x0.5"].to_numpy()
assert np.allclose(ref["y"].to_numpy(), y)
keep = dyn_bg[m["bg"].to_numpy()] > q75
def wr(y, p, k):
    z, nz = (y == 0) & k, (y > 0) & k; e = (y - p) ** 2
    return float(np.sqrt(PI * e[z].mean() + (1 - PI) * e[nz].mean()))
out["metric"] = dict(dyn75_recomputed=wr(y, p, keep), dyn75_recorded=0.1804, all_weighted=wr(y, p, np.ones(len(y), bool)),
                     all_plain_rmse=float(np.sqrt(np.mean((y - p) ** 2))), plain_rmse_dyn75_subset=float(np.sqrt(np.mean((y[keep] - p[keep]) ** 2))),
                     n_dyn75=int(keep.sum()), zero_frac_val=float((y == 0).mean()), zero_frac_test_implied=0.65,
                     y_equals_share_drawn_max_abs=float(np.abs(y - m["share_drawn"].to_numpy()).max()),
                     note="official: 1-RMSE on share_added_vessel, equal weight per window. Local dyn75 = RMSE over the dyn>q75 windows with zero/non-zero re-weighted to 65/35 (PI=0.65, implied by public score of constant 0.1). Plain RMSE (no re-weighting) is a different number. Added energy is not stored in X, so y cannot be recomputed from the mixed cube; y == share_drawn.")

# 3. split / leakage
tr = pd.read_csv(WORK / "sim_train_v3c2_meta.csv", dtype={"station": str})
res = {}
res["val_has_duplicate_bg"] = int(m["bg"].duplicated().sum())
res["bg_shared_train_val"] = int(len(set(m["bg"]) & set(tr["bg"])))
res["train_windows"], res["train_unique_bg"] = len(tr), int(tr["bg"].nunique())
vc, tc = m["clip"][m["clip"] >= 0], tr["clip"][tr["clip"] >= 0]
res["vtuad_clip_shared_train_val"] = int(len(set(vc) & set(tc)))
res["val_clips"], res["train_clips"] = int(vc.nunique()), int(tc.nunique())
res["stations_val"] = sorted(m["station"].unique()); res["stations_train"] = sorted(tr["station"].unique())
allst = sorted(sum(FOLDS, [])); res["folds_cover_all_stations_once"] = (sorted(allst) == sorted(set(allst)) and set(allst) == set(res["stations_val"]))
# fold-level: stations of held-out fold excluded from that fold's training by construction (evaluate.py FOLDS); check val rows' station belongs to exactly one fold
fold_of = {s: i for i, f in enumerate(FOLDS) for s in f}
res["val_rows_unmapped_station"] = int((~m["station"].isin(fold_of)).sum())
# station-day sharing and time gap per recorder
m["day"] = m["station"] + "_" + m["t0"].str[:10]; tr["day"] = tr["station"] + "_" + tr["t0"].str[:10]
res["station_days_on_both_sides"] = int(len(set(m["day"]) & set(tr["day"])))
m["t"] = pd.to_datetime(m["t0"]); tr["t"] = pd.to_datetime(tr["t0"])
gaps = []
for r, g in m.groupby("recorder"):
    t = tr[tr["recorder"] == r]["t"]
    if len(t): gaps.append(float((g["t"].min() - t.max()).total_seconds() / 3600))
res["min_gap_hours_val_start_minus_train_end_per_recorder"] = dict(min=min(gaps), median=float(np.median(gaps)), max=max(gaps), n_recorders=len(gaps))
# window-level overlap: any val window whose 15-min span overlaps a train window of same recorder
ov = 0
for r, g in m.groupby("recorder"):
    t = np.sort(tr[tr["recorder"] == r]["t"].values.astype("datetime64[m]").astype(np.int64))
    if len(t) == 0: continue
    for x in g["t"].values.astype("datetime64[m]").astype(np.int64):
        i = np.searchsorted(t, x)
        near = [t[j] for j in (i - 1, i) if 0 <= j < len(t)]
        if any(abs(x - n) < 15 for n in near): ov += 1
res["val_windows_overlapping_train_window_in_time_<15min"] = ov
# Test windows against val/train backgrounds via exact minute vectors
Xv, Xt = d["X"].reshape(len(y), -1), None
out["split"] = res
(RESULTS / "audit_1210.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
