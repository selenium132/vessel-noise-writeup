"""2026-11-19 judge q1119a_mask_nz (WIDE = NZ here: zero-window 65%, weak SNR). Looks: NZ x0.5, NZ x1.0, AVG x0.5. Rule as exp1118m_judge."""
"""2026-11-19 judge for q1118n_wide_k (mask-separation net, width 64, 18 ep, seeds 3-5) vs earlier best MASK x0.5 (q1118m_mask).
Rule fixed before running (same as exp1118m_judge): worst of 4 stresses on val_v3c2; paired (station,day) bootstrap dyn75.
Looks: WIDE x0.5, AVG=(MASK+WIDE)/2 x0.5 (2 candidates, scale 0.5 only). Uses saved OOF results/exp1118m_oof.npz (y, REF, HUR, MASK)."""
import hashlib, json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd
from common import DATA, RESULTS, WORK
from features import make_features
from features_v3 import shape_features
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS
J = __import__('os').environ.get("ZV_JOBS", "jobs") + "/zindi_vessel/"
o = np.load(RESULTS / "exp1118m_oof.npz"); y, REF, HUR, MASK = o["y"], o["REF"], o["HUR"], o["MASK"]
WIDE = np.load(J + "q1119a_mask_nz/run/out/pred_val.npy"); assert WIDE.shape == y.shape and np.isfinite(WIDE).all()
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
X, yy, m = load_pool("val_v3c2"); assert np.allclose(yy, y)
bi = m["bg"].to_numpy(); masks = stress_masks(dyn_bg[bi], jump_bg[bi], q); cl = (m["station"] + "_" + m["t0"].str[:10]).to_numpy()
AVG = (MASK + WIDE) / 2
T = {}
for nm, p in (("MASK", MASK), ("WIDE", WIDE), ("WIDE1", WIDE*2), ("AVG", AVG), ("HUR", HUR), ("REF", REF)):
    r = {s: wrmse_sc(y, 0.5 * p, masks[s]) for s in STRESS}; r["worst"] = max(r.values()); T[nm + "_x0.5"] = r
ci = {f"{a}_vs_{b}": {s: paired_boot(y, 0.5 * pa, 0.5 * pb, masks[s], cl) for s in ("dyn75",)} for a, pa, b, pb in
      (("WIDE", WIDE, "MASK", MASK), ("AVG", AVG, "MASK", MASK), ("WIDE", WIDE, "HUR", HUR), ("AVG", AVG, "HUR", HUR))}
print("corr mask/wide val", float(np.corrcoef(MASK, WIDE)[0, 1]))
# test side
tm = np.load(J + "q1118m_mask/run/out/pred_test.npy"); tw = np.load(J + "q1119a_mask_nz/run/out/pred_test.npy")
old = pd.read_csv(RESULTS / "submission_exp1118m_mask_x0.5.csv", dtype={"ID": str})
print("mask test reproduces csv:", bool(np.allclose(0.5 * tm, old.iloc[:, 1].to_numpy(), atol=1e-5)), "test means", float(tm.mean()), float(tw.mean()), "corr", float(np.corrcoef(tm, tw)[0, 1]))
out = dict(T=T, ci=ci); (RESULTS / "exp1119_nz_judge.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
