"""2026-11-26 exp1126i: nature of Test high-SD windows (diagnosis only; descriptive stats of Test inputs, no fit/calibration).
Top-20 windows by 3162Hz within-window SD (>=13 observed minutes): peak count, skew, kurtosis, longest run above median+1 sd.
Reference: same stats for top-20 of sim_train_v4/v6 and for SA ship-free backgrounds."""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks
from common import DATA, RESULTS, WORK
B = 20
def stats(X, k=20):
    ok = np.isfinite(X[:, :, B]).sum(1) >= 13; X = X[ok]
    sd = np.nanstd(X[:, :, B], 1); idx = np.argsort(-sd)[:k]; r = []
    for i in idx:
        s = X[i, :, B]; s = np.where(np.isfinite(s), s, np.nanmedian(s))
        pk, _ = find_peaks(s, prominence=3.0)
        thr = np.median(s) + 3; run = best = 0
        for v in s > thr: run = run + 1 if v else 0; best = max(best, run)
        # broadband: corr of this window's 3162 series with 794 and 7943 series
        r.append(dict(sd=float(sd[i]), peaks=len(pk), skew=float(skew(s)), kurt=float(kurtosis(s)), run=best,
                      range=float(s.max() - s.min()), bb=float(np.nanmean([np.corrcoef(s, np.nan_to_num(X[i, :, j]))[0, 1] for j in (14, 24)]))))
    d = pd.DataFrame(r); return {c: [round(float(d[c].median()), 2), round(float(d[c].quantile(.1)), 2), round(float(d[c].quantile(.9)), 2)] for c in d}
t = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}).drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
out = {"Test_top20": stats(t), "Test_top100": stats(t, 100)}
for v in ("v4", "v6"):
    out[f"sim_{v}_top20"] = stats(np.load(WORK / f"sim_train_{v}.npz")["X"].astype(np.float64))
print(json.dumps(out, indent=1)); (RESULTS / "exp1126i_top_sd_diag.json").write_text(json.dumps(out, indent=1))
