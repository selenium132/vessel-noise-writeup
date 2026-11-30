"""2026-11-23 (case7 decomposition + case6 auto figure). Val simulated windows only; Test not read.
weighted MSE (PI=0.65 zero/nonzero split) = bias^2 + residual var; optimal scalar k; corrected adversarial AUC figure from exp1123a_nodup.json."""
import json, sys
sys.path.insert(0, "code")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import RESULTS
from robust_v3 import load_pool
PI = 0.65
Xva, yva, mva = load_pool("val_v3c2")
M = np.load(RESULTS / "exp1121c_valpreds.npz")["MASK"]
z = yva == 0; w = np.where(z, PI / z.sum(), (1 - PI) / (~z).sum())
def dec(P):
    r = P - yva; mse = (w * r ** 2).sum(); b = (w * r).sum(); var = (w * (r - b) ** 2).sum()
    return dict(rmse=float(np.sqrt(mse)), bias=float(b), bias_sq_share=float(b * b / mse), var_share=float(var / mse))
out = {"x1.0": dec(np.clip(M, 0, 1)), "x0.5": dec(np.clip(M * .5, 0, 1))}
ks = np.linspace(0.1, 1.5, 57); rm = [dec(np.clip(M * k, 0, 1))["rmse"] for k in ks]
out["best_k"] = float(ks[int(np.argmin(rm))]); out["best_k_rmse"] = float(min(rm))
# split by label group: zero vs non-zero contribution
for nm, m in (("y==0", z), ("y>0", ~z)):
    P = np.clip(M * .5, 0, 1); out["x0.5_" + nm] = dict(rmse=float(np.sqrt(((P - yva)[m] ** 2).mean())), mean_pred=float(P[m].mean()), mean_y=float(yva[m].mean()))
# oracle: affine recalibration (diagnostic only, fitted on val => optimistic)
a, b0 = np.polyfit(M, yva, 1); out["affine_oracle_rmse"] = dec(np.clip(a * M + b0, 0, 1))["rmse"]; out["affine"] = [float(a), float(b0)]
# correlation within y>0
out["corr_y>0"] = float(np.corrcoef(M[~z], yva[~z])[0, 1])
json.dump(out, open(RESULTS / "exp1123c_decomp.json", "w"), indent=1); print(json.dumps(out, indent=1))
nd = json.load(open(RESULTS / "exp1123a_nodup.json")); print({k: v for k, v in nd.items() if isinstance(v, (int, float))})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(ks, rm); ax[0].axvline(.5, ls=":", c="k"); ax[0].set_xlabel("scale k on mask-net output"); ax[0].set_ylabel("weighted RMSE (val sim)")
ax[1].bar(["bias^2", "residual var"], [out["x0.5"]["bias_sq_share"], out["x0.5"]["var_share"]]); ax[1].set_ylabel("share of MSE (x0.5)")
fig.tight_layout(); fig.savefig("writeup/fig15_decomp_1123.png", dpi=150)
