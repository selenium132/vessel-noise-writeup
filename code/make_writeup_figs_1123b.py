"""Figure for writeup/sec_baseline_failure_1123.md. Numbers read from results/exp1120_ruler.json (local re-weighted RMSE vs public RMSE of five submitted vectors) and results/eval_v1.json (controls). No Test-trained step."""
import json, sys
sys.path.insert(0, "code")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import RESULTS
r = json.load(open(RESULTS / "exp1120_ruler.json"))
names = ["Full-strength\nGBDT", "GBDT x0.5", "Hurdle x0.5", "Mask CNN x0.5", "Constant 0.1"]
x = np.arange(5); w = 0.27
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(x - w, r["plain"]["rmse"], w, label="local validation, unweighted")
ax.bar(x, r["pi0.65"]["rmse"], w, label="local validation, 65 % zero windows")
ax.bar(x + w, r["public"], w, label="public leaderboard")
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_ylabel("RMSE (lower is better)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("writeup/fig16_local_vs_public_1123.png", dpi=150)
print({k: np.round(r[k]["rmse"] if k != "public" else r[k], 4).tolist() for k in ["plain", "pi0.65", "public"]})
