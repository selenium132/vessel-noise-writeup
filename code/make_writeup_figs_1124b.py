"""Figure for writeup/sec_postproc_1124.md. Numbers read from results/exp1124b_postproc.json. No Test-trained step."""
import json, sys
sys.path.insert(0, "code")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import RESULTS
r = json.load(open(RESULTS / "exp1124b_postproc.json"))
ks = ["MASK", "AUG", "HUR"]
fig, ax = plt.subplots(1, 2, figsize=(8, 3.6)); x = np.arange(3); w = 0.35
ax[0].bar(x - w/2, [r[k]["base_x0_5"]["worst"] for k in ks], w, label="x0.5 only"); ax[0].bar(x + w/2, [r[k]["nested"]["worst"] for k in ks], w, label="post-processed (nested)")
ax[0].axhline(0.1463, color="k", ls="--", lw=1); ax[0].set_title("Local validation, worst of 4 strata", fontsize=9)
ax[1].bar(x - w/2, [r[k]["implied_base_x0.5"] for k in ks], w, label="x0.5 only"); ax[1].bar(x + w/2, [r[k]["implied_postproc"] for k in ks], w, label="post-processed")
ax[1].axhline(0.1889, color="k", ls="--", lw=1); ax[1].set_title("Test RMSE implied by public scores", fontsize=9)
for a in ax: a.set_xticks(x); a.set_xticklabels(ks); a.set_ylim(0.1, 0.24); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig("writeup/fig19_postproc_1124.png", dpi=150)
