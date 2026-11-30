"""Write-up figure skeleton (GPU zero, Mac seconds). Run: .venv/bin/python code/make_writeup_figs_1121.py
Fig A (relative pressure map): existing writeup/fig3_real_map_ci.png (made by code/real_map.py + fig3_ci_summaries.py); this script only checks it is present.
Fig B (simple baseline vs models, public 1-RMSE): writeup/fig7_baseline_vs_models.png
Fig C (failure case, sim-to-real inversion: local RMSE vs public RMSE): writeup/fig8_sim_to_real_inversion.png
Numbers: public scores from ops/contests/submissions.jsonl (own submissions); local RMSE from the rebuilt validation (NOTES)."""
import pathlib, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
W = pathlib.Path(__file__).resolve().parent.parent / "writeup"
rows = [  # name, local RMSE (val_v3c2 / earlier val for first two), public RMSE
 ("M2 v2", 0.273, 1 - 0.692846), ("W2", 0.250, 1 - 0.694937), ("W2 x0.5", 0.184, 1 - 0.809035),
 ("hurdle x0.5", 0.1676, 1 - 0.808858), ("mask net x0.5", 0.14634, 1 - 0.801327)]
const = ("constant 0.1", None, 1 - 0.7539)
assert (W / "fig3_real_map_ci.png").exists(), "Fig A missing"
fig, ax = plt.subplots(figsize=(5.2, 3.2))
names = [const[0]] + [r[0] for r in rows]; vals = [1 - const[2]] + [1 - r[2] for r in rows]
ax.barh(names[::-1], vals[::-1], color=["#c44"] + ["#888"] * 0 if False else None)
ax.axvline(1 - const[2], ls="--", c="k", lw=.8); ax.set_xlim(0.65, 0.85); ax.set_xlabel("public leaderboard 1 - RMSE (30% of test)")
ax.set_title("Simple baseline vs submitted models"); fig.tight_layout(); fig.savefig(W / "fig7_baseline_vs_models.png", dpi=160); plt.close(fig)
fig, ax = plt.subplots(figsize=(4.6, 3.6))
x = [r[1] for r in rows]; y = [r[2] for r in rows]
ax.scatter(x, y, c="#246"); [ax.annotate(r[0], (r[1], r[2]), fontsize=7, xytext=(3, 3), textcoords="offset points") for r in rows]
ax.set_xlabel("local validation RMSE (simulated windows)"); ax.set_ylabel("public RMSE"); ax.set_title("Failure case: local gains do not transfer")
rho = np.corrcoef(x[2:], y[2:])[0, 1]; ax.text(.05, .05, f"last 3 models: r = {rho:+.2f} (n=3, descriptive)", transform=ax.transAxes, fontsize=7)
fig.tight_layout(); fig.savefig(W / "fig8_sim_to_real_inversion.png", dpi=160); plt.close(fig)
print(json.dumps({"figA": "fig3_real_map_ci.png", "figB": "fig7_baseline_vs_models.png", "figC": "fig8_sim_to_real_inversion.png", "last3_corr": rho}))
