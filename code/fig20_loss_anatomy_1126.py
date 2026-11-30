import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
o = json.load(open("results/exp1126l_worst20.json")); fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
b = o["by_y_bin"]; k = list(b); ax[0].bar(k, [b[x]["loss_share"] * 100 for x in k], color="#3b6ea5")
for i, x in enumerate(k): ax[0].text(i, b[x]["loss_share"] * 100 + 1, f"n={b[x]['n']}\ny {b[x]['mean_y']:.2f}\np {b[x]['mean_p']:.2f}", ha="center", fontsize=7)
ax[0].set_ylim(0, 95); ax[0].set_ylabel("% of weighted squared error"); ax[0].set_xlabel("true share y (bin)"); ax[0].set_title("A. Loss by true share")
r = o["recorders"]; x = np.arange(len(r)); ax[1].bar(x - .2, [q["weight_share"] * 100 for q in r], .4, label="weight share", color="#bbb"); ax[1].bar(x + .2, [q["loss_share"] * 100 for q in r], .4, label="loss share", color="#c0504d")
ax[1].set_xticks(x); ax[1].set_xticklabels([q["rec"][:8] for q in r], rotation=70, fontsize=7); ax[1].legend(fontsize=7); ax[1].set_title("B. Loss by recorder (no collapse)")
ax[2].bar(["worst 20\nwindows", "top 1%", "top 5%", "top 10%"], [o["top20_share"] * 100, o["top1pct_share"] * 100, o["top5pct_share"] * 100, o["top10pct_share"] * 100], color="#7a9a5b"); ax[2].set_ylabel("% of loss"); ax[2].set_title("C. Concentration (3,000 windows)")
fig.suptitle("Loss anatomy of the submitted model (val_v3c2, weighted RMSE 0.168; 0.809 model, x0.5)", fontsize=10); fig.tight_layout(); fig.savefig("writeup/figs/fig20_loss_anatomy_1126.png", dpi=130)
