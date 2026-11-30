"""2026-11-26 writeup figures (domain-shift failure diagnosis). All numbers are read from results/*.json (no new computation, no Test-trained step).
fig_1126_a  real background vs Test (adversarial AUC ladder + top-10 features)
fig_1126_b  local validation vs public: MASKx0.5, hurdle/ridge physical-119, dB excess, constant
fig_1126_c  normalisation raises the real-vs-Test AUC"""
import json, sys
sys.path.insert(0, "code")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import RESULTS
L = lambda n: json.load(open(RESULTS / n))
q, nd, t23, c1121, b26, c26, a26, aug, cal, rul, c21 = (L("exp1126d_quiet_av.json"), L("exp1123a_nodup.json"), L("exp1123d_fixed_tf.json"), L("exp1121c_adv_blend.json"),
    L("exp1126b.json"), L("exp1126c_av.json"), L("exp1126a_gap_and_bandratio.json"), L("exp1123a_aug_judge.json"), L("exp1120_calib.json"), L("exp1120_ruler.json"), L("exp1121c_adv_blend.json"))
# ---- A
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
lad = [("No-ship Test half vs other half\n(noise floor)", nd["control_noship"]), ("Ship-added bg built from Test\nwindows vs Test", nd["base"]["auc"]),
       ("Real no-ship recording, quietest 10 %\nboth sides vs Test", q["quiet"]["0.1"]["auc"]), ("Simulated training windows vs Test", c1121["auc"]),
       ("Real no-ship recording vs Test", c26["auc_raw"]), ("Real-bg + ship sim vs Test", t23["none"]["auc"])]
y = np.arange(len(lad)); ax[0].barh(y, [v for _, v in lad], color=["#999", "#7a9", "#c96", "#c55", "#c55", "#c55"])
ax[0].axvline(0.5, c="k", lw=.8, ls=":"); ax[0].axvline(0.70, c="b", lw=.8, ls="--"); ax[0].text(0.705, len(lad) - .45, "target 0.70", color="b", fontsize=7)
ax[0].set_yticks(y); ax[0].set_yticklabels([n for n, _ in lad], fontsize=7); ax[0].set_xlim(.4, 1.03); ax[0].invert_yaxis()
for i, (_, v) in enumerate(lad): ax[0].text(v + .004, i, f"{v:.3f}", va="center", fontsize=7)
ax[0].set_xlabel("adversarial AUC (0.5 = indistinguishable)"); ax[0].set_title("Real background vs Test: the gap is not the simulator", fontsize=9)
top = q["all"]["top10_gain_share"]; sf = q["all"]["top10_single_feature_auc"]
ax[1].barh(range(10), [g for _, g in top], color="#468"); ax[1].set_yticks(range(10)); ax[1].invert_yaxis()
ax[1].set_yticklabels([f"{n.replace('_', ' ')}  (solo AUC {sf[n]:.2f})" for n, _ in top], fontsize=7)
ax[1].set_xlabel("share of LightGBM gain"); ax[1].set_title("Top 10 features: within-window SD of high bands", fontsize=9)
fig.tight_layout(); fig.savefig(RESULTS / "fig_1126_a_real_vs_test.png", dpi=150); plt.close(fig)
# ---- B  local vs public (RMSE, lower better)
rows = []  # (label, local worst, implied-by-Test-mean RMSE, public RMSE or None)
pub = rul["public"]  # [W2 full, GBDT x.5(W2x.5), hurdle x.5, MASK x.5, const 0.1]
rows.append(("Constant 0.1", rul["pi0.65"]["rmse"][4], None, pub[4]))
rows.append(("Mask CNN x0.5", aug["T"]["MASK_x0.5"]["worst"], c21["base_implied_MASKx05"], pub[3]))
rank = [r for r in c21["rows"] if r["name"] == "rank_M+G_0.3" and r["lam"] == 0.5][0]
rows.append(("Mask+GBDT rank\nblend x0.5\n(GLqzuoAs)", rank["val_worst"], c21["base_implied_MASKx05"], 1 - 0.807171))
rows.append(("Augmented\nCNN x0.5", aug["T"]["MOT_x0.5"]["worst"], aug["implied"]["MOT_x0.5_rho_mean_others"], None))
rows.append(("Physical 119\n+ Ridge x0.5", a26["val_worst_table"]["RIDGE_x0.5"]["worst"], a26["implied"]["RIDGE_x0.5"]["implied_rmse"], None))
rows.append(("Physical 119\n+ HGB x0.5", a26["val_worst_table"]["HGB_x0.5"]["worst"], a26["implied"]["HGB_x0.5"]["implied_rmse"], None))
rows.append(("dB-excess\nbaseline (q0.3)", b26["baseline_val"]["db_excess_q0.3"]["val_wrmse"], None, None))
fig, ax = plt.subplots(figsize=(10, 4.2)); x = np.arange(len(rows)); w = .27
for k, (col, lab, idx) in enumerate([("#6a8", "local validation (worst of 4 noise levels; constant: PI 0.65)", 1), ("#c96", "implied by Test mean + rho (identity, no label)", 2), ("#c44", "public leaderboard RMSE (1 - score)", 3)]):
    v = [r[idx] for r in rows]; xs = x + (k - 1) * w
    ax.bar([a for a, b in zip(xs, v) if b is not None], [b for b in v if b is not None], w, color=col, label=lab)
    for a, b in zip(xs, v):
        if b is not None: ax.text(a, b + .002, f"{b:.3f}", ha="center", fontsize=6)
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=7); ax.set_ylabel("RMSE (lower is better)"); ax.set_ylim(.1, .29); ax.legend(fontsize=7, loc="upper right")
ax.set_title("Local gains do not carry to the public score; only the constant lines up", fontsize=9)
fig.tight_layout(); fig.savefig(RESULTS / "fig_1126_b_local_vs_public.png", dpi=150); plt.close(fig)
# ---- C
names = [("raw dB", "auc_raw"), ("p10 floor\nsubtracted (dB)", "auc_p10sub"), ("divide by\nwindow SD", "auc_sddiv"), ("p10 sub +\nSD divide", "auc_p10sub_sddiv"),
         ("p10 sub\n(linear power)", "auc_p10sub_lin"), ("linear p10 sub\n+ SD divide", "auc_p10sub_lin_sddiv")]
fig, ax = plt.subplots(figsize=(8, 3.8)); v = [c26[k] for _, k in names]
ax.bar(range(6), v, color=["#888"] + ["#c44" if a > v[0] + .005 else "#c96" for a in v[1:]])
for i, a in enumerate(v): ax.text(i, a + .004, f"{a:.3f}", ha="center", fontsize=8)
ax.axhline(.5, c="k", ls=":", lw=.8); ax.axhline(.65, c="b", ls="--", lw=.8); ax.text(5.45, .655, "0.65 gate", color="b", fontsize=7, ha="right")
ax.set_xticks(range(6)); ax.set_xticklabels([n for n, _ in names], fontsize=7); ax.set_ylim(.4, 1.02); ax.set_ylabel("AUC: real no-ship windows vs Test")
ax.set_title("Per-window normalisation widens the real-vs-Test gap (1,499 windows per class, recorder-grouped CV)", fontsize=8)
fig.tight_layout(); fig.savefig(RESULTS / "fig_1126_c_normalisation.png", dpi=150); plt.close(fig)
print("done", [r[0].split(chr(10))[0] for r in rows])
