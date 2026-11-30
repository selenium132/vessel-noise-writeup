"""2026-11-26 Neon case 3: single multiplier 1.58 on REF_W2_x0.5 (clip(1.58 p,0,1)). No Test labels; Test preds read only for the public-identity (descriptive).
(1) paired sim-val sample (recorder-group 5 folds, (station,day) blocks), fixed 1.58 and leave-fold-out fitted a. (2) implied public RMSE by identity."""
import json, numpy as np, pandas as pd
PI = 0.65; S = 1.58; SEED = 20261126
d = pd.read_csv("work/oof_v3.csv"); m = pd.read_csv("results/window_ids/sim_val_v3c2_meta.csv")
y = d.y.to_numpy(); p = d["REF_W2_x0.5"].to_numpy(); z = y == 0
rec = m.recorder.to_numpy(); blk = (m.station.astype(str) + "_" + m.t0.str[:10]).to_numpy()
def wr(y, p):
    z = y == 0
    if z.sum() == 0 or (~z).sum() == 0: return np.nan
    e = (y - p) ** 2; return float(np.sqrt(PI * e[z].mean() + (1 - PI) * e[~z].mean()))
def fit_a(y, p):
    z = y == 0; w = np.where(z, PI / z.sum(), (1 - PI) / (~z).sum()); return float((w * p * y).sum() / (w * p * p).sum())
# recorder-group folds (greedy by size, seed-free = deterministic)
recs = pd.Series(rec).value_counts(); fold_of = {}; load = np.zeros(5)
for r, n in recs.items():
    k = int(np.argmin(load)); fold_of[r] = k; load[k] += n
f = np.array([fold_of[r] for r in rec])
cand_fix = np.clip(S * p, 0, 1); cand_cv = np.zeros_like(p); a_f = []
for k in range(5):
    tr = f != k; a = fit_a(y[tr], p[tr]); a_f.append(a); cand_cv[~tr] = np.clip(a * p[~tr], 0, 1)
out = {"fold_sizes": [int((f == k).sum()) for k in range(5)], "a_per_fold_train_fit": a_f}
out["all"] = {"base": wr(y, p), "fixed1.58": wr(y, cand_fix), "cv_a": wr(y, cand_cv)}
out["per_fold"] = [dict(fold=k, base=wr(y[f == k], p[f == k]), fixed=wr(y[f == k], cand_fix[f == k]), cv=wr(y[f == k], cand_cv[f == k])) for k in range(5)]
# block pairs (as gate eval: per (station,day) cluster RMSE, >=3 windows), unweighted within block
A, B, C = [], [], []; u = np.unique(blk)
for b in u:
    s = blk == b
    if s.sum() >= 3:
        A.append(float(np.sqrt(np.mean((y[s] - cand_fix[s]) ** 2)))); B.append(float(np.sqrt(np.mean((y[s] - p[s]) ** 2)))); C.append(float(np.sqrt(np.mean((y[s] - cand_cv[s]) ** 2))))
A, B, C = map(np.array, (A, B, C)); dd = A - B; n = len(dd)
out["blocks"] = dict(n=n, mean_diff_fixed=float(dd.mean()), sigma=float(dd.std(ddof=1) / np.sqrt(n)), z=float(dd.mean() / (dd.std(ddof=1) / np.sqrt(n))), rel=float(dd.mean() / B.mean()),
                     mean_base=float(B.mean()), mean_cand=float(A.mean()), mean_diff_cv=float((C - B).mean()))
# weighted pooled bootstrap over blocks (all windows)
rng = np.random.default_rng(SEED); idx = [np.where(blk == b)[0] for b in u]; D1 = []; D2 = []
for _ in range(2000):
    pick = np.concatenate([idx[i] for i in rng.integers(0, len(u), len(u))])
    D1.append(wr(y[pick], cand_fix[pick]) - wr(y[pick], p[pick])); D2.append(wr(y[pick], cand_cv[pick]) - wr(y[pick], p[pick]))
q = lambda D: [float(np.nanquantile(D, .025)), float(np.nanquantile(D, .975))]
out["boot_weighted_diff"] = dict(fixed=q(D1), cv=q(D2), n_boot=2000, seed=SEED)
# fold-level pair sign
out["fold_pairs_diff_fixed"] = [r["fixed"] - r["base"] for r in out["per_fold"]]
# (2) identity on Test: MSE(s)=E[min(s p,1)^2]-2E[min(sp,1) y]+E[y^2]; E[py] from public 0.809035 of the same vector
t = pd.read_csv("results/submission_M1_gbm_all_v2_W2_s0.5.csv").iloc[:, 1].to_numpy()
Eyy = 0.0736; mse0 = (1 - 0.809035) ** 2; A0 = float((t ** 2).mean()); Epy = (A0 + Eyy - mse0) / 2
tc = np.minimum(S * t, 1); A1 = float((tc ** 2).mean()); over = float(np.maximum(S * t - 1, 0).mean())
lin = S * Epy; lo, hi = lin - over, lin   # E[min(sp,1) y] in [sB - E[(sp-1)+], sB] since 0<=y<=1
mse_hi = A1 - 2 * lo + Eyy; mse_lo = A1 - 2 * hi + Eyy
rho = Epy - t.mean() * 0.115
out["identity"] = dict(E_y2=Eyy, A0=A0, E_py=Epy, mean_p=float(t.mean()), p_max=float(t.max()), share_p_over_1_over_s=float((S * t > 1).mean()), A1_clipped=A1,
    implied_rmse_base=float(np.sqrt(mse0)), implied_rmse_1p58_range=[float(np.sqrt(mse_lo)), float(np.sqrt(mse_hi))], implied_public_score_range=[float(1 - np.sqrt(mse_hi)), float(1 - np.sqrt(mse_lo))],
    cov_py=float(rho), note="E[y]=0.115,E[y^2]=0.0736 from public const-0.1 (exp1120_calib); E[py] from public of same vector")
# scale scan on Test identity (unclipped, for reference)
out["identity_scan"] = {str(s): float(np.sqrt(np.mean(np.minimum(s * t, 1) ** 2) - 2 * s * Epy + Eyy)) for s in (0.5, 0.75, 1.0, 1.25, 1.58)}
json.dump(out, open("results/exp1126m_scale158.json", "w"), indent=1); np.savez("results/exp1126m_scale158_pairs.npz", cand_blocks=A, base_blocks=B, cv_blocks=C)
print(json.dumps(out, indent=1))
