"""Strategy 126 B, experiment 3: the gate of decisions row 1172 for the candidate found in exp126_natural.

Candidate (fixed before this run from results/exp126_natural*.md, where it was best on every validation in
both selections): M1 features, W1 weights, training pool = v2 envelopes with NO channel randomisation (A=0)
on cleaned train-period backgrounds + natural "passage-like" train-period release windows labelled 0
(selection "coh": top quartile of band coherence and above-median broadband SD within each station; a fixed rule
on each window's own statistics; each such window used twice).
Output map fixed in advance: x0.5, the same as the submitted reference (other scales are reported only).
Reference: the submitted recipe REF_W2 x 0.5 (old v2 pool with transients, W2 weights), refitted per fold
exactly as in code/robust_v3.py.  Validation: robust_v3's primary (work/sim_val_v3c2) and secondary
(work/sim_val_v3c1), station-held-out FOLDS, pi=0.65, four background stresses.
Rule (row 1172 / strict.submit_gate): candidate worst < reference worst on the primary, paired (station, day)
cluster bootstrap 95 % interval of candidate - reference at dyn75 below 0, and secondary worst below the
reference's.  Writes results/exp126_gate.md/.json and results/exp126_gate_eval.json (input for
contest_tool.py submit-check).  If the rule passes it also trains on the whole pool and writes
results/submission_exp126_A0nat_x0.5.csv (not uploaded by this script).  Nothing is fitted on Test.csv.
"""
import hashlib
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import simulate  # noqa: E402
from common import DATA, RESULTS, SEED, WORK  # noqa: E402
from evaluate import FOLDS, LGB_PARAMS, cols  # noqa: E402
from features import make_features  # noqa: E402
from features_v3 import shape_features  # noqa: E402
from robust_v3 import M1_GROUPS, PI, STRESS, load_pool, paired_boot, stress_masks, wrmse_sc  # noqa: E402
from sim_v3 import clean_backgrounds, clean_transient  # noqa: E402
from exp126_channel import make_shape_fn, w1  # noqa: E402


def main():
    t0 = time.time()
    simulate.SIM_VERSION = "v2"
    bg = clean_backgrounds()
    Fb = make_features(bg["X"]); Sb = shape_features(bg["X"])
    dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
    q = {"dyn50": float(np.quantile(dyn_bg, 0.5)), "dyn75": float(np.quantile(dyn_bg, 0.75)),
         "jump75": float(np.quantile(jump_bg, 0.75))}
    v = np.load(WORK / "vtuad_segments.npz")
    P, off = v["P"].astype(np.float64), v["offsets"]
    P_list = [P[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    trc = np.where(v["split"] == "train")[0]
    df = pd.DataFrame(dict(station=bg["station"], recorder=bg["recorder"], t0=pd.to_datetime(bg["t0"])))
    df["rank"] = df.groupby(["station", "recorder"])["t0"].rank(pct=True)
    tr_idx = np.where(df["rank"] <= 0.7)[0]
    coh, sd = Fb["temporal_band_coherence"].to_numpy(), Fb["temporal_tot_sd"].to_numpy()
    g = pd.DataFrame(dict(st=bg["station"], coh=coh, sd=sd)).groupby("st")
    natural = (coh > g["coh"].transform(lambda s: s.quantile(0.75)).to_numpy()) & (sd > g["sd"].transform("median").to_numpy())
    nat_tr = np.repeat(tr_idx[natural[tr_idx]], 2)

    def feats(X):
        return make_features(clean_transient(X)[0])

    simulate.passage_shape = make_shape_fn(0.0)
    Xa, ya, ma = simulate.build(bg, tr_idx, trc, P_list, simulate.REPEATS_TRAIN, np.random.default_rng(SEED + 100))
    Fc = pd.concat([feats(Xa), feats(bg["X"][nat_tr])], ignore_index=True)
    yc = np.concatenate([ya, np.zeros(len(nat_tr))])
    stc = np.concatenate([ma["station"].astype(str).to_numpy(), bg["station"][nat_tr].astype(str)])
    print("candidate pool", len(yc), f"zero {np.mean(yc == 0):.2f}", f"{time.time() - t0:.0f}s", flush=True)

    old = load_pool("train_v2")
    Fold = make_features(old[0]); yo, mo = old[1], old[2]
    dyn_old = make_features(np.load(WORK / "sa_windows.npz")["X"])["temporal_tot_sd"].to_numpy()
    q50_old = np.quantile(dyn_old, 0.5)
    vals = {}
    for vk in ("val_v3c2", "val_v3c1"):
        X, y, m = load_pool(vk)
        bi = m["bg"].to_numpy()
        vals[vk] = dict(y=y, m=m, F=feats(X), Fref=make_features(clean_transient(X)[0]),
                        masks=stress_masks(dyn_bg[bi], jump_bg[bi], q),
                        clusters=(m["station"] + "_" + m["t0"].str[:10]).to_numpy())
    cs = cols(Fold, M1_GROUPS)
    preds = {vk: {"REF": np.full(len(V["y"]), np.nan), "CAND": np.full(len(V["y"]), np.nan)} for vk, V in vals.items()}
    for fold in FOLDS:
        tr = ~np.isin(mo["station"].to_numpy(), fold)
        w = w1(yo[tr]) * np.where(dyn_old[mo["bg"].to_numpy()[tr]] > q50_old, 3.0, 1.0)
        ref = lgb.LGBMRegressor(**LGB_PARAMS).fit(Fold.loc[tr, cs], yo[tr], sample_weight=w / w.mean())
        trc_ = ~np.isin(stc, fold)
        cand = lgb.LGBMRegressor(**LGB_PARAMS).fit(Fc.loc[trc_, cs], yc[trc_], sample_weight=w1(yc[trc_]))
        for vk, V in vals.items():
            va = V["m"]["station"].isin(fold).to_numpy()
            if va.any():
                preds[vk]["REF"][va] = np.clip(ref.predict(V["Fref"].loc[va, cs]), 0, 1)
                preds[vk]["CAND"][va] = np.clip(cand.predict(V["F"].loc[va, cs]), 0, 1)
        print("fold", fold, f"{time.time() - t0:.0f}s", flush=True)

    T = {}
    for vk, V in vals.items():
        rows = {}
        for name, base in (("REF", "REF"), ("CAND", "CAND")):
            for lam in (0.5, 0.6, 0.7, 0.8, 1.0):
                p = lam * preds[vk][base]
                r = {s: wrmse_sc(V["y"], p, V["masks"][s]) for s in STRESS}
                r["worst"] = max(r.values())
                z = V["y"] == 0
                r["zero_mean_dyn75"] = float(p[z & V["masks"]["dyn75"]].mean())
                r["st07"] = float(np.sqrt(np.mean((V["y"] - p)[V["m"]["station"] == "07"] ** 2)))
                rows[f"{name}_x{lam}"] = r
        T[vk] = pd.DataFrame(rows).T
    V = vals["val_v3c2"]
    c, r = 0.5 * preds["val_v3c2"]["CAND"], 0.5 * preds["val_v3c2"]["REF"]
    ci = {s: paired_boot(V["y"], c, r, V["masks"][s], V["clusters"]) for s in STRESS}
    rule = {"a_worst_below_ref": bool(T["val_v3c2"].loc["CAND_x0.5", "worst"] < T["val_v3c2"].loc["REF_x0.5", "worst"]),
            "b_ci_dyn75_below_0": bool(ci["dyn75"][1] < 0),
            "c_secondary_below_ref": bool(T["val_v3c1"].loc["CAND_x0.5", "worst"] < T["val_v3c1"].loc["REF_x0.5", "worst"])}
    passed = all(rule.values())
    # submit_gate input: per-(station, day) cluster RMSE on the dyn75 subset (pi-weighted), paired
    keep = V["masks"]["dyn75"]
    cl = V["clusters"]
    cs_c, cs_r = [], []
    for k in np.unique(cl[keep]):
        sel = keep & (cl == k)
        if sel.sum() >= 3:
            cs_c.append(float(np.sqrt(np.mean((V["y"][sel] - c[sel]) ** 2))))
            cs_r.append(float(np.sqrt(np.mean((V["y"][sel] - r[sel]) ** 2))))
    sub_path = RESULTS / "submission_exp126_A0nat_x0.5.csv"
    sha = ""
    if passed:
        full = lgb.LGBMRegressor(**LGB_PARAMS).fit(Fc[cs], yc, sample_weight=w1(yc))
        test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
        Xt = test.drop(columns="ID").to_numpy(np.float32).reshape(-1, 15, 25)
        pt = 0.5 * np.clip(full.predict(feats(Xt)[cs]), 0, 1)
        sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str})
        sub = sample[["ID"]].merge(pd.DataFrame({"ID": test["ID"], "share_added_vessel": pt, "score_added_vessel": pt}), on="ID", how="left")
        sub.to_csv(sub_path, index=False)
        sha = hashlib.sha256(sub_path.read_bytes()).hexdigest()
        print("test pred mean", round(float(pt.mean()), 4), flush=True)
    ev = {"kind": "paired", "metric": "rmse", "direction": "min", "candidate": "A0+natzero(coh) x0.5",
          "baseline": "REF_W2 x0.5 (submitted jBeLTUs5)", "candidate_scores": cs_c, "baseline_scores": cs_r,
          "artifact_sha256": sha, "local_score": float(T["val_v3c2"].loc["CAND_x0.5", "worst"]),
          "note": "per-(station,day) cluster RMSE on val_v3c2 dyn75 windows; station-held-out"}
    (RESULTS / "exp126_gate_eval.json").write_text(json.dumps(ev, indent=1))
    out = dict(rule=rule, passed=passed, ci=ci, tables={k: t.round(4).to_dict() for k, t in T.items()},
               n_pool=int(len(yc)), runtime_s=round(time.time() - t0))
    (RESULTS / "exp126_gate.json").write_text(json.dumps(out, indent=1))
    L = ["# Exp 126 B-3: gate of row 1172 for A0 + natural zeros (station-held-out, rebuilt validation)", ""]
    for vk, t in T.items():
        L += [f"## {vk} (wrmse, pi=0.65)", "", "| variant | " + " | ".join(STRESS) + " | worst | zero mean dyn75 | St Francis |",
              "|---|" + "---:|" * (len(STRESS) + 3)]
        for name, rr in t.iterrows():
            L.append(f"| {name} | " + " | ".join(f"{rr[s]:.3f}" for s in STRESS) + f" | {rr['worst']:.3f} | {rr['zero_mean_dyn75']:.3f} | {rr['st07']:.3f} |")
        L.append("")
    L += ["Paired cluster bootstrap 95 % (CAND x0.5 - REF x0.5, primary): " +
          "; ".join(f"{s} [{a:+.3f}, {b:+.3f}]" for s, (a, b) in ci.items()), "",
          f"Rule {rule} -> {'PASS' if passed else 'not a candidate'}", f"runtime {out['runtime_s']} s; pool {out['n_pool']}"]
    if passed:
        L.append(f"Submission file (not uploaded): {sub_path.name} sha256 {sha}")
    (RESULTS / "exp126_gate.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
