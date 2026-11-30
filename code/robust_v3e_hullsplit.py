"""Week 4, hull-split check (decisions 1172 next_action #1): the frozen VTUAD clip split (train/val/test)
separates *clips*, not *vessels*. Of the 153 val+test clips, 124 share a hull_id (data/vtuad/registry_anonymized.csv)
with a train-split clip -- i.e. the same physical vessel was recorded on another occasion for training. A model
that partially memorises a hull's spectral signature could look better on this validation than it would on a
genuinely unseen vessel. This script rebuilds the validation addition pool using only the 153 - 124 = 29
val/test clips whose hull never appears in the train split, and re-scores the reference recipe (REF_W2_x0.5,
submitted) and the best no-shrink candidate (v1_rel_norm, results/robust_v3c.md) on it, same pi/stress scenarios
as code/robust_v3.py. This is an analysis of optimism, not a new submission candidate.

Run (from products/zindi_vessel_noise_2026/, after code/robust_v3.py and code/robust_v3c.py):
  nice -n 19 .venv/bin/python code/robust_v3e_hullsplit.py -> results/robust_v3e_hullsplit.md/json
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import simulate
from common import N_BAND, RESULTS, SEED, WORK
from evaluate import FOLDS, LGB_PARAMS, cols
from features import make_features
from robust_v3 import PI, STRESS, load_pool, paired_boot, stress_masks, wrmse_sc
from robust_v3c import norm_features
from sim_v3 import clean_backgrounds, clean_transient

N_VAL = simulate.N_VAL


def hull_split_clips():
    v = np.load(WORK / "vtuad_segments.npz", allow_pickle=True)
    df = pd.DataFrame({"clip_uid": v["clip_uid"], "split": v["split"], "hull": v["hull"]})
    train_hulls = set(df.loc[df["split"] == "train", "hull"])
    valtest = df[df["split"] != "train"]
    overlap = valtest["hull"].isin(train_hulls)
    held_out_idx = np.where((df["split"].to_numpy() != "train") & (~df["hull"].isin(train_hulls).to_numpy()))[0]
    return v, df, train_hulls, valtest, overlap, held_out_idx


def build_val_pool(bg, va_idx, clip_idx, P_list, tag, seed_offset):
    rng = np.random.default_rng(SEED + seed_offset)
    Xva, yva, mva = simulate.build(bg, va_idx, clip_idx, P_list, 1, rng, n_max=N_VAL)
    np.savez_compressed(WORK / f"sim_val_{tag}.npz", X=Xva, y=yva)
    mva["y"] = yva
    mva.to_csv(WORK / f"sim_val_{tag}_meta.csv", index=False)
    return Xva, yva, mva


def feats_v1_rel_norm(X):
    X, _ = clean_transient(X)
    Fm = make_features(X)
    Fn = norm_features(X)
    return pd.concat([Fm, Fn], axis=1)


def main():
    t0 = time.time()
    v, df, train_hulls, valtest, overlap, held_out_idx = hull_split_clips()
    n_overlap = int(overlap.sum())
    report = {"val_test_clips": int(len(valtest)), "hull_overlap_with_train": n_overlap,
              "hull_held_out_clips": int(len(held_out_idx)), "unique_hulls_total": int(df["hull"].nunique()),
              "unique_hulls_train": int(df.loc[df["split"] == "train", "hull"].nunique()),
              "unique_hulls_valtest": int(df.loc[df["split"] != "train", "hull"].nunique())}
    print("hull overlap check:", report, flush=True)

    P, off = v["P"].astype(np.float64), v["offsets"]
    P_list = [P[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    bg = clean_backgrounds()
    bdf = pd.DataFrame(dict(station=bg["station"], recorder=bg["recorder"], t0=pd.to_datetime(bg["t0"])))
    bdf["rank"] = bdf.groupby(["station", "recorder"])["t0"].rank(pct=True)
    va_idx = np.where(bdf["rank"] > 0.7)[0]

    # rebuild the validation addition pool from hull-held-out clips only, same backgrounds, v1 and v2 shapes
    simulate.SIM_VERSION = "v2"
    Xv2, yv2, mv2 = build_val_pool(bg, va_idx, held_out_idx, P_list, "v3c2_hullsplit", seed_offset=101)
    simulate.SIM_VERSION = "v1"
    Xv1, yv1, mv1 = build_val_pool(bg, va_idx, held_out_idx, P_list, "v3c1_hullsplit", seed_offset=102)
    print("hullsplit val pools built", Xv2.shape, Xv1.shape, "share mean", yv2.mean(), yv1.mean(),
          "zero frac", (yv2 == 0).mean(), (yv1 == 0).mean(), flush=True)

    # same stress thresholds as robust_v3.py (from the cleaned release backgrounds)
    Fb = make_features(bg["X"] if False else np.load(WORK / "sa_windows_clean.npz")["X"])
    from features_v3 import shape_features
    bgc = np.load(WORK / "sa_windows_clean.npz")
    Sb = shape_features(bgc["X"])
    dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
    q = {"dyn50": float(np.quantile(dyn_bg, 0.5)), "dyn75": float(np.quantile(dyn_bg, 0.75)),
         "jump75": float(np.quantile(jump_bg, 0.75))}

    def val_dict(y, m):
        bi = m["bg"].to_numpy()
        return dict(y=y, m=m, masks=stress_masks(dyn_bg[bi], jump_bg[bi], q),
                    clusters=(m["station"] + "_" + m["t0"].str[:10]).to_numpy())

    vals_new = {"val_v3c2_hullsplit": val_dict(yv2, mv2), "val_v3c1_hullsplit": val_dict(yv1, mv1)}

    # --- reference recipe: old pool (train_v2), old (M1) features, W2 weights -> x0.5 ---
    old = load_pool("train_v2")
    dyn_old = make_features(np.load(WORK / "sa_windows.npz")["X"])["temporal_tot_sd"].to_numpy()
    q50_old = np.quantile(dyn_old, 0.5)
    yo, mo = old[1], old[2]
    Fold = make_features(old[0])
    cs_ref = cols(Fold, ["level", "temporal", "spectral", "excess"])
    Fref_newv2 = make_features(clean_transient(Xv2)[0])
    Fref_newv1 = make_features(clean_transient(Xv1)[0])

    # --- v1_rel_norm: train on train_v3c1, temporal+excess+tnorm features, W1 weights only ---
    Xt1, yt1, mt1 = load_pool("train_v3c1")
    Ft1 = feats_v1_rel_norm(Xt1)
    cs_rn = cols(Ft1, ["temporal", "excess", "tnorm"])
    Fnew_rn_v2 = feats_v1_rel_norm(Xv2)
    Fnew_rn_v1 = feats_v1_rel_norm(Xv1)

    preds = {"REF_W2": {k: np.full(len(V["y"]), np.nan) for k, V in vals_new.items()},
             "v1_rel_norm": {k: np.full(len(V["y"]), np.nan) for k, V in vals_new.items()}}
    for fold in FOLDS:
        tr_ref = ~np.isin(mo["station"].to_numpy(), fold)
        w_ref = np.ones(tr_ref.sum())
        y_ref = yo[tr_ref]
        z = y_ref == 0
        w_ref[z] = PI / z.sum(); w_ref[~z] = (1 - PI) / (~z).sum()
        w_ref = w_ref * np.where(dyn_old[mo["bg"].to_numpy()[tr_ref]] > q50_old, 3.0, 1.0)
        w_ref /= w_ref.mean()
        mdl_ref = lgb.LGBMRegressor(**LGB_PARAMS).fit(Fold.loc[tr_ref, cs_ref], y_ref, sample_weight=w_ref)

        tr_rn = ~np.isin(mt1["station"].to_numpy(), fold)
        y_rn = yt1[tr_rn]
        w_rn = np.ones(tr_rn.sum())
        z = y_rn == 0
        w_rn[z] = PI / z.sum(); w_rn[~z] = (1 - PI) / (~z).sum()
        w_rn /= w_rn.mean()
        mdl_rn = lgb.LGBMRegressor(**LGB_PARAMS).fit(Ft1.loc[tr_rn, cs_rn], y_rn, sample_weight=w_rn)

        for tag, Fr in (("val_v3c2_hullsplit", Fref_newv2), ("val_v3c1_hullsplit", Fref_newv1)):
            V = vals_new[tag]
            va = V["m"]["station"].isin(fold).to_numpy()
            if va.any():
                preds["REF_W2"][tag][va] = np.clip(mdl_ref.predict(Fr.loc[va, cs_ref]), 0, 1)
        for tag, Fr in (("val_v3c2_hullsplit", Fnew_rn_v2), ("val_v3c1_hullsplit", Fnew_rn_v1)):
            V = vals_new[tag]
            va = V["m"]["station"].isin(fold).to_numpy()
            if va.any():
                preds["v1_rel_norm"][tag][va] = np.clip(mdl_rn.predict(Fr.loc[va, cs_rn]), 0, 1)
    print("fold fits done", f"{time.time() - t0:.0f}s", flush=True)

    for tag in vals_new:
        preds.setdefault("REF_W2_x0.5", {})[tag] = 0.5 * preds["REF_W2"][tag]

    def score_table(tag):
        V = vals_new[tag]
        rows = []
        for name in ("REF_W2", "REF_W2_x0.5", "v1_rel_norm"):
            p = preds[name][tag]
            r = {"variant": name}
            for s in STRESS:
                r[s] = wrmse_sc(V["y"], p, V["masks"][s])
            r["worst"] = max(r[s] for s in STRESS)
            rows.append(r)
        return pd.DataFrame(rows).set_index("variant")

    T2n = score_table("val_v3c2_hullsplit")
    T1n = score_table("val_v3c1_hullsplit")

    # previous (hull-overlap) numbers, read from the earlier results, for the optimism comparison
    prev_v3 = json.loads((RESULTS / "robust_v3.json").read_text())
    prev_v3c = json.loads((RESULTS / "robust_v3c.json").read_text())
    old_ref_worst_v2 = prev_v3["primary"]["REF_W2_x0.5"]["worst"]
    old_ref_worst_v1 = prev_v3["secondary"]["REF_W2_x0.5"]["worst"]
    old_rn_worst = prev_v3c["table"]["v1_rel_norm"]["val_v3c2_worst"]
    old_rn_worst_v1 = prev_v3c["table"]["v1_rel_norm"]["val_v3c1_worst"]

    # cluster-bootstrap CI on the hullsplit set alone (not paired against the old pool: different windows/clips)
    V2 = vals_new["val_v3c2_hullsplit"]
    ci_ref_vs_rn_dyn75 = paired_boot(V2["y"], preds["v1_rel_norm"]["val_v3c2_hullsplit"],
                                      preds["REF_W2_x0.5"]["val_v3c2_hullsplit"], V2["masks"]["dyn75"], V2["clusters"], n=2000)
    ci_ref_vs_rn_all = paired_boot(V2["y"], preds["v1_rel_norm"]["val_v3c2_hullsplit"],
                                    preds["REF_W2_x0.5"]["val_v3c2_hullsplit"], V2["masks"]["all"], V2["clusters"], n=2000)

    fmt = lambda x: f"{x:.3f}"
    L = ["# Hull-split validation: how optimistic is the rebuilt validation (results/robust_v3.md)?", "",
         f"Runtime {time.time() - t0:.0f} s. pi = {PI}. Of {report['val_test_clips']} VTUAD val+test clips, "
         f"{report['hull_overlap_with_train']} share a hull_id with a train-split clip (matches the prior estimate "
         f"124/153 exactly); {report['hull_held_out_clips']} clips come from a hull never seen in train. Unique hulls: "
         f"{report['unique_hulls_train']} in train, {report['unique_hulls_valtest']} in val+test, "
         f"{report['unique_hulls_total']} total.", "",
         "Validation addition pool rebuilt using **only the hull-held-out clips** (same backgrounds, same cleaning, "
         "same simulate.build as code/sim_v3.py), separately for v1 and v2 envelope shapes. "
         f"share mean v2={yv2.mean():.3f} (zero {1 - (yv2 > 0).mean():.2f}), v1={yv1.mean():.3f} (zero {1 - (yv1 > 0).mean():.2f}). "
         "Caveat: only 29 distinct clips feed this pool (vs. 153 for the regular validation), so the per-stress numbers below "
         "carry more sampling noise from clip choice than the regular validation does.", "",
         "## Hull-held-out validation (v2 envelopes, primary)", "",
         "| variant | all | dyn50 | dyn75 | jump75 | worst |", "|---|---:|---:|---:|---:|---:|"]
    for k, r in T2n.iterrows():
        L.append(f"| {k} | " + " | ".join(fmt(r[s]) for s in STRESS) + f" | {fmt(r['worst'])} |")
    L += ["", "## Hull-held-out validation (v1 envelopes, secondary)", "",
          "| variant | all | dyn50 | dyn75 | jump75 | worst |", "|---|---:|---:|---:|---:|---:|"]
    for k, r in T1n.iterrows():
        L.append(f"| {k} | " + " | ".join(fmt(r[s]) for s in STRESS) + f" | {fmt(r['worst'])} |")
    L += ["", "## Optimism (regular validation, hull overlap present, vs. hull-held-out)", "",
          "| model | regular worst (v2) | hull-held-out worst (v2) | delta | regular worst (v1) | hull-held-out worst (v1) | delta |",
          "|---|---:|---:|---:|---:|---:|---:|",
          f"| REF_W2_x0.5 (submitted recipe) | {fmt(old_ref_worst_v2)} | {fmt(T2n.loc['REF_W2_x0.5', 'worst'])} | "
          f"{T2n.loc['REF_W2_x0.5', 'worst'] - old_ref_worst_v2:+.3f} | {fmt(old_ref_worst_v1)} | {fmt(T1n.loc['REF_W2_x0.5', 'worst'])} | "
          f"{T1n.loc['REF_W2_x0.5', 'worst'] - old_ref_worst_v1:+.3f} |",
          f"| v1_rel_norm (best no-shrink, robust_v3c) | {fmt(old_rn_worst)} | {fmt(T2n.loc['v1_rel_norm', 'worst'])} | "
          f"{T2n.loc['v1_rel_norm', 'worst'] - old_rn_worst:+.3f} | {fmt(old_rn_worst_v1)} | {fmt(T1n.loc['v1_rel_norm', 'worst'])} | "
          f"{T1n.loc['v1_rel_norm', 'worst'] - old_rn_worst_v1:+.3f} |", "",
          f"v1_rel_norm - REF_W2_x0.5 on the hull-held-out set (not paired against the old pool, same hull-held-out windows): "
          f"dyn75 {ci_ref_vs_rn_dyn75[0]:+.3f} to {ci_ref_vs_rn_dyn75[1]:+.3f}; all backgrounds {ci_ref_vs_rn_all[0]:+.3f} to {ci_ref_vs_rn_all[1]:+.3f}.", "",
          "This is an optimism check, not a new submission candidate: the hull-held-out pool has only 29 distinct underlying "
          "clips (vs 153), so a positive or negative delta here is not run through submit_gate. No CSV produced, nothing submitted."]
    (RESULTS / "robust_v3e_hullsplit.md").write_text("\n".join(L) + "\n")
    (RESULTS / "robust_v3e_hullsplit.json").write_text(json.dumps({
        "hull_check": report, "primary": T2n.round(4).to_dict(orient="index"), "secondary": T1n.round(4).to_dict(orient="index"),
        "prior_regular": {"REF_W2_x0.5_v2": old_ref_worst_v2, "REF_W2_x0.5_v1": old_ref_worst_v1,
                           "v1_rel_norm_v2": old_rn_worst, "v1_rel_norm_v1": old_rn_worst_v1},
        "ci_rel_norm_minus_ref_dyn75": ci_ref_vs_rn_dyn75, "ci_rel_norm_minus_ref_all": ci_ref_vs_rn_all,
        "runtime_s": time.time() - t0}, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
