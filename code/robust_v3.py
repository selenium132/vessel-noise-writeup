"""Week 4: a model that does not need its output halved. Station-held-out comparison on the rebuilt validation.

Run (from products/zindi_vessel_noise_2026/, after code/sim_v3.py for v1/v2 with and without --composite):
  nice -n 19 .venv/bin/python code/robust_v3.py      -> results/robust_v3.md, results/robust_v3.json, work/oof_v3.csv

Validation (primary): work/sim_val_v3c2 (backgrounds = last 30 % of each recorder, start-of-file transient removed,
VTUAD val+test clips, v2 envelopes). Secondary: work/sim_val_v3c1 (same backgrounds, v1 hard-edged envelopes).
Scenarios: zero fraction pi = 0.65 (pinned by the constant benchmark, results/gap_bound.md) x background stress
  all | dyn50 | dyn75 (background broadband SD above the cleaned release median / upper quartile)
  | jump75 (background median absolute minute-to-minute change above the cleaned release upper quartile).
Reference: the submitted recipe (old v2 pool with transients, W2 weights, output x 0.5; public 0.8090), refitted
per fold here, plus the same model without the halving.
Variants (all W1 = zero windows carry 0.65 of the weight; no post-hoc map):
  shape v1 | v2 | both  x  {base, +composite busy backgrounds (code/sim_v3.py), +shape features
  (code/features_v3.py), +both}.
Selection rule, fixed before the run: among variants without a post-hoc map, the smallest worst case over the
four stresses at pi = 0.65 on the primary validation. It becomes a submission candidate only if (a) that worst
case is below the reference's, (b) the paired (station, day) cluster-bootstrap 95 % interval of
(candidate - reference) at dyn75 lies below 0, and (c) its worst case on the secondary validation is also below
the reference's. Nothing is fitted or tuned on Test.csv; no leaderboard numbers enter the rule.
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import RESULTS, SEED, WORK
from evaluate import FOLDS, LGB_PARAMS, cols
from features import make_features
from features_v3 import make_features_v3, shape_features
from sim_v3 import clean_transient

PI = 0.65
STRESS = ["all", "dyn50", "dyn75", "jump75"]
M1_GROUPS = ["level", "temporal", "spectral", "excess"]


def feats(X, v3):
    X, _ = clean_transient(X)                     # same fixed rule as at test time
    return make_features_v3(X) if v3 else make_features(X)


def load_pool(name):
    d = np.load(WORK / f"sim_{name}.npz")
    m = pd.read_csv(WORK / f"sim_{name}_meta.csv", dtype={"station": str})
    return d["X"], d["y"], m


def stress_masks(dyn, jump, q):
    return {"all": np.ones(len(dyn), bool), "dyn50": dyn > q["dyn50"], "dyn75": dyn > q["dyn75"],
            "jump75": jump > q["jump75"]}


def wrmse_sc(y, p, keep, pi=PI):
    z, nz = (y == 0) & keep, (y > 0) & keep
    if z.sum() == 0 or nz.sum() == 0:
        return np.nan
    e = (y - p) ** 2
    return float(np.sqrt(pi * e[z].mean() + (1 - pi) * e[nz].mean()))


def paired_boot(y, p1, p0, keep, clusters, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(clusters, return_inverse=True)
    idx_by = [np.where(inv == k)[0] for k in range(len(u))]
    d = []
    for _ in range(n):
        pick = np.concatenate([idx_by[k] for k in rng.integers(0, len(u), len(u))])
        d.append(wrmse_sc(y[pick], p1[pick], keep[pick]) - wrmse_sc(y[pick], p0[pick], keep[pick]))
    d = np.array(d)
    return [float(np.nanquantile(d, 0.025)), float(np.nanquantile(d, 0.975))]


def main():
    t0 = time.time()
    bgc = np.load(WORK / "sa_windows_clean.npz")
    Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
    dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
    q = {"dyn50": float(np.quantile(dyn_bg, 0.5)), "dyn75": float(np.quantile(dyn_bg, 0.75)),
         "jump75": float(np.quantile(jump_bg, 0.75))}
    # pools
    pools = {k: load_pool(k) for k in ["train_v3c1", "train_v3c2", "train_v3k1", "train_v3k2", "val_v3c1", "val_v3c2"]}
    old = load_pool("train_v2")
    F = {}
    for k, (X, y, m) in pools.items():
        F[k] = feats(X, True)
    Fold = make_features(old[0])                  # reference recipe: old pool, old features, no cleaning
    m1 = cols(F["val_v3c2"], M1_GROUPS)
    m3 = m1 + [c for c in F["val_v3c2"].columns if c.startswith("shape_")]
    print("features done", round(time.time() - t0), "s", len(m1), len(m3), flush=True)

    vals = {}
    for vk in ["val_v3c2", "val_v3c1"]:
        X, y, m = pools[vk]
        bi = m["bg"].to_numpy()
        vals[vk] = dict(y=y, m=m, masks=stress_masks(dyn_bg[bi], jump_bg[bi], q),
                        clusters=(m["station"] + "_" + m["t0"].str[:10]).to_numpy())

    def train_sets(shape, comp):
        keys = {"v1": ["train_v3c1"], "v2": ["train_v3c2"], "both": ["train_v3c1", "train_v3c2"]}[shape]
        if comp:
            keys = keys + [k.replace("c", "k") for k in keys]
        Fs = pd.concat([F[k] for k in keys], ignore_index=True)
        ys = np.concatenate([pools[k][1] for k in keys])
        st = np.concatenate([pools[k][2]["station"].to_numpy() for k in keys])
        return Fs, ys, st

    variants = {}
    for shape in ["v2", "v1", "both"]:
        for comp in [False, True]:
            for v3 in [False, True]:
                variants[f"{shape}{'_comp' if comp else ''}{'_shape' if v3 else ''}"] = (shape, comp, v3)
    preds = {vk: {} for vk in vals}
    real_pred = {}
    Freal = feats(bgc["X"], True)
    st_real = bgc["station"]

    def w1(y):
        w = np.ones(len(y)); z = y == 0
        w[z] = PI / z.sum(); w[~z] = (1 - PI) / (~z).sum()
        return w / w.mean()

    # reference: submitted recipe (old pool, W2, M1 features)
    dyn_old = make_features(np.load(WORK / "sa_windows.npz")["X"])["temporal_tot_sd"].to_numpy()
    q50_old = np.quantile(dyn_old, 0.5)
    yo, mo = old[1], old[2]
    for vk in vals:
        preds[vk]["REF_W2"] = np.full(len(vals[vk]["y"]), np.nan)
    real_pred["REF_W2"] = np.full(len(st_real), np.nan)
    Fref_val = {vk: make_features(clean_transient(pools[vk][0])[0]) for vk in vals}
    Fref_real = make_features(clean_transient(bgc["X"])[0])
    allfits = [("REF_W2", None)] + list(variants.items())
    for name, spec in allfits:
        for vk in vals:
            preds[vk].setdefault(name, np.full(len(vals[vk]["y"]), np.nan))
        real_pred.setdefault(name, np.full(len(st_real), np.nan))
        if spec is None:
            Fs, ys, st = Fold, yo, mo["station"].to_numpy()
            cs = cols(Fold, M1_GROUPS)
        else:
            Fs, ys, st = train_sets(spec[0], spec[1])
            cs = m3 if spec[2] else m1
        for fold in FOLDS:
            tr = ~np.isin(st, fold)
            if spec is None:
                w = w1(ys[tr]) * np.where(dyn_old[mo["bg"].to_numpy()[tr]] > q50_old, 3.0, 1.0)
                w = w / w.mean()
            else:
                w = w1(ys[tr])
            mdl = lgb.LGBMRegressor(**LGB_PARAMS).fit(Fs.loc[tr, cs], ys[tr], sample_weight=w)
            for vk, V in vals.items():
                va = V["m"]["station"].isin(fold).to_numpy()
                if va.any():
                    Fv = F[vk] if spec is not None else Fref_val[vk]
                    preds[vk][name][va] = np.clip(mdl.predict(Fv.loc[va, cs]), 0, 1)
            rv = np.isin(st_real, fold)
            Fr = Freal if spec is not None else Fref_real
            real_pred[name][rv] = np.clip(mdl.predict(Fr.loc[rv, cs]), 0, 1)
        print(f"{name} done {time.time() - t0:.0f}s", flush=True)
    for vk in vals:
        preds[vk]["REF_W2_x0.5"] = 0.5 * preds[vk]["REF_W2"]
        preds[vk]["C0_const_0.1"] = np.full(len(vals[vk]["y"]), 0.1)
    real_pred["REF_W2_x0.5"] = 0.5 * real_pred["REF_W2"]

    # tables
    def table(vk):
        V = vals[vk]; rows = []
        for name, p in preds[vk].items():
            r = {"variant": name}
            for s in STRESS:
                r[s] = wrmse_sc(V["y"], p, V["masks"][s])
            r["worst"] = max(r[s] for s in STRESS)
            z = V["y"] == 0
            r["zero_mean_all"] = float(p[z].mean()); r["zero_mean_dyn75"] = float(p[z & V["masks"]["dyn75"]].mean())
            r["zero_mean_jump75"] = float(p[z & V["masks"]["jump75"]].mean())
            r["st07_rmse"] = float(np.sqrt(np.mean((V["y"] - p)[V["m"]["station"] == "07"] ** 2)))
            rows.append(r)
        return pd.DataFrame(rows).set_index("variant")
    T2, T1 = table("val_v3c2"), table("val_v3c1")
    ref = "REF_W2_x0.5"
    cand_pool = [k for k in variants]
    best = min(cand_pool, key=lambda k: T2.loc[k, "worst"])
    V = vals["val_v3c2"]
    ci = paired_boot(V["y"], preds["val_v3c2"][best], preds["val_v3c2"][ref], V["masks"]["dyn75"], V["clusters"])
    ci_all = paired_boot(V["y"], preds["val_v3c2"][best], preds["val_v3c2"][ref], V["masks"]["all"], V["clusters"])
    rule = {"a_worst_below_ref": bool(T2.loc[best, "worst"] < T2.loc[ref, "worst"]),
            "b_ci_dyn75_below_0": bool(ci[1] < 0), "c_secondary_below_ref": bool(T1.loc[best, "worst"] < T1.loc[ref, "worst"])}
    # shrink sweep for the best candidate (reported, not used by the rule)
    sweep = {}
    for lam in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        p = lam * preds["val_v3c2"][best]
        sweep[lam] = {s: wrmse_sc(V["y"], p, V["masks"][s]) for s in STRESS}
    realT = pd.DataFrame({k: pd.Series(v).groupby(st_real).mean() for k, v in real_pred.items()}).T
    pd.DataFrame({**{k: v for k, v in preds["val_v3c2"].items()}, "y": V["y"], "station": V["m"]["station"]}).to_csv(WORK / "oof_v3.csv", index=False)
    pd.DataFrame({"station": st_real, **real_pred}).to_csv(WORK / "real_pred_oof_v3.csv", index=False)

    fmt = lambda x: f"{x:.3f}"
    L = ["# Week 4: models that do not need the output halved (station-held-out, rebuilt validation)", "",
         f"Runtime {time.time() - t0:.0f} s. pi = {PI}. Cleaned-release thresholds: broadband SD median {q['dyn50']:.2f} dB, "
         f"upper quartile {q['dyn75']:.2f} dB; median |minute-to-minute change| upper quartile {q['jump75']:.2f} dB.", "",
         "## Primary validation (v2 envelopes, cleaned backgrounds): weighted RMSE", "",
         "| variant | all | dyn50 | dyn75 | jump75 | worst | mean pred y=0 (all / dyn75 / jump75) | St Francis RMSE |",
         "|---|---:|---:|---:|---:|---:|---|---:|"]
    for k, r in T2.sort_values("worst").iterrows():
        L.append(f"| {k} | " + " | ".join(fmt(r[s]) for s in STRESS) + f" | {fmt(r['worst'])} | "
                 f"{r['zero_mean_all']:.3f} / {r['zero_mean_dyn75']:.3f} / {r['zero_mean_jump75']:.3f} | {fmt(r['st07_rmse'])} |")
    L += ["", "## Secondary validation (v1 hard-edged envelopes, same backgrounds)", "",
          "| variant | all | dyn50 | dyn75 | jump75 | worst |", "|---|---:|---:|---:|---:|---:|"]
    for k, r in T1.sort_values("worst").iterrows():
        L.append(f"| {k} | " + " | ".join(fmt(r[s]) for s in STRESS) + f" | {fmt(r['worst'])} |")
    L += ["", f"## Selection (rule in the docstring)", "",
          f"Best variant without a post-hoc map: **{best}** (worst {T2.loc[best, 'worst']:.3f} vs reference {T2.loc[ref, 'worst']:.3f}; "
          f"secondary {T1.loc[best, 'worst']:.3f} vs {T1.loc[ref, 'worst']:.3f}).",
          f"Paired cluster bootstrap (2,000 resamples of (station, day)), candidate - reference: dyn75 {ci[0]:+.3f} to {ci[1]:+.3f}; "
          f"all backgrounds {ci_all[0]:+.3f} to {ci_all[1]:+.3f}.", f"Rule: {rule} -> {'CANDIDATE' if all(rule.values()) else 'not a candidate'}", "",
          f"Output scale sweep for {best} (reported only):", "", "| lambda | " + " | ".join(STRESS) + " |", "|---|" + "---:|" * len(STRESS)]
    for lam, r in sweep.items():
        L.append(f"| {lam} | " + " | ".join(fmt(r[s]) for s in STRESS) + " |")
    L += ["", "## Mean prediction on real released windows, by station (each station predicted by the fold model that did not see it)", "",
          "| variant | " + " | ".join(realT.columns) + " |", "|---|" + "---:|" * len(realT.columns)]
    for k, r in realT.iterrows():
        L.append(f"| {k} | " + " | ".join(f"{v:.3f}" for v in r) + " |")
    (RESULTS / "robust_v3.md").write_text("\n".join(L) + "\n")
    (RESULTS / "robust_v3.json").write_text(json.dumps({"q": q, "best": best, "rule": rule, "ci_dyn75": ci, "ci_all": ci_all,
                                                        "primary": T2.round(4).to_dict(orient="index"),
                                                        "secondary": T1.round(4).to_dict(orient="index"),
                                                        "sweep": sweep, "real_by_station": realT.round(4).to_dict(orient="index"),
                                                        "runtime_s": time.time() - t0}, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
