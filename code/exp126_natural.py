"""Strategy 126 B, experiment 2: are the zero windows of the test "natural passages"?

Facts this builds on: (1) code/exp126_channel.py -- with backgrounds held out by *time* (same sites, later
periods; that is how the test is described) the unshrunk M1 reaches wrmse 0.10 (all) / 0.16 (busy quartile)
at pi=0.65, but the submitted unshrunk recipe scored RMSE 0.305 on the public LB; station-held-out busy
backgrounds (0.25) were closer. So test backgrounds are harder than "later periods of the release".
(2) Rules text: "A zero target means no controlled addition; the original background may still contain
naturally occurring vessel sounds." (3) Test.csv descriptive statistic (results/shift_describe.md): only 4.5 %
of test windows have broadband SD < 1 dB versus 23.8 % of release windows.
Hypothesis H3: many test zero windows are busy, passage-like natural periods; the target is the *added
reference*, so a model must tell the added ONC/VTUAD component from natural SA activity. Then training with
natural passage-like release windows labelled 0, and keeping the reference's own spectrum (small channel
randomisation A), should help on a validation whose zero windows are passage-like.
"Passage-like" = top quartile within each station of the station-held-out out-of-fold prediction of the v2
model on real unadded windows (work/real_pred_oof_v3.csv, column v2) -- no Test.csv values used.
Evaluation is station-held-out (FOLDS) and background-time-split (train backgrounds from the first 70 %,
validation from the last 30 %), VTUAD frozen split.  Metric: wrmse at pi=0.65.
Run: nice -n 19 .venv/bin/python code/exp126_natural.py -> results/exp126_natural.md/.json
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import simulate  # noqa: E402
from common import RESULTS, SEED, WORK  # noqa: E402
from evaluate import FOLDS, LGB_PARAMS, cols  # noqa: E402
from features import make_features  # noqa: E402
from robust_v3 import M1_GROUPS, PI, stress_masks, wrmse_sc, paired_boot  # noqa: E402
from sim_v3 import clean_backgrounds, clean_transient  # noqa: E402
from features_v3 import shape_features  # noqa: E402
from exp126_channel import make_shape_fn, w1  # noqa: E402

LGB = dict(LGB_PARAMS, n_estimators=400, learning_rate=0.05)
SELECT = sys.argv[1] if len(sys.argv) > 1 else "oof"
TAG = "" if SELECT == "oof" else "_" + SELECT


def main():
    t0 = time.time()
    simulate.SIM_VERSION = "v2"
    bg = clean_backgrounds()
    v = np.load(WORK / "vtuad_segments.npz")
    P, off = v["P"].astype(np.float64), v["offsets"]
    P_list = [P[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    split = v["split"]
    trc, vac = np.where(split == "train")[0], np.where(split != "train")[0]
    df = pd.DataFrame(dict(station=bg["station"], recorder=bg["recorder"], t0=pd.to_datetime(bg["t0"])))
    df["rank"] = df.groupby(["station", "recorder"])["t0"].rank(pct=True)
    tr_idx, va_idx = np.where(df["rank"] <= 0.7)[0], np.where(df["rank"] > 0.7)[0]
    Fb = make_features(bg["X"]); Sb = shape_features(bg["X"])
    if SELECT == "oof":
        score = pd.read_csv(WORK / "real_pred_oof_v3.csv", dtype={"station": str})["v2"].to_numpy()
        natural = score > pd.Series(score).groupby(bg["station"]).transform(lambda s: s.quantile(0.75)).to_numpy()
    else:   # "coh": fixed rule on the window's own statistics -- bands rise and fall together and the
        # broadband level moves (top quartile of band coherence and above-median broadband SD, per station)
        coh = Fb["temporal_band_coherence"].to_numpy(); sd = Fb["temporal_tot_sd"].to_numpy()
        g = pd.DataFrame(dict(st=bg["station"], coh=coh, sd=sd)).groupby("st")
        natural = (coh > g["coh"].transform(lambda s: s.quantile(0.75)).to_numpy()) & \
                  (sd > g["sd"].transform("median").to_numpy())
    nat_tr, nat_va = tr_idx[natural[tr_idx]], va_idx[natural[va_idx]]
    dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
    q = {"dyn50": float(np.quantile(dyn_bg, 0.5)), "dyn75": float(np.quantile(dyn_bg, 0.75)),
         "jump75": float(np.quantile(jump_bg, 0.75))}
    print(f"natural train {len(nat_tr)} val {len(nat_va)}; broadband SD<1 dB: natural {np.mean(dyn_bg[natural] < 1):.3f} "
          f"other {np.mean(dyn_bg[~natural] < 1):.3f}", flush=True)

    def feats(X):
        return make_features(clean_transient(X)[0])

    def pool(A, idx, clips, reps, seed, n_max=None, p_zero=None):
        simulate.passage_shape = make_shape_fn(A)
        old = simulate.P_ZERO
        if p_zero is not None:
            simulate.P_ZERO = p_zero
        X, y, m = simulate.build(bg, idx, clips, P_list, reps, np.random.default_rng(seed), n_max=n_max)
        simulate.P_ZERO = old
        return feats(X), y, m

    def zeros(idx):
        X = bg["X"][idx]
        m = pd.DataFrame(dict(bg=idx, station=bg["station"][idx], t0=bg["t0"][idx].astype(str)))
        return feats(X), np.zeros(len(idx)), m

    def cat(*parts):
        return (pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts]),
                pd.concat([p[2][["bg", "station", "t0"]] for p in parts], ignore_index=True))

    # validation sets
    vals = {}
    std = pool(6.0, va_idx, vac, 1, SEED + 506, n_max=simulate.N_VAL)
    vals["std_A6"] = std
    for A in (0.0, 6.0):
        add = pool(A, va_idx, vac, 1, SEED + 700 + int(A), n_max=1500, p_zero=0.0)
        vals[f"nat_A{A:g}"] = cat(add, zeros(nat_va))
        # harder: the addition sits on a passage-like background too
        add2 = pool(A, nat_va, vac, 2, SEED + 800 + int(A), n_max=1500, p_zero=0.0)
        vals[f"natbg_A{A:g}"] = cat(add2, zeros(nat_va))
    print("vals", {k: (len(v[1]), round(float(np.mean(v[1] == 0)), 2)) for k, v in vals.items()}, f"{time.time() - t0:.0f}s", flush=True)

    # training pools
    base6 = pool(6.0, tr_idx, trc, 2, SEED + 106)
    base0 = pool(0.0, tr_idx, trc, 2, SEED + 100)
    natz = zeros(np.repeat(nat_tr, 2))
    nat_add0 = pool(0.0, nat_tr, trc, 3, SEED + 300, p_zero=0.0)
    nat_add6 = pool(6.0, nat_tr, trc, 3, SEED + 306, p_zero=0.0)
    trains = {"A6": base6, "A0": base0, "A6+natzero": cat(base6, natz), "A0+natzero": cat(base0, natz),
              "A0+natzero+natadd": cat(base0, natz, nat_add0), "A6+natzero+natadd": cat(base6, natz, nat_add6)}
    print("trains", {k: len(v[1]) for k, v in trains.items()}, f"{time.time() - t0:.0f}s", flush=True)

    cs = cols(vals["std_A6"][0], M1_GROUPS)
    preds = {k: {vk: np.full(len(vv[1]), np.nan) for vk, vv in vals.items()} for k in trains}
    for name, (F, y, m) in trains.items():
        st = m["station"].astype(str).to_numpy()
        for fold in FOLDS:
            tr = ~np.isin(st, fold)
            mdl = lgb.LGBMRegressor(**LGB).fit(F.loc[tr, cs], y[tr], sample_weight=w1(y[tr]))
            for vk, (Fv, yv, mv) in vals.items():
                va = mv["station"].astype(str).isin(fold).to_numpy()
                if va.any():
                    preds[name][vk][va] = np.clip(mdl.predict(Fv.loc[va, cs]), 0, 1)
        print(f"fit {name} {time.time() - t0:.0f}s", flush=True)

    rows = []
    for name in trains:
        for vk, (Fv, yv, mv) in vals.items():
            bi = mv["bg"].to_numpy()
            masks = stress_masks(dyn_bg[bi], jump_bg[bi], q)
            for lam in (1.0, 0.5):
                p = lam * preds[name][vk]
                z = yv == 0
                rows.append(dict(train=name, val=vk, shrink=lam, all=wrmse_sc(yv, p, masks["all"]),
                                 dyn75=wrmse_sc(yv, p, masks["dyn75"]), zero_mean=float(p[z].mean()),
                                 nz_corr=float(np.corrcoef(p[~z], yv[~z])[0, 1])))
    T = pd.DataFrame(rows)
    boots = {}
    for vk in ("nat_A0", "nat_A6", "natbg_A0", "std_A6"):
        Fv, yv, mv = vals[vk]
        cl = (mv["station"].astype(str) + "_" + mv["t0"].astype(str).str[:10]).to_numpy()
        keep = np.ones(len(yv), bool)
        for a in ("A0+natzero+natadd", "A6+natzero", "A0+natzero"):
            boots[f"{a} - A6 @ {vk}"] = paired_boot(yv, preds[a][vk], preds["A6"][vk], keep, cl, n=1000)
    out = dict(rows=rows, boots=boots, runtime_s=round(time.time() - t0), n_nat=[int(len(nat_tr)), int(len(nat_va))])
    (RESULTS / f"exp126_natural{TAG}.json").write_text(json.dumps(out, indent=1))
    L = [f"# Exp 126 B-2: passage-like natural zero windows, selection={SELECT} (station-held-out, time-split backgrounds, v2)", "",
         "wrmse at pi=0.65 over all windows of each validation set. nat_* = zero windows are passage-like release "
         "windows (top quartile per station of the v2 out-of-fold prediction), additions on random backgrounds; "
         "natbg_* = additions also on passage-like backgrounds. A = channel amplitude of the additions.", ""]
    for lam in (1.0, 0.5):
        L += [f"## shrink x{lam}", "", "| train | " + " | ".join(vals) + " | std_A6 dyn75 | zero mean @nat_A0 |",
              "|---|" + "---:|" * (len(vals) + 2)]
        for name in trains:
            sub = T[(T.train == name) & (T.shrink == lam)].set_index("val")
            L.append(f"| {name} | " + " | ".join(f"{sub.loc[vk, 'all']:.3f}" for vk in vals) +
                     f" | {sub.loc['std_A6', 'dyn75']:.3f} | {sub.loc['nat_A0', 'zero_mean']:.3f} |")
        L.append("")
    L += ["## paired cluster bootstrap 95 % (candidate minus A6; negative = candidate better)", ""]
    L += [f"- {k}: [{a:+.3f}, {b:+.3f}]" for k, (a, b) in boots.items()]
    L += ["", f"runtime {out['runtime_s']} s; passage-like windows train/val {out['n_nat']}"]
    (RESULTS / f"exp126_natural{TAG}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
