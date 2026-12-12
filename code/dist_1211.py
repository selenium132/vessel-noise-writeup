"""Distribution of predicted share over all real windows (read-only; writes results/dist_1211.json)."""
import json, numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1]
o = pd.read_csv(R/"work"/"real_pred_oof_v3.csv", dtype={"station": str})
s = o["REF_W2_x0.5"].to_numpy()
out = dict(n=int(len(s)), q10=float(np.quantile(s,.1)), q50=float(np.quantile(s,.5)), q90=float(np.quantile(s,.9)), q99=float(np.quantile(s,.99)),
           frac_lt_0p01=float((s<0.01).mean()), frac_lt_0p05=float((s<0.05).mean()), frac_gt_0p2=float((s>0.2).mean()), mean=float(s.mean()))
(R/"results"/"dist_1211.json").write_text(json.dumps(out, indent=1)); print(out)
