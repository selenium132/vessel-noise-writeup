# Shape (v1 hard-edged vs v2 smooth) vs background noisiness: separating the two hypotheses

Nothing fitted on Test.csv. Background-stress thresholds (release windows' own broadband temporal SD): median 1.98 dB, upper quartile 3.89 dB.

## Part A: existing M1 OOF (no retraining) -- mean prediction on zero-addition (y=0) windows, by background stress

| passage shape used to simulate+train | all backgrounds | > median (dyn50) | > upper quartile (dyn75) | zero-window n (all/dyn50/dyn75) |
|---|---:|---:|---:|---|
| v1 hard-edged | 0.100 | 0.136 | 0.197 | 929/419/210 |
| v2 smooth envelope | 0.096 | 0.156 | 0.221 | 852/375/197 |

If the two rows are close, busy backgrounds inflate the prediction on true-zero windows by a similar amount regardless of which passage envelope the model was trained on -- i.e. the effect is driven by the background, not by the v1/v2 envelope choice.

## Part A: weighted RMSE at pi=0.65 by background stress (existing OOF, no retrain)

| shape | 0.65_all | 0.65_dyn50 | 0.65_dyn75 |
|---|---:|---:|---:|
| v1 hard-edged | 0.158 | 0.202 | 0.253 |
| v2 smooth envelope | 0.167 | 0.227 | 0.281 |

## Part B: W2 scheme retrained from scratch on v1 vs v2 (same recipe as robust_eval.py)

Runtime 50.9 s (both shapes, 5 folds each).

| shape | 0.65_all | 0.65_dyn50 | 0.65_dyn75 | mean pred on zero windows, dyn75 |
|---|---:|---:|---:|---:|
| v1 hard-edged, W2 | 0.141 | 0.175 | 0.214 | 0.150 |
| v2 smooth, W2 | 0.155 | 0.203 | 0.250 | 0.185 |

## Part B: best shrink factor at pi=0.65, dyn75 (worst-case background stress), both shapes

| shape | shrink | 0.65_all | 0.65_dyn50 | 0.65_dyn75 |
|---|---|---:|---:|---:|
| v1 hard-edged, W2 | shrink0.6 | 0.153 | 0.160 | 0.174 |
| v2 smooth, W2 | shrink0.5 | 0.168 | 0.173 | 0.184 |

## Cluster-bootstrap 95% CI (2000 resamples of (station, day) blocks) at pi=0.65, dyn75
comparing the candidate (v1 W2 shrink0.6) to the already-submitted model (v2 W2 shrink0.5)

| variant | mean wrmse | 95% CI |
|---|---:|---|
| v1_shrink0.6 | 0.174 | 0.163-0.184 |
| v2_shrink0.5 (submitted) | 0.184 | 0.173-0.194 |

CIs overlap -> the difference is not clearly resolved by this check.


For reference, the already-submitted v2 W2 x shrink0.5 scored public 0.8090 (RMSE 0.191); its own rebuilt-validation worst case at pi=0.65/dyn75 was 0.184 (results/robust_eval.md). If v1's best-shrink dyn75 number above is close to v2's 0.184-0.185 range, the passage-envelope choice (v1 vs v2) does not change how much the busy-background robustness fix is needed or how well it works -- supporting H_bg (background noisiness) over H_shape (envelope mismatch) as the dominant, actionable driver of the validation-to-public gap.

