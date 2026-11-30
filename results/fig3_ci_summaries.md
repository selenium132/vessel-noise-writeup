# Figure 3 intervals, weak-addition failures, pred_contrib over all stations

Sources: work/real_pred_oof_v2_M1_gbm_all.csv (cross-fitted by station), work/oof_v3.csv (REF_W2_x0.5, rebuilt validation), work/sa_windows_clean.npz. Intervals: 1000 resamples of (station, day) blocks. No interpolation.

## Station mean of predicted share (real windows, no addition)

| station | windows | days | mean | 95 % |
|---|---:|---:|---:|---|
| 01 | 4500 | 728 | 0.078 | 0.073-0.082 |
| 02 | 1500 | 31 | 0.032 | 0.026-0.039 |
| 03 | 456 | 19 | 0.113 | 0.093-0.130 |
| 04 | 1572 | 66 | 0.109 | 0.094-0.123 |
| 05 | 4500 | 289 | 0.052 | 0.046-0.058 |
| 06 | 317 | 14 | 0.110 | 0.102-0.119 |
| 07 | 1500 | 142 | 0.361 | 0.344-0.379 |
| 09 | 300 | 4 | 0.092 | 0.050-0.118 |
| 10 | 244 | 3 | 0.022 | 0.021-0.026 |
| 13 | 3000 | 103 | 0.056 | 0.050-0.062 |

Station x hour cells: 240, blank (<3 days) 11, median interval width 0.045.

## Weak additions: submitted model W2 x 0.5 on the rebuilt validation set (3,000 windows)

| bin | n | mean y | mean pred | bias (95 %) | RMSE (95 %) | const 0.1 RMSE |
|---|---:|---:|---:|---|---|---:|
| zero (y=0) | 852 | 0.000 | 0.039 | +0.039 (+0.033, +0.045) | 0.075 (0.066-0.084) | 0.100 |
| weak (0<y<0.05) | 502 | 0.026 | 0.058 | +0.032 (+0.024, +0.040) | 0.076 (0.066-0.086) | 0.075 |
| small (0.05<=y<0.2) | 505 | 0.107 | 0.089 | -0.019 (-0.026, -0.010) | 0.076 (0.070-0.083) | 0.044 |
| large (y>=0.2) | 1141 | 0.589 | 0.271 | -0.318 (-0.328, -0.308) | 0.357 (0.348-0.366) | 0.538 |

Weak by envelope: {"cpa": {"n": 168, "mean_pred": 0.0669739441987796, "mean_y": 0.026692982410124817}, "step": {"n": 166, "mean_pred": 0.050766438181661176, "mean_y": 0.02594769136809194}, "taper": {"n": 168, "mean_pred": 0.055139001049288705, "mean_y": 0.025351258488877305}}

Weak by coverage bin: {"(-0.01, 0.2]": {"n": 134, "mean_pred": 0.045108973341643904, "mean_y": 0.026530255133028126}, "(0.2, 0.5]": {"n": 124, "mean_pred": 0.05663886397457967, "mean_y": 0.024821884371903098}, "(0.5, 1.0]": {"n": 244, "mean_pred": 0.06505894253771749, "mean_y": 0.02630238273849945}}

Weak by station (n, mean pred): {"01": {"n": 126, "mean_pred": 0.058371914777797636}, "02": {"n": 46, "mean_pred": 0.027307862055836574}, "03": {"n": 13, "mean_pred": 0.017381672901315502}, "04": {"n": 42, "mean_pred": 0.08570625073006767}, "05": {"n": 121, "mean_pred": 0.042142577989950025}, "06": {"n": 9, "mean_pred": 0.13758595510919897}, "07": {"n": 33, "mean_pred": 0.1943974079525751}, "09": {"n": 6, "mean_pred": 0.03482554988623773}, "10": {"n": 9, "mean_pred": 0.03231979385840052}, "13": {"n": 97, "mean_pred": 0.033536957790057186}}

## pred_contrib by feature group, mean over real windows per station (raw model output, before clipping; cross-fitted)

```
         level  temporal  spectral  excess   base  raw_pred  windows
station                                                             
01      -0.013    -0.108    -0.034  -0.019  0.245     0.070     4500
02      -0.012    -0.123    -0.040  -0.037  0.241     0.029     1500
03       0.009    -0.136    -0.009  -0.053  0.240     0.046      456
04       0.068    -0.150    -0.030  -0.021  0.241     0.107     1572
05      -0.008    -0.114    -0.030  -0.039  0.242     0.051     4500
06       0.017    -0.114     0.145  -0.080  0.240     0.207      317
07       0.059    -0.056     0.105   0.012  0.240     0.361     1500
09      -0.004    -0.157     0.062  -0.049  0.241     0.092      300
10      -0.028    -0.111    -0.052  -0.032  0.242     0.019      244
13      -0.039    -0.101    -0.023  -0.026  0.242     0.052     3000
```
