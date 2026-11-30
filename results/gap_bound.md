# Prior-only bound on the public RMSE

Validation: sim v2, station-held-out OOF (work/oof_val_v2.csv). RMSE inside each target bin; the bound row adds the 97.5 % point of the cluster-bootstrap (station, day) distribution of the max.

| target bin | n | M1_gbm_all | M2_gbm_all_plus_cells | C0_const_0.1 |
|---|---:|---:|---:|---:|
| 0 | 852 | 0.170 | 0.163 | 0.100 |
| (0,0.03] | 321 | 0.172 | 0.171 | 0.082 |
| (0.03,0.1] | 445 | 0.173 | 0.170 | 0.046 |
| (0.1,0.2] | 241 | 0.150 | 0.140 | 0.054 |
| (0.2,0.3] | 159 | 0.173 | 0.173 | 0.150 |
| (0.3,0.5] | 270 | 0.147 | 0.143 | 0.302 |
| (0.5,0.7] | 278 | 0.146 | 0.147 | 0.505 |
| (0.7,1] | 434 | 0.158 | 0.162 | 0.730 |

| model | prior-only upper bound on RMSE (max bin, n>=40) | bootstrap 97.5 % of the max | public RMSE |
|---|---:|---:|---:|
| M1_gbm_all | 0.173 | 0.202 | - |
| M2_gbm_all_plus_cells | 0.173 | 0.200 | 0.3072 (submitted 10/23) |
| C0_const_0.1 | 0.730 | 0.735 | 0.2461 (organiser benchmark) |

## What the constant benchmark says about the public split

1 - RMSE(0.1) = 0.7539 gives E[(y - 0.1)^2] = 0.2461^2 = 0.0606, so E[y^2] = 0.0506 + 0.2 E[y].
With 0 <= y <= 1 (E[y^2] <= E[y] and E[y^2] >= E[y]^2): 0.063 <= E[y] <= 0.346.
Zero fraction implied when the non-zero shares follow a given density g (pi = 1 - 0.0506 / (E[s^2] - 0.2 E[s])):

| non-zero density | E[s] | implied zero fraction pi | implied E[y] |
|---|---:|---:|---:|
| ours (validation non-zero windows) | 0.344 | 0.65 | 0.120 |
| uniform(0,1) | 0.499 | 0.78 | 0.109 |
| SNR uniform -30..10 dB | 0.261 | 0.54 | 0.120 |
| SNR uniform -10..10 dB | 0.501 | 0.77 | 0.114 |
| SNR uniform -20..0 dB | 0.149 | impossible (needs more than 100 % non-zero) | - |
