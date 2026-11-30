# Exp 126 B-2: passage-like natural zero windows (station-held-out, time-split backgrounds, v2)

wrmse at pi=0.65 over all windows of each validation set. nat_* = zero windows are passage-like release windows (top quartile per station of the v2 out-of-fold prediction), additions on random backgrounds; natbg_* = additions also on passage-like backgrounds. A = channel amplitude of the additions.

## shrink x1.0

| train | std_A6 | nat_A0 | natbg_A0 | nat_A6 | natbg_A6 | std_A6 dyn75 | zero mean @nat_A0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A6 | 0.174 | 0.247 | 0.262 | 0.251 | 0.265 | 0.286 | 0.226 |
| A0 | 0.157 | 0.219 | 0.233 | 0.224 | 0.237 | 0.251 | 0.184 |
| A6+natzero | 0.155 | 0.211 | 0.226 | 0.214 | 0.229 | 0.247 | 0.180 |
| A0+natzero | 0.147 | 0.197 | 0.211 | 0.202 | 0.215 | 0.233 | 0.156 |
| A0+natzero+natadd | 0.150 | 0.194 | 0.207 | 0.199 | 0.210 | 0.239 | 0.150 |
| A6+natzero+natadd | 0.156 | 0.212 | 0.226 | 0.214 | 0.229 | 0.247 | 0.183 |

## shrink x0.5

| train | std_A6 | nat_A0 | natbg_A0 | nat_A6 | natbg_A6 | std_A6 dyn75 | zero mean @nat_A0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A6 | 0.172 | 0.190 | 0.191 | 0.197 | 0.191 | 0.205 | 0.113 |
| A0 | 0.173 | 0.184 | 0.185 | 0.191 | 0.185 | 0.197 | 0.092 |
| A6+natzero | 0.169 | 0.180 | 0.181 | 0.186 | 0.181 | 0.193 | 0.090 |
| A0+natzero | 0.172 | 0.179 | 0.179 | 0.187 | 0.180 | 0.192 | 0.078 |
| A0+natzero+natadd | 0.172 | 0.179 | 0.178 | 0.186 | 0.179 | 0.192 | 0.075 |
| A6+natzero+natadd | 0.170 | 0.180 | 0.181 | 0.187 | 0.180 | 0.193 | 0.092 |

## paired cluster bootstrap 95 % (candidate minus A6; negative = candidate better)

- A0+natzero+natadd - A6 @ nat_A0: [-0.059, -0.048]
- A6+natzero - A6 @ nat_A0: [-0.040, -0.031]
- A0+natzero - A6 @ nat_A0: [-0.058, -0.044]
- A0+natzero+natadd - A6 @ nat_A6: [-0.057, -0.046]
- A6+natzero - A6 @ nat_A6: [-0.041, -0.032]
- A0+natzero - A6 @ nat_A6: [-0.055, -0.042]
- A0+natzero+natadd - A6 @ natbg_A0: [-0.060, -0.048]
- A6+natzero - A6 @ natbg_A0: [-0.041, -0.031]
- A0+natzero - A6 @ natbg_A0: [-0.058, -0.044]
- A0+natzero+natadd - A6 @ std_A6: [-0.030, -0.018]
- A6+natzero - A6 @ std_A6: [-0.024, -0.014]
- A0+natzero - A6 @ std_A6: [-0.033, -0.020]

runtime 203 s; passage-like windows train/val [3002, 1470]
