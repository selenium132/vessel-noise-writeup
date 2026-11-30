# Exp 126 B-2: passage-like natural zero windows, selection=coh (station-held-out, time-split backgrounds, v2)

wrmse at pi=0.65 over all windows of each validation set. nat_* = zero windows are passage-like release windows (top quartile per station of the v2 out-of-fold prediction), additions on random backgrounds; natbg_* = additions also on passage-like backgrounds. A = channel amplitude of the additions.

## shrink x1.0

| train | std_A6 | nat_A0 | natbg_A0 | nat_A6 | natbg_A6 | std_A6 dyn75 | zero mean @nat_A0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A6 | 0.174 | 0.253 | 0.270 | 0.257 | 0.270 | 0.286 | 0.210 |
| A0 | 0.157 | 0.222 | 0.238 | 0.227 | 0.239 | 0.251 | 0.169 |
| A6+natzero | 0.151 | 0.203 | 0.220 | 0.206 | 0.220 | 0.234 | 0.156 |
| A0+natzero | 0.146 | 0.192 | 0.210 | 0.198 | 0.211 | 0.229 | 0.136 |
| A0+natzero+natadd | 0.156 | 0.207 | 0.223 | 0.212 | 0.225 | 0.250 | 0.145 |
| A6+natzero+natadd | 0.158 | 0.214 | 0.232 | 0.218 | 0.232 | 0.253 | 0.163 |

## shrink x0.5

| train | std_A6 | nat_A0 | natbg_A0 | nat_A6 | natbg_A6 | std_A6 dyn75 | zero mean @nat_A0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A6 | 0.172 | 0.192 | 0.193 | 0.199 | 0.193 | 0.205 | 0.105 |
| A0 | 0.173 | 0.185 | 0.185 | 0.192 | 0.185 | 0.197 | 0.085 |
| A6+natzero | 0.168 | 0.177 | 0.179 | 0.184 | 0.178 | 0.190 | 0.078 |
| A0+natzero | 0.171 | 0.178 | 0.177 | 0.186 | 0.178 | 0.190 | 0.068 |
| A0+natzero+natadd | 0.174 | 0.182 | 0.181 | 0.190 | 0.183 | 0.195 | 0.073 |
| A6+natzero+natadd | 0.170 | 0.181 | 0.182 | 0.187 | 0.181 | 0.193 | 0.081 |

## paired cluster bootstrap 95 % (candidate minus A6; negative = candidate better)

- A0+natzero+natadd - A6 @ nat_A0: [-0.052, -0.040]
- A6+natzero - A6 @ nat_A0: [-0.057, -0.044]
- A0+natzero - A6 @ nat_A0: [-0.068, -0.053]
- A0+natzero+natadd - A6 @ nat_A6: [-0.051, -0.038]
- A6+natzero - A6 @ nat_A6: [-0.058, -0.044]
- A0+natzero - A6 @ nat_A6: [-0.067, -0.051]
- A0+natzero+natadd - A6 @ natbg_A0: [-0.052, -0.041]
- A6+natzero - A6 @ natbg_A0: [-0.056, -0.043]
- A0+natzero - A6 @ natbg_A0: [-0.067, -0.053]
- A0+natzero+natadd - A6 @ std_A6: [-0.026, -0.011]
- A6+natzero - A6 @ std_A6: [-0.029, -0.018]
- A0+natzero - A6 @ std_A6: [-0.035, -0.021]

runtime 209 s; passage-like windows train/val [2313, 1079]
