# Week 4, second pass: station-spectrum-free features

Runtime 199 s. Same scenarios as results/robust_v3.md (reference REF_W2_x0.5 worst 0.180 primary / 0.193 secondary).

| variant | all | dyn50 | dyn75 | jump75 | worst | worst (v1 val) | mean pred y=0 dyn75 | St Francis val RMSE | St Francis real mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1_rel_norm | 0.158 | 0.181 | 0.213 | 0.189 | 0.213 | 0.207 | 0.127 | 0.252 | 0.098 |
| v1_rel_norm_busy3 | 0.164 | 0.182 | 0.213 | 0.192 | 0.213 | 0.201 | 0.126 | 0.258 | 0.108 |
| v1_rel_norm_reg | 0.157 | 0.181 | 0.214 | 0.188 | 0.214 | 0.208 | 0.131 | 0.259 | 0.098 |
| v1_rel_norm_shapeT | 0.160 | 0.183 | 0.216 | 0.190 | 0.216 | 0.211 | 0.131 | 0.262 | 0.101 |
| both_rel_norm_reg | 0.141 | 0.181 | 0.225 | 0.181 | 0.225 | 0.249 | 0.155 | 0.231 | 0.116 |
| both_rel_norm | 0.142 | 0.182 | 0.228 | 0.180 | 0.228 | 0.254 | 0.157 | 0.221 | 0.120 |

Best: **v1_rel_norm**. Paired bootstrap (candidate - reference) at dyn75: +0.014 to +0.052. Rule {'a_worst_below_ref': False, 'b_ci_dyn75_below_0': False, 'c_secondary_below_ref': False} -> not a candidate

Output scale sweep for v1_rel_norm (reported only):

| lambda | all | dyn50 | dyn75 | jump75 |
|---|---:|---:|---:|---:|
| 0.5 | 0.190 | 0.193 | 0.197 | 0.196 |
| 0.6 | 0.178 | 0.185 | 0.193 | 0.188 |
| 0.7 | 0.168 | 0.179 | 0.193 | 0.184 |
| 0.8 | 0.161 | 0.176 | 0.196 | 0.182 |
| 0.9 | 0.158 | 0.177 | 0.203 | 0.184 |
| 1.0 | 0.158 | 0.181 | 0.213 | 0.189 |

Mean prediction on real released windows by station (out-of-station fold models):

| variant | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 09 | 10 | 13 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1_rel_norm | 0.057 | 0.035 | 0.035 | 0.026 | 0.058 | 0.090 | 0.098 | 0.024 | 0.040 | 0.058 |
| both_rel_norm | 0.070 | 0.035 | 0.031 | 0.027 | 0.048 | 0.041 | 0.120 | 0.020 | 0.042 | 0.077 |
| v1_rel_norm_busy3 | 0.056 | 0.036 | 0.041 | 0.028 | 0.065 | 0.116 | 0.108 | 0.025 | 0.036 | 0.057 |
| v1_rel_norm_shapeT | 0.057 | 0.037 | 0.032 | 0.029 | 0.062 | 0.083 | 0.101 | 0.029 | 0.038 | 0.058 |
| v1_rel_norm_reg | 0.055 | 0.033 | 0.031 | 0.029 | 0.054 | 0.060 | 0.098 | 0.030 | 0.041 | 0.060 |
| both_rel_norm_reg | 0.069 | 0.032 | 0.028 | 0.025 | 0.044 | 0.032 | 0.116 | 0.020 | 0.041 | 0.078 |
