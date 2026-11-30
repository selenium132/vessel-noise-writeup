# Rebuilt validation and robust variants (week 3)

Out-of-station validation windows 3000 (sim v2). Background stress uses the original background's broadband temporal SD: release median 1.98 dB, upper quartile 3.89 dB. Runtime 266 s.

## Base models under the rebuilt scenarios (RMSE)

| variant | 0.30_all | 0.30_dyn50 | 0.30_dyn75 | 0.50_all | 0.50_dyn50 | 0.50_dyn75 | 0.65_all | 0.65_dyn50 | 0.65_dyn75 | 0.80_all | 0.80_dyn50 | 0.80_dyn75 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0_const_0.1 | 0.334 | 0.327 | 0.322 | 0.288 | 0.282 | 0.277 | 0.247 | 0.242 | 0.238 | 0.198 | 0.194 | 0.192 |
| M1_W0_prev | 0.164 | 0.214 | 0.259 | 0.166 | 0.221 | 0.272 | 0.167 | 0.227 | 0.281 | 0.168 | 0.232 | 0.290 |
| M2_W0_prev | 0.161 | 0.209 | 0.253 | 0.161 | 0.216 | 0.264 | 0.162 | 0.220 | 0.273 | 0.162 | 0.225 | 0.281 |
| M1_W1_pi65 | 0.160 | 0.203 | 0.243 | 0.158 | 0.206 | 0.251 | 0.156 | 0.208 | 0.257 | 0.154 | 0.210 | 0.263 |
| M1_W2_pi65_busy3 | 0.162 | 0.199 | 0.237 | 0.158 | 0.201 | 0.244 | 0.155 | 0.203 | 0.250 | 0.152 | 0.204 | 0.256 |

## Best 15 variants by worst case at pi = 0.65 (all / dyn50 / dyn75)

| variant | 0.65 all | 0.65 dyn50 | 0.65 dyn75 | worst over all 12 |
|---|---:|---:|---:|---:|
| M1_W2_pi65_busy3|shrink0.5 | 0.168 | 0.173 | 0.184 | 0.225 |
| M1_W2_pi65_busy3|shrink0.6_snap0.1 | 0.155 | 0.167 | 0.185 | 0.209 |
| M1_W2_pi65_busy3|shrink0.6 | 0.154 | 0.167 | 0.185 | 0.209 |
| M1_W1_pi65|shrink0.5 | 0.166 | 0.174 | 0.186 | 0.225 |
| M1_W1_pi65|shrink0.6_snap0.1 | 0.154 | 0.168 | 0.188 | 0.212 |
| M1_W1_pi65|shrink0.6 | 0.153 | 0.169 | 0.188 | 0.211 |
| M1_W2_pi65_busy3|shrink0.4 | 0.184 | 0.185 | 0.189 | 0.254 |
| M1_W1_pi65|shrink0.4 | 0.183 | 0.185 | 0.190 | 0.252 |
| M2_W0_prev|shrink0.5 | 0.167 | 0.177 | 0.191 | 0.227 |
| M1_W2_pi65_busy3|shrink0.7_snap0.15 | 0.147 | 0.167 | 0.193 | 0.203 |
| M2_W0_prev|shrink0.4 | 0.183 | 0.187 | 0.193 | 0.251 |
| M1_W2_pi65_busy3|shrink0.7_snap0.1 | 0.146 | 0.167 | 0.193 | 0.203 |
| M1_W2_pi65_busy3|shrink0.7 | 0.146 | 0.167 | 0.193 | 0.203 |
| M1_W0_prev|shrink0.5 | 0.168 | 0.179 | 0.194 | 0.228 |
| M1_W0_prev|shrink0.4 | 0.184 | 0.188 | 0.195 | 0.251 |

C0 rows give the constant's RMSE per scenario; the public benchmark is 0.2461, which pins pi near 0.65 for our non-zero share density.

## Mean prediction on zero-addition windows by background stress

| variant | all | dyn50 | dyn75 |
|---|---:|---:|---:|
| M1_W0_prev | 0.096 | 0.156 | 0.221 |
| M2_W0_prev | 0.093 | 0.155 | 0.217 |
| M1_W1_pi65 | 0.081 | 0.136 | 0.194 |
| M1_W2_pi65_busy3 | 0.078 | 0.128 | 0.185 |
