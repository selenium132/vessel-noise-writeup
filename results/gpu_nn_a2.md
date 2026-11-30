# GPU run (A2, 2026-11-05): MLP / small CNN on the v1_rel_norm inputs, Windows RTX 2060 SUPER

Device NVIDIA GeForce RTX 2060 SUPER, torch 2.6.0+cu124, peak VRAM 556 MB (limit 4 GB), runtime 1649 s, 5 seeds per fold, 40 epochs fixed (no early stopping, nothing chosen on the validation). Job a2-vessel-nn1 (rc 0), code/gpu_nn_prep.py + code/gpu_nn_train.py, raw log results/gpu_run_a2/log.txt, numbers results/gpu_run_a2/out/gpu_nn.json.
Same folds, same cleaned pools, same weights (pi 0.65), same four stress scenarios and the same reference (REF_W2_x0.5, worst 0.180) as results/robust_v3c.md. LightGBM v1_rel_norm there: worst 0.213 (v1 val 0.207).

| variant | all | dyn50 | dyn75 | jump75 | worst | worst (v1 val) | single-seed worst | paired diff vs W2 x 0.5 at dyn75 (95 %) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| mlp_v1 | 0.158 | 0.176 | 0.201 | 0.179 | 0.201 | 0.187 | 0.208 | -0.000 to +0.044 |
| mlp_both | 0.143 | 0.176 | 0.217 | 0.170 | 0.217 | 0.234 | 0.227 | +0.009 to +0.065 |
| cnn_v1 | 0.209 | 0.210 | 0.207 | 0.209 | 0.210 | 0.187 | 0.212 | +0.014 to +0.038 |
| cnn_both | 0.166 | 0.186 | 0.207 | 0.171 | 0.207 | 0.239 | 0.212 | +0.001 to +0.052 |

Output scale sweep (worst over the four scenarios; reported only, not used to choose):

| variant | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|
| mlp_v1 | 0.190 | 0.184 | 0.183 | 0.185 | 0.191 | 0.201 |
| mlp_both | 0.176 | 0.173 | 0.176 | 0.185 | 0.199 | 0.217 |
| cnn_v1 | 0.237 | 0.230 | 0.224 | 0.219 | 0.214 | 0.210 |
| cnn_both | 0.202 | 0.193 | 0.192 | 0.194 | 0.199 | 0.207 |

Reading (rule fixed before the run, as in robust_v3c: a) worst below the reference 0.180, b) paired interval at dyn75 entirely below 0, c) v1 validation also below):
- Best by worst: mlp_v1 0.201 (5-seed mean), better than LightGBM v1_rel_norm 0.213 but above W2 x 0.5 (0.180); its interval vs the reference is -0.000 to +0.044, which does not lie below 0. Rule a) and b) fail: **not a candidate, no submission.**
- The CNN on the relative windows (0.207-0.210) is no better than the hand features; adding the second pool (both) improves 'all' but hurts the busy-background scenarios and the v1 validation, as with LightGBM.
- With the output scale lambda 0.6-0.7 mlp_v1 reaches 0.183-0.184, still above 0.180; that is a post-hoc scale (reported only). A larger ensemble of seeds helps (single seed 0.208 vs 5-seed mean 0.201), so more seeds on the GPU is the cheap next lever, but the gap to 0.180 is 0.021 and the interval is already wide.
- Consequence for the 11/10 line (row 1172): the GPU result does not meet the 'below 0.180 and the interval below 0' gate; per the row, stop the rank moves and focus on the write-up (6.7, 8). No Zindi submission was made by this run.
- Honest note: mlp_both x 0.6 gives 0.173 (below 0.180) and x 0.5 gives 0.176, but the scale was looked at after the scores, on the same validation, and mlp_both is the worst on the v1 validation (0.234 unscaled). It is a lead for a pre-declared re-run (fix lambda and variant first, check on val_v3c1 and a paired interval), not a candidate.
