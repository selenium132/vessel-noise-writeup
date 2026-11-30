# Hull-split validation: how optimistic is the rebuilt validation (results/robust_v3.md)?

Runtime 193 s. pi = 0.65. Of 153 VTUAD val+test clips, 124 share a hull_id with a train-split clip (matches the prior estimate 124/153 exactly); 29 clips come from a hull never seen in train. Unique hulls: 152 in train, 82 in val+test, 178 total.

Validation addition pool rebuilt using **only the hull-held-out clips** (same backgrounds, same cleaning, same simulate.build as code/sim_v3.py), separately for v1 and v2 envelope shapes. share mean v2=0.242 (zero 0.29), v1=0.245 (zero 0.31). Caveat: only 29 distinct clips feed this pool (vs. 153 for the regular validation), so the per-stress numbers below carry more sampling noise from clip choice than the regular validation does.

## Hull-held-out validation (v2 envelopes, primary)

| variant | all | dyn50 | dyn75 | jump75 | worst |
|---|---:|---:|---:|---:|---:|
| REF_W2 | 0.159 | 0.199 | 0.247 | 0.226 | 0.247 |
| REF_W2_x0.5 | 0.171 | 0.183 | 0.193 | 0.189 | 0.193 |
| v1_rel_norm | 0.157 | 0.184 | 0.215 | 0.180 | 0.215 |

## Hull-held-out validation (v1 envelopes, secondary)

| variant | all | dyn50 | dyn75 | jump75 | worst |
|---|---:|---:|---:|---:|---:|
| REF_W2 | 0.162 | 0.203 | 0.255 | 0.236 | 0.255 |
| REF_W2_x0.5 | 0.177 | 0.186 | 0.198 | 0.192 | 0.198 |
| v1_rel_norm | 0.149 | 0.183 | 0.223 | 0.183 | 0.223 |

## Optimism (regular validation, hull overlap present, vs. hull-held-out)

| model | regular worst (v2) | hull-held-out worst (v2) | delta | regular worst (v1) | hull-held-out worst (v1) | delta |
|---|---:|---:|---:|---:|---:|---:|
| REF_W2_x0.5 (submitted recipe) | 0.180 | 0.193 | +0.013 | 0.193 | 0.198 | +0.005 |
| v1_rel_norm (best no-shrink, robust_v3c) | 0.213 | 0.215 | +0.002 | 0.207 | 0.223 | +0.016 |

v1_rel_norm - REF_W2_x0.5 on the hull-held-out set (not paired against the old pool, same hull-held-out windows): dyn75 +0.008 to +0.036; all backgrounds -0.019 to -0.007.

This is an optimism check, not a new submission candidate: the hull-held-out pool has only 29 distinct underlying clips (vs 153), so a positive or negative delta here is not run through submit_gate. No CSV produced, nothing submitted.
