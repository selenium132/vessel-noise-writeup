# Figure 5 source numbers: St Francis (07) spectrum and pred_contrib breakdown

Model trained on the old v2 pool excluding stations ['07', '03', '06'] (21860 rows); applied to cleaned real released windows (no addition). n(07)=1500, n(other four)=13500.

Mean prediction: station 07 0.361, other four 0.029 (diff +0.331).

| feature group | 07 minus other four (pred_contrib) |
|---|---:|
| level | +0.075 |
| temporal | +0.072 |
| spectral | +0.134 |
| excess | +0.052 |
| **total** | **+0.334** |

7.9 kHz band (b24) median level: 07 = 83.5 dB, other four = 58.4 dB.
Spectral slope (median): 07 = -7.5, other four = -20.7.
Fraction of energy below 200 Hz (median): 07 = 0.33, other four = 0.87.
