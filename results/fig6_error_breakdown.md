# Fig 6 error breakdown (work/oof_v3.csv REF_W2_x0.5, meta sim_val_v3c2_meta.csv)

Overall RMSE 0.228 (0.221-0.236), n=3000. UNWEIGHTED: 28 % of windows are zero, so this is not comparable with the zero-fraction-0.65 weighted 0.168 in results/robust_v3.md.

```
          split            bin     n   rmse     lo     hi  const0.1_rmse
0       cov_bin   (-0.01, 0.2]  1370  0.167  0.158  0.176          0.258
1       cov_bin     (0.2, 0.5]   594  0.267  0.251  0.282          0.406
2       cov_bin     (0.5, 0.8]   164  0.238  0.210  0.264          0.374
3       cov_bin     (0.8, 1.0]   872  0.276  0.262  0.290          0.387
4   stretch_bin     (0.0, 1.0]   742  0.266  0.253  0.278          0.403
5   stretch_bin     (1.0, 2.0]   701  0.261  0.248  0.275          0.397
6   stretch_bin    (2.0, 4.01]   705  0.269  0.255  0.283          0.382
7    clip_label     background    95  0.276  0.230  0.318          0.394
8    clip_label          cargo   401  0.267  0.250  0.284          0.389
9    clip_label        dredger    35  0.213  0.157  0.259          0.347
10   clip_label        fishing   145  0.271  0.241  0.300          0.397
11   clip_label          other   193  0.242  0.219  0.264          0.392
12   clip_label  passengership   277  0.268  0.249  0.290          0.414
13   clip_label  pleasurecraft   113  0.280  0.245  0.316          0.409
14   clip_label        sailing    35  0.273  0.214  0.331          0.421
15   clip_label         tanker    30  0.279  0.197  0.349          0.414
16   clip_label            tug   813  0.266  0.253  0.280          0.387
17     envelope            cpa   741  0.265  0.251  0.280          0.385
18     envelope           none   852  0.075  0.066  0.084          0.100
19     envelope           step   696  0.272  0.258  0.286          0.406
20     envelope          taper   711  0.259  0.245  0.272          0.392
21    share_bin   (-0.01, 0.0]   852  0.075  0.066  0.084          0.100
22    share_bin    (0.0, 0.05]   502  0.076  0.066  0.085          0.075
23    share_bin    (0.05, 0.2]   505  0.076  0.070  0.083          0.044
24    share_bin     (0.2, 0.5]   429  0.190  0.181  0.198          0.256
25    share_bin     (0.5, 1.0]   712  0.427  0.418  0.436          0.651
```
