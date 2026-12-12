# Relative vessel-activity share

Zindi username: vt_9w4lb7. Version 5, 2026-12-12. All numbers come from files under `results/`; code under `code/`. Repository: https://github.com/selenium132/vessel-noise-writeup

## Requirement coverage

| Zindi write-up requirement | Where | Status |
|---|---|---|
| Held-out stations or periods; window ids, sizes, tuning | 3, 9 | station-held-out folds; ids in `results/window_ids/` |
| Acoustic evidence: weak activity, interference, missing data, failures, full sample plus examples | 4, 5, 7, 8; Fig A, D, F | real windows chosen by rule (Fig F) |
| Control against received energy or another simple baseline | 4; Fig A | four controls |
| Spectral/time ablations | 5 | feature-group drops |
| AIS | 7 | not used; stated |
| Pressure map with coverage, time alignment, units, uncertainty, match to observed signals | 7; Fig E2 | relative proxy, submitted recipe, re-run 12-01 |
| Spatial interpolation | 7 | none done |
| Total sound separate from inferred vessel part | 7; Fig E2 (d) | received level kept as a separate quantity |
| Interpretability | 5 | gain importance and group attributions |
| Vessel number or size | 1 | no claim |
| Failures and what would settle them | 8; Fig B, C, D, F | seven cases |
| Runnable code, versions, instructions | 9 | public repository, SHA-256 identical |
| Data sources, versions, access | 2 | both declared on the discussion board |
| AI-use statement | 10 | stated |

## 1. Summary

The target is the share of received energy in a 15-minute, 25-band window that comes from an added vessel passage. We estimate it from the per-window band levels only, with no raw audio and no AIS. The output is a relative proxy. We make no claim about vessel-only energy, calibrated pressure, vessel count or length.

On a validation set built from held-out stations, the submitted model reaches RMSE 0.153 to 0.180 against 0.267 to 0.343 for the controls. On the public leaderboard it scores 0.809035 (RMSE 0.190965), against 0.7539 for the constant 0.1. The two margins differ, and our local ranking of candidates is the reverse of the public one (Section 6). Sections 6 and 8 give what we measured and what we did not find.

## 2. Data and external sources

South African release: 10 stations, 17 recorders, 1,715,779 minute rows. Background windows are 15 minutes with at least 13 minutes observed, at most 1,500 per recorder: 17,889 windows from 1,399 station-days. Added passages come from VTUAD v1.3.2 (CC BY 4.0, 509 clips, SHA-256 checked). Test.csv was read for layout and missingness only: minute 1 is missing in 624 of 1,500 windows, minute 15 in 100. Nothing from Test entered training, calibration or pseudo-labels.

A second public corpus, UniqueShip (Ocean Networks Canada recordings with AIS-based class labels, Zenodo record 24511980, CC BY 4.0, revision 4, 17.8 GB, no access request), was downloaded with MD5 checks and used only in two diagnostics on 2026-11-29 (Section 8, item 6). It is not part of the submitted model. We split the first 4 s of each 5-second clip into two 2-second segments, converted them to the 25 bands of the starter notebook, and averaged the 30 segments of 15 consecutive clips of one class as one minute; whether the clips are adjacent in time or from one vessel is not checked. The share target built from it is an estimate, because the vessel-class recordings contain ambient sound. Both datasets, with links, file hashes and conversion steps, are declared in discussion thread 36779 (2026-12-01).

## 3. Validation design

The simulated mixture follows the organiser's description (time-stretch, spectral tilt, windows with no addition, SNR -20 to +10 dB); the target uses the Evaluation formula over observed cells. Models are scored on five station-held-out folds (stations 01 | 05 | 13,10 | 07,03,06 | 02,04,09); window ids and metadata are in `results/window_ids/`. LightGBM settings are fixed in `code/evaluate.py` (learning rate 0.03, 700 trees, 31 leaves, column sample 0.5); the submitted recipe reuses them unchanged. The standard validation set has 3,000 windows (3,000 distinct backgrounds, 432 station-day clusters). The final ruler weights it to 65 % zero windows, a value implied by the public score of the constant 0.1. Intervals resample whole (station, day) clusters.

Overlap facts (`results/diag_gap_1125.json`, `code/diag_gap_1125.py`): training windows come in pairs on one background (12,520 backgrounds for 25,040 windows); validation has no repeated background; no background is shared between training and validation; 15 station-days appear on both sides because the time split is at 70 % of each recorder. Test windows share no minute vector with each other (0 of 21,766).

## 4. Controls and models (Fig A)

![Fig A. Controls and models](figA_controls_models.png){ width=85% }


| Control | RMSE |
|---|---|
| C0 constant 0.1 | 0.343 |
| C1 training mean | 0.308 |
| C2 received energy | 0.312 |
| C3 excess over a per-band 10th-percentile floor | 0.267 |
| M1 gradient-boosted trees | 0.153 (0.144 to 0.162) |

Received energy alone does no better than the training mean, so the model responds to the temporal and spectral shape and not to loudness. Later networks (mask separation, hurdle) are compared on the same set; the worst of four noisiness strata is 0.1463 for the mask network at x0.5.

## 5. What drives the prediction

Dropping the temporal feature group raises RMSE from 0.153 to 0.193, the spectral group to 0.169, the excess group to 0.152. Gain importance of the submitted model (700 trees, 130 features, read from the saved model file, `code/imp_1211.py`) agrees: by feature family, window-level temporal standard deviation per band carries 32 % of the total, received level per band 12 %, high-band coherence between neighbouring minutes 11 %, the high-band excess above the 10th percentile 9 %. The largest single features are the temporal standard deviation of band 20 (10.8 %) and the coherence feature (10.6 %). Bands are one-tenth decade wide from 31.6 Hz to 7.9 kHz (`code/common.py`); band 20 is centred at 3.2 kHz, the high group is 2.5 to 7.9 kHz, so the model leans on minute-to-minute variation and cross-band coherence at 2.5 kHz and above, where a passing vessel raises many bands together. Gain is a split statistic, not an effect size, and correlated features share it. Weak additions (share below 0.05) are not separable from none: RMSE 0.076 against 0.075 for the constant. Large additions (share 0.2 or more) are under-predicted by 0.318 because the output is halved. Not computed: partial dependence and error by coverage, stretch or vessel class.

## 6. Local ruler against the public score (Fig B)

![Fig B. Local ruler against the public score](figB_local_vs_public.png){ width=85% }


| Submission | Local weighted RMSE | Public RMSE |
|---|---|---|
| Constant 0.1 | 0.2468 | 0.2461 |
| Mask network x0.5 | 0.1451 | 0.1987 |
| Hurdle x0.5 | 0.1598 | 0.1911 |
| GBDT x0.5 | 0.168 | 0.1910 |
| GBDT x1.0 | 0.157 | 0.3051 |

The constant matches, so the target mean and spread agree between our validation and Test. The models do not match: the correlation with the target is 0.92 locally for the mask network and 0.64 implied publicly (0.87 and 0.69 for the hurdle). Local and public RMSE correlate at -0.15 across the five public vectors. An affine rescale of the public-implied fit reaches 0.178 to 0.188, so a level error explains a smaller part. 

Choosing among candidates locally went the wrong way. Among the four vectors scaled by 0.5 (GBDT, hurdle, mask network, rank blend), the local order and the public order have Spearman -0.80: the GBDT is best publicly and worst locally, the mask network the reverse. The four public RMSEs differ by only 0.001 to 0.008. We re-weighted the validation windows in 11 ways, including shifting the share distribution to the one implied by Test (mean 0.115, SD 0.246). None gave a positive correlation within the same scale; the +0.10 values with five vectors come from the full-strength GBDT outlier alone.

A decomposition of public MSE for the 0.5-scaled GBDT (0.0365) gives 0.0033 from bias, 0.0014 from scale and 0.0318 (87 %) unexplained, so public differences come from how well the output tracks the target on Test windows. Locally that correlation is 0.85 (GBDT), 0.88 (hurdle) and 0.94 (mask network); the correlations implied by the public scores are 0.69, 0.69 and 0.64. Validation windows have more ship energy (mean share 0.25 against 0.115). We did not find why the correlation drops. Because the local ruler cannot rank candidates, selection among candidates rests on one public submission per day, and the public score decides.

## 6.1 Same design, different seeds (added 2026-12-10)

The time-axis Transformer with augmentation (level, time reversal, relative shift) scored dyn75 0.1568 on the first two seeds (rebuilt validation set, output x0.5, dyn75 = the quarter of windows with the largest temporal spread). Three reruns of the same design gave 0.1755 (four other seeds averaged), 0.1766 (larger model) and 0.1767 (stronger weight decay and learning rate, seeds 0 and 1). The paired difference against the first run has an interval above zero for the other seeds (+0.0093 to +0.0282) and for the weight-decay run (+0.0084 to +0.0313). So the 0.1568 includes seed luck, and the design reaches about 0.175. A single best local score therefore overstates what the same code gives on new data, which is part of the gap between local and public scores.

Audit of 2026-12-10 (`code/audit_1210.py`, `results/audit_1210.json`): the submission files have 1,500 rows, the sample columns and ID order, finite values in [0, 1]. Recomputing dyn75 from the stored predictions gives 0.1804, equal to the recorded value. That metric re-weights zero and non-zero windows to 65 % and 35 %; without the re-weighting the same predictions score 0.228 overall, so the local numbers depend on that assumption. Validation windows share no background and no VTUAD clip with training, and no validation window lies within 15 minutes of a training window of the same recorder. The same station-day appears on both sides in 15 cases (time split). No error was found.

## 7. Relative vessel-activity map on real data (Fig E2)

![Fig E2. Relative vessel-activity map on real data, submitted recipe](figE2_real_map.png){ .wide width=100% }

The submitted recipe (training weights: windows with no addition carry 65 % of the weight and noisy backgrounds count three times; output x0.5) is applied to all 17,889 real background windows after the start-of-file transient rule. Each station is predicted by the fold model that never saw it (`code/robust_v3.py`, then `code/real_map_v3_1201.py`). The unit is the predicted share of received energy that looks like an added passage: dimensionless, in [0, 1], and halved like the submission, so it is a relative index. It is not sound pressure and not a vessel-only level. Cells are station by hour of day; 229 of 240 are drawn and 11 with fewer than three days are blank. Each cell has a 95 % interval from 1,000 resamples of calendar days (median width 0.021). There is no interpolation between stations. The hour axis uses the export clock; its zone is unchecked. AIS is not used.

Over all 17,889 windows the predicted share has median 0.007, 90th percentile 0.123 and 99th percentile 0.257; 77 % of windows are below 0.05 and 3.6 % above 0.2 (`results/dist_1211.json`, `code/dist_1211.py`). Pooled over windows, the share correlates with excess at Spearman 0.38 and with received level at 0.35 (`results/real_map_v3_1201.json`). Station means run from 0.007 (Sea Point, 10) to 0.151 (St Francis, 07); Durban (02), a port, is second lowest at 0.009, so port and remote sites do not separate. Panel (d) compares each window's share with two observed quantities, within station: the energy above a per-band 10th-percentile floor (excess) and the total received level. At six stations the share rises with excess (Spearman 0.20 to 0.53, day-bootstrap intervals above 0). At 01, 02 and 03 it falls with received level (-0.07, -0.27, -0.49) while it rises with excess (0.39, 0.45, 0.37), so loudness alone does not drive it there. At 05 and 13 it also rises with level (0.50, 0.36). Station 06 runs against both (-0.64, -0.60); at 04, 09 and 10 the intervals cross 0 (09 and 10 have 4 and 3 days). Excess comes from the same bands and is a model input, so this is a consistency check, not independent validation. Labelled real passages would be needed for that.

The v2b map used an unweighted, unscaled model on windows before the transient rule. The station ranking agrees with the new one (Spearman 0.78 over 10 stations); St Francis is first in both.

## 8. Failures and limits (Fig B, C, D)

![Fig C. Simulation against real windows](figC_sim_vs_real.png){ width=85% }

![Fig D. Error sources](figD_error_sources.png){ width=85% }


1. Local ranking against public ranking: the full-strength GBDT beats the constant locally (0.164 against 0.338) and loses publicly (0.305 against 0.246).
2. First submission: 0.161 locally, 0.3072 publicly.
3. Gains that did not transfer: the hurdle model improved the local worst case from 0.1804 to 0.1676 and the public score moved from 0.809035 to 0.808858. Post-processing chosen inside nested folds lowers the local worst case to 0.1359 and raises the implied public RMSE to 0.2092.
4. Station 07 reads as a passage (unscaled model: mean 0.36 against 0.01 to 0.11; submitted recipe: 0.151 against 0.007 to 0.104): spectrum 25 dB louder at 7.9 kHz and flatter; removing level and shape features cuts its mean from 0.30 to 0.10.
5. Simulation against real windows (Fig C): a classifier separates simulated from Test windows with AUC 0.949 after fixed per-window transforms. A correction applies to earlier values of 0.79 to 0.97: those runs copied windows across folds, and the clean value for the quiet-background simulation is 0.639 against 0.487 for a ship-free control. Error by target (Fig D): windows with share above 0.6 carry about 73 % of the squared error.

6. Adding vessel diversity did not help. Training pool plus 12,000 windows of real backgrounds with UniqueShip vessels (zero share 0.49, estimated mean share 0.124): worst-stratum RMSE at x0.5 rose from 0.1804 to 0.1869 and from 0.1930 to 0.1992 on the two validation sets; the cluster-bootstrap interval of the difference is +0.0033 to +0.0101. At x1.0 it rose from 0.2525 to 0.2705. These results depend on the estimated target and a rough level match, so they do not rule out UniqueShip itself. Not submitted.

7. Real windows chosen by rule (Fig F): at Richards Bay (01) the 10th, 50th and 99th percentile of predicted share, the St Francis median, and the window with the most missing minutes. The 99th-percentile window (share 0.274) is two broadband bursts over a very low floor, closer to impulsive interference than to a slow passage envelope; without audio we cannot tell. The window with three missing minutes gets 0.131; the model reads only the observed minutes.

![Fig F. Observed band levels and predicted share on real windows](figF_real_examples.png){ .wide width=100% }

Not examined: long slow passages and biological or wind noise. Evidence that would settle vessel identity or ship-only energy: time-aligned AIS for each station and raw audio.

## 9. Reproduction

Code, figures and result summaries: https://github.com/selenium132/vessel-noise-writeup (challenge data and derived arrays are not included). `code/predict.py` goes from the training pool to the submitted CSV. Retraining takes 45 s and 671 MB; inference from the saved model takes 5 s. The model file is 2.5 MB. Hardware: one Apple-silicon laptop CPU, LightGBM 2 threads, no GPU for the submitted model. Both outputs have SHA-256 `e4d7ccdf...bf7c1a`, identical to the submitted file (same machine; other CPUs untested; retrain re-run on 2026-12-11 with the same environment gave the same SHA-256). Python 3.14.7, numpy 2.5.4, pandas 3.1.0, LightGBM 4.7.0, scikit-learn 1.9.1 (`requirements.txt`). Figures: `code/make_writeup_v1_figs_1125.py` stacks the panels already drawn from `results/*.json`. The map and real-window figures (Fig E2, F) come from `code/real_map_v3_1201.py` and `code/real_examples_1201.py` (about 10 s together) after `code/sa_windows.py` and `code/robust_v3.py`. The diagnosis in Sections 3 and 6: `code/diag_gap_1125.py`. Building the pool needs the 3.71 GB VTUAD download (`code/fetch_vtuad.sh`) and the challenge release, which we do not redistribute. `writeup/notebook_predict_1127.ipynb` (relative paths, built by `code/make_notebook_1127.py`) runs retraining, a format check and saved-model inference in order. Executed in a fresh `.venv` matching `requirements.txt` (Python 3.14.7): retraining took 183 s here (pool features 27 s, fit 156 s), output SHA-256 `e4d7ccdf...bf7c1a` equal to the submitted file, and equal to the saved-model output (maximum difference 0.0). The notebook run used 2 LightGBM threads; the 45 s above was a separate run. Not run on another machine.

## 10. Use of AI

The analysis code, the text of this write-up and the figure scripts were drafted with a generative AI coding assistant (Anthropic Claude) under the account holder's direction. Every number above was taken from the result files under `results/` and checked against them. Libraries and data are open-source or public under the licences in Section 2; VTUAD v1.3.2 (CC BY 4.0) and UniqueShip (CC BY 4.0, Ocean Networks Canada) are credited to their authors.
