# Method and protocol

## Data alignment

Each farm is fitted separately with chronological 70%/10%/20% training, validation and test splits. Normalisation uses the training period. Historical filling is causal and validity masks preserve the measured targets. SCADA power is in kW. Scores are normalised by rated capacity and reported in percent unless the file specifies fractions. Candidate events describe the observations. They do not establish their operational cause.

Wind Farm A uses 100 m wind speed and the 10 m vector for graph direction. Kelmarsh and Wind Farm B use the configured 100 m vector. The original Wind Farm A benchmark uses four horizons (1, 4, 16 and 48 quarter-hour steps) and five seeds (13, 21, 42, 87 and 3407). The extension farms use three horizons (1, 4 and 16 steps) and three seeds (13, 42 and 3407).

Wind Farms A and B use ECMWF archives aligned to valid time. Issue and receipt timestamps are absent. The schedule in Section 3.1 and Supplementary Section S3.4 is the basis for the reported horizons. The public loader preserves those archived values. Kelmarsh uses GFS runs initialised daily at 00 UTC. The latest run available at each origin is selected using the stored S3 LastModified times. The point extracts and forecast-vintage cube are included.

## Training and evaluation

The PI-EEF implementation combines reconstruction, wind-speed calibration and power forecasting. Main-model settings include the physical curve, graph attention, observation anchor and structured forecasting corruption. The original experiment uses the settings under `configs/paper/` and `configs/main_baselines/`.

The matched comparison uses two explicit removal indicators, one for historical power and one for wind speed. All three supervised predictors receive identical clean and corrupted examples. The fixed training plan is separate from the test fault plan. In the ordered-quantile experiment the original PI-EEF weights remain frozen. The head uses dynamic training-time corruption. Its features and training controls are specified in [the quantile protocol](../configs/r2/quantiles/protocol.json).

The 39 injected scenarios include 32 missing-data cases, four sensor freezes and three wind-speed drifts. A 24 h outage covers 96 historical steps. All revised fault comparisons use a 4 h lead. The injected results use full-farm targets. The measured-event groups partition the targets of the unmodified control.

## Statistical units

The original point benchmark averages errors over five seeds. The Huber and matched comparisons and the quantile heads use three. Scenario wins use strict inequalities on seed means. Forecast loss tests use paired differences by origin with serial dependence accounted for. Seed-level ablations instead compare the five paired fits. Their test families are retained separately. Fifteen variants contribute two loss measures each to the 30-test family. The spatial aggregation comparison uses its own two-metric family.

In S1, `Physics_regimes` contains five rows per variant, regime, bin and metric combination. Fourteen of the 252 combinations have no valid targets. Empty error cells are not zeros. In `Faults_39`, the measured-event groups contain 191,205, 22,578, 6,524 and 94 valid targets. The smallest group should be interpreted descriptively.

The [time-series model guide](TIME_SERIES.md) explains the direct target, the history and target-weather paths, the selection of periods at a single forecast origin and the per-seed configuration files.

## Frozen model replay

`scripts/run_frozen_inference.py` recomputes the training statistics and checks the stored values before applying them. Weather mean and scale differences are limited to eight floating-point epsilons times the respective training scale to accommodate roundoff in derived wind fields. Turbine order, SCADA wind statistics, targets and timestamps are checked separately. Training continues to compute its own statistics. See the [reproduction guide](REPRODUCING.md) for the entry points and output paths.
