# Direct time-series benchmarks

The [source and licence table](../THIRD_PARTY_NOTICES.md#time-series-models) identifies the four upstream revisions. Each model forecasts one turbine's power at a specified horizon. A separate fit at each horizon makes the output length one even for a target 48 steps ahead. All commands run from the repository root with the supplied Python dependencies.

## Forecasting protocol

An origin at step t uses 96 samples ending at t and a target at t + h. The input combines historical power, nacelle wind speed and weather features. The linear projection of the available target-time forecast is added to the historical prediction. At inference, negative power estimates are clipped to zero. The benchmark uses the same valid measured targets as PI-EEF. The matched indicator and corruption comparison in Table S14 is separate.

| Model | Historical path |
| --- | --- |
| DLinear | A learned channel projection precedes a 25-step moving average and separate linear forecasts of the trend and residual. |
| iTransformer | Each variable forms a token from the 96 historical values. Two encoder layers use four heads, width 128 and feedforward width 256. |
| TimesNet | Two blocks of width 64 use two dominant frequencies and three convolution kernels. The inner width is 32. |
| TimeMixer | The model mixes channels at three scales of 96, 48 and 24 steps. It uses average pooling, a 25-step moving average, two mixing layers, width 64 and feedforward width 128. |

The latter three models use the power output channel. TimesNet selects periods over the training minibatch. During validation, forecasting and fault injection, it selects periods using the turbines at a single forecast origin. The [evaluation code](../src/pieef/time_series/periods.py) groups convolutions with the same period after selection. Tests compare batched evaluation with the upstream model called one origin at a time.

Each batch contains 16 origins with all turbines. Adam minimises MSE over valid normalised targets with a learning rate of 0.001. Training stops after five epochs without a lower validation loss or at 50 epochs. The archived weights minimise validation MSE. The public training code uses single precision and PyTorch 2.5.1. It captures static batches with CUDA graphs for DLinear, iTransformer and TimeMixer. TimesNet uses dynamic period selection.

## Check the saved scores and forecasts

The repository contains 80 [Wind Farm A configurations](../configs/main_baselines/) for these four models at four horizons and five seeds. The two [extension sites](../configs/extension_baselines/) contribute 18 DLinear fits at three horizons and three seeds. The remaining comparison models in those directories have their own configurations.

~~~sh
python scripts/check_time_series.py
python scripts/download_release_assets.py --extract --only r2_baselines.zip
python scripts/time_series.py --device cpu --sample 8 --faults
~~~

The first check uses the committed scores. The last command rebuilds the inputs from the public site files and checks eight evenly spaced origins per checkpoint against the archived predictions. It also checks each of the 40 conditions for the 20 four-hour Wind Farm A checkpoints. To evaluate every origin from the saved weights, run the following command on a CUDA device.

~~~sh
python scripts/time_series.py --device cuda --sample 0 --faults --report artifacts/full_replay.json
~~~

The report gives the maximum and mean absolute prediction discrepancy as fractions of capacity and the largest metric difference in percentage points. Different kernel implementations, hardware and batch sizes can change the last digits. The archived forecasts are the inputs to the published scores.

The following checks use targets from the three PI-EEF archives. They recalculate the 98 test scores, all 800 control or fault scores for the four models, and their event and per-origin losses. The final command checks the paired tests for the entire benchmark and Huber comparisons.

~~~sh
python scripts/download_release_assets.py --extract --only pieef_wind_farm_A.zip pieef_wind_farm_B.zip pieef_kelmarsh.zip r2_losses.zip
python scripts/check_time_series.py --assets
python scripts/recompute_dm.py
~~~

## Train a selected configuration

~~~sh
python scripts/time_series.py --train configs/main_baselines/DLinear_h16_seed13.json
~~~

Training uses the repository data without downloaded model files. It creates a new directory under `artifacts/time_series/` containing the configuration, per-epoch losses, best weights, validation summary and test predictions. Use `--output` to select a different new directory. The general training command `python scripts/train_baselines.py --config configs/main_baselines/DLinear_h16_seed13.json` uses the same implementation.

## Files and units

The `r2_baselines` archive indexes runs in `runs.json`. Each configuration maps to a directory named by site, model, horizon in 15 min steps and seed. The `pred` field in `predictions.npz` stores predicted power as a fraction of turbine capacity. The `ids` field indexes target times. In `fault_forecasts.npz` the axes are scenario, forecast origin and turbine. The control comes first, followed by the [39 fault scenarios](../configs/r2/matched/scenarios.json). The archived fault plan contains the selection order at every origin and the wind-speed scale for drift. Comparisons average model errors over seeds after computing them over valid turbine observations for each seed.

For Fig. S3 and Table S19 the strongest learned comparator at Kelmarsh is selected separately for each horizon and error measure on the complete test set. It stays fixed across turbulence classes. At 15 min DLinear gives the lowest baseline NRMSE and Wake-GNN gives the lowest baseline NMAE. Both measures select DLinear at 1 h and XGBoost at 4 h.
