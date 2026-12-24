# Reproduction guide for the second revision

Run commands from the repository root in a Python 3.10 environment with `requirements.txt` installed. The release was tested with PyTorch 2.5.1, NumPy 2.2.6 and pandas 2.3.3. CUDA 12.1 was used for neural-network replay. The CPU checks run without a GPU. Run Python with assertions enabled.

## 1. Verify the files and inspect the results

```sh
python scripts/verify_release.py
python scripts/check_r2.py
python scripts/reproduce.py --all --from-results
```

The first command compares the tracked files with the public manifest. The second checks the data behind the revised comparisons, intervals, timing and ablations. The third exports stored results without fitting or downloading anything. It writes to `artifacts/reproduction/` and records digests in `artifacts/reproduction/report.json`. The [archived report](../results/reproduction_report.json) describes the reference export. Fonts, plotting software and platform can affect regenerated images.

Use `python scripts/download_release_assets.py --extract` for all archives, or select files as shown below. The downloader verifies both the ZIP digest and member digests. For offline use, copy the ZIP files to `assets/` and add `--offline`. A mismatched file triggers an error. Use an empty directory if you already have archives from the first release.

| Archive | Contents |
| --- | --- |
| `pieef_wind_farm_A.zip` | 20 original PI-EEF runs in `h001`, `h004`, `h016` and `h048`. Each run contains weights, preprocessing, indexed predictions and targets, a validity mask, metrics and the data protocol. |
| `pieef_kelmarsh.zip` and `pieef_wind_farm_B.zip` | Nine PI-EEF runs per site in `h001`, `h004` and `h016`. Site-specific models and preprocessing. |
| `kelmarsh_auxiliary_scada.zip` | Auxiliary signals for the Kelmarsh analysis. |
| `r2_4h.zip` | Nine matched models with full point predictions and targets, three quantile heads, original point backbones and test event labels. |
| `r2_losses.zip` | Per-origin squared and absolute losses, counts, origins and target times for four forecast horizons. |
| `r2_baselines.zip` | The 98 validation-selected time-series models, configurations, epoch losses and predictions. Includes all four-hour benchmark fault predictions for these models. |

See [direct time-series forecasts](TIME_SERIES.md) for the training commands, per-origin TimesNet evaluation and verification of the corresponding predictions.

## 2. Recalculate the benchmark tests

```sh
python scripts/download_release_assets.py --extract --only r2_losses.zip
python scripts/recompute_dm.py
python scripts/check_r2.py --section statistics
```

Each `losses_H.npz` file uses a 15 min step. The `original_MODEL` and `huber_MODEL` arrays have axes seed, loss and test origin. The original seed order is 13, 21, 42, 87, 3407. Huber and its paired PI-EEF comparator use 13, 42, 3407. The first two loss channels are MSE and MAE in normalised power, with conversion to double precision before subtraction. The final two channels retain the corresponding alternative arithmetic precision for cross-checking. The code uses the first two. `counts` gives the number of valid turbine targets at each origin.

`recompute_dm.py` averages paired loss differences over seeds at each origin, calculates the DM statistic with the HLN correction and a Bartlett HAC variance, and computes 95% intervals using 2,000 circular block bootstrap replicates. Negative loss differences favour PI-EEF. Squared and absolute loss use separate Benjamini–Hochberg families of 56 tests each for the benchmark and five each for Huber. The output is `artifacts/dm_recomputed.csv`. The checks cover the unrounded differences and confidence limits as well as the decisions in Fig. 8 and Table S4.

## 3. Trace the 4 h comparisons

```sh
python scripts/download_release_assets.py --extract --only pieef_wind_farm_A.zip r2_4h.zip
python scripts/run_frozen_inference.py --run-dir assets/pieef_wind_farm_A/h016/seed_13 --windows 208
python scripts/check_r2.py --assets
python experiments/matched/run.py check all 13 --device cpu
python experiments/matched/check_weights.py
python experiments/quantiles/check_weights.py
```

The `check` command compares the actual packed inputs on three batches. The weight checks independently apply each fault at eight test origins on CPU, including the unmodified reference. With `--assets`, the result checker also recalculates all matched point errors from the archived 7,604 × 29 arrays.

| Table S14 condition | PI-EEF | Baseline | Where to inspect |
| --- | --- | --- | --- |
| Original loss | Original main model | Original ACFormer or LightGBM | `configs/paper/`, `configs/main_baselines/`, `results/r2/benchmark/scores_4h.csv` |
| Huber loss | Same original model | Huber-retrained ACFormer | `configs/huber_retrained/`, `results/r2/benchmark/huber_4h.csv` |
| Matched | Refit | Refit ACFormer or LightGBM | `configs/r2/matched/`, `results/r2/matched/by_seed.csv`, `assets/r2_4h/matched/` |

All five rows of S14 use three seeds. `results/r2/matched/paired_600.csv` pairs point errors by baseline, training condition, seed and scenario. A lower error counts as a win after averaging over the three seeds for that scenario. The 39 injected scenarios have equal weight. The unmodified control is separate. S13 uses all five original seeds and 15 models.

`configs/r2/matched/train_SEED.npz` gives the anchor, number of turbines, start index, duration and affected channels for one fixed corrupted copy of each training origin. Its clean copy has equal weight. The same supervised examples and removal indicators reach all three models. PI-EEF keeps its clean pretraining stages. `test.npz` and `scenarios.json` fix the common test cases. `results/r2/matched/identical_inputs.csv` records the post-packing checksums. Scores use the 220,401 valid turbine targets per seed and scenario.

## 4. Regenerate the four-hour predictions

The following examples use seed 13. Repeat with 42 and 3407 for the other runs. Each command writes a new model-specific directory under `artifacts/`. To repeat a run without touching a prior output, supply a fresh `--out` directory. Use `--device cpu` when CUDA is unavailable. Full neural-network replay is much faster with CUDA.

```sh
python experiments/matched/run.py replay PI-EEF 13
python experiments/matched/run.py replay ACFormer 13
python experiments/matched/run.py replay LightGBM 13 --device cpu --jobs 3
python experiments/quantiles/evaluate.py replay 13
```

The first three commands load trained weights, generate 40 point-prediction matrices for each model and compare the errors with the archive. The fourth loads an original, frozen four-hour PI-EEF model from `assets/r2_4h/original/` and the corresponding head from `assets/r2_4h/heads/`. It generates 21 ordered quantiles at each target. Allow about 0.8 GB of output per seed for the quantiles alone.

The head takes the post-graph representation, calibrated speed, target weather, physical power and the frozen point prediction. It learns on training windows only. `experiments/quantiles/probability_scores.py` integrates the pinball loss of the piecewise-linear quantile function with flat tails. CRPS and interval widths are percentages of rated power. Reported coverage includes both endpoints.

`results/r2/quantiles/S1_rows.csv` maps every row to a pair of keys, `kind` and `scenario`. The unmodified all-target control and the event-free subset both use the scenario name `normal` and have different kinds. The four measured-event subsets partition the unmodified targets. The 39 injected faults use all valid targets. Point results in columns C–F of S1 use the original five seeds. Probability columns G–K average the three heads.

Run `python scripts/check_r2.py --section s1` to verify all 50 entries in [Table 6](../results/tables/table_6.csv). The check first averages each scenario over three seeds and then gives each scenario within a fault type equal weight. The two 10-turbine, 24 h examples are included in the 32 outages. The four observed subsets are scored separately.

## 5. Recalculate or measure timing

```sh
python scripts/check_r2.py --section timing
python experiments/timing/bench.py check
```

The first command reconstructs [Table 8](../results/tables/table_8.csv) from `results/r2/timing/timings.csv`. One window covers all 29 turbines. In each device, model and batch-size group the latency is the median of 600 timed calls, with ten warm-up calls excluded per seed and round. Throughput equals 9,600 full-farm windows divided by total measured batch-16 time in seconds. Inputs are already on the target device. The measured interval includes the point prediction and its non-negative floor. The script synchronises CUDA before and after each timed call. CPU inference is single-threaded.

The second command checks the inference path using the matched archive. `python experiments/timing/bench.py run` makes a new measurement on a machine with CUDA. It writes `artifacts/timing/`, which must be new. The numbers depend on the hardware and current load. The published table always uses the archived calls.

## 6. Optional refitting

The following examples train new models. They are separate from all release checks. The tree design matrix alone requires roughly 9.5 GB, plus training overhead. Batch and optimiser settings are in the supplied configurations and training scripts.

```sh
python experiments/matched/run.py run PI-EEF 13 --out artifacts/refit
python experiments/matched/run.py run ACFormer 13 --out artifacts/refit
python experiments/matched/run.py run LightGBM 13 --jobs 12 --out artifacts/refit
python experiments/quantiles/fit.py probe 13 --device cpu
python experiments/quantiles/fit.py fit 13 --out artifacts/refit_heads
python experiments/quantiles/evaluate.py evaluate 13 --out artifacts/refit_heads
```

New training runs can differ numerically. The original benchmark baselines have code, configurations and seed-level scores. Their historical weights are outside this release. Some older analysis helpers refer to historical run directories. The commands above operate on the public inputs and require none of those directories. To check the public layouts after extracting all model archives, run `python scripts/verify_anonymisation.py --assets`.

## Item-level exports

The output column below is relative to `artifacts/reproduction/`.

| Item | Actual regenerated outputs | Command |
|---|---|---|
| Table 1 | `results/tables/table_1.csv` | `python scripts/reproduce.py --item table_1 --from-results` |
| Table 2 | `results/tables/table_2.csv` | `python scripts/reproduce.py --item table_2 --from-results` |
| Table 3 | `results/tables/table_3.csv` | `python scripts/reproduce.py --item table_3 --from-results` |
| Table 4 | `results/tables/table_4.csv` | `python scripts/reproduce.py --item table_4 --from-results` |
| Table 5 | `results/tables/table_5.csv` | `python scripts/reproduce.py --item table_5 --from-results` |
| Table 6 | `results/tables/table_6.csv` | `python scripts/reproduce.py --item table_6 --from-results` |
| Table 7 | `results/tables/table_7.csv` | `python scripts/reproduce.py --item table_7 --from-results` |
| Table 8 | `results/tables/table_8.csv` | `python scripts/reproduce.py --item table_8 --from-results` |
| Table 9 | `results/tables/table_9.csv` | `python scripts/reproduce.py --item table_9 --from-results` |
| Table S1 | `results/tables/table_s1.csv` | `python scripts/reproduce.py --item table_s1 --from-results` |
| Table S2 | `results/tables/table_s2.csv` | `python scripts/reproduce.py --item table_s2 --from-results` |
| Table S3 | `results/tables/table_s3.csv` | `python scripts/reproduce.py --item table_s3 --from-results` |
| Table S4 | `results/tables/table_s4.csv` | `python scripts/reproduce.py --item table_s4 --from-results` |
| Table S5 | `results/tables/table_s5.csv` | `python scripts/reproduce.py --item table_s5 --from-results` |
| Table S6 | `results/tables/table_s6.csv` | `python scripts/reproduce.py --item table_s6 --from-results` |
| Table S7 | `results/tables/table_s7.csv` | `python scripts/reproduce.py --item table_s7 --from-results` |
| Table S8 | `results/tables/table_s8.csv` | `python scripts/reproduce.py --item table_s8 --from-results` |
| Table S9 | `results/tables/table_s9.csv` | `python scripts/reproduce.py --item table_s9 --from-results` |
| Table S10 | `results/tables/table_s10.csv` | `python scripts/reproduce.py --item table_s10 --from-results` |
| Table S11 | `results/tables/table_s11.csv` | `python scripts/reproduce.py --item table_s11 --from-results` |
| Table S12 | `results/tables/table_s12.csv` | `python scripts/reproduce.py --item table_s12 --from-results` |
| Table S13 | `results/tables/table_s13.csv` | `python scripts/reproduce.py --item table_s13 --from-results` |
| Table S14 | `results/tables/table_s14.csv` | `python scripts/reproduce.py --item table_s14 --from-results` |
| Table S15 | `results/tables/table_s15.csv` | `python scripts/reproduce.py --item table_s15 --from-results` |
| Table S16 | `results/tables/table_s16.csv` | `python scripts/reproduce.py --item table_s16 --from-results` |
| Table S17 | `results/tables/table_s17.csv` | `python scripts/reproduce.py --item table_s17 --from-results` |
| Table S18 | `results/tables/table_s18.csv` | `python scripts/reproduce.py --item table_s18 --from-results` |
| Table S19 | `results/tables/table_s19.csv` | `python scripts/reproduce.py --item table_s19 --from-results` |
| Table S20 | `results/tables/table_s20.csv` | `python scripts/reproduce.py --item table_s20 --from-results` |
| Table S21 | `results/tables/table_s21.csv` | `python scripts/reproduce.py --item table_s21 --from-results` |
| Table S22 | `results/tables/table_s22.csv` | `python scripts/reproduce.py --item table_s22 --from-results` |
| Table S23 | `results/tables/table_s23.csv` | `python scripts/reproduce.py --item table_s23 --from-results` |
| Table S24 | `results/tables/table_s24.csv` | `python scripts/reproduce.py --item table_s24 --from-results` |
| Table S25 | `results/tables/table_s25.csv` | `python scripts/reproduce.py --item table_s25 --from-results` |
| Table S26 | `results/tables/table_s26.csv` | `python scripts/reproduce.py --item table_s26 --from-results` |
| Table S27 | `results/tables/table_s27.csv` | `python scripts/reproduce.py --item table_s27 --from-results` |
| Table S28 | `results/tables/table_s28.csv` | `python scripts/reproduce.py --item table_s28 --from-results` |
| Fig. 1 | `figures/reproduced/fig_1.svg` | `python scripts/reproduce.py --item fig_1 --from-results` |
| Fig. 2 | `figures/reproduced/fig_2.svg` | `python scripts/reproduce.py --item fig_2 --from-results` |
| Fig. 3 | `figures/reproduced/fig_3.svg` | `python scripts/reproduce.py --item fig_3 --from-results` |
| Fig. 4 | `figures/reproduced/fig_4.svg` | `python scripts/reproduce.py --item fig_4 --from-results` |
| Fig. 5 | `figures/reproduced/fig_5.svg` | `python scripts/reproduce.py --item fig_5 --from-results` |
| Fig. 6 | `figures/reproduced/fig_6.png`<br>`figures/reproduced/fig_6.svg`<br>`figures/reproduced/fig_6.pdf` | `python scripts/reproduce.py --item fig_6 --from-results` |
| Fig. 7 | `figures/reproduced/fig_7.png`<br>`figures/reproduced/fig_7.svg`<br>`figures/reproduced/fig_7.pdf` | `python scripts/reproduce.py --item fig_7 --from-results` |
| Fig. 8 | `figures/reproduced/fig_8.png`<br>`figures/reproduced/fig_8.svg`<br>`figures/reproduced/fig_8.pdf` | `python scripts/reproduce.py --item fig_8 --from-results` |
| Fig. 9 | `figures/reproduced/fig_9.png`<br>`figures/reproduced/fig_9.svg`<br>`figures/reproduced/fig_9.pdf` | `python scripts/reproduce.py --item fig_9 --from-results` |
| Fig. 10 | `figures/reproduced/fig_10.png`<br>`figures/reproduced/fig_10.svg`<br>`figures/reproduced/fig_10.pdf` | `python scripts/reproduce.py --item fig_10 --from-results` |
| Fig. 11 | `figures/reproduced/fig_11.png`<br>`figures/reproduced/fig_11.svg`<br>`figures/reproduced/fig_11.pdf` | `python scripts/reproduce.py --item fig_11 --from-results` |
| Fig. 12 | `figures/reproduced/fig_12.png`<br>`figures/reproduced/fig_12.svg`<br>`figures/reproduced/fig_12.pdf` | `python scripts/reproduce.py --item fig_12 --from-results` |
| Fig. 13 | `figures/reproduced/fig_13.png`<br>`figures/reproduced/fig_13.svg`<br>`figures/reproduced/fig_13.pdf` | `python scripts/reproduce.py --item fig_13 --from-results` |
| Fig. 14 | `figures/reproduced/fig_14.png`<br>`figures/reproduced/fig_14.svg`<br>`figures/reproduced/fig_14.pdf` | `python scripts/reproduce.py --item fig_14 --from-results` |
| Fig. 15 | `figures/reproduced/fig_15.png`<br>`figures/reproduced/fig_15.svg`<br>`figures/reproduced/fig_15.pdf` | `python scripts/reproduce.py --item fig_15 --from-results` |
| Fig. S1 | `figures/reproduced/fig_s1.png`<br>`figures/reproduced/fig_s1.svg`<br>`figures/reproduced/fig_s1.pdf` | `python scripts/reproduce.py --item fig_s1 --from-results` |
| Fig. S2 | `figures/reproduced/fig_s2.png`<br>`figures/reproduced/fig_s2.svg`<br>`figures/reproduced/fig_s2.pdf` | `python scripts/reproduce.py --item fig_s2 --from-results` |
| Fig. S3 | `figures/reproduced/fig_s3.png`<br>`figures/reproduced/fig_s3.svg`<br>`figures/reproduced/fig_s3.pdf` | `python scripts/reproduce.py --item fig_s3 --from-results` |
| Fig. S4 | `figures/reproduced/fig_s4.png`<br>`figures/reproduced/fig_s4.svg`<br>`figures/reproduced/fig_s4.pdf` | `python scripts/reproduce.py --item fig_s4 --from-results` |
| Fig. S5 | `figures/reproduced/fig_s5.png`<br>`figures/reproduced/fig_s5.svg`<br>`figures/reproduced/fig_s5.pdf` | `python scripts/reproduce.py --item fig_s5 --from-results` |
| Fig. S6 | `figures/reproduced/fig_s6.png`<br>`figures/reproduced/fig_s6.svg`<br>`figures/reproduced/fig_s6.pdf` | `python scripts/reproduce.py --item fig_s6 --from-results` |
| Fig. S7 | `figures/reproduced/fig_s7.png`<br>`figures/reproduced/fig_s7.svg`<br>`figures/reproduced/fig_s7.pdf` | `python scripts/reproduce.py --item fig_s7 --from-results` |
| Data S1 / README | `results/supplementary_data/README.csv` | `python scripts/reproduce.py --item data_s1_readme --from-results` |
| Data S1 / DM_full | `results/supplementary_data/DM_full.csv` | `python scripts/reproduce.py --item data_s1_dm_full --from-results` |
| Data S1 / Faults_39 | `results/supplementary_data/Faults_39.csv` | `python scripts/reproduce.py --item data_s1_faults_39 --from-results` |
| Data S1 / Extension_tests | `results/supplementary_data/Extension_tests.csv` | `python scripts/reproduce.py --item data_s1_extension_tests --from-results` |
| Data S1 / TI_errors_full | `results/supplementary_data/TI_errors_full.csv` | `python scripts/reproduce.py --item data_s1_ti_errors_full --from-results` |
| Data S1 / TI_attention_full | `results/supplementary_data/TI_attention_full.csv` | `python scripts/reproduce.py --item data_s1_ti_attention_full --from-results` |
| Data S1 / Yaw_full | `results/supplementary_data/Yaw_full.csv` | `python scripts/reproduce.py --item data_s1_yaw_full --from-results` |
| Data S1 / Baseline_configurations | `results/supplementary_data/Baseline_configurations.csv` | `python scripts/reproduce.py --item data_s1_baseline_configurations --from-results` |
| Data S1 / Physics_regimes | `results/supplementary_data/Physics_regimes.csv` | `python scripts/reproduce.py --item data_s1_physics_regimes --from-results` |
