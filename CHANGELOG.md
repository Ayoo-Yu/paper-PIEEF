# Release changes

## R2 time-series benchmarks, 2026-12-24

- Adapt DLinear, iTransformer, TimesNet and TimeMixer from the linked upstream implementations. Keep the original chronological splits and training budgets. Select TimesNet periods separately at each origin during evaluation.
- Publish 80 Wind Farm A fits and 18 extension-site DLinear fits with weights, forecasts and validation histories. Update the four-horizon loss archive, paired statistics, comparison tables, figures and Supplementary Data S1. The original and matched PI-EEF forecasts are unchanged.

## R2 LightGBM settings, 2026-12-24

- Correct Table S1 and Supplementary Data S1 to show that LightGBM row subsampling was disabled. Column subsampling was 0.8. Training code and numerical results are unchanged.

## R2 main tables, 2026-12-24

- Add Table 6 on four-hour probabilistic forecasts. The probability check reproduces all 50 values from the released scores and checks them against Supplementary Data S1.
- Table 7 reports the results at Kelmarsh and Wind Farm B, Table 8 reports matched inference costs and Table 9 reports computational cost by turbine count. Empty fields preserve the merged headers of Tables 6 and 7 in the CSV files. The underlying results, model files, figures and supplementary tables are unchanged.

## R2 table definitions and Supplementary Data S1, 2026-12-23

- Clarify the training data used to flag power anomalies, turbine selection for simulated outages, and headings in Tables S9, S14 and S20. Align the table descriptions with the revised manuscript.
- Report neural parameter counts and LightGBM model size in the inference cost table (now Table 8). The LightGBM entry gives the tree count and the maximum number of leaves per tree. The verification script checks these settings for all three seeds.
- Identify the frozen models used for quantile forecasting in Supplementary Data S1 and label the target counts per seed. All numerical results and model files are unchanged.

## R2 quantile head settings, 2026-12-23

- Add the 4 h quantile head architecture and training settings to Table S2. These values match the existing configuration in `configs/r2/quantiles/protocol.json`. The models, scores and Supplementary Data S1 are unchanged.

## R2 figure and table update, 2026-12-23

- Restore the two-panel ECMWF schedule in Fig. 7 and its plotting script. The six-hour delay is an assumption for Wind Farms A and B.
- Specify the frozen-reading window and the training observations used to flag power anomalies in Table 2. The event flags, scores, checkpoints and Supplementary Data S1 are unchanged.

## R2 revision, 2026-12-23

- Restrict the Wind Farm A benchmark to 15 min, 1 h, 4 h and 12 h. Update Fig. 8, table exports, loss-test families, power-curve samples and Supplementary Data S1.
- Add the four-hour matched comparison, ordered quantile heads, raw timing calls and per-origin loss archives. Provide targeted checks and CPU replay commands.
- Keep local analysis outputs separate from the versioned files. Use training statistics from the checkpoints after numerical validation for frozen-model replay.

## R1 submission, 2026-11-03

Complete PI-EEF and experiment code, anonymised Wind Farm A/B inputs,
Kelmarsh SCADA and GFS extracts, frozen main-model checkpoints and predictions,
and paper results are assembled with data licensing and output-byte manifests.
Layouts use relative coordinates. Wind Farm A terrain input is withheld to
keep the site anonymous. No new training or timing measurements are included.
