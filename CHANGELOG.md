# Release changes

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
