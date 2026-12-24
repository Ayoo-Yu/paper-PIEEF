# PI-EEF · Wind power forecasting under non-ideal observations

Code, configurations and evaluation data for *A physics-guided framework for robust wind power forecasting under non-ideal observations* (Energy, EGY-D-26-13020, second revision).

[Download R2 models and evaluation arrays](https://github.com/Ayoo-Yu/paper-PIEEF/releases/tag/r2-revision-20261223.7) · [Supplementary Data S1](results/Supplementary_Data_S1.xlsx) · [Reproduction guide](docs/REPRODUCING.md) · [Archive checksums](release-assets.json) · [Earlier R1 release](https://github.com/Ayoo-Yu/paper-PIEEF/releases/tag/r1-submission-20261103)

Wind Farm A uses four forecast horizons of 15 min, 1 h, 4 h and 12 h. The 24 h history and 24 h outages describe inputs to the model. The four-hour benchmark and the matched comparison use different training protocols.

## Check the reported values

Use Python 3.10 and a compatible PyTorch build. From the repository root, run the following commands without Python's `-O` option. No model downloads are needed for these checks.

```sh
python -m pip install -r requirements.txt
python scripts/check_env.py
python scripts/verify_release.py
python scripts/verify_anonymisation.py
python scripts/check_r2.py
python scripts/check_time_series.py
python -m unittest discover -s tests -v
python scripts/run_public_demo.py
python scripts/reproduce.py --all --from-results
```

The demo runs synthetic inference. `check_r2.py` recomputes comparisons from the supplied records. `reproduce.py` exports 37 tables, 22 figure views and nine workbook sheets to `artifacts/reproduction/`. The [item list](configs/paper_items.json) gives paths relative to that directory. It uses stored table cells and numerical plot sources. Layouts can differ from the retained [paper figures](figures/paper/).

| Result | Inputs and outputs | Independent check |
| --- | --- | --- |
| Tables S13 and S14 | [Original benchmark](results/r2/benchmark/), [matched input plans and configurations](configs/r2/matched/), [600 paired rows](results/r2/matched/paired_600.csv) | `python scripts/check_r2.py --section s14` |
| [Table 6](results/tables/table_6.csv) and S1 `Faults_39`, columns G–K | [Quantile protocol](configs/r2/quantiles/protocol.json), [132 scores](results/r2/quantiles/per_seed_132.csv), [sheet row map](results/r2/quantiles/S1_rows.csv) | `python scripts/check_r2.py --section s1` |
| [Table 8](results/tables/table_8.csv) | [Timing protocol](configs/r2/timing/protocol.json), [individual calls](results/r2/timing/timings.csv), [window indices](results/r2/timing/windows.csv) | `python scripts/check_r2.py --section timing` |
| Fig. 8, Tables S3–S5 and S1 `DM_full` | [Benchmark cells](results/paper/source/fig08_benchmark.csv), [122 paired tests](results/r2/statistics/dm_all_122.csv) | `python scripts/check_r2.py --section statistics` |
| Tables 3, 4 and S6 | [Variant scores and operating regimes](results/r2/ablation/), [curve data](results/paper/source/) | `python scripts/check_r2.py --section ablations` |

The original benchmark ranks 15 models across five seeds. Table S14 uses seeds 13, 42 and 3407 for all five paired comparisons. Its original and Huber rows use the original PI-EEF checkpoints. The matched rows use refitted PI-EEF, ACFormer and LightGBM with the same two missingness indicators and training corruptions. Only the matched checkpoints enter Table 8. The ordered quantile heads in Table 6 use the original frozen four-hour PI-EEF models.

[Table 7](results/tables/table_7.csv) reports forecast errors at Kelmarsh and Wind Farm B. [Table 9](results/tables/table_9.csv) reports how computational cost varies with turbine count.

## Check predictions and statistical inference

The following commands download selected R2 attachments to `assets/`, validate their SHA-256 digests and extract them. To fetch every archive, omit `--only` and the filenames.

```sh
python scripts/download_release_assets.py --extract --only pieef_wind_farm_A.zip r2_4h.zip r2_losses.zip
python scripts/check_r2.py --assets
python scripts/recompute_dm.py
python scripts/run_frozen_inference.py --run-dir assets/pieef_wind_farm_A/h016/seed_13
python experiments/matched/check_weights.py
python experiments/quantiles/check_weights.py
```

The [guide](docs/REPRODUCING.md) gives full prediction, refitting and timing commands. The main archives contain 20 PI-EEF runs for Wind Farm A, nine for Kelmarsh and nine for Wind Farm B. The [time-series benchmarks](docs/TIME_SERIES.md) include validation-selected weights and forecasts for 80 Wind Farm A runs and 18 DLinear fits on the extension farms. Weights are also available for the nine matched runs and three quantile heads. The full quantile arrays can be regenerated from these heads. The release contains their scores and a sample for CPU checks.

To check the four direct time-series models, use the following commands. See the [time-series guide](docs/TIME_SERIES.md) for full inference, refitting and the input and output conventions.

~~~sh
python scripts/download_release_assets.py --extract --only r2_baselines.zip
python scripts/time_series.py --device cpu --sample 8 --faults
~~~

## Data and scope

[Data schema](data/SCHEMA.md) · [Method and protocol](docs/METHOD_AND_PROTOCOL.md) · [Anonymisation](docs/ANONYMISATION.md) · [Provenance](docs/PROVENANCE.md)

Wind Farms A and B use anonymised turbine IDs and relative layouts. Their ECMWF files are indexed by valid time and contain no per-run issue or receipt timestamps. The operational schedule is described in Section 3.1 and Supplementary Section S3.4. Wind Farm A terrain is withheld to protect site anonymity. CFD lookup tables and code are provided. Rebuilding that site's original terrain-flow simulation requires the withheld input. The public Fig. 6 uses relative elevation.

Kelmarsh SCADA and the GFS point extracts and vintage cube are supplied. The cube covers 367 daily runs initialised at 00 UTC from 2023-12-31 to 2024-12-31, with 3–33 h leads. It uses the archived availability times. The complete global GRIB archive is outside this release.

## Attribution

PI-EEF software is provided under the [MIT licence](LICENSE). Wind Farm A/B operational data and the authors' published results are [CC BY 4.0](LICENSE-DATA). See [third-party notices](THIRD_PARTY_NOTICES.md) for the terms covering the four upstream model implementations, ECMWF inputs and CFD components. Kelmarsh data [33] are from Plumley and Takeuchi, [*Kelmarsh wind farm data*, version 4](https://doi.org/10.5281/zenodo.16807551). GFS [34] is provided by [NOAA NCEI](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast).

Use [CITATION.cff](CITATION.cff) when citing this release.
