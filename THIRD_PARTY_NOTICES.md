# Third-party notices

PI-EEF software is MIT licensed (LICENSE). Wind Farm A/B operational data
and author-produced published results are CC BY 4.0 (LICENSE-DATA).

Kelmarsh SCADA: Plumley, C. and Takeuchi, R., *Kelmarsh wind farm data*,
version 4, Zenodo (2025), https://doi.org/10.5281/zenodo.16807551.
This is manuscript reference [33]. Retain this attribution under CC BY 4.0.
The auxiliary archive contains selected SCADA variables used in the study.
The complete original public archive is available through the cited dataset.

GFS: NOAA National Centers for Environmental Information, *Global Forecast
System*, manuscript reference [34]:
https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast.
These are NOAA public data. Credit NOAA and the cited source.

ECMWF: the supplied Wind Farm A/B fields are the author-prepared forecast
archive used in the study, provided for reproducing the reported results.
Their issue and availability times are not recorded in the files. This release
does not assign a new software licence to those fields.

The CFD engine retains its own terms. roughFoam and associated OpenFOAM-derived
solver code are GPLv3-or-later; see src/pieef/cfd_engine/COPYING and source headers.
cJSON is MIT licensed, copyright Dave Gamble and cJSON contributors; the full
licence notice is in src/pieef/cfd_engine/LICENSE-cJSON and beside the source. These components are not
relicensed by the top-level MIT file.

## Time-series models

The code under [src/pieef/time_series](src/pieef/time_series/) uses the following upstream implementations. Each package contains the corresponding upstream licence. The wind-power interface and the per-origin evaluation of TimesNet are described in the [reproduction guide](docs/TIME_SERIES.md).

| Model | Source at the fixed revision | Licence |
| --- | --- | --- |
| DLinear | [cure-lab/LTSF-Linear @ 0c113668a3](https://github.com/cure-lab/LTSF-Linear/tree/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6) | [Apache-2.0](src/pieef/time_series/dlinear/LICENSE) |
| iTransformer | [thuml/iTransformer @ c2426e68ca](https://github.com/thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124) | [MIT](src/pieef/time_series/itransformer/LICENSE) |
| TimesNet | [thuml/Time-Series-Library @ 4e938a1767](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e) | [MIT](src/pieef/time_series/timesnet/LICENSE) |
| TimeMixer | [kwuking/TimeMixer @ e24610583b](https://github.com/kwuking/TimeMixer/tree/e24610583b36fdd8c76cc17a8df4e65759a5f460) | [Apache-2.0](src/pieef/time_series/timemixer/LICENSE) |

The upstream files retain their forecasting logic. Imports are package-relative. The iTransformer attention file contains only the two classes used here. Unused example scripts, optional attention libraries and upstream training programs are not required.
