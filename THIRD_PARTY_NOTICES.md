# Third-party notices

ParetoSignal integrates independently developed libraries; their authors retain their respective rights. Python packages are installed as dependencies rather than vendored. Exact installed versions are in requirements-tested.txt and experiment config files.

## ECGSYN

The unmodified `.m` sources in `third_party/ecgsyn` were obtained from the official PhysioNet ECGSYN 1.0.0 archive. Copyright (c) 2003 Patrick McSharry and Gari Clifford. Original source notices and the archive's license text are retained. Current PhysioNet distribution and license: https://physionet.org/content/ecgsyn/1.0.0/ and https://physionet.org/content/ecgsyn/view-license/1.0.0/ . The Python workbench does not import these sources; the optional Matlab script invokes them separately. No proprietary Numerical Recipes source is included.

## MIT-BIH derived data

Contains information from the MIT-BIH Arrhythmia Database, made available under the ODC Attribution License v1.0. The attribution, modifications, original source URLs, checksum manifest and license URI are adjacent to the derived CSV. See published_benchmarks/MITDB_ATTRIBUTION.md.

## Other sources

SymbolicRegressionToolkit is distributed as a GPL-3.0-only dependency; only newly generated numerical equation samples are included here. PMLB package metadata identifies MIT licensing; source/dataset identity is retained in DATA_SOURCES.md. Raw dysts_data archives are not redistributed. Verify upstream data redistribution terms for additional data before publishing a suite.
