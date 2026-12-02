# SWELL-KW source and derived data

The official source is:

W. Kraaij, S. Koldijk, and M. Sappelli (2014), *The SWELL Knowledge Work Dataset
for Stress and User Modeling Research*, DANS Data Station Social Sciences and
Humanities, version 4.1, [DOI 10.17026/DANS-X55-69ZP](https://doi.org/10.17026/DANS-X55-69ZP).

Related publication: S. Koldijk, M. Sappelli, S. Verberne, M. A. Neerincx, and
W. Kraaij (2014), *The SWELL Knowledge Work Dataset for Stress and User Modeling
Research*, Proceedings of the 16th ACM International Conference on Multimodal
Interaction (ICMI 2014).

The official dataset metadata states
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The original raw files are downloaded into the ignored `project/data/raw`
directory. File IDs, original names and checksums are recorded in `sources.json`
and `results/source_manifest.json`.

The redistributed processed dataset, source-derived example inputs, block labels,
split tables and predictions in `results` are derived from SWELL-KW and are
provided under the same CC BY-NC-SA 4.0 terms with the attribution above.
Changes include selecting physiology/mouse/keyboard features, audited missing
value and timestamp handling, excluding relaxation/unobservable minutes,
participant splitting, constructing relative binary RSME labels and training-only
imputation/clipping/standardization. The original source files are not changed.

This notice concerns source and derived data; it does not assert ownership of
the original dataset or assign a new license to unrelated repository code.
