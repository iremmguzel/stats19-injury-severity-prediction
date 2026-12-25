# Data source, licence and attribution

## Data source

This project uses the Road Safety Open Data (STATS19) published by the UK Department for Transport (DfT):
https://www.gov.uk/government/statistical-data-sets/road-safety-open-data

Files used:

- the 2021-2025 final `collision`, `vehicle` and `casualty` files (15 CSV files);
- the 2026 January-June provisional `collision`, `vehicle` and `casualty` files (final test only);
- the DfT data guide (road safety open dataset data guide, 2025) and the severity adjustment guidance.

The raw data are not included in this repository. [docs/reproduction.md](docs/reproduction.md#raw-data) describes
where the files are expected.

## Licence of the data and attribution

The data are published under the Open Government Licence v3.0 (OGL):
https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/

> Contains public sector information licensed under the Open Government Licence v3.0.

| Topic | Note |
|---|---|
| **No endorsement** | This is an independent research project. It is not affiliated with, endorsed by or produced on behalf of the Department for Transport, and its results are not official statistics. |
| **No warranty** | Under the OGL the information is licensed "as is". |
| **Fields used** | The open dataset contains only the fields that DfT publishes. The models use 35 features taken or derived from published columns (`hour` is derived from `time`). Dates, coordinates, LSOA codes and record identifiers are not used as features. |
| **Provisional data** | The 2026 January-June files are unvalidated provisional data and may be revised by DfT. |
| **Severity adjustment** | The adjusted-severity probabilities (`*_adjusted_severity_*` columns) are DfT's statistical adjustment for the change to injury-based reporting systems and should be read together with DfT's severity adjustment guidance. |

## Data snapshot

DfT replaces the published files when a new year is added, and earlier versions of the severity adjustment
probabilities are not publicly archived. Files downloaded later may therefore differ from the ones used here,
especially in the adjusted-severity columns, and the results may then not reproduce exactly. The files used in the
study are identified by their SHA-256 checksums in the release integrity record
(`integrity/release_integrity.json`, described in
[docs/validation.md](docs/validation.md#release-integrity-and-reproduction-records)).

## Licences of the project's own content

The project's source code is licensed under the MIT License ([LICENSE](LICENSE)), and its original results and
documentation under CC BY 4.0 ([LICENSE-CC-BY-4.0.md](LICENSE-CC-BY-4.0.md)); the [README](README.md#data-and-licence)
lists the files each licence covers. These licences do not cover the STATS19 data: the OGL terms and the attribution
above continue to apply to the data and to values reproduced from them.
