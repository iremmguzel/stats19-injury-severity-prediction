# E4 summary

**E4 acceptance: ACCEPTED**

Sign: positive delta = in favour of SOFT. Interval: paired collision-cluster bootstrap, 95% percentile.
Primary E4 evidence comes only from 2026; the periods in this table are descriptive.

## Main population (concordant_ibrs)

| Pair | Cell | Period | n | Primary dBrier | Platt dBrier | Control dBrier | dAP |
|---|---|---|---|---|---|---|---|
| main | val | 2024, in-sample, SOFT indirect leakage risk | 101,193 | +0.0004 [+0.0002, +0.0005] | -0.0000 [-0.0001, +0.0001] | -0.0001 [-0.0002, +0.0000] | -0.0002 [-0.0011, +0.0006] |
| main | seen_2025 | 2025, seen in the pilot study, SOFT indirect leakage risk | 110,093 | +0.0005 [+0.0004, +0.0006] | +0.0002 [+0.0001, +0.0003] | +0.0000 [-0.0001, +0.0002] | +0.0015 [+0.0007, +0.0024] |
| main | seen_2025_h1 | 2025, seen in the pilot study, SOFT indirect leakage risk | 50,522 | +0.0004 [+0.0003, +0.0006] | +0.0000 [-0.0001, +0.0001] | -0.0002 [-0.0004, -0.0000] | +0.0003 [-0.0009, +0.0016] |
| met_excluded | val | 2024, in-sample, SOFT indirect leakage risk | 101,193 | -0.0000 [-0.0002, +0.0001] | +0.0001 [-0.0000, +0.0002] | -0.0001 [-0.0002, +0.0000] | +0.0008 [-0.0001, +0.0018] |
| met_excluded | seen_2025 | 2025, seen in the pilot study, SOFT indirect leakage risk | 110,093 | +0.0001 [-0.0001, +0.0002] | -0.0001 [-0.0002, -0.0000] | -0.0001 [-0.0002, +0.0000] | -0.0010 [-0.0020, -0.0002] |
| met_excluded | seen_2025_h1 | 2025, seen in the pilot study, SOFT indirect leakage risk | 50,522 | +0.0002 [-0.0000, +0.0004] | -0.0001 [-0.0003, -0.0000] | -0.0001 [-0.0002, +0.0001] | -0.0010 [-0.0023, +0.0003] |

## Secondary populations - secondary: descriptive (not used for selection; not interpreted for or against SOFT)

| Pair | Cell | Period | n | Primary dBrier | Platt dBrier | Control dBrier | dAP |
|---|---|---|---|---|---|---|---|
| main | val_ibrs_flag | 2024, in-sample, SOFT indirect leakage risk | 101,483 | +0.0004 [+0.0003, +0.0005] | -0.0000 [-0.0001, +0.0001] | -0.0001 [-0.0002, +0.0000] | -0.0002 [-0.0011, +0.0006] |
| main | val_all | 2024, in-sample, SOFT indirect leakage risk | 128,272 | -0.0000 [-0.0001, +0.0001] | -0.0001 [-0.0002, -0.0000] | +0.0000 [-0.0000, +0.0001] | -0.0009 [-0.0017, -0.0001] |
| main | seen_2025_ibrs_flag | 2025, seen in the pilot study, SOFT indirect leakage risk | 110,489 | +0.0005 [+0.0004, +0.0006] | +0.0002 [+0.0001, +0.0003] | +0.0000 [-0.0001, +0.0002] | +0.0015 [+0.0007, +0.0024] |
| main | seen_2025_all | 2025, seen in the pilot study, SOFT indirect leakage risk | 127,883 | +0.0003 [+0.0002, +0.0004] | +0.0002 [+0.0001, +0.0003] | +0.0003 [+0.0002, +0.0004] | +0.0012 [+0.0003, +0.0020] |

## Notes

- 2024: used for model and threshold selection; calibration parameters fitted on the same rows (in-sample); not independent performance evidence
- 2025: period evaluation outside selection; seen in the pilot study
- SOFT arm: indirect leakage risk (the DfT model has seen 2024)
- SOFT arm: indirect leakage risk (the DfT model has seen 2025) + seen in the pilot study
- Secondary population ibrs_flag: reference y_raw; outside IBRS y_soft may differ from y_raw and label quality is lower than in the main cohort; not main E4 evidence
- Secondary population all records: reference y_raw; in non-IBRS and discordant rows y_soft differs from y_raw and the HARD arm is measured against its own training target; not main E4 evidence
- 2025 January-June subset: covers the same calendar months as 2026 January-June (the record composition is not the same); it does not equalise provisional data, unit transitions or system changes
- Main E4 pair: HARD = the selected missing-data experiment run (E2_hgb_S2, reused), SOFT = training on the DfT severity adjustment probability
- Met-excluded sensitivity: both arms trained without Metropolitan Police training rows; evaluation population all concordant_ibrs rows
