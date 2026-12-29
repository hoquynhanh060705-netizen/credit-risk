# Phase 2 — P1.1 Extended Source Parity & Source DQ Gate

Reuse B1: applprev_1, credit_bureau_a_1, credit_bureau_a_2, credit_bureau_b_2. Verified remaining used tables against `SREL_20261110_train_v2` (Read-Only, non-TEST splits).

| Table | Rows (non-TEST) | TRY_CAST errs | Quarantined | Dup extra | Orphan | DQ Pass | Exact Mismatches | Float32 Mismatches | Parity Pass | Peak RSS (GB) | Peak USS (GB) | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- | --- | :---: | ---: | ---: | ---: |
| `base` | 1,297,556 | 0 | 0 | 0 | 0 | True | 0 | 0 | True | 0.247 | 0.217 | 2.15 |
| `static_0` | 1,297,556 | 0 | 0 | 0 | 0 | True | 0 | 0 | True | 1.676 | 1.649 | 41.6 |
| `static_cb_0` | 1,271,679 | 0 | 0 | 0 | 0 | True | 0 | 0 | True | 0.927 | 0.899 | 8.71 |
| `person_1` | 2,617,952 | 0 | 0 | 0 | 0 | True | 0 | 0 | True | 1.49 | 1.464 | 13.92 |
| `credit_bureau_b_1` | 64,350 | 0 | 0 | 0 | 0 | True | 0 | 0 | True | 0.208 | 0.179 | 2.67 |
| `debitcard_1` | 130,131 | 0 | 0 | 0 | 0 | True | 0 | 0 | True | 0.161 | 0.133 | 2.28 |
| `deposit_1` | 120,095 | 0 | 0 | 0 | 0 | True | 0 | 0 | True | 0.143 | 0.115 | 2.23 |
| `tax_registry_c_1` | 3,343,800 | 0 | 0 | 0 | 0 | True | 0 | 0 | True | 0.435 | 0.406 | 5.74 |

## Reproducibility (2 runs)

- `static_0`: dq_identical=True, parity_identical=True
- `person_1`: dq_identical=True, parity_identical=True
