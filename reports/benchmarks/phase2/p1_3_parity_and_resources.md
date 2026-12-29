# Phase 2 — P1.3 Materialization, Virtual Views, Cache & Parity Report

- Cohort release: `FREL_20261229_p1_3` (`1.297.556` cases, split-independent, `test_rows=0`)
- `e08_8`: **DEFERRED_TO_P1_4** (per Decision B2; not run, not marked PASS).
- `comp_106` read speedup: Virtual View `41.40s` vs Cached Matrix `2.07s`

## Parity Summary

| Profile | Split | Mode | Passed | Null Diffs | Exact Diffs | F32 Diffs | Unaccepted F32 | Tolerated STDDEV |
| --- | --- | --- | :---: | --- | --- | --- | --- | --- |
| `pit1_comp_124` | `train_fit` | view | True | 0 | 0 | 0 | 0 | 0 |
| `pit1_comp_124` | `train_fit` | cache | True | 0 | 0 | 0 | 0 | 0 |
| `pit1_comp_124` | `train_stop` | view | True | 0 | 0 | 0 | 0 | 0 |
| `pit1_comp_124` | `train_stop` | cache | True | 0 | 0 | 0 | 0 | 0 |
| `pit1_comp_124` | `validation` | view | True | 0 | 0 | 0 | 0 | 0 |
| `pit1_comp_124` | `validation` | cache | True | 0 | 0 | 0 | 0 | 0 |
| `comp_106` | `train_fit` | view | True | 0 | 0 | 0 | 0 | 0 |
| `comp_106` | `train_fit` | cache | True | 0 | 0 | 0 | 0 | 0 |
| `comp_106` | `train_stop` | view | True | 0 | 0 | 0 | 0 | 0 |
| `comp_106` | `train_stop` | cache | True | 0 | 0 | 0 | 0 | 0 |
| `comp_106` | `validation` | view | True | 0 | 0 | 0 | 0 | 0 |
| `comp_106` | `validation` | cache | True | 0 | 0 | 0 | 0 | 0 |
| `clean_38` | `train_fit` | view | True | 0 | 0 | 0 | 0 | 0 |
| `clean_38` | `train_stop` | view | True | 0 | 0 | 0 | 0 | 0 |
| `clean_38` | `validation` | view | True | 0 | 0 | 0 | 0 | 0 |
| `p2_28` | `train_fit` | view | True | 0 | 0 | 2 | 0 | 8 |
| `p2_28` | `train_stop` | view | True | 0 | 0 | 2 | 0 | 3 |
| `p2_28` | `validation` | view | True | 0 | 0 | 0 | 0 | 0 |

## Resource Footprint

| Step | Time (s) | Peak RSS (GB) | Peak USS (GB) | Peak Spill (MB) |
| --- | ---: | ---: | ---: | ---: |
| `P1.3A:d01_applprev` | 33.45 | 0.626 | 0.59 | 0.0 |
| `P1.3A:d02_bureau_summary` | 13.35 | 0.459 | 0.422 | 0.0 |
| `P1.3A:d03_profile` | 18.99 | 0.718 | 0.683 | 0.0 |
| `P1.3A:d04_bureau_b` | 9.55 | 0.449 | 0.412 | 0.0 |
| `P1.3A:d05_bureau_a` | 104.93 | 0.928 | 0.891 | 0.0 |
| `P1.3A:d06_person` | 18.48 | 0.689 | 0.653 | 0.0 |
| `P1.3A:d07_static_app` | 33.6 | 0.64 | 0.603 | 0.0 |
| `P1.3A:d08_cashflow_liquidity` | 12.75 | 0.385 | 0.346 | 0.0 |
| `P1.3A:d09_financial_ratios` | 3.45 | 0.473 | 0.435 | 0.0 |
| `P1.3B:p2_depth2` | 1630.16 | 1.063 | 1.025 | 0.0 |
| `P1.3C:cache_pit1_comp_124` | 71.72 | 1.536 | 1.501 | 286.1 |
| `P1.3C:cache_comp_106` | 67.52 | 1.492 | 1.456 | 175.8 |
| `P1.3D:parity_pit1_comp_124` | 239.65 | 2.031 | 1.993 | 264.4 |
| `P1.3D:parity_comp_106` | 200.22 | 1.916 | 1.84 | 164.1 |
| `P1.3D:parity_clean_38` | 47.73 | 0.884 | 0.845 | 0.0 |
| `P1.3D:parity_p2_28` | 12.47 | 0.293 | 0.254 | 0.0 |

## Reproducibility (Run 1 vs Run 2)

- `d01_applprev`: identical=True
- `d05_bureau_a`: identical=True
- `d07_static_app`: identical=True
- `p2_depth2`: identical=True
