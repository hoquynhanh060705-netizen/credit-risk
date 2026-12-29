# Phase 2 P1.4 — Representation Extracts (`EREL_20261229_p1_4`), `e08_8` & Parity Report

- **Generated (UTC):** `2026-12-29T12:14:01.802099+00:00`
- **Release:** `EREL_20261229_p1_4` (`C:\Users\Quynh Anh\Desktop\ĐA2\credit-risk-data\02_features\representation_extracts\EREL_20261229_p1_4`)
- **Acceptance Passed:** `True`
- **Failures:** `[]`

## 1. Resource & Runtime (DuckDB 1500MB, 2 threads, isolated subprocesses)

| Worker | Peak RSS (GB) | Peak USS (GB) | Peak Spill (MB) | Runtime (s) |
| --- | ---: | ---: | ---: | ---: |
| P1.4A (`cba_contract_t0` + `e08_static`) | 1.263 | 1.223 | 0.0 | 170.46 |
| P1.4B (`applprev_t0`) | 0.754 | 0.722 | 0.0 | 4.61 |

## 2. Independent PIT Audit

- **E08 Node Audit:** `{"nodes_total": 7690830, "nodes_active": 2319097, "nodes_closed": 5371733, "closed_nodes_with_post_t0_repayment": 0, "nodes_with_start_ge_t0": 0, "nodes_d2_not_before_t0": 0, "nodes_matched_d1_d2": 7360796, "d1_rows_raw": 13347902, "d1_duplicate_rows": 0, "closed_slots_post_t0_repayment_dropped": 29526, "closed_slots_post_t0_start_dropped": 2434}`
- **E08 Independent D2/D1 Audit:** `{"d2_act_slots_kept": 39646903, "d2_cls_slots_kept": 118432815, "d2_act_violations": 0, "d2_cls_violations": 0, "d1_raw_rows_closed_repayment_ge_t0": 29526, "d1_raw_rows_closed_start_ge_t0": 2434, "d1_raw_rows_active_start_ge_t0": 22724}`
- **APPLPREV Audit:** `{"n_events": 5153192, "n_cases_with_events": 1012883, "cdays_ge_t0_violations": 0, "unmasked_post_t0_debt_violations": 0, "mutually_exclusive_status_violations": 0}`

## 3. Parity vs Independent Baselines

| Baseline Check | Passed | New Rows | Base Rows | Null Mismatches | Value Mismatches | Max Abs Diff |
| --- | --- | ---: | ---: | --- | --- | --- |
| `b3_cba_contract_t0` | `True` | 7,377,269 | 7,377,269 | `{}` | `{}` | `{}` |
| `b3_cba_static_t0` | `True` | 1,297,556 | 1,297,556 | `{}` | `{}` | `{}` |
| `e08_static_train_fit` | `True` | 828,906 | 828,906 | `{}` | `{}` | `{}` |
| `e08_static_train_stop` | `True` | 241,856 | 241,856 | `{}` | `{}` | `{}` |
| `e08_static_validation` | `True` | 226,794 | 226,794 | `{}` | `{}` | `{}` |
| `b3_applprev_t0` | `True` | 5,153,192 | 5,153,192 | `{}` | `{}` | `{}` |

## 4. `e08_8` Virtual View, Reproducibility & P1.3 Regression

- **`e08_8` Virtual View:** `passed=True`, rows=1,297,556, cols=9, runtime=2.065s
- **Integrity & Ordering Contract:** `passed=True`, `cba_contract_t0`: `{'rows': 7377269, 'null_keys': 0, 'duplicate_case_rn': 0, 'invalid_rn_range': 0, 'conservation_mismatches': 0, 'within_partition_order_violations': 0, 'partition_transitions': 7, 'global_sort': False, 'ordering_contract': 'sorted_(case_id,rn)_within_MOD(case_id,8);consumers_must_join_on_(case_id,rn)'}`, `applprev_t0`: `{'rows': 5153192, 'null_keys': 0, 'duplicate_case_num_group1': 0, 'duplicate_case_cdays_num_group1': 0, 'global_order_violations': 0, 'ordering_contract': 'globally_sorted_by_(case_id,cdays,num_group1)_asc'}`
- **Reproducibility:** `e08_static=True`, `cba_contract_t0=True`, `applprev_t0=True`
- **P1.3 Regression:** `passed=True`
