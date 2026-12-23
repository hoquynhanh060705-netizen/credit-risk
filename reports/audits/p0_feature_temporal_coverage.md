# P0.1 — Độ phủ thời gian & Concept Drift của 134 biến Gold W4 rev1

> **Phạm vi: chỉ năm 2019** (`TRAIN_FIT` 2019-01..10 + `TRAIN_STOP` 2019-11..12; 828,906 + 241,856 dòng). Không đọc VALIDATION/TEST; kết luận 'ổn định' KHÔNG cam kết cho thay đổi schema năm 2020 (Quyết định B1 = Phương án B).

## Tổng hợp phân loại (ưu tiên không chồng lấn)

| Lớp | Số biến |
| --- | ---: |
| DEAD_ALL | 1 |
| TIME_EXTINCT | 5 |
| TIME_EMERGENT | 3 |
| HIGH_NULL | 32 |
| CONCEPT_DRIFT | 2 |
| CSI_DRIFT | 4 |
| STABLE_2019 | 87 |

Tổng: 134/134 biến. Ngưỡng do Coder chọn: `csi=0.25`, `auc_sign_dev=0.02`, `auc_sign_months=2`, `strength_slope_max=-0.003`, `strength_drop_min=0.03`, `min_class_rows_for_auc=30`

## DEAD_ALL (1)

| Biến | cov sớm 01–09 | cov STOP | null | CSI | AUC slope/th | cờ phụ |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `housing_type` | 0.000 | 0.000 | 1.000 | 0.000 | — | HIGH_NULL, LOW_INFORMATIVE_COVERAGE_LT_10PCT |

## TIME_EXTINCT (5)

| Biến | cov sớm 01–09 | cov STOP | null | CSI | AUC slope/th | cờ phụ |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `has_tax_records` | 0.549 | 0.000 | 0.000 | 6.685 | -0.001 | CSI_DRIFT |
| `tax_record_count` | 0.549 | 0.000 | 0.000 | 6.061 | 0.002 | CSI_DRIFT |
| `tax_employer_pmt_mean` | 0.549 | 0.000 | 0.624 | 5.567 | -0.002 | CSI_DRIFT |
| `tax_employer_pmt_max` | 0.549 | 0.000 | 0.624 | 5.567 | -0.003 | CSI_DRIFT |
| `tax_employer_distinct_count` | 0.549 | 0.000 | 0.000 | 6.318 | -0.000 | CSI_DRIFT |

## TIME_EMERGENT (3)

| Biến | cov sớm 01–09 | cov STOP | null | CSI | AUC slope/th | cờ phụ |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `cba_closed_credit_limit_max` | 0.212 | 0.413 | 0.727 | 0.153 | -0.001 |  |
| `cba_closed_total_amount_max` | 0.429 | 0.800 | 0.454 | 0.495 | -0.001 | CSI_DRIFT |
| `cba_closed_monthly_instalment_mean` | 0.444 | 0.826 | 0.436 | 0.550 | 0.003 | CSI_DRIFT |

## HIGH_NULL (32)

| Biến | cov sớm 01–09 | cov STOP | null | CSI | AUC slope/th | cờ phụ |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bureau_risk_score` | 0.038 | 0.030 | 0.964 | 0.002 | 0.000 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `gender` | 0.008 | 0.009 | 0.992 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `num_dependents` | 0.029 | 0.012 | 0.976 | 0.014 | -0.004 | CONCEPT_DRIFT, LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_active_credit_amount_max` | 0.011 | 0.019 | 0.987 | 0.004 | 0.006 | CONCEPT_DRIFT, LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_active_credit_limit_max` | 0.011 | 0.023 | 0.985 | 0.006 | -0.005 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_closed_credit_limit_max` | 0.006 | 0.013 | 0.992 | 0.004 | -0.013 | CONCEPT_DRIFT, LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_outstanding_debt_max` | 0.011 | 0.019 | 0.987 | 0.004 | 0.009 | CONCEPT_DRIFT, LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_unpaid_debt_max` | 0.015 | 0.029 | 0.980 | 0.007 | -0.003 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_active_residual_amount_max` | 0.011 | 0.023 | 0.985 | 0.006 | -0.006 | CONCEPT_DRIFT, LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_active_guaranteed_residual_max` | 0.011 | 0.023 | 0.985 | 0.006 | -0.006 | CONCEPT_DRIFT, LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_active_instalment_mean` | 0.011 | 0.019 | 0.987 | 0.004 | -0.005 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_active_instalment_max` | 0.011 | 0.019 | 0.987 | 0.004 | -0.005 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_closed_secured_instalment_mean` | 0.013 | 0.024 | 0.983 | 0.005 | -0.000 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_active_secured_total_amount_max` | 0.015 | 0.029 | 0.980 | 0.007 | 0.003 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_closed_secured_total_amount_max` | 0.013 | 0.024 | 0.983 | 0.005 | -0.002 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_active_overdue_amount_max` | 0.015 | 0.029 | 0.980 | 0.007 | -0.002 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_reported_credit_quantity_max` | 0.015 | 0.029 | 0.980 | 0.007 | -0.001 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `cbb_reported_closed_credit_quantity_max` | 0.013 | 0.024 | 0.983 | 0.005 | -0.002 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `person_applicant_children_max` | 0.007 | 0.007 | 0.993 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `static_cross_sell_flag` | 0.008 | 0.009 | 0.992 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `static_demographic_change_flag` | 0.053 | 0.051 | 0.948 | 0.000 | -0.000 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `static_employment_length_change_flag` | 0.027 | 0.032 | 0.971 | 0.001 | 0.001 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `debitcard_avg_balance_180d_mean` | 0.007 | 0.006 | 0.993 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `debitcard_avg_balance_180d_max` | 0.007 | 0.006 | 0.993 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `debitcard_turnover_30d_mean` | 0.007 | 0.006 | 0.994 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `debitcard_turnover_30d_max` | 0.007 | 0.006 | 0.994 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `debitcard_turnover_180d_mean` | 0.007 | 0.006 | 0.994 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `debitcard_turnover_180d_max` | 0.007 | 0.006 | 0.994 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `deposit_amount_sum` | 0.069 | 0.059 | 0.934 | 0.002 | -0.003 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `deposit_amount_max` | 0.069 | 0.059 | 0.934 | 0.002 | -0.003 | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `ratio_avg_balance_to_annuity` | 0.007 | 0.006 | 0.993 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |
| `ratio_balance_to_current_debt` | 0.004 | 0.004 | 0.996 | 0.000 | — | LOW_INFORMATIVE_COVERAGE_LT_10PCT |

## CONCEPT_DRIFT (2)

| Biến | cov sớm 01–09 | cov STOP | null | CSI | AUC slope/th | cờ phụ |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `person_contact_role_nunique` | 1.000 | 1.000 | 0.000 | 0.009 | -0.004 |  |
| `person_education_nunique` | 1.000 | 1.000 | 0.000 | 0.003 | -0.004 |  |

## CSI_DRIFT (4)

| Biến | cov sớm 01–09 | cov STOP | null | CSI | AUC slope/th | cờ phụ |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `has_d02_bureau_records` | 0.965 | 1.000 | 0.000 | 0.324 | 0.000 |  |
| `cba_record_count` | 0.857 | 0.950 | 0.000 | 0.819 | -0.000 |  |
| `cba_closed_status_distinct_count` | 0.857 | 0.950 | 0.000 | 0.547 | -0.000 |  |
| `cba_closed_credit_purpose_distinct_count` | 0.857 | 0.950 | 0.000 | 0.557 | -0.004 |  |

## Chuỗi 12 tháng của nhóm thuế D08 (informative_coverage)

| Biến | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `has_tax_records` | 0.471 | 0.629 | 0.665 | 0.654 | 0.635 | 0.667 | 0.649 | 0.656 | 0.025 | 0.000 | 0.000 | 0.000 |
| `tax_record_count` | 0.471 | 0.629 | 0.665 | 0.654 | 0.635 | 0.667 | 0.649 | 0.656 | 0.025 | 0.000 | 0.000 | 0.000 |
| `tax_employer_pmt_mean` | 0.471 | 0.629 | 0.665 | 0.654 | 0.635 | 0.667 | 0.649 | 0.656 | 0.025 | 0.000 | 0.000 | 0.000 |
| `tax_employer_pmt_max` | 0.471 | 0.629 | 0.665 | 0.654 | 0.635 | 0.667 | 0.649 | 0.656 | 0.025 | 0.000 | 0.000 | 0.000 |
| `tax_employer_distinct_count` | 0.471 | 0.629 | 0.665 | 0.654 | 0.635 | 0.667 | 0.649 | 0.656 | 0.025 | 0.000 | 0.000 | 0.000 |

Chi tiết 134 biến × 12 tháng (null_rate, oov_rate, informative_coverage, AUC) nằm trong file JSON cùng tên.
