# Phase 2 — P2 Implementation Plan (Training/Import, MLflow Bundle Registry, Batch Inference, Decision Support Adapter & Monitoring)

- **Ngày lập:** 2026-12-29
- **Trạng thái:** `PLANNING_ONLY` (chưa triển khai code P2; chờ Human nghiệm thu P1 cuối cùng và cấp quyền mở P2)
- **Nguyên tắc chủ đạo:** Tối giản, tái sử dụng tối đa artifact và mã nguồn hiện có (`ModelBundle`, `ProbabilityCalibrator`, `CreditRiskTracker`, `monitoring/*`, `FREL_20261229_p1_3`, `EREL_20261229_p1_4`), không train lại khi chưa cần, không thay đổi serving (`WEB_PROTO_B_PLATT`, `DI-02`), không truy cập `TEST`, không ghi `05_artifacts/mlflow` khi chưa được phép.

---

## 1. Kiểm kê Artifact thực tế (Evidence-Based Inventory)

### 1.1 Artifact `lgbm_106` (`models/pit1_completion_suite/lgbm_106/`, từ `DEC-EXP-023`)

| Artifact | Kích thước | Chi tiết đã xác minh trực tiếp |
| --- | ---: | --- |
| `model.txt` | `1,914,827 B` | LightGBM Booster (`seed=42`, `best_iter=387`, `n_features=106`), `booster.feature_name()` khớp 100% `feature_list.json`; 8 danh sách `booster.pandas_categorical` kiểu `str`. |
| `feature_list.json` | `3,580 B` | 106 cột khớp 100% tên & thứ tự với `comp_106_5753c8474b17/matrix_manifest.json["columns"]`. |
| `calibrator.json` | `81 B` | `{"method": "platt", "A": 0.9983643667081079, "B": 0.2461603775292723}`, đọc trực tiếp qua `ProbabilityCalibrator.from_dict()` và `ModelBundle`. |
| `predictions_train_stop.parquet` | `5,674,254 B` | `241,856` dòng, cột `['case_id', 'y_true', 'raw_pd', 'calibrated_pd']`. |
| `predictions_validation.parquet` | `5,374,094 B` | `226,794` dòng, cột `['case_id', 'y_true', 'raw_pd', 'calibrated_pd']`. |
| Metadata (`reports/experiments/pit1_completion_suite/results.json`) | — | `val_roc_auc=0.765428`, `val_pr_auc=0.146585`, `val_log_loss=0.159648`, `val_brier=0.039636`, `val_ece10=0.005869`, `psi_stop_to_val=0.007915`. |

### 1.2 Kiểm chứng tương thích `lgbm_106` với `FREL_20261229_p1_3/comp_106` & `ModelBundle`

1. **Vocabulary:** `../credit-risk-data/03_training_datasets/comp_106_5753c8474b17/categorical_vocabulary.json` (8 biến category fit trên `TRAIN_FIT`) khớp **0 sai khác** với `data/processed/gold_pit1_completion/matrix/categorical_vocabulary_pit1.json` và khớp 8/8 `booster.pandas_categorical` theo thứ tự cột trong `feature_list.json` (lưu ý: thứ tự khóa trong file JSON được xếp khác thứ tự cột, nhưng `ModelBundle.predict_raw()` ánh xạ theo tên cột nên vẫn khớp hoàn toàn).
2. **Prediction Parity (zero-fit):** Chạy trực tiếp `booster.predict()` + `ProbabilityCalibrator.predict_proba()` theo đúng cơ chế `ModelBundle` trên `comp_106_5753c8474b17/{x_train_stop,x_validation}.parquet`:
   - `TRAIN_STOP` (`241,856` dòng): `max_abs_raw_diff = 0.000e+00`, `max_abs_cal_diff = 0.000e+00`.
   - `VALIDATION` (`226,794` dòng): `max_abs_raw_diff = 0.000e+00`, `max_abs_cal_diff = 0.000e+00`.
3. **Compatibility Platt `{A, B}`:** `ProbabilityCalibrator.from_dict()` (`src/credit_risk/models/calibration.py`) hỗ trợ trực tiếp định dạng `{"method": "platt", "A": ..., "B": ...}` và clip đầu ra `[1e-6, 1 - 1e-6]`. `save_model_bundle` / `load_model_bundle` (`src/credit_risk/mlops/bundle.py`) kiểm tra cả `feature_order == booster.feature_name()`, đủ 8 vocabulary, `ProbabilityCalibrator.from_dict(calibrator)`, và SHA-256 trước khi load.
4. **Kết luận tái sử dụng:** **Không cần train lại `lgbm_106`.** Có thể đóng gói & import nguyên trạng vào `ModelBundle` + MLflow Registry qua đường `import-existing`.

### 1.3 Hiện trạng MLflow, Extracts & Monitoring hiện có

- **MLflow Store (`05_artifacts/mlflow/mlflow.db`):** Đã có `70` runs across `Default (0)`, `test_smoke_exp (1)`, `credit_risk_gold_models (2)`, `1` registered model `CreditRiskDefaultModel`. Trong pytest tự động cô lập qua `CREDIT_RISK_MLFLOW_DIR` (`conftest.py` + `mlops/config.py`).
- **Extracts P1.4 (`EREL_20261229_p1_4`):** `cba_contract_t0.parquet` (`7,377,269` dòng, xếp theo 8 khối `MOD(case_id, 8)`), `e08_static.parquet` (`1,297,556` dòng) + view `e08_8`, `applprev_t0.parquet` (`5,153,192` dòng). Chưa train lại Sequence/Graph ở P2.
- **Monitoring (`src/credit_risk/monitoring/`):** Đã có sẵn `data_quality.py`, `drift.py`, `drift_metrics.py`, `performance.py`.

---

## 2. Gap Analysis (Tối giản cho P2)

| Thành phần | Hiện trạng (AS-IS) | Khoảng trống cần vá (P2 Gap) | Giải pháp tối giản (Reuse) |
| --- | --- | --- | --- |
| **P2.1 Training / Import & Extract Read** | `lgbm_106` là 5 file rời tại `models/pit1_completion_suite/lgbm_106/`; `verify_extract_integrity_and_ordering` và view `e08_8` đã sẵn từ P1.4. | Chưa có công cụ đóng gói `import-existing` gắn lineage `FREL_20261229_p1_3/comp_106` + đối chiếu parity 0.0 trước khi xuất `ModelBundle`. | Thêm module/CLI nhỏ `package_existing_lgbm` (verify parity `0.0` trước khi xuất `ModelBundle`) và gọi lại trực tiếp `verify_extract_integrity_and_ordering` + `create_profile_feature_view(..., "e08_8")` (join `(case_id, rn)` trên `cba_contract_t0`), không viết lại check extract mới. |
| **P2.2 MLflow + Bundle Registry** | `CreditRiskTracker` có `log_model_bundle` / `load_model_bundle`. Trên MLflow 3.18, `register_model_version(..., artifact_name="model_bundle")` ném `MlflowException: Unable to find a logged_model`, còn `load_model` / `compare_models` dùng `mlflow.sklearn`. | Chưa có đường đăng ký / nạp `ModelBundle` theo Registered Model + alias (`@Candidate`) hoạt toàn không pickle trên MLflow 3.18. | Bổ sung `register_model_bundle` (dùng `client.create_model_version(name, source=<run artifact_uri>/model_bundle, run_id)` + `set_model_alias`) & `load_registered_bundle` (dùng `mlflow.artifacts.download_artifacts("models:/name@alias")` + `load_model_bundle`). Bỏ mở rộng `compare_models` vì quy định `promotion: NONE`. |
| **P2.3 Batch Inference + Prediction Store** | Mới có `lockbox/pipeline.py` (one-shot lockbox) và `predictions_*.parquet` rời rạc. | Chưa có batch scoring chuẩn FTI đọc Virtual Feature View (`views.py`) + `ModelBundle`, xuất Prediction Store thuần (`raw_pd`, `calibrated_pd`, không tự đặt `risk_band`). | Xây batch scorer nhỏ dùng `create_profile_feature_view(..., profile_name="comp_106")` + `ModelBundle.predict_raw/predict_pd`, ghi parquet phân tầng chỉ gồm dự đoán + lineage (`prediction_manifest.json`). |
| **P2.4 Decision Support Adapter & Monitoring** | `api/` phục vụ cứng `WEB_PROTO_B_PLATT`; `monitoring/performance.{backtest,evaluate}` & `drift.monitor` quét store chung (gồm 26 cohort `test_week_*` TEST và khóa champion V2). | **Cấm** gọi `performance.{backtest,release,build_reference,evaluate}` hay `drift.monitor`. Chưa có adapter batch ngoài `api/` và pipeline monitoring thuần trên Prediction Store non-TEST. | Đặt `batch_decision_adapter.py` **ngoài `api/`** (dưới `src/credit_risk/models/`), dùng `booster.predict(..., pred_contrib=True)` (không cài `shap`), đọc hằng số `api/policy_guardrails.py` gắn `SIMULATION_ONLY`; chỉ gọi hàm thuần (`drift_metrics.psi`, `drift_metrics.feature_result`, `mlops.metrics.compute_credit_risk_metrics`, `calibration.compute_ece`) trên split `TRAIN_STOP`/`VALIDATION`. |

---

## 3. Kế hoạch triển khai P2 theo từng bước (Chưa thực thi)

### P2.1 — Import Existing `lgbm_106` & Research Extract Compatibility Check
- **Module đề xuất:**
  - `src/credit_risk/models/fti_training.py` (hoặc mở rộng `src/credit_risk/mlops/bundle.py` + `scripts/p2_1_import_and_check.py`).
- **Trách nhiệm:**
  1. Đọc `FREL_20261229_p1_3` + cache `comp_106_5753c8474b17` (kiểm `verify_cohort_manifest` + `verify_cached_matrix`).
  2. Nạp `models/pit1_completion_suite/lgbm_106/{model.txt, calibrator.json, feature_list.json}`, tạo `ModelBundle` (`save_model_bundle`) kèm `preprocessing={"cache_key": ..., "cohort_release_id": "FREL_20261229_p1_3", "profile_name": "comp_106"}` và `metadata={"dec_id": "DEC-EXP-023", "source_model": "lgbm_106", "training_mode": "import_existing", "promotion": "NONE"}`.
  3. Chạy kiểm tra parity trực tiếp với `predictions_train_stop.parquet` & `predictions_validation.parquet`.
  4. Chạy **Research Extract Compatibility Check** trên `EREL_20261229_p1_4` bằng cách **gọi lại** `verify_extract_integrity_and_ordering` + `create_profile_feature_view(..., profile_name="e08_8")` + join `cba_contract_t0` theo `(case_id, rn)` + kiểm schema `applprev_t0` khớp `transforms` (zero retrain, không viết lại code check extract).
- **Acceptance Criteria:**
  - `ModelBundle` load lại không dùng pickle/cloudpickle; SHA-256 kiểm 6/6 file.
  - `max_abs_raw_diff <= 1e-12` và `max_abs_cal_diff <= 1e-12` trên `TRAIN_STOP` (`241,856`) và `VALIDATION` (`226,794`).
  - Extract compatibility check PASS (`1,297,556 × 8` cho `e08_8`, `LEAST(total_nodes, 20)` cho `cba_contract_t0`, `5,153,192` event cho `applprev_t0`).

### P2.2 — MLflow Tracking + Pickle-Free ModelBundle Registry
- **Module đề xuất:**
  - Cập nhật `src/credit_risk/mlops/tracker.py` (thêm `register_model_bundle` & `load_registered_bundle`; giữ `register_model_version` / `load_model` cũ cho backward compatibility; **bỏ** `compare_models` vì `promotion: NONE`).
  - `scripts/p2_2_register_bundle.py`.
- **Trách nhiệm:**
  1. Log run `import_lgbm_106_comp106` (tag rõ `cohort_release_id`, `cache_key`, `bundle_manifest_sha256`, `pit_policy_hash`, `promotion=NONE`, `serving_bound=false`).
  2. Log `ModelBundle` qua `log_model_bundle` (không `.pkl`), rồi đăng ký trực tiếp trên MLflow 3.18 bằng `client.create_model_version(name=..., source=f"{artifact_uri}/model_bundle", run_id=run_id)` + `set_model_alias(..., "Candidate", ...)` (tránh `mlflow.register_model` tìm `logged_model`), **không ghi đè** `CreditRiskDefaultModel` / `Champion` cũ. Nạp lại qua `mlflow.artifacts.download_artifacts(f"models:/{name}@{alias}")` -> `load_model_bundle()`.
  3. Kiểm thử bằng **isolated MLflow store** (`CREDIT_RISK_MLFLOW_DIR`) trong pytest; chỉ ghi vào store thật `05_artifacts/mlflow` nếu Human cấp quyền riêng ở P2.2.
- **Acceptance Criteria:**
  - `load_registered_bundle(...)` tải lại từ `models:/...@Candidate` trên MLflow 3.18 và dự đoán khớp `<= 1e-12` so với bundle gốc; không tạo bất kỳ file `.pkl`/`.joblib` nào.
  - Store chính `05_artifacts/mlflow` chỉ được ghi khi có quyết định rõ từ Human; toàn bộ pytest luôn bị `_refuse_project_store_under_pytest` chặn.

### P2.3 — Batch Inference Pipeline & Prediction Store
- **Module đề xuất:**
  - `src/credit_risk/models/batch_inference.py` + `scripts/p2_3_batch_score.py`.
- **Trách nhiệm:**
  1. Nạp feature đầu vào qua `create_profile_feature_view(..., profile_name="comp_106", allowed_splits=...)`, **chỉ trên các split được ủy quyền** (`TRAIN_STOP`, `VALIDATION`; assert `test_rows == 0`).
  2. Nạp `ModelBundle` qua `load_model_bundle` / `load_registered_bundle` (xác minh SHA-256 trước khi chấm điểm).
  3. Chấm điểm `raw_pd` và `calibrated_pd`, xuất ra `04_predictions/PRED_<release_id>/`:
     - `predictions_<split>.parquet` (`case_id`, `raw_pd`, `calibrated_pd`, `bundle_manifest_sha256`, `cohort_release_id`, `split_name`, `scored_at_utc` — **không** tạo cột `risk_band` hay tự đặt ngưỡng cắt chưa có DEC).
     - `prediction_manifest.json` (khóa SHA-256 parquet, `bundle_manifest_sha256`, `cohort_release_id`, `split_map_sha256`, `test_rows=0`).
- **Acceptance Criteria:**
  - `0` vi phạm `G12` (`features/` vẫn không import `models/`); `test_rows == 0`; không có cột `risk_band`.
  - Parity `max_abs_diff <= 1e-12` giữa batch inference từ Virtual Feature View (`comp_106`) và dự đoán tham chiếu `predictions_validation.parquet`.
  - Peak USS `< 2.5 GB` trên toàn bộ `VALIDATION` (`226,794` dòng).

### P2.4 — Decision Support Adapter & Minimal Monitoring (Pure Functions, Non-TEST)
- **Module đề xuất:**
  - `src/credit_risk/models/batch_decision_adapter.py` (**đặt ngoài `src/credit_risk/api/`** để không đụng serving package), `scripts/p2_4_monitor_and_export.py`.
- **Trách nhiệm:**
  1. **Decision Support Adapter (Batch/Offline, `SIMULATION_ONLY`):** Đọc Prediction Store P2.3 (đã assert chỉ gồm `TRAIN_STOP`/`VALIDATION`), nếu phân tầng thử nghiệm thì chỉ tái sử dụng hằng số từ `api/policy_guardrails.py` với nhãn `SIMULATION_ONLY` (không đặt ngưỡng 3%/15% hay policy config mới, **không tự phê duyệt khoản vay**), và xuất top reason codes bằng `booster.predict(..., pred_contrib=True)` (tương tự `api/service.py:904`, không cài thêm `shap`).
  2. **Monitoring tối thiểu (chỉ dùng hàm thuần, CẤM gọi store/backtest cũ):**
     - **Tuyệt đối KHÔNG gọi** `monitoring/performance.{backtest, release, build_reference, evaluate}` và `monitoring/drift.monitor` (vì store thực tế chứa 26 cohort `test_week_*` đã release của TEST và khóa `model_version` V2).
     - Lọc chặt `split ∈ {"TRAIN_STOP", "VALIDATION"}`, kiểm `test_rows == 0`, và chỉ gọi trực tiếp các hàm thuần:
       * Schema/missing/non-finite trên `comp_106` batch input (kiểm chuẩn trên feature matrix, không ghi đè store monitoring dùng chung).
       * `drift_metrics.psi`, `drift_metrics.feature_result` (đo feature CSI & score PSI giữa `TRAIN_STOP` và `VALIDATION`).
       * `mlops.metrics.compute_credit_risk_metrics` + `models.calibration.compute_ece` (tính ROC-AUC, Gini, Brier, KS, ECE trên `TRAIN_STOP` & `VALIDATION`, ghi nhận rõ giới hạn `label_lag` của dữ liệu tĩnh).
     - Xuất báo cáo riêng vào `04_predictions/PRED_<release_id>/reports/` và `reports/benchmarks/phase2/`.
- **Acceptance Criteria:**
  - Không thay đổi file nào trong `src/credit_risk/api/` (`WEB_PROTO_B_PLATT`, `DI-02` giữ nguyên).
  - Unit test xác nhận `test_rows == 0` và không gọi `performance.{backtest,release,build_reference,evaluate}` hoặc `drift.monitor` (assert `QUARANTINED_INTERNAL_TEST` bị từ chối).
  - Báo cáo monitoring dùng `pred_contrib=True` và `compute_ece`, ghi rõ giới hạn dữ liệu tĩnh/`label_lag` và `R-P0-02`/`UNRESOLVED18`.

---

## 4. Phụ thuộc, Thứ tự triển khai & Lệnh kiểm thử chuẩn

```
P1 Closure (Human Accepted)
   └──► P2.1 (Import lgbm_106 + EREL Check)
           ├──► P2.2 (MLflow Bundle Registry, isolated in tests)
           │       └──► P2.3 (Batch Inference + Prediction Store)
           │               └──► P2.4 (Batch Decision Adapter + Monitoring)
```

| Giai đoạn | Phụ thuộc | Lệnh test / verify dự kiến |
| --- | --- | --- |
| **P2.1** | P1 Accepted | `pytest tests/unit/models/test_p2_1_import_existing.py -q`, `fast_check.py`, `fast_verify.py --scope training` |
| **P2.2** | P2.1 PASS | `pytest tests/unit/mlops/ -q` (với `CREDIT_RISK_MLFLOW_DIR`), kiểm `05_artifacts/mlflow` bất biến trong test |
| **P2.3** | P2.1 + P2.2 PASS | `pytest tests/unit/models/test_p2_3_batch_inference.py -q`, `fast_check.py` |
| **P2.4** | P2.3 PASS | `pytest tests/unit/models/test_p2_4_adapter_and_monitoring.py -q`, `fast_check.py`, `fast_verify.py --scope training` |

---

## 5. Rủi ro & Giới hạn đã nhận diện

1. **Rủi ro MLflow Registry không-pickle:** Nếu dùng `mlflow.sklearn.load_model` thay `load_registered_bundle`, hệ thống vẫn phụ thuộc `cloudpickle` — bắt buộc dùng luồng `ModelBundle` thuần JSON + `model.txt` trong P2.2–P2.3.
2. **Thứ tự dòng `cba_contract_t0.parquet`:** Bắt buộc join/index theo `(case_id, rn)` khi Research loader đọc `EREL_20261229_p1_4`, không giả định global sort.
3. **Phạm vi phục vụ (Serving Boundary):** `lgbm_106` là mô hình `POST-LOCKBOX EXPLORATORY` (`DEC-EXP-023`, `promotion: NONE`). Việc đưa bất kỳ mô hình nào thay `WEB_PROTO_B_PLATT` trên giao diện Web thuộc quyết định riêng của `TASK 05` + Human Approval, không tự động thực hiện trong P2.
4. **Giới hạn Monitoring:** Home Credit 2024 là dữ liệu tĩnh lịch sử nên `monitoring/performance.py` chỉ chạy backtest trên `TRAIN_STOP` / `VALIDATION` có nhãn; không có luồng nhãn hậu kiểm trực tuyến (`label_lag` cố định theo snapshot khóa).
