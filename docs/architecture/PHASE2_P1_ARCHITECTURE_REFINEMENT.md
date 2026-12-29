# PHASE 2 — P1 Architecture Refinement: Thiết kế Kiến trúc TO-BE Thuần Batch FTI (Từ Raw Data & Yêu cầu Nghiệp vụ)

**Trạng thái:** Design Specification — `APPROVED_FOR_P1_1` (`DEC-ARCH-002`: Phê duyệt `D-P1-01..04`; đang triển khai **P1.1**, chưa triển khai P1.2–P1.4, giữ Silver Read-Only).  
**Ngày lập:** 2026-12-29  
**Cơ sở đầu vào:** `PROJECT_STATE.md`, `DECISIONS.md` (`DEC-ARCH-001`), `docs/architecture/PHASE1_ML_SYSTEM_ARCHITECTURE.md`, và kết quả thực nghiệm [B1–B3 & P0](../../reports/benchmarks/phase2/README.md) (`results.json`, `bundle_parity.json`).

---

## 1. Xuất phát điểm Thiết kế (First-Principles: Nghiệp vụ, Dữ liệu & 16 GB RAM)

Thay vì xuất phát từ khung **Medallion / Lakehouse (Bronze–Silver–Gold)** vốn phục vụ kho dữ liệu đa dụng (*Data Warehouse / BI WAP*), kiến trúc mục tiêu (TO-BE) được thiết kế trực tiếp từ 3 điều kiện biên của bài toán:

1. **Yêu cầu nghiệp vụ Credit Risk Decision Support:**
   - Hệ thống hỗ trợ thẩm định khoản vay theo quy trình **4-eyes Maker–Checker**, không tự động phê duyệt.
   - Đòi hỏi tách bạch hai tốc độ tiêu thụ: **(a) Batch Scoring & Explanation** chuẩn hóa toàn cohort để xếp hàng đợi, đối chứng đa mô hình, giám sát ổn định; **(b) Interactive Decision Support** (tra cứu lịch sử tín dụng CSR, guardrails chính sách, và What-If DSR / TreeSHAP tức thời cho chuyên viên).
   - Bảo đảm tính đúng đắn **Point-in-Time (PIT)** theo từng loại nguồn dữ liệu, phân biệt 4 trạng thái thiếu dữ liệu **MNAR** (`NO_RECORD`, `ALL_NULL`, `ALL_ZERO`, `MIXED_FINITE`), và kiểm soát rò rỉ nhãn/tương lai (`TEST` niêm phong vĩnh viễn theo `DEC-FINAL-TEST-001`).

2. **Đặc điểm dữ liệu Home Credit 2024 (xuất phát từ Raw Data):**
   - Tập dữ liệu quan hệ lịch sử tĩnh gồm **17 bảng, 243.465.196 bản ghi** (1.257,89 MB Parquet gốc + 1.001,47 MB file nén `depth2/*.zip` dự phòng), với hạt quan sát duy nhất là **`case_id`** (không có `client_id` liên kết nhiều khoản vay qua thời gian).
   - Phân bố tải rất lệch: riêng `credit_bureau_a_2` chiếm **188.298.452 dòng (77,3% tổng số dòng)**; 5 bảng (`applprev_2`, `person_2`, `other_1`, `tax_registry_a_1`, `tax_registry_b_1`) hiện **không có bất kỳ consumer nào**; `tax_registry_c_1` bị vô hiệu thời gian từ 2019-10 (`R-P0-01`).
   - Dữ liệu gốc tại bản ghi TRAIN đã có `total_quarantined_rows = 0` trên toàn bộ 17 bảng, nhưng chứa giá trị `NaN`/`±Inf` cần chuẩn hóa thành SQL `NULL` (`SAFE_NULL`) và thiếu `availability timestamp` (`R-P0-02`, `I1–I7`).

3. **Giới hạn phần cứng Windows 16 GB RAM & đường dẫn Non-ASCII (`ĐA2`):**
   - Không dựng Spark, Kafka, Airflow nặng trong cùng container chạy model, hoặc Feast/Hopsworks.
   - Giới hạn DuckDB out-of-core (`memory_limit <= 1500MB`, `threads=2`, spill ra SSD) kết hợp tách pha subprocess cho PyTorch/LightGBM (`<= 3.5 GB` USS mỗi pha), giới hạn FastAPI (`<= 2.5 GB` RSS), và tuyệt đối cấm `.pkl`/`cloudpickle` + nạp `model_file=` (vì LightGBM C++ I/O lỗi trên đường dẫn có ký tự `Đ`).

---

## 2. Phản biện Kiến trúc Đã Chọn (Dựa trên Bằng chứng Thực nghiệm B1–B3 & P0)

Kế thừa khung tổng thể **Batch FTI**, **Research/Application Split**, **Versioned Feature Tables** và **Selective Materialization (Phương án C)**, nhưng kiểm toán số liệu thực tế từ `results.json` buộc phải **điều chỉnh 4 giả định** trong bản thiết kế Phase 1:

| Giả định trước đây (Phase 1) | Bằng chứng thực nghiệm (B1–B3 & Mã nguồn) | Kết luận phản biện & Điều chỉnh cho P1 TO-BE |
| :--- | :--- | :--- |
| **1. "Dùng DuckDB Virtual Feature View thay luôn ma trận pre-joined cho Training"** | **B2 (`comp106` 106 cột, 1.297.556 dòng):** Đọc qua DuckDB View tốn **`12,9–15,2s`**, peak **`1,88 GB` USS**, spill **`57–105 MB`**; đọc ma trận pre-joined chỉ tốn **`2,3–3,9s`** (**nhanh gấp 4–7×**), **`1,15–1,19 GB` USS**, spill `0`. | **Bác bỏ việc chỉ dùng View cho vòng lặp Training:** Giữ **Virtual Feature View** làm *hợp đồng lắp ghép phi-split* từ các bảng đặc trưng, nhưng **cho phép materialize Cached Training Matrix** (`03_training_datasets/`) theo từng `Feature Profile` khi chạy huấn luyện đa seed/đa mô hình (`TabM`, `LGBM`, `LR`). |
| **2. "Chỉ giữ 1 kiểu materialize cho mọi representation extract"** | **B3:** `cba_contract_t0` (7,38M dòng, `103,7 MB`) trích từ Bronze mất **`107,1s`** vs đọc lại **`0,44–0,53s`** (**~200×**); nhưng `applprev_t0` (5,15M dòng, `51,8 MB`) trích từ Bronze chỉ mất **`4,4s`** vs ghi `2,9s` + đọc `0,21s`. | **Siết chuẩn Selective Materialization:** `cba_contract_t0` **bắt buộc materialize**; `applprev_t0` là **tùy chọn** (chỉ materialize khi huấn luyện PyTorch lặp nhiều epoch/5-fold, có thể trích trực tiếp khi chạy batch scoring đơn lẻ). |
| **3. "Bỏ tầng trung gian 243M dòng đồng nghĩa bỏ toàn bộ kiểm định kiểu Silver"** | **B1** mới kiểm **4/17 bảng** (`applprev_1`, `credit_bureau_a_1`, `a_2`, `b_2`) và tương đương chỉ đúng **vì `quarantined = 0`** trên 4 bảng này (`benchmark_phase2.py:293` dừng ngay nếu `quarantined != 0`). Đồng thời `d01_applprev` lệch `float64` tới `4,38e-16` (0 sai khác ở `float32`). | **Không được bỏ chức năng Kiểm định Dữ liệu Nguồn:** Phải thay lớp lưu trữ copy 243M dòng bằng **Source DQ & Contract Gate** (kiểm schema, key, non-finite, split allowlist) trước khi chạy Feature Pipeline; mở rộng B1 kiểm parity cho các bảng thực dùng còn lại trước khi rút nguồn dự phòng cũ; khóa chuẩn parity bằng **`float32` (`0` sai khác)** hoặc `float64 <= 1e-14`. |
| **4. "Nhóm `p2_depth2` và `E08` đã ăn khớp với `Comp106`"** | `comp106_depth2_graph_ablation/report.md` (`DEC-EXP-024`) xác nhận mới ghép lại đầu ra `P2`/`E08` lịch sử vốn dựng cạnh `w4_rev1`. | Tầng Feature Pipeline P1 phải cấp cho cả **Tabular (`d01..d09`, `p2_depth2`)** lẫn **Extract (`cba_contract_t0`, `applprev_t0`)** cùng một đầu vào **Canonical Source Views + `split_map` phi-TEST**. |

---

## 3. Kiến trúc TO-BE: Luồng Dữ liệu End-to-End, Thư mục Đích & Phân công Thành phần

### 3.1 Sơ đồ luồng dữ liệu End-to-End (Pure Batch FTI — Không Medallion)

```mermaid
flowchart TB
    subgraph S0 ["1. Immutable Raw Sources & Governance Contracts"]
        RAW["raw_train/ (32 Parquet Gốc, 1.23 GB, 243.47M dòng)"]
        CTRL["governance/ (DATA_LOCK.json, split_map.parquet, source_contracts, feature_profiles/)"]
        RAW & CTRL --> GATE["Source DQ Gate & Canonical Source Views\n(SAFE_NULL, TRY_CAST, Chặn TEST tại nguồn)"]
    end

    subgraph S1 ["2. F — Feature Pipeline (Split-Independent, PIT-Enforced)"]
        GATE --> PITM["Source-Level PIT Policy Matrix\n(4 cơ chế: STRICT_DATE, MONTH_INT, SLOT_REPAY, STATIC_FLAG)"]
        PITM --> FTAB["Materialized Cohort Feature Tables\n(d01..d09, p2_depth2, e08_static — 1.30M cases, < 0.3 GB)"]
        PITM --> FEXT["Selective Representation Extracts\n(Bắt buộc: cba_contract_t0 104 MB | Tùy chọn: applprev_t0 52 MB)"]
    end

    subgraph S2 ["3. T — Training Pipeline (Research & Candidate Production)"]
        FTAB --> FVIEW["DuckDB Feature Profile Views\n(Join split_map + Profile 126/124/106/38/P2)"]
        FVIEW --> CACHE["Cached Split Matrices (Khi lặp nhiều lần)\n(X_train_fit / X_train_stop / X_val — 2.3s read)"]
        CACHE & FEXT --> MDT["Fit MDTs chỉ trên TRAIN_FIT\n(Vocab, TabM PLE/Median, Scaler, OOF GRU/GNN)"]
        MDT --> TRAIN["Model Fits & Stacking trên TRAIN_STOP\n(LR, LGBM, CatBoost, TabM, E06/E08, E10 Skew Gate)"]
        TRAIN --> REG["MLflow Tracking (Test-Isolated)\n+ No-Pickle SHA-256 ModelBundle"]
    end

    subgraph S3 ["4. I — Batch Inference & D — Decision Support + M — Monitoring"]
        FTAB & FEXT --> INF["Batch Inference Runner (Subprocess Cô lập RAM <= 3.5 GB)\nTái chạy đúng MDT + bundle_manifest.json"]
        REG --> INF
        INF --> PSTORE["Prediction & Explanation Store\n(PD, Top-k SHAP, Policy Signals)"]

        PSTORE --> API["D: FastAPI Read-Mostly (RSS <= 2.5 GB)\nQueue, Comparator, Credit History CSR, 4-Eyes SQLite"]
        REG -. "Chỉ Promotion qua DEC + 6 Eligibility" .-> API
        FTAB -. "Projection Cột Serving (Tabular What-If ODT)" .-> API

        FTAB & PSTORE --> MON["M: Post-Hoc Batch Monitors (DQ, Drift PSI/CSI, Historical Release Perf)"]
        CTRL -. "Explicit Outcome Release (No Test / No Assumed Lag)" .-> MON
    end
```

### 3.2 Sơ đồ Phân nhánh Research vs Application & Tiêu chuẩn Chuyển giao

```mermaid
flowchart LR
    FP["Shared Feature Tables & Profiles\n(Comp106 / PIT1 / P2 / Extracts)"] --> TRACK["Shared MLflow Tracking\n(Isolated Test Guard)"]

    subgraph RES ["Research Track (Ưu tiên Hiệu năng & Kiểm định Giả thuyết)"]
        direction TB
        R1["Tabular: LR, LightGBM, CatBoost, TabM-mini+PLE"]
        R2["Sequence: E06 (5-fold GRU), E07 (CoLES SSL)"]
        R3["Graph: E08 (HeteroEgoGNN) + P2/E09 (Depth-2)"]
        R1 & R2 & R3 --> R4["E10 Skew Audit (PSI <= 1.0) + GatedLR Stacker (TRAIN_STOP)"]
        R4 --> R5["Batch Prediction Store (Offline Benchmark & Research Lab)"]
    end

    FP --> RES
    R5 -- "Vượt 6 Tiêu chí Eligibility:\n1. PIT & Governance (No CONFIRMED Leak)\n2. Zero-Pickle Bundle Parity <= 1e-6\n3. Explainability (TreeSHAP / Linear)\n4. What-If ODT Consistency\n5. API RAM <= 2.5 GB (Không PyTorch)\n6. Calibration & Monotonicity" --> GATE{"Promotion Gate\n(Human DEC Approval)"}

    subgraph APP ["Application Track (Ưu tiên Giải trình, SLA & An toàn Vận hành)"]
        direction TB
        A1["Serving Model Bundle\n(Hiện giữ WEB_PROTO_B_PLATT, promotion: NONE)"]
        A2["Precomputed Score Store + TreeSHAP + CSR History"]
        A3["Online Tabular What-If DSR Simulator + Policy Guardrails"]
        A4["React Decision UI + 4-Eyes Audit SQLite"]
        A1 --> A2 & A3 --> A4
    end

    GATE --> A1
```

### 3.3 Cấu trúc Thư mục Dữ liệu Vật lý Đích (Độc lập với Medallion)

```text
credit-risk-data/
├── 01_sources/                        # Nguồn gốc bất biến & hợp đồng kiểm soát
│   ├── raw_train/                     # 32 Parquet shards gốc Home Credit 2024 (1,23 GB, SHA-256 locked)
│   │   └── [archive_depth2_zips/]     # Raw CSV zips (1,00 GB) - có thể tách lưu trữ ngoài sau kiểm kê
│   ├── split_map/                     # pinned_case_split_map.parquet (tách FIT/STOP/VAL, khóa TEST)
│   └── contracts/                     # DATA_LOCK.json, source_contracts.json, feature_profiles/*.json
│
├── 02_features/                       # Versioned Feature Tables (Chỉ MIT + PIT, ĐỘC LẬP SPLIT)
│   ├── cohort_tabular/                # d01..d09, p2_depth2 (28 cols), e08_static (8 cols) [case_id, date_decision, WEEK_NUM]
│   └── representation_extracts/       # cba_contract_t0.parquet (103,7 MB); applprev_t0.parquet (51,8 MB - khi train DL)
│
├── 03_training_datasets/              # Cached Split Matrices (X_fit/stop/val + y_*) sinh từ Virtual View cho Research lặp nhanh
│   └── <profile_id>_<release_hash>/   # Vd: comp106_r20261223/ (kèm matrix_manifest.json SHA-256)
│
├── 04_artifacts/                      # Toàn bộ đầu ra Training, Inference, Serving & Monitoring
│   ├── mlflow/                        # mlflow.db + artifacts/ (Chặn ghi từ pytest)
│   ├── model_bundles/<bundle_id>/     # model.txt/.pt + feature_order.json + vocab.json + preprocessing.json + calibrator.json + bundle_manifest.json
│   ├── prediction_store/              # PD, Top-k SHAP, Policy Signals theo cohort/model_bundle_id
│   ├── serving_indexes/               # validation_credit_history.parquet CSR + serving feature projection
│   ├── monitoring/                    # dq/, drift/, performance/ gắn nhãn model_bundle_id
│   └── audit/                         # analyst_decisions.db (4-eyes SQLite bất biến)
│
└── 05_legacy_readonly/                # (Giai đoạn chuyển tiếp P1) SREL_20261110_train_v2, w4_rev1, pit1 cũ — KHÔNG XÓA trong P1
```

### 3.4 Trách nhiệm từng Thành phần & Quyết định Materialize vs Virtual View

| Thành phần / Dataset | Vai trò & Trách nhiệm | Chiến lược Dữ liệu | Dung lượng ước tính | Điều kiện chạy & Giới hạn RAM |
| :--- | :--- | :--- | :---: | :--- |
| **Canonical Source Views** (`v_src_<tbl>`) | Áp schema contract (`TRY_CAST`), `SAFE_NULL` (`NaN/±Inf -> NULL`), lọc `split_map` chặn `TEST`. Không tạo bản copy bảng nguồn 243M dòng. | **Virtual View Only** (DuckDB SQL trên `01_sources/raw_train/`) | `0 MB` thêm | DuckDB `<= 1.5 GB`, `2 threads` |
| **Source DQ Gate** | Kiểm tra row count, NULL khóa bắt buộc, orphan, non-finite trên 17 bảng (đảm bảo điều kiện `quarantined == 0` còn đúng). | **Metadata JSON report only** (không ghi bản sao Parquet) | `< 1 MB` | Quét theo từng bảng một (`< 1.8 GB` USS) |
| **Cohort Tabular Feature Tables** | Tính MIT + áp 4 lớp PIT cho `d01..d09`, `p2_depth2` (8-way `MOD(case_id,8)` trên 188,3M dòng), `e08_static`. Khóa theo `case_id` phi-TEST, **không cắt thư mục theo split**. | **Materialize** (`02_features/cohort_tabular/`) | `~250–350 MB` | Build theo version feature (`~135s` tổng cho `p2` + `d01..d09`), USS `<= 1.8 GB` |
| **`cba_contract_t0` Extract** | Ego-graph nodes D1+D2 sạch PIT (`< T0` / `< m0`), chưa z-score/scale. | **Materialize Bắt buộc** (`02_features/representation_extracts/`) | `103,7 MB` | Tiết kiệm `107,1s -> 0,5s` (~200×) mỗi lần train/score GNN (B3) |
| **`applprev_t0` Extract** | Ragged event table `applprev_1` sạch PIT (`creationdate < T0` + debt mask), chưa z-score. | **Virtual mặc định / Materialize Tùy chọn** khi train `E06/E07` đa epoch | `51,8 MB` | Trích trực tiếp tốn `4,4s`; đọc file mất `0,2s` (B3) |
| **Feature Profile Views (`Comp106`, `124`, `38`)** | Nối `Cohort Tabular` + `split_map` + ép đúng dtype `FLOAT`/`Categorical` theo `feature_profiles/*.json`. | **Virtual View** (làm *Single Source of Truth* lắp ghép) | `0 MB` thêm | Spill `57–105 MB`, đọc `12,9–15,2s`, USS `1,88 GB` (B2) |
| **Cached Training Matrices** | Bản snapshot phẳng `X_<split>.parquet` + `y_<split>.parquet` sinh từ Feature Profile View cho các vòng lặp experiment nhiều seed/model. | **Materialize có điều kiện** (`03_training_datasets/`) | `~220–400 MB` / profile | Tăng tốc đọc **4–7×** (`2,3s` vs `15,2s`), giảm RAM đọc từ `1,88 GB -> 1,15 GB` (B2) |
| **MDTs, Training & Model Bundles** | Fit `vocab`, `TabM` PLE, z-score, OOF, Platt/Stack trên `TRAIN_FIT`/`TRAIN_STOP`; log MLflow & xuất `ModelBundle` no-pickle SHA-256. | **Materialize Bundle** (`04_artifacts/model_bundles/` & `mlflow/`) | `< 50 MB` / model | Tách subprocess PyTorch `<= 3.3 GB` USS |
| **Batch Inference & Prediction Store** | Chấm điểm hàng loạt bằng subprocess (`ModelBundle` + `Feature Tables`/`Extracts`), tính sẵn TreeSHAP & Policy Signals. | **Materialize** (`04_artifacts/prediction_store/`) | `~50–150 MB` / bundle | Tách pha RAM giống `lockbox/pipeline.py` nhưng chỉ đường non-TEST |
| **Application Serving (FastAPI)** | Đọc Prediction Store + CSR Credit History; chấm online **chỉ** cho What-If Tabular tương thích (`serving_indexes` projection gọn cột). | **Projection gọn trong RAM** (`tbl_dual` + cột Serving) | `<= 2.5 GB` RSS runtime | Không nạp PyTorch/MLflow Registry trực tuyến |

---

## 4. Đối chiếu AS-IS với TO-BE (`Keep / Reuse / Refactor / Retire`)

| Thành phần AS-IS | Phân loại | Định hướng xử lý chi tiết trong lộ trình P1 / P2 |
| :--- | :---: | :--- |
| `01_bronze` (`32` TRAIN shards), `DATA_LOCK.json`, `silver/split_map.py` | **KEEP** | Giữ nguyên làm **Immutable Raw Sources** & Split Authority (chặn `TEST` ở `G15`, khóa cutoff ở `G6`). |
| `mlops/bundle.py`, `mlops/config.py` (test guard), `conftest.py` | **KEEP** | Thành quả P0 đã nghiệm thu (`0` BLOCKER/MAJOR), làm chuẩn đóng gói cho mọi mô hình Tabular (và mở rộng cho PyTorch `state_dict` ở P2). |
| `api/` (`WEB_PROTO_B_PLATT`, `DI-02`, `policy_guardrails`, `credit_history`), `frontend/` | **KEEP** *(trong P1)* | Giữ nguyên trạng phục vụ trong suốt P1; chỉ chuyển model phục vụ hoặc xử lý `PIT-API-01` khi có `DEC` riêng ở P2. |
| `scripts/fast_check.py` (`G5a`, `G6`, `G12`, `G14`, `G15`, `G16`), `fast_verify.py` | **KEEP & EXTEND** | Giữ toàn bộ Trust Pyramid; chỉ cập nhật inventory `G5A_REVIEWED_INVENTORY` / `G16` khi đưa Source Views & `feature_profiles` vào `gold/` hoặc module Feature mới. |
| `gold/{feature_wave1..4.py, aggregator.py, pit_filter.py, pit1_completion.py}` | **REUSE** | Tái sử dụng công thức SQL MIT (4-state MNAR) và logic `pit1_completion`; nâng cấp đầu vào từ `read_silver_for_gold()` sang hỗ trợ `Canonical Source Views` qua adapter thống nhất. |
| `models/bureau_depth2_p2_e09.py`, `models/tabm.py`, `models/catboost_e01.py`, `models/ensemble.py`, `models/e10_skew_fix_and_routing.py`, `lockbox/pipeline.py` (OOD patches) | **REUSE & REFACTOR** | Tái sử dụng thuật toán 8-way DuckDB (`P2/E09`) và tách `lockbox_case_transform` + `cap_sequences` thành tiện ích Inference dùng chung. |
| `gold/feature_contract.py` & `models/matrix_pit1.py` | **REFACTOR** | Mở rộng từ hardcode `126` cột `pit1` sang **Declarative `feature_profiles` Registry** (`126/124/106/38/P2/E08`) + **4-Tier PIT Policy Matrix**, bỏ ép buộc materialization chia thư mục theo split. |
| `models/sequence_e06_e07.py` (`query_pit_events`) & `models/hetero_gnn_e08.py` (`extract_cba`) | **REFACTOR** | Tách phần truy vấn trích xuất PIT thô (F) ra khỏi code fit z-score/scaler & huấn luyện PyTorch (T) để dùng lại chung cho Batch Inference. |
| `mlops/tracker.py` (`log_model` cloudpickle), `monitoring/{dq, drift, performance}` | **REFACTOR** *(P1 cuối / P2)* | Gắn deprecated warning cho `log_model` cũ; tham số hóa `monitoring/` theo `model_bundle_id` thay vì gắn cứng `Champion A` 108 biến. |
| `04_feature_store/offline/catalog.yaml`, `03_gold/{analytical_marts, feature_tables}` cũ | **RETIRE** | Đánh dấu `DEPRECATED` và ngừng tham chiếu ngay (không gán nhãn "Feature Store" cho Parquet rời). |
| `02_silver` (`SREL_20261109_train_v1`, `SREL_20261110_train_v2`), `replay/pipeline.py` (108 biến), `airflow/` | **RETIRE (Có điều kiện / Đóng băng)** | **Giữ `SREL_train_v2` ở chế độ Read-Only fallback suốt P1** cho đến khi parity đủ tất cả bảng thực dùng đạt PASS và có `DEC` cho phép archive/xóa; đóng băng `replay/pipeline.py` và Airflow như optional legacy wrapper. |

---

## 5. Kế hoạch Triển khai Phase 2 — P1 Theo Từng Bước & Acceptance Criteria

P1 được chia thành **4 bước tuần tự nhỏ**, chỉ đụng tầng **Feature & Dataset Contract**, không chạm API serving hay `TEST`:

### Bước P1.1 — Mở rộng Parity & Xây dựng `Canonical Source Views + Source DQ Gate`
- **Công việc:** Tổng quát hóa `canonical_view_sql` (`SAFE_NULL` + `TRY_CAST` + `split_map` allowlist) thành module đọc nguồn chuẩn (`src/credit_risk/features/sources.py` hoặc `src/credit_risk/gold/sources.py` để giữ vùng quét `G5a`), kèm `Source DQ Gate` (kiểm schema, key, orphan, `quarantined == 0`). Chạy kiểm chứng parity kiểu B1 giữa **Raw Parquet View** và **`SREL_20261110_train_v2`** cho toàn bộ các bảng thực dùng còn lại (`base`, `static_0`, `static_cb_0`, `person_1`, `credit_bureau_b_1`, `debitcard_1`, `deposit_1`; bỏ qua 5 bảng 0-consumer; giữ `tax_registry_c_1` phạm vi kiểm toán lịch sử).
- **Acceptance Criteria:**
  - *DQ & Parity:* Schema khớp 100%, `null_counts_differ == {}`, `hash_sum` đồng nhất 100%, `quarantined == 0` trên mọi bảng thực dùng.
  - *Leakage:* `split_map` loại 100% `QUARANTINED_INTERNAL_TEST` tại View (`test_rows == 0`, qua kiểm tra `G15`).
  - *RSS:* Peak process USS `<= 2.0 GB` khi kiểm từng bảng, `memory_limit = '1500MB'`.

### Bước P1.2 — Chuẩn hóa `4-Tier Source-Level PIT Policy` & `Feature Profile Registry`
- **Công việc:** Thay thế danh sách 126 cột cứng trong `feature_contract.py` bằng **Feature Profile Registry** (`contracts/feature_profiles/*.json`: `comp_106`, `pit1_comp_124`, `pit1_126`, `clean_38`, `p2_28`, `e08_8`), định danh mỗi đặc trưng bằng `(source, time_control, value_nature, pit_status, caution, derived_from)`. Khai báo **Source-Level PIT Policy Matrix** gồm đúng 4 cơ chế hợp lệ (`STRICT_EVENT_LT_T0`, `MONTH_INT_LT_M0`, `SLOT_REPAY_AND_CHILD_LT_T0`, `STATIC_NO_TIME_ANCHOR`), cập nhật và review `G5A_REVIEWED_INVENTORY` trong `fast_check.py` & `test_repo_policies.py`.
- **Acceptance Criteria:**
  - *PIT & Lineage:* 100% cột trong mọi profile đều có nguồn gốc hợp lệ (`validate_lineage` PASS), không có biến `CONFIRMED_LEAK` (`R-P0-02`) hoặc `TIME_EXTINCT` (`R-P0-01`) lọt vào profile `comp_106`.
  - *Governance:* `scripts/fast_check.py` và `tests/policy/test_repo_policies.py` PASS 100% (`0` violations).

### Bước P1.3 — Split-Independent Cohort Feature Tables, Feature Views & Cached Matrices
- **Công việc:** Nâng cấp pipeline tổng hợp (`d01..d09`, `p2_depth2`) đọc từ `Canonical Source Views` (phi-`TEST`) để materialize **Cohort Feature Tables** theo `(case_id, date_decision, WEEK_NUM)` không cắt thư mục theo split. Xây dựng **DuckDB Virtual Feature View** nối `split_map` + ép kiểu theo `feature_profile`, và cung cấp tùy chọn ghi **Cached Training Matrix** (`03_training_datasets/<profile>_<hash>/`) với SHA-256 manifest.
- **Acceptance Criteria:**
  - *Parity:* So sánh từng cột giữa Pipeline mới (`Cohort Feature Table -> Feature View`) với bản `GREL_20261223_foundation_pit1_completion` (`Comp106` & `Comp124`) đạt **`0` sai khác ở `float32`** trên cả 3 split (`828.906` / `241.856` / `226.794` dòng) và **`0` sai khác** trên `p2_depth2` (`1.297.556 × 28` cols).
  - *Reproducibility & Performance:* Chạy lại 2 lần cho cùng SHA-256 ở `float32`; thời gian đọc Cached Matrix `<= 5s` (nhanh hơn View `4–7×` như B2), peak USS `<= 2.0 GB`.

### Bước P1.4 — Tách `Silver@T0` Extracts (`E06/E08`) khỏi `models/`, Chuẩn hóa OOD Utils & Retirement Marks
- **Công việc:** Tách `query_pit_events` (`sequence_e06_e07.py`) và `extract_cba` (`hetero_gnn_e08.py`) thành bước Feature Pipeline xuất `cba_contract_t0.parquet` (bắt buộc) và `applprev_t0.parquet` (tùy chọn) chưa scale/z-score. Đưa `lockbox_case_transform` & `cap_sequences` từ `lockbox/pipeline.py` vào module Inference dùng chung. Đánh dấu `DEPRECATED` cho `04_feature_store/offline/catalog.yaml` (không xóa `02_silver` khi chưa có `DEC` sau P1).
- **Acceptance Criteria:**
  - *Parity & Audit:* `cba_contract_t0` và `applprev_t0` sinh từ luồng mới có `0` sai khác (`identical: true`) so với đầu ra của `benchmark_phase2.py`; audit `closed_nodes_with_post_t0_repayment == 0`, `nodes_with_start_ge_t0 == 0`.
  - *Regression & MLflow Safety:* `fast_check.py` PASS; `fast_verify.py --scope gold` và `--scope training` PASS; `05_artifacts/mlflow/` không bị test chạm vào; `PROJECT_STATE.md <= 12.288 bytes`.

---

## 6. Quyết định đã được Human Phê duyệt (`DEC-ARCH-002`, 2026-12-29)

- [x] **D-P1-01 (APPROVED):** Chấp thuận thiết kế **Pure Batch FTI** + kết hợp **Virtual Feature View (hợp đồng)** với **Cached Split Matrix (tăng tốc Training 4–7× theo B2)**.
- [x] **D-P1-02 (APPROVED WITH CONDITIONS):** `float32` parity (`0` sai khác) chỉ áp dụng cho các feature có dtype tương ứng (`FLOAT`) trong model matrix; **ID (`case_id`, `num_group1/2`), integer, date/string, categorical và NULL mask phải khớp tuyệt đối**.
- [x] **D-P1-03 (APPROVED):** Đặt package mới tại **`src/credit_risk/features/`**, cập nhật đồng bộ các static guard `G5a` / `G12` / `G16` và `tests/policy/test_repo_policies.py` mà không làm suy yếu hàng rào hiện tại.
- [x] **D-P1-04 (APPROVED):** Giữ `02_silver` (`SREL_20261110_train_v2`) ở trạng thái **Read-Only** trong suốt P1.

*(Phạm vi triển khai hiện tại được mở khóa: **P1.1 — Canonical Source Views & Source DQ Gate**; P1.2–P1.4 chờ nghiệm thu P1.1).*
