# PHASE 1 — Nghiên cứu và Thiết kế lại Kiến trúc Hệ thống ML (Credit Risk Decision Support System)

**Trạng thái:** Phase 1 Design Deliverable (Post-RECONCILE, Read-Only Governance Compliant)  
**Ngày lập:** 2026-12-29  
**Phạm vi:** Phân tích AS-IS, đánh giá tái cấu trúc kiến trúc dữ liệu & ML System, thiết kế TO-BE Batch FTI + Decision Support + Research/Application Split, quyết định Feature Store, hỗ trợ đa biểu diễn (Tabular / Sequence / Graph / Ensemble), đối chiếu 10 phát hiện phản biện độc lập (Doubt-Driven RECONCILE) và lộ trình chuyển đổi P0/P1/P2.  
**Ràng buộc bất biến:** Không sửa mã nguồn, không huấn luyện lại mô hình, không mở/truy cập `TEST` (`QUARANTINED_INTERNAL_TEST` / `DEC-FINAL-TEST-001`), không thay đổi Champion/threshold/serving hiện hành, tối ưu cho máy cá nhân Windows 16 GB RAM.

---

> **Cập nhật 29/12/2026 — `DEC-ARCH-001` (Human):** chọn **Phương án C** (Selective Materialization + DuckDB Direct-on-Source), thay cho khuyến nghị
> "Phương án A/A+" ở §1, §5.2 và Q1 §15. Phần dưới giữ nguyên làm lịch sử. Số đo xác nhận tính khả thi: [reports/benchmarks/phase2](../../reports/benchmarks/phase2/README.md) (PENDING_REVIEW).

## 1. Executive Summary

Dự án **Home Credit 2024 Credit Risk Decision Support System** xử lý dữ liệu bảng đa quan hệ lịch sử tĩnh gồm **243.465.196 bản ghi** trên 17 bảng (hạt phân tích duy nhất ở mức hồ sơ vay `case_id`, không có `client_id` liên kết xuyên thời gian). Kiểm toán mã nguồn, cấu trúc lưu trữ thực tế và phản biện đối kháng (`Doubt Cycle 1`) cho thấy vấn đề cốt lõi của hệ thống hiện nay **không nằm ở bản thân mô hình lưu trữ Bronze–Silver–Gold**, mà nằm ở **ba điểm gãy kiến trúc ở tầng Hệ thống ML (ML System Architecture)**:

1. **Phân mảnh thành ba luồng tách rời không chung vòng đời (Three-Track Fragmentation):**
   - *Track 1 (Legacy Replay + Monitoring + Airflow):* `replay/pipeline.py` tái tính 108 biến cũ (`NB03–07`) trực tiếp từ Bronze để chấm `Champion A` (05/10/2026), nối vào `monitoring/data_quality.py`, `monitoring/drift.py` và `orchestration/dags.py` (Airflow 3.1.8).
   - *Track 2 (Live Web Application):* `api/` nạp trực tiếp tệp từ `models/challenger_v5/pit_remediation/B/` (`WEB_PROTO_B_PLATT`, 130 biến từ `GREL_20261118_foundation_w4_rev1`, `promotion: NONE`), join 9 bảng Gold `VALIDATION` tại runtime và chấm lại trực tuyến cho `TreeSHAP` + What-If DSR, đồng thời vẫn đọc biến rò rỉ `static_rejected_applications_9m` (`PIT-API-01`).
   - *Track 3 (Research Frontier):* `models/` + `scripts/experiments/` chạy độc lập trên các nhánh biến thể khác nhau (`w4_rev1` 134 cột, `E01–E10` đa biểu diễn Sequence/Graph/Depth-2/TabM, `pit1` 126 cột, `pit1_completion` 124 cột và `Comp106` 106 cột), phần lớn không đồng bộ vào MLflow Model Registry và thiếu đường chuyển giao có kiểm soát sang ứng dụng.
2. **Đánh đồng tầng lưu trữ dữ liệu với Feature Pipeline và trộn lẫn MIT/MDT:** Gold vừa làm kho lưu trữ lịch sử theo từng `wave`, vừa bị khóa cứng vào ranh giới split Training (`TRAIN_FIT`, `TRAIN_STOP`, `VALIDATION`), trong khi các phép biến đổi phụ thuộc tập huấn luyện (**MDT**: z-score, median/PLE edges, OOF embedding, `categorical_vocabulary`) và truy vấn PIT (`Silver@T0`) lại nằm rải rác trong `src/credit_risk/models/`.
3. **Bất nhất ở tầng MLflow Registry, đóng gói mô hình và tải trọng 16 GB RAM:** `05_artifacts/mlflow/mlflow.db` đã bị ghi tới 61 phiên bản mô hình do unit test (`test_challenger_training.py`) ghi đè lên DB chính; API lại không đọc từ Registry mà đọc đường dẫn cứng; `mlflow.sklearn`/`cloudpickle` vi phạm chính sách cấm pickle của dự án và `model_file=` bị lỗi với đường dẫn Windows non-ASCII (`...\ĐA2\...`).

### Kết luận khuyến nghị sau RECONCILE

- **Kiến trúc mục tiêu (TO-BE):** Chuyển đổi sang **Batch FTI Architecture (Feature – Training – Inference)** kết hợp **Dual-Scope Governance (tách rạch ròi luồng Research và luồng Application)**, dùng **DuckDB + Parquet + Versioned Feature Tables + Bundle Manifest (SHA-256)** và **MLflow Tracking/Registry được cô lập test**.
- **Kiến trúc dữ liệu vật lý:** Chọn **Phương án A+ (Tinh gọn có kiểm soát)**: giữ nguyên `01_bronze` (2.22 GB) làm nguồn gốc bất biến và tái sử dụng `02_silver` (`SREL_20261110_train_v2`, 2.68 GB) làm lớp chuẩn hóa/kiểm định 17 bảng đã đóng băng; loại bỏ dần các bản sao Gold/feature_tables trùng lặp cũ (trong `03_gold/analytical_marts`, `03_gold/feature_tables`, `w1..w3`), đồng thời tách vật lý **Feature Tables theo cohort thời gian (độc lập split)** khỏi **Training Feature Views**.
- **Feature Store:** Chọn **Phương án 1 — Versioned Feature Tables (Parquet + DuckDB + Declarative Feature Contract Catalog + `DATA_LOCK.json`)**. **Không** triển khai Feast hay Hopsworks, **không** dựng Feature Store daemon riêng, và thu hồi/chuẩn hóa lại `04_feature_store/offline/catalog.yaml` để không gọi tập tệp Parquet đơn lẻ là "Feature Store".
- **Airflow:** Giữ ở mức **tùy chọn đóng băng cho Batch Scoring/Monitoring định kỳ**; **không** ép Airflow quản lý vòng đời Research/Training hay chạy nội container Docker cùng tác vụ DuckDB/PyTorch nặng trên máy Windows 16 GB RAM.

---

## 2. Phạm vi và Yêu cầu Hệ thống

| Hạng mục | Đặc tả thực tế & Ràng buộc |
| :--- | :--- |
| **Bản chất dữ liệu** | Dữ liệu bảng đa quan hệ lịch sử tĩnh (Home Credit 2024), 17 bảng thực thể, ~243,465,196 bản ghi (`01_bronze`: 2.22 GB; `02_silver`: 2.68 GB). |
| **Đơn vị quan sát (Grain)** | Duy nhất `case_id` (+ `num_group1`, `num_group2` cho bảng con depth 1–2). **Không tồn tại `client_id`** xuyên suốt giữa các hồ sơ vay (`DEC-002` / `CODEMAP.md`). |
| **Phân chia thời gian (Temporal Split)** | Khóa cứng tại `src/credit_risk/silver/split_map.py` theo `date_decision` ($T_0$): `TRAIN_FIT` (2019-01-01..2019-10-31, 828.906), `TRAIN_STOP` (2019-11-01..2019-12-31, 241.856), `VALIDATION` (2020-01-01..2020-04-09, 226.794), `QUARANTINED_INTERNAL_TEST` (229.103 — **niêm phong vĩnh viễn** theo `DEC-FINAL-TEST-001`). |
| **Ràng buộc hạ tầng** | Máy cá nhân Windows 10/11, 16 GB RAM, đường dẫn workspace chứa ký tự non-ASCII (`...\ĐA2\Credit Risk`). Ưu tiên Python, DuckDB, Parquet, MLflow SQLite local; **cấm** Spark, Kafka hoặc hạ tầng phân tán nếu không chứng minh được nhu cầu thực. |
| **Ràng buộc nghiệp vụ** | Hệ thống **hỗ trợ quyết định tín dụng (Decision Support)** với quy trình 4-eyes Maker–Checker; **không** tự động phê duyệt khoản vay. |
| **Ràng buộc kỹ thuật & An toàn** | Cấm `.pkl` / `cloudpickle` cho các thành phần mới; chặn rò rỉ nhãn/TEST (`G14`, `G15`, `G16`, `G5a`, `G6`, `G12`); mọi mô hình phục vụ hoặc ứng viên phải chứng minh truy vết SHA-256. |

---

## 3. Cơ sở Lý thuyết và Tài liệu Tham khảo

### 3.1 Phân biệt 6 khái niệm kiến trúc cốt lõi

| Khái niệm | Câu hỏi trả lời | Phạm vi trong dự án Credit Risk |
| :--- | :--- | :--- |
| **Data Architecture (Kiến trúc dữ liệu)** | Dữ liệu thô được lưu, làm sạch, chuẩn hóa schema, kiểm tra toàn vẹn và giữ lineage ra sao? | Tổ chức lưu trữ bên ngoài `../credit-risk-data` (`00_landing` → `01_bronze` → `02_silver`), quy ước Read-Audit-Publish / Write-Audit-Publish (WAP) và hợp đồng khóa dữ liệu `DATA_LOCK.json`. |
| **ML System Architecture (Kiến trúc hệ thống ML)** | Các pipeline tạo đặc trưng, huấn luyện, suy luận và ra quyết định trao đổi artifact nào với nhau để đảm bảo nhất quán? | **Kiến trúc FTI (Feature – Training – Inference)** mở rộng thêm lớp **Decision Support (D)** và **Monitoring (M)**. |
| **ML Development Lifecycle (Vòng đời phát triển ML)** | Quy trình từ đặt giả thuyết nghiệp vụ (`BRRP v1.1`), kiểm tra PIT, thực nghiệm đa mô hình, hiệu chuẩn đến thẩm định độc lập? | Các bước Research → Audit → Freeze Spec → Experiment → Review (`docs/REVIEW_RULES.md`) → Promotion Gate (`DEC`). |
| **MLOps** | Tự động hóa kiểm chứng (`fast_check.py`, `fast_verify.py`), experiment tracking, registry phiên bản, drift & performance monitoring. | MLflow Tracking/Registry (`05_artifacts/mlflow/`), các bộ kiểm định tĩnh AST và bộ giám sát chất lượng/phân phối/hiệu năng. |
| **Batch Processing (Xử lý theo lô)** | Cơ chế tính toán hiệu quả trên dữ liệu tĩnh dung lượng lớn theo từng đợt (out-of-core / SQL vectorized / chunked inference). | DuckDB out-of-core (`memory_limit`, `temp_directory` spill, 8-way hash partitioning `MOD(case_id, 8)` cho `credit_bureau_a_2` 188,3 triệu dòng) và tách subprocess cô lập RAM (`lockbox/pipeline.py`). |
| **Workflow Orchestration (Điều phối luồng)** | Lập lịch, quản lý phụ thuộc DAG, retry và ghi nhận trạng thái vận hành giữa các job độc lập. | Airflow 3.1.8 (`src/credit_risk/orchestration/`) hoặc script điều phối CLI nội bộ theo từng tác vụ. |

### 3.2 Trích dẫn tài liệu chính thống đã kiểm chứng

> **Lưu ý về nguồn PDF đính kèm (`Feature_Store.pdf`, 460 trang):** Bản PDF cung cấp gồm các chương **1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15** (không có Chương 3 và Chương 14 trong tệp). Mọi trích dẫn dưới đây bám sát đúng số chương và số trang hiện diện trong tài liệu:

1. **Tách FTI & chống nguyên khối (Monolith):** *Feature_Store.pdf*, **Chương 1 (tr. 1–22)** và **Chương 15, Fallacy 1 & 12 (tr. 454–459)** chỉ ra hệ thống ML bền vững phân tách thành 3 pipeline độc lập (**Feature, Training, Inference**) giao tiếp qua hợp đồng dữ liệu và Model Registry, thay vì một khối script đơn nhất hoặc ép bộ điều phối ML quản lý toàn bộ vòng đời dữ liệu.
2. **Phân loại phép biến đổi dữ liệu ML (MIT / MDT / ODT):** **Chương 2 (tr. 23–47)** và **Chương 7, Hình 7-3 (tr. 155–192, đặc biệt tr. 179)** phân định:
   - *Model-Independent Transformations (MIT):* hàm thuần túy không phụ thuộc tham số học từ dữ liệu train (vd. tỷ lệ tài chính, tổng hợp theo cửa sổ, đếm bản ghi trước $T_0$) $\rightarrow$ thuộc **Feature Pipeline**, lưu ở Feature Tables để tái sử dụng liên mô hình.
   - *Model-Dependent Transformations (MDT):* phép biến đổi khớp tham số từ dữ liệu `TRAIN_FIT`/`TRAIN_STOP` hoặc gắn chặt framework (vd. median imputation, PLE quantile edges của `TabM`, z-score của `E06`/`E08`, `categorical_vocabulary`, `OneHot`/scaling của `LR`) $\rightarrow$ học trong **Training Pipeline**, đóng gói cùng mô hình để chạy lại nhất quán trong **Inference Pipeline**.
   - *On-Demand Transformations (ODT):* phép biến đổi tính tức thời tại thời điểm yêu cầu từ tham số người dùng nhập (vd. tính lại `annuity`, `debt_service_ratio`, `credit_to_income_ratio` trong What-If DSR simulator).
3. **Medallion vs Feature Store / FTI (Không đánh đồng phạm vi):** **Chương 8 (tr. 216–217)** và **Chương 10, Hình 10-2 (tr. 266–267)** chỉ rõ mô hình **Medallion (Bronze / Silver 3NF / Gold Data Mart)** theo cơ chế *Write-Audit-Publish (WAP)* thuộc **Data Architecture** nhằm làm sạch và tổng hợp dữ liệu nghiệp vụ cho BI/Analytics, còn **Feature Pipeline** có thể đọc trực tiếp từ Bronze, Silver (3NF) hoặc Gold để phục vụ huấn luyện và suy luận ML. Hai tầng này giải quyết các bài toán khác nhau.
4. **Cấu trúc Feature Group, Feature View, PIT & Versioning:** **Chương 4 (tr. 48–82)** và **Chương 5 (tr. 83–120)** khuyến nghị lưu trữ đặc trưng chưa qua chuẩn hóa phụ thuộc mô hình (tránh write amplification và bảo toàn tính tái sử dụng), định danh `primary_key` + `event_time`, tách `as_of` ingestion time với `event_time`, và khóa chặt cặp **(Feature View version $\leftrightarrow$ Model version)** (cảnh báo trong **Chương 15, Fallacy 7 & 8, tr. 456–457**).
5. **Xử lý Batch, Single-Host Engines & Historical Backtest:** **Chương 6 (tr. 121–154)** xác nhận DuckDB + Polars + Arrow tối ưu cho single-host (<10s GB) không cần Spark; **Chương 10 (tr. 279–280)** lưu ý ưu thế GBDT so với Deep Learning trên dữ liệu bảng <10M dòng; **Chương 11 (tr. 308–348)** thiết kế Inference Store tách khỏi API trực tuyến; **Chương 13 (tr. 398–433, Bảng 13-2)** mô tả *historical backtesting* cho batch ML và cây phả hệ quản trị `Source -> Feature Group -> Feature View -> Training Data -> Model -> Deployment`.
6. **Tài liệu nội bộ dự án đã đối chiếu:** `AGENTS.md`, `PROJECT_STATE.md`, `CODEMAP.md`, `DECISIONS.md`, `docs/REVIEW_RULES.md`, `docs/architecture/Phản biện kiến trúc Bronze–Silver–Gold — 17 11 2026.md`, `docs/architecture/Kiến trúc tối ưu sau đối chiếu mã nguồn — 18 11 2026.md`, `docs/data_storage_architecture.md`, `docs/data_quality_monitoring.md`, `docs/drift_monitoring.md`, `docs/model_performance_monitoring.md`, `docs/airflow_phase4_results.md`, `docs/handoffs/GOLD_PIT1_COMPLETION.md`.

---

## 4. Kiến trúc Hiện tại (AS-IS)

### 4.1 Sơ đồ kiến trúc AS-IS (Thực trạng phân mảnh 3 luồng)

```mermaid
flowchart TB
    L["00_landing (3.84 GB ZIP)"] --> B["01_bronze (2.22 GB, 32 TRAIN shards, 243.4M rows)"]
    B --> S["02_silver SREL_20261110_train_v2 (2.68 GB, 17 tables + split_map)"]

    subgraph T1 ["Track 1: Legacy Replay + Monitoring + Airflow"]
        B --> RP["replay/pipeline.py + replay/features.py (108 features NB03-07)"]
        RP --> CA["models/champion_a/model.txt (108 cols, 05/10)"]
        CA --> DQ["monitoring/data_quality.py"]
        DQ --> DR["monitoring/drift.py (106/108 PSI vs Champion A)"]
        RP -. "Import test.parquet baseline" .-> PF["monitoring/performance.py"]
        AF["Airflow 3.1.8 Docker/WSL2 (orchestration/dags.py, week_num)"] -. "Manual trigger" .-> RP
        AF -. "Manual trigger" .-> PF
    end

    subgraph T2 ["Track 2: Web Application & Decision Support"]
        S --> GW4["Gold W4 rev1 (GREL_20261118, 134 cols, 9 feature groups)"]
        GW4 --> WPB["Serving WEB_PROTO_B_PLATT (130 cols, promotion: NONE)"]
        GW4 --> API["FastAPI (api/service.py + api/repository.py)"]
        WPB --> API
        CA -. "Offline PD only in tbl_dual_validation" .-> API
        CH["validation_credit_history.parquet CSR"] --> API
        API <--> AUD["05_artifacts/audit/analyst_decisions.db (4-eyes SQLite)"]
        API <--> UI["React Frontend (frontend/src/)"]
    end

    subgraph T3 ["Track 3: Research Frontier & Multi-Representation"]
        GW4 --> V5["train_v5.py / v5_sr11_7_clean.py / catboost_e01.py / tabm.py"]
        S --> SEQ["sequence_e06_e07.py (GRU/CoLES applprev_1)"]
        S --> P2["bureau_depth2_p2_e09.py (28 cols 8-way DuckDB)"]
        S --> GNN["hetero_gnn_e08.py (22 cols GNN + 8 static)"]
        SEQ & P2 & GNN & V5 --> E10["e10_skew_fix_and_routing.py (GatedLR + PSI drop)"]
        S --> PIT1["release_pit1.py (126 cols) -> pit1_completion.py (124 cols)"]
        PIT1 --> COMP["kaggle_pit1_completion_suite.py (Comp106: LR/LGBM/TabM)"]
        COMP --> DEC24["run_comp106_ablation.py (DEC-EXP-024 + reused P2/E08)"]
        V5 --> MLF["05_artifacts/mlflow/mlflow.db (61 versions, bị test ghi đè)"]
        S & GW4 & V5 & E10 -. "4-phase subprocesses (DEC-FINAL-TEST-001)" .-> LB["lockbox/pipeline.py (229k TEST sealed)"]
    end
```

### 4.2 Bảng đối chiếu thành phần AS-IS với mã nguồn & trạng thái vận hành

| Thành phần | Mã nguồn & Hàm/Module thực tế | Trạng thái vận hành (Phân loại chuẩn) | Bằng chứng & Lỗ hổng thực tế |
| :--- | :--- | :--- | :--- |
| **1. Data Storage & Bronze/Silver** | `src/credit_risk/ingestion/pipeline.py` (`BronzeIngestionPipeline`, `ALL_TRAIN_DESTINATIONS`); `src/credit_risk/silver/pipeline.py` (`SilverPipeline`), `routing.py` (`SilverTableRouter`), `split_map.py`, `contracts.py` | **Đã triển khai & Xác minh vận hành** | `BRONZE_20261109T134717Z_ab017eac` (32 shards), `SREL_20261110_train_v2` (17 bảng, 243.465.196 dòng, `DATA_LOCK.json`, `PROJECT_STATE.md`). Tuy nhiên `02_silver` trùng lặp 2.68 GB trên đĩa so với `01_bronze` 2.22 GB chủ yếu để cast kiểu + gắn cờ DQ. |
| **2. Feature Engineering & Feature Mgmt** | `src/credit_risk/gold/{feature_wave1..4.py, pit_filter.py, feature_contract.py, release_pit1.py, pit1_completion.py}`; `src/credit_risk/replay/features.py` (`recipes`, `build_features`); `04_feature_store/offline/catalog.yaml` | **Đã triển khai & Xác minh vận hành** (cho từng nhánh riêng lẻ) | Tồn tại 3 hệ feature độc lập: (i) Replay 108 biến (`NB03–07`); (ii) Gold `w4_rev1` 134 cột & `pit1` 126 cột & `pit1_completion` 124 cột (dùng trong `Comp106`); (iii) Sequence/Graph/Depth-2 nằm trong `models/` (`E06`, `E08`, `P2/E09`). `catalog.yaml` chỉ có 10 dòng YAML trỏ về `03_gold/feature_tables` cũ. |
| **3. Training, Validation & Tracking** | `src/credit_risk/models/{train_challenger.py, train_v5.py, v5_pit_remediation.py, v5_sr11_7_clean.py, catboost_e01.py, tabm.py, ensemble.py, sequence_e06_e07.py, hetero_gnn_e08.py, e10_skew_fix_and_routing.py}`; `mlops/{tracker.py, config.py}`; `scripts/experiments/` | **Đã triển khai & Xác minh vận hành** (nhưng phân mảnh tracking) | `TRAIN_FIT` / `TRAIN_STOP` / `VALIDATION` tách theo thời gian (`G14`, `G6`). `05_artifacts/mlflow/mlflow.db` có 65 FINISHED + 5 FAILED runs (`credit_risk_gold_models`), nhưng `E06–E10` & `DEC-EXP-023/024` không ghi Registry; `test_challenger_training.py` ghi thẳng synthetic runs vào DB chính. |
| **4. Model Registry & Versioning** | `src/credit_risk/mlops/tracker.py` (`CreditRiskTracker.register_model_version`, `load_model`) | **Đã triển khai nhưng Vận hành lỗi cấu trúc** | Có 61 version của `CreditRiskDefaultModel` (`Challenger`@v60, `Challenger_Parity`@v61, `Challenger_V5_candidate`@v24, `Challenger_V5_Parity_candidate`@v25); **không có alias `Champion`**; dùng `cloudpickle` (`mlflow.sklearn`); API hoàn toàn bỏ qua Registry. |
| **5. Inference (Batch & Online)** | Batch Lockbox: `src/credit_risk/lockbox/pipeline.py` (4 subprocess cô lập RAM); Replay: `src/credit_risk/replay/pipeline.py`; Online API: `src/credit_risk/api/service.py` (`DecisionSupportService`) | **Đã triển khai & Xác minh vận hành** (riêng từng luồng) | Lockbox chạy 4 subprocess cho `TEST` (đã khóa vĩnh viễn). API phục vụ `WEB_PROTO_B_PLATT` (`models/challenger_v5/pit_remediation/B/`, 130 biến) qua Score Store `tbl_dual_validation` + chấm trực tuyến cho What-If/TreeSHAP trên `tbl_gold_validation` (226.794 hàng). Đã vá lỗi mất `categorical_vocabulary` bằng `_challenger_mismatch()`. |
| **6. Decision Support** | `src/credit_risk/api/{main.py, service.py, repository.py, policy_guardrails.py, decision_package.py, credit_history.py, auth.py}`; `frontend/src/` | **Đã triển khai & Xác minh vận hành** | Hỗ trợ phân tầng PD (<0.03 / 0.03–0.15 / >=0.15), Hard-block policy guardrails, TreeSHAP (`pred_contrib=True`), 2-layer reason codes, What-If DSR, CSR Credit History index, 4-eyes Maker–Checker (`05_artifacts/audit/analyst_decisions.db`), RBAC và A4 dossier. Còn nợ kỹ thuật `PIT-API-01` (`static_rejected_applications_9m` ở `repository.py:733, 1910–1920`). |
| **7. Monitoring** | `src/credit_risk/monitoring/{data_quality.py, drift.py, drift_metrics.py, performance.py}`; `src/credit_risk/mlops/stability.py` | **Đã triển khai & Xác minh vận hành** (gắn nhầm vào Track 1) | `data_quality.py` và `drift.py` chỉ kiểm tra `Champion A` (108 biến từ replay Bronze); `stability.py` chạy CSI offline riêng (`stability_report_train_vs_val.json` cho API). `performance.py` dùng cơ chế phát hành nhãn lịch sử mô phỏng (`NO_ASSUMED_DELAY`). |
| **8. Orchestration** | `src/credit_risk/orchestration/{dags.py, tasks.py, paths.py}`; `airflow/` (Docker Compose Airflow 3.1.8 + Postgres 16.8) | **Đã triển khai nhưng Chưa xác minh vận hành đầy đủ trên Windows host (`IMPLEMENTED_UNVERIFIED` ở daemon/schedule)** | `docs/airflow_phase4_results.md` cho thấy mới chạy simulation thủ công theo `week_num` với `LocalExecutor` (`max_active_tasks=1`, `schedule=None`); `docs/data_storage_architecture.md` ghi nhận lỗi môi trường/daemon trên Windows. Không điều phối Training hay Gold/PIT1. |
| **9. Chuyển giao & Tự động Promote** | `mlops/tracker.py` (`compare_models`), `V2_READINESS_ASSESSMENT.md` | **Chỉ có trong tài liệu / Chưa triển khai** | `TASK 05` tổng hợp chọn mô hình đang `NOT_STARTED` / chờ quyết định Human; không có luồng promotion tự động từ Research sang Serving. |

---

## 5. Phân tích Lựa chọn Kiến trúc & Đánh giá lại Kiến trúc Dữ liệu

### 5.1 Tại sao không đánh đồng Medallion với FTI và không giữ AS-IS nguyên trạng?

- **Lời nhận xét của giảng viên hướng dẫn là có cơ sở ở tầng Hệ thống ML, nhưng cần bóc tách chính xác hai tầng:**
  - *Medallion (Bronze–Silver–Gold)* là kiến trúc kho dữ liệu (Data Lakehouse WAP — *Feature_Store.pdf*, Ch. 8 tr. 216–217 & Ch. 10 tr. 267). Ở phạm vi lưu trữ, việc giữ nguồn thô bất biến (`01_bronze`) là hợp lý để truy vết.
  - *Sai lầm của kiến trúc hiện tại không phải vì dữ liệu tĩnh dùng Bronze/Silver*, mà vì dự án đã **kéo tầng Gold vào làm luôn vai trò Feature Pipeline + Training Dataset Split**, đồng thời để **ba hệ feature (Replay 108 / Gold W4–PIT1 / E06–E08)** chạy song song không qua chung hợp đồng FTI.
- **Mức độ phù hợp của FTI đối với dự án:**
  - **FTI giải quyết triệt để 4 lỗi hệ thống hiện hữu:** (1) Tách **Feature Pipeline** khỏi Training split (`G6`); (2) Tách **MIT** khỏi **MDT** để chấm dứt rò rỉ/sai lệch `vocab` hoặc OOF/scaler skew (`E10`); (3) Buộc **Inference Pipeline** dùng đúng cùng một gói `(Feature View + Model Bundle + MDT)` như Training; (4) Tách rõ **Inference Store** khỏi **Decision Support API**.
  - **Hạn chế của FTI nguyên bản sách giáo khoa khi áp vào bài toán tĩnh 16 GB RAM:** FTI chuẩn thường đi kèm Dual Online+Offline Feature Store (Hopsworks/Feast + Redis) và streaming ingestion. Với dữ liệu tĩnh lịch sử 100% ở grain `case_id` và không có applicant mới trực tuyến từ bên ngoài, việc dựng Online Feature Store hay streaming Kafka là **over-engineering**. Do đó, biến thể **Batch FTI với Versioned Feature Tables (DuckDB + Parquet)** là lựa chọn cân bằng nhất.

### 5.2 So sánh hai phương án kiến trúc dữ liệu vật lý (Phương án A vs Phương án B)

Dữ liệu hiện chiếm **14.91 GB** trên đĩa (`00_landing` 3.84 GB + `01_bronze` 2.22 GB + `02_silver` 2.68 GB + `03_gold` 2.15 GB + `05_artifacts` 1.62 GB + `06_metadata` 0.22 GB + `07_runtime` 2.18 GB).

| Tiêu chí đánh giá | Phương án A: Giữ Bronze & Silver vật lý, tích hợp FTI ở trên | Phương án B: Bỏ Silver vật lý, dùng DuckDB SQL Views trực tiếp trên Bronze | Đánh giá chuyên sâu & Kết luận |
| :--- | :--- | :--- | :--- |
| **Materialization (Lưu vật lý)** | Giữ `01_bronze` (2.22 GB) + `02_silver` (2.68 GB); chỉ materialize mới **Cohort Feature Tables** & **Representation Extracts (`Silver@T0`)**; dọn bản Gold trùng lặp (`analytical_marts`, `feature_tables` cũ, `w1–w3`). | Chỉ giữ `01_bronze` (2.22 GB); dựng DuckDB `VIEW` cho ép kiểu/DQ, đọc lại trực tiếp từ Bronze mỗi lần Feature Pipeline chạy. | B tiết kiệm 2.68 GB SSD tức thì, nhưng **không đáng đánh đổi**: 2.68 GB trên SSD hiện đại có chi phí lưu trữ gần bằng 0 so với chi phí chạy lại kiểm định 243M dòng. |
| **Khả năng tái lập (Reproducibility)** | Rất cao: `SREL_20261110_train_v2` đã qua 314/314 kiểm thử toàn vẹn khóa ngoại, orphan, kiểu dữ liệu, hash SHA-256 trong `DATA_LOCK.json` và gắn `_silver_source_shard` + `split_map`. | Thấp hơn: phải chạy lại toàn bộ logic cast `TRY_CAST`/quarantine/routing trên 188,3 triệu dòng `credit_bureau_a_2` mỗi lần trích xuất sequence/graph. | A tái sử dụng nguyên trạng tài sản đã nghiệm thu (314 test PASS), tránh rủi ro phá vỡ SHA-256 lịch sử. |
| **Chi phí tính toán & RAM 16 GB** | DuckDB đọc thẳng Silver Parquet (kiểu dữ liệu đã chuẩn hóa, đã lọc quarantine) giảm overhead CPU/RAM trong `P2/E09` (`memory_limit='1500MB'`) và `E08` (`1.65 GB` USS). | DuckDB phải thực thi `TRY_CAST` + join kiểm tra orphan/duplicate lồng vào truy vấn tổng hợp 188M dòng $\rightarrow$ tăng áp lực spill ổ đĩa (`max_temp_directory_size`) và chậm I/O Windows. | **Bắt buộc vẫn phải Materialize Feature Tables & `Silver@T0` Extracts** vì 16 GB RAM không thể tính on-the-fly `E06`/`E08`/`P2` (mất 140–750 giây cho mỗi lần trích xuất + train). |
| **Nguồn gốc & Quản trị (Lineage)** | `01_bronze` đảm bảo raw provenance từ Kaggle ZIP (`00_landing`); `02_silver` là single source of truth sạch & phi nhãn (`case_split_map` khóa TEST). | Rủi ro: mọi pipeline phải tự nhớ điều kiện lọc dòng quarantine từ `bronze` nếu bỏ `02_silver`. | Giữ cả Bronze (nguồn gốc) và Silver (tập sạch đã khóa) tách rõ trách nhiệm lưu trữ khỏi Feature Pipeline. |
| **Khả năng bảo trì** | Cao nếu **đóng băng hoàn toàn code tạo Bronze/Silver** (không chạy lại lifecycle trừ khi đổi dữ liệu gốc) và cắt bỏ phần Gold W1–W3 / `analytical_marts` thừa. | Gọn thư mục, nhưng phức tạp hóa câu lệnh SQL View khi gánh cả kiểu dữ liệu lẫn logic PIT. | **Kết luận: Chọn Phương án A tinh gọn (Freeze Bronze/Silver + Dọn Gold cũ + Materialize Cohort Feature Tables)**. |

**Trả lời trực diện về DuckDB SQL Views:** Có thể và **nên** dùng DuckDB SQL Views làm **lớp truy vấn logic (Virtual Feature Views / `Silver@T0` Views)** nối giữa các Feature Tables đã materialize theo nhóm đặc trưng (`d01..d09`, `p2_depth2`, `e08_static`) với `split_map` khi phục vụ Training hoặc Batch Inference. Tuy nhiên, **không thể dùng DuckDB SQL Views trực tiếp trên Bronze mà bỏ materialization** cho tầng Feature Tables vì bài toán tổng hợp 188,3 triệu dòng depth-2 (`credit_bureau_a_2`) và trích xuất ragged sequence/ego-graph đòi hỏi 8-way hash partitioning và thời gian chạy hàng trăm giây; tính lại liên tục sẽ làm nghẽn vòng lặp Research và vượt ngưỡng RAM 16 GB.

---

## 6. Kiểm định và Đối chiếu 10 Findings từ Phản biện Độc lập (`RECONCILE`)

Bảng dưới đây xác minh từng finding của Fresh-Context Adversarial Reviewer trực tiếp trên mã nguồn hiện hữu (không mặc nhiên đồng ý hay bỏ qua rủi ro thực):

| # | Finding tóm tắt | Bằng chứng mã nguồn xác minh | Lỗi hiện hữu vs Rủi ro chuyển đổi | Mức độ | Verdict | Phương án xử lý trong TO-BE | Phạm vi |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **F1** | Một biểu thức `event_date < T0` cho mọi bảng sẽ sai trên 6 bảng `NO_TIME_ANCHOR`, sai logic `P2`/`E06`/`E08`, và đụng guard `G5a`. | `feature_contract.py:32-44` (`NO_TIME_ANCHOR`); `bureau_depth2_p2_e09.py:34-37` (`year*12+month < m0`); `sequence_e06_e07.py:45-62` (`status` + `dtlastpmt`); `hetero_gnn_e08.py:66-92`; `fast_check.py:182-188` (`G5A_REVIEWED_INVENTORY`). | **Cả hai:** Rò rỉ tồn tại ở `w4` (`d04/d05/d08`) + rủi ro gãy G5a nếu refactor sai chỗ. | **CRITICAL** | **ACCEPT** | Thiết kế **Declarative Source-Level PIT Policy Matrix** phân biệt rõ 4 cơ chế PIT hợp lệ (`STRICT_DATE < T0`, `MONTH_INT < m0`, `SLOT_REPAYMENT_AND_CHILD < T0`, `STATIC_SNAPSHOT_UNVERIFIED`) + cập nhật `G5A_REVIEWED_INVENTORY` có review. | P1 |
| **F2** | Đổi tên Gold thành Feature Tables theo split vẫn khóa chặt F vào Training (`G6`); `E08_STATIC_COLS` trộn MIT/MDT; `catalog.yaml` xung đột. | `gold/contracts.py`, `pit1_completion.py:217-263` (materialize 3 file theo split); `hetero_gnn_e08.py:43` (`E08_STATIC_COLS` gắn `K_MAX=20`); `../credit-risk-data/04_feature_store/offline/catalog.yaml`. | **Lỗi hiện hữu + Rủi ro chuyển đổi.** | **HIGH** | **ACCEPT** | Materialize Feature Tables theo **cohort/toàn bộ tập hợp lệ (non-TEST)** có khóa `(case_id, date_decision, WEEK_NUM)`, còn `TRAIN_FIT/TRAIN_STOP/VALIDATION` là **Feature Views** join `split_map` lúc đọc. Tách trích xuất `Silver@T0` khỏi `fit_scaler`/`K_MAX` vào F vs T. Loại bỏ/cập nhật `catalog.yaml` cũ. | P1 |
| **F3** | `feature_contract.py` khóa cứng 126 cột `pit1`, lệch với `pit1_completion` (124), `Comp106` (106), `P2` (28), `E08` (8); `DEC-EXP-024` dùng lại `P2/E08` trên `w4_rev1`. | `feature_contract.py`, `release_pit1.py`, `pit1_completion.py:43` (`completed_contract`), `kaggle_pit1_completion_suite.py:88`, `comp106_depth2_graph_ablation/report.md:36`. | **Lỗi hiện hữu** (nợ tích hợp giữa các nhánh thực nghiệm). | **HIGH** | **ACCEPT** | Chuyển từ single hardcoded list sang **Versioned Profile Registry** (`contracts/feature_profiles/`): mỗi bộ đặc trưng (`w4_134`, `pit1_126`, `pit1_comp_124`, `comp_106`, `p2_28`, `e08_8`) có contract JSON + SHA-256 riêng. Ghi rõ giới hạn `DEC-EXP-024` cần đồng bộ đầu vào ở Phase 2 nếu ghép chính thức. | P1 |
| **F4** | `mlflow.sklearn` (`cloudpickle`) vi phạm no-pickle; `mlflow.lightgbm.load_model()` (`model_file=`) lỗi đường dẫn `ĐA2` Windows; MLflow không tự check SHA-256 gói con. | `mlops/tracker.py:173-185, 224` (`cloudpickle`); `lockbox/pipeline.py:129` (bắt buộc `model_str=`, ghi chú lỗi `ĐA2`); `v5_sr11_7_clean.py:9`. | **Rủi ro chuyển đổi nghiêm trọng** nếu ép API/Batch dùng loader MLflow mặc định. | **CRITICAL** | **ACCEPT** | Dùng MLflow **directory artifacts thuần (`log_artifacts`)** chứa `model.txt` (nạp bằng `model_str`), `categorical_vocabulary.json`, `calibrator_params.json`, `mdt_state` (JSON/NPZ/`.pt`), kèm **`bundle_manifest.json` kiểm SHA-256 trước khi nạp**. | P0/P1 |
| **F5** | SQLite `mlflow.db` dễ gặp `database is locked` khi đa tiến trình và đang bị unit test ghi 61 version rác vào DB chính. | `mlops/config.py:32-40` (trỏ mặc định `05_artifacts/mlflow/mlflow.db`); `tests/unit/test_challenger_training.py:177`; kết quả kiểm tra SQLite: `61 versions`, `70 runs`. | **Lỗi hiện hữu** (đã xảy ra trong thực tế: `DEC-EXP-015`). | **CRITICAL** | **ACCEPT** | Thêm **Fail-Closed Test Guard** trong `MLflowConfig`: chặn ghi vào `05_artifacts/mlflow/mlflow.db` nếu phát hiện `PYTEST_CURRENT_TEST` hoặc thiếu cờ môi trường cho phép. Trong OOF đa tiến trình (`E06`/`E08`), chỉ tiến trình coordinator ghi MLflow sau khi gom xong fold. | P0 |
| **F6** | Cơ chế lọc PSI `E10` chỉ xóa cột lệch (5 cột E08), không sửa lệch nội tại; `TRAIN_STOP` (241.856 dòng) bị quá tải cho 6 nhiệm vụ cùng lúc. | `e10_skew_fix_and_routing.py:21-24, 59-72` (PSI 3.8–8.3, std ratio 2.9–10.1); `DEC-EXP-015/020/021` (dùng `TRAIN_STOP` cho early stop, Platt, PSI, GatedLR, conformal, threshold). | **Lỗi hiện hữu ở mức phương pháp luận** (cần thực nghiệm chứng minh mức độ bias). | **HIGH** | **PARTIALLY ACCEPT** | *Đã biết cần xử lý ở thiết kế:* Chuẩn hóa quy tắc OOF-to-Inference (chỉ dùng scalar calibrated/rank/aligned stats khi làm stacking; ghi nhãn `IN_SAMPLE_OOF_MISMATCH` nếu chấm lại `TRAIN_FIT` bằng 5-fold mean). *Cần thực nghiệm Phase 2:* Đo độ nhạy khi tách `TRAIN_STOP` thành `STOP_CAL` và `STOP_META` (vì dữ liệu bị giới hạn 241k dòng). | P1/P2 |
| **F7** | `_apply_what_if_features` và `TreeSHAP` gãy khi đổi sang `Comp106` (mất 2 biến tỷ lệ) hoặc mô hình Deep/Graph/Stacking (`E08`/`TabM`/`GatedLR`). | `api/service.py:904` (`pred_contrib=True`), `api/service.py:972-990` (sửa `ratio_annuity_to_monthly_income`, `ratio_total_debt_to_annual_income`), `hetero_gnn_e08.py:30` (`CASE_COLS`). | **Rủi ro chuyển đổi** (nếu cố đưa mô hình Research đa biểu diễn lên What-If online). | **CRITICAL** | **ACCEPT** | **Phân tách Research vs Application (Mục 7.2):** Mô hình Research (GNN/TabM/Stacking) **không bắt buộc** hỗ trợ What-If trực tuyến. What-If + TreeSHAP chỉ bật cho Serving Model dạng cây/tuyến tính tương thích schema; What-If trên `Comp106` cần ánh xạ công thức tỷ lệ mới nếu được promote. | P1 |
| **F8** | `api/repository.py` giữ cả `tbl_dual_validation` + `tbl_gold_validation` + CSR gây RSS cao (từng chạm 5.1 GB ở test); thiếu OOD guard ngoài Lockbox. | `api/repository.py:603, 762, 839`; `PROJECT_STATE.md` (`5.1 GB RSS`); `lockbox/pipeline.py:100-125` (`lockbox_case_transform`, `cap_sequences`). | **Cả hai:** Rủi ro OOM khi phình API + lỗi tiềm ẩn khi dùng OOD data. | **HIGH** | **ACCEPT** | **Cấm tuyệt đối nạp PyTorch/GNN/TabM vào FastAPI**; API chỉ giữ bảng đặc trưng tinh gọn của Serving Model (projection đúng cột cần thiết thay vì toàn bộ 134+ cột) và Score Store. Đưa `lockbox_case_transform` & `cap_sequences` thành hàm chuẩn dùng chung ở Inference/MDT layer. | P1 |
| **F9** | P0 không được rút phích cắm `Champion A` / `static_rejected_applications_9m` (`PIT-API-01`) hay đổi nguồn `api/` sang MLflow khi chưa có `DEC` (phá `DI-02` `decision_packages` & UI `/benchmark`). | `api/service.py:1479-1505` (`_bundle()`), `api/repository.py:733, 1910-1920` (`static_rejected_applications_9m`), `DEC-FINAL-TEST-001`. | **Rủi ro chuyển đổi trực tiếp** nếu triển khai P0 bất cẩn. | **CRITICAL** | **ACCEPT** | **Khóa chặt nguyên tắc bất khả xâm phạm ở P0:** P0 chỉ làm vệ sinh hạ tầng (cô lập MLflow test, chuẩn hóa `DATA_LOCK`/bundle wrapper, gỡ dead paths) — **giữ nguyên 100% API serving `WEB_PROTO_B_PLATT`, bảng `decision_packages` và UI hiện tại**. Mọi thay đổi serving/`PIT-API-01` chuyển sang nhánh riêng có `DEC` phê duyệt. | P0 (Bảo toàn) |
| **F10** | Monitoring gắn cứng 108 biến `Champion A`; `performance.py:import_stored()` chạm `test.parquet`; không có ngày phát sinh nhãn thực; Airflow WSL2 tốn 4–8 GB RAM và khóa theo `week_num`. | `monitoring/drift.py:55`, `data_quality.py:55`, `monitoring/performance.py:118` (`get_champion_v2_split('test')`), `model_performance_monitoring.md:45`, `airflow/docker-compose.yml` (`mem_limit: 3g` + `256m`). | **Lỗi hiện hữu** (Monitoring lạc hậu với Serving & Research) + **Rủi ro chuyển đổi** ở Airflow. | **MEDIUM–HIGH** | **PARTIALLY ACCEPT** | Ghi nhận `performance.py:import_stored()` chỉ đọc bản archive Champion 05/10 chứ không chạm `QUARANTINED_INTERNAL_TEST` mới, nhưng **phải tách hẳn** khỏi luồng FTI Monitoring mới (F10b). Viết lại cấu hình Monitoring nhận tham số theo `model_version` + `feature_profile`. Giữ nguyên bản chất `CONTROLLED_HISTORICAL_RELEASE` (không bịa label-lag). Hạ vai trò Airflow xuống wrapper gọi CLI subprocess khi chạy batch lớn. | P1/P2 |

---

## 7. Kiến trúc Đề xuất (TO-BE): Batch FTI + Dual-Scope (Research & Application)

### 7.1 Kiến trúc tổng thể và Phân trách nhiệm 6 phân hệ

| Phân hệ TO-BE | Trách nhiệm cốt lõi | Đầu vào (Inputs) | Đầu ra & Artifacts | Công nghệ & Versioning | Kích hoạt (Triggers) & Tái sử dụng mã nguồn |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Feature Pipeline (F)** | Lọc PIT theo chính sách từng nguồn (`Silver@T0`), tính toán **MIT** dạng bảng & trích xuất cấu trúc thô sạch PIT (sequence, node/edge graph). **Không split, không học tham số từ nhãn/train.** | `02_silver` (`SREL_20261110_train_v2`, phi nhãn), `feature_profiles/*.json` | **Versioned Cohort Feature Tables** (`feature_tables/<group>/`), `silver_at_t0` extracts (`.parquet`), `feature_manifest.json` + SHA-256 | DuckDB (out-of-core spill), Parquet ZSTD, Declarative Contract (`feature_contract.py` mở rộng) | **Trigger:** Khi thêm/sửa đặc trưng hoặc nâng version `PIT`. **Tái sử dụng:** `gold/feature_wave1..4.py`, `pit_filter.py`, `pit1_completion.py`, `bureau_depth2_p2_e09.py` (SQL phần MIT), trích xuất SQL từ `sequence_e06_e07.py` & `hetero_gnn_e08.py`. |
| **B. Training Pipeline (T)** | Tạo **Feature Views** theo `split_map` (`TRAIN_FIT`/`TRAIN_STOP`/`VALIDATION`), fit **MDT** trên `TRAIN_FIT` (medians, PLE, `vocab`, z-score, OOF encoders), huấn luyện mô hình đơn/đa biểu diễn, early stopping + calibration + stacking trên `TRAIN_STOP`, đánh giá DeLong/Holm & stability. | Versioned Feature Tables + `silver_split_map.parquet` (không `TEST`), `training_spec.json` | **Model Bundle** (`model.txt` / `.pt` `state_dict` / `vocab.json` / `mdt_arrays.npz` / `calibrator.json` / `bundle_manifest.json`), OOF predictions, MLflow Run + Model Version | LightGBM, CatBoost, PyTorch, scikit-learn, SciPy, **MLflow (SQLite + Artifact Dir + Test Guard)** | **Trigger:** CLI theo thực nghiệm có phê duyệt (`run_experiment.py`). **Tái sử dụng:** `train_v5.py`, `v5_sr11_7_clean.py`, `catboost_e01.py`, `tabm.py`, `calibration.py`, `ensemble.py`, `sequence_e06_e07.py`, `hetero_gnn_e08.py`, `e10_skew_fix_and_routing.py`, `mlops/tracker.py` (sửa bỏ `cloudpickle`). |
| **C. Inference Pipeline (I)** | Suy luận theo lô (cohort replay hoặc cập nhật ứng viên phục vụ): tải Feature Tables + Model Bundle đã xác minh SHA-256, chạy lại **đúng MDT đã đóng băng**, hiệu chuẩn PD, tính sẵn **Batch Explanations** (TreeSHAP/Permutation/Top Drivers) & **Policy Triggers**. | Cohort Feature Tables / `Silver@T0` Extracts, Model Bundle (`bundle_manifest.json`, nạp `model_str` / `state_dict`) | **Prediction & Explanation Store** (`predictions.parquet`, `explanations.parquet`, `score_metadata.json` có checksum) | Python, DuckDB, LightGBM (`model_str`), PyTorch subprocess cô lập RAM (`<= 3.5 GB` USS/pha) | **Trigger:** Thủ công qua CLI hoặc batch DAG sau khi có Model Bundle mới/cohort mới. **Tái sử dụng:** Kiến trúc tách subprocess của `lockbox/pipeline.py` (chuyển sang đường non-TEST), `lockbox_case_transform`, `cap_sequences`. |
| **D. Decision Support (D)** | Phục vụ giao diện thẩm định (Queue, Comparator, Credit History, Guardrails, 4-eyes Maker–Checker Audit). Chỉ chạy **online inference** khi người dùng kéo thanh **What-If DSR** trên mô hình Serving tương thích (Tabular). | **Prediction & Explanation Store**, `serving_feature_projection` (chỉ các cột Serving), `CreditHistoryStore` CSR, SQLite Audit DB | Quyết định phê duyệt/từ chối/override lưu bất biến trong `05_artifacts/audit/analyst_decisions.db` (gắn `bundle_manifest_sha256`), hồ sơ A4 | FastAPI (stateless read-mostly, DuckDB `:memory:` giới hạn projection), React + Vite, SQLite | **Trigger:** HTTP Request từ Chuyên viên (`Maker` / `Checker`). **Tái sử dụng:** Toàn bộ `src/credit_risk/api/` và `frontend/` (chỉ siết projection RAM và tách `PIT-API-01` qua vòng bảo trì riêng). |
| **E. Monitoring (M)** | Giám sát hậu kiểm độc lập cho **Active Serving Model / Candidate** (không khóa vào Champion A cũ): (1) Data Quality trên Feature Tables; (2) Feature & Score PSI/CSI Drift; (3) Performance & Historical Backtesting khi có đợt phát hành nhãn (`OUTCOME_AVAILABLE`). | Feature Tables, Prediction Store, Explicit Outcome Releases (`cohort` đã giải phóng nhãn), Reference Envelopes | JSON/Parquet Monitoring Reports (`dq`, `drift`, `performance`, `alerts`, `weekly_trend.parquet`) | `monitoring/{data_quality.py, drift.py, performance.py}`, `mlops/stability.py`, DuckDB | **Trigger:** Sau Batch Inference (`DQ + Drift`) và sau thao tác `release-outcome` (`Performance`). **Tái sử dụng:** Logic tính PSI/CSI & kiểm thử hỗ trợ mẫu của `monitoring/` sau khi tham số hóa `model_version` & `feature_profile`. |
| **F. Orchestration (O)** | Đóng gói luồng lặp lại (`Feature -> Batch Inference -> DQ/Drift Monitoring` và `Outcome Release -> Performance Eval`). **Không** dùng cho vòng lặp Research thí nghiệm. | Trạng thái thành công & manifest hash từ bước trước | Nhật ký chạy DAG (`06_metadata/manifests/orchestration/`) | CLI Orchestrator nhẹ (`subprocess` cô lập) là chính; Airflow 3.1.8 giữ đóng băng ở vai trò **optional scheduler** (chỉ gọi CLI qua `BashOperator`/runner ngoài container nặng) | **Trigger:** Manual `week_num` hoặc `cohort_id`. **Tái sử dụng:** `src/credit_risk/orchestration/{dags.py, tasks.py, paths.py}`. |

### 7.2 Phân tách rõ Research Scope và Application Scope

Đây là điểm mấu chốt khắc phục sai lầm "ép mọi mô hình nghiên cứu phải chạy trực tuyến trên Web hoặc hỗ trợ What-If":

1. **Tầng chia sẻ chung (`Shared Backbone`):**
   - Cả Research và Application đều bắt buộc tiêu thụ từ cùng **Feature Pipeline (`Feature Profiles`)**, **Data Contracts (`DATA_LOCK.json`, `feature_contract`)**, **PIT Policy**, và ghi nhận phiên bản trong cùng **MLflow Tracking / Model Registry (`CreditRiskDefaultModel`)**.
2. **Luồng Research (`Research Scope` — Tối ưu năng lực dự báo & kiểm định giả thuyết):**
   - Bao gồm các thực nghiệm phức tạp: `TabM` (3 seeds + PLE), `E06` (5-fold OOF GRU), `E07` (CoLES), `P2/E09` (28 biến bureau depth-2), `E08` (5-fold HeteroEgoGNN), `E10` (`GatedLRStacker`), và nhánh hậu-remediation `Comp106 + Depth2/Graph`.
   - **Quy tắc giao tiếp:** Kết quả Research được chấm theo lô qua *Inference Pipeline* ra **Prediction Store** (để có thể so sánh công bằng trên Dashboard `/benchmark` hoặc `/research-lab` dưới dạng số liệu tĩnh đã kiểm toán), **không** bắt buộc phải phục vụ What-If trực tuyến hay `TreeSHAP` thời gian thực.
3. **Luồng Application (`Application Scope` — Tối ưu độ tin cậy, giải trình & SLA trên 16 GB RAM):**
   - Chỉ phục vụ các mô hình đáp ứng đủ **6 Tiêu chí Chuyển giao Ứng dụng (Application Eligibility Criteria)** dưới đây:

| Tiêu chí | Yêu cầu bắt buộc để một mô hình Research được xét duyệt thành Application Serving Candidate |
| :--- | :--- |
| **1. PIT & Governance Gate** | Không chứa biến `CONFIRMED_LEAK` (`R-P0-02`) và `TIME_EXTINCT` (`R-P0-01`); mọi giả định snapshot (`AVAILABILITY_UNKNOWN`) phải được khai báo tường minh (`PIT-A` được Human ký duyệt); có quyết định `DEC` phê duyệt. |
| **2. Bundle & Zero-Pickle Parity** | Đóng gói đầy đủ `model + feature_list + categorical_vocabulary/MDT + calibrator + bundle_manifest.json (SHA-256)`; kiểm tra lệch Online PD vs Offline PD $\le 10^{-6}$ trên mẫu kiểm định (`verify_v5_online_parity.py`). |
| **3. Explainability Compatibility** | Tạo được **Reason Codes / Local Attribution** nhất quán cho chuyên viên thẩm định (vd. `TreeSHAP` chuẩn cho GBDT, hoặc hệ số đóng góp tuyến tính chuẩn cho Logistic Regression; nếu là Ensemble/Deep phải có cơ chế giải trình được phê duyệt). |
| **4. What-If DSR Consistency** | Mọi đầu vào bị thay đổi bởi What-If (`requested_credit_amount`, `requested_annuity`, `main_monthly_income`, `debt_service_ratio`, `credit_to_income_ratio`) phải được tái suy luận đồng bộ hoàn toàn trên toàn bộ vector đầu vào của mô hình (không để embedding đóng băng mâu thuẫn với DSR mới). |
| **5. Resource & Latency Budget** | RSS toàn tiến trình API $\le 2.5\text{ GB}$ khi khởi động (trên máy 16 GB RAM Windows), không nạp runtime PyTorch nặng vào FastAPI; thời gian phản hồi What-If p95 đạt SLA UI. |
| **6. Monotonicity & Calibration Sanity** | Vượt qua kiểm tra hiệu chuẩn (`Platt`/`ECE`, kiểm soát `Brier`), và kiểm tra đơn điệu rủi ro trên các biến quá hạn/nợ xấu cốt lõi (`v5_sr11_7_clean.py`). |

---

## 8. Sơ đồ Kiến trúc Đề xuất (TO-BE) & Luồng Dữ liệu

### 8.1 Sơ đồ Kiến trúc Hệ thống ML Mục tiêu (Batch FTI + D + M + O)

```mermaid
flowchart LR
    subgraph DATA ["Data Storage Foundation (Đóng băng)"]
        BR["01_bronze\n2.22 GB Raw"] --> SV["02_silver\nSREL_20261110_train_v2\n17 Tables + split_map"]
    end

    subgraph FEAT ["F: Feature Pipeline (Độc lập Split)"]
        SV --> PIT["Source-Level PIT Policy\nSilver@T0 Views (DuckDB)"]
        PIT --> FT["Versioned Feature Tables\n(d01..d09, p2_depth2, r_extracts)\n+ feature_profiles/*.json"]
    end

    subgraph TRAIN ["T: Training Pipeline (CLI / Experiment)"]
        FT --> FV["Feature Views\n(Join split_map: FIT / STOP / VAL)"]
        FV --> MDT["Fit MDTs trên TRAIN_FIT\n(Vocab, PLE, Scaler, OOF Encoders)"]
        MDT --> FIT["Huấn luyện Đa mô hình\n(LR, LGBM, CatBoost, TabM, E06/E08)"]
        FIT --> CAL["Calibration & Meta-Stack\n(TRAIN_STOP only + E10 Skew Check)"]
        CAL --> MLF["MLflow Registry (Test-Isolated)\n+ SHA-256 Bundle Manifest"]
    end

    subgraph INF ["I: Batch Inference Pipeline"]
        FT --> BIN["Batch Scorer (Subprocess Cô lập RAM)\nTái thực thi đúng MDT + model_str"]
        MLF --> BIN
        BIN --> PS["Prediction & Explanation Store\n(PD, Top-k SHAP, Policy Signals)"]
    end

    subgraph APP ["D: Decision Support (FastAPI + React)"]
        PS --> API["FastAPI Read-Mostly\n(Queue, Comparator, Credit History CSR)"]
        FT -. "Projection cột Serving\ncho What-If tương thích" .-> API
        MLF -. "Serving Candidate Bundle\n(Chỉ qua DEC phê duyệt)" .-> API
        API <--> AUD["SQLite Audit DB (4-eyes)"]
        API <--> UI["React Decision UI"]
    end

    subgraph MON ["M: Post-Hoc Batch Monitoring"]
        FT --> DQ["Data Quality Monitor"]
        PS --> DR["Feature & Score PSI/CSI Drift"]
        DQ --> DR
        PS --> PF["Cohort Performance Monitor\n(Explicit Outcome Release)"]
        SV -. "Controlled Outcome Release\n(No Test / No Assumed Lag)" .-> PF
    end

    subgraph ORC ["O: Orchestration (Optional Batch Only)"]
        AF["CLI Runner / Airflow 3.1.8 (Ngoài Container Nặng)"] -. "Trigger F -> I -> M" .-> BIN
    end
```

### 8.2 Sơ đồ Kiến trúc Dữ liệu Vật lý (Physical Storage & Virtual Views)

```mermaid
flowchart TB
    ROOT["External Data Root (CREDIT_RISK_DATA_ROOT)"]
    ROOT --> D0["00_landing (3.84 GB)\nArchive Gốc + Checksums"]
    ROOT --> D1["01_bronze (2.22 GB)\n32 TRAIN Parquets (Bất biến)"]
    ROOT --> D2["02_silver (2.68 GB)\nSREL_20261110_train_v2 (17 Tables + split_map)"]
    ROOT --> D3["03_features/ (Thay cho Gold lồng ghép cũ)"]
    D3 --> D3A["tabular_groups/\n(d01..d09, p2_depth2, e08_static)\nKeyed by case_id, date_decision, WEEK_NUM"]
    D3 --> D3B["representation_extracts/\n(silver_t0_applprev, silver_t0_cba_graph)\nChưa scale, chưa gắn split"]
    D3 --> D3C["legacy_archive/\n(w4_rev1, pit1, pit1_completion cũ - read-only)"]

    ROOT --> D5["05_artifacts/"]
    D5 --> D5A["mlflow/ (mlflow.db + artifacts/)\nTest dùng tmp_path SQLite riêng"]
    D5 --> D5B["model_bundles/<model_id>/\n(model.txt/.pt + vocab + mdt + calibrator + bundle_manifest.json)"]
    D5 --> D5C["prediction_store/<cohort_or_split>/<model_id>/\n(predictions.parquet + shap.parquet)"]
    D5 --> D5D["audit/analyst_decisions.db (4-eyes SQLite)"]
    D5 --> D5E["monitoring/ (dq/, drift/, performance/)"]

    ROOT --> D6["06_metadata/"]
    D6 --> D6A["DATA_LOCK.json + feature_profiles/*.json\n(w4_134, pit1_126, comp_106, clean_38)"]
    D6 --> D6B["lineage/ & manifests/"]

    D3A & D3B -- "DuckDB Virtual Feature Views\n(Zero-copy projection theo split_map)" --> TRAIN["Training / Inference Consumers"]
```

### 8.3 Sơ đồ Luồng Research vs Application

```mermaid
flowchart LR
    FC["Shared Feature Pipeline & Feature Profiles\n(Comp106 / PIT1 / Depth2 / Silver@T0)"] --> ML["Shared MLflow Experiment Tracking"]

    subgraph RES ["Luồng Research (Exploration & Multi-Rep)"]
        FC --> R1["Tabular: LR, LightGBM, CatBoost, TabM"]
        FC --> R2["Sequence: E06 (GRU OOF), E07 (CoLES)"]
        FC --> R3["Graph: E08 (HeteroEgoGNN) + P2/E09"]
        R1 & R2 & R3 --> R4["E10 Skew Audit + GatedLR Stacker\n(TRAIN_STOP Calibration & DeLong/Holm)"]
        R4 --> R5["Batch Prediction Store\n(Offline Benchmark & Research Lab UI)"]
    end

    RES -- "Vượt 6 Tiêu chí Eligibility\n+ Thẩm định Độc lập + Human DEC" --> GATE{"Promotion Gate\n(DEC Decision)"}

    subgraph APP ["Luồng Application (Decision Support Serving)"]
        GATE --> A1["Serving Bundle Đã Xác Minh\n(Hiện tại: WEB_PROTO_B_PLATT, promotion: NONE)"]
        A1 --> A2["Batch Prediction & TreeSHAP Store"]
        A1 --> A3["Online What-If DSR Simulator\n(Chỉ biến Tabular tương thích)"]
        A2 & A3 --> A4["FastAPI + React + Guardrails + 4-Eyes Audit"]
    end
```

---

## 9. Làm rõ 10 Vấn đề Kỹ thuật Trọng tâm & Giới hạn (Thiết kế vs Thực nghiệm)

| Chủ đề kỹ thuật | Thiết kế chuẩn hóa (Xử lý được ngay ở tầng Kiến trúc) | Giới hạn cần Thực nghiệm Bổ sung (Phase 2+) |
| :--- | :--- | :--- |
| **1. Ranh giới MIT / MDT / ODT** | **MIT:** Tính trong Feature Pipeline (`feature_wave*`, `p2_depth2` aggregations, `E08_STATIC` dạng đếm không phụ thuộc cap nếu tách khỏi `K_MAX`), không dùng nhãn hay thống kê tập train. **MDT:** Học trong Training Pipeline (`categorical_vocabulary`, `TabMPreprocessor` median/PLE, `LR` scaler, z-score sequence/graph, OOF encoders, Platt) và lưu JSON/NPZ/`.pt`. **ODT:** Tính trong `api/service.py` (`_apply_what_if_features`: `annuity`, `DSR`, `credit_to_income_ratio`) bằng công thức khớp bit-to-bit (`_gold_round4`) với MIT gốc. | Kiểm tra độ lệch khi áp `ODT` mới lên `Comp106` (nơi 2 biến tỷ lệ cũ đã bị bỏ). |
| **2. Materialization độc lập với Split** | Feature Tables vật lý bỏ phân mảnh thư mục cứng `train_fit/train_stop/validation`; mọi dòng mang `(case_id, date_decision, WEEK_NUM)` với khóa duy nhất `case_id` (đều không chứa `TEST`). Việc cắt `TRAIN_FIT / TRAIN_STOP / VALIDATION / week_NNN` thực hiện qua **DuckDB Feature View** nối với `silver_split_map.parquet`. | Đo thời gian projection qua DuckDB SQL View trên ổ SSD Windows so với tách file split vật lý để tối ưu kích thước row-group Parquet. |
| **3. PIT theo từng nguồn & từng loại đặc trưng** | Ban hành **4 lớp PIT Contract**: (1) `STRICT_EVENT_LT_T0` (loại `>= T0` và xử lý tường minh NULL tùy bảng theo policy matrix); (2) `MONTH_INT_LT_M0` (`year*12+month < m0` cho `credit_bureau_a_2`, `b_2`); (3) `SLOT_REPAY_AND_CHILD_LT_T0` (mô hình quan hệ `E08` xóa slot đóng và bản ghi D2 tương ứng khi `c_rep >= T0`); (4) `STATIC_NO_TIME_ANCHOR` (chụp tại nộp đơn, gắn nhãn caution `AVAILABILITY_UNKNOWN` / `SNAPSHOT_AFTER_T0_OBSERVED`). Giữ toàn bộ SQL PIT trong gói được `G5a` giám sát. | Bản chất dữ liệu Kaggle không có *availability timestamp* thật (`limits I1–I7`): thiết kế **không thể tự chứng minh PIT-A** (chỉ thực nghiệm độ nhạy `refreshdate` / loại biến như `Comp106` vs `Comp124` mới đo được biên độ rủi ro). |
| **4. Quản lý phiên bản 126 / 124 / 106 / 38 & P2 / E08** | Thay thế logic hardcode 126 cột của `feature_contract.py` bằng **Feature Profile Registry (`feature_profiles/`)**: Feature Pipeline tạo superset sạch các cột kỹ thuật, còn mỗi Profile (`pit1_126`, `pit1_comp_124`, `comp_106`, `clean_38`, `p2_28`, `e08_8`) là một danh sách cột + điều kiện lọc có hash SHA-256 cố định. | Recompute đồng bộ `P2/E09` + `E08` dựa trên đúng bảng đầu vào `Comp106` (khắc phục khoảng trống ghi nhận ở `DEC-EXP-024/report.md:36`). |
| **5. Quản lý Sequence, Graph, Embedding & OOF** | Tách 2 bước: (F) `silver_t0_extracts` tạo bảng sự kiện ragged `applprev_1` và bảng nút/cạnh `cba_contract` đã lọc PIT (chưa scale, chưa cap); (T) Fit z-score/OOD transforms trên từng fold `TRAIN_FIT`, xuất 5-fold OOF (`TRAIN_FIT`) + 5-fold mean (`TRAIN_STOP`/`VALIDATION`), buộc qua cổng kiểm toán lệch `PSI(TRAIN_FIT -> TRAIN_STOP)` như `E10`. | Nghiên cứu cơ chế căn chỉnh không gian ẩn (Procrustes / LayerNorm / supervised logit-only distillation) để tận dụng embedding `E08` mà không bị sụt std 3–10 lần khi lấy trung bình 5 fold. |
| **6. Training–Serving Consistency** | Định nghĩa chuẩn **Immutable Model Bundle**: cấm nạp model rời; API/Batch Scorer **bắt buộc** nạp đồng bộ `model` (dùng `model_str` để không lỗi đường dẫn `ĐA2` Windows) + `feature_list.json` + `categorical_vocabulary.json` + `mdt_bundle` + `calibrator_params.json`, có đối chiếu hash ở `bundle_manifest.json` và ép chạy test parity Online vs Offline $\le 10^{-6}$. | Với các mô hình Deep/Graph trong Batch Inference, phải đưa các bản vá OOD (`lockbox_case_transform`, `cap_sequences`) từ `lockbox/pipeline.py` vào thư viện Inference dùng chung. |
| **7. Phạm vi `TRAIN_STOP` & Optimistic Bias** | Giới hạn nghiêm ngặt vai trò của `TRAIN_STOP` trong thiết kế: chỉ dùng cho early stopping, hiệu chuẩn 2 tham số (`Platt`), và meta-learner bậc thấp có regularization (`GatedLR`, $\le 20$ tham số, `C=0.3`); cấm tìm kiếm hyperparameter sâu hay chọn biến 134 chiều trên `TRAIN_STOP`. | **Cần thực nghiệm đánh giá** mức độ optimistic bias khi `TRAIN_STOP` gánh đồng thời early stopping + Platt + GatedLR + Conformal/Threshold bằng cách thử tách `TRAIN_STOP` (vd. 120k/120k) hoặc rolling validation trong Phase 2. |
| **8. Cô lập MLflow Test vs Experiment** | Bắt buộc sửa `MLflowConfig` theo nguyên tắc **Fail-Closed**: nếu chạy dưới `pytest` (`PYTEST_CURRENT_TEST`) hoặc không có biến môi trường xác nhận, `MLflowConfig()` trỏ về DB tạm hoặc ném lỗi thay vì ghi vào `05_artifacts/mlflow/mlflow.db`. Khi huấn luyện đa tiến trình (OOF 5 fold), chỉ luồng cha ghi MLflow một lần để tránh lỗi khóa SQLite. | Dọn dẹp hoặc phân tách bảng 61 version hiện tại sang `mlflow_legacy.db` (chỉ đọc) trước khi mở DB sạch cho Phase 2 (cần Human phê duyệt). |
| **9. Monitoring khi không có thời điểm nhãn thực tế** | Tách rạch ròi 3 tín hiệu không phụ thuộc nhau: (i) `DQ` (cấu trúc/NULL trên Feature Tables); (ii) `Feature/Score CSI-PSI Drift` (so với tập tham chiếu `TRAIN_FIT` hoặc `VALIDATION` của đúng phiên bản serving); (iii) `Cohort Performance` chạy theo cơ chế **Controlled Historical Release (`OUTCOME_AVAILABLE`)** gắn nhãn rõ `NO_ASSUMED_DELAY`. Chuyển cấu hình `drift.py`/`data_quality.py` từ hardcode `Champion A` sang nhận cấu hình theo `model_bundle_id`. | Không thể đo hay mô phỏng *real-world label maturity lag* nếu thiếu ngày phát sinh nợ xấu thực; mọi báo cáo đồ án phải ghi nhận rõ giới hạn này (`DEC-EXP-025` / `model_performance_monitoring.md`). |
| **10. Vai trò thực tế của Airflow trên Batch ML dữ liệu tĩnh** | Với dữ liệu tĩnh ~243M dòng và máy Windows 16 GB RAM, Airflow 3.1.8 trong Docker/WSL2 tiêu tốn 3–4 GB RAM nền (compose cap `3g` + `256m` + WSL2 VM), **không cần thiết** cho Research/Training và không được chạy DuckDB/PyTorch nặng trực tiếp bên trong worker container. Giữ Airflow ở dạng **optional wrapper** chỉ để minh họa lịch batch Scoring $\to$ Monitoring khi có nhu cầu demo orchestration; giao thức chạy chính là **Python CLI Orchestrator cô lập subprocess**. | Không cần thêm thực nghiệm; quyết định đóng băng hay gỡ bỏ Airflow hoàn toàn phụ thuộc lựa chọn ưu tiên demo MLOps của giảng viên/Người dùng. |

---

## 10. Quyết định về Feature Store (TASK 4)

### 10.1 Đánh giá hiện trạng `04_feature_store/offline/catalog.yaml`
Tệp `../credit-risk-data/04_feature_store/offline/catalog.yaml` hiện chỉ gồm 10 dòng liệt kê tên 6 domain cũ (`applprev`, `credit_bureau_a`, `credit_bureau_b`, `person`, `previous_application`, `static`) trỏ về `03_gold/feature_tables`. Hệ thống hiện tại **chưa có Feature Store thực thụ** (không có engine truy vấn Feature View thống nhất, không quản lý MDT, không hỗ trợ `as_of` join đa thực thể). Không được gán nhãn "Feature Store" cho một thư mục Parquet đơn lẻ (*Feature_Store.pdf*, Ch. 4–5).

### 10.2 So sánh 3 phương án Feature Management trên 9 tiêu chí

| Tiêu chí | PA1: Versioned Feature Tables (Parquet + DuckDB + Contract Catalog) | PA2: Feature Store tự xây tối giản (Custom Python SDK + Metadata SQLite/API) | PA3: Feature Store chuyên dụng (Feast hoặc Hopsworks) |
| :--- | :--- | :--- | :--- |
| **1. Nhu cầu thực tế** | **Vừa khít 100%:** Bài toán batch tĩnh, grain `case_id` duy nhất, không phục vụ online raw applicants. | Thừa tầng API/service vì offline batch chỉ cần DuckDB projection + `DATA_LOCK`. | **Quá thừa (Over-engineered):** Feast/Hopsworks sinh ra để đồng bộ Offline–Online Redis/DynamoDB và multi-entity `ASOF JOIN` streaming (*Ch. 4–5*). |
| **2. Khả năng tái sử dụng** | Cao: 9 nhóm tabular + `P2/E09` + `Silver@T0` extracts dùng chung cho cả Research & App qua `feature_profiles`. | Tương đương PA1 nhưng phải tự bảo trì lớp wrapper SDK. | Cao nhưng ép toàn bộ logic SQL/DuckDB/PyTorch hiện có viết lại theo DSL của Feast/Hopsworks. |
| **3. Versioning** | Chặt chẽ: `release_id` + `feature_profile` + `DATA_LOCK.json` + hash SHA-256 từng cột/contract. | Tốt nhưng phải tự viết registry & migration SQLite riêng. | Tự nhiên ở Hopsworks (`fg.version`), nhưng Feast local SQLite khá mong manh ở schema evolution. |
| **4. Lineage (Phả hệ)** | Đã có `feature_contract.py` (`source` $\rightarrow$ `derived_from` $\rightarrow$ `time_control` $\rightarrow$ `caution`). | Tự thiết kế thêm, dễ trùng lặp với `feature_contract.py`. | Tốt trên UI Hopsworks (cần Docker cụm lớn), kém nhẹ hơn với Feast thuần. |
| **5. Point-in-Time Correctness** | Kiểm soát chính xác theo 4 lớp PIT (kể cả integer month `P2` và slot-level `E08`) ngay trong SQL DuckDB. | Phải bọc lại đúng các hàm SQL DuckDB của PA1. | `ASOF JOIN` mặc định của Feast giả định `event_time` đơn điệu; **không biểu diễn trực tiếp được** logic `slot_repay >= T0` drop cả node D1+D2 của `E08` hay integer-month của `P2`. |
| **6. Training–Serving Consistency** | Đảm bảo thông qua **Feature Views + Model Bundle Manifest** (cùng MIT Feature Table + cùng MDT serialized). | Tương tự PA1 nếu đi kèm bundle manifest. | Tốt cho online Redis serving, nhưng không giải quyết bài toán What-If ODT hay non-ASCII `model_str` của dự án. |
| **7. Chi phí triển khai & bảo trì** | **Thấp nhất:** Tái sử dụng 90% mã nguồn `gold/feature_contract.py` & `pit1_completion.py`. | Trung bình–Cao: thêm codebase cần test & guard `G12`. | **Rất cao:** Cài đặt Feast/Hopsworks + Docker services trên Windows, phá cấu trúc test/guard hiện hữu. |
| **8. Tài nguyên máy tính (16 GB RAM)** | **Nhẹ (~0 MB nền):** DuckDB chỉ ăn RAM khi chạy truy vấn (1.0–1.5 GB), zero background daemon. | Nhẹ–Trung bình (~100–300 MB nếu chạy service). | **Nặng:** Hopsworks đòi cụm container vượt xa 16 GB RAM; Feast offline với Pandas dễ tràn RAM trên 188M dòng nếu không bọc DuckDB. |
| **9. Giá trị học thuật** | **Cao & Trung thực:** Giải trình rõ *vì sao không dùng Feature Store* dựa trên phân tích grain `case_id` và *Mục 4/5/15* của tài liệu giáo khoa (tránh *Cargo-Cult MLOps*). | Thấp: Tự chế một bản rút gọn không đạt chuẩn công nghiệp cũng không đạt tính tối giản. | Dễ bị hội đồng chất vấn là "nhồi nhét công nghệ" cho dữ liệu tĩnh 16 GB RAM. |

### 10.3 Khuyến nghị dứt khoát
**Chọn Phương án 1: Versioned Feature Tables (Parquet + DuckDB + Declarative Contract Catalog + `DATA_LOCK.json`).**  
Không sử dụng Feast/Hopsworks và không xây dựng Feature Store daemon tự chế. Khai tử tệp `04_feature_store/offline/catalog.yaml` cũ để tránh gây hiểu nhầm kiến trúc.

---

## 11. Kiến trúc Hỗ trợ Đa dạng Biểu diễn Dữ liệu (TASK 5)

Hệ thống phải hỗ trợ song song các họ mô hình khác nhau mà **không ép mọi mô hình dùng chung một bảng đặc trưng phẳng 2D**:

| Họ mô hình | Đầu vào & Cách xây dựng | Phần thuộc Feature Pipeline (F) | Phần thuộc Training Pipeline (T) | Nhất quán khi Inference (I) & Chống Leakage |
| :--- | :--- | :--- | :--- | :--- |
| **Tabular:** `LR`, `LightGBM`, `CatBoost`, `TabM` | Bảng phẳng theo `case_id` chọn từ `feature_profiles` (`comp_106`, `pit1_comp_124`, `w4_130` serving). | Tính MIT (`d01..d09`, `P2/E09` 28 cột, `E08_STATIC` đếm chuẩn). Bảo toàn kiểu gốc + NULL (không impute ở F). | **LGBM:** giữ `categorical_vocabulary` từ `TRAIN_FIT`. **CatBoost:** map `'v:'+val` / `'__MISSING__'`. **TabM:** `TabMPreprocessor` fit median + 16 PLE quantile edges chỉ trên `TRAIN_FIT`. **LR:** fit imputer/scaler/OHE trên `TRAIN_FIT`. | Re-apply `categorical_vocabulary` ngay sau khi đọc Parquet (vì Parquet làm mất category rỗng); tải `preprocessor_arrays.npz` (`TabM`) hoặc `scaler.json` (`LR`) từ Model Bundle; nạp LightGBM bằng `model_str`. |
| **Sequential:** `GRU (E06)`, `CoLES (E07)` | Chuỗi sự kiện bất đều (*ragged* `offsets + x(E, 16)`) tối đa `CAP=20` sự kiện từ `applprev_1` trước $T_0$. | Trích xuất SQL PIT `silver_t0_applprev` (lọc `creationdate < T0`, mask `currdebt`/`actualdpd` khi `dtlastpmt >= T0` hoặc unverified closure), lưu dạng ragged Parquet chưa z-score. | Fit chuẩn hóa (`log1p` + `mean/std` của `CONTINUOUS[:8]`) trên `TRAIN_FIT` (inner-train mỗi fold cho E06; `n_ev>=2` không dùng nhãn cho E07 CoLES). Xuất 5-fold OOF (`e06_gru_oof_logit`, `traj_delta`, `seq_std`) và `e07_coles_emb`. | Bắt buộc dùng `cap_sequences(k=20)` (OOD guard từ `lockbox/pipeline.py`) + scaler đã đóng băng + trung bình 5 model `state_dict` (`.pt`). Không dùng nhãn ở `E07`. |
| **Graph:** `HeteroEgoGNN (E08)` | Ego-graph 3 loại nút (`case` + `applprev` + `cba_contract`) cô lập từng `case_id`, join `credit_bureau_a_1` (D1) & `a_2` (D2). | Trích xuất `silver_t0_cba_contract` + `e08_static_8` theo 8-way DuckDB (`c_rep >= T0` drop cả node D1+D2; tháng D2 `< m0`), chưa scale, gắn `CASE_COLS` gốc. | Fit `case_transform` + child scalers trên `TRAIN_FIT`, chạy 5-fold OOF `HeteroEgoGNN` (khớp fold E06) + nhánh SSL che 25% thuộc tính (không nhãn), lưu `state_dict` & scaler JSON. | Bắt buộc dùng `lockbox_case_transform` xử lý unseen `employment_length` (OOD fix) và tính trên bảng nút PIT không nhãn trong subprocess RAM cô lập (`<= 1.9 GB`). |
| **Ensemble & Stacking:** `E05`, `E10` (`logit_stack`, `gated_lr`) | Kết hợp `logit(p)` của GBDT + TabM + GNN + cờ regime (`BOTH`, `ONLY_CBA`, `ONLY_PREV`, `NEITHER`). | **Không có bước nào ở F.** | Fit **chỉ trên `TRAIN_STOP`** (`logit_stack` với $\beta \ge 0$, `gated_lr` 20 tham số `C=0.3` z-score trên `TRAIN_STOP`), **bắt buộc qua cổng kiểm toán lệch không nhãn `E10`** (`PSI(TF->TS) <= 1.0`, `std_ratio <= 2.0`) để loại các chiều OOF embedding sụp phương sai (`e08_gnn_emb_0..3` có PSI 3.8–8.3). | Pipeline Inference tuần tự hóa qua subprocess (tạo prediction/embedding tầng 1 $\to$ giải phóng RAM $\to$ chạy meta-stacker từ tham số JSON tĩnh, không `.pkl`). |

**Phân biệt minh bạch 3 nhóm thực nghiệm trong toàn kiến trúc:**
1. **Nhóm Lịch sử (`Historical Pre-Remediation`):** `Champion A` (108 biến `05/10`), `V5 Clean` (134 biến `w4_rev1`), `E01–E10` trên `w4_rev1` (`ens_e10_gated_lr` VAL AUC 0.824173) và `Lockbox TEST` (`229.103` dòng, `DEC-FINAL-TEST-001`) $\rightarrow$ **Còn chứa 4 biến `R-P0-02` + 5 biến thuế dead**, giữ làm mốc tham chiếu đóng băng, **không thay đổi kết quả**.
2. **Nhóm Đang Phục vụ Ứng dụng (`Active Web Prototype`):** `WEB_PROTO_B_PLATT` (`Config B`, 130 biến từ `w4_rev1` trừ 4 biến `CONFIRMED4`, `promotion: NONE`), chạy trên FastAPI (`api/config.py`).
3. **Nhóm Hậu-Remediation (`PIT1 & Completion Frontier`):** `GREL_20261212_foundation_pit1` (`D126`, 126 cột), `GREL_20261223_foundation_pit1_completion` (124 cột) và bộ biến sạch `Comp106` (`106` cột bỏ `UNRESOLVED18`: `lr_106` 0.728777, `lgbm_106` 0.765428, `tabm_106` 0.768674, `blend_106` 0.770554 trong `DEC-EXP-023`; plus ghép thử Depth-2/E08 đạt 0.822074 trong `DEC-EXP-024`) $\rightarrow$ **Định hướng nền tảng cho dữ liệu sạch TO-BE**.

---

## 12. Gap Analysis & Danh mục Giữ lại / Thay đổi / Loại bỏ (TASK 6)

### 12.1 Bảng Gap Analysis chi tiết

| Thành phần hiện tại | Thành phần mục tiêu (TO-BE) | Giữ nguyên | Cần chỉnh sửa | Cần bổ sung | Ưu tiên | Lý do |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `01_bronze`, `02_silver` (`SREL_20261110_train_v2`) | Frozen Data Foundation (`Bronze` + `Silver` đóng băng) | Toàn bộ dữ liệu, manifest SHA-256, `split_map.py`, 314 silver tests | Đóng băng code lifecycle (chỉ chạy kiểm tra chỉ-đọc) | Bổ sung `Silver@T0` view contract chung | **P1** | Bảo toàn 243.4M bản ghi sạch và lineage 314 test PASS, tránh tốn RAM rebuild vô ích. |
| `src/credit_risk/mlops/{config.py, tracker.py}`, `05_artifacts/mlflow/` | Test-Isolated MLflow + No-Pickle Model Bundle Registry | `CreditRiskTracker` metric logging, cấu trúc `mlflow.db` local | Sửa `log_model`/`load_model` bỏ `cloudpickle`, dùng `log_artifacts` + `model_str` | **Fail-closed Test Guard** chặn pytest ghi vào DB chính + `bundle_manifest.json` SHA-256 | **P0** | Ngăn unit test làm phình/hỏng `mlflow.db` (đã tới 61 versions) và sửa lỗi đường dẫn `ĐA2` + chính sách zero-pickle. |
| `scripts/fast_check.py`, `tests/policy/test_repo_policies.py` | Static Trust Pyramid mở rộng cho FTI | Các guard `G12`, `G14`, `G15`, `G16`, `G6`, `G5a` | Cập nhật `G5A_REVIEWED_INVENTORY` khi đưa SQL PIT vào lớp chuẩn | Guard MLflow DB isolation + guard bundle manifest | **P0/P1** | Đảm bảo tái cấu trúc không làm sập hàng rào chống leakage/rò TEST. |
| `gold/{feature_wave*, pit_filter, feature_contract, pit1_completion}` | Cohort Feature Pipeline + `feature_profiles` Registry | Công thức SQL `wave1..4`, `pit1_completion`, `bureau_depth2_p2_e09` | Tách materialization khỏi ranh giới split (`TRAIN_FIT/STOP/VAL`); mở rộng `feature_contract` đa profile | **Source-Level PIT Policy Matrix** (4 lớp PIT) + DuckDB Virtual Feature Views | **P1** | Xóa bỏ tình trạng đổi tên Medallion thành FTI và hợp nhất `126/124/106/38/P2/E08`. |
| `03_gold/{analytical_marts, feature_tables}`, `04_feature_store/offline/catalog.yaml` | Lưu trữ hợp nhất & dọn bản sao dư thừa | `w4_rev1` & `pit1` còn dùng làm baseline tham chiếu | Đánh dấu deprecated / archive `analytical_marts` & `catalog.yaml` cũ | — | **P1** | Giải phóng dung lượng đĩa và tránh hiểu nhầm có Feature Store. |
| `models/` (`sequence_e06_e07`, `hetero_gnn_e08`, `tabm`, `e10`) & `lockbox/pipeline.py` | Tách rạch ròi F vs T vs I cho Đa biểu diễn | Kiến trúc model, OOF 5-fold, thuật toán `TabM`/`E08`/`E10` | Chuyển `query_pit_events` / `extract_cba` (unscaled) về F; đưa OOD guards (`lockbox_case_transform`, `cap_sequences`) vào Inference dùng chung | **Shared Subprocess Batch Inference Runner** ngoài đường `TEST` | **P2** | Loại bỏ trùng lặp code giữa Research và Lockbox, đảm bảo an toàn OOD & RAM `< 3.5 GB`. |
| `src/credit_risk/api/` & `frontend/` | Lightweight Decision Support Read-Mostly + Validated What-If | `WEB_PROTO_B_PLATT` (ở P0), 4-eyes SQLite `analyst_decisions.db`, CSR Credit History, Guardrails, toàn bộ UI | Giảm RAM projection `tbl_gold_validation` (chỉ nạp cột cần thiết); chỉ chuyển Serving model qua **Promotion DEC** | Tách kế hoạch xử lý `PIT-API-01` (`static_rejected_applications_9m`) có UI schema fallback | **P0 (Bảo toàn) / P2 (Nâng cấp)** | Bảo vệ `DI-02` `decision_packages`, không làm gãy `/benchmark`, `/cases` và khống chế RSS dưới 2.5 GB. |
| `replay/pipeline.py` + `monitoring/{dq, drift, performance}` | Consolidated Batch FTI Monitoring | Logic tính PSI/CSI, envelope calibration, controlled outcome release | Tách rời `Champion A` 108 biến và cô lập đường đọc `test.parquet` archive khỏi monitor active | Tham số hóa `DQ`/`Drift`/`Performance` theo `model_bundle_id` + `feature_profile` | **P1/P2** | Đưa hệ thống Monitoring thoát khỏi di sản `Champion A` 05/10 để giám sát đúng mô hình thực tế. |
| `orchestration/dags.py` + `airflow/` Docker Compose | CLI Orchestrator là chính; Airflow optional batch wrapper | `orchestration/{tasks.py, paths.py}`, DAGs simulation | Gỡ ràng buộc cứng `week_num`-only nếu cần điều phối cohort mới | Giao thức `BatchRunner CLI` không cần Docker cho tác vụ thường ngày | **P2** | Phù hợp máy Windows 16 GB RAM, tránh mất 4–8 GB RAM cho WSL2 + Docker khi train/score. |

### 12.2 Tóm tắt thành phần Giữ lại / Thay đổi / Loại bỏ

- **Giữ nguyên (Keep):** `01_bronze`, `02_silver` (`SREL_20261110_train_v2`), toàn bộ kết quả thực nghiệm & Lockbox lịch sử, cơ chế 4-eyes Maker–Checker (`analyst_decisions.db`), CSR Credit History, hệ thống static guard `scripts/fast_check.py`, và **hiện trạng Serving `WEB_PROTO_B_PLATT` ở P0**.
- **Chỉnh sửa / Nâng cấp (Modify):** `mlops/config.py` + `mlops/tracker.py` (cô lập test DB, bỏ `cloudpickle`, dùng bundle SHA-256 + `model_str`); `gold/feature_contract.py` (hỗ trợ đa `feature_profiles` & 4 lớp PIT); tách trích xuất SQL của `sequence_e06_e07.py`/`hetero_gnn_e08.py` khỏi MDT; chuẩn hóa `monitoring/` nhận cấu hình động theo model; tái sử dụng OOD patches từ `lockbox/pipeline.py`.
- **Loại bỏ / Đóng băng di sản (Deprecate / Remove):** Loại bỏ `04_feature_store/offline/catalog.yaml` (gây hiểu nhầm Feature Store); đánh dấu *deprecated/archive* luồng `replay/pipeline.py` 108 biến cũ sau khi `monitoring/` chuyển sang Feature Tables mới; dọn `03_gold/analytical_marts` & `feature_tables` đời đầu; **không** đưa `PyTorch/GNN` vào FastAPI và **không** dùng Airflow làm orchestrator cho Research/Training.

---

## 13. Kế hoạch Chuyển đổi theo Từng Giai đoạn (P0 / P1 / P2)

> **Quy tắc kiểm soát:** Mỗi giai đoạn chỉ thực thi ở Phase 2+ sau khi có **Human Approval (`DEC`)**, tuân thủ `fast_check.py` và `fast_verify.py`, và **tuyệt đối không chạm `TEST` hay làm gãy API hiện hành**.

### Giai đoạn P0 — Vệ sinh Quản trị, Cô lập MLflow & Chuẩn hóa Model Bundle (Bắt buộc trước mọi thay đổi)
- **Mục tiêu:** Chặn test làm bẩn MLflow DB, chuẩn hóa quy cách Model Bundle không pickle (`model_str` + `bundle_manifest.json`), bảo toàn nguyên trạng Serving & `DI-02`.
- **Hành động cụ thể:**
  1. Thêm Fail-Closed Test Guard vào `MLflowConfig` (chặn ghi vào `05_artifacts/mlflow/mlflow.db` khi `PYTEST_CURRENT_TEST` bật); tách `mlflow_legacy_61v.db` (lưu trữ tham khảo) nếu Human duyệt.
  2. Bổ sung phương thức `log_model_bundle()` / `load_model_bundle()` vào `CreditRiskTracker` dùng `log_artifacts` + `bundle_manifest.json` (SHA-256), bỏ phụ thuộc `cloudpickle` và `model_file=`.
  3. Khóa cam kết bảo toàn API hiện tại (`WEB_PROTO_B_PLATT`, `decision_packages`, `tbl_dual_validation`).
- **Tiêu chí nghiệm thu & Kiểm thử:**
  - Chạy `pytest tests/unit/test_challenger_training.py tests/unit/api/` PASS 100%, kiểm tra SHA-256 và timestamp của `05_artifacts/mlflow/mlflow.db` **không thay đổi** sau khi chạy test.
  - `python scripts/fast_check.py` đạt exit code `0`.

### Giai đoạn P1 — Hợp nhất Feature Pipeline Độc lập Split & Đa Profile (Xương sống FTI)
- **Mục tiêu:** Xóa bỏ tình trạng Medallion gắn cứng split Training, hợp nhất `Comp106` / `pit1_comp_124` / `P2` / `Silver@T0`, kiểm soát RAM.
- **Hành động cụ thể:**
  1. Hiện thực **Source-Level PIT Policy Matrix** (4 lớp PIT) + **Feature Profile Registry (`feature_profiles/`)** trong `src/credit_risk/gold/` (giữ nguyên vùng quét `G5a` và cập nhật inventory hợp lệ).
  2. Triển khai vật chất hóa **Cohort Feature Tables** (không cắt thư mục theo `TRAIN_FIT/STOP/VAL`) + lớp **DuckDB Virtual Feature Views** nối `split_map` lúc Training/Inference.
  3. Chuyển các hàm trích xuất PIT thô (`silver_t0_applprev`, `silver_t0_cba_contract`) ra khỏi `models/` vào Feature Pipeline, đồng thời đưa OOD transforms (`lockbox_case_transform`, `cap_sequences`) vào lớp Inference dùng chung.
  4. Dọn/đóng băng `04_feature_store/offline/catalog.yaml` và các tệp `03_gold/analytical_marts` dư thừa (chỉ khi có backup/phê duyệt).
- **Tiêu chí nghiệm thu & Kiểm thử:**
  - Kiểm thử đối chiếu 1:1 giá trị đặc trưng trên `Comp106` (`106` cột) và `P2/E09` (`28` cột) qua Virtual Feature View khớp tuyệt đối với đầu ra `pit1_completion.py` cũ (`diff == 0`).
  - `python scripts/fast_verify.py --scope gold` PASS; peak RSS khi materialize từng group $\le 2.5\text{ GB}$.

### Giai đoạn P2 — Hợp nhất Batch Inference Đa Biểu diễn, Monitoring Mới & Nâng cấp Serving (Nếu có `DEC`)
- **Mục tiêu:** Đưa Inference Pipeline tách subprocess thành chuẩn chung cho cả Research & Application, chuyển Monitoring sang mô hình active, giải quyết `PIT-API-01` nếu được phê duyệt.
- **Hành động cụ thể:**
  1. Xây dựng `BatchInferenceRunner` (áp dụng kiến trúc 4 subprocess cô lập RAM của `lockbox/pipeline.py` nhưng chỉ đọc `VALIDATION` / cohort hợp lệ) tạo `Prediction & Explanation Store` cho cả Tabular lẫn Sequence/Graph/Stacking.
  2. Nâng cấp `monitoring/{data_quality, drift, performance}` nhận `model_bundle_id` + `feature_profile` (tách hoàn toàn khỏi `Champion A` 108 biến cũ).
  3. Tối ưu projection RAM trong `api/repository.py` (`tbl_gold_validation` chỉ nạp cột phục vụ); triển khai phương án xử lý `PIT-API-01` (`static_rejected_applications_9m`) và xem xét promotion mô hình `Comp106` / ứng viên mới **nếu và chỉ nếu** `TASK 05` + thực nghiệm bổ sung có `DEC` phê duyệt.
- **Tiêu chí nghiệm thu & Kiểm thử:**
  - Test parity Online PD vs Batch Prediction Store $\le 10^{-6}$ trên 100% mẫu kiểm tra; `fast_verify --scope api` chạy không vượt ngưỡng RSS (`< 2.5 GB`); `fast_check.py` exit `0`.

---

## 14. Rủi ro và Giới hạn

1. **Giới hạn dữ liệu (Không thể giải bằng kiến trúc):** Tập dữ liệu Home Credit 2024 thiếu *availability timestamp* thật cho các biến `static_0` / `bureau` (`limits I1–I7`, `R-P0-02`) và thiếu *ngày thực hiện vỡ nợ thực tế* cho bài toán Label Lag. Kiến trúc FTI giúp **minh bạch hóa và cách ly** các rủi ro này qua `Feature Profiles` (`Comp106`) và `caution flags`, nhưng không thể biến dữ liệu thiếu timestamp thành dữ liệu chuẩn PIT tuyệt đối.
2. **Giới hạn cần thực nghiệm bổ sung ở Phase 2:**
   - Mức *optimistic bias* thực tế của việc dùng `TRAIN_STOP` cho nhiều bước (early stopping + Platt + `GatedLR` + conformal/threshold).
   - Lợi ích thực khi đồng bộ hóa đầu vào `Comp106` với `P2/E09` và `E08` (do `DEC-EXP-024` vừa qua tái sử dụng đầu ra `E08`/`P2` tính trên nền `w4_rev1`).
   - Chiến lược căn chỉnh embedding OOF 5-fold (`E08`/`E06`) thay vì chỉ lọc bỏ cột bị collapse phương sai.
3. **Giới hạn phần cứng 16 GB RAM Windows:** Mọi pipeline nặng (`P2/E09` trên 188.3M dòng, `TabM`, `E08 GNN`) bắt buộc phải duy trì kỷ luật **tách subprocess cô lập bộ nhớ** và DuckDB spill ra ổ đĩa (`memory_limit <= 2GB`).

---

## 15. Các Quyết định cần Người dùng (Human) Phê duyệt trước khi sang Phase 2

- [ ] **Q1 (Kiến trúc dữ liệu):** Chấp thuận **Phương án A tinh gọn** — giữ đóng băng `01_bronze` & `02_silver` (`SREL_20261110_train_v2`), chuyển tầng Feature sang **Cohort Feature Tables (độc lập split) + DuckDB Feature Views**, và đóng băng/lưu trữ bản Gold trùng lặp (`analytical_marts`, `04_feature_store/offline/catalog.yaml`).
- [ ] **Q2 (Feature Store):** Chốt chọn **PA1 — Versioned Feature Tables** (Parquet + DuckDB + Contract Catalog + `DATA_LOCK.json`), từ chối Feast/Hopsworks và không xây dựng Feature Store server riêng.
- [ ] **Q3 (Phân tách Research vs Application):** Chấp thuận không ép các mô hình đa biểu diễn (`TabM`, `GRU`, `HeteroEgoGNN`, `GatedLRStacker`) chạy What-If/SHAP trực tuyến trên FastAPI; Application Serving phải vượt qua đủ **6 Tiêu chí Eligibility** và giữ nguyên `WEB_PROTO_B_PLATT` trong P0.
- [ ] **Q4 (MLflow DB Cleanup):** Cho phép chuyển `05_artifacts/mlflow/mlflow.db` hiện tại (61 versions có lẫn synthetic tests) sang tệp lưu trữ `mlflow_legacy.db` sau khi triển khai **Fail-Closed Test Guard** ở P0.
- [ ] **Q5 (Airflow Scope):** Chốt giữ Airflow 3.1.8 ở trạng thái đóng băng/tùy chọn (chỉ gọi batch CLI cho Scoring/Monitoring nếu demo yêu cầu), dùng Python CLI Orchestrator nhẹ cho các luồng FTI chính trên máy Windows 16 GB RAM.
- [ ] **Q6 (Thứ tự ưu tiên triển khai):** Phê duyệt phạm vi cụ thể để khởi động **P0** (chỉ vệ sinh MLflow + Model Bundle + Test Guard, **không** đụng API serving, **không** chạy lại model hay chạm `TEST`).
