# Implementation Plan: `DEC-EXP-028` — Multi-Representation Credit Risk Modeling trên nền PIT Policy V2 & Batch FTI Feature Store

- **Ngày lập:** 2027-01-01 | **Deadline mục tiêu:** 2027-01-04 (còn ~2.5 ngày làm việc thực tế)
- **Trạng thái:** **PLAN ONLY** (`PROPOSED` — chưa viết production code, chưa huấn luyện, chưa sửa release lịch sử)
- **Nhãn quản trị bắt buộc:** `POST-LOCKBOX EXPLORATORY` | `pit_certification: NONE` | `promotion: NONE` | `serving_change: NONE` | `test_rows: 0`
- **Ứng viên Application giữ nguyên:** **`E27-D` (199 biến, `VAL ROC-AUC = 0.824377`, What-If `0.000%` vi phạm)** — `DEC-EXP-028` là nhánh **Research Exploration** đánh giá giá trị của đa biểu diễn (Tabular, Sequence, Set, Graph) và kết hợp mô hình; không tự động thay thế serving.

---

## 1. Gap Analysis: Code, Artifact & Hạn Chế Lịch Sử (`E01–E10`, `FREL`/`EREL`)

### 1.1. Kiểm toán tương thích `FREL_20261229_p1_3` & `EREL_20261229_p1_4` với PIT Policy V2

| Artifact / Module hiện có | Thực tế trong code/dữ liệu | Tương thích PIT V2? | Quyết định cho `DEC-EXP-028` |
| :--- | :--- | :---: | :--- |
| `data/kaggle_packages/dec_exp_027_pit_v2/X_*_exp027.parquet` (`293` cột, `test_rows=0`) | Đã materialize chuẩn PIT V2 (`+14d`, `< M0`, DOB guard, shared ODT, `12/12` SHA-256 verified, `R56` remediated). | **100% TƯƠNG THÍCH** | **TÁI SỬ DỤNG TRỰC TIẾP** làm Tabular Feature Group cho `E28-A`, `E28-B`, `case_anchor` và frozen baseline `E27-D` / `E27-D-RES`. |
| `EREL_20261229_p1_4/applprev_t0.parquet` (`sequence_extract.py`) | Hardcode `creationdate_885D < T0` (`offset=0d`) và `post_t0` theo `>= T0`. Đo thực tế trên `TRAIN_FIT`: mất **42,886 sự kiện** và **2,942 hồ sơ** có lịch sử so với `+14d` (`3,121,036` vs `3,163,922`). | **KHÔNG TƯƠNG THÍCH** | **KHÔNG dùng lại `EREL_20261229_p1_4`**. Giữ bất biến release cũ; phát hành mới `EREL_20270102_pit_v2/seq_applprev_pit_v2.parquet` dùng helper `pit_policy.py` V2 (`+14d`). |
| `EREL_20261229_p1_4/cba_contract_t0.parquet` (`depth2_e08.py`) | 3 xung đột nghiêm trọng: (1) dùng `offset=0d` (`a_start/c_start/c_rep < T0`); (2) **trộn lẫn Active (`2.32M`) + Closed (`5.37M`, nhóm `RES-G3` có `PSI > 3.5` do đứt gãy `2019-05`)**; (3) đã nén sẵn Depth-2 thành scalar (chỉ là 1-hop star) và bỏ qua `credit_bureau_b_1/2`. | **KHÔNG TƯƠNG THÍCH** | **KHÔNG dùng lại `EREL_20261229_p1_4`**. Phát hành mới `EREL_20270102_pit_v2` tách sạch Active (`set_bureau_contracts_active_pit_v2`) + Depth-2 monthly (`seq_cba2_active_monthly_pit_v2` & `graph_payment_months_active_pit_v2`). |
| `src/credit_risk/models/tabm.py` (`E04`) | `TabMPreprocessor` (JSON+NPZ, no pickle), `PiecewiseLinearEmbedding` (fp32 an toàn dưới AMP), `TabMModel` (`k=16`, Rademacher adapter), `tabm_bce_loss`, `predict_proba_tabm`. Chạy T4 3 seeds chỉ ~0.31 GB VRAM! | **TÁI SỬ DỤNG 95%** | Tái sử dụng trực tiếp `TabMPreprocessor` & `TabMModel`; chỉ đổi lưu weights từ `torch.save` (`.pt` có pickle nội bộ) sang **`.npz` (`allow_pickle=False`)** để đảm bảo 0-pickle tuyệt đối. |
| `src/credit_risk/models/sequence_e06_e07.py` (`E06/E07`) | **3 hạn chế cần khắc phục:** (1) `models/` tự viết SQL DuckDB đọc thẳng raw/silver (vi phạm ranh giới FTI); (2) chỉ đọc `applprev_1`, không có chuỗi hành vi thanh toán Bureau; (3) dùng `StratifiedKFold(5)` ngẫu nhiên → **temporal look-ahead trong OOF**. | **TÁI SỬ DỤNG MỘT PHẦN** | Tái sử dụng `packed_outputs`, `gather_last`, `_length_bucketed_batches`; **xóa hoàn toàn SQL khỏi `models/`**, nâng cấp thành Dual-Stream GRU đọc từ `EREL_20270102_pit_v2` + **Expanding-Window Temporal OOF**. |
| `src/credit_risk/models/hetero_gnn_e08.py` (`E08`) | **4 hạn chế cần khắc phục:** (1) trộn SQL vào `models/`; (2) chỉ là 1-hop star (`PaymentMonth` bị nén tĩnh); (3) OOF dùng `StratifiedKFold` ngẫu nhiên; (4) xuất `e08_gnn_emb_0..3` và `cross_cos_sim` trung bình qua 5 fold gây **skew `PSI = 3.8–8.3` (`E10`)** do bất định xoay không gian ẩn. | **TÁI SỬ DỤNG MỘT PHẦN** | Tái sử dụng `finite_masked_softmax` (B3) và `masked_mean_max`; nâng cấp lên **Hierarchical 2-Hop HeteroEgoGNN**, **cấm xuất trung bình latent embeddings giữa các fold/seed** (chỉ dùng scalar OOF log-odds). |
| `src/credit_risk/models/ensemble.py` (`E05/E03`) & `e10_skew_fix_and_routing.py` (`E10`) | `MultiFamilyEnsemble` (`logit_stack` $\beta \ge 0$, JSON-only) rất tốt; nhưng `E05/E08/E10` đều **fit stack trực tiếp trên `TRAIN_STOP`** (trùng tập early-stopping của GBDT → `beta_gbdt` bị thiên lệch lên `0.855`). | **TÁI SỬ DỤNG 90%** | Tái sử dụng `MultiFamilyEnsemble` & `fit_logit_betas`, nhưng **fit trọng số stacking trên Expanding-Window Temporal OOF (`549,154` dòng trong `TRAIN_FIT`)**, chỉ giữ `TRAIN_STOP` cho early-stopping + Platt cuối + đối chứng sensitivity. |
| `src/credit_risk/features/transforms.py` (`P1.4C`) | Có sẵn `RaggedSequenceView`, `cap_last_k`, `lockbox_case_transform` (G12-clean). | **TÁI SỬ DỤNG 100%** | Tái sử dụng và mở rộng nhẹ cho CSR ragged batching. |

> [!IMPORTANT]
> **Phát hiện thực nghiệm nền tảng từ kiểm toán Silver/PIT V2 (`TRAIN_FIT = 828,906` hồ sơ):**
> - `applprev_1` (`< T0+14d`): `641,397` hồ sơ (`77.38%`), `3,163,922` sự kiện, `p50=4`, `p95=14`, `p99=20`, **`max=20`** → `K_MAX_PREV = 20` đạt **`0%` truncation**.
> - `credit_bureau_a_1` Active (`< T0+14d`): `718,019` hồ sơ (`86.62%`), `1,407,081` hợp đồng, `p95=4`, **`p99=5`**, `max=98` → `K_MAX_CONTRACT = 16` phủ **`> 99.9%`** hợp đồng Active.
> - `credit_bureau_b_1` (`< T0+14d`): `14,472` hồ sơ (`1.75%`), `31,944` hợp đồng, `max=14`.
> - `credit_bureau_a_2` Active (`< M0`): `666,568` hồ sơ (`80.42%`), `13,047,083` dòng `(case_id, m_ago <= 24)` (~`90 MB` parquet) và `14,129,999` dòng `(case_id, num_group1, m_ago <= 12)` (~`55–70 MB` parquet) trên `1,350,857` hợp đồng.

---

## 2. Kiến Trúc Batch FTI Multi-Representation Feature Store (Theo *Feature Store.pdf*)

Mở rộng trực tiếp kiến trúc **Batch FTI** trên **DuckDB + Parquet** (tuyệt đối không thêm Feast/Redis/PyG-server/Neo4j), giữ ranh giới nghiêm ngặt **Feature Pipeline (`MIT` — Model-Independent) ≠ Training Pipeline (`MDT` — Model-Dependent)** và khóa tĩnh **G12 / G15 / G16**:

```mermaid
flowchart LR
    subgraph Sources["Frozen Bronze/Silver (Read-Only, DATA_LOCK)"]
        S1["base + static_0 + static_cb_0 + person_1"]
        S2["applprev_1"]
        S3["credit_bureau_a_1/2 + b_1/2"]
    end

    subgraph FP["Feature Pipeline — src/credit_risk/features/ (DuckDB + PIT V2 + DQ + MIT)"]
        FG1["Tabular FG (Reused)<br/>DEC-EXP-027 X_*_exp027.parquet<br/>199 App + 54 Res"]
        FG2["Sequence FGs (EREL_20270102_pit_v2)<br/>1. seq_applprev_pit_v2<br/>2. seq_cba2_active_monthly_pit_v2"]
        FG3["Set FG (EREL_20270102_pit_v2)<br/>3. set_bureau_contracts_active_pit_v2"]
        FG4["Graph Node/Edge FG (EREL_20270102_pit_v2)<br/>4. graph_payment_months_active_pit_v2<br/>+ Reuses FG1/FG2/FG3 as Node Tables"]
        REG["Feature Registry V2 + Representation Contracts<br/>(SHA-256, PIT/DQ/Drift Gates, extract_manifest_v2.json)"]
    end

    subgraph TP["Training Pipeline — src/credit_risk/models/multi_rep/ (MDT: Scalers, PLE, Padding, Masking, CSR Batching)"]
        M1["Tabular Models<br/>E28-A (LR) · E28-B (TabM+PLE)<br/>Frozen E27-D / E27-D-RES"]
        M2["Sequence Model<br/>E28-C (Dual-Stream GRU)"]
        M3["Set Model<br/>E28-D (Attention-DeepSets)"]
        M4["Graph Model<br/>E28-E (2-Hop HeteroEgoGNN)"]
        M5["Meta-Learner<br/>E28-F (Temporal OOF Logit Stack)"]
    end

    S1 & S2 & S3 --> FG1 & FG2 & FG3 & FG4
    FG1 & FG2 & FG3 & FG4 --> REG
    FG1 --> M1
    FG1 & FG2 --> M2
    FG1 & FG3 --> M3
    FG1 & FG2 & FG3 & FG4 --> M4
    M1 & M2 & M3 & M4 --> M5
```

### 2.1. Quy tắc phân tách trách nhiệm (FTI + Jim Dowling)
1. **Feature Pipeline (`src/credit_risk/features/`):**
   - Duy nhất tầng này được đọc Bronze/Silver qua `build_feature_source_view` (`DATA_LOCK.json` + `pinned_case_split_map.parquet`, `test_rows = 0`).
   - Thực thi **100% logic PIT Policy V2** (`+14d` chỉ trên cột đã kiểm chứng, `birth_259D` cố định `0d` + chặn `< t0_date`, Depth-2 `< M0`, `DynamicSnapshotControl` tách `S1 Active` khỏi `S2/S3 Closed`, giữ nguyên `HARD_BLOCKED`: `CONFIRMED4`, `TAX5`, `other_1`).
   - Lưu trữ **raw/semantic values (MIT)** — **KHÔNG** fit scaler, **KHÔNG** z-score, **KHÔNG** median-impute, **KHÔNG** padding, **KHÔNG** chứa cột nhãn `target` (kiểm bằng `assert_no_forbidden_label_columns_in_parquet`).
   - Phát hành vào thư mục versioned bất biến riêng: `../credit-risk-data/02_features/representation_extracts/EREL_20270102_pit_v2/` kèm `extract_manifest_v2.json` (khóa SHA-256 từng bảng + `pit_policy_v2_hash` + `source_lock_sha256` + `split_map_sha256`).
2. **Training Pipeline (`src/credit_risk/models/multi_rep/` & Kaggle GPU Runner):**
   - **CẤM** import `duckdb` hay truy vấn Bronze/Silver trực tiếp (được bảo vệ bởi `G12` & `G16`).
   - Chỉ đọc từ **Representation Feature Views / Cached Package** đã xác minh SHA-256.
   - Thực thi toàn bộ **MDT** (*fitted CHỈ trên `TRAIN_FIT` hoặc `inner_train` của mỗi Temporal OOF fold*): `log1p`, quantile PLE edges, median imputation + MNAR missing flags, z-score scaling, CSR ragged indexing, truncation, dynamic per-batch padding & attention masking.

---

## 3. Thiết Kế Chi Tiết 4 Biểu Diễn Dữ Liệu (Data Representation Contract)

### 3.1. Bảng tổng hợp 4 Feature Groups trong `EREL_20270102_pit_v2` (+ Tabular `DEC-EXP-027`)

| Representation | Feature Group / Parquet | Grain & Primary Key | Quy tắc PIT V2 | Ordering / Truncation / Missing History |
| :--- | :--- | :--- | :--- | :--- |
| **Tabular** | `X_{split}_exp027.parquet` *(tái sử dụng 100%)* | `(case_id)` | PIT V2 (`+14d`, `< M0`, DOB `0d`, shared ODT) | `199` biến `E27-D` (`186` float32 + `13` cat); `case_anchor` (`16` cột lõi cho Neural context). |
| **Sequence 1 (Internal App)** | `seq_applprev_pit_v2.parquet` | `(case_id, event_idx)` từ `(case_id, num_group1)` | `creationdate_885D < T0+14d`; 4 cột ngày trạng thái/dư nợ (`approval`, `activated`, `dtlastpmt*`) mask theo `< T0+14d`; không suy ra thứ tự từ `num_group1`. | Sắp xếp tăng dần `(creationdate_885D ASC, num_group1 ASC)`; giữ `K_MAX = 20` gần `T0` nhất (**`0%` truncation**); `n_ev = 0` → cờ `has_applprev = 0`, mask toàn 0 (không tạo bước giả). |
| **Sequence 2 (Bureau Monthly)** | `seq_cba2_active_monthly_pit_v2.parquet` | `(case_id, m_ago)` với `m_ago ∈ [1..24]` | `cba2` Active `< M0` (`pmts_year_1139T*12 + pmts_month_158T < m0`); tuyệt đối không dịch `+14d` và không trộn Closed `RES-G3`. | Sắp xếp tăng dần theo thời gian thực (`m_ago DESC`, từ tháng cũ → gần `T0` nhất); `L_MAX = 24` tháng (phủ `89%` case-months); thêm `log1p(delta_months)` & `m_ago` time encoding; `n_m = 0` → cờ `has_bureau_seq = 0`. |
| **Set (Active Contracts)** | `set_bureau_contracts_active_pit_v2.parquet` | `(case_id, contract_uid)` = `(case_id, source_bureau, num_group1)` | `cba1` Active (`dateofcredstart_739D < T0+14d`) `FULL OUTER JOIN` `cba2` Active (`< M0`) theo `(case_id, num_group1)`; bổ sung `cbb1` (`contractdate_551D < T0+14d`) + `cbb2` (`< M0`) với cờ `is_bureau_b`. **Tách riêng Closed (`RES-G3`) sang file Optional cho Track R.** | **Không có thứ tự nội tại** (permutation-invariant); cap `K_MAX = 16` theo thứ tự ưu tiên xác định `(has_overdue DESC, exposure DESC, min_m_ago ASC, contract_uid ASC)` (phủ **`> 99.9%`** hợp đồng Active vì `p99 = 5`), lưu cờ `set_capped`; `K = 0` → `has_contracts = 0`. |
| **Graph (2-Hop Ego-Graph)** | `graph_payment_months_active_pit_v2.parquet` + 3 bảng trên | Nodes: `Case(case_id)`, `PrevApp(case_id, event_idx)`, `BureauContract(case_id, contract_uid)`, `PaymentMonth(case_id, contract_uid, m_ago)` | Kế thừa 100% PIT V2 từ 3 bảng trên; `PaymentMonth` lọc `cba2` Active `< M0`, `m_ago ∈ [1..12]`. | **KHÔNG giả định `case_id == client_id`**, **0 cạnh giả xuyên `case_id`** (vì dữ liệu Home Credit 2024 ẩn danh không có khóa `client_id` liên kết giữa các hồ sơ). Đồ thị hợp lệ theo khóa ngoại thực tế: `Case ↔ PrevApp`, `Case ↔ BureauContract ↔ PaymentMonth`. |

### 3.2. Đặc trưng thô cấp phần tử (MIT) & Time Encoding (MDT)
- **`seq_applprev_pit_v2` (`18` cột thô → `20` đặc trưng sau MDT):**
  - Thời gian (3): `days_before_t0_eff` (`DATEDIFF(creationdate, T0+14d) >= 1`), `inter_event_days` (tính theo hiệu 2 `creationdate` liên tiếp), `is_first_event`.
  - Số tiền & kỳ hạn (4): `credamount_590A`, `annuity_853A`, `mainoccupationinc_437A`, `tenor_203L` (+ cờ quan sát MNAR).
  - Trạng thái & nợ PIT-clean (9): `is_approved_pit`, `is_activated_pit`, `status_declined`, `status_closed_pit`, `status_closure_unverified`, `status_active_pit`, `status_tender`, `has_valid_debt_obs`, `currdebt_pit`, `actualdpd_pit`, `maxdpdtolerance_pit`.
- **`seq_cba2_active_monthly_pit_v2` (`10` cột thô theo mỗi tháng `m_ago`):**
  - `m_ago` (`1..24`), `delta_m_since_prev_obs`, `n_contracts_reported`, `dpd_max`, `dpd_mean`, `dpd_gt0_share`, `dpd_gt30_flag`, `overdue_sum`, `overdue_max`, `dpd_diff_vs_prev_month` (tính trong MDT).
- **`set_bureau_contracts_active_pit_v2` (`18` cột thô mỗi hợp đồng Active):**
  - `is_bureau_b`, `days_since_start_t0d`, `days_to_end_t0d`, `exposure` (`MAX(totalamount, credlmt)`), `outstanding_debt`, `d1_overdue_debt`, `monthly_instalment`, `utilization_ratio`, `d1_dpdmax`, `d1_num_overdue_instls`, `has_d1_obs`, `has_d2_obs`, `d2_pit_months`, `d2_min_m_ago`, `d2_max_dpd`, `d2_max_dpd_6m`, `d2_max_overdue`, `d2_dpd_gt0_share`.
- **`graph_payment_months_active_pit_v2` (`5` cột thô mỗi nút `PaymentMonth`, `m_ago ∈ [1..12]`):**
  - `m_ago`, `pmts_dpd_1073P`, `pmts_overdue_1140A`, `is_dpd_gt0`, `is_overdue_gt0` (nối về nút cha `BureauContract` qua `(case_id, contract_uid)`).
- **`case_anchor` (`16` đặc trưng lõi từ Tabular `E27-D`):**
  - 10 số cơ bản (`requested_credit_amount`, `requested_annuity`, `main_monthly_income`, `applicant_age`, `debt_service_ratio`, `credit_to_income_ratio`, `net_income_after_req_annuity`, `implied_repay_multiple`, `static_pmtnum_254L`, `bureau_total_queries`) + 6 cờ quan sát/độ bậc (`obs_*`, `log1p(k_prev)`, `log1p(k_contract)`, `log1p(k_monthly)`). *Giữ nhỏ gọn để nhánh Sequence/Set/Graph không bị thống trị bởi 199 biến tabular khi đánh giá Representation-level.*

---

## 4. Kiến Trúc Chi Tiết Các Mô Hình (`E28-A` → `E28-F`)

Mọi mô hình Neural đều chạy với `AMP (fp16)` trên Kaggle GPU T4/P100 (trừ `PLE` và `masked_softmax` bắt buộc `fp32`), `AdamW`, cosine LR decay, gradient clipping `1.0`, early stopping trên `TRAIN_STOP` (hoặc `inner_val` trong Temporal OOF) theo `LogLoss`, lưu weights **100% Zero-Pickle (`.npz` `allow_pickle=False` + JSON)**.

| ID | Mô hình | Biểu diễn đầu vào | Kiến trúc & Siêu tham số chốt | Cơ chế chống lỗi & Zero-Pickle |
| :--- | :--- | :--- | :--- | :--- |
| **`E27-D`** *(Baseline)* | **LightGBM + Platt** *(FROZEN)* | Tabular 199 (`E27-D`) | **KHÔNG train lại baseline** (`VAL AUC = 0.824377`). Chỉ chạy 3 phụ-fit Temporal OOF nhẹ nội bộ `TRAIN_FIT` để sinh OOF sạch cho `E28-F`. | Đã xác minh tại `results/dec_exp_027_outputs/models/E27-D/bundle/`. |
| **`E27-D-RES`** *(Ref)* | **LightGBM + Platt** *(FROZEN)* | Tabular 253 (`E27-D-RES`) | **KHÔNG train lại** (`VAL AUC = 0.835711`, Research reference). | Đã xác minh tại `results/dec_exp_027_outputs/models/E27-D-RES/bundle/`. |
| **`E28-A`** | **Logistic Regression (L2 + Spline/Winsorized)** | Tabular 199 (`E27-D`, ident. matrix) | `MedianImputer + MissingFlags (MNAR) + Yeo-Johnson/SignedLog1p + StandardScaler + OneHotEncoder(vocab)` fitted trên `TRAIN_FIT`; `LogisticRegression(solver="lbfgs", C ∈ {0.01, 0.1, 1.0})` chọn `C` trên Temporal OOF LogLoss; Platt calibration trên `TRAIN_STOP`. | Lưu `coef_`, `intercept_`, `scaler_mean/std`, `medians`, `vocab` vào JSON + `.npz` (`allow_pickle=False`). |
| **`E28-B`** | **TabM-mini + PLE** *(Gorishniy et al., ICLR 2025)* | Tabular 199 (`E27-D`, ident. matrix) | Tái sử dụng `tabm.py`: `k = 16` Rademacher adapters, `PLE (n_bins=16, d_emb=4, fp32)`, `3` MLP blocks (`d_hidden=256`, `LayerNorm`, `SiLU`, `dropout=0.15`), `tabm_bce_loss` (per-head BCE), `batch_size=2048`, `max_epochs=25`, `patience=5`, **3 seeds `[42, 43, 44]`** + Platt. | Lưu `TabMPreprocessor` (JSON+NPZ) + weights `.npz` (`allow_pickle=False`). |
| **`E28-C`** | **Dual-Stream Time-Aware GRU** | Sequence 1 (`applprev_1` `L≤20`) + Sequence 2 (`cba2_monthly` `L≤24`) + `case_anchor` | Hai bộ mã hóa độc lập: `Stream 1`: `Linear(20→64)+LN+SiLU` → `2-layer GRU(64)` + **Recency-Weighted Attention Pooling** (có `delta_t` time encoding); `Stream 2`: `Linear(11→64)+LN+SiLU` → `2-layer GRU(64)` + Attention Pooling. Missing-stream gate: học vector `h_missing` riêng khi `L_stream == 0` (không bao giờ nhân padding vào trạng thái ẩn nhờ `pack_padded_sequence`). Fusion MLP `cat([h_case, h_prev, h_bureau, flags]) → logit_joint` + auxiliary losses (`0.2*BCE_prev + 0.2*BCE_bureau` chỉ tính trên mẫu có chuỗi). | CSR ragged storage; dynamic length-bucketed batching (`bs=2048`, `epochs=12`, `patience=4`). Xuất **CHỈ scalar logits** (`joint`, `prev`, `bureau`) cho `E28-F`. |
| **`E28-D`** | **Permutation-Invariant Attention-DeepSets** | Set (`set_bureau_contracts_active_pit_v2`, `K≤16`) + `case_anchor` | **DeepSets + Induced Attention Pooling (PMA/ISAB-lite):** Element encoder $\phi(x_{ij}, h_{\text{case}})$ (`Linear→LN→GELU→Linear`, `d=64`) áp dụng equivariant trên từng hợp đồng; tổng hợp bất biến hoán vị bằng `[MaskedMean, MaskedMax, 2-Head FiniteMaskedAttentionPool]` (3 vector `64-d` → `192-d`); decoder $\rho([h_{\text{case}}, \text{pool}, \text{has\_set}, \log(1+K)]) \to \text{logit}$. Đảm bảo toán học: hoán vị thứ tự hợp đồng trong batch cho output sai khác `<= 1e-6`! | `finite_masked_softmax` (B3, `NEG = -1e9`, không bao giờ NaN khi `K = 0`); unit test kiểm chứng **permutation invariance** bắt buộc! |
| **`E28-E`** | **Hierarchical 2-Hop HeteroEgoGNN** | 4-node Ego-Graph (`Case`, `PrevApp`, `BureauContract`, `PaymentMonth`) | **Hop 1 (`PaymentMonth → BureauContract`):** Với mỗi hợp đồng Active có `1..12` nút `PaymentMonth`, áp dụng **Temporal Attention / 1-layer GRU aggregator** nén chuỗi thanh toán 12 tháng thành message `m_d2 (32-d)` cộng vào trạng thái `BureauContract` (kèm cờ `has_d2`). **Hop 2 (`{PrevApp, BureauContract} ↔ Case`):** 2 vòng `HeteroGATv2` có điều kiện theo `h_case` (nâng cấp `HeteroEgoGNN` từ `h=32` lên `h=64`, 2 attention heads, residual + LayerNorm), đọc ra `logit_joint` + 2 nhánh phụ có giám sát (`logit_prev`, `logit_cba`) như `E08` nhưng **bỏ hoàn toàn việc xuất trung bình 4-d embedding**. | 0 cạnh xuyên `case_id`; tổng trọng số attention = `1.0` trên nút có hàng xóm và `0.0` trên nút cô lập; kiểm tra no-history guardrails (`NO_HISTORY_TOTAL`, `NO_GRAPH_NEIGHBORS`). |
| **`E28-F`** | **Multi-Representation Hybrid Ensemble** | Scalar OOF log-odds từ `{E27-D, E28-A, E28-B, E28-C, E28-D, E28-E}` | **Primary:** `MultiFamilyEnsemble(method="logit_stack", nonneg=True)` ($\beta_k \ge 0$, `L-BFGS-B`) **fitted STRICTLY trên Expanding-Window Temporal OOF (`549,154` dòng `2019-05..10`)** + 1 bước Platt recalibration nhẹ (2 tham số `A, B`) trên `TRAIN_STOP` để bù prior shift `2019 → 2019-11/12`. **Ablation Step-Up:** `E27-D + TabM`, `E27-D + GRU`, `E27-D + DeepSets`, `E27-D + GNN`, `E28-F Full` (tự động loại thành phần có $\beta_k = 0$ hoặc không cải thiện Temporal OOF LogLoss). **Control:** `TRAIN_STOP`-fitted stack để đo độ lệch lạc quan. | JSON-only (`ensemble_params.json`), 0 `.pkl`, không đụng `VALIDATION` khi fit/chọn trọng số! |

---

## 5. Thiết Kế So Sánh Công Bằng & Giao Thức Temporal OOF Chống Leakage

### 5.1. Ma trận tách bạch 3 cấp độ so sánh (Fairness Matrix)

| Cấp độ so sánh | Các mô hình đối chiếu | Nguồn thông tin | Câu hỏi khoa học trả lời |
| :--- | :--- | :--- | :--- |
| **1. Algorithm-Level** | `E28-A` (LR) vs `E28-B` (TabM+PLE) vs frozen `E27-D` (LightGBM) | **Đồng nhất 100%** (`199` biến `E27-D`, cùng vocab, cùng split) | Giữa tuyến tính, Deep Learning bảng và GBDT trên đúng 199 biến PIT V2, thuật toán nào mạnh nhất và đa dạng nhất? |
| **2. Representation-Level (Standalone + De-confounded)** | (a) `E28-C` (GRU) vs `E28-D` (DeepSets) vs `E28-E` (2-Hop GNN)<br/>(b) **De-confounded Incremental Test:** `E27-D + C`, `E27-D + D`, `E27-D + E` vs frozen `E27-D` | (a) Từng biểu diễn + `case_anchor`<br/>(b) `E27-D (199)` đã chứa thống kê phẳng của `applprev` + `cba1/2` Active → phần $\Delta$ khi cộng thêm `C/D/E` cô lập thuần **giá trị của cấu trúc chuỗi/tập hợp/đồ thị 2-hop**! | Biểu diễn Sequence, Set hay 2-Hop Graph bổ sung được tín hiệu cấu trúc mà 199 biến tabular tổng hợp phẳng bị mất hay không? |
| **3. Pipeline-Level** | `E28-F` (Multi-Rep Stack) vs frozen `E27-D` (`0.824377`, App) vs frozen `E27-D-RES` (`0.835711`, Res 253) | `E28-F` dùng nguồn 199-equivalent sạch (`Active-only`, không có Closed `PSI > 3.5`) vs `E27-D-RES` có thêm `54` biến Research-Only | Kết hợp đa biểu diễn trên nguồn dữ liệu sạch Application-equivalent có thu hẹp hoặc vượt được khoảng cách `+0.0113` AUC của nhóm biến Research-Only `E27-D-RES` không? |

### 5.2. Thiết kế Expanding-Window Temporal OOF (Khắc phục lỗ hổng `E05/E06/E08`)

Giữ nguyên 100% temporal split `DEC-EXP-027` (`TRAIN_FIT: 2019-01..10`, `TRAIN_STOP: 2019-11..12`, `VALIDATION: 2020-01..04`, `TEST: LOCKED`):

| Fold Temporal OOF | `inner_train` (Fit model + scaler/PLE) | `inner_val` (Early-stop nội bộ, 15% cuối của `inner_train`) | `oof_target` (Strictly Future OOF) | Số mẫu OOF |
| :--- | :--- | :--- | :--- | ---: |
| **Fold 1** | `2019-01..2019-04` (`279,752`) | 15% cuối `2019-04` (`~42K`) | `2019-05..2019-06` | `158,992` |
| **Fold 2** | `2019-01..2019-06` (`438,744`) | 15% cuối `2019-06` (`~66K`) | `2019-07..2019-08` | `196,307` |
| **Fold 3** | `2019-01..2019-08` (`635,051`) | 15% cuối `2019-08` (`~95K`) | `2019-09..2019-10` | `193,855` |
| **Tổng Temporal OOF** | **100% causal (`train_date < oof_date`)** | **0% chạm `TRAIN_STOP`/`VALIDATION`** | **`2019-05..2019-10`** | **`549,154`** |

- **Luồng huấn luyện & suy luận không rò rỉ:**
  1. **Pha OOF (chỉ để fit meta-learner `E28-F`):** Chạy 3 fold trên cho `E27-D-OOF` (LightGBM 199), `E28-A`, `E28-B`, `E28-C`, `E28-D`, `E28-E` (mỗi fold fit lại preprocessing riêng trên `inner_train`!). Thu được ma trận `OOF_logits [549,154 × 6]` hoàn toàn causal, không chạm `TRAIN_STOP` hay `VALIDATION`.
  2. **Fit `E28-F` Meta-Learner:** Fit `MultiFamilyEnsemble(logit_stack, β >= 0)` trên `OOF_logits [549,154 × M]`. **Cấm dùng `VALIDATION` để tuning, chọn biến hay chọn trọng số.**
  3. **Pha Full-Train (dùng cho đánh giá & báo cáo chính):** Fit mỗi mô hình `E28-A..E` trên **toàn bộ `TRAIN_FIT (828,906)`** (early stopping trên `TRAIN_STOP`), còn LightGBM giữ nguyên **frozen `E27-D`**. Đưa dự đoán trên `TRAIN_STOP` và `VALIDATION` qua trọng số $\beta$ đã chốt từ Bước 2 (+ Platt 2 tham số trên `TRAIN_STOP`).
  4. **Đánh giá công bằng:** Mọi mô hình báo cáo đủ **10 chỉ số trên `VALIDATION`**: `ROC-AUC`, `AP (PR-AUC)`, `KS`, `LogLoss`, `Brier`, `ECE10`, `Score PSI (STOP→VAL)`, `Matched-Coverage BadRate (top 134,828)`, `Weekly Gini Stability (13 mature weeks)` + `No-History / No-Graph subgroup AUC` + `seed std` + `runtime` + `RAM/VRAM`.
  5. **Paired DeLong + Holm-Bonferroni (1 họ khóa trước, `m = 7` cặp):**
     1. `E28-B (TabM) vs E28-A (LR)` *(Deep Tabular vs Linear — Algorithm-level)*
     2. `E28-B (TabM) vs E27-D (LGBM)` *(Deep Tabular vs GBDT — Algorithm-level)*
     3. `E27-D + E28-C (GRU) vs E27-D` *(Incremental Sequence representation gain)*
     4. `E27-D + E28-D (DeepSets) vs E27-D` *(Incremental Set representation gain)*
     5. `E27-D + E28-E (2-Hop GNN) vs E27-D` *(Incremental 2-Hop Graph representation gain)*
     6. `E28-F (Multi-Rep Ensemble) vs E27-D` *(Full Multi-Rep Ensemble vs Application Baseline)*
     7. `E28-F (Multi-Rep Ensemble) vs E28-F_TabOnly (E27-D + TabM)` *(Proof that Seq/Set/Graph add value beyond Tabular-only GBDT+TabM!)*
     - *(So sánh phụ ngoài họ Holm: `E28-F vs E27-D-RES` và `E28-E vs E28-C` vs `E28-D`.)*
  6. **Công bố giới hạn bắt buộc (Research vs Application):** Các mô hình Neural/Ensemble (`E28-B..F`) **không bắt buộc đáp ứng monotonic What-If**, nhưng báo cáo phải công bố rõ: không có đảm bảo đơn điệu What-If, không có TreeSHAP bản địa (trừ `E27-D`), phụ thuộc thêm extract đa bảng, do đó **`E27-D (199)` giữ nguyên vị trí Application Candidate**.

---

## 6. Kiến Trúc Thực Thi Kaggle GPU → Local Verification & Dự Toán Tài Nguyên

### 6.1. Luồng dữ liệu Local (Windows 16 GB) → Kaggle GPU (T4 16 GB / P100) → Local Verifier
1. **Stage 1 (Local — Windows 16 GB):**
   - Materialize `EREL_20270102_pit_v2` (4 bảng parquet: `seq_applprev`, `seq_cba2_monthly`, `set_contracts_active`, `graph_payment_months_active`) bằng DuckDB 8-pass hash partition (`memory_limit='1500MB'`, `threads=2`, dự kiến `~3–4 phút`, Peak USS `< 1.6 GB`).
   - Đóng gói **Private Kaggle Dataset** `data/kaggle_packages/dec_exp_028_multi_rep/` (`~230 MB` mới cho 4 bảng extract + `credit_risk_src.zip` + runner scripts + `dataset_manifest.json` SHA-256; **KHÔNG copy lại 363 MB parquet `DEC-EXP-027`**, mà gắn **2 Private Datasets** cùng lúc trên Kaggle Notebook: `dec-exp-027-pit-v2` + `dec-exp-028-multi-rep` + `dec-exp-027-outputs` hoặc nhúng riêng 2 file prediction của frozen `E27-D`/`E27-D-RES` chỉ `~15 MB`!).
   - **Bài học Kaggle đã sửa sẵn từ kinh nghiệm vừa rồi:** Trong runner `DEC-EXP-028`, hỗ trợ đọc trực tiếp thư mục `credit_risk/` đã bị Kaggle tự giải nén (không phụ thuộc cứng vào file `.zip` tồn tại sau upload!).
2. **Stage 2 (Kaggle GPU T4/P100 — 30 GB RAM, 16 GB VRAM):**
   - Chạy theo từng mô-đun có checkpoint theo mô hình (`--models E28-A,E28-B,...` hoặc chạy trọn gói 1 notebook) để nếu có sự cố không mất kết quả các nhánh đã xong.
   - Xuất về `/kaggle/working/dec_exp_028_outputs/`: weights `.npz` (`allow_pickle=False`), `preprocessor_meta.json` + `.npz`, predictions (`oof`, `train_stop`, `validation`) cho từng seed, `ablation_metrics.json`, `ensemble_params.json`, `environment.json`, `artifact_manifest.json` (SHA-256 toàn bộ tệp, **0 `.pkl` / 0 `.pt`**).
3. **Stage 3 (Local Windows 16 GB Verifier — `scripts/exp028_verify_kaggle_outputs.py`):**
   - Xác minh `test_rows == 0`, `0` tệp `.pkl`/`.pt`/`.pth`, `100%` SHA-256 khớp `artifact_manifest.json`.
   - Nạp lại weights `.npz` trên **CPU local** và chấm kiểm thử parity trên mẫu ngẫu nhiên cố định (`n = 5,000` ca `VALIDATION` cho mỗi model Neural; toàn bộ `226,794` ca cho `E28-A` & `E28-F`):
     - `E28-A` & `E28-F`: `max|Δp| <= 1e-12`
     - `E28-B/C/D/E` (GPU AMP → Local CPU fp32): `max|Δp| <= 5e-4`, `|ΔAUC| <= 5e-5` (tương đương chuẩn `AC-E04-08` đã nghiệm thu ở `E04`).
   - Tự tính lại độc lập toàn bộ metrics (`AUC`, `AP`, `KS`, `ECE10`, `Matched BadRate`, `7` cặp DeLong + Holm) từ file predictions parquet, và xác nhận `Peak USS < 2.50 GB` trên Windows 16 GB!

### 6.2. Dự toán tài nguyên chi tiết (dựa trên số đo thực nghiệm `E04/E06/E08` & kiểm toán `cba2`)

| Giai đoạn / Mô hình | Nơi chạy | Seeds + OOF | Dự toán RAM | Dự toán VRAM | Thời gian ước tính |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Materialize `EREL_20270102_pit_v2` + Đóng gói | Local Windows | — | `< 1.6 GB` USS | — | ~4 phút |
| `E27-D-OOF` (3-fold LGBM OOF only) | Kaggle CPU/GPU | 3 folds | ~1.5 GB | 0 GB | ~1.5 phút |
| `E28-A` (Logistic Regression 199) | Kaggle | 3 folds + Full | ~2.0 GB | 0 GB | ~1.5 phút |
| `E28-B` (TabM-mini + PLE 199) | Kaggle T4 | 3 folds + **3 seeds** | ~3.0 GB | **~0.5 GB** | ~14 phút |
| `E28-C` (Dual-Stream GRU) | Kaggle T4 | 3 folds + 1 seed *(opt: 3)* | ~2.5 GB | **~1.2 GB** | ~10 phút *(opt: +6m)* |
| `E28-D` (Attention-DeepSets) | Kaggle T4 | 3 folds + 1 seed *(opt: 3)* | ~2.2 GB | **~1.0 GB** | ~7 phút *(opt: +4m)* |
| `E28-E` (2-Hop HeteroEgoGNN) | Kaggle T4 | 3 folds + 1 seed *(opt: 3)* | ~4.0 GB | **~2.5 GB** | ~18 phút *(opt: +12m)* |
| `E28-F` (Temporal OOF Stack + DeLong/Holm) | Kaggle | Full ablation | ~1.0 GB | 0 GB | ~1 phút |
| **Tổng cộng MUST-HAVE (Kaggle T4)** | **1 phiên T4** | **Đủ 6 nhánh** | **Peak ~4.5 GB / 30 GB** | **Peak ~2.5 GB / 16 GB** | **~53 phút** *(an toàn xa giới hạn 12h Kaggle!)* |
| Local Verifier (Stage 3) | Local Windows | Parity + Audit | `< 2.0 GB` USS | — | ~3–4 phút |

---

## 7. Thứ Tự Ưu Tiên Theo Deadline `04/01/2027` (MUST-HAVE vs OPTIONAL & Stopping Criteria)

> [!WARNING]
> **Phản biện thẳng thắn về tiến độ (hiện là tối `01/01/2027`, chỉ còn ~2.5 ngày tới hết `04/01`):**
> Rủi ro lớn nhất không nằm ở thời gian chạy Kaggle T4 (~53 phút), mà nằm ở **thời gian code + viết test + Claude Code review + xử lý bug thực tế trên 4 kiến trúc Neural khác nhau**. Do đó bắt buộc chia thành 2 đợt cuốn chiếu và có tiêu chí dừng cứng!

### 7.1. Lộ trình thực thi ưu tiên

| Ưu tiên | Hạng mục | Phân loại | Lý do & Giá trị nghiên cứu | Mốc dự kiến |
| :---: | :--- | :---: | :--- | :--- |
| **P0** | Multi-Rep Feature Store (`EREL_20270102_pit_v2`, contracts, registry V2, unit tests, đóng gói dataset) | **MUST-HAVE** | Nền tảng FTI dùng chung cho mọi nhánh; sửa triệt để lỗi PIT `0d` và lẫn Closed `RES-G3` của `EREL` cũ. | Sáng `02/01` |
| **P1** | `E28-A` (LR 199) + `E28-B` (TabM-mini+PLE 199, 3 seeds) + `E27-D-OOF` | **MUST-HAVE** | Hoàn tất **Level 1 (Algorithm-level)** ngay lập tức; tái sử dụng `tabm.py`, rủi ro thấp, giá trị cao (kiểm chứng TabM vs GBDT trên PIT V2 199). | Chiều `02/01` |
| **P2** | `E28-C` (Dual-Stream GRU) + `E28-D` (Attention-DeepSets) + `E28-E` (2-Hop HeteroEgoGNN) — mỗi nhánh 3-fold Temporal OOF + 1 full seed (`42`) | **MUST-HAVE** | Hoàn tất **Level 2 (Representation-level)** đủ cả 4 biểu diễn (Tabular / Sequence / Set / 2-Hop Graph). | Tối `02/01` – Sáng `03/01` |
| **P3** | `E28-F` (Temporal OOF Logit Stack + DeLong/Holm `m=7`) + **Claude Code Review** + Chạy Kaggle T4 + Local Verifier | **MUST-HAVE** | Hoàn tất toàn bộ câu hỏi nghiên cứu + kiểm chứng độc lập đầy đủ. | Chiều – Tối `03/01` |
| **P4** | Chạy thêm seeds `[43, 44]` cho `E28-C / D / E` (để đủ 3-seed stability cho toàn bộ Neural) | **OPTIONAL** | Tốn thêm ~22 phút T4, không cần đổi code; chỉ chạy nếu P3 xong trước trưa `04/01`. | Sáng `04/01` *(nếu kịp)* |
| **P5** | Track R (`253-equivalent`, thêm Closed `RES-G3` vào `TabM` & `HeteroGNN`) & Gated Ensemble (`E10`-style) | **OPTIONAL** | Chỉ phục vụ so sánh mở rộng với `E27-D-RES (0.835711)`; không để ảnh hưởng tiến độ MUST-HAVE. | Sau `04/01` nếu cần |

### 7.2. Tiêu chí dừng rõ ràng (Stopping Criteria)
1. **Dừng sớm từng nhánh (Circuit Breaker):** Nếu một mô hình Neural (`C`, `D` hoặc `E`) có `Temporal OOF AUC < 0.60` (tín hiệu gãy/lỗi dữ liệu) hoặc `NaN/Inf` không khắc phục được trong 1 vòng debug → dừng nhánh đó, ghi nhận kết quả trung thực thay vì cố "ép" qua `VALIDATION`.
2. **Dừng mở rộng ensemble (`E28-F`):** Chỉ giữ các thành phần có $\beta_k > 0$ và làm giảm Temporal OOF LogLoss; nếu một biểu diễn cho $\beta_k = 0$ hoặc $\Delta\text{AUC}$ không có ý nghĩa (`p_adj >= 0.05`), báo cáo trung thực như **negative/null finding** (rất có giá trị khoa học!).
3. **Hard Stop Deadline (`12:00 ngày 04/01/2027`):** Khóa mọi lượt train mới; dành buổi chiều `04/01` để chạy Local Verifier, tổng hợp báo cáo `DEC-EXP-028` và cập nhật `PROJECT_STATE.md` / `DECISIONS.md` / `CHANGELOG.md`.

---

## 8. Acceptance Criteria Định Lượng (`AC-E28-01` .. `AC-E28-10`)

| AC | Tiêu chí bắt buộc | Ngưỡng PASS |
| :--- | :--- | :--- |
| **AC-E28-01** | An toàn dữ liệu & Zero-Pickle | `test_rows == 0`, `0` tệp `.pkl`/`.pt`/`.pth`, `100%` SHA-256 manifest khớp, `0` cột nhãn trong `EREL_20270102_pit_v2`, `FREL`/`EREL` lịch sử & `05_artifacts/mlflow` bất biến. |
| **AC-E28-02** | Ranh giới kiến trúc FTI (`G12/G15/G16`) | `scripts/fast_check.py` exit `0` (`0` vi phạm); **0** câu lệnh DuckDB/raw read trong `src/credit_risk/models/multi_rep/`. |
| **AC-E28-03** | Toàn vẹn PIT V2 của `EREL_20270102_pit_v2` | `0` sự kiện `applprev` `>= T0+14d`, `0` tháng `cba2/cbb2` `>= M0`, `0` hợp đồng Closed `RES-G3` lọt vào Active track, `0` cạnh xuyên `case_id`. |
| **AC-E28-04** | Bất biến toán học từng biểu diễn (Unit Tests) | `E28-D` (DeepSets) bất biến hoán vị (`max|Δ| <= 1e-6`); `E28-C` (GRU) padding không chạm recurrence; `E28-E` (GNN) tổng attention = `1.0` (có hàng xóm) / `0.0` (cô lập, không NaN). |
| **AC-E28-05** | Chống rò rỉ Temporal OOF | Mọi scaler/PLE/imputation fit strictly trên `inner_train` / `TRAIN_FIT`; `max(train_date) < min(oof_date)` trên cả 3 fold; `E28-F` không chạm `VALIDATION` khi fit/chọn $\beta_k$. |
| **AC-E28-06** | Chống embedding skew (bài học `E10`) | Chỉ scalar OOF log-odds đi vào `E28-F`; kiểm toán `PSI(OOF → TRAIN_STOP)` của mọi đầu vào stack `< 0.10`. |
| **AC-E28-07** | Công bằng 3 cấp độ & Thống kê khóa trước | Báo cáo đủ 10 chỉ số trên `VALIDATION`, 7 cặp Paired DeLong + Holm-Bonferroni (`m=7`), no-history / no-graph guardrails (`ΔAUC >= -0.015` vs `E27-D`). |
| **AC-E28-08** | Cross-Platform GPU → CPU Parity | Local Verifier: `E28-A`/`E28-F` `max|Δp| <= 1e-12`; `E28-B..E` `max|Δp| <= 5e-4`, `|ΔAUC| <= 5e-5`. |
| **AC-E28-09** | Ràng buộc tài nguyên | Local build & Local Verifier: Peak USS `< 2.50 GB` (Windows 16 GB); Kaggle T4: Peak VRAM `< 8 GB`, Peak RAM `< 12 GB`. |
| **AC-E28-10** | Công bố trung thực giới hạn Research | Mọi báo cáo/artifact gắn nhãn `POST-LOCKBOX EXPLORATORY`, `pit_certification: NONE`, `promotion: NONE`; nêu rõ không có đảm bảo monotonic What-If; giữ `E27-D` làm Application Candidate. |

---

## 9. Danh Sách Module Cần Tạo / Chỉnh Sửa (Chỉ khi Human duyệt)

### 9.1. Tầng Feature Store (`src/credit_risk/features/` — MIT, DuckDB + Parquet)
- **[NEW]** `src/credit_risk/features/representation_contracts.py` — Khai báo `RepresentationType` (`TABULAR`, `SEQUENCE`, `SET`, `GRAPH`), `RepresentationFeatureGroupSpec`, schema/PIT/DQ contracts cho 4 bảng `EREL_20270102_pit_v2` và `compute_representation_contract_hash()`.
- **[NEW]** `src/credit_risk/features/builders_representations_v2.py` — DuckDB builders (8-pass hash partition) materialize `seq_applprev_pit_v2`, `seq_cba2_active_monthly_pit_v2`, `set_bureau_contracts_active_pit_v2`, `graph_payment_months_active_pit_v2` + audit PIT fail-closed + `extract_manifest_v2.json`.
- **[EXTEND, additive]** `src/credit_risk/features/registry.py` — Thêm `REPRESENTATION_PROFILES_V2` & `get_representation_profile_v2()` (giữ bất biến 100% P1.2 và `E27` V2).

### 9.2. Tầng Modeling & Training (`src/credit_risk/models/multi_rep/` — MDT, Zero DuckDB, Zero Pickle)
- **[NEW]** `src/credit_risk/models/multi_rep/__init__.py`
- **[NEW]** `src/credit_risk/models/multi_rep/temporal_oof.py` — Bộ chia 3-fold Expanding-Window Temporal OOF (`2019-05..10`) + kiểm tra nhân quả + helper lưu/nạp weights `.npz` (`allow_pickle=False`).
- **[NEW]** `src/credit_risk/models/multi_rep/linear_lr.py` — `E28-A` (Logistic Regression + MNAR/Winsor/OneHot preprocessor + JSON/NPZ persistence).
- **[NEW]** `src/credit_risk/models/multi_rep/sequence_gru.py` — `E28-C` (Dual-Stream Time-Aware GRU + CSR ragged dataset & dynamic bucketed batching).
- **[NEW]** `src/credit_risk/models/multi_rep/set_deepsets.py` — `E28-D` (Permutation-Invariant Attention-DeepSets + finite masked pooling).
- **[NEW]** `src/credit_risk/models/multi_rep/graph_hetero_2hop.py` — `E28-E` (Hierarchical 2-Hop HeteroEgoGNN: `PaymentMonth → BureauContract ↔ Case ↔ PrevApp`).
- *(Tái sử dụng trực tiếp `src/credit_risk/models/tabm.py` cho `E28-B` và `src/credit_risk/models/ensemble.py` cho `E28-F`!)*

### 9.3. Scripts & Tests
- **[NEW]** `scripts/exp028_build_representations_and_package.py` — Local builder cho `EREL_20270102_pit_v2` + đóng gói Kaggle dataset `data/kaggle_packages/dec_exp_028_multi_rep/` + tự sinh notebook Kaggle GPU.
- **[NEW]** `scripts/experiments/kaggle_exp028_multi_rep_runner.py` (+ `.ipynb`) — Runner GPU T4 hỗ trợ chạy từng nhánh hoặc trọn gói, tự đọc thư mục `credit_risk/` giải nén trên Kaggle, xuất `.npz`/JSON/parquet + `artifact_manifest.json`.
- **[NEW]** `scripts/exp028_verify_kaggle_outputs.py` — Local verifier độc lập (SHA-256, 0-pickle, GPU→CPU parity, DeLong+Holm `m=7`, Peak USS `< 2.50 GB`).
- **[NEW]** `tests/unit/features/test_e28_representation_extracts.py` & `tests/unit/models/test_e28_multi_rep_models.py` — Kiểm thử PIT V2 extracts, permutation invariance (`E28-D`), masking (`E28-C`/`E28-E`), Temporal OOF causality, `.npz` save/load parity, và synthetic end-to-end smoke test cho cả 6 nhánh + local verifier.

---

## 10. Các Quyết Định Chờ Human Phê Duyệt (`D-E28-01` .. `D-E28-06`)

Vui lòng duyệt (hoặc điều chỉnh) 6 điểm dưới đây trước khi tôi bắt đầu viết code Stage 1:

1. **`D-E28-01` (Tái tạo Extract PIT V2 mới thay vì dùng lại `EREL_20261229_p1_4`):** Đồng ý giữ nguyên `EREL_20261229_p1_4` bất biến và phát hành `EREL_20270102_pit_v2` chuẩn PIT Policy V2 (`+14d`, `< M0`, tách sạch Active-only khỏi Closed `RES-G3`)? *(Khuyến nghị: **APPROVE**)*
2. **`D-E28-02` (Phạm vi ưu tiên cho deadline `04/01`):** Chốt chạy **MUST-HAVE trên Track A (199-equivalent, Active-only)**: `E28-A (LR)`, `E28-B (TabM 3 seeds)`, `E28-C (Dual-Stream GRU 1 seed)`, `E28-D (Attention-DeepSets 1 seed)`, `E28-E (2-Hop HeteroEgoGNN 1 seed)`, `E28-F (Temporal OOF Stack)`; đẩy `3 seeds cho C/D/E` và `Track R (Closed RES-G3)` sang **OPTIONAL** nếu còn thời gian? *(Khuyến nghị: **APPROVE**)*
3. **`D-E28-03` (3-Fold Expanding-Window Temporal OOF + 3 phụ-fit LGBM OOF):** Đồng ý dùng `3-fold Expanding-Window Temporal OOF (2019-05..10, 549,154 mẫu)` để fit `E28-F` (gồm 3 phụ-fit LightGBM `E27-D` chỉ để lấy OOF không leak, **KHÔNG** thay thế frozen `E27-D` khi chấm `TRAIN_STOP`/`VALIDATION`)? *(Khuyến nghị: **APPROVE**)*
4. **`D-E28-04` (Kiến trúc 2-Hop Ego-Graph cho `E28-E`):** Đồng ý dùng **Hierarchical 2-Hop HeteroEgoGNN** (`PaymentMonth 12m → BureauContract ↔ Case ↔ PrevApp`, `0` cạnh xuyên `case_id`, `~55–70 MB` parquet) thay vì chỉ 1-hop star như `E08` cũ? *(Khuyến nghị: **APPROVE**)*
5. **`D-E28-05` (Định dạng lưu weights Zero-Pickle tuyệt đối):** Lưu toàn bộ PyTorch & Sklearn weights bằng **`.npz` (`allow_pickle=False`) + JSON** (0 `.pkl`, 0 `.pt`/`.pth`) để kiểm chứng GPU→CPU parity độc lập? *(Khuyến nghị: **APPROVE**)*
6. **`D-E28-06` (Ủy quyền triển khai theo giai đoạn):** Phê duyệt triển khai **Stage 0–1 LOCAL ONLY** (ghi `DEC-EXP-028`, code Feature Store V2 + 6 models + tests + materialize `EREL_20270102_pit_v2` & gói Kaggle + dừng để Claude Code review độc lập trước khi bạn chạy Kaggle GPU)? *(Khuyến nghị: **APPROVE**)*
