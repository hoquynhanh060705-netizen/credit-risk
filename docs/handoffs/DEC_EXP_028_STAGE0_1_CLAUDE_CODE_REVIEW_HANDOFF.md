# Manual Handoff — DEC-EXP-028 Stage 0–1 (Local) Independent Code & Artifact Review

- **Date:** 2027-01-01
- **Task:** `DEC-EXP-028` — Multi-Representation Credit Risk Modeling on PIT Policy V2 & Batch FTI Feature Store (**Stage 0–1 LOCAL ONLY**)
- **Author / Implementer:** `antigravity`
- **Target Reviewer:** `claude-code` (Independent Review via Manual Handoff, governed by `docs/REVIEW_RULES.md`)
- **Governance Labels:** `POST-LOCKBOX EXPLORATORY` | `pit_certification: NONE` | `promotion: NONE` | `serving_change: NONE` | `test_rows: 0`
- **Application Candidate (Unchanged):** `E27-D (199)` (`VAL ROC-AUC = 0.824377`, `MatchedBR = 1.0347%`, `0%` What-If violations)
- **Git Base Commit:** `c43bf84f114f07c70783d494b0f234f73de530fe` (`feat/pit-v2-exp027`)

---

## 1. Scope & Human Authorization (`D-E28-01..06` + 6 Mandatory Conditions)

Authorized strictly for **Stage 0–1 LOCAL ONLY** (NO full Kaggle training, NO TEST/Lockbox access, NO mutation of historical releases or serving):

1. **Multi-Representation Feature Store V2 (Batch FTI):**
   - `EREL_20270102_pit_v2` published separately from immutable `EREL_20261229_p1_4`.
   - 5 MIT Feature Groups under PIT Policy V2 (`+14d` verified columns, `< M0` Depth-2, Active-only separated from Closed `RES-G3`, 0 cross-`case_id` edges).
   - Fail-closed `verify_e27_pit_v2_compatibility()` verifies reused `DEC-EXP-027` Tabular package against live `DATA_LOCK.json`, `PINNED_SPLIT_MAP_SHA256`, `pit_policy_v2_hash`, `odt_formula_hash`, `contract_v2_sha256`, and 12/12 file SHA-256 hashes.
2. **6 Mandatory Human Conditions Enforced:**
   - **Label Lag & Availability:** 3-fold Expanding-Window Temporal OOF (`2019-05..10`) enforces explicit **`embargo_days = 30`** purge gap between `inner_train/inner_val` and `oof_target`, plus explicit `LABEL_LAG_DISCLOSURE` (`label_maturity_days_documented = None`, retrospective offline OOF only — never fabricates a label maturity window).
   - **Per-Fold `inner_train`-Only Preprocessing:** All numeric scalers/medians, PLE bin edges (`TabM`), and categorical vocabularies (`fit_fold_vocabulary`) are fitted strictly on `inner_train` inside each OOF fold (and on `TRAIN_FIT` for the full model).
   - **PIT V2 Compatibility:** Checked fail-closed on both `EREL_20270102_pit_v2` and reused `dec_exp_027_pit_v2`.
   - **Structural Representation Verification:** Automated audits & unit tests verify graph FK integrity (`orphan_edges = 0`), chronological sequence ordering (`ordering_viol = 0`, never trusting `num_group1`), zero padding bleed (`0.0`), deterministic truncation (`K_MAX_CONTRACT = 16`, `K_MAX_PREV = 20`, `L_MAX_MONTHLY = 24`, `M_MAX_PAY = 12`), explicit missing-history flags (`NO_HISTORY_TOTAL`, `NO_GRAPH_NEIGHBORS`), and Attention-DeepSets permutation invariance (`max_abs_diff <= 1e-6`).
   - **3-Level Fairness Separation:** `ablation_metrics.json["comparisons"]` separates `algorithm_level` (`E28-A`, `E28-B` vs `E27-D` on exact 199), `representation_level` (`E28-C/D/E` vs `E27-D`), and `pipeline_level` (`E28-F` vs `E27-D` & `E27-D-RES`), alongside pre-registered Holm-Bonferroni `m = 7`.
   - **Smoke Test, Resource Benchmarks & Per-Model Checkpointing:** End-to-end synthetic smoke test runs all 7 stages (`E27-D-OOF, E28-A..F`), verifies `--resume` checkpoint skipping (`checkpoint_done.json`), records `resource_benchmark.json`, and passes the independent Local Verifier (`0` `.pkl`/`.pt`, CPU parity `0.0..3.45e-7`).

---

## 2. File Inventory (Created / Modified in Stage 0–1)

### Created Files
- `src/credit_risk/features/representation_contracts.py` — 5 MIT representation FG contracts, `CASE_ANCHOR_NUMERIC_COLS`, `PREREGISTERED_E28_DELONG_PAIRS` (`m = 7`), SHA-256 contract lock (`fa2cd784...`).
- `src/credit_risk/features/builders_representations_v2.py` — DuckDB 8-pass hash-partition builders (`1500MB / 2 threads`), fail-closed PIT V2 / ordering / orphan-edge audits, `verify_e27_pit_v2_compatibility()`, `extract_manifest_v2.json`.
- `src/credit_risk/models/multi_rep/__init__.py` — Package exports (zero DuckDB/SQL, zero pickle).
- `src/credit_risk/models/multi_rep/temporal_oof.py` — 3-fold Expanding-Window Temporal OOF (`embargo_days=30`, `LABEL_LAG_DISCLOSURE`), `fit_fold_vocabulary`, `CaseAnchorPreprocessor`, `build_csr_offsets_for_cases`, zero-pickle `.npz` (`allow_pickle=False`) weight I/O.
- `src/credit_risk/models/multi_rep/linear_lr.py` — `E28-A` Logistic Regression (`LinearTabularPreprocessor` + `LinearCreditModel`, JSON+NPZ).
- `src/credit_risk/models/multi_rep/sequence_gru.py` — `E28-C` Dual-Stream GRU (`SequenceStreamPreprocessor`, `DualSequenceStore`, `DualStreamGRUModel` with packed GRU + recency attention + learned missing-stream token + auxiliary losses).
- `src/credit_risk/models/multi_rep/set_deepsets.py` — `E28-D` Permutation-Invariant Attention-DeepSets (`ContractSetPreprocessor`, `ContractSetStore`, `AttentionDeepSetsModel` with equivariant encoder + MaskedMean/MaskedMax/2-head PMA).
- `src/credit_risk/models/multi_rep/graph_hetero_2hop.py` — `E28-E` Hierarchical 2-Hop `HeteroEgoGNN2Hop` (Hop 1 `PaymentMonth -> BureauContract` + Hop 2 2-round `HeteroGATv2` `{PrevApp, BureauContract} <-> Case`, 0 cross-`case_id` edges).
- `scripts/exp028_build_representations_and_package.py` — Windows-safe materializer & Kaggle dataset packager (supports fail-closed `--reuse-erel`).
- `scripts/experiments/kaggle_exp028_multi_rep_runner.py` — Automated Kaggle GPU runner (`E27-D-OOF, E28-A..F`, `--resume`, `resource_benchmark.json`, `raw_pd` consistency for `E27-D` stacking, auto-handles Kaggle extracted `credit_risk/` dir, 0 `.pkl`/`.pt`).
- `scripts/experiments/kaggle_exp028_multi_rep_runner.ipynb` — 4-cell Kaggle GPU T4/P100 notebook.
- `scripts/exp028_verify_kaggle_outputs.py` — Windows 16 GB Local Verifier (`0` `.pkl`/`.pt`, SHA-256, independent CPU parity on all 6 models, fail-closed `OOF->STOP` PSI `< 0.10` gate, `m=7` Holm check, Peak USS `< 2.50 GB`).
- `tests/unit/features/test_e28_representation_extracts.py` — Feature Store contracts, P1.2/E27 backward compatibility, PIT V2 ordering/truncation/graph FK/missing-history tests.
- `tests/unit/models/test_e28_multi_rep_models.py` — Temporal OOF embargo/vocab isolation, masking/permutation-invariance/zero-pickle roundtrip, full synthetic end-to-end runner + `--resume` + Local Verifier + fail-closed PSI gate tests.

### Modified Files (Minimal Additive / Bugfix Only)
- `src/credit_risk/features/registry.py` — Added `RepresentationProfileSpecV2`, `REPRESENTATION_PROFILES_V2`, `get_representation_profile_v2()`, `list_representation_profiles_v2()` (P1.2 `list_feature_profiles()` & E27 `list_feature_profiles_v2()` untouched).
- `src/credit_risk/models/tabm.py` — Added `copy=True` on line 61 (`to_numpy(dtype=np.float32, copy=True)`) to fix pandas 2.3+ Copy-on-Write read-only array crash during `TabMPreprocessor.fit/transform`.
- `DECISIONS.md`, `PROJECT_STATE.md`, `CHANGELOG.md` — Recorded `DEC-EXP-027` Stage 3–4 verified results and `DEC-EXP-028` Stage 0–1 status.

---

## 3. Materialized Artifacts & Empirical Audits (Real Non-TEST Cohort)

### A. Versioned Feature Store Release: `../credit-risk-data/02_features/representation_extracts/EREL_20270102_pit_v2/`
- **Cohort:** `1,297,556` authorized cases (`TRAIN_FIT + TRAIN_STOP + VALIDATION`), **`test_rows = 0`**.
- **Build Benchmark:** Runtime **`136s` (2m16s)**, Peak USS **`0.14 GB`** (`DuckDB 1500MB / 2 threads`, 8 hash partitions).
- **Hashes:**
  - `pit_policy_v2_hash`: `8b814b7a7ea98b5f41d9a3c0dff5fb90ed1bf78ba7a4e57756cdeb9a17ed91e7`
  - `representation_contract_sha256`: `fa2cd7842171b0f49eff7f2c5f45b20e5bd0864df7235296ea62ab57522c9af3`
  - `rep_builders_v2_hash`: `70aabd845620acb3b5988e59a65fccf251264af772cde2fe5ca59da81b973996`
  - `split_map_sha256`: `174cdc5a15b2927ebc493428653d7bab433e94aeea4010c7cc0793907f1506c5`
- **Fail-Closed Audits (ALL `0` VIOLATIONS):**

| Parquet File | Bytes | Rows | Cases | PIT / Integrity Audit |
|---|---:|---:|---:|---|
| `seq_applprev_pit_v2.parquet` | 79,661,499 | 5,226,252 | 1,017,295 | `pit_ge_t0eff=0`, `neg_days=0`, `ordering=0`, `unmask=0`, `mutex=0` |
| `seq_cba2_active_monthly_pit_v2.parquet` | 36,007,937 | 21,052,597 | 1,070,110 | `bad_m_ago=0` (`1 <= m_ago <= 24`) |
| `set_bureau_contracts_active_pit_v2.parquet` | 47,651,257 | 2,405,414 | 1,167,891 | `bad_start_t0d=0`, `dup_pk=0` (Active-only, capped `<= 16`) |
| `graph_payment_months_active_pit_v2.parquet` | 22,579,567 | 24,461,283 | 1,072,915 | `bad_m_ago=0`, **`orphan_edges=0`** (`1 <= m_ago <= 12`) |
| `rep_case_meta_pit_v2.parquet` | 5,824,192 | 1,297,556 | 1,297,556 | `no_history_total=73,370` (5.65%), `no_graph_neighbors=73,370` |

### B. Private Kaggle Dataset Package: `data/kaggle_packages/dec_exp_028_multi_rep/`
- **Total:** `15` files (`14` hashed files + `dataset_manifest.json`), **`201.0 MB`**, **`test_rows = 0`**, **`0` `.pkl`/`.pt`/`.pth`/`.joblib`**.
- **Code Parity:** `credit_risk_src.zip` (`724,436` bytes, SHA `647a2d60...`) contains **`152/152`** `.py` files matching `src/credit_risk/` byte-for-byte; `kaggle_exp028_multi_rep_runner.py` (`63,390` bytes, SHA `dbc1b15f...`) matches `scripts/experiments/` byte-for-byte.
- **Frozen Baselines Included (Unmodified from verified `DEC-EXP-027`):** `ref_e27_d_predictions_{train_stop,validation}.parquet`, `ref_e27_d_res_predictions_{train_stop,validation}.parquet`.

---

## 4. Verification Matrix Executed Locally

| Check | Status | Exit | Details |
|---|---|---:|---|
| `scripts/fast_check.py` | **PASS** | 0 | 0 violations (G12, G14, G15, G5a, G6, G16) |
| `pytest tests/unit/features/ tests/unit/models/ tests/policy/test_repo_policies.py -v` | **PASS** | 0 | **115 passed, 0 failed** (41.26s); includes 5/5 E28 tests (full synthetic e2e runner + `--resume` + verifier parity `0.0..3.45e-7`, DeepSets permutation invariance `<=1e-6`, zero padding bleed, fail-closed OOF PSI gate) |
| `scripts/fast_verify.py --scope gold` | **PASS** | 0 | **4/4 steps PASS**, **79 passed**, 0 failed (19.91s) |
| `scripts/fast_verify.py --scope training` | **NOT_RUN** | — | Intentionally skipped to keep `05_artifacts/mlflow` untouched |
| AST import guard (`src/credit_risk/models/multi_rep/`) | **PASS** | 0 | `0` imports of `duckdb`, `pickle`, `cPickle`, `joblib` |
| Package SHA-256 & zip byte parity | **PASS** | 0 | 14/14 manifest files verified, 152/152 `.py` zip match, `0` `.pkl`/`.pt` |
| Protected paths immutability | **PASS** | 0 | `DATA_LOCK.json` (`26bb7de6...`, 2026-11-18), `SREL_20261110_train_v2` (2026-11), `FREL_20261229_p1_3` & `EREL_20261229_p1_4` (2026-12-29), `05_artifacts/mlflow` (306 files), `lgbm_106_comp106_v1` (2026-12-29), `src/credit_risk/api/service.py` (2026-12-11), `dec_exp_027_pit_v2` (2027-01-01T09:18Z) all untouched |

---

## 5. Acceptance Criteria (`AC-E28-01..10`) Status

- **Verified at Stage 0–1 (Local):** `AC-E28-01` (Zero pickle / SHA-256), `AC-E28-02` (PIT V2 & E27 compatibility + 0 violations on `EREL_20270102_pit_v2`), `AC-E28-03` (Graph/Seq/Set structural integrity + DeepSets permutation invariance), `AC-E28-04` (Temporal OOF `embargo=30d` + Label-Lag disclosure + per-fold `inner_train` preprocessing), `AC-E28-05` (3-level comparison structure & Holm `m=7`), `AC-E28-08` (Batch FTI 0 SQL in `models/`, P1.2/E27 backward compat), `AC-E28-09` (Local materialization Peak USS `0.14 GB < 2.50 GB` & smoke verifier `0.366 GB`), `AC-E28-10` (Per-model checkpoints + `--resume` + `resource_benchmark.json`).
- **Pending Stage 2–3 (Real Kaggle GPU Execution + Local Verifier):** `AC-E28-06` (real `OOF->STOP` logit PSI `< 0.10` across all stacked members), `AC-E28-07` (real Kaggle GPU -> Local CPU parity across `n=5,000` validation rows on all 6 models & real Peak USS `< 2.50 GB`).

---

## 6. Copy-Paste Prompt for Claude Code Independent Review (Manual Handoff)

```markdown
Thực hiện Independent Review vòng 1 cho DEC-EXP-028 Stage 0–1 (LOCAL) theo `docs/REVIEW_RULES.md`.

Đọc trước: `AGENTS.md`, `docs/REVIEW_RULES.md`, `DECISIONS.md` (mục `DEC-EXP-028`), và handoff `docs/handoffs/DEC_EXP_028_STAGE0_1_CLAUDE_CODE_REVIEW_HANDOFF.md`.

Phạm vi cần kiểm chứng độc lập (chỉ tập trung BLOCKER và MAJOR có kịch bản tái lập cụ thể; bỏ qua NIT):
1. Feature Store V2 & PIT V2 (`representation_contracts.py`, `builders_representations_v2.py`, `registry.py`):
   - Kiểm tra Active-only isolation (không lẫn Closed `RES-G3`), offset `+14d` chỉ cho cột có bằng chứng, Depth-2 `< M0`, không dùng `num_group1` làm thứ tự thời gian, không cạnh xuyên `case_id`, tương thích ngược P1.2 (6) & E27 (6).
   - Xác minh `EREL_20270102_pit_v2` và `data/kaggle_packages/dec_exp_028_multi_rep/` (`test_rows=0`, SHA-256, `credit_risk_src.zip` khớp từng byte với working tree, 0 `.pkl`/`.pt`).
2. Multi-Rep Models & Temporal OOF (`src/credit_risk/models/multi_rep/*`, `tabm.py`):
   - Kiểm tra `embargo_days=30` + `LABEL_LAG_DISCLOSURE`, mọi preprocessing/scaler/PLE/vocabulary fit hoàn toàn trên `inner_train` từng fold, zero leakage từ `oof_target`/`TRAIN_STOP`/`VALIDATION`.
   - Kiểm tra masking/padding bleed, missing history, DeepSets permutation invariance, 2-hop GNN attention & FK mapping, zero DuckDB/SQL trong `models/`, zero pickle `.npz` (`allow_pickle=False`).
3. Kaggle GPU Runner & Local Verifier (`kaggle_exp028_multi_rep_runner.{py,ipynb}`, `exp028_verify_kaggle_outputs.py`):
   - Kiểm tra tính nhất quán `raw_pd` vs `calibrated_pd` trong `E28-F` stacking (đặc biệt `E27-D` frozen vs `E27-D-OOF`), Holm-Bonferroni `m=7`, 3-level comparison, `--resume` checkpoint safety (có nguy cơ corrupt/partial checkpoint không?), xử lý auto-extract `credit_risk_src.zip` của Kaggle, và fail-closed gates trong Local Verifier (`OOF->STOP` PSI, parity, USS).
4. Tự chạy `fast_check.py`, `pytest`, `fast_verify --scope gold`, và kiểm tra bất biến đường dẫn bảo vệ (`DATA_LOCK.json`, `02_silver`, `FREL_20261229_p1_3`, `EREL_20261229_p1_4`, `05_artifacts/mlflow`, `lgbm_106_comp106_v1`, `api/`, `frontend/`, `dec_exp_027_pit_v2`).

Ràng buộc: READ-ONLY review (không sửa code, không train, không đọc TEST, không ghi `docs/REVIEW_LOG.md`). Xuất báo cáo kết luận (`APPROVED` / `APPROVED WITH NOTES` / `CHANGES_REQUIRED`) kèm danh sách BLOCKER/MAJOR (nếu có) để Human quyết định trước khi upload lên Kaggle GPU.
```
