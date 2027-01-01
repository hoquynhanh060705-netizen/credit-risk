# DEC-EXP-027 (Stage 0–2 LOCAL) — Independent Review Handoff for Claude Code

- **Date:** 2027-01-01
- **Task / Decisions:** `DEC-PIT-001` & `DEC-EXP-027` (`D-ARCH-01..05` Human-approved for **Stage 0–2 LOCAL ONLY**)
- **Implementer:** `antigravity`
- **Target Reviewer:** `claude-code` (Manual Handoff per `AGENTS.md` & `docs/REVIEW_RULES.md`)
- **Governance Labels:** `POST-LOCKBOX EXPLORATORY` | `pit_certification: NONE` | `promotion: NONE` | `serving_change: NONE` | `test_rows: 0`
- **Git Base HEAD:** `cde985297df09df786b7e323a882e8de38cf4129` (uncommitted Stage 0–2 working tree ready for review)

---

## 1. Authorized Scope & Human Conditions (`D-ARCH-01..05`)

1. **`D-ARCH-01` (APPROVED WITH CONDITIONS):** PIT Policy V2 backward-compatible extension (`pit_policy.py`), keeping P1.2 `SOURCE_PIT_POLICIES` & `compute_pit_policy_hash()` byte-identical; 4 `DateColumnRole`s; per-column verified `+14d` offsets (explicitly forbidding shifting `birth_259D`/`dateofbirth_337D` and Depth-2); explicit future-DOB guard (`birth_259D < t0_date`); dynamic snapshot controls (`S1/S2/S3`) strictly orthogonal to `offset_days`.
2. **`D-ARCH-02` (APPROVED WITH CONDITIONS):** Verified exact nested cardinalities across all 6 profiles before coding:
   - `E27-A` (`49` = `45 MIT + 4 ODT`, `offset=0d`, `6/6` mono)
   - `E27-B0` (`68` = `64 MIT + 4 ODT`, `offset=0d`, `6/6` mono)
   - `E27-B` (`68` = `64 MIT + 4 ODT`, `offset=+14d`, `6/6` mono)
   - `E27-C` (`75` = `71 MIT + 4 ODT`, `offset=+14d`, `6/6` mono; `+7` pure Active `cba2 < M0`)
   - `E27-D` (`199` = `193 MIT + 6 ODT`, `186 float32 + 13 category`, `offset=+14d`, `8/8` mono, Application Track)
   - `E27-D-RES` (`253` = `199 + 54 Research-Only`, `offset=+14d`, `8/8` mono, Research Track)
3. **`D-ARCH-03` (APPROVED WITH CONDITIONS):** Single Mixed-Mode ODT source of truth (`on_demand.py`) shared between batch training and single-row What-If serving (`0.0` batch-vs-scalar parity), explicit 3-tier separation (`Model Inputs`, `Inference Helper Columns`, `Business Display Fields`), `existing_monthly_debt` strictly barred from entering model inputs, `6-hash` lock in `ModelBundle.preprocessing`, `feature_group_stats.json` strictly on `TRAIN_FIT`.
4. **`D-ARCH-04`:** Retain `p1_empl_tenure_t0d` inside `E27-D (199)` with mandatory `AC-10` drift gate (`PSI(TRAIN_FIT -> VALIDATION) <= 0.25`).
   - *Empirical Note (Observed on `TRAIN_FIT`, `feature_group_stats.json`):* Under synchronized `T0_D = date_decision + 14d` with 10-quantile MNAR binning on `TRAIN_FIT` H1 vs H2, `p1_empl_tenure_t0d` measured `psi_h1_h2 = 0.056101` (`< 0.10`, monthly coverage `0.3635–0.4122` across `2019-01..2019-10`), lower than the earlier preliminary research estimate `0.1384`. `AC-10` (`TRAIN_FIT -> VALIDATION <= 0.25`) remains enforced in BOTH Kaggle runner and local verifier.
5. **`D-ARCH-05`:** **Stage 0–2 LOCAL ONLY.** Stop cleanly after local package materialization & verification; NO model training executed, NO TEST access, NO serving/API/frontend changes.

---

## 2. File Inventory (Stage 0–2)

### Modified Existing Files (5 files)
- `src/credit_risk/features/pit_policy.py` — strictly additive PIT Policy V2 block (`DateColumnRole`, `DynamicSnapshotClass`, `COLUMN_DATE_OFFSETS_V2`, `DYNAMIC_SNAPSHOT_CONTROLS_V2`, `resolve_effective_offset_days`, `check_dynamic_snapshot_eligibility`, synchronized SQL helpers, `dob_safe_age_years_sql`, `compute_pit_policy_v2_hash`). P1.2 symbols & `compute_pit_policy_hash()` untouched.
- `src/credit_risk/features/registry.py` — strictly additive V2 profile registry (`FeatureProfileSpecV2`, `FEATURE_PROFILES_V2`, `get_feature_profile_v2`, `list_feature_profiles_v2`). P1.2 `FEATURE_PROFILES` & `list_feature_profiles()` untouched.
- `DECISIONS.md` — recorded `DEC-PIT-001` & `DEC-EXP-027`.
- `PROJECT_STATE.md` — updated live status (`< 50` lines, `< 12 KiB`).
- `CHANGELOG.md` — recorded verified Stage 0–2 completion.

### New Source, Script & Test Files (10 files)
- `src/credit_risk/features/on_demand.py` — Single Mixed-Mode ODT engine (`6` ODTs, `gold_round4`, `WHATIF_DEPENDENCY_GRAPH`, 3-tier serving separation, `apply_whatif_scenario_batch`, `compute_common_domain_masks`, `compute_odt_formula_hash`).
- `src/credit_risk/features/pit_v2_contract.py` — Fail-closed 253-column contract (`E27-D 199` + `RES-ONLY 54`), 3 orthogonal gates (`PITEvidenceTier`, `DQGateStatus`, `DriftGateStatus`), 6 nested profile orders, `39` `__t0` delta columns (`293` union cols), `INFERENCE_FEATURE_LOG_SCHEMA`, `EXCLUDED_FEATURES_AUDIT_V2`, `validate_contract_v2()` run at import time.
- `src/credit_risk/features/builders_pit_v2.py` — Memory-safe DuckDB union builder (`293` cols), 8-pass hash partition for 20 new Active `cba2 < M0` features, 0s reuse of immutable `FREL_20261229_p1_3/p2_depth2.parquet` & `EREL_20261229_p1_4/e08_static.parquet`, shared ODT computation via `on_demand.py`, `audit_pit_v2_materialized_frame`, `compute_feature_group_stats_train_fit`.
- `scripts/exp027_build_dataset_and_package.py` — Stage 2 local materializer (`TRAIN_FIT`, `TRAIN_STOP`, `VALIDATION`), `TRAIN_FIT` vocab, `feature_group_stats.json`, `credit_risk_src.zip`, SHA-256 `dataset_manifest.json`, Kaggle `.ipynb` generator.
- `scripts/experiments/kaggle_exp027_pit_v2_ablation.py` — Automated Stage 3 Kaggle CPU runner (6 LightGBM fits + 6 Platt calibrators + 6 pickle-free `ModelBundle`s with 6-hash lock + What-If `W-FULL`/`W-IN-DOMAIN` + 6 DeLong+Holm pairs + `AC-10` audit).
- `scripts/experiments/kaggle_exp027_pit_v2_ablation.ipynb` — 4-cell Kaggle notebook wrapper (valid JSON).
- `scripts/exp027_verify_kaggle_outputs.py` — Stage 4 Windows 16 GB verifier (SHA-256, 0 `.pkl`, 6-hash lock, parity `<= 1e-12`, TreeSHAP `<= 1e-11` & `< 10 ms/case`, What-If `0.000%` / `0` flips, Peak USS `< 2.50 GB`, independent local `AC-10` PSI).
- `tests/unit/features/test_pit_policy_v2.py` (4 tests)
- `tests/unit/features/test_on_demand_odt.py` (4 tests)
- `tests/unit/features/test_e27_contract_and_builder.py` (3 tests, incl. synthetic end-to-end builder/PIT/DOB/stats AND full 6-model Kaggle runner + local verifier smoke test)

### Generated Local Package (`data/kaggle_packages/dec_exp_027_pit_v2/`, 13 files, `363.5 MB`)
- `dataset_manifest.json` (`test_rows: 0`, `union_columns_count: 293`, rows `828,906 / 241,856 / 226,794`)
- `X_{train_fit,train_stop,validation}_exp027.parquet` & `y_{train_fit,train_stop,validation}_exp027.parquet`
- `categorical_vocabulary_exp027.json` (`13` categorical features fitted strictly on `TRAIN_FIT`)
- `feature_contract_v2.json` (`253` columns + summary + excluded audit)
- `feature_group_stats.json` (`253` features strictly on `TRAIN_FIT`, `n_rows = 828,906`)
- `credit_risk_src.zip` (`686,961` bytes, `sha256: 6f5833dc7543c3380dae8dcf8fe84e940531d89ce26932dc8f09eba99927eafe`)
- `kaggle_exp027_pit_v2_ablation.py` (`sha256: 3425193c37885035cf6b09ed50cee256aab15f96841b80a058cf9be521d3d7ee`)
- `ref_m0_predictions_validation.parquet` (frozen M0 reference for DeLong)

#### Pinned Lineage Hashes (`dataset_manifest.json`)
- `source_lock_sha256`: `26bb7de63459f75915e3c64154ad6c11c42739f33240680da54a45393ba71a95`
- `split_map_sha256`: `174cdc5a15b2927ebc493428653d7bab433e94aeea4010c7cc0793907f1506c5`
- `frel_payload_digest_sha256`: `ba67f0c7e63229c7165d3f5a1e1b651bf343ca51f1550da914f314a48f269f8a`
- `erel_payload_digest_sha256`: `0493bd2ef4692763cfb8051b407fe4b55c79be4ce41c8f4160a18dd5e44381b0`
- `pit_policy_v2_hash`: `8b814b7a7ea98b5f41d9a3c0dff5fb90ed1bf78ba7a4e57756cdeb9a17ed91e7`
- `odt_formula_hash`: `4430eb8d19829ff912454b9cd48dc26f122be0087ced538be83beeb70efe128a`
- `contract_v2_sha256`: `4dbfc261c4e58ae732ec0c7f95afba8e4d4a2678b751455435e7e2b9e6edcb49`
- `builders_v2_formula_hash`: `d1ab44487539dfc0ad9969b05fed99bbb9a03b734f6100e605ec97985d6f4b73`
- `feature_stats_sha256`: `564698b59e16f6f6a4868fb681e00081f93b7fab1b638a68c1e410c8a2f356c7`
- `vocab_sha256`: `02964d61956c6424c4bddd06579c3b1f8c90f3ec8df4da9f51db6f70a1988137`

---

## 3. Executed Checks & Acceptance Criteria Status

### Commands Executed After Final Code Edit
| Check | Command | Result | Details |
| --- | --- | --- | --- |
| Static Boundaries | `.\.venv\Scripts\python.exe scripts\fast_check.py` | **PASS** (`exit=0`) | `0` violations (G12/G14/G15/G16/G5a/G6) |
| Unit + Policy Tests | `.\.venv\Scripts\python.exe -m pytest tests/unit/features/ tests/policy/test_repo_policies.py -v` | **PASS** (`exit=0`) | **108 passed, 0 failed** (`36.01s`) — 0 regressions on P1.1–P1.4, EXP026, and 57 policy tests; 11 new PIT V2/ODT/E27 tests PASS |
| Module Fast Verify | `.\.venv\Scripts\python.exe scripts\fast_verify.py --scope gold` | **PASS** (`exit=0`) | **4/4 steps PASS**, `79 passed, 0 failed` (`20.38s`) |
| Local Materialization | `.\.venv\Scripts\python.exe scripts\exp027_build_dataset_and_package.py` | **PASS** (`exit=0`) | `331.6s`; `828,906 / 241,856 / 226,794 x 293`; `test_rows=0`; `age_mis=0` (all 3 splits); `odt_diff=0.0` (200-row sample/split); `negative_distance_violations={}`; `nonfinite_inf_violations={}`; Peak RSS `1.203 GB`, Peak USS `1.163 GB` tracked (`1.17 GB` end-of-TRAIN_FIT) `< 2.50 GB` |
| Protected Paths | `git diff --name-only HEAD -- src/credit_risk/api frontend src/credit_risk/features/business_v2.py DATA_LOCK.json models/bundles/lgbm_106_comp106_v1` + `05_artifacts/mlflow` mtime check | **PASS** | `0` diffs; `05_artifacts/mlflow` `306` files (newest `2026-12-10T09:11:57Z`); `FREL_20261229_p1_3` & `EREL_20261229_p1_4` manifest hashes verified |
| `fast_verify --scope training` | *(intentionally NOT_RUN)* | **NOT_RUN** | Out of Stage 0–2 scope (feature/packaging only; preserves `05_artifacts/mlflow` immutability) |

### Acceptance Criteria Matrix (`AC-01..AC-10`)
- **AC-01 (No TEST / No `.pkl` / SHA-256):** **PASS (Stage 2 Local)** — `test_rows=0`, `0` `.pkl`, `13/13` files hashed; Kaggle outputs pending Stage 3/4.
- **AC-02 (Exact 6 Profile Cardinalities & Nesting):** **PASS** (`49 < 68 == 68 < 75 < 199 < 253`, 0 duplicates, 0 `HARD_BLOCKED`).
- **AC-03 (PIT V2 Offset Sync & DOB Guard):** **PASS** (`0` negative day-distances across all 3 splits, `0` `applicant_age` mismatches vs `FREL d03_profile`, future-DOB blocked via `dob < t0_date`, `dynamic_snapshot` orthogonal to `offset_days`).
- **AC-04 (Zero Training-Serving ODT Skew):** **PASS** (`odt_batch_vs_single_max_diff = 0.0`, `0` NULL mismatches across all 3 real splits + unit tests; `existing_monthly_debt` isolated from model inputs).
- **AC-05 (6-Hash Bundle Coupling & Contract Lock):** **PASS (Code + Synthetic Smoke Test)**; real Kaggle bundles verified in Stage 4.
- **AC-06 (Cross-Platform Parity `<= 1e-12`):** **PASS (Synthetic Smoke Test)**; real Kaggle verification **PENDING_STAGE_3_4**.
- **AC-07 (What-If `0.000%` Violation & `0` Adverse Flips):** **PASS (Synthetic Smoke Test across all 6 models)**; real Kaggle verification **PENDING_STAGE_3_4**.
- **AC-08 (RAM `< 2.50 GB` USS, TreeSHAP `< 1e-11` & `< 10 ms/case`):** **PASS (Local Build Peak USS `1.163–1.17 GB` + Synthetic TreeSHAP)**; real Kaggle model verification **PENDING_STAGE_3_4**.
- **AC-09 (DeLong + Holm-Bonferroni 6 Pairs + Decision Quality):** **PASS (Synthetic Smoke Test)**; real Kaggle execution **PENDING_STAGE_3**.
- **AC-10 (`p1_empl_tenure_t0d` Drift Audit `<= 0.25`):** **PASS (Implemented in both Kaggle runner & independent local verifier; `TRAIN_FIT` H1->H2 PSI = `0.0561`)**; `VALIDATION` execution **PENDING_STAGE_3_4**.

---

## 4. Copy-Paste Prompt for Claude Code Independent Review

```text
Read AGENTS.md, docs/REVIEW_RULES.md, PROJECT_STATE.md, DECISIONS.md (DEC-PIT-001 & DEC-EXP-027), and docs/handoffs/DEC_EXP_027_STAGE0_2_CLAUDE_CODE_REVIEW_HANDOFF.md.

Perform an independent implementation review (Round 1) of DEC-EXP-027 Stage 0–2 LOCAL ONLY (PIT Policy V2, Shared Mixed-Mode ODT, 253-column Feature Contract & Registry V2, DuckDB Union Builder, Local Kaggle Package, Kaggle Runner, and Local Verifier).

Focus strictly on BLOCKER / MAJOR bugs with concrete reproducible failure scenarios (Input -> Crash / Wrong Numbers / PIT Violation / Training-Serving Skew / Governance Breach), ignoring style NITs per docs/REVIEW_RULES.md:
1. PIT Policy V2 correctness (`src/credit_risk/features/pit_policy.py`, `builders_pit_v2.py`):
   - Verify P1.2 backward compatibility (`SOURCE_PIT_POLICIES`, `compute_pit_policy_hash()`, `list_feature_profiles()`).
   - Verify `+14d` offset is applied ONLY to evidenced columns, NEVER to `birth_259D`/`dateofbirth_337D` or Depth-2 `< M0`, and future DOB (`birth_259D >= date_decision`) is explicitly blocked.
   - Verify dynamic snapshot controls (`S1/S2/S3`) are strictly orthogonal to `offset_days` and cannot upgrade `UNRESOLVED` or `HARD_BLOCKED` fields.
   - Verify filter, day-distance, and rolling windows are synchronized on `t0_eff` (`t0_date + offset_days`) with 0 negative day-distances.
2. Shared ODT & What-If correctness (`src/credit_risk/features/on_demand.py`, `pit_v2_contract.py`):
   - Verify `0.0` batch-vs-scalar parity, `income < 1000 -> NULL` consistency, 3-tier separation (`existing_monthly_debt` never mutates model inputs), and monotone constraint completeness (`6/6` for E27-A/B0/B/C, `8/8` for E27-D/D-RES).
3. Dataset Package, Kaggle Runner & Local Verifier (`scripts/exp027_build_dataset_and_package.py`, `scripts/experiments/kaggle_exp027_pit_v2_ablation.py`, `scripts/exp027_verify_kaggle_outputs.py`, `data/kaggle_packages/dec_exp_027_pit_v2/dataset_manifest.json`):
   - Verify `test_rows == 0`, SHA-256 integrity, `credit_risk_src.zip` parity with working tree, exact 6-profile column selection (`use_t0_variant` on E27-A/B0 vs `+14d` on E27-B/C/D/D-RES), 6-hash lock in `ModelBundle.preprocessing`, and independent `AC-10` verification.
4. Protected paths & checks:
   - Independently run `fast_check.py`, `pytest tests/unit/features/ tests/policy/test_repo_policies.py`, and `fast_verify.py --scope gold`.
   - Confirm `05_artifacts/mlflow`, `DATA_LOCK.json`, `FREL_20261229_p1_3`, `EREL_20261229_p1_4`, `models/bundles/lgbm_106_comp106_v1`, `src/credit_risk/api/`, `frontend/`, and `src/credit_risk/features/business_v2.py` are untouched.

Do NOT train real models, do NOT access TEST/Lockbox, and do NOT modify production code. Return a structured verdict (`APPROVED` / `APPROVED WITH NOTES` / `CHANGES REQUIRED`) with evidence-linked findings.
```
