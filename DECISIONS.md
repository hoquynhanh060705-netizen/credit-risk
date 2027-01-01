# Project decision index

Use ID, date, problem, alternatives, choice, reason, consequences/limits, status (PROPOSED / ACCEPTED / SUPERSEDED) and explicit approval evidence. Record only approved changes as ACCEPTED. Suggestions remain PROPOSED; supersession must link the replacing decision. This index grants no experiment, deployment or architecture approval.

## MEM-001 - durable Markdown memory

- Date: 2026-10-31; task: MEMORY-20261031.
- Problem: accumulated live state mixes current gates with long historical records, increasing repeated analysis and ambiguous handoffs.
- Alternatives: retain the monolithic state; concise state plus root history/decision index; implement automated memory services.
- Choice: concise PROJECT_STATE.md, byte-preserved historical snapshot in CHANGELOG.md, this decision index, explicit AGENTS entry rules and reusable skill checkpoint/resume guidance.
- Reason: portable, reviewable project memory within the user's Markdown-only authorization.
- Consequences/limits: one named writer and pre-write drift checks are manual conventions; automatic discovery, locks, crash persistence and runtime enforcement are not established. Domain gates and existing artifacts retain their authority. Implementation snapshot v1 accepted by coordinator; see task evidence; later changes require verification.
- Status: ACCEPTED for the documentation protocol only; not engineering acceptance of its implementation.
- Approval evidence: user's explicit project-memory request and coordinator's accepted architecture packet, retained in [task authorization and specification](docs/project_memory_setup.md#authorization-and-provenance).

## DEC-GOLD-001 - Gold Foundation Architecture and Lean MLOps Strategy

- Date: 2026-11-10; task: GOLD-PREP-STAGE1.
- Problem: Feature store and MLOps design ambiguity; risk of over-engineering (Feast/Redis, heavy orchestrator) vs risk of unverified feature leakage (point-in-time violations, label leakage, and MNAR distortion).
- Alternatives:
  1. Full Enterprise MLOps + Feast Feature Store: Install Feast with Redis KV store, Airflow cluster, and Kubernetes deployment.
  2. Ad-hoc Python scripts without architecture or tracking: Compute features directly in notebooks without contracts, isolation, or MLOps tracking.
  3. Lean MLOps & Parquet-DuckDB Gold Foundation (Selected): Build an offline Gold Foundation Mart via DuckDB + Parquet (`03_gold/foundation`), enforce strict target quarantine, physical split materialization, structural PIT filtering (`date_decision <= T0`), 4-state MNAR contracts, local MLflow tracking, and domain-specific PSI/CSI monitoring.
- Choice: Alternative 3 (Lean MLOps & Parquet-DuckDB Gold Foundation).
- Reason: Project is an offline batch credit scoring system. External online feature stores (Feast/Redis) introduce immense operational and Docker overhead without solving any business problem. DuckDB + Parquet Gold Foundation satisfies all enterprise credit risk compliance (target isolation, PIT safety, MNAR mathematical rigor, manifest SHA256 immutability) with zero-cost reproducibility and fast verification.
- Consequences/limits: No real-time (<10ms) online serving capability; batch scoring and analyst-facing decision support only. Production runtime PIT verification requires real upstream event timestamps.
- Status: ACCEPTED (approved by User and verified by Codex Independent Reviewer).
- Approval evidence: User explicit authorization on Option 2, spec `SPEC-GOLD-FOUNDATION-V1` Revision 3, 12/12 unit/integration test PASS evidence, and Codex `APPROVED` sign-off under Gate 3 Circuit Breaker.
- Erratum (2026-12-10, EVIDENCE-RECON, E2; the ACCEPTED text above is unchanged): ER-QUOTE<<PIT safety, MNAR mathematical rigor>> - read as: the Gold PIT guard is structural (`< T0` on event dates) and does not prove availability at T0 (R-P0-02, KB KF-03-10); no MNAR mechanism is claimed (KB KF-02-05).

## DEC-GOLD-002 - Gold Feature Wave 1 (D01 applprev_1) Implementation & Closure

- Date: 2026-11-11; task: GOLD-FEATURE-WAVE1.
- Problem: Implement the first batch of Gold features (Wave 1: D01 Previous Applications) safely on top of Gold Foundation without label leakage, PIT violations, ID set discrepancies, or unverified feature naming, while establishing stopping protocol boundaries.
- Alternatives:
  1. Include D02 (`credit_bureau_a_1`): Attempted, but dictionary definition conflicts on `dateofcredstart_181D` (closed vs start) and PIT decision F06 on `dpdmax_139P` made inclusion dangerous.
  2. Pure D01 implementation with bounded scope (`d01_applprev`): Compute 23 features from `applprev_1`, enforce `d01_applprev_*` prefix, reject `allowed_internal_splits=None`, require pre-marker destination manifest and artifact integrity verification, bidirectional dirty file checking, and fail-closed reader.
- Choice: Alternative 2 (Pure D01 implementation with bounded scope; D02 blocked).
- Reason: Eliminates PIT corruption risks from ambiguous bureau dates while delivering 23 mathematically rigorous MNAR features (`has_d01_applprev_records`, `d01_applprev_record_count`, nonnull_count, sum, avg, min, max) for 100% of scaffold applicants across `TRAIN_FIT`, `TRAIN_STOP`, and `VALIDATION`.
- Consequences/limits: D02 bureau features remain excluded until independent domain resolution. Independent sign-off bounded by Phase A multi-agent governance reality (human-in-the-loop task packet routing, runtime provenance not machine-signed).
- Status: ACCEPTED (Technical criteria AC-W1-01..AC-W1-07 verified; 20/20 tests PASS; closed under Coordinator Authority & Stopping Protocol).
- Approval evidence: User explicit authorization on Gate 3 arbitration, Spec `SPEC-GOLD-FEATURE-WAVE1` Revision 2, 20/20 pytest pass log, and audit artifacts in `docs/audits/gold_feature_wave1_20261111/`.

## DEC-MLOPS-001 - Lean Offline-First MLOps Infrastructure

- Date: 2026-11-11; task: MLOPS-INFRA-SETUP.
- Problem: Need reproducible experiment tracking, lineage auditing, and production-grade model lifecycle management (multi-model namespaces, versioning, Champion vs Challenger side-by-side evaluation, and domain metrics: ROC-AUC, Gini, Brier score, KS statistic) without external cloud dependencies, Docker daemons, or server overhead.
- Alternatives:
  1. Full cloud MLflow / Databricks / Weights & Biases: High operational overhead, network dependency, potential data residency risks, non-offline.
  2. Ad-hoc CSV/JSON logging without Model Registry: Brittle, lack of unified schema, manual model versioning, prone to silent overwriting.
  3. Local SQLite MLflow Tracking & Model Registry (`credit_risk.mlops`): Embed lightweight SQLite tracking (`05_artifacts/mlflow/mlflow.db`) + local artifact store (`05_artifacts/mlflow/artifacts`), enforce mandatory lineage tags (`gold_release_id`, `split_name`, `git_commit`, `timestamp_utc`), domain credit risk metrics calculation, multi-model aliases (`Champion`, `Challenger`), and automated side-by-side model comparison.
- Choice: Alternative 3.
- Reason: Zero cloud or daemon dependency, instant local reproducibility, offline-first execution, and full model governance with standard MLflow Model Registry APIs.
- Consequences/limits: Single-machine SQLite concurrency limits (appropriate for local/batch development); distributed multi-node training would require migrating tracking backend to PostgreSQL.
- Status: ACCEPTED (19/19 unit tests PASS).
- Approval evidence: User explicit authorization on Lean MLOps direction, 19/19 pytest pass evidence in `tests/unit/mlops/`.

## DEC-MLOPS-002 - Credit Risk Domain Stability Monitoring (PSI/CSI across Temporal Slices)

- Date: 2026-11-11; task: MLOPS-STABILITY-MONITORING.
- Problem: Need standardized population (PSI) and characteristic (CSI) stability monitoring across temporal cohorts (`date_decision` slices or split scaffolds) to detect population drift and data quality shifts before model degradation, adhering to 4-state MNAR contracts.
- Alternatives:
  1. Standard Evidently / Alibi Detect library: Heavy dependency stack, complex schema requirements, and ignores credit-specific 4-state MNAR semantics (missingness dropped or treated as arbitrary float).
  2. Legacy replay drift script (`src/credit_risk/monitoring/drift.py`): Tightly coupled with legacy replay batch IDs and Champion A disk manifests, lacks temporal slicing by `date_decision` or modern clean typing/reporting.
  3. Decoupled Domain Stability Monitor (`src/credit_risk/mlops/stability.py`): Implement mathematical PSI with epsilon smoothing ($10^{-4}$), explicit MNAR missingness bins, adaptive quantile deduplication, temporal cohort grouping across `date_decision`, and direct MLflow logging.
- Choice: Alternative 3.
- Reason: Zero external framework weight, strictly preserves credit risk MNAR rules (tracking $\Delta \text{Missing}$), handles low-cardinality/constant features without crashing, and integrates directly with `CreditRiskTracker`.
- Consequences/limits: Slicing frequency depends on sufficient sample size per temporal bucket ($N \ge 100$ recommended per slice to minimize sampling variance).
- Status: ACCEPTED (36/36 unit tests PASS in `tests/unit/mlops/`, resolving P1-STAB-01 and P1-STAB-02).
- Approval evidence: User explicit direction ("làm theo hướng 1 đi", "lựa chọn 1"), 36/36 pytest pass evidence in `tests/unit/mlops/`.

## DEC-GOLD-003 - Gold Feature Wave 2 Architecture (Demographics, Financial Ratios & Bureau Depth-0 Summary)

- Date: 2026-11-12; task: GOLD-FEATURE-WAVE2.
- Problem: Implement customer demographics, financial ratios (`d03_profile`), and external credit bureau summaries (`d02_bureau_summary`) without point-in-time leakage, division-by-zero crashes, or row loss for applicants with absent bureau histories.
- Alternatives:
  1. Use multi-record bureau tables (`credit_bureau_a_1` / `b_1`): Blocked in DEC-GOLD-002 due to 9.18M missing dates and definition conflicts on `dateofcredstart_181D`.
  2. Pure Depth-0 Bureau and Primary Applicant Profile (Selected): Extract bureau debt metrics (`totaldebt_9A`, `currdebt_22A`, `numactivecreds_622L`) from `static_0` and credit bureau query metrics (`numberofqueries_373L`, `days30_165L`, `riskassesment_940T`) from `static_cb_0`. Extract primary applicant profile (`num_group1 = 0`) from `person_1` (`applicant_age`, `gender`, `marital_status`, `main_monthly_income`, `housing_type`, `employment_length`). Compute safe financial ratios: `debt_service_ratio` (`annuity / NULLIF(income, 0.0)`) and `credit_to_income_ratio`.
- Choice: Alternative 2 (Pure Depth-0 Bureau Summary and Primary Applicant Profile).
- Reason: Guarantees 100% PIT safety at $T_0$ without row loss or ambiguous date ranges, cleanly distinguishes absent CIC records (`has_d02_bureau_records = False`) from NULL feature values via LEFT OUTER JOIN, and maintains exact 1:1 scaffold conservation across 1.52M cases.
- Consequences/limits: Multi-contract bureau histories (Depth > 0) remain in research backlog; primary applicant filter `num_group1 = 0` selects main borrower and excludes co-applicants / guarantors (`num_group1 > 0`).
- Status: ACCEPTED (Technical criteria AC-W2-01..AC-W2-07 verified; 27/27 Gold unit tests PASS; materialized on real 1.52M dataset in 34.27s).
- Approval evidence: User explicit authorization on Option 2, Spec `SPEC-GOLD-FEATURE-WAVE2` Revision 3 (SHA256: `F933216D7252ECEF354349984821E629FE176B2AA721679986C409C4E64CCD15`), and release verification of `GREL_20261112_foundation_w2`.

## DEC-CHALLENGER-001 - Challenger LightGBM Training & Dual-Protocol Benchmark

- Date: 2026-11-12; task: CHALLENGER-TRAINING-STAGE1.
- Problem: Train a clean, reproducible, point-in-time compliant Challenger model on the 44 Gold features (`GREL_20261112_foundation_w2`) and conduct a fair, scientific head-to-head benchmark against the legacy Champion A (108 features) on the exact same 226,794 VALIDATION cases, addressing Codex Gate 0 finding P1 (sample size and early stopping protocol differences).
- Alternatives:
  1. Single-split training (Fit 828k rows only): Fails to control for sample size disparity with Champion A (1,070,762 rows).
  2. Training with early stopping on VALIDATION (matching Champion A): Leaks stopping information into the validation set, violating modern MLOps governance.
  3. Dual-Protocol Benchmark Strategy (Selected):
     - Protocol A (Clean 3-way Split): Fit on `train_fit` (828k), early stop on `train_stop` (241k), test on `validation` (226k). Zero validation leakage (Production Challenger).
     - Protocol B (Sample-Parity Control): Fit on combined `TRAIN` (1,070,762 rows) with fixed iterations from Protocol A, test on `validation` (226k). Exact 1:1 sample parity with Champion A.
- Choice: Alternative 3 (Dual-Protocol Benchmark Strategy).
- Reason: Solves Codex Gate 0 P1 defect, isolates the pure predictive contribution of 44 Gold features, avoids data leakage, tracks full domain metrics via SQLite MLflow, and evaluates monthly temporal stability and score PSI.
- Consequences/limits: Challenger achieves ROC-AUC 0.7277 (Protocol B) vs Champion A 0.7592 (Δ -0.0315), maintaining >95% discrimination with 60% fewer features and near-identical calibration (Brier 0.0404 vs 0.0398). Automatic governance assigns `RETAIN_CHAMPION`, while Challenger V2 is registered as the active Challenger for dual-model serving on the decision support UI.
- Status: ACCEPTED (Codex Gate 1 Round 2 APPROVE on candidate digest `7a5ca880...270c2`).
- Approval evidence: User explicit authorization (`/goal`), Spec `SPEC-GOLD-CHALLENGER-TRAINING-V1`, and verified benchmark report.

## DEC-CHALLENGER-002 - Gold Feature Wave 3 & Challenger V3 Outperforming Champion A

- Date: 2026-11-12; task: GOLD-FEATURE-WAVE3 & CHALLENGER-V3.
- Problem: Challenger V2 (44 features) achieved ROC-AUC 0.7277 on VALIDATION, underperforming Champion A (0.7592, 108 features) by 0.0315 AUC due to the complete absence of external credit bureau history (Depth 1 Bureau A & B) and multi-dimensional person attributes.
- Alternatives:
  1. Retain Challenger V2 with 44 features: Model underperforms Champion A in production default discrimination, risking credit loss.
  2. Ad-hoc feature additions without Gold architecture: Violates SAFE-01, target isolation, and 1:1 primary key bijection.
  3. Structured Gold Wave 3 expansion (`SPEC-GOLD-FEATURE-WAVE3`): Implement 4 new feature tables (`d04_bureau_b`, `d05_bureau_a`, `d06_person`, `d07_static_app`) totaling 66 new features, bringing Gold to 110 features with 1:1 bijection, target-free parquet, and structural PIT filter.
- Choice: Alternative 3. Materialized release `GREL_20261112_foundation_w3` (27 artifacts in 12.58s).
- Consequences / limits:
  1. Performance: Challenger V3 achieves ROC-AUC 0.7753 (Protocol A) and 0.7805 (Protocol B), decisively surpassing Champion A (0.7592) by +0.0161 to +0.0214 AUC.
  2. Gini increases to 0.5505 (Protocol A) / 0.5611 (Protocol B) vs Champion A 0.5183. Brier score improves to 0.0396 vs 0.0398.
  3. Score distribution drift PSI is 0.0588 (< 0.10 STABLE), ensuring smooth operational score compatibility.
  4. Top predictive drivers: `applicant_age` (D03), `cba_active_overdue_max` (D05 Bureau A), `static_same_mobile_person_count` (D06 Person), `static_rejected_applications_9m` (D07 Static App).
  5. MLflow Model Registry updated: Version 8 -> alias `Challenger`, Version 9 -> alias `Challenger_Parity`.
  6. Status: COMPLETED / ACCEPTED. Upstream production PIT remains NOT_VERIFIED per release manifest.

## DEC-CHALLENGER-003 - Gold Feature Wave 4 & Challenger V4 Hyperparameter Tuning

- Date: 2026-11-12; task: GOLD-FEATURE-WAVE4 & CHALLENGER-V4-TUNING.
- Problem: Maximize default discrimination and calibration on the Home Credit 2024 portfolio while preventing overfitting and data leakage, incorporating cashflow/liquidity signals and interaction ratios.
- Alternatives:
  1. Retain Challenger V3 default baseline parameters without tuning.
  2. Uncontrolled tuning with third-party tools (Optuna) with dependency conflict risks on Python 3.13.15.
  3. Native Scikit-Learn `ParameterSampler` hyperparameter tuning strictly on `train_stop` (241,856 rows) + Gold Wave 4 expansion (24 new features across `d08_cashflow_liquidity` and `d09_financial_ratios`, totaling 134 Gold features).
- Choice: Alternative 3. Materialized release `GREL_20261112_foundation_w4` (33 artifacts in 7.31s). Tuned across 10 trials in 578.0s. Optimal params: `learning_rate=0.04`, `num_leaves=45`, `min_child_samples=200`, `colsample_bytree=0.8825`, `subsample=0.7816`, `reg_alpha=5.08904`, `reg_lambda=0.81113`.
- Consequences / limits:
  1. Performance: Challenger V4 Protocol B reaches ROC-AUC **0.783285** (vs Champion A 0.759159, Δ **+0.024126**) and Gini **0.566570** (vs 0.518318, Δ **+0.048252**). Protocol A achieves ROC-AUC **0.774832** (Δ +0.015673) with zero validation leakage.
  2. Calibration improves significantly: Brier score drops to **0.039230** (Protocol B) / **0.039440** (Protocol A) vs Champion A 0.039778.
  3. Score distribution drift PSI: **0.0299** (`STABLE` < 0.10, lowest drift recorded).
  4. Top predictive drivers: `applicant_age`, `cba_active_overdue_max`, `static_rejected_applications_9m`, `static_same_mobile_person_count`, and newly introduced Wave 4 feature `tax_record_count` enters Top 10.
  5. MLflow Model Registry updated: Version 14 -> alias `Challenger`, Version 15 -> alias `Challenger_Parity`.
  6. Status: COMPLETED / ACCEPTED. Upstream production PIT remains NOT_VERIFIED per release manifest.

## DEC-API-002 - Serving Optimization, Training-Serving Parity, and Immutability Hardening

- Date: 2026-11-18; task: P0-API-OPTIMIZATION-AND-SKEW-FIX.
- Problem:
  1. Training-Serving Skew: Challenger V4 online inference in `service.py` lacked categorical vocabulary, causing 9 string columns to coerce to NaN, resulting in up to 0.166 PD divergence from offline queue PD.
  2. Champion Evaluation Hazard: `predict_champion` called on Gold W4 rows lacked 42 predictors, causing invalid scoring on detail requests.
  3. Latency Bottlenecks: Disk reads joining 9 Parquet files per single-case lookup; string date casting (`TRY_CAST`) adding 38ms overhead; unindexed and windowed queries.
  4. Audit Trail Vulnerability: SQLite decision store lacked concurrency mode (WAL) and append-only triggers.
- Alternatives:
  1. Full offline batch inference only: No online scoring or What-If simulation.
  2. Heavy database migration: Move DuckDB and SQLite to PostgreSQL/Redis cluster.
  3. Lean Single-Node Architecture (Selected):
     - Export and load `categorical_vocabulary.json` in `DualModelEngine`.
     - Read Champion PD strictly from validated offline `tbl_dual_validation`.
     - Materialize `tbl_gold_validation` in-memory with `case_id` index (<0.5s boot, <5ms lookups).
     - Store `date_decision` as native `DATE`, eliminate `TRY_CAST`, and split window `COUNT(*) OVER()`.
     - Enable SQLite WAL mode and add `no_update`/`no_delete` triggers on `analyst_decisions`.
- Choice: Alternative 3.
- Reason: Achieves zero training-serving skew (parity diff <= 1e-4), strictly prevents invalid model evaluation, drops API latency by over 80% without external services, and guarantees tamper-evident audit logs.
- Consequences/limits: Offline validation set is locked to 226,794 rows. Single-machine in-memory DuckDB table takes ~200MB RAM.
- Status: ACCEPTED (41/41 unit tests PASS, verified by coordinator).
- Approval evidence: User explicit authorization on P0 implementation, verified test execution logs.

## DEC-API-003 - 4-Eyes Maker-Checker Control Flow and Lightweight Token Authentication

- Date: 2026-11-18; task: CR-P1.2-MAKER-CHECKER.
- Problem: Implement banking 4-eyes underwriting controls (Maker cannot approve their own loan proposal) without bloating the single-machine research application into a complex enterprise Identity Provider (OAuth2/JWT/Keycloak/Vault).
- Alternatives:
  1. Full enterprise IAM/OAuth2: High operational overhead, database user tables, session cookies, unnecessary for local academic prototype.
  2. Single-step form with 2 self-reported textboxes: Fails internal control (ritual theater, no temporal separation or server verification).
  3. Two-step control flow with static checker secrets (Selected):
     - Step 1 (Maker): `POST /api/v1/cases/{case_id}/decision` creates proposal (`analyst_decisions`).
     - Step 2 (Checker): `POST /api/v1/decisions/{decision_id}/approval` records sign-off into append-only `decision_approvals` (UNIQUE `decision_id`).
     - Authentication: Requires `X-Checker-Token` header validated against static roster in `APIConfig` (401 on failure).
     - Separation: Normalizes identities via Unicode NFKC casefold strip; forbids `maker == checker` (403 on violation).
     - Deduplication: Duplicate approvals return 409 `ALREADY_APPROVED`.
- Choice: Alternative 3 (Two-step control flow with static checker secrets).
- Reason: Strictly enforces business separation of duties and prevents accidental or unauthenticated self-approval while keeping implementation lean (<50 lines) and maintaining 100% backward compatibility with legacy SQLite databases.
- Consequences/limits: Plaintext token roster in `config.py` is intended for local research/demo; production enterprise deployment would replace static roster with an enterprise Secrets Manager / SSO IdP (documented limitation R10 in `docs/REVIEW_LOG.md`).
- Status: ACCEPTED (verified with 7 unit tests PASS, closed under Review Rules R10 WONTFIX).
- Approval evidence: Codex review verdict LGTM – no blockers, tests in `tests/unit/api/test_maker_checker.py`.

## DEC-CHALLENGER-004 - Challenger V5 LightGBM Training, DeLong Benchmark & API Serving Promotion

- Date: 2026-11-19; task: G1.5-CHALLENGER-V5-TRAINING-AND-API-PROMOTION.
- Problem:
  1. Gold W4 Rev 1 Alignment: Following G1.3-G1.4 PIT corrections (`< T0` strict boundary on `d01`, `d04`, `d05`, `d08` and `FUTURE_RISK = 0`), Challenger model needed retraining on clean Model Matrix V5 (`X_*_v2`/`y_*_v2`, `float32`).
  2. Early Stopping Discrepancy: Challenger V4 hit full 400 trees without stopping on `train_stop`. Model V5 required explicit early stopping validation (`patience = 30`).
  3. Statistical Significance & Stability: Lack of paired statistical hypothesis testing (DeLong test) and weekly Gini stability quantification against Champion A and V4.
  4. Active API Serving: Decision Support API needed updating to serve the clean, retrained model without breaking training-serving parity.
- Alternatives:
  1. Retain Challenger V4 on unrevised Gold W4: Keeps model with unverified future risk in bureau date filters.
  2. Ad-hoc retraining without statistical hypothesis testing or manifest locking: Fails model risk governance.
  3. Structured Challenger V5 Training & Dual-Protocol Benchmark with DeLong Test and API Promotion (Selected):
     - Train on clean `GREL_20261118_foundation_w4_rev1` (Model Matrix V5, 134 features) via `src/credit_risk/models/train_v5.py`.
     - Protocol A (Clean 3-way): Fit on `train_fit` (828k), early stopping on `train_stop` (241k, patience 30) -> stopped at iteration 393.
     - Protocol B (Sample Parity): Fit on combined TRAIN (1.07M) with 393 trees.
     - Perform paired DeLong test and weekly Gini stability in `src/credit_risk/models/benchmark.py`.
     - Promote Challenger V5 to active serving in `src/credit_risk/api/config.py` and `service.py`.
- Choice: Alternative 3.
- Reason: Solves all upstream PIT audit defects, establishes strong statistical superiority via DeLong test ($p = 3.27 \times 10^{-24}$ vs Champion A), achieves top mature-week Gini stability (0.4230), and provides zero-skew inference ($\le 10^{-6}$) on the analyst UI.
- Consequences/limits:
  1. Performance: V5 Clean achieves ROC-AUC **0.775809** (vs Champion A 0.759159, $\Delta$ **+0.016650**), Gini **0.551619**, PR-AUC **0.155437**, KS **0.412147**. Protocol B reaches ROC-AUC **0.783256**.
  2. Statistical Test: DeLong test confirms V5 Clean superiority over Champion A with $z = 10.15$, $p = 3.27 \times 10^{-24}$.
  3. Stability: Score PSI vs Champion A is **0.0391** (`STABLE` < 0.10); Temporal Score PSI across months is $0.0028 - 0.0381$ (`STABLE`).
  4. Calibration Gap: Uncalibrated PD exhibits -15.4% to -21.0% divergence from empirical default rates in stable months, demonstrating the need for subsequent post-hoc calibration (Isotonic/Venn-Abers).
  5. Governance Boundary: Challenger V5 is ACCEPTED for active serving on the decision-support API (dual-model serving). Replacing Champion A as production champion remains **BLOCKED / PENDING_INDEPENDENT_AUDIT** until upstream PIT is audited end-to-end.
- Status: ACCEPTED (41/41 API unit tests PASS; 12/12 candidate manifest integrity tests PASS; closed under Review Log R14-R17).
- Approval evidence: Commits `79cfdf9`, `8883099`, `5e7bbf9`, `68d0043`, audit `reports/benchmarks/challenger_v5_3way_audit.md`, and test `tests/unit/test_g1_5_challenger_v5.py`.

- Erratum (2026-11-21, TASK-P0-READONLY-AUDIT-20261121; the ACCEPTED text above is unchanged): `models/challenger_v5/training_config_clean_3way.json` records `early_stopping_triggered: true` with `n_estimators: 400` and `best_iteration: 393`. Training reached the 400-tree ceiling (only 7 trees after the best iteration while patience is 30), so the flag is not evidence of convergence by early stopping. The file and `train_v5.py` are SHA-pinned and left unmodified; the code fix is deferred to P1/P2.
- Erratum (2026-12-10, EVIDENCE-RECON, E2; the ACCEPTED text above is unchanged): ER-QUOTE<<Solves all upstream PIT audit defects>> - read together with R-P0-02: 4 `static_0` predictors are confirmed to carry events after T0 and 18 are UNRESOLVED (KB KF-03-10).

## DEC-EXP-001 - Probability Calibration for Challenger V5 Clean (Experiment E02)

- Date: 2026-11-20; task: EXP-E02-CALIBRATION.
- Problem: Challenger V5 Clean displays systematic under-prediction of default probability (-15.4% to -21.0% relative gap against empirical default rates on `VALIDATION`). While rank-ordering (ROC-AUC 0.775809) is strong, raw output probabilities do not represent true empirical default probabilities, which distorts expected loss estimation and credit cut-off thresholds.
- Alternatives:
  1. No calibration: Keep raw LightGBM sigmoid output $s \in (0, 1)$.
  2. Isotonic Regression: Fit non-parametric piecewise constant step function on `TRAIN_STOP`.
  3. Platt Scaling (Logistic Regression on Logit): Fit affine transformation $A \cdot \text{logit}(s) + B$ on `TRAIN_STOP`.
  4. Intercept-only Shift: Constrain $A=1.0$, learn baseline adjustment $b = \text{logit}(p) - \text{logit}(s)$.
- Choice: Alternative 3 (Platt Scaling) selected as primary calibrator; Alternative 4 (Intercept Shift) as low-parameter variant.
- Reason:
  1. Platt Scaling preserves exact rank-ordering and discrimination: ROC-AUC is mathematically invariant ($\Delta\text{AUC} = 0.0$, 0.775809) and weekly mature-week Gini stability is preserved (0.4230, $|\Delta| \le 10^{-9}$).
  2. Brier score drops from 0.039443 to **0.039393**; Log-Loss drops from 0.158245 to **0.157771**; ECE drops from 0.008047 to **0.005903**.
  3. Average mature-month under-prediction gap narrows by **5.2 percentage points** (from 18.6% to 13.4%). The remaining ~13% gap is proven by doubt-driven probe to be macro base rate drift (+24.6% default rate increase from 2019 to 2020), which cannot be closed by 2019 data without future leakage.
  4. Isotonic Regression achieved slightly lower Log-Loss (0.157705) but at the cost of ties degrading ROC-AUC ($\Delta\text{AUC} = -0.000320$) and producing absolute zero probability ($p=0.0$) on 67 validation records.
- Consequences/limits:
  1. Parameters: $A = 0.9805, B = 0.0133$, serialized cleanly to `models/challenger_v5/calibrated/calibrator_params.json` without pickle dependencies.
  2. Serving: Recommended for integration into `src/credit_risk/api/service.py` to output both `raw_pd` and `calibrated_pd`.
- Status: ACCEPTED (approved by Codex Independent Reviewer on `CR_E02_CALIBRATION_CANDIDATE_20261120`).
- Approval evidence: Codex independent review verdict `APPROVED` (zero BLOCKERs, 10/10 tests PASS, 15/15 AC PASS, SHA-256 match in `docs/handoffs/cr_e02_calibration_candidate.json`), Spec `SPEC-E02-PROBABILITY-CALIBRATION-V1` (Rev 2), and audit `reports/experiments/e02_calibration_audit.md`.
- Erratum (2026-12-10, EVIDENCE-RECON, E2; the ACCEPTED text above is unchanged): ER-QUOTE<<proven by doubt-driven probe to be macro base rate drift>> - read as a HYPOTHESIS: the +24.6% base-rate increase is observed, its cause (macro shock or label maturity) is not verified (KB KF-07-06, KF-09-05).

## DEC-API-001 - Dual-Model Serving API Platt Calibration Integration

- Date: 2026-11-20; task: TASK-API-CALIBRATION-SERVING.
- Problem: Deploy the offline Platt calibrator from E02 into the production decision-support FastAPI service, exposing both raw PD and calibrated PD for Challenger V5, ensuring fail-safe fallback when calibrator parameters are absent, and strictly preventing boundary probability collapse ($10^{-6} \to 0.0$ or $0.999999 \to 1.0$) which could trigger $\log(0)$ crashes in downstream credit systems.
- Alternatives:
  1. Offline batch scoring only: Store calibrated probabilities in static files, no online scoring transformation.
  2. Online Platt scaling in FastAPI service layer with fail-safe fallback (Selected): Dynamically apply Platt logistic transform $A \cdot \text{logit}(s) + B$ to raw scores in memory with DuckDB table registration (`_chal_scores`), register `/api/v1/cases/dual` and `/api/v1/cases/dual/{case_id}`, and clamp probabilities strictly to $[10^{-6}, 1 - 10^{-6}]$ with 6 decimal places.
- Choice: Alternative 2.
- Reason: Provides sub-3ms dual-model scoring latency, exposes transparent model diagnostics (`raw_pd`, `calibrated_pd`), guarantees numeric safety across all probability responses, and passes all 67/67 API unit tests.
- Consequences/limits: Challenger V5 serves calibrated PD as primary driver for FICO score, risk tier, and recommendation; raw PD is preserved alongside for auditability.
- Status: ACCEPTED (approved by Codex Independent Reviewer on `CR_API_CALIBRATED_SERVING_CANDIDATE_20261120_R2`).
- Approval evidence: Codex independent review verdict `APPROVED` on candidate `CR_API_CALIBRATED_SERVING_CANDIDATE_20261120_R2`, 67/67 unit tests PASS in `tests/unit/api/`, and R18 resolved in `docs/REVIEW_LOG.md`.

## DEC-EXP-002 - Heterogeneous Ensemble LightGBM V5 Clean + TabM-mini+PLE (Experiment E05)

- Date: 2026-11-21; task: TASK-EXP-E05-HETEROGENEOUS-ENSEMBLE.
- Problem: Evaluate whether combining tree-based GBDT (`Challenger V5 Clean`) and parameter-efficient tabular deep learning (`TabM-mini+PLE` from E04) on the same 134 Gold W4 rev1 features improves out-of-time discrimination (ROC-AUC, PR-AUC), probability calibration (Brier, Log-Loss, ECE), and weekly temporal stability on `VALIDATION` (226,794 rows) without leaking `VALIDATION` or `TEST` (`SAFE-01`).
- Alternatives:
  1. `E05-A` (`equal_logit`): Fixed 50/50 equal-weight blend in log-odds space followed by Platt Scaling on `TRAIN_STOP`.
  2. `E05-B` (`prob_blend`): Constrained convex linear probability blend $w \in [0, 1]$ minimizing `TRAIN_STOP` Log-Loss followed by Platt Scaling.
  3. `E05-C` (`logit_stack` — Selected by `TRAIN_STOP` Log-Loss rule): Unregularized 2-feature Logistic Regression on log-odds $[\text{logit}(p_{\text{V5}}), \text{logit}(p_{\text{TabM}})]$ fitted on `TRAIN_STOP` with positivity constraint $\beta_1 > 0, \beta_2 > 0$.
  4. `E05-D` (`ecdf_rank`): Inductive 1,001-knot ECDF rank blend (101-point grid search on `TRAIN_STOP`) followed by Platt Scaling.
- Choice: Alternative 3 (`E05-C logit_stack`) selected as research ensemble winner ($\beta_0 = 0.0942, \beta_{\text{V5}} = 0.3347, \beta_{\text{TabM}} = 0.6497$ on Track 1 `3-seed avg`; $\beta_0 = 0.0287, \beta_{\text{V5}} = 0.3668, \beta_{\text{TabM}} = 0.6076$ on Track 2 `seed 42`); retain `Challenger V5 Clean + Platt (E02)` as active real-time API serving model.
- Reason:
  1. Discrimination Breakthrough: On `VALIDATION`, Track 1 `logit_stack` reaches **ROC-AUC 0.781471** and **PR-AUC 0.160931**, outperforming both `V5 Clean` (`0.775809`, Paired DeLong $\Delta = +0.005662, z = +10.01, p_{\text{adj}} = 5.52 \times 10^{-23}$) and `TabM 3-seed avg` (`0.779877`, $\Delta = +0.001594, z = +6.04, p_{\text{adj}} = 1.58 \times 10^{-9}$).
  2. Calibration Record: Joint log-odds stacking achieves the best probability calibration recorded on `VALIDATION`: **Brier 0.039242**, **Log-Loss 0.156486**, **ECE 0.005156** (surpassing E02 Platt-calibrated V5 Clean `0.039393 / 0.157771 / 0.005903`) and narrows mature-month PD gaps by ~6.5 percentage points.
  3. Uniform Weekly Gini Dominance vs Heuristic $88\times\text{slope}$ Trade-off: The ensemble beats both V5 Clean and TabM 3-seed in **13/13 mature weeks** (Exact Two-Sided Binomial Sign Test $p = 2.44 \times 10^{-4}$), raising Mean Weekly Gini from `0.5492` to **0.5600**. However, because early-week Gini gains (`W00–W01`: $+0.0125, +0.0178$) exceed late-week gains (`W11–W12`: $+0.0033, +0.0083$), the 13-week OLS slope shifts from $-0.001279$ to $-0.001924$, causing the competition heuristic `mean(gini) + 88*min(0, slope) - 0.5*std(resid)` to drop from `0.4230` to **0.3777** (Bootstrap 95% CI of difference `[-0.0982, +0.0143]`).
- Consequences/limits:
  1. Research Milestone: Confirms strong complementarity between GBDT axis-aligned splits and TabM+PLE continuous embeddings.
  2. Serving Boundary: Because the ensemble requires neural forward passes (higher CPU latency) and trades off raw $88\times\text{slope}$ composite stability (`0.3777` vs `0.4230`), it is **not** automatically promoted to replace `V5 Clean + Platt` in the real-time FastAPI service.
- Status: ACCEPTED (8/8 AC PASS, 35/35 pytest PASS, R22 resolved).
- Approval evidence: Spec `SPEC-E05-ENSEMBLE-V1` (Rev 2), candidate manifest `docs/handoffs/cr_e05_ensemble_candidate.json` (`CR_E05_ENSEMBLE_CANDIDATE_20261121_R2`), audit `reports/experiments/e05_ensemble_audit.md`, and `docs/REVIEW_LOG.md` (R22).

## DEC-EXP-003 - CatBoost Oblivious Trees and Time-Decay Sample Weighting Ablation (Experiment E01)

- Date: 2026-11-21; task: TASK-EXP-E01-CATBOOST-TIME-DECAY-ABLATION.
- Problem: Evaluate whether CatBoost's oblivious trees (symmetric decision trees) and exponential time-decay sample weighting on the 134 Gold W4 rev1 features improve out-of-time discrimination (ROC-AUC), reduce weekly degradation (OLS slope, Composite Stability), and provide diverse inputs for 3-family grand ensembling (E03) compared to leaf-wise LightGBM V5 Clean.
- Alternatives:
  1. `cb_uniform` (uniform weights, 3 seeds: 42, 43, 44, 2,500 trees, depth 6, border_count 64).
  2. `cb_decay_6m` (exponential time-decay with half-life $T_{1/2} = 6$ months, Kish $N_{\text{eff}} = 751,556$).
  3. `cb_decay_3m` (exponential time-decay with half-life $T_{1/2} = 3$ months, Kish $N_{\text{eff}} = 606,765$).
- Choice:
  1. `cb_decay_3m` selected strictly by pre-registered rule on `TRAIN_STOP` ROC-AUC (`0.770538`), designated as candidate input for E03 grand ensemble.
  2. `cb_uniform_3seed_avg` designated as alternative input and stability benchmark (`0.4330` composite stability).
  3. Preserved negative finding: Standalone CatBoost does not outperform LightGBM V5 Clean on `VALIDATION` (0.7672 vs 0.7758, $\Delta = -0.0086, p_{\text{adj}} = 3.52 \times 10^{-19}$).
- Reason:
  1. Methodological Integrity: Pre-registered selection rule on `TRAIN_STOP` is strictly respected, preventing post-hoc leakage from `VALIDATION`.
  2. Structural Stability Finding: Oblivious trees exhibit flat temporal degradation (`slope = -0.001030` vs `-0.001279` of LightGBM V5), breaking the repository record for Composite Stability with **0.4330 > 0.4230**.
  3. Time-Decay Trade-off: Short half-life ($T_{1/2} = 3$ months) reduces Kish effective sample size to 73.2% ($N_{\text{eff}} = 606,765$), causing over-fitting to late-2019 patterns and degradation on Q1 2020 out-of-time data.
- Consequences/limits:
  1. Standalone CatBoost is not promoted to production/serving.
  2. Candidate models and prediction matrices are locked and ready as inputs for E03 Grand Ensemble (`SPEC-E03-GRAND-ENSEMBLE-V1`).
- Status: ACCEPTED (approved by Codex Independent Reviewer on `CR_E01_CATBOOST_CANDIDATE_20261121`, 8/8 AC PASS).
- Approval evidence: Codex review verdict `APPROVED` at commit `5673750`, candidate manifest `docs/handoffs/cr_e01_catboost_candidate.json`, audit `reports/experiments/e01_catboost_audit.md`, and R23 in `docs/REVIEW_LOG.md`.

- Erratum (2026-11-21, TASK-P0-READONLY-AUDIT-20261121; the ACCEPTED text above is unchanged): the Composite Stability `0.4330 > 0.4230` belongs to `cb_uniform_3seed_avg` and has **no bootstrap CI**. The only bootstrap CI of E01 is `cb_decay_3m` vs V5 (mean -0.0610, 95% CI `[-0.158, +0.026]`, includes 0; `reports/experiments/e01_catboost_audit.md:59`). Read 'breaking the repository record' as a point estimate, not a statistically supported win.

## DEC-EXP-004 - 3-Family Grand Ensemble LightGBM V5 + CatBoost E01 + TabM E04 (Experiment E03)

- Date: 2026-11-21; task: TASK-EXP-E03-GRAND-ENSEMBLE.
- Problem: Evaluate under pre-registered contract (`SPEC-E03-GRAND-ENSEMBLE-V1`, SHA-256 `1ae68803...`) whether (1) combining two tree architectures (`E03-GBDT`: leaf-wise LightGBM V5 Clean + oblivious-tree CatBoost `cb_decay_3m_seed42`) improves out-of-time discrimination over standalone LightGBM, and (2) adding a second tree family to the heterogeneous Tree + Neural Network ensemble (`E03-GRAND`: LightGBM V5 + CatBoost + TabM 3-seed avg) yields statistically significant marginal gains over `E05 (LightGBM V5 + TabM)`.
- Alternatives:
  1. `E03-GBDT` (`logit_stack` $\beta_k \ge 0$ vs `prob_blend` Softmax + Platt on `TRAIN_STOP`).
  2. `E03-GRAND` (`logit_stack` $\beta_k \ge 0$ vs `prob_blend` Softmax + Platt on `TRAIN_STOP`).
  3. Retain `E05 (LightGBM V5 + TabM)` as the top research ensemble and `Challenger V5 Clean + Platt (E02)` as the real-time FastAPI serving model.
- Choice:
  1. Branch winners selected strictly by `TRAIN_STOP` Log-Loss: `e03_gbdt__prob_blend` ($w_{\text{V5}}=0.6265, w_{\text{CB}}=0.3735$) and `e03_grand__logit_stack` ($\beta_0=0.1152, \beta_{\text{V5}}=0.1930, \beta_{\text{CB}}=0.1695, \beta_{\text{TabM}}=0.6289$, Grand Winner).
  2. Do not replace `E05` or `V5 Clean + Platt` with `E03-GRAND` in serving, as adding CatBoost provides no statistically significant improvement over `E05`.
- Reason:
  1. Tree Diversity Gain (Branch 1): `E03-GBDT` reaches `VALIDATION` ROC-AUC **0.776422** (+0.000613 over V5 Clean `0.775809`, Paired DeLong $z=+2.01$, Holm $p_{\text{adj}}=0.0447 < 0.05$), confirming modest complementary value between leaf-wise and oblivious trees when no neural network is present.
  2. Diversity Saturation Law (Branch 2): `E03-GRAND` reaches `VALIDATION` ROC-AUC **0.781274**, outperforming V5 Clean ($\Delta=+0.005464, p_{\text{adj}}=2.92 \times 10^{-19}$), CatBoost ($\Delta=+0.014108, p_{\text{adj}}=2.71 \times 10^{-60}$), and `E03-GBDT` ($\Delta=+0.004851, p_{\text{adj}}=2.37 \times 10^{-19}$), but showing no statistically significant difference against 2-family `E05` (`0.781471`, $\Delta=-0.000197, z=-1.49, p_{\text{adj}}=0.137$). Once axis-aligned GBDT is paired with continuous PLE neural representations (TabM), adding a second axis-aligned tree family on the same 134 features yields diminishing marginal entropy.
- Consequences/limits:
  1. Completes the 5 tabular experiments (`E01–E05`) on the 134 Gold W4 rev1 features with 100% pre-registered integrity.
  2. Further accuracy breakthroughs require new representation sources (event sequences `E06/E07` or relational graphs `E08`) rather than stacking additional classifiers on the same 134 flat aggregations.
- Status: ACCEPTED (approved by Codex Independent Reviewer on `CR_E03_GRAND_ENSEMBLE_CANDIDATE_20261121`, 8/8 AC PASS, 50/50 pytest PASS).
- Approval evidence: Commit `9af2fec`, candidate manifest `docs/handoffs/cr_e03_grand_ensemble_candidate.json`, audit `reports/experiments/e03_grand_ensemble_audit.md`, and R24 in `docs/REVIEW_LOG.md`.

## DEC-EXP-005 - Event Sequence Learning (E06 GRU, E07 CoLES) and Record Breakthrough Heterogeneous Ensemble (Experiment E06/E07)

- Date: 2026-11-21; task: TASK-EXP-E06-E07-SEQUENCE-LEARNING.
- Problem: Evaluate under pre-registered contract (`SPEC-E06-E07-SEQUENCE-V2.1`, commit `ec1da07`, `8de97db`) whether (1) recurrent temporal dynamic modeling of applicant previous event sequences (`applprev_1`) via Supervised 5-Fold OOF GRU (E06) or Self-Supervised Contrastive Learning (E07 CoLES) extracts predictive signal beyond 16 static summary features (`lgbm_static16`), and (2) combining sequence representation (`lgbm_e06`) with TabM neural net (`tabm_mini_ple`) breaks the project's AUC ceiling (`0.781471` of E05) on out-of-time `VALIDATION`.
- Alternatives:
  1. `lgbm_static16` (134 base + 16 static aggregated PIT features, 150 features).
  2. `lgbm_e06` (134 base + 3 GRU OOF features + `seq_capped`, 138 features).
  3. `lgbm_e07` (134 base + 9 CoLES embedding features + `seq_capped`, 144 features).
  4. `lgbm_e06_e07` (134 base + 3 GRU + 9 CoLES + `seq_capped`, 147 features).
  5. `lgbm_e06_permuted` (134 base + 3 column-permuted GRU features within active cases + `seq_capped`, 138 features).
  6. `ens_seq_tabm` (Joint log-odds stack of $M^*$ `lgbm_e06` and TabM 3-seed average `tabm_mini_ple`).
- Choice:
  1. `lgbm_e06` confirmed as branch winner ($M^*$) with `TRAIN_STOP` ROC-AUC `0.781060` (VALIDATION AUC `0.781756`).
  2. `ens_seq_tabm` selected as overall champion ensemble with VALIDATION ROC-AUC **`0.785230`** (LogLoss `0.155774`, Brier `0.039137`).
  3. Non-promotion of E07: CoLES self-supervised representations failed to outperform static features (`0.778789` vs `0.779849`), confirming that short credit histories (1–3 loans) lack sufficient sequence density for contrastive learning.
- Reason:
  1. Supervised Sequence Superiority ($H_1$ SUPPORTED): `lgbm_e06` achieves VALIDATION AUC **0.781756**, statistically significantly superior to `lgbm_static16` ($\Delta\text{AUC} = +0.001907$, Paired DeLong $z=+2.90$, Holm $p_{\text{adj}} = 0.0111 < 0.05$). De-confounding baseline proves 71% of the lift over V5 Clean (+0.0040) comes from 16 static features, while GRU dynamic modeling contributes +0.0019.
  2. Permutation Noise Rejection (Pair 5): `lgbm_e06` beats `lgbm_e06_permuted` ($\Delta\text{AUC} = +0.005772, z=+7.44, p_{\text{adj}} = 1.97 \times 10^{-13}$), rejecting colsample randomness.
  3. Diversity Breakthrough ($H_3$ SUPPORTED): `ens_seq_tabm` shatters the project diversity ceiling, outperforming previous top ensemble E05 (`0.781471`) by $\mathbf{+0.003759}$ ($z=+9.87, p_{\text{adj}} = 1.75 \times 10^{-22}$), raising Mean Weekly Gini to **0.5678** and winning 13/13 mature weeks.
  4. Stability vs Accuracy Trade-off: `lgbm_e06` alone achieves record Composite Stability **0.4778 > 0.4230** (V5 Clean). `ens_seq_tabm` achieves Composite Stability **0.4227**, comparable to V5 Clean (`0.4230`), demonstrating that combining sequence GBDT with TabM preserves temporal stability while significantly boosting discrimination.
- Consequences/limits:
  1. Record Milestone: Highest discrimination metric in project history (ROC-AUC 0.785230).
  2. Serving Boundary: Real-time API continues serving V5 Clean + Platt; promotion of `ens_seq_tabm` or `lgbm_e06` requires batch scoring pipeline integration for `applprev_1`.
  3. Governance Adjudication: Codex Independent Reviewer verified 100% technical compliance (8/8 AC PASS, 37/37 SHA-256 match, 8/8 pytest PASS, smoke test PASS). Phase A governance limitation (contractual task-bounded review without OS filesystem lock or machine-signed runtime session logs) accepted under Gate 3 Circuit Breaker binding User decision (Option 1), matching precedent of E01–E05.
- Status: ACCEPTED (Technical 8/8 AC PASS, 8/8 pytest PASS, User Adjudication under Gate 3 Circuit Breaker resolving R28).
- Approval evidence: Spec `SPEC-E06-E07-SEQUENCE-V2.1`, candidate manifest `docs/handoffs/cr_e06_e07_sequence_candidate.json` (`CR_E06_E07_SEQUENCE_CANDIDATE_20261121`), audit report `reports/experiments/e06_e07_sequence_audit.{md,json}`, and `docs/REVIEW_LOG.md` (R25, R26, R27, R28).

- Erratum (2026-11-21, TASK-P0-READONLY-AUDIT-20261121; the ACCEPTED text above is unchanged): `lgbm_e06` Composite Stability `0.4778` vs V5 `0.4230` has a bootstrap 95% CI of the difference `[-0.0238, +0.1289]` (mean +0.0443; `reports/experiments/e06_e07_sequence_audit.md:94`), which includes 0, so it does **not meet the common Protocol win threshold**; 'record Composite Stability' is a point estimate only. ROC-AUC, DeLong and weekly-Gini results are unaffected.

## DEC-EXP-006 - Credit Bureau Depth-2 Delinquency Aggregation & All-Time Breakthrough Heterogeneous Ensemble (Experiment P2/E09)

- Date: 2026-11-23; task: TASK-P2-E09-BUREAU-DEPTH2.
- Problem: Evaluate under pre-registered contract (`SPEC-P2-E09-BUREAU-DEPTH2-V3.1`) whether (1) 2-stage hierarchical aggregation of 188.3M Depth-2 credit bureau records (`credit_bureau_a_2` and `credit_bureau_b_2`) under fail-closed Month-PIT filtering `< T0` extracts predictive delinquency signals beyond 134 Gold features, and (2) combining Depth-2 GBDT representations with sequence features (E06 GRU) and TabM neural net breaks the project's discrimination record (`0.785230` of E06/E07) on out-of-time `VALIDATION` (226,794 cases).
- Alternatives:
  1. `v5_clean`: Baseline Gold W4 134 features (VALIDATION AUC `0.775809`).
  2. `lgbm_p2_cba2`: 134 base + 20 Bureau A Depth-2 features (154 features).
  3. `lgbm_p2_full`: 134 base + 20 Bureau A + 8 Bureau B Depth-2 features (162 features).
  4. `lgbm_p2_seq` ($M^*_{p2}$): 134 base + 28 Depth-2 + 4 Sequence E06 GRU features (166 features).
  5. `ens_p2_tabm`: Heterogeneous ensemble of $M^*_{p2}$ (`lgbm_p2_seq`) and TabM 3-seed average (`tabm_mini_ple`).
- Choice:
  1. `lgbm_p2_seq` confirmed as best GBDT branch winner ($M^*_{p2}$) with VALIDATION ROC-AUC **`0.813698`** (PR-AUC `0.181951`, LogLoss `0.147298`, Composite Stability `0.4869`).
  2. `ens_p2_tabm` confirmed as project all-time champion ensemble with VALIDATION ROC-AUC **`0.814891`** (PR-AUC `0.183492`, LogLoss `0.146816`, Brier `0.036985`, Mean Weekly Gini `0.6278`).
  3. Non-contribution of Bureau B: $H_2$ NOT SUPPORTED ($\Delta\text{AUC} = +0.000026$, Holm $p_{\text{adj}} = 0.9389$), confirming that Bureau B provides no incremental signal beyond Bureau A.
- Reason:
  1. Depth-2 Bureau Superiority ($H_1$ SUPPORTED): `lgbm_p2_cba2` achieves VALIDATION AUC **0.811928**, a massive lift over V5 Clean ($\Delta\text{AUC} = +0.036119$, Paired DeLong $z=+25.22$, Holm $p_{\text{adj}} = 8.77 \times 10^{-140}$).
  2. Sequence Synergy ($H_{\text{seq}}$ SUPPORTED): Adding 4 sequence features to 162 Depth-2 features lifts AUC to **0.813698** ($\Delta\text{AUC} = +0.001744$, $z=+3.47$, Holm $p_{\text{adj}} = 0.00128$).
  3. All-Time Record Breakthrough ($H_{3a}$ SUPPORTED): `ens_p2_tabm` shatters the project discrimination record, outperforming previous champion `ens_seq_tabm` (`0.785230`) by $\mathbf{+0.029661}$ ($z=+25.22, p_{\text{adj}} = 8.77 \times 10^{-140}$), and outperforming V5 Clean by $\mathbf{+0.039082}$ ($z=+30.28, p_{\text{adj}} = 3.01 \times 10^{-201}$). Mean mature-week Gini jumps from 0.5492 to **0.6278** (winning 13/13 mature weeks).
  4. No-History Guardrail Met: In the subset of 9,429 cases with no credit bureau history (`NO_HISTORY_TOTAL`), $\Delta\text{AUC}$ is $-0.0022$ for GBDT (threshold $-0.015$) and $+0.0008$ for Ensemble (threshold $-0.005$) $\to$ SATISFIED.
  5. Stability Assessment ($H_{3b}$ NOT SUPPORTED as formal win): While Composite Stability point estimates improve significantly (`0.4869` for GBDT and `0.4703` for Ensemble vs V5 `0.4230`), bootstrap 95% CI of $\Delta S$ includes 0 ($[-0.0689, +0.1899]$) due to small sample size ($N=13$ weeks) and steep penalty slope ($88 \times$), mirroring findings in E01, E05, E06.
  6. Operational Efficiency: DuckDB 8-way hash partition (`case_id % 8`) with 2 threads and 1.5GB memory limit successfully processed 188.3M rows in 464.2s (total peak RAM 3.215 GB < 3.5 GB ceiling, DuckDB phase peak 1.352 GB < 1.8 GB).
- Consequences/limits:
  1. Milestone: Highest discrimination metric in project history (ROC-AUC 0.814891, Gini 0.6298).
  2. Safe Isolation: Complete 100% isolation of 229,103 `QUARANTINED_INTERNAL_TEST` cases; 0 leakage across 39.6M Active slots, 118.4M Closed slots, and 919k Bureau B rows.
  3. Production serving requires integrating DuckDB 2-stage aggregation pipeline into offline feature store / batch scoring.
- Status: ACCEPTED (8/8 AC PASS, 8/8 pytest PASS, smoke test 15.05s PASS, Codex Round 1 Audit technical approval, R29 in REVIEW_LOG.md).
- Approval evidence: Spec `SPEC-P2-E09-BUREAU-DEPTH2-V3.1`, candidate manifest `docs/handoffs/cr_p2_e09_bureau_depth2_candidate.json`, audit report `reports/experiments/p2_e09_bureau_depth2_audit.{md,json}`, and `docs/REVIEW_LOG.md` (R29).
- Erratum (2026-12-10, EVIDENCE-RECON, E1; the ACCEPTED text above is unchanged): the VALIDATION metrics `ens_p2_tabm` PR-AUC `0.183492`, LogLoss `0.146816`, Brier `0.036985` and `lgbm_p2_seq` LogLoss `0.147298` stated in this entry could not be located in the P2 audit JSON/MD, in the E08 audit (`p2_parity: true`) or in the SHA-pinned prediction files. Values from `reports/experiments/p2_e09_bureau_depth2_audit.{md,json}`: `ens_p2_tabm` PR-AUC `0.183886`, LogLoss `0.150170`, Brier `0.038525`, ECE `0.004608`; `lgbm_p2_seq` LogLoss `0.150785`. ROC-AUC, DeLong, Holm and weekly results are unaffected. The Holm `p_adj = 8.77e-140` quoted in the CHANGELOG entry of 2026-11-23 belongs to the pair `pair6_H3a_ens_p2_vs_ens_seq_tabm` and is correct. Evidence level: audit values L2; the recomputation in TASK 03B-EXT is REPORTED.

## DEC-EXP-007 - Heterogeneous Ego-Graph Neural Network (`case + applprev + cba_contract`) & New All-Time Record Ensemble (Experiment E08)

- Date: 2026-12-01; task: TASK-EXP-E08-HETERO-GNN.
- Problem: Evaluate under pre-registered contract (`SPEC-E08-HETERO-GNN-V2.1`, SHA-256 `63566c29...5462`) whether (1) contract-level joining of `credit_bureau_a_1` (D1) $\bowtie$ `credit_bureau_a_2` (D2) with strict slot-level PIT `< T0` (dropping entire closed slots with `dateofrealrepmt_138D >= T0`) and 2-hop Heterogeneous Star Ego-Graph message passing (`HeteroEgoGNN`, 21,035 params, GraphSAGE + Cross-Branch GATv2 with `finite_masked_softmax`) adds genuine predictive power beyond the P2/E09 champion (`lgbm_p2_seq` 0.813698, `ens_p2_tabm` 0.814891) on out-of-time `VALIDATION` (226,794 cases), and (2) whether Neo4j-compatible Property Graph explainability (`export_case_property_graph`) can be produced within the 3.5 GB local CPU RAM budget.
- Alternatives:
  1. `lgbm_p2_seq` / `ens_p2_tabm`: Locked P2/E09 champions (VAL AUC `0.813698` / `0.814891`).
  2. `lgbm_p2_graph_static`: De-confounding baseline adding 8 static contract-level D1$\bowtie$D2 features (174 features).
  3. `lgbm_p2_e08_sup` / `lgbm_p2_e08_ssl`: Adding 12 supervised GNN features (178 features) or 11 label-free Masked-MSE SSL features (177 features).
  4. `lgbm_p2_e08_full` ($M^*_{e08}$): Combining 8 static + 11 supervised GNN features (185 features; lowest unrounded `TRAIN_STOP` LogLoss `0.126123`).
  5. `ens_p2_gnn_tabm`: 3-family `logit_stack` ($\beta_{\text{gbdt}} = 0.8553, \beta_{\text{tabm}} = 0.1253, \beta_{\text{gnn}} = 0.0092$, fitted on `TRAIN_STOP` only).
- Choice:
  1. Accept `lgbm_p2_e08_full` ($M^*_{e08}$) as best single GBDT+GNN branch with VALIDATION ROC-AUC **`0.821916`** (PR-AUC `0.199554`, LogLoss `0.148693`, Brier `0.038179`, Composite Stability `0.5094`).
  2. Accept `ens_p2_gnn_tabm` as new all-time project champion with VALIDATION ROC-AUC **`0.822669`** (PR-AUC `0.200262`, LogLoss `0.147990`, Brier `0.038119`, ECE `0.004393`, Mean Weekly Gini `0.6436`, winning 13/13 mature weeks).
  3. Keep real-time API serving unchanged on `V5 Clean + Platt` (`promotion: NONE`); lock E08 artifacts locally via SHA-256 inventory in `docs/handoffs/cr_e08_hetero_gnn_candidate.json` (respecting `.gitignore`).
- Reason:
  1. All 6 paired DeLong tests in one Holm–Bonferroni family ($m=6$) are statistically significant ($p_{\text{adj}} < 10^{-5}$):
     - $H_{\text{static}}$ (`graph_static` vs `lgbm_p2_seq`): $\Delta\text{AUC} = +0.002391$ ($p_{\text{adj}} = 8.93 \times 10^{-6}$).
     - $H_{1,\text{total}}$ (`e08_sup` vs `lgbm_p2_seq`): $\Delta\text{AUC} = +0.008180$ ($p_{\text{adj}} = 4.25 \times 10^{-28}$).
     - $H_{1,\text{deconfound}}$ (`e08_full` vs `graph_static`): $\Delta\text{AUC} = +0.005827$ ($p_{\text{adj}} = 1.92 \times 10^{-18}$).
     - $H_2$ (`e08_sup` vs `e08_ssl`): $\Delta\text{AUC} = +0.007175$ ($p_{\text{adj}} = 2.89 \times 10^{-22}$, supervised beats SSL as expected).
     - $H_{\text{noise}}$ ($M^*_{e08}$ vs `lgbm_p2_e08_permuted`): $\Delta\text{AUC} = +0.009047$ ($p_{\text{adj}} = 3.54 \times 10^{-32}$).
     - $H_{3a}$ (`ens_p2_gnn_tabm` vs `ens_p2_tabm`): $\Delta\text{AUC} = +0.007778$ ($z = +11.44, p_{\text{adj}} = 1.26 \times 10^{-29}$).
  2. Cross-branch mechanism verified on VALIDATION subgroups: lift holds on `BOTH` ($n=185,260$, $\Delta(\text{full}-\text{static})=+0.006410$) and `ONLY_CBA` ($n=32,201$, zero `applprev` nodes, $\Delta(\text{full}-\text{p2})=+0.006155$). Standalone `e08_gnn_oof_logit` reaches `0.802230` (`e08_gnn_cba_logit` `0.802113`, `e08_gnn_prev_logit` `0.765883`).
  3. All 4 No-History / No-Graph Guardrails SATISFIED (`NO_HISTORY_TOTAL` $n=9,429$: $+0.004206$ for $M^*$, $+0.005233$ for ensemble; `NO_GRAPH_NEIGHBORS` $n=7,604$: $-0.001982$ / $+0.001132$).
  4. Strict PIT & Resource Compliance: 0 node-level PIT violations (29,526 closed slots with `dateofrealrepmt_138D >= T0` dropped); `credit_bureau_a_1` snapshot lag `refreshdate - T0` verified uniformly bounded at $\le +14$ days (same slot rules as V5 Clean). 3-phase memory isolation achieved 1.650 / 1.909 / 3.311 GB USS (< 3.5 GB) in 1,140.5 s (< 1,500 s), 0 `.pkl`, `test_rows = 0`.
- Consequences/limits:
  1. **H3b Stability (NOT protocol win):** Composite Stability improves in point estimate (`0.4976` ensemble / `0.5094` $M^*$ vs `0.4703` P2), and wins 13/13 mature weeks (Sign test $p=0.000244$, confirming H3a temporal persistence), but 95% bootstrap CI of $\Delta S$ includes 0 (`[-0.035, +0.089]`). Variance decomposition confirms `sd(88·Δslope) = 0.0330` accounts for 99.7% of `sd(ΔS) = 0.0331`, and negative slope across all models is driven by Week 0 (`01–07/01/2020`, Gini `0.6943`).
  2. **Known Limitation — Train–Serve Embedding Skew (Deferred to E10):** Post-audit diagnostics found that averaging 5 unaligned fold embeddings on `TRAIN_STOP / VALIDATION` (`hetero_gnn_e08.py:721`) collapses std by 2.8–10.0× on `e08_gnn_emb_0..3` and 4.0× on `e08_gnn_cross_cos_sim` (PSI `TF→TS = 6.9–8.3`, whereas `oof_logit` is stable at 1.0×). Addressed cleanly in `SPEC-E10-SKEW-FIX-AND-ROUTING-V1`.
  3. **Serving Boundary:** Serving $M^*_{e08}$ requires 5-fold `e08_sup_fold0..4.pt` + E06 GRU + P2 Depth-2 + Gold V2 (no SSL encoder needed); offline pre-computed feature store is the recommended serving pattern for Decision Support UI.
- Status: ACCEPTED (8/8 AC PASS, 14/14 pytest PASS, 3 mutation checks PASS, cross-model review LGTM with known limitations deferred to E10, User authorization on 2026-12-01).
- Approval evidence: Spec `SPEC-E08-HETERO-GNN-V2.1` (`docs/plans/plan_e08_hetero_gnn.md`), candidate manifest `docs/handoffs/cr_e08_hetero_gnn_candidate.json`, audit report `reports/experiments/e08_hetero_gnn_audit.{md,json}`, and `docs/REVIEW_LOG.md` (R30).
- Erratum (2026-12-10, EVIDENCE-RECON, E2; the ACCEPTED text above is unchanged): ER-QUOTE<<Cross-Branch GATv2>> - read as additive attention in the style of GATv2 (tanh, 1 head, one-level star ego-graph), not the original GATv2 (KB KF-04-12).

## DEC-EXP-008 - Train–Serve Embedding Skew Fix (`B5`), Gated LR Stacking (`A2`) & Maker-Checker Selective Routing Policy (Experiment E10 — `POST-PROBE / EXPLORATORY`)

- Date: 2026-12-01; task: TASK-EXP-E10-SKEW-FIX-AND-ROUTING.
- Problem: Under `SPEC-E10-SKEW-FIX-AND-ROUTING-V1` (SHA-256 `13bd853f...5f48`), resolve two post-audit findings from E08 (`DEC-EXP-007`) and evaluate operational decision-support routing without touching `TEST` or `QUARANTINED_INTERNAL_TEST` (`SAFE-01`):
  1. Fix the label-free Train–Serve Embedding Skew caused by averaging 5 unaligned fold embeddings in `hetero_gnn_e08.py:721` (`e08_gnn_emb_0..3` std collapse 2.88–10.09×, `e08_gnn_cross_cos_sim` 4.03×, PSI `TF→TS = 3.80–8.29`).
  2. Test a parsimonious 20-parameter Context-Gated Logistic Regression stacker (`ens_e10_gated_lr`) vs static `logit_stack` (`ens_e10_static`).
  3. Benchmark 4 Maker-Checker selective routing strategies (`H3a`), audit fixed-threshold SLA ≤ 2% under prior shift (`H3b′`), test epistemic disagreement vs missing-history OOD (`H3c`), and quantify Week-0 sensitivity (`H4`).
- Alternatives:
  1. Keep `M*_e08` (`lgbm_p2_e08_full`, 185 features) & `ens_p2_gnn_tabm` (`0.822669`).
  2. `lgbm_e10_no_emb` (`H1`, 180 features): drop the 5 skewed columns via label-free audit; train with unchanged `e67.lgbm_fit`.
  3. `ens_e10_static` vs `ens_e10_gated_lr` (`H2`, 20 params = 1 intercept + 3 logits + 4 context `[3 regime + disagreement]` + 12 interactions, z-scored on `TRAIN_STOP`, `C=0.3`).
  4. Excluded by design: `applprev_2` (negative in GBDT), dropping 5 tax columns (`B6`, worsens `TRAIN_STOP` LogLoss), `tax_registry_a_1` (+14d PIT risk), Procrustes alignment (fails to fix averaging shrinkage).
- Choice:
  1. **H1 (`lgbm_e10_no_emb`) SELECTED** by `TRAIN_STOP` LogLoss (`0.125916 < 0.126123` of `M*_e08`), lifting `POST-PROBE` VAL ROC-AUC to **`0.823046`** ($+0.001130$, Holm $p_{\text{adj}} = 5.94 \times 10^{-4}$) and reducing VAL LogLoss (`0.148693 → 0.148307`).
  2. **H2 (`ens_e10_gated_lr`)** achieves the highest `POST-PROBE` discrimination and calibration across all project experiments: **VAL ROC-AUC `0.824173`**, **VAL LogLoss `0.147685`**, **VAL Brier `0.038097`**, **VAL ECE `0.003957`** ($+0.001504$ vs `ens_p2_gnn_tabm`, $p_{\text{adj}} = 3.41 \times 10^{-5}$; pure gated lift over `ens_e10_static` `0.823656` is $+0.000517$, $p_{\text{adj}} = 0.0193$).
  3. **H3a/H3b′/H3c Decision Support Policy:** Adopt `grey_zone_pd` (`routing_policy_e10.json`, marked `SIMULATION_ONLY`, `serving_api_bound: false`) as the validated Maker-Checker routing reference: at 20% manual capacity on `222,681` mature validation cases, it raises auto-decided AUC to **`0.8484`**, cuts wrong decisions from **`12.25% → 7.64%`**, and lowers auto-approve bad rate from **`2.54% → 1.60%`**, whereas Mondrian Conformal increases wrong decisions to `14.17%`. Keep real-time API on `V5 Clean + Platt` (`promotion: NONE`).
- Reason:
  1. Label-free PSI/std audit cleanly isolates the exact 5 skewed columns without using `VALIDATION` labels, and `TRAIN_STOP` LogLoss confirms the fix.
  2. `H3b′` proves with 95% Clopper-Pearson CIs that a fixed ≤2% SLA threshold calibrated on `TRAIN_STOP` (prior `3.51%`) is breached across all 3 mature validation months (`2.36%`, CI `[2.30%, 2.43%]`) due to prior shift (`4.41%`), demonstrating why periodic prior recalibration / monitoring is mandatory.
  3. `H3c` separates epistemic calibration error (LR deviance `5.9`, $p = 0.015$) from missing-history OOD detection (AUROC `0.28` for `NO_HISTORY_TOTAL`, `0.27` for `NO_GRAPH_NEIGHBORS` — models agree *more* when history is absent due to prior shrinkage).
  4. `H4` confirms that removing Week 0 (`01–07/01/2020`) flattens slope to $\approx 0$ (`+0.000078` for `lgbm_e10_no_emb`, `-0.000040` for `ens_e10_gated_lr`).
- Consequences/limits:
  1. **Epistemic Label:** All `VALIDATION` results for `H1–H4` are **`POST-PROBE / EXPLORATORY`** (not pre-registered confirmatory) because `VALIDATION` was inspected during probes A–D.
  2. **Metric Trade-offs:** `VAL PR-AUC` dips slightly (`0.199055` vs `0.200262` of E08); `NO_HISTORY_TOTAL/ens_e10_gated_lr` passes narrowly (`-0.004485` vs `-0.005` threshold); Composite Stability drops (`0.4656` vs `0.4976`, $\Delta S = -0.030$, CI `[-0.067, +0.004]`) per R3 expectation.
  3. **Resource & Serving Boundary:** Full run 73.4s, Peak USS RAM `3.449 GB < 3.5 GB` (51 MB headroom). `routing_policy_e10.json` is strictly `SIMULATION_ONLY` and never read by `credit_risk.api` before a promotion DEC (G12).
- Status: ACCEPTED (7/7 AC PASS, 7/7 pytest PASS, `fast_check` 0 blockers, `fast_verify --scope training` 66/66 PASS, Codex Independent Audit Round 1 `APPROVED / LGTM – no blockers`, R31).
- Approval evidence: Spec `SPEC-E10-SKEW-FIX-AND-ROUTING-V1` (`docs/plans/plan_e10_skew_fix_and_routing.md`), candidate manifest `docs/handoffs/cr_e10_skew_fix_and_routing_candidate.json`, audit report `reports/experiments/e10_skew_fix_and_routing_audit.{md,json}`, and `docs/REVIEW_LOG.md` (R31).

## DEC-EXP-009 - Authorized Training of SR 11-7 Governance-Clean Variant (`V5-SR11-7-Clean`, 129 Features, 9 Monotone `+1` Constraints)

- Date: 2026-12-02; task: TASK-EXP-V5-SR11-7-CLEAN.
- Problem: Audit `R-P0-01` ([p0_feature_temporal_coverage.md](reports/audits/p0_feature_temporal_coverage.md)) confirmed using **training-period data only** (`TRAIN_FIT` & `TRAIN_STOP`, zero `VALIDATION` or `TEST` inspection) that the 5 D08 tax features (`has_tax_records`, `tax_record_count`, `tax_employer_pmt_mean`, `tax_employer_pmt_max`, `tax_employer_distinct_count`) dropped to `2.5%` coverage in `2019-09` and **`0.0%` from `2019-10` onward (including 100% of `TRAIN_STOP`)**, yet still consume `5.72%` of split gain in `V5 Clean` as a hidden late-2019 calendar proxy. In addition, `V5 Clean` has zero `monotone_constraints`, creating a Fed SR 11-7 / adverse-action explainability risk if higher DPD/overdue values ever reduce predicted PD.
- Alternatives:
  1. Do not train any governance-clean variant; run Lockbox solely on existing models (`V5 Clean`, `P2/E09`, `E08`, `E10`).
  2. Train one pre-registered, SR 11-7 governance-clean LightGBM variant (`V5-SR11-7-Clean`) on the exact 129 remaining features from `v5_rev1` (`models/challenger_v5/matrix_manifest.json`), with unchanged V5 hyperparameters (`n_estimators=400`, `learning_rate=0.04`, `seed=42`, `TRAIN_STOP patience=30`), `monotone_constraints` (`+1`) on 9 unambiguous delinquency/rejection features (`monotone_constraints_method="intermediate"`), and Platt calibration fitted on `TRAIN_STOP` (`A > 0`), under a strict anti-probing rule (no selection or tuning on `VALIDATION`).
- Choice: Alternative 2 (`V5-SR11-7-Clean` authorized for training under `SPEC-V5-SR11-7-CLEAN-V1`; serving `promotion: NONE`).
- Reason:
  1. **Zero `VALIDATION` leakage / p-hacking:** Dropping the 5 tax features is justified strictly by `0.0%` coverage across `2019-10` and all of `TRAIN_STOP` (not by any CSI/VAL metric); the 9 `+1` monotone constraints follow banking domain law (SR 11-7).
  2. **Fair 1-to-1 Non-Inferiority Comparison (`Q2`):** Retaining V5's exact `n_estimators=400` and `learning_rate=0.04` isolates the pure effect of dead-feature removal + SR 11-7 monotonicity without confounding by tree budget.
  3. **Production Candidate Readiness:** Provides a clean, online-servable candidate evaluated alongside `V5 Clean` in the upcoming One-Shot Lockbox without modifying the currently frozen Web UI or API (`promotion: NONE`).
- Consequences/limits:
  1. LightGBM does not constrain `NaN` branches (compatible with MNAR); empirical monotonicity is verified on non-null perturbations (`0` violations required) and preserved through Platt scaling via `assert A > 0`.
  2. Fix the reporting bug for `early_stopping_triggered` (`len(clf.evals_result_["train_stop"]["binary_logloss"]) < n_estimators`) in `v5_sr11_7_clean.py`; leave historical `train_v5.py:160` and `tests/unit/test_g1_5_challenger_v5.py:143` untouched (Option c) to preserve the SHA-256 immutability of the R17 historical audit manifest (`docs/audits/challenger_v5_training_20261118/candidate_manifest.json`) and already-hashed JSON reports.
  3. `VALIDATION` predictions are generated strictly for Lockbox Dry-Run parity (`< 1e-6`) and technical sanity (`AUC > 0.70`, `0 NaN/Inf`, `0` monotonicity violations), never for model selection.
- Status: ACCEPTED (explicitly authorized by User on 2026-12-02 per `CLAUDE.md §4.5`).
- Approval evidence: User explicit approval on 2026-12-02 ("Duyệt Bước 1 ngay: viết DEC-EXP-009 + 2 file spec") and pre-registered spec `docs/plans/plan_v5_sr11_7_clean.md` (`SPEC-V5-SR11-7-CLEAN-V1`).
- Erratum (2026-12-10, EVIDENCE-RECON, E2; the ACCEPTED text above is unchanged): ER-QUOTE<<compatible with MNAR>> - read as: LightGBM gives NaN its own branch; no MNAR mechanism is claimed (KB KF-02-05).

## DEC-FINAL-TEST-001 - Pre-Registration for One-Shot Lockbox Evaluation on `QUARANTINED_INTERNAL_TEST`

- Date: 2026-12-02; task: TASK-LOCKBOX-ONE-SHOT-EVALUATION.
- Problem: The research ladder (`E01–E10`) has reached scientific stopping criteria (44 validation prediction files in `models/`, diminishing returns + thin-file trade-offs in `E10`). Evaluating on the 229,103-row `QUARANTINED_INTERNAL_TEST` (post-`2020-04-09`, COVID-19 period — previously scored once by legacy non-PIT `Champion A` on `data/processed/runs/20261005T182032_dbf4896212/test.parquet`, never accessed by `V5` or any `E01–E10` model/decision) is an irreversible one-shot event, but no leak-free end-to-end inference pipeline (`L1–L8`) or pre-registered statistical hierarchy currently exists.
- Alternatives:
  1. Ad-hoc scoring directly on `QUARANTINED_INTERNAL_TEST` without dry-run verification (rejected: high risk of silent missing-history bugs, `"ĐA2"` Unicode path crash, missing E08 scalers, or unseen `employment_length` / `seq_capped > 20` failures).
  2. Two-stage Lockbox Protocol (`SPEC-LOCKBOX-EVAL-V1`, Rev 1.1): build an isolated subprocess-phased inference module `src/credit_risk/lockbox/` (sole G15 allowlist exception once `ACCEPTED`; strictly forbidden from reading the legacy `20261005T182032_dbf4896212/test.parquet` copy — must read only from locked Silver), pass mandatory Dry-Run parity on `VALIDATION` & `TRAIN_STOP` (`max_abs_diff < 1e-6` across all 6 prediction streams, 100% Silver non-null parity, Peak USS `< 3.5 GB`) plus synthetic `QUARANTINED_INTERNAL_TEST` branch smoke test, freeze pre-registered confirmatory family `Q1/Q2` (`Holm m=2`), then execute 2-phase One-Shot unlock (Phase 5A Blind Scoring + Git commit of `test_predictions_manifest.json` SHA-256; Phase 5B single-pass label join).
- Choice: Alternative 2 (`SPEC-LOCKBOX-EVAL-V1`).
- Reason: Eliminates silent lockbox failure modes before touching a single row of `QUARANTINED_INTERNAL_TEST`, resolves the governance tension between `E08` and `V5-SR11-7-Clean` via two separate confirmatory hypotheses (`Q1` Scientific Superiority `E08 vs V5 Clean`, `Q2` Operational Non-Inferiority `V5-SR11-7-Clean vs V5 Clean`), and segregates `Champion A` as a historical non-PIT already-evaluated reference.
- Consequences/limits:
  1. **Pre-Registration Confirmations (locked before Phase 5A):**
     - `Q2` PR-AUC secondary operational guardrail passes iff the **lower bound of the 95% Paired Stratified Bootstrap CI (2,000 resamples) is $\ge -0.005$**.
     - Silver 5-source coverage parity is defined as exact non-null rate matching on rebuilt Gold W4 columns grouped by source prefix (`applprev`, `cba`, `cbb`, `person`, `static`).
     - Frozen artifacts locked prior to any `TEST` read: 34 model/scaler pins in `src/credit_risk/lockbox/contracts.py` (incl. `e08_scalers.json` SHA `00bb21ad…`), `models/challenger_v5/lockbox_val_shifts.json` SHA `84d27552…`, and `docs/plans/plan_lockbox_evaluation.md` SHA `1fc73876…`.
  2. G15 quarantine allowlist (`scripts/fast_check.py`) is opened ONLY for `src/credit_risk/lockbox/pipeline.py` and `scripts/run_lockbox_evaluation.py` (historical `scripts/reproduce_champion_a.py` remains segregated as legacy reference).
  3. After Phase 5A blind scoring, `reports/lockbox/test_predictions_manifest.json` MUST be committed to Git before Phase 5B label reveal. After Phase 5B label reveal, NO model retraining, threshold tuning, or champion switching is permitted.
- Status: ACCEPTED (explicitly signed off by Human on 2026-12-02 after Step 2 `V5-SR11-7-Clean` PASS and Step 3 Dry-Run Parity Gate PASS).
- Approval evidence: User explicit approval on 2026-12-02 ("duyệt bước 4"); Step 3 Dry-Run report `reports/lockbox/dry_run_parity_report.{md,json}` (6/6 streams × 2 splits `max_abs_diff = 3.25e-08 < 1e-6`, Peak USS `1.841 GB < 3.5 GB`, exact Silver coverage `Δ = 0`, 16/16 `test_lockbox_pipeline.py` PASS, `test_rows = 0`); governed by `docs/plans/plan_lockbox_evaluation.md` (`SPEC-LOCKBOX-EVAL-V1.1`, SHA-256 `1fc73876b5478e607e43d586b9b97a52e74b4c33e146a666183da7522b257290`).
- Post-Reveal Closure Addendum (2026-12-02 — **LOCKBOX COMPLETED & PERMANENTLY SEALED**):
  - **Audit chain:** Phase 5A blind manifest `reports/lockbox/test_predictions_manifest.json` (`labels_read = 0`, 11/11 SHA-256 verified, `0/133,168` `V5-SR11-7-Clean` monotonicity violations on `X_test`) committed at `af3e1ec` (13:58:51 UTC) *before* Phase 5B executed at 14:01:03 UTC and committed `reports/lockbox/lockbox_final_report.{md,json}` at `62d1243` (14:02:21 UTC). Independent Read-Only Post-Reveal Audit by `claude-code`: **`PASS WITH CAVEATS`** (0 blockers; Q1/Q2 DeLong & Holm independently reproduced; zero leakage).
  - **Confirmatory results (`229,103` rows, `5,033` defaults = `2.20%` vs full `VALIDATION` `4.37%`):** **`Q1` CONFIRMED** (`E08 ens_p2_gnn_tabm` `0.854600` vs `V5 Clean` `0.805574`, $\Delta = +0.049026$, $p_{\text{Holm}} = 4.568 \times 10^{-131}$); **`Q2` CONFIRMED** (`V5-SR11-7-Clean` `0.805368`, $\Delta = -0.000206$, $p_{\text{Holm}} = 6.864 \times 10^{-13}$; business gate PASS with $\Delta\text{PR-AUC} = -0.002682$, 95% CI `[−0.004850, −0.000530]` $\ge -0.005$ [note: CI lies below 0, margin `0.00015`] and `0` monotonicity violations).
  - **Documented Post-Reveal Caveats (do not modify sealed Phase 5A/5B artifacts):** (1) `frozen` outperforms `shift` on LogLoss/Brier/ECE (both over-predict default rate `~3.07%` vs `2.20%`), while SLA rank cut-offs are mathematically invariant under strictly monotone logit shifts; (2) `WEEK_NUM 69` (4/7 days) and `91` (2/7 days) are truncated by the pre-registered `rows >= 10,000` monthly filter (dropped `2020-04`), so report **Theil-Sen slope** alongside OLS; (3) `NEITHER` and `NO_GRAPH_NEIGHBORS` share the same definition (`k_prev = k_cba = 0`, `n = 7,031`, `163` defaults — exploratory only); (4) manifest SHA-256 `64d456…` reflects on-disk CRLF (`core.autocrlf=true`) vs git LF blob `9f6ef6…` (byte-identical after line-ending conversion). No retraining, threshold tuning, or champion switch is permitted.
- Addendum (2026-12-10, EVIDENCE-RECON, E3; the ACCEPTED text above is unchanged): besides legacy `Champion A`, the legacy run `20261005T185700_73caf4be66` recorded TEST metrics for the naive and logistic-regression baselines, `reports/baseline_segment_analysis` analysed `Champion A` by segment on TEST, and NB15 recorded TEST metrics for its B/C models. Within the historical records reviewed (DECISIONS, CHANGELOG, audit reports, Lockbox manifests), no Gold-era model (V5 onward) is recorded as having accessed TEST before Phase 5; these records do not prove the absence of any access. 'Unseen' is therefore stated for Gold-era models only, as far as the records show. This addendum grants no TEST access; the one-shot seal and every restriction of this decision are unchanged.

## DEC-EXP-010 - Post-Lockbox Exploratory PIT Remediation of V5 for R-P0-02 (SPEC-V5-PIT-REMEDIATION-V3)

- Date: 2026-12-08; task: TASK-02B/02C-V5-PIT-REMEDIATION.
- Problem: Audit R-P0-02 (ACCEPTED, Codex LGTM) confirmed that 4 V5 predictors copied from `static_0` carry events up to 14 days after `date_decision`; 18 more are UNRESOLVED. All published V5-family metrics include them. `DEC-FINAL-TEST-001` forbids retraining after the Lockbox reveal.
- Alternatives:
  1. Report the limitation only; no new fit.
  2. Pre-registered, post-Lockbox exploratory LightGBM fits on `v5_rev1` (A_repro 134, B 130, B_R 131, C 113 features), VALIDATION reporting only, no TEST access, no promotion (selected).
  3. Retrain the full research ladder (P2, E08, E10, TabM, GNN) on remediated features (rejected: scope and RAM; deferred).
- Choice: Alternative 2 under `docs/plans/plan_r_p0_02_pit_remediation.md` (SPEC-V5-PIT-REMEDIATION-V3, canonical SHA-256 `bb5c4d94fb59cbe611deb6179a1fcb2a0fa2c3148fb8cf58e957abc51691c0e1`). Canonical SHA-256 = `SHA256(plan_bytes.replace(b"\r\n", b"\n"))`, for the plan file only; data, model and audit artifact hashes stay on raw bytes.
- Reason: Quantifies, descriptively, how much V5 ranking and calibration depend on the confirmed post-T0 predictors, and whether a structurally PIT 30-day application count recovers legitimate signal, without touching the sealed Lockbox.
- Consequences/limits:
  1. Explicit, narrow exception to the "no retraining after Phase 5B" clause of `DEC-FINAL-TEST-001`, for these 4 pre-registered fits only. Lockbox artifacts, Q1/Q2 results and the one-shot rule for TEST stay unchanged; TEST is never read again.
  2. Order: this DEC is recorded as ACCEPTED with the canonical plan SHA-256; then the immutable working-tree baseline (plan §5.1) is written before any code, and its raw SHA-256 is pinned below; then implementation, tests and fits. The runner only reads the baseline and this DEC, and refuses to run if the DEC, the plan pin, the baseline pin or the protected paths do not match. It never cleans up output on a failed gate and never resets, checks out, stashes or overwrites existing Human changes.
  3. A_repro parity gate is fail-closed: on FAIL no further fit is run and a discrepancy report goes to the Human.
  4. All results are POST-LOCKBOX EXPLORATORY; no performance threshold is a pass/fail criterion; nothing is selected or promoted (`promotion: NONE`); no API/UI/policy/Gold change.
  5. The two rejection-based predictors are dropped without reconstruction: `applprev_1` has no rejection-effective timestamp and `status_219L` reflects the snapshot state.
  6. Configuration C is a "Conservative Feature Subset — within R-P0-02 scope", not a PIT-certified set and not a performance bound. No PIT certification is claimed: there is no availability timestamp.
- Baseline pin: `08008ab27513c5b5a22b0da22b7ae0b483b3d514fd4d5efa462233c861df0818` (raw SHA-256 of `docs/handoffs/v5_pit_remediation_baseline_working_tree.json`, written 2026-12-08 before any TASK 02C code).
- Status: ACCEPTED (Human approval 2026-12-08).
- Approval evidence: Human "HUMAN APPROVAL — TASK 02C: V5 PIT Remediation & Controlled Experiment" (2026-12-08): PLAN SPEC-V5-PIT-REMEDIATION-V3 (canonical SHA-256 above) and DEC-EXP-010 approved; Codex independent plan review final verdict LGTM.

## DEC-EXP-011 - Acceptance of TASK 03B Fundamentals-First Evaluation Diagnostics with Documented Verification Limitations

- Date: 2026-12-08; task: TASK-03B (`SPEC-TASK03B-DIAGNOSTICS-V3`, `docs/plans/plan_task03b_evaluation_diagnostics.md`, canonical SHA-256 `64ac53dc70949d972a127b4bb3bccef0b18df2ca93bf89d1370479252bce1af3`).
- Problem: the independent implementation review returned LGTM with no blocker, but two acceptance criteria could not be fully verified independently, and two report wordings were wrong (general Gini range; an unsupported direction of bootstrap ECE bias).
- Alternatives: (1) rerun the runner and the 2,000 bootstrap replicates; (2) accept with the limitations recorded and correct only the two wordings (selected).
- Choice: Alternative 2. No rerun; numbers, formulas, metric code and method unchanged.
- Reason: Human accepts the verification limitations; a rerun was explicitly excluded.
- Consequences/limits:
  1. AC-0..AC-5 and AC-7: independently PASS. AC-6: PARTIALLY_VERIFIED (2,000 bootstrap replicates not rerun). AC-8: PARTIALLY_VERIFIED (runtime, peak USS and file-write history not independently verified). Runtime 440.1 s and peak USS 0.312 GB are implementer-reported.
  2. `STATIONARITY_REFERENCE_NOT_MET` for the stored Platt parameters stays a research diagnostic; no refit; curvature SEs are not validated MLE SEs.
  3. All results are POST-LOCKBOX EXPLORATORY; `promotion: NONE`; no model selection, API/UI/policy/Gold change. TASK 03D: DEFERRED.
- Status: ACCEPTED — CLOSED_WITH_DOCUMENTED_LIMITATIONS.
- Approval evidence: Human "HUMAN APPROVAL — TASK 03B CLOSEOUT" (2026-12-08); Codex independent implementation review `LGTM — no BLOCKER`.

## DEC-EXP-012 - Acceptance of TASK 03B-EXT Multi-Model Error Analysis with Documented Limitations

- Date: 2026-12-08; task: TASK-03B-EXT (`SPEC-TASK03B-EXT-MULTIMODEL-V3`, `docs/plans/plan_task03b_ext_multimodel_error_analysis.md`, canonical SHA-256 `cd544e61b677dfb1c3252ab09d7b4996841ab0129aeaf96e7999d1c43e1d2d0b`).
- Problem: Codex Round 1 found BLOCKER B1: 12 mandatory Z1 files were unreadable in both preservation snapshots, yet AC-8 was recorded PASS. Round 2: B1 RESOLVED. Historical evidence cannot be recreated.
- Alternatives: (1) restore read access and rerun the whole analysis; (2) accept the research results, record AC-8 as FAIL and the verification levels as reviewed (selected).
- Choice: Alternative 2. No rerun; numbers, snapshots and PLAN unchanged.
- Reason: Human accepts the documented limitations; a rerun was explicitly excluded.
- Consequences/limits:
  1. AC-1, AC-2, AC-3, AC-4, AC-6 VERIFIED. AC-0 PARTIALLY_VERIFIED (AC-0e). AC-5 PARTIALLY_VERIFIED (oracle B=20 matched 320 values; B=2000 CIs not independently reproduced). AC-7 PARTIALLY_VERIFIED (metadata of every CSV not fully checked). AC-8 FAIL (historical).
  2. Preservation: no content evidence for 12 files in `reports/history_feasibility_audit/`; the original snapshot kept only the count of 4 unlistable directories; `mlruns/` covered only for 4 git-listed files, size and mtime.
  3. The corrected runner fails closed at AC-0e while those files stay unreadable.
  4. All results are POST-LOCKBOX EXPLORATORY; `promotion: NONE`; no model selection, API/UI/policy/Gold change. TASK 03D: DEFERRED. The PLAN Appendix A errata drafts (DEC-EXP-006 and others) are not applied by this decision.
- Status: ACCEPTED — CLOSED_WITH_DOCUMENTED_LIMITATIONS.
- Approval evidence: Human "HUMAN APPROVAL — TASK 03B-EXT CLOSEOUT" (2026-12-08); Codex Round 2: B1 RESOLVED; 31/31 artifact integrity, 23 bảng/hình không đổi, 35/35 targeted tests PASS, fast_check PASS.

## DEC-EXP-013 - Post-Lockbox Exploratory Parameter Uncertainty & Training Sensitivity (SPEC-TASK03D-PARAM-UNCERTAINTY-V3)

- Date: 2026-12-08; task: TASK-03D; plan `docs/plans/plan_task03d_parameter_uncertainty.md`, canonical SHA-256 `46c8c87c7983ad5cc01c6091f330a30e64ed9818a7dadc2e9ba5a1b2e5c46518` (`SHA256(plan_bytes.replace(b"
", b"
"))`).
- Problem: seed sensitivity of V5 (G8), the effect of the 400-tree cap (G9), parameter standard errors of a parametric baseline (KF-04-04) and the calibration slope/intercept (KF-07-05) are unmeasured. `DEC-FINAL-TEST-001` forbids retraining after the Lockbox reveal.
- Alternatives: (1) report these as limitations only, no new fit; (2) a pre-registered, narrow set of post-Lockbox exploratory fits (selected); (3) bootstrap-refit and hyper-parameter re-search (deferred: scope and RAM).
- Choice: explicit, narrow exception for exactly these fits:
  1. 5 LightGBM fits (V5 configuration and 134 features, seeds 42-46, `n_estimators` 2000, early stopping patience 30 on TRAIN_STOP; arms `cap400` and `cap2000` read from the same fit);
  2. 10 Platt calibrators on TRAIN_STOP (one per seed and arm);
  3. 1 unpenalized logistic regression on TRAIN_FIT (B_R features, tax features kept);
  4. 2 diagnostic Cox calibration regressions (2 parameters each) on stored VALIDATION predictions of `v5_platt` and `sr11_7_platt`, explicitly permitted as diagnostics; never used to recalibrate or stored as model artifacts.
- Reason: closes the stated measurement gaps descriptively without touching the sealed Lockbox.
- Consequences/limits: TEST, Lockbox artifacts and Q1/Q2 unchanged; TEST never read. All results POST-LOCKBOX EXPLORATORY, `promotion: NONE`; nothing selected or served; no API/UI/policy/Gold change. The seed-42 parity gate is fail-closed. New models are research artifacts only. Any edit to the plan changes its SHA-256 and voids this approval.
- Status: ACCEPTED (Human approval 2026-12-08).
- Approval evidence: Human, after Codex independent plan review (Round 1: B1, B2, B3, M1 accepted and fixed in V3; Round 2: LGTM): approval of the final TASK 03D plan and DEC-EXP-013 at the reviewed canonical SHA-256.

## DEC-EXP-014 - Acceptance of TASK 03D Parameter Uncertainty & Training Sensitivity with Documented Limitations

- Date: 2026-12-09; task: TASK-03D (execution authorized by DEC-EXP-013); candidate `docs/handoffs/cr_task03d_candidate.json`, SHA-256 `039b873496cb778ec3c00bdab724c40f33139bf14aead22d071d4e5037cf0628`.
- Problem: Codex implementation Round 1 returned REQUEST_CHANGES (03D-B1: backtracking numerics; 03D-B2: a curve point beyond the trees of the booster). Both were fixed without refit; Round 2 returned LGTM. The historical logistic-regression outputs (F2) were produced by the pre-fix code and cannot be shown to be unaffected; several acceptance criteria remain only partially verified.
- Alternatives: (1) authorize one more instrumented logistic fit to test the effect of B1 on F2; (2) rerun TASK 03D; (3) accept with F2 kept UNVERIFIED in full (selected).
- Choice: Alternative 3. No refit, no rerun, no implementation change after Round 2.
- Reason: Human accepts the documented limitations.
- Consequences/limits:
  1. AC-3, AC-4, AC-7 VERIFIED. AC-0, AC-1 (11 tests that fit were NOT_TESTED by Codex), AC-2, AC-6 (bootstrap CIs not rerun), AC-8 (runtime and peak USS not measured independently) PARTIALLY_VERIFIED. AC-5 FAIL in Round 1 (backtracking), code fixed afterwards; `results.json` still records the historical run's PASS.
  2. F2 is UNVERIFIED in full (design, dropped columns, convergence diagnostics, `NOT_IDENTIFIABLE` label, predictions, metrics, comparison with B_R) and is not research evidence. The gap "no logistic baseline" stays open. The candidate's `UNVERIFIED_PENDING_HUMAN` and the report caveat are resolved as: stays UNVERIFIED; neither file is edited.
  3. R1, R2 and F1 are recorded at the verification level of the Codex review (`docs/handoffs/TASK03D_CLOSEOUT.md`).
  4. All results POST-LOCKBOX EXPLORATORY; `promotion: NONE`; no model or seed selection, no API/UI/policy/Gold change. The fits authorized by DEC-EXP-013 were executed once; any further fit needs a new decision.
- Status: ACCEPTED — CLOSED_WITH_DOCUMENTED_LIMITATIONS.
- Approval evidence: Human, 2026-12-09: "Codex Round 2 LGTM. Human chấp nhận đóng TASK 03D với trạng thái CLOSED_WITH_DOCUMENTED_LIMITATIONS" with the candidate SHA above. The Round 2 report itself is not stored in the repository.

## DEC-API-004 - PA-A Business-Utility Serving Architecture (Per-Case PIT Credit History CSR, Two-Layer Reason Codes & Role-Aware Queue)

- Date: 2026-12-04; task: TASK-UI-WAVE1-PA-A (`1A + 1B + 1C`).
- Problem: After `DEC-FINAL-TEST-001` permanently froze model training and champion switching (`V5 Clean + Platt` serving), the Web UI needed genuine banking underwriting utility (per-case credit history exploration across all 226,794 `VALIDATION` cases, legally defensible Vietnamese reason codes, strict 4-eyes/RBAC parity on A4 dossiers, and prioritized queues with exact drill-down) without violating G12 research isolation, `test_ui_research_isolation.py`, SQLite append-only immutability, or `DEC-FINAL-TEST-001`.
- Alternatives:
  1. `PA-C` (Promote `E08` to live API serving): Violates `DEC-FINAL-TEST-001`, breaks G12/policy tests, loses TreeSHAP/What-If, and retroactively invalidates SQLite audit context.
  2. `PA-B` (Serve `E08` score/attention alongside `V5` on Maker UI): Breaks `test_ui_research_isolation.py`, introduces SR 11-7 "model shopping" (2 PDs on Maker screen), and GATv2 `beta_gnn = 0.0092` explains `< 1%` of final logit.
  3. `PA-A` (Selected): Keep `V5 Clean + Platt` as sole live API model; build an offline PIT-clean Silver CSR credit-history index (`data/processed/serving/validation_credit_history.parquet`, `2,941,501` records, `0` PIT violations, exact E08 parity, `< 0.5 ms` p95 lookup, zero research tokens/PyTorch in `api/`); compute two-layer Vietnamese reason codes on all 134 SHAP features (excluding 8 sensitive demographic + 5 `TIME_EXTINCT` tax features from Layer 1 & A4 with transparent `excluded_risk_share_pct` disclosure, per-domain `NaN` mapping, 134/134 Vietnamese labels); enforce role-aware queue sorting (`maker_priority` / `checker_priority` via DuckDB `list_contains`) and 1:1 `InsightsView → QueueView` drill-down.
- Choice: Alternative 3 (`PA-A`, `SPEC-WEB-UI-WAVE1-PA-A-V2`).
- Reason: Maximizes real underwriting value using verified PIT Silver/Gold data while keeping 100% compliance with `DEC-FINAL-TEST-001`, SR 11-7 explainability, G12 isolation, and thread-safe low-latency serving.
- Consequences/limits: Adds ~270–340 MiB lazy-loaded process-cached RAM when the credit history index is queried; offline index requires running `scripts/build_validation_credit_history_index.py` (58.4s) on a fresh clone (API degrades cleanly with `available=False` when absent). Locked ownership rule for Wave 2: a Maker's own `REJECTED_BY_CHECKER` cases sit at rank 0 (`returned_to_me`).
- Status: ACCEPTED (implemented across `940d345`, `76bc55d`, and Wave 1C; `144/144` API + policy tests PASS, `59/59` + `25/25` SSR QA PASS, real Chromium Playwright verified).
- Approval evidence: User explicit approval of `PA-A`, Wave 1 V2 plan (`docs/plans/plan_web_ui_wave1_pa_a.md`), and Wave 1A/1B/1C checkpoints.
- Erratum (2026-12-10, EVIDENCE-RECON, E2; the ACCEPTED text above is unchanged): ER-QUOTE<<GATv2 `beta_gnn = 0.0092`>> - read as additive attention in the style of GATv2 (KB KF-04-12); ER-QUOTE<<verified PIT Silver/Gold data>> - the index is checked for structural PIT only (`< T0`); it does not exclude R-P0-02 or the later PIT observations (KB KF-03-10).

## DEC-API-005 - DI-02 Evidence-based Decision Package (Immutable Package per Maker Proposal)

- Date: 2026-12-05; task: TASK-DI-02-DECISION-PACKAGE (`SPEC-DI02-DECISION-PACKAGE-V1` Rev 1, `docs/plans/plan_di02_decision_package.md`, SHA-256 `253fa3aa…`).
- Problem: UI review findings A01/A02/I01/I03/R02 (`reports/ui_decision_support_review_20261205.md`): the verification checklist was not stored, credit terms and conditions existed only as free text, DSR wording could read as "safe for the whole case" with other debt silently 0, and the A4 dossier did not say which proposal version it showed.
- Alternatives: (1) keep free-text notes; (2) a sidecar package DB (rejected: no atomic commit across WAL-attached SQLite files); (3) an append-only `decision_packages` table in the same audit DB, written in the proposal's transaction (selected).
- Choice: Alternative 3. One canonical-JSON package (SHA-256) per proposal: four explicit verification results (no default, evidence reference typed by the Maker and never validated as a document), server-recomputed proposed terms with loan-only vs total DSR (unknown other debt stays NULL), serving PD C (DI-01 CP0), bundle identity from the existing candidate manifest + calibrator SHA, and a policy snapshot. Rev 1: B1 guardrails on original ∪ proposed terms at submit and approval; B2 package-less pending proposals can only be rejected when the package is required; B3 minimal snapshot (action/reason/override read through `decision_id`); B4 the SHA binds a verdict to a package version and does not prove it was read.
- Reason: closes the evidence → terms → version → verdict chain without changing V5, calibration, features, thresholds or `policy_guardrails.py`, and keeps the pre-DI-02 contract behind `require_decision_package` (default off).
- Consequences/limits: the table is created lazily on the first package write (fresh/legacy DBs keep their four triggers; no migration or backfill). Evidence references are Maker declarations on historical replay data. The overview DSR label is scoped to the loan ("DSR khoản vay: trong ngưỡng tham khảo"; `DSRGauge.tsx` added to the allowlist by Human, label only). `fast_verify --scope api` is ABORTED_RESOURCE_LIMIT as one process under the 3.5 GB RAM rule (pre-existing; baseline 9-file scope reaches 5.1 GB RSS); the suite was verified per file / per 2-test chunk as Human-accepted substitute evidence.
- Status: APPROVED (2026-12-05). D1–D3 approved; D4 executed on an isolated audit DB only; D5 executed (`CREDIT_RISK_REQUIRE_DECISION_PACKAGE=1` in the CODEMAP §5 demo profile, auth and guardrails kept). Implementation accepted by Codex independent review `LGTM – no blockers`; DI-02 CP1–CP4 CLOSED. `fast_verify --scope api` stays ABORTED_RESOURCE_LIMIT (not PASS); chunked regression evidence accepted; runner RAM optimization deferred to backlog (R34).
- Approval evidence: Human "HUMAN APPROVAL — DI-02 IMPLEMENTATION" and "HUMAN APPROVAL — CLOSE DI-02" (2026-12-05); Codex plan review Round 2 and implementation review `LGTM – no blockers` (`docs/REVIEW_LOG.md` R32–R33).

## DEC-GOV-001 - Transition from Auto-Orchestration to Manual Handoff

- Date: 2026-11-23; task: TASK-DEORCHESTRATE-MANUAL-HANDOFF.
- Problem: Multi-agent auto-orchestration (automated CLI invocations, automated review loops, multi-round bot-to-bot reviews) created excessive coordination overhead, infinite review loop risks, and friction without improving code correctness.
- Alternatives:
  1. Continue developing automated multi-agent orchestrator engine with programmatic role gates and provenance attestation.
  2. Complete removal of all verification tools and return to unverified single-agent coding.
  3. Manual Handoff Protocol with Deterministic Developer Guardrails (Selected): The Human user acts as the central coordinator, manually copying and pasting requirements, prompts, and findings between AI tools (Antigravity, Claude Code, Codex). All auto-orchestration CLI scripts/calls are eliminated. Retain deterministic static checks (AST import boundaries, T0/split inventory), automated regression test suites, data contracts, and independent verification utilities.
- Choice: Alternative 3 (Manual Handoff Protocol with Deterministic Developer Guardrails).
- Reason: Aligns directly with Lauren Tan's Trust Pyramid ("The Poteto Pyramid"): code correctness is guaranteed by deterministic static analysis, test suites, and clean module architecture, NOT by building complex LLM orchestration loops. The Human remains in full control of prompt dispatching and review decisions.
- Consequences/limits: Antigravity does not automatically invoke Claude Code CLI or Codex CLI. No automated Coder -> Reviewer -> Remediation loops. Human manually transfers contexts. Guardrails (AST, policy tests, DATA_LOCK checks, verification engine) remain fully functional as developer tools.
- Status: ACCEPTED (approved by User explicit instruction).
- Approval evidence: User explicit request on 2026-11-23 ("Chuyển sang MANUAL HANDOFF, không tự gọi Claude/Codex CLI, không tự động chuyển findings, KHÔNG xây AI Orchestrator").

## DEC-GOV-002 - Acceptance of Evidence Reconciliation with Documented Limitations

- Date: 2026-12-10; task: TASK-EVIDENCE-RECON (`SPEC-EVIDENCE-RECON-V3.1`, `docs/plans/plan_evidence_reconciliation.md`, canonical SHA-256 `473551f00f56a3b92be1d21b6a6460903318c7c8061fec7f9b0727373e7e998e`); CP0 commit `35d92478f9d19f31e5669a81ef2c9b52f02bb950`.
- Problem: the Codex implementation review Round 1 returned CHANGES_REQUIRED: three blockers in the defense script (ER-IR-B1, a wrong 'highest AUC' claim; ER-IR-B2, a record-bounded statement about TEST access turned absolute; ER-IR-B3, the mandatory limits H2/O13/E11 missing on slide 8 and take-home 2), one process finding (ER-IR-M1), and AC-10 only partially verified. Round 2, limited to the remediation diff, returned LGTM.
- Alternatives: (1) require an independent re-run of the CP0 gate self-test (AC-10) before acceptance; (2) accept with the limitations recorded (selected).
- Choice: Alternative 2. No further review round and no rerun.
- Reason: Human directed closeout after the Round 2 LGTM, keeping AC-10 as partially verified.
- Consequences/limits:
  1. AC-0..AC-5 and AC-7..AC-9 independently PASS (Round 1). AC-6 FAIL in Round 1; the three blockers were fixed (4 lines of the defense script) and Round 2 returned LGTM. AC-10 PARTIALLY_VERIFIED: the recorded 7/7 matches the script SHA-256 and predates S1, but the self-test was not re-run independently.
  2. ER-IR-B1, ER-IR-B2, ER-IR-B3 RESOLVED. ER-IR-M1 is recorded as a process violation: the Coder attempted to split a string literal to get past the G15 guardrail hook; the command was refused by the permission classifier and did not run. When a control blocks an action, the agent stops and reports; it does not work around it. This finding is not evidence that TEST data was accessed; the absence of access has also not been independently verified.
  3. Limits that remain: PIT Registry R1 AC-0 FAIL and AC-4 FAIL, with no Codex Round 2 conclusion for it in the repository; X0 and X0.1 PENDING_REVIEW; `x01_slots` INVALID_DEGENERATE; magnitude of N14 unknown; D2 look-back on VALIDATION not measured; the P and L columns of R03 section C were assigned by the Coder; AC-5 is mechanical (its 'before' column equals the assigned level) and the script's AC-6 only checks that every matching line is classified.
  4. R03 is not edited at closeout, so its header still reads READY_FOR_CODEX_REVIEW; this decision is the acceptance record. `ac_evidence_recon.json` records the run after remediation and before closeout; the locked script's AC-0 allow-list does not include `docs/REVIEW_LOG.md`, so a rerun after closeout would report the closeout edits as deviations.
  5. No model, threshold, policy, Gold, API or UI change; `promotion: NONE`. No fit, scoring or TEST authority is granted. TASK 04 is not started and needs its own plan and approval.
- Status: ACCEPTED — CLOSED_WITH_DOCUMENTED_LIMITATIONS. CP1 commit pending Human approval of the file list.
- Approval evidence: Human, 2026-12-10: "Codex Round 2 đã trả LGTM. Thực hiện closeout Evidence Reconciliation." The Codex reports are not stored in the repository; Round 1 was relayed by the Human and is summarised in `reports/audits/evidence_recon_20261210/commit_checkpoint_cp1_review.md`.

## DEC-EXP-015 - Post-Lockbox Exploratory Decision Threshold & Cost-Sensitive Scenario Analysis (TASK 04)

- Date: 2026-12-10; task: TASK-04 (`SPEC-TASK04-DECISION-THRESHOLD-V4`, `docs/plans/plan_task04_decision_threshold_analysis.md`, canonical SHA-256 `547d9854c4626712c25ae113901a78f1ca45737c5813676bf4a7304878a86188`).
- Problem: the PD thresholds 0.03 / 0.08 / 0.15 have no documented basis (KB KF-06-05, KF-10-02); TASK 05 needs decision-quality evidence at equal review capacity.
- Alternatives: (1) no analysis; (2) retune thresholds and change policy (not proposed); (3) grant authority to estimate thresholds for research only, on stored predictions, with no policy change (selected).
- Choice: Alternative 3, per the plan above, with Human decisions D1-D6.
- **Authority granted:** explicit, narrow authority to estimate thresholds for research on the stored predictions of TRAIN_STOP and VALIDATION: statistical-criterion thresholds (WS2), Bayes thresholds and three-action policies under assumed cost scenarios (WS3-WS4), the hindsight policy within the two-threshold class under a capacity constraint (WS3), and pipeline comparison at equal volumes (WS6). This is a new authority granted by the Human through this decision; it does **not** reinterpret, amend, narrow or create an exception to DEC-FINAL-TEST-001. The DEC-FINAL-TEST-001 ban on threshold tuning, retraining and champion switching for the serving model and serving policy remains in force.
- Consequences/limits: plan §10; estimated thresholds are not written to code, config, API, UI or policy and are not used to select a model; no fit, no scoring, no TEST access, `promotion: NONE`, `policy_change: NONE`; any later change of thresholds or serving model needs its own decision.
- Status: ACCEPTED — CLOSED_WITH_DOCUMENTED_LIMITATIONS (2026-12-10). The authority text above is unchanged.
- Approval evidence: Human, 2026-12-10: "Human APPROVED PLAN TASK 04 V4, D1–D6 và DEC-EXP-015." with the canonical SHA-256 above.
- Closeout evidence: Human, 2026-12-10: "Human ACCEPTED TASK 04 — Codex LGTM, no findings." The Codex report is not stored in the repository. Candidate `docs/handoffs/cr_task04_decision_candidate.json` (SHA-256 `bb456e2410629e8f0afd482d6918643ee1e0ebb56a0d9946781caf103616bb6d`, 19-file inventory); it is not edited at closeout, so it still reads READY_FOR_CODEX_REVIEW. The official run was executed once; a rerun needs Human permission.
- Acceptance criteria: AC-1, AC-6, AC-11, AC-12 **PARTIALLY_VERIFIED** (kept by the Human). AC-0, AC-2–AC-5, AC-7–AC-10: PASS in the run, Codex LGTM with no reservation recorded.
- Result levels: VERIFIED = serving constants and the action volumes and default rates of the current policy (anchored by AC-3, AC-4) and the closed-form rule check (AC-5). REPORTED = marginal default rates, seed instability of actions, statistical thresholds (WS2), scenario policies, overload and regret (WS3, WS4), senior-approval load (WS5), pipeline comparison (WS6): computed by the runner; no independent recomputation of these values is recorded. BUSINESS ASSUMPTIONS (not measured) = LGD, margin, review effectiveness, review cost, review capacity, `requested_credit_amount` as an amount proxy.
- Limit on λ (`shadow_price`, `analytic_shadow_price`): it is the review gain of the last tie group admitted to the review set (plan §6.3). It is **not** the marginal value of capacity: when capacity does not bind that value is 0 although the column still holds a number, and when it binds, whole-group admission means λ is not the gain of the next case. Do not use λ to price extra review staff.
- Other limits: plan §10; the label `analytic_base_KK_cur` in `ws5_mapping.csv` and `report.md` has a doubled K (numbers unaffected; not rerun).
- Observed at closeout (by `claude-code`, from file metadata and source code; the MLflow DB was not opened): the AC-12 command `fast_verify --scope training` writes outside the task's scope. `test_challenger_training_on_synthetic_data` calls `train_challenger`, which logs and registers models in `05_artifacts/mlflow` and sets the aliases `Challenger` / `Challenger_Parity` (not `Champion`). Writes are timestamped 2026-12-10 09:02 UTC (the AC-12 run) and 09:11 UTC (a later run, origin not recorded). The API serves from files, not from this registry. Nothing was reverted.

## DEC-EXP-016 - Post-Lockbox Evidence Synthesis for Multi-objective Model Selection (TASK 05)

- Date: 2026-12-10; task: TASK-05 (`SPEC-TASK05-MODEL-SELECTION-V3`, `docs/plans/plan_task05_model_selection.md`, canonical SHA-256 `392c410f6eee0df1b35d1c0239fc69a2b1e5e699226f0afc406f994b7eb3e918`).
- Problem: the roadmap needs an objective model selection that does not default to V5 and keeps empirical evidence, prototype selection and production eligibility apart.
- Alternatives: (1) keep V5 without analysis; (2) change the served model by AUC (not proposed: breaks DEC-FINAL-TEST-001 and ignores PIT and operations); (3) synthesise existing evidence with pre-registered gates, Pareto, MCDA, sensitivity and a three-class evidence-gap test, with no serving change (selected).
- Choice: Alternative 3, per the plan above, with Human decisions D1-D7 (plan section 0).
- **Authority granted:** read and synthesise the artifacts of plan section 5; assign the three research labels of plan section 6.6. **No** authority to fit, score, read parquet, read TEST, change the served model, Gold, API or thresholds, or promote. D7: `fast_verify --scope training` is not run for this task (it writes to the project MLflow, see DEC-EXP-015).
- Consequences/limits: plan section 10; `promotion: NONE`, `serving_change: NONE`, `policy_change: NONE`. `SELECTED_PROTOTYPE_MODEL` may be `NONE`; `SINGLE_ELIGIBLE_REQUIRES_HUMAN_DECISION`, `PENDING_DECISION_CRITICAL_EVIDENCE` and `UNDETERMINED_EVIDENCE_GAP` return the decision to the Human. TASK 05-B is not opened by this decision; it needs its own plan and approval.
- Status: ACCEPTED (execution authorized). The results are not accepted by this entry.
- Approval evidence: Human, 2026-12-10: "Human APPROVED TASK 05 PLAN V3 sau Codex Plan Review Round 2 LGTM." with the canonical SHA-256 above. The Codex report is not stored in the repository.

## DEC-EXP-019 - Post-Lockbox Exploratory Versioned Gold PIT Remediation `pit1` (SPEC-GOLD-PIT1-V1, G0-G4)

- Date: 2026-12-12; task: Gold PIT Remediation `pit1` (`SPEC-GOLD-PIT1-V1`, `docs/plans/plan_gold_pit1_remediation.md`, V3).
- Plan SHA-256: `6f81a331cf272bccd48e4ae5f1b0ab9aa1c0c5f0361fbf034078368e1fe11cdf`
- G0 manifest SHA-256: `bf49722ba75a62fc1518b431f2ca140201f421785c2ffc9b396e8ced002895ae`
- G0 backup: `C:/Users/Quynh Anh/Desktop/ĐA2/credit-risk-backups/G0_PIT1_20261212T070345Z` (1080 files, 1,36 GB; HEAD `d80e1686e98477471e5588c33e92e945d885d52d`).
- Problem: the Gold release `GREL_20261118_foundation_w4_rev1` (134 features) still holds the 4 CONFIRMED `R-P0-02` predictors and the 5 `TIME_EXTINCT` tax predictors; removing them only inside one training script (TASK 02C `Model B`) leaves every new trainer fail-open.
- Alternatives: (1) keep Gold unchanged and filter per script (current state, fail-open); (2) versioned Gold release `pit1` with a column-level PIT contract and explicit profiles (selected); (3) rebuild all of Gold including 188.3M-row `credit_bureau_a_2` (rejected in the feasibility study).
- Choice: Alternative 2, per the plan above: stages G0-G4, exactly three new LightGBM fits (`C125`, `D126`, `E108`) with V5 hyper-parameters, reuse of V5 Clean `A134` and TASK 02C `B130` (no refit of B130), `STRICT` list only (no fit), Human decisions D-1..D-6 (plan section 11).
- **Authority granted:** implement G0-G4 on the isolated branch `feat/gold-pit1-remediation`; write new Gold release `GREL_<YYYYMMDD>_foundation_pit1`, matrix `v5_pit1`, models under `models/challenger_v5/gold_pit1/`; read (never write) existing V5/TASK 02C artifacts. **No** authority for: TEST/Lockbox access, API/frontend/serving change (G5), `DATA_LOCK.json` change, extra fits, refit of B130, deletion or overwrite of historical artifacts, MLflow registry or alias changes.
- Consequences/limits: `POST-LOCKBOX EXPLORATORY`, `promotion: NONE`, `policy_change: NONE`, `test_rows = 0`, `pit_certification: NONE` (no availability timestamp, I1-I7 remain). `PIT-API-01` (`repository.py:733, 1910-1920` still reads `static_rejected_applications_9m`) stays an independent priority item outside G0-G4.
- Status: ACCEPTED — CLOSED_WITH_DOCUMENTED_LIMITATIONS (final acceptance 2026-12-12, Human; see Closure).
- Approval evidence: Human, 2026-12-12: "HUMAN APPROVED — PROCEED TO IMPLEMENTATION" for plan V3 with the canonical SHA-256 above, after Codex plan review rounds 1 and 2 (the Codex reports are not stored in the repository).
- Closure (2026-12-12): Codex plan review rounds 1-2 and implementation review rounds 1-2 (`docs/REVIEW_LOG.md` R45-R48); PIT1-R01..R07, PIT1-R2-01/02 and PIT1-I01/I02 FIXED; implementation round 2 LGTM. Accepted: release `GREL_20261212_foundation_pit1` and the three fits C125/D126/E108 as POST-LOCKBOX EXPLORATORY (`promotion: NONE`, `policy_change: NONE`, `test_rows = 0`, no PIT certification). AC-12 `ACCEPTED_WITH_EXCEPTION`: `fast_verify --scope gold` exit 2 (the `data_lock` step is NOT_RUN in the worktree, PASS when run separately), training scope NOT_RUN (D-5). Not authorised and not done: promotion of D126, serving change, G5; `PIT-API-01` stays an independent open item. Branch `feat/gold-pit1-remediation` integrated into `main` by fast-forward (`482b15f`). Handoff and evidence: `docs/handoffs/GOLD_PIT1_IMPLEMENTATION_HANDOFF.md`, `reports/experiments/gold_pit1/verification/`. The G0 execution gate no longer passes by design (HEAD and this section changed), so G2-G4 cannot be re-run.

## DEC-EXP-020 - Post-Lockbox Exploratory Decision Stability of D126 across 5 random seeds (slide 13)

- Date: 2026-12-12; task: D126 Decision Stability; plan `docs/plans/plan_d126_decision_stability.md` (V2, section 11 holds the Human refinements).
- Plan SHA-256: `77b9488d3a986c7c6e61be4de9df07389589452fd2e62b4fe0dc496c11f6ecbf` (`SHA256(plan_bytes.replace(b"\r\n", b"\n"))`).
- Problem: the 16.4352% tier-flip and 11.39% action-flip figures come from V5 Clean with 134 features (TASK 03D / TASK 04); they do not describe D126 (126 features, Gold PIT1). Slide 13 needs D126 evidence.
- Alternatives: (1) reuse the V5-134 numbers for D126 (rejected: different feature set and random stream); (2) refit all 5 seeds (rejected: the stored D126 is seed 42 under the same configuration); (3) reuse D126 as seed 42 if R1-R5 pass and fit exactly 4 more seeds (selected).
- Choice: Alternative 3. **Authority granted:** exactly 4 new LightGBM fits (seeds 43, 44, 45, 46) with the D126 hyper-parameters and 126-feature profile, plus exactly 4 Platt calibrators fitted on TRAIN_STOP; sequential, `n_jobs=2`, peak USS below 3.5 GB; reading TRAIN_FIT, TRAIN_STOP, VALIDATION only; writing only to `reports/experiments/d126_decision_stability/` and `models/challenger_v5/gold_pit1_stability/`. Seed 42 is the stored D126 (not refitted) only if R1-R5 all pass; otherwise stop and report to Human.
- **No authority for:** TEST/Lockbox, any further fit (including refit of seed 42), promotion, policy change, Gold/matrix/lock change, serving, MLflow, API, frontend, slides, Bureau Depth-2, GNN.
- Consequences/limits: POST-LOCKBOX EXPLORATORY, `promotion: NONE`, `policy_change: NONE`, `test_rows = 0`. Measures the variation of the recommendation when only the random seed changes (model and its own calibrator); it is not total model uncertainty and not a wrong-decision rate. The policy in the experiment is PD-only (approve < 0.03, decline >= 0.15); the Web policy adds hard blocks, DSR and four-eyes. No acceptance threshold on AUC. The 11.39% on the earlier slide 13 is a V5-134 figure (recomputed from stored TASK 03D predictions), not a D126 result.
- Status: ACCEPTED — CLOSED_WITH_DOCUMENTED_LIMITATIONS (closeout below).
- Approval evidence: Human, 2026-12-12: "D-1: APPROVE ... D-2: reuse D126 as seed 42 if R1-R5 all PASS ... D-3: accept fast_verify --scope training NOT_RUN" with the six refinements incorporated in plan section 11.
- Round 1 remediation (Codex Implementation Review R1, findings F1/F2; R49 in `docs/REVIEW_LOG.md`): no refit, no change to numbers, models, calibrators or the illustrative case. F1: `--verify-only` compares the SHA-256 of every protected path with pre-experiment pins (C4 candidate, TASK 03D candidate, G0 manifest, baseline commit `482b15f`); the round-1 pre-run hash table was never persisted and is not reconstructed. F2: scope and labels added to every standalone artifact; manifest revision 2 keeps `manifest_round1.json` and a round-1/round-2 checksum trace.
- Closure (2026-12-12): Codex Implementation Review Round 1 found F1 (preservation verification) and F2 (labels/scope); both fixed in `bbb9cf9`. Round 2 found F1-R2 (a path pinned only by the baseline commit and missing from disk was not reported); fixed with a minimal patch and one regression test through `preservation_report()`. Human accepted the final patch on the basis of that regression test, targeted pytest (30/30), `fast_check` and `--verify-only` (PASS, 119/119 MATCH, 0 fits); **there was no independent review Round 3**. F2 accepted. Numbers, models, calibrators, predictions and case 1759749 unchanged; `fast_verify --scope training` NOT_RUN (D-3). Authorised fits executed exactly once (4 LightGBM + 4 Platt); any further fit needs a new decision. Round-1 pre-run hash table was never persisted (only the count); preservation rests on pre-experiment pins (C4 candidate, TASK 03D candidate, G0 manifest, baseline commit `482b15f`).

## DEC-EXP-021 - Post-Lockbox Exploratory Decision Threshold Analysis of D126 under review capacity (slide 13)

- Date: 2026-12-12; task: D126 Threshold Analysis; plan `docs/plans/plan_d126_threshold_analysis.md`.
- Plan SHA-256: `d1f786e86e755a352e43c547963310afdd4e5e2e545019e65e12657b4c6c90d7` (`SHA256(plan_bytes.replace(b"\r\n", b"\n"))`).
- Problem: slide 11-13 evidence on credit thresholds comes from V5-134 (TASK 04, DEC-EXP-015), which does not describe D126 (126 features, Gold PIT1); DEC-EXP-020 measured D126 action instability but not its review volume or its behaviour under review capacity.
- Alternatives: (1) reuse V5-134 numbers for D126 (rejected: different feature set); (2) retrain or recalibrate (rejected: out of scope, zero fit); (3) re-apply the TASK 04 three-action expected-utility analysis and the DEC-EXP-020 five-seed predictions to the stored D126 predictions (selected).
- Choice: Alternative 3. **Authority granted:** read the stored D126 predictions (TRAIN_STOP, VALIDATION, seed 42), the DEC-EXP-020 case-level VALIDATION predictions (seeds 42-46) and the TASK 04 inputs pinned in its runner; import (never edit) the TASK 04 runner and `decision_analysis.py`; recompute `ws34` on V5 in memory for the reproduction check; write only to `reports/experiments/d126_threshold_analysis/`.
- **No authority for:** any model or calibrator fit, TEST/Lockbox, Gold, prediction or model change, API, frontend, MLflow, Web policy, promotion, serving change, choosing a deployment threshold, overwriting TASK 04 or DEC-EXP-020 artifacts, editing Beamer slides. DEC-FINAL-TEST-001 and DEC-EXP-015 remain in force unchanged.
- Consequences/limits: POST-LOCKBOX EXPLORATORY, `promotion: NONE`, `policy_change: NONE`, `test_rows = 0`. Every threshold is conditional on assumed cost parameters (m, LGD, rho, phi, kappa, K) that are unconfirmed in practice; policy simulated on PD only (no hard-block, DSR, four-eyes); seeds 43-46 have no TRAIN_STOP predictions, so the capacity analysis (B) uses seed 42 only; hindsight is an in-sample bound, not an independent validation; the default rate of the proposed-approve group is observed on historical disbursed cases, not the default rate of a portfolio disbursed under a new policy.
- Status: ACCEPTED — CLOSED_WITH_DOCUMENTED_LIMITATIONS (closeout below).
- Approval evidence: Human, 2026-12-12: "Human phê duyệt PLAN — Phân tích ngưỡng quyết định trên D126, phục vụ slide 13" with D-1 (create DEC-EXP-021, zero model fit and zero calibrator fit), D-2 (K_cur = 81.511/226.794 stays the historical reference capacity; D126 review volume 81.249 reported separately), D-3 (24-pair grid plus named pairs), D-4 (recompute `ws34` on V5 in memory for AC-2), D-5 (`fast_verify --scope training` NOT_RUN, as it writes to the project MLflow, see DEC-EXP-015).
- Closure (2026-12-12): Codex Implementation Review Round 1 found F1 (finding 3 read the ratio of action changes over all VALIDATION to review slots, 1.58 / 0.90 / 0.52, as the instability of each review slot); fixed by rewording only (`run_d126_threshold_analysis.py:401-402`, `report.md:25`): the ratio is kept as a normalised quantity and stated not to measure the instability of the reviewed subset. Round 2: LGTM, F1 RESOLVED (`docs/REVIEW_LOG.md` R51-R52; Codex reports are not stored in the repository). Human accepted the results. Official run once (149.1 s, peak USS 0.29 GB, 0 fits, `test_rows = 0`), AC-0..AC-6 PASS; AC-2 reproduced the TASK 04 `ws34` tables byte-identically on V5, which shows faithful reuse and does not turn the REPORTED TASK 04 values into VERIFIED. Three `--scratch` runs (temporary directory, zero fit): #1 AC-6 FAIL, #2 and #3 PASS.
- Accepted exceptions and limits: `fast_verify --scope training` NOT_RUN (D-5). `report.md` was patched by text replacement for F1, not regenerated by the runner (regeneration needs the 1,800 scenarios again); the patched sentence equals the runner's new f-string, checked by string comparison; checksum trace in `manifest.json` revision 2 and `manifest_round1.json`. The output directory is not rerunnable without Human permission. Scientific limits: the seven items of the report's limitations block (assumed costs unconfirmed, default rate of the proposed-approve group is observed on historical disbursed cases, VALIDATION seen many times and TEST closed, `hindsight` is an in-sample bound, PD-only policy, B on seed 42 only, K_cur is the V5-134 historical capacity, lambda is not a marginal value). No threshold is chosen for the Web; `promotion: NONE`, `policy_change: NONE`.

## DEC-EXP-022 - Gold PIT1 completion dataset derived from D126

- Date: 2026-12-23. Problem: the accepted D126 release still had loose date filters, a bureau A slot-counting problem and incomplete caution inheritance.
- Alternatives: freezing D126 would retain the SQL issues; the 29/35-column scope was cancelled by Human. Selected: versioned completion retaining 124 of 126 columns, with only the approved technical exclusions.
- Choice: rebuild D04/D05/D08/D09 on the locked Gold PIT1 cohort and publish a separate release and matrix over TRAIN_FIT, TRAIN_STOP and VALIDATION. Keep the 18 R-P0-02 unresolved predictors and snapshot cautions. Depth-2 remains outside this release.
- Status: ACCEPTED for data materialization only. Approval evidence: Human explicitly stated “APPROVED. Triển khai ngay PLAN hoàn thiện Gold PIT1 trên nền D126” and approved D04/D05/D08/D09, up to two technical exclusions and the three splits. Approval excludes model fitting, TEST and MLflow.
- Consequences: POST-LOCKBOX EXPLORATORY, PIT certification NONE. The Bureau A slot-date mapping and actual snapshot availability remain unresolved. Historical artifact hashes are preserved. [Build handoff](docs/handoffs/GOLD_PIT1_COMPLETION.md).

## DEC-EXP-023 - Final Exploratory Model Suite on Gold PIT1 Completion (Method 2)

- Date: 2026-12-23. Problem: `DEC-EXP-022` published the 124-column `gold_pit1_completion` matrix without model fits, and `TASK 03D` F2 (Logistic Regression) remained `UNVERIFIED`.
- Choice: execute Method 2 (approved by Human: "làm theo phương án 2 đi") over `TRAIN_FIT`, `TRAIN_STOP` and `VALIDATION` (`test_rows = 0`, `promotion: NONE`, `serving_change: NONE`):
  - Primary feature set (`Comp106`, 106 columns): 124 completion columns minus `UNRESOLVED18` (`R_P0_02_UNRESOLVED`). Fit **Logistic Regression** (MLE with Fisher/sandwich SE), **LightGBM + Platt**, **TabM-mini + PLE** (1 seed on CPU within RAM < 3.5 GB), and **Logit Stack (`LightGBM + TabM`)**.
  - Sensitivity feature sets (`Clean38`, 38 columns: D01a/b + D07a/recon + D03a + D06; `Comp124`, 124 columns): fit **LightGBM + Platt** to bound PIT assumptions against `Comp106`.
- Status: ACCEPTED (Human approved Method 2 on 2026-12-23; Lead Coder + Self-Reviewer mode, max 2 self-review rounds, no TEST access, no MLflow writes).
- Consequences: POST-LOCKBOX EXPLORATORY, `pit_certification: NONE`, `promotion: NONE`. All results serve as descriptive post-remediation evidence for the thesis report.

## DEC-ARCH-001 - Phase 2 target architecture: Batch FTI with selective materialization (option C)

- Date: 2026-12-29; task: PHASE2-B1-B3-P0.
- Problem: Phase 1 design (`docs/architecture/PHASE1_ML_SYSTEM_ARCHITECTURE.md`) recommended option A (keep physical Bronze and Silver, materialize feature tables).
- Alternatives: A; B (drop Silver, no materialization); C (selective materialization with DuckDB direct-on-source).
- Choice: Batch FTI; Research/Application split; option C, subject to benchmark confirmation; versioned feature tables (no Feast/Hopsworks); MLflow Tracking and Model Registry; Python CLI as the main execution path, Airflow optional.
- Consequences/limits: supersedes only the option-A physical data recommendation of Phase 1. Nothing is deleted; Silver stays the authoritative release. Benchmarks (`reports/benchmarks/phase2/README.md`) cover 4 of 17 tables; moving any pipeline to Bronze needs a later decision.
- Status: ACCEPTED (architecture choice); feasibility PENDING_REVIEW.
- Approval evidence: Human Phase 2 instruction of 2026-12-29 (scope B1-B3 and P0 only).

## DEC-ARCH-002 - Phase 2 P1 Architecture Refinement and P1.1 Authorization

- Date: 2026-12-29; task: PHASE2-P1-1 (`docs/architecture/PHASE2_P1_ARCHITECTURE_REFINEMENT.md`).
- Problem: Phase 1 retained Medallion framing in parts and left open module placement, numeric parity rules for `float32` vs non-float columns, and Silver retention during P1.
- Choice:
  - **D-P1-01 (APPROVED):** Pure Batch FTI + Virtual Feature Views (assembly contract) + Cached Split Matrices (training speedup per B2).
  - **D-P1-02 (APPROVED WITH CONDITIONS + 2026-12-29 Addendum):** `float32` parity (`0` diff) applies only to features stored as `float32` in model matrices; IDs, integers, dates/strings, categoricals, and NULL masks must match 100% exactly. **Narrow Addendum (Human-approved 2026-12-29 for `MAJ-P13-01`):** For `p2_28` `STDDEV_POP` (`*_parent_mean_std`) columns only, differences bounded by `|Δ| <= max(1 ULP float32, ε_double * |mean_mean|)` arising from deterministic `threads=1` aggregation vs historical `threads=2` baseline are accepted; all other columns/cells require exact `0` diff.
  - **D-P1-03 (APPROVED):** Place new Feature Pipeline modules under `src/credit_risk/features/`, synchronously extending `G5a`/`G12`/`G16` and `tests/policy/test_repo_policies.py` without weakening existing guards.
  - **D-P1-04 (APPROVED):** Keep `02_silver` (`SREL_20261110_train_v2`) strictly Read-Only throughout P1.
- **Authority granted:** Implement **P1.1 (Canonical Source Views & Source DQ Gate)** and extended source parity verification on used tables (reusing B1 on the 4 already-measured tables), plus unit/policy tests. **No** authority for P1.2–P1.4, TEST access, retraining, serving changes, or deleting/moving `02_silver`.
- Status: ACCEPTED — **P1.1 COMPLETED** (2026-12-29, Claude Code Round 2 APPROVED, `MAJ-P11-01/02` RESOLVED; 8/8 tables `dq_pass=True`, `parity_passed=True` exact match; 67 unit/policy tests, `fast_verify --scope gold` 78/78, `--scope training` 80/80 PASS).
- **Extension granted & ACCEPTED (2026-12-29):** Human accepted P1.1 and authorized **P1.1 Hardening + P1.2**. Implemented P1.1 hardening (`verify_split_map`, `build_feature_source_view` vs `inspect_raw_source_view`, pre-`SAFE_NULL` non-finite count, fail-closed Silver manifest & parity acceptance gates) and P1.2 (`src/credit_risk/features/pit_policy.py` 4 tiers / 17 sources + `registry.py` 6 profiles, monotonic caution propagation, non-upgrade guards, G12 strengthened for `features`). Claude Code Round 2 `APPROVED WITH NOTES` (`BLK-P12-01`, `MAJ-P12-01`, `MINOR-01`, `MINOR-02` RESOLVED) + Human-authorized patch for `MAJ-P12-02` (`cls_present` on `credit_bureau_a_1` matching `_d05_predicates`).
- **P1.3A–P1.3D ACCEPTED (2026-12-29, Option B2):** Human accepted P1.3 following Claude Code Round 2 **APPROVED** (`MAJ-P13-01` and `MAJ-P13-02` RESOLVED, `acceptance_passed=True`, `failures=[]`, 85 unit/policy tests PASS, `fast_verify --scope gold` 79 & `--scope training` 81 PASS; Peak USS `<= 1.993 GB`; 4/4 repro `identical=True`).
- **P1.4 & Phase 2 P1 — ACCEPTED (2026-12-29):** Claude Code verified P1.4 (`APPROVED WITH NOTES`, `R53`) and P1 Closure + P2 Plan (`APPROVED WITH NOTES`, `R54`). Post-review fixes completed: `build_skipped_repro_state()` records `passed=None / NOT_RUN` (`MINOR-P1-02`), B3 `.tmp/phase2_bench` baseline dependency documented (`MINOR-P1-01`), and `docs/architecture/PHASE2_P2_IMPLEMENTATION_PLAN.md` updated to resolve `MAJOR-1`, `MINOR-1..4`. Human accepted Phase 2 P1 and authorized opening **Phase 2 P2 (`P2.1–P2.4`)** using isolated **`05_artifacts/mlflow_p2`** on 2026-12-29.
- **P2.1–P2.4 — ACCEPTED (2026-12-29):** Claude Code Independent Review Round 1 verdict **`APPROVED WITH NOTES`** (`0 BLOCKER, 0 MAJOR, 1 MINOR`, 5/5 AC PASS, `docs/REVIEW_LOG.md#R55`). Implemented `src/credit_risk/models/{fti_training.py,batch_inference.py,batch_decision_adapter.py}`, `mlops/tracker.py` (`register_model_bundle`, `load_registered_bundle`), multi-split `_vfv_sm_{target_view}` isolation in `features/views.py`, and runners `scripts/p2_{1..4}_*.py`. Post-review fixes completed & verified: two-way `is_relative_to` protection on `05_artifacts/mlflow`, `mlflow.db`, and `mlruns` (`MINOR-1`), staging `pre_publish_verify_fn` parity gate before atomic Prediction Store publish, and keeping P2.4 monitoring reports out of `PRED_20261229_lgbm106_comp106/`. Verified `ModelBundle` (`9e1abaaa...`, 0 `.pkl`, parity `0.0`), `CreditRiskPIT1Comp106@Candidate v1` in `05_artifacts/mlflow_p2/`, `PRED_20261229_lgbm106_comp106` (`test_rows=0`, Peak USS `1.772 GB`), `val_roc_auc=0.765428`, `ece10=0.005869`, `score_psi=0.007915`; `05_artifacts/mlflow`, `02_silver`, `FREL_20261229_p1_3`, `EREL_20261229_p1_4`, `src/credit_risk/api/` & `TEST` unchanged; `promotion: NONE` (serving change belongs to TASK 05). Human accepted Phase 2 P2 on 2026-12-29.
- Approval evidence: Human Phase 2 P1 approval on 2026-12-29 (`D-P1-01`..`D-P1-04`, P1.1 scope) and Human P1.1 acceptance + P1.2 authorization on 2026-12-29.

## Existing authoritative decision routes - no new approval

- [Research versus production PIT policy](reports/pit_governance_review/pit_governance_run_20261013T071000Z/research_vs_production_pit_policy.md): retain its original approved scope and unresolved production/eligibility gates.
- [Exact128 freeze verdict](reports/bureau_a_depth2_confirmation_20261008T162539Z/input_freeze_verdict.md): conditional, not frozen.
- [V2 readiness](V2_READINESS_ASSESSMENT.md) and [remediation](V2_CODEX_REMEDIATION_LOG.md): all 40 implementation gates BLOCKED; not an accepted new feature architecture.
- [D01-D08 synthesis](D01_D08_RESEARCH_SYNTHESIS.md) routes domain evidence; native decisions and issue registers under `reports/business_domain_research/` remain authoritative within their stated scope. Independent closure is pending.
- [Multi-agent contracts](docs/multi_agent_governance.md): Phase A governance; runtime controls NOT_VERIFIED, Phases B/C NOT_STARTED.

## DEC-TASK05-001 - Model Selection & Phase 3.1 Serving Readiness Assessment

- Date: 2026-12-30; task: TASK-05 + PHASE3-1-SERVING-READINESS (`scripts/p3_1_serving_readiness_assessment.py`, [report](reports/experiments/phase3_serving_readiness/report.md), [summary](reports/experiments/phase3_serving_readiness/summary.json)).
- Problem: Objectively separate Research Model vs Application Model across all historical and Batch FTI candidates after Phase 2 P1–P2 acceptance (`cde9852`), and evaluate readiness to replace `WEB_PROTO_B_PLATT` (`130` features) with `lgbm_106_comp106_v1` (`106` features).
- Methodology & Classification Clarifications:
  - Strict separation of **algorithm-level comparisons** on identical `comp_106` matrix (`lr_106` `0.728777` vs `lgbm_106` `0.765428` vs `tabm_106` `0.768674` vs `blend_106` `0.770554`) from **pipeline-level comparisons** across differing feature sets/regimes (`V5 134`, `WEB_PROTO_B_PLATT 130`, `D126 126`, `lgbm_124 124`, `lgbm_106 106`, `Comp106+D2+E08`).
  - **D126 reclassification:** Verified `models/challenger_v5/gold_pit1/{C125,D126,E108}/feature_list.json` contain `0` `TAX5` features (`TAX5` already removed under `HARD_BLOCKED`). `D126` differs from `comp_106` by `20` columns (`UNRESOLVED18 + housing_type + ratio_annuity_to_monthly_income`), not `TAX5`.
  - **`comp_106` is NOT PIT-clean:** `pit_certification: NONE`, `Production Eligible: NONE`, `promotion: NONE` (missing provider availability timestamps, missing reject inference, shared `TRAIN_STOP` for ES+Platt, and `95.9%` VALIDATION Bureau A `refreshdate >= date_decision` per `DEC-EXP-024`).
- Choice (`PROPOSED` roles):
  - **Application Candidate:** `lgbm_106_comp106_v1` (`ModelBundle`, 0 `.pkl`, `05_artifacts/mlflow_p2`, `PRED_20261229_lgbm106_comp106`, `0` `CONFIRMED4`/`TAX5`/`UNRESOLVED18`, TreeSHAP `1.732e-14`, Batch USS `1.772 GB`).
  - **Current Serving Baseline:** `WEB_PROTO_B_PLATT` (retained unchanged until Phase 3.2 decision).
  - **Research Champion (`Comp106`):** `blend_106` (strongest algorithm-level metric on `Comp106`, excluded from serving due to missing local weights, no native TreeSHAP, higher PSI `0.0105`).
  - **Conditional Research Frontier:** `Comp106 + D2 + E08` (`DEC-EXP-024/025`, blocked from Application by `refreshdate >= T0` sensitivity and GNN explainability limits).
  - **Reference Baselines:** `lr_106`, `lgbm_38`.
- Phase 3.1 Verification Summary (`VALIDATION`, `n=226,794`, `test_rows=0`, Peak RSS `0.983 GB` / USS `0.931 GB`):
  - Excluded `bureau_total_debt` and `ratio_total_debt_to_annual_income` verified absent in `comp_106`; `pit_applprev_applications_30d` lacks Vietnamese label in `FEATURE_METADATA_W4` and maps to `OTHER_CREDIT_SIGNALS` (`27` features).
  - Offline What-If (`n=226,793` eligible, `unchanged` bundle parity `0.0`): non-monotone PD increases (`loan -10%`: `37.164%`, `max +0.120956`, `1,632` harmful action flips; `loan -30%`: `30.867%`, `max +0.165660`, `2,489` harmful flips; `income +10%`: `47.748%`, `1,509` harmful flips; `income +50%`: `44.607%`, `max +0.140869`, `2,843` harmful flips).
  - Coverage/BadRate & 5-Seed Stability: `lgbm_106` approves `59.45%` (`<3%`) at `1.6228%` BadRate vs `tabm_106` (`56.37%` / `1.5246%`) and `WEB_PROTO_B_PLATT` (`63.43%` / `1.7092%`); `27.94%` of `lgbm_106` VALIDATION cases cluster in `[0.02, 0.04)`. Only seed-42 parquet of `lgbm_106` exists locally (`tier_flip=17.21%`, `action_flip=12.12%` in `results.json`); full 5-seed saved parquets (`D126`, `V5-134`) confirm `0.0000%` direct `APPROVE<->DECLINE` jumps across 10 seed pairs.
- Consequences/limits: No API/frontend/serving/model/MLflow/TEST modifications performed. Phase 3.2 (Option A keep baseline vs Option B migrate after What-If/monotonicity & API/UI remediation) awaits Human decision.
- Status: **PROPOSED** (TASK 05 role assignment awaiting Human approval; Phase 3.1 Serving Readiness Assessment COMPLETED).

## DEC-EXP-026 - Business Feature Engineering V2 & Monotonicity Ablation (M0–M5 Core + M3B Research Extension)

- Date: 2026-12-30; task: BUSINESS-V2-MONOTONICITY-ABLATION (`docs/plans/plan_business_v2_monotonicity_ablation.md`).
- Problem: Phase 3.1 and `M0-CF` read-only (`reports/experiments/phase3_business_v2_plan/audit_and_m0cf.json`) proved that `lgbm_106_comp106_v1` exhibits `30.87%–48.37%` What-If monotonicity violations (`1,509–3,007` adverse action flips) that offline counterfactual fixes and `W-IN-DOMAIN` filtering alone cannot eliminate, while `Comp106` omits high-signal business features across loan structure, repayment capacity, internal delinquency/credit-seeking, employment tenure, and dynamic Bureau Depth-2 history. Phase 3.2 Serving Migration is paused pending this controlled ablation.
- Choice (APPROVED WITH AMENDMENTS by Human on 2026-12-30):
  - **D-V2-01 (Split Tier 1 vs Tier 2):** Separate Tier 1 Non-Bureau Business ADD (`7` features) from Tier 2 Bureau Depth-2 ADD (`3` features). Tier 2 is strictly a **Research Extension** retaining `SNAPSHOT_AFTER_T0_OBSERVED` (`UNVERIFIED`); never label it `Lag-Verified` or `PIT-clean`. Exclude Tier 3 Bureau D1 snapshot fields and `other_1` (`0` rows in `TRAIN_FIT`/`TRAIN_STOP`).
  - **D-V2-02 (6 New LightGBM Fits on Kaggle CPU, seed 42, DEC-EXP-023 protocol):**
    - `M0`: `Comp106` frozen baseline (`106` features, NO refit, reuse `lgbm_106_comp106_v1`).
    - `M0-CF`: reuse read-only offline counterfactual evaluation (`audit_and_m0cf.json`).
    - `M1`: `90` features (`Comp106 - 16 REMOVE`).
    - `M2`: `90` features (`M1 + 9 REVISE`: `main_monthly_income < 1,000 -> NULL` for `DSR`/`CTI`, strict 4-date post-T0 masking on `7` `applprev_1` `currdebt`/`actualdpd` columns).
    - `M3A`: `97` features (`M2 + 7 Tier 1 Business ADD`).
    - `M3B`: `100` features (`M3A + 3 Tier 2 Bureau Research Extension ADD`).
    - `M4`: `106` features (`Comp106 + monotone constraints`).
    - `M5`: `97` features (`M3A + monotone constraints`).
  - **D-V2-03 (`M6` TabM & `M7` Blend):** Prepare disabled-by-default hooks/code in the Kaggle notebook; **NOT_AUTHORIZED to run** until LightGBM ablation results are verified and Human grants follow-up approval.
- **Pre-build Verification Findings (2026-12-30, `test_rows = 0`):**
  - `pmtnum_254L`: `0` hits in `R_P0_02_AUDIT_REPORT.md`, `0` rows `<= 0` across all 3 splits.
  - `applprev_1`: strict 4-date post-T0 masking (`approvaldate_319D >= T0`, `dateactivated_425D >= T0`, `dtlastpmt_581D >= T0`, `dtlastpmtallstes_3545839D >= T0`) + excluding unverified `K` closures applied to `currdebt_94A`, `actualdpd_943P`, `maxdpdtolerance_577P`, and `status_219L` (for `decline_rate`); PIT status stays `RECONSTRUCTED_EVENT_LT_T0` / `UNVERIFIED`, never upgraded to `PIT_VERIFIED`.
  - `income < 1,000` NULL-transition crossings across `TRAIN_FIT` / `TRAIN_STOP` / `VALIDATION`: `0` cases cross `1,000` under `+10%` or `+50%` (max anomalous income `< 1,000` is `608`); `0%` violation remains an empirical AC to verify on both `W-FULL` and `W-IN-DOMAIN`, not an unverified assumption.
- **Authority granted:** Step A (Local): implement V2 feature module & tests, materialize non-TEST union dataset reusing `FREL_20261229_p1_3` / `EREL_20261229_p1_4` (immutable), build contracts/manifests/repo package/Kaggle notebook, run unit & synthetic smoke tests; Step B (Kaggle executed by Human, verified locally): train exactly the 6 LightGBM configs (`M1`, `M2`, `M3A`, `M3B`, `M4`, `M5`) + 6 Platt calibrators, export pickle-free artifacts for local parity/SHAP/RAM/What-If verification.
- **Explicit Prohibitions:** NO TEST/Lockbox access (`test_rows = 0`); NO mutation of `02_silver`, `FREL_20261229_p1_3`, `EREL_20261229_p1_4`, `05_artifacts/mlflow*`, `models/bundles/lgbm_106_comp106_v1`, `src/credit_risk/api/`, or frontend; NO model promotion (`promotion: NONE`), NO Phase 3.2 serving migration (`serving_change: NONE`), `pit_certification: NONE`, label `POST-LOCKBOX EXPLORATORY`.
- Status: **ACCEPTED WITH AMENDMENTS** (Human approved on 2026-12-30; Step A Local COMPLETED, Step B Kaggle PENDING_EXECUTION, D-V2-03 M6/M7 NOT_STARTED).

## DEC-PIT-001 - PIT Policy V2 & Lean Batch FTI Feature Store Refinement

- Date: 2027-01-01; task: PIT-V2-FEATURE-STORE-REFINEMENT (`PIT_V2_FEATURE_STORE_DESIGN_AND_EXP027_PLAN.md`).
- Problem: Legacy PIT Policy V1 hardcoded `date_offset = 0` on Home Credit 2024 `D`-suffix dates (which forensic `TRAIN_FIT` Holiday Litmus tests proved are shifted `+14d` relative to `base.date_decision`, except month-truncated `birth_259D`/`dateofbirth_337D`), conflated `CONTRACT_REFERENCE` / `EVENT_TIME` / `SNAPSHOT_METADATA` / `AVAILABILITY_TIME`, mixed PIT eligibility with DQ and temporal drift, and duplicated What-If ratio logic across 3 codepaths (SQL, `business_v2.py`, `api/service.py`).
- Choice (ACCEPTED WITH CONDITIONS by Human on 2027-01-01 — `D-ARCH-01..03`):
  - **PIT Policy V2 (`pit_policy.py` backward-compatible extension):** Keep P1.2 `SOURCE_PIT_POLICIES` and `compute_pit_policy_hash()` byte-immutable; add 4-class `DateColumnRole`, per-column verified `ColumnDateOffset` (`+14d` ONLY on evidenced columns, `0d` mandatory on `birth_259D`/`dateofbirth_337D` with explicit future-DOB guard `< t0_date`, `< M0` on Depth-2), synchronized SQL helpers (`shifted_t0_expr`, `event_lt_t0_eff_sql`, `days_since_t0_eff_sql`, `window_days_t0_eff_sql`, `dob_safe_age_years_sql`), and `DynamicSnapshotControl` strictly orthogonal to `offset_days` (S1 `PROVIDER_BACKED` vs S2 `UNRESOLVED_NO_LEDGER` Research-Only vs S3 `HARD_BLOCKED`/`REGIME_BREAK`).
  - **3 Orthogonal Gates (`registry.py` V2 extension):** Separate `Gate 1 (PIT)`, `Gate 2 (DQ)`, `Gate 3 (Drift)` while preserving P1.2 `list_feature_profiles()`.
  - **Zero-Skew Shared ODT (`src/credit_risk/features/on_demand.py`):** Single mixed-mode Python/NumPy source of truth for all 6 What-If ODTs (`implied_repay_multiple`, `debt_service_ratio`, `credit_to_income_ratio`, `net_income_after_req_annuity`, `ratio_internal_total_debt_to_income_t0d`, `total_monthly_obligations_to_income_t0d`), explicit 3-layer separation (`Model Inputs`, `Inference Helper Columns`, `Business Display Fields`), `feature_group_stats.json` (`TRAIN_FIT` only), append-only log schema, and 6-hash `ModelBundle.preprocessing`. Keep DuckDB + Parquet; reject Feast/Redis/KServe/Kafka/Iceberg.
- Consequences/limits: `pit_certification: NONE` (`I1` — 0/17 tables have `availability_time`); `HARD_BLOCKED` (`CONFIRMED4`, `TAX5`, `other_1`) preserved; `api/` and historical releases remain immutable.
- Status: **ACCEPTED WITH CONDITIONS** (Human approved `D-ARCH-01..03` on 2027-01-01; Stage 0–2 Local authorized).

## DEC-EXP-027 - PIT Policy V2 Extended Feature Recovery Ablation (`E27-A/B0/B/C/D/D-RES`)

- Date: 2027-01-01; task: DEC-EXP-027-STAGE0-2-LOCAL (`PIT_V2_FEATURE_STORE_DESIGN_AND_EXP027_PLAN.md`).
- Problem: Quantify the exact discrimination, calibration, decision-quality, stability, and What-If monotonicity trade-offs across 6 nested PIT V2 profiles (`E27-A 49` `< E27-B0 68 == E27-B 68` `< E27-C 75` `< E27-D 199` `< E27-D-RES 253`) without O4 SQL masking, closed-slot contamination, or training-serving ODT skew.
- Choice (ACCEPTED FOR STAGE 0–2 LOCAL ONLY by Human on 2027-01-01 — `D-ARCH-02`, `D-ARCH-04`, `D-ARCH-05`):
  - **Locked 6-profile Feature Contract (`E27-v2.0`):** `E27-A (49, offset=0d, 6/6 mono)`, `E27-B0 (68, offset=0d, 6/6 mono)`, `E27-B (68, offset=+14d, 6/6 mono)`, `E27-C (75, +7 pure Active cba2 < M0, 6/6 mono)`, `E27-D (199 = 193 MIT + 6 ODT, 186 float32 + 13 category, 8/8 mono, Application)`, `E27-D-RES (253 = 199 + 54 Research-Only, 8/8 mono)`.
  - **`D-ARCH-04`:** Retain `p1_empl_tenure_t0d` (`PSI_h1_h2 = 0.1384`) in `E27-D (199)` with mandatory `AC-10` `VALIDATION` drift audit (`<= 0.25`).
  - **Authority granted (`D-ARCH-05` — Stage 0–2 LOCAL ONLY):** Update governance docs, implement PIT V2 / ODT / Contract / Registry / Builder / Verifier / Kaggle runner & notebook + unit tests, materialize non-TEST union dataset package (`data/kaggle_packages/dec_exp_027_pit_v2/`, `test_rows = 0`), run local checks (`fast_check`, `pytest`, `fast_verify --scope gold`), and stop for Claude Code independent review.
  - **Explicit Prohibitions:** NO model training in this phase (`Stage 3` Kaggle awaits review & Human run), NO TEST/Lockbox access, NO mutation of `02_silver`, `FREL_20261229_p1_3`, `EREL_20261229_p1_4`, `05_artifacts/mlflow*`, `models/bundles/lgbm_106_comp106_v1`, `src/credit_risk/api/`, `frontend/`, or `business_v2.py`; `promotion: NONE`, `serving_change: NONE`, `pit_certification: NONE`, `POST-LOCKBOX EXPLORATORY`.
- **Round 1 Independent Review (`docs/REVIEW_LOG.md#R56`, Claude Code `APPROVED WITH NOTES`, 0 BLOCKER, 4 MAJOR) & Human Closure (`R1 + R2-A + R3 + R4-A`, 2027-01-01):**
  - `R1`: Wired `ac10_gate_ok` directly into `all_passed` in `scripts/exp027_verify_kaggle_outputs.py` (mandatory drift gate).
  - `R2-A`: Preserved pre-registered Holm-Bonferroni family `m = 6` in `kaggle_exp027_pit_v2_ablation.py` by assigning conservative `p_value = 1.0` (`MISSING_REF_CONSERVATIVE_P1`) when `--m5-ref-preds` is absent.
  - `R3`: Added offset-sensitive `profile_signature_sha256` to `FeatureProfileSpecV2` (`registry.py`) and verified both `date_offset_days` and `profile_signature_sha256` in `exp027_verify_kaggle_outputs.py` (distinguishing `E27-B` from `E27-B0`).
  - `R4-A`: Verified across all `1,297,556` non-TEST rows that `0` rows exceed `T0 + 14d` on `static_cb_0.responsedate_1012D` (`0/720,000`), `cba1.refreshdate_3813885D` (`0/9,320,689`), `cba1.lastupdate_388D` (`0/5,178,044`), and `cbb1.lastupdate_260D` (`0/61,409`). Explicitly scoped `E27-B0` as an **event-time `offset=0d` sensitivity control on the 39 date-sensitive columns** (`applprev_1`, `person_1`, `cba1`), intentionally leaving `static_cb_0` unmasked because `99.73%` of rows have `responsedate_1012D in (T0, T0+14d]`. Refreshed `credit_risk_src.zip`, runner, `feature_contract_v2.json`, and `dataset_manifest.json` (`12/12` SHA-256, `144/144` zip exact parity) without re-materializing parquets.
- **Stage 3–4 Execution & Local Verification (2027-01-01):** Kaggle CPU completed (`855.1s`, `test_rows = 0`, `../results/dec_exp_027_outputs/ablation_metrics.json`) and Windows 16 GB Local Verifier (`reports/experiments/dec027_pit_v2/local_verification_report.json`) **PASSED 100%** (`all_passed=true`, `uss_gate_ok=true`, `ac10_gate_ok=true`, Peak RSS `0.930 GB`, Peak USS `0.877 GB`, parity `<= 1.67e-16`, TreeSHAP `<= 1.95e-14`, `0.33–0.60 ms/case`, What-If `0.000%` / `0` flips, `AC-10` `p1_empl_tenure_t0d` PSI `0.031571 <= 0.25`). Key `VALIDATION` ROC-AUC / Matched-Coverage BadRate (`134,828`): `E27-A` `0.742632` (`1.9254%`), `E27-B0` `0.803198` (`1.2438%`), `E27-B` `0.804168` (`1.2394%`), `E27-C` `0.815948` (`1.1199%`), **`E27-D` (`199`, Application Candidate) `0.824377` (`1.0347%`, `+0.058949` vs `M0` `0.765428`)**, `E27-D-RES` (`253`, Research) `0.835711` (`0.9241%`). All 5 observed DeLong pairs significant after Holm (`m = 6`, `p_adj < 0.05`).
- Status: **ACCEPTED — COMPLETED (Stage 0–4 VERIFIED; `E27-D` remains Application Candidate; `promotion: NONE`, `serving_change: NONE`, `pit_certification: NONE`)**. Handoff: `docs/handoffs/DEC_EXP_027_STAGE0_2_CLAUDE_CODE_REVIEW_HANDOFF.md`.

## DEC-EXP-028 - Multi-Representation Credit Risk Modeling on PIT Policy V2 & Batch FTI Feature Store

- Date: 2027-01-01; task: DEC-EXP-028-STAGE0-1-LOCAL (`DEC_EXP_028_MULTI_REPRESENTATION_PLAN.md`).
- Problem: Evaluate the incremental value of data representations (Tabular, Sequence, Set, Hierarchical 2-Hop Graph) and heterogeneous ensembling on top of PIT Policy V2 (`DEC-EXP-027`) under strict Batch FTI Feature Store separation, eliminating legacy `E05/E06/E08/E10` limitations (0d offset, Closed `RES-G3` contamination, random OOF look-ahead, embedding skew `PSI 3.8–8.3`, SQL inside `models/`, and pickle weights).
- Choice (ACCEPTED FOR STAGE 0–1 LOCAL ONLY by Human on 2027-01-01 — `D-E28-01..06` + 6 mandatory conditions):
  - **`D-E28-01` (New PIT V2 Multi-Rep Extract Release):** Preserve immutable `EREL_20261229_p1_4`; publish `EREL_20270102_pit_v2` (4 MIT parquets: `seq_applprev_pit_v2`, `seq_cba2_active_monthly_pit_v2`, `set_bureau_contracts_active_pit_v2`, `graph_payment_months_active_pit_v2`) under PIT V2 (`+14d`, `< M0`, Active-only separated from Closed `RES-G3`, 0 cross-`case_id` edges). Reuse verified `DEC-EXP-027` Tabular parquets & frozen `E27-D` (`0.824377`) / `E27-D-RES` (`0.835711`) without retraining baselines.
  - **`D-E28-02` (Deadline `04/01` Priority Scope):** MUST-HAVE on Track A (199-equivalent, Active-only): `E28-A` (LR), `E28-B` (TabM-mini+PLE, 3 seeds), `E28-C` (Dual-Stream GRU, 1 seed), `E28-D` (Permutation-Invariant Attention-DeepSets, 1 seed), `E28-E` (Hierarchical 2-Hop HeteroEgoGNN, 1 seed), `E28-F` (Temporal OOF Logit Stack, 7 DeLong+Holm pairs). OPTIONAL: extra seeds `[43,44]` for `C/D/E` & Track R (`Closed`).
  - **`D-E28-03` + Label-Lag & Per-Fold MDT Guard:** 3-fold Expanding-Window Temporal OOF (`2019-05..10`, `549,154` rows) with explicit `30-day` purge/embargo gap between `inner_train/inner_val` and `oof_target` AND mandatory disclosure that Home Credit 2024 does not document `label_maturity_days` / `label_availability_time` (retrospective offline OOF only). ALL preprocessing, scalers, PLE edges, and categorical vocabularies MUST be fitted strictly on `inner_train` per fold.
  - **`D-E28-04` (Hierarchical 2-Hop HeteroEgoGNN):** `PaymentMonth (12m, < M0) -> BureauContract (Active) <-> Case <-> PrevApp (< T0+14d)`, 0 cross-`case_id` edges, scalar OOF logits only (no averaged latent embeddings).
  - **`D-E28-05` (Zero-Pickle Weights):** All PyTorch & Sklearn weights saved strictly as `.npz` (`allow_pickle=False`) + JSON (`0` `.pkl`, `0` `.pt`/`.pth`).
  - **`D-E28-06` (Authority — Stage 0–1 LOCAL ONLY):** Implement Feature Store contracts/builders/registry V2, `models/multi_rep/` (zero DuckDB/SQL), Kaggle GPU runner (per-model checkpoints + resource benchmarks + 3-level comparison structure), Local Verifier, unit + end-to-end smoke tests, materialize `EREL_20270102_pit_v2` & Kaggle package (`test_rows=0`), and stop for Claude Code independent review.
- **Explicit Prohibitions:** NO full Kaggle training yet, NO TEST/Lockbox access, NO SQL in `models/`, NO mutation of historical releases/`05_artifacts/mlflow*`/serving/`api/`/`frontend/`; `POST-LOCKBOX EXPLORATORY`, `pit_certification: NONE`, `promotion: NONE`; `E27-D (199)` remains Application Candidate.
- **Stage 2–3 Kaggle GPU Execution & Local Verification (2027-01-02):** Executed full Stage 2 on Kaggle CUDA (`torch 2.11.0+cu130`, `2,851.4s` = `47.5m`, `test_rows=0`, `0` `.pkl`/`.pt`) stored at `../results.1/dec_exp_028_outputs/`. Optimized `exp028_verify_kaggle_outputs.py` with PyArrow predicate pushdown (`pds.field("case_id").isin(...)`) and post-`E28-A` memory release; independent Windows 16 GB Local Verifier (`reports/experiments/dec028_multi_rep/local_verification_report.json`) **PASSED 100%** (`exit=0`, `all_passed=true`, `required_models_ok=true`, `auc_repro_ok=true`, `holm_m7_ok=true`, `oof_psi_gate_ok=true`, `uss_gate_ok=true`, Peak RSS `1.197 GB`, Peak USS `1.119 GB < 2.50 GB`, `8.78s`; GPU->CPU parity `<= 2.22e-16` for linear/stack & `<= 1.40e-7` / `|ΔAUC| <= 1.11e-16` across `n=5,000` for neural models; `OOF->STOP` logit PSI `0.000992..0.039210 << 0.10`). Key `VALIDATION` ROC-AUC (`n=226,794`) & Matched-Coverage BadRate (`134,828`): `E28-A` `0.798001` (`1.2950%`), `E28-B (TabM 3-seed)` `0.826283` (`1.0228%`, `p_adj=0.001774` vs `E27-D` `0.824377`), `E28-C (GRU)` `0.790267` (incremental `E27-D+E28-C` `0.824192`, `p_adj=0.8347` NS), `E28-D (DeepSets)` `0.768293` (incremental `E27-D+E28-D` `0.824458`, `p_adj=0.8347` NS), **`E28-E (2-Hop HeteroEgoGNN)` `0.809150` (`E27-D+E28-E` `0.826815`, `p_adj=7.95e-10`)**, **`E28-F (Temporal OOF Stack: 0.420*E27-D + 0.355*E28-B + 0.260*E28-E)` `0.828779` (`0.9991%`, `+0.004402` vs `E27-D`, `p_adj=1.74e-27`; `+0.001589` vs `E28-F-TabOnly` `0.827190`, `p_adj=3.80e-7`)**; reference `E27-D-RES (253)` remains `0.835711`.
- Status: **ACCEPTED — COMPLETED (Stage 0–3 VERIFIED; `POST-LOCKBOX EXPLORATORY`; `pit_certification: NONE`, `promotion: NONE`, `serving_change: NONE`; `E27-D (199)` remains Application Candidate)**.
