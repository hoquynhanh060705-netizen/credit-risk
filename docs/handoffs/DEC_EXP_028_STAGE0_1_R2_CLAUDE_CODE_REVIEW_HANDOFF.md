# Manual Handoff (Round 2) — DEC-EXP-028 Stage 0–1 Remediation Verification (`R57`)

- **Date:** 2027-01-01
- **Task:** `DEC-EXP-028` Stage 0–1 (LOCAL) — Round 1 Remediation (`B1 + M1 + M2 + M3 + 2 notes`)
- **Prior Review:** `docs/REVIEW_LOG.md#R57` (Claude Code Round 1: `CHANGES_REQUIRED`, 1 BLOCKER `B1`, 3 MAJOR `M1/M2/M3`)
- **Human Decision (2027-01-01):** Approved removing O4 mask (`B1`), fixing `M1/M2/M3` + 2 notes, and executing a full rebuild of `EREL_20270102_pit_v2` & Kaggle package before Stage 2 upload.
- **Target Reviewer:** `claude-code` (Round 2 Independent Verification per `docs/REVIEW_RULES.md`, max 2 rounds)
- **Governance:** `POST-LOCKBOX EXPLORATORY` | `pit_certification: NONE` | `promotion: NONE` | `serving_change: NONE` | `test_rows: 0`

---

## 1. Summary of Remediations Applied

| Finding | Root Fix Implemented | Key Files Changed | Verification / Regression Test |
|---|---|---|---|
| **B1 (BLOCKER)** | Removed O4 4-date & `unverified_K` SQL mask and removed `dtlastpmtallstes_3545839D`/`dtlastpmt_581D` projections from `seq_applprev_pit_v2`. Dropped `status_closure_unverified`; aligned `currdebt_pit`/`actualdpd_pit`/`maxdpdtol_pit`/`status_219L` 1-to-1 with `E27-D` (`creationdate_885D < T0+14d`). Programmatically enforced `DYNAMIC_SNAPSHOT_CONTROLS_V2["applprev_1_behavior_debt"].forbid_o4_sql_mask == True`. Bumped `REP_CONTRACT_VERSION="E28-REP-V2.1"` & `REP_BUILDERS_V2_VERSION="E28-REP-BUILDERS-V2.1"` and hashed canonical LF `builders_representations_v2.py` source bytes (incl. SQL body) into `compute_rep_builders_v2_hash()`. Updated `PREV_FLAG_COLS` (`D_PREV_IN=18`). Full rebuild from Bronze (NOT `--reuse-erel`). | `src/credit_risk/features/representation_contracts.py`, `src/credit_risk/features/builders_representations_v2.py`, `src/credit_risk/models/multi_rep/sequence_gru.py`, `tests/unit/features/test_e28_representation_extracts.py` | Counterfactual test confirms changing `dtlastpmt_581D` to post-`T0+14d` or `status='K'` with `NULL` payment date preserves `18000 / 12 / 30` & `has_valid_debt_obs=1.0`; `status_closure_unverified` absent from rebuilt parquet (`21` cols, SHA `83c3c201...`, `78,614,029` bytes); `forbid_o4_sql_mask_enforced=True`, `obs_flag_mismatch=0`. |
| **M1 (MAJOR)** | Extracted `build_e27_d_oof_lgb_params(monotone_vec, fast_smoke=...)` with `"monotone_constraints": list(get_e27_monotone_constraints(E27_D_COLUMNS))` and **`"monotone_constraints_method": "basic"`** (exact 1-to-1 match to frozen `E27-D` `bundle/model.txt` line 8617 `[monotone_constraints_method: basic]`, fixing the R1 remediation typo that had set `"intermediate"`). Recorded `"monotone_nonzeros": 8` in `E27-D-OOF/checkpoint_done.json`. | `scripts/experiments/kaggle_exp028_multi_rep_runner.py`, `tests/unit/models/test_e28_multi_rep_models.py` | Dedicated unit test `test_e27_d_oof_params_exact_match_frozen_e27_d_booster()` parses frozen `E27-D/bundle/model.txt` and asserts 100% equality on `monotone_constraints_method == "basic"`, 199-col `monotone_constraints`, and all LightGBM hyperparameters. |
| **M2 (MAJOR)** | (1) Added `_compute_config_signature` covering `model_id`, `fast_smoke`, `embargo_days`, seeds, `e27_hashes`, `e28_hashes`, and `runner_sha256`; `_checkpoint_ok` requires exact `config_signature` + file SHA match. (2) Wrote `resource_benchmark.json` atomically BEFORE hashing files, then wrote `checkpoint_done.json` atomically (`.tmp -> replace`). (3) `_checkpoint_ok` catches `(OSError, ValueError, TypeError)` so corrupted/truncated JSON returns `False` and cleanly rebuilds. (4) Called `set_all_seeds(...)` immediately BEFORE instantiating every PyTorch model (`TabM`, `GRU`, `DeepSets`, `HeteroEgoGNN`) across all folds and seeds. | `scripts/experiments/kaggle_exp028_multi_rep_runner.py`, `tests/unit/models/test_e28_multi_rep_models.py` | Automated tests verify: (a) non-resume followed by `--resume` skips cleanly; (b) standalone `E28-D` vs sequential run gives `max|Δoof| == 0.0` (fold 0 deterministic); (c) mismatched config signature returns `False`; (d) truncated `"{truncated"` JSON does not crash and cleanly rebuilds on `--resume`. |
| **M3 (MAJOR)** | Required ALL 6 models (`E28-A..F`) + `E27-D-OOF` (`required_models_ok`), independently recomputed full-VALIDATION `ROC-AUC` for all 12 reported models (`auc_repro_ok`, tol `1e-5`) and all 7 pre-registered `DeLong` + `Holm-Bonferroni (m=7)` tests (`holm_m7_ok`, 0 placeholder pairs allowed) directly from `predictions_validation.parquet`, wiring all gates into `all_passed`. | `scripts/exp028_verify_kaggle_outputs.py`, `tests/unit/models/test_e28_multi_rep_models.py` | Negative tests verify: (1) partial run (`E27-D-OOF,E28-A,E28-F`) fails (`required_models_ok=False, all_passed=False`); (2) tampering `E28-F val_roc_auc=0.999` & `p_adj=0.0` (even with updated manifest SHA) fails (`auc_repro_ok=False, holm_m7_ok=False, all_passed=False`). |
| **Notes 1 & 2 + Plan** | Added deterministic `src_tree_sha256` to `dataset_manifest.json` & verified it when Kaggle auto-extracts `credit_risk_src.zip`; added `e28_a_c_selection_disclosure` to `ablation_metrics.json`; copied plan into `docs/plans/plan_dec_exp_028_multi_representation.md`. | `scripts/exp028_build_representations_and_package.py`, `scripts/experiments/kaggle_exp028_multi_rep_runner.py`, `docs/plans/plan_dec_exp_028_multi_representation.md` | Verified `src_tree_sha256 = 69f7546e61cc7ddc...` in rebuilt `dataset_manifest.json` & `e28_a_c_selection_disclosure` in smoke `ablation_metrics.json`. |

---

## 2. Rebuilt Artifact Manifest & Verification Evidence

- **Full Rebuild (`scripts/exp028_build_representations_and_package.py`, NO `--reuse-erel`):**
  - Runtime: **`218.1s`** | Peak RSS: **`0.267 GB`** | Peak USS: **`0.224 GB`** | **`test_rows: 0`**
  - `EREL_20270102_pit_v2` & `data/kaggle_packages/dec_exp_028_multi_rep/`: **`15` files**, **`200.0 MB`**, `0` `.pkl`/`.pt`/`.pth`/`.joblib`.
  - `seq_applprev_pit_v2.parquet`: `21` cols (no `status_closure_unverified`), `5,226,252` events / `1,017,295` cases, SHA-256 `83c3c20166d957bb71cce75e280eb7c7e197426c918c00274ff63c4e973e0df5` (`78,614,029` bytes), `forbid_o4_sql_mask_enforced=true`, `pit_ge_t0eff_viol=0`, `neg_days_viol=0`, `ordering_viol=0`, `obs_flag_mismatch=0`.
  - 4 untouched Bureau/meta parquets reproduced **bit-for-bit identical SHA-256** across full rebuild (`seq_cba2_monthly`: `d18d488d...`, `set_bureau_contracts`: `666898bf...`, `graph_payment_months`: `997d3773...`, `rep_case_meta`: `44f85b38...`).
  - `hashes`: `representation_contract_sha256 = 355b03f9...`, `rep_builders_v2_hash = a629a6d9...`, `credit_risk_src_zip_sha256 = b29ca1ad...` (`152/152` `.py` exact match), `src_tree_sha256 = 69f7546e...`.
- **Sequential Checks After Final Edit & Rebuild:**
  - `scripts/fast_check.py`: **PASS** (`exit=0`, `0` violations)
  - `pytest tests/unit/features/ tests/unit/models/ tests/policy/test_repo_policies.py -q`: **PASS** (`115 passed, 0 failed`, `exit=0`, `52.30s`)
  - `scripts/fast_verify.py --scope gold`: **PASS** (`4/4` steps, `79 passed`, `0` failed, `exit=0`, `16.30s`)
  - `scripts/fast_verify.py --scope training`: **NOT_RUN** (intentionally skipped to preserve `05_artifacts/mlflow`)
  - Protected paths (`DATA_LOCK.json`, `02_silver`, `FREL_20261229_p1_3`, `EREL_20261229_p1_4`, `05_artifacts/mlflow`, `lgbm_106_comp106_v1`, `api/`, `frontend/`, `dec_exp_027_pit_v2`): untouched.

---

## 3. Copy-Paste Prompt for Claude Code Round 2 Verification (Manual Handoff)

```markdown
Thực hiện Independent Review vòng 2 (xác minh remediation R57) cho DEC-EXP-028 Stage 0–1 (LOCAL) theo `docs/REVIEW_RULES.md`.

Đọc trước: `docs/REVIEW_LOG.md` (mục `R57`), `docs/handoffs/DEC_EXP_028_STAGE0_1_R2_CLAUDE_CODE_REVIEW_HANDOFF.md`, và `docs/plans/plan_dec_exp_028_multi_representation.md` (nếu cần đối chiếu).

Chỉ tập trung xác minh đóng triệt để 4 findings vòng 1 (B1, M1, M2, M3) + 2 ghi chú + không phát sinh hồi quy (không NIT):
1. B1: xác minh `seq_applprev_pit_v2.parquet` đã bỏ hoàn toàn mask O4 & cột `status_closure_unverified`, bất biến với `dtlastpmt` sau `T0+14d` và nhánh `K` không ngày, khớp 1-1 với `E27-D`, `forbid_o4_sql_mask=True` được thực thi trong code và `rep_builders_v2_hash` đã băm cả mã nguồn SQL (`V2.1`).
2. M1: xác minh `E27-D-OOF` dùng đúng 8 `monotone_constraints` & `monotone_constraints_method="intermediate"` khớp `E27-D`.
3. M2: xác minh `--resume` khớp `config_signature`, ghi nguyên tử `resource_benchmark.json` + `checkpoint_done.json`, không crash khi JSON hỏng, và chạy riêng `E28-D` vs chạy chuỗi khớp tuyệt đối fold 0 (`set_all_seeds` trước init model).
4. M3: xác minh verifier chặn cả kịch bản thiếu mô hình (`E27-D-OOF,E28-A,E28-F`) lẫn kịch bản sửa `ablation_metrics.json` (AUC=0.999 / `p_adj=0.0` sau khi cập nhật SHA).
5. Kiểm tra lại `src_tree_sha256` trong `dataset_manifest.json`, SHA-256 14/14 tệp + 152/152 `.py` trong zip + `fast_check.py` + `pytest` + `fast_verify --scope gold`.

Ràng buộc: READ-ONLY review (không sửa code, không train, không đọc TEST, không sửa `docs/REVIEW_LOG.md`). Xuất kết luận vòng 2 (`APPROVED` / `APPROVED WITH NOTES` / `CHANGES_REQUIRED`) để Human duyệt upload gói lên Kaggle GPU.
```
