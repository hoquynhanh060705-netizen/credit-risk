"""End-to-end synthetic & boundary tests for Phase 2 P2.1–P2.4 (Batch FTI, Prediction Store, Adapter & Monitoring)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.features.builders import compute_pit_policy_hash, compute_tabular_formula_hash
from credit_risk.features.cache import build_cached_split_matrices
from credit_risk.features.manifest import compute_file_sha256, write_cohort_manifest
from credit_risk.features.registry import get_feature_profile
from credit_risk.features.views import GROUP_TO_COHORT_FILE
from credit_risk.models.batch_decision_adapter import (
    build_batch_decision_support_cases,
    classify_pd_simulation_tier,
    run_pure_p2_monitoring,
)
from credit_risk.models.batch_inference import (
    PREDICTION_SCHEMA,
    score_cohort_profile_to_prediction_store,
    verify_prediction_manifest,
)
from credit_risk.models.calibration import ProbabilityCalibrator
from credit_risk.models.fti_training import package_existing_lgbm_bundle


def _build_synthetic_p2_environment(tmp_path: Path) -> dict[str, Path | dict[str, int]]:
    """Create minimal valid comp_106 cohort release + cached splits + fitted booster for P2 tests."""
    rng = np.random.default_rng(123)
    profile = get_feature_profile("comp_106")
    n_fit, n_stop, n_val = 80, 60, 75
    total = n_fit + n_stop + n_val

    case_ids = np.arange(1, total + 1, dtype=np.int64)
    subsplits = (["TRAIN_FIT"] * n_fit) + (["TRAIN_STOP"] * n_stop) + (["VALIDATION"] * n_val)
    split_df = pd.DataFrame({"case_id": case_ids, "internal_subsplit": subsplits})
    split_map = tmp_path / "split_map.parquet"
    pq.write_table(pa.Table.from_pandas(split_df, preserve_index=False), split_map)
    split_sha = compute_file_sha256(split_map)
    cohorts = {"TRAIN_FIT": n_fit, "TRAIN_STOP": n_stop, "VALIDATION": n_val}

    # Add synthetic TEST row in base_labels_parquet to confirm perimeter blocks it everywhere
    targets = rng.integers(0, 2, size=total, dtype=np.int32)
    targets[0], targets[1] = 0, 1
    targets[n_fit], targets[n_fit + 1] = 0, 1
    targets[n_fit + n_stop], targets[n_fit + n_stop + 1] = 0, 1
    labels_df = pd.DataFrame(
        {
            "case_id": case_ids,
            "target": targets,
            "date_decision": ["2020-01-15"] * total,
            "WEEK_NUM": [1] * total,
            "MONTH": [202001] * total,
        }
    )
    base_labels_pq = tmp_path / "base_labels.parquet"
    pq.write_table(pa.Table.from_pandas(labels_df, preserve_index=False), base_labels_pq)

    data_lock = tmp_path / "DATA_LOCK.json"
    data_lock.write_text('{"lock": "p2_syn_v1"}', encoding="utf-8")
    lock_sha = compute_file_sha256(data_lock)

    # Group columns of comp_106 into their cohort parquet files
    by_file: dict[str, list] = {}
    for col in profile.columns:
        by_file.setdefault(GROUP_TO_COHORT_FILE[col.group], []).append(col)

    cohort_dir = tmp_path / "02_features" / "cohort_tabular" / "FREL_syn"
    cohort_dir.mkdir(parents=True)
    cat_choices = {
        "gender": ["F", "M"],
        "education_level": ["P17_36_170", "P97_36_170"],
        "marital_status": ["MARRIED", "SINGLE"],
        "income_type": ["SALARIED", "SELFEMPLOYED"],
        "card_type": ["INSTANT", "REGULAR"],
        "credit_type": ["CAL", "COL"],
        "two_bod_filling": ["FO", "BO"],
        "housing_type": ["OWN", "RENT"],
    }
    included_groups: list[str] = []
    for fname, cols in by_file.items():
        grp_name = fname.replace(".parquet", "")
        included_groups.append(grp_name)
        gdict: dict[str, object] = {"case_id": case_ids}
        for c in cols:
            if c.dtype == "category":
                choices = cat_choices.get(c.name, ["C1", "C2"])
                gdict[c.name] = rng.choice(choices, size=total).tolist()
            elif c.dtype == "bool":
                gdict[c.name] = rng.integers(0, 2, size=total).astype(bool)
            else:
                vals = rng.normal(loc=10.0, scale=2.0, size=total).astype(np.float32)
                # Shift VALIDATION slightly so PSI > 0 is guaranteed deterministically
                vals[n_fit + n_stop :] += np.float32(0.75)
                gdict[c.name] = vals
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(gdict), preserve_index=False), cohort_dir / fname)

    write_cohort_manifest(
        cohort_dir,
        release_id="FREL_syn",
        source_lock_sha256=lock_sha,
        split_map_sha256=split_sha,
        pit_policy_hash=compute_pit_policy_hash(),
        tabular_formula_hash=compute_tabular_formula_hash(),
        p2_formula_hash=None,
        included_groups=included_groups,
        expected_rows=total,
        diagnostics={"synthetic": True},
    )

    con = duckdb.connect()
    try:
        cache_dir = build_cached_split_matrices(
            con,
            profile_name="comp_106",
            cohort_dir=cohort_dir,
            split_map_path=split_map,
            output_root=tmp_path / "03_training_datasets",
            data_lock_path=data_lock,
            repo_root=tmp_path,
            expected_split_map_sha256=split_sha,
            expected_cohort_counts=cohorts,
            shard_overrides={"base": [base_labels_pq]},
        )
    finally:
        con.close()

    # Fit a tiny LightGBM + Platt matching comp_106 vocabulary & columns
    x_fit = pq.read_table(cache_dir / "x_train_fit.parquet").to_pandas()
    y_fit = pq.read_table(cache_dir / "y_train_fit.parquet").to_pandas()["target"].to_numpy()
    feats = list(profile.column_names)
    vocab = json.loads((cache_dir / "categorical_vocabulary.json").read_text(encoding="utf-8"))
    for col, cats in vocab.items():
        x_fit[col] = x_fit[col].astype(object).astype(pd.CategoricalDtype(categories=cats))
    ds = lgb.Dataset(x_fit[feats], label=y_fit, categorical_feature=list(vocab.keys()))
    booster = lgb.train(
        {"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 2, "verbosity": -1},
        ds,
        num_boost_round=5,
    )
    cal = ProbabilityCalibrator.from_dict({"method": "platt", "A": 1.02, "B": -0.15})

    src_model_dir = tmp_path / "source_lgbm_106"
    src_model_dir.mkdir()
    (src_model_dir / "model.txt").write_text(booster.model_to_string(), encoding="utf-8")
    (src_model_dir / "feature_list.json").write_text(json.dumps(feats), encoding="utf-8")
    cal.to_json(src_model_dir / "calibrator.json")

    for stem in ("train_stop", "validation"):
        x_sp = pq.read_table(cache_dir / f"x_{stem}.parquet").to_pandas()
        y_sp = pq.read_table(cache_dir / f"y_{stem}.parquet").to_pandas()
        for col, cats in vocab.items():
            x_sp[col] = x_sp[col].astype(object).astype(pd.CategoricalDtype(categories=cats))
        r_p = booster.predict(x_sp[feats])
        c_p = cal.predict_proba(r_p)
        pq.write_table(
            pa.Table.from_pandas(
                pd.DataFrame({"case_id": x_sp["case_id"], "y_true": y_sp["target"], "raw_pd": r_p, "calibrated_pd": c_p}),
                preserve_index=False,
            ),
            src_model_dir / f"predictions_{stem}.parquet",
        )

    return {
        "tmp_path": tmp_path,
        "split_map": split_map,
        "split_sha": split_sha,
        "cohorts": cohorts,
        "data_lock": data_lock,
        "cohort_dir": cohort_dir,
        "cache_dir": cache_dir,
        "src_model_dir": src_model_dir,
    }


def test_p2_1_to_p2_4_end_to_end_and_safety_boundaries(tmp_path: Path) -> None:
    env = _build_synthetic_p2_environment(tmp_path)
    split_map = Path(env["split_map"])
    split_sha = str(env["split_sha"])
    cohorts = dict(env["cohorts"])
    data_lock = Path(env["data_lock"])
    cohort_dir = Path(env["cohort_dir"])
    cache_dir = Path(env["cache_dir"])
    src_model_dir = Path(env["src_model_dir"])

    # P2.1: Package existing lgbm_106 into ModelBundle and verify 0.0 prediction parity
    bundle_dir = tmp_path / "bundles" / "lgbm_106_comp106_v1"
    pkg_res = package_existing_lgbm_bundle(
        source_model_dir=src_model_dir,
        cohort_dir=cohort_dir,
        cache_dir=cache_dir,
        split_map_path=split_map,
        bundle_out_dir=bundle_dir,
        data_lock_path=data_lock,
        repo_root=tmp_path,
        expected_split_map_sha256=split_sha,
        expected_cohort_counts=cohorts,
    )
    assert pkg_res["parity"]["train_stop"]["passed"] is True
    assert pkg_res["parity"]["validation"]["passed"] is True
    assert pkg_res["parity"]["validation"]["max_abs_cal_diff"] <= 1e-12

    con = duckdb.connect()
    try:
        # P2.3: Batch Inference via Virtual Feature View into Prediction Store (zero risk_band column!)
        pred_dir = tmp_path / "04_predictions" / "PRED_syn"
        pred_res = score_cohort_profile_to_prediction_store(
            con,
            bundle_dir=bundle_dir,
            cohort_dir=cohort_dir,
            split_map_path=split_map,
            output_dir=pred_dir,
            profile_name="comp_106",
            splits=("TRAIN_STOP", "VALIDATION"),
            data_lock_path=data_lock,
            repo_root=tmp_path,
            expected_split_map_sha256=split_sha,
            expected_cohort_counts=cohorts,
        )
        assert pred_res["manifest"]["test_rows"] == 0
        val_tbl = pq.read_table(pred_dir / "predictions_validation.parquet")
        assert val_tbl.schema.names == PREDICTION_SCHEMA.names
        assert "risk_band" not in val_tbl.schema.names

        # Check parity of Virtual View batch inference vs reference predictions
        ref_val = pq.read_table(src_model_dir / "predictions_validation.parquet").to_pandas().sort_values("case_id").reset_index(drop=True)
        got_val = val_tbl.to_pandas().sort_values("case_id").reset_index(drop=True)
        assert np.max(np.abs(got_val["calibrated_pd"].to_numpy() - ref_val["calibrated_pd"].to_numpy())) <= 1e-12

        # P2.4: Decision Support Adapter (pred_contrib=True, SIMULATION_ONLY) & Pure Monitoring
        from credit_risk.mlops.bundle import load_model_bundle

        loaded_bundle = load_model_bundle(bundle_dir)
        ds_cases = build_batch_decision_support_cases(
            con,
            bundle=loaded_bundle,
            pred_dir=pred_dir,
            cohort_dir=cohort_dir,
            split_map_path=split_map,
            split_name="VALIDATION",
            sample_limit=5,
            top_k=3,
            data_lock_path=data_lock,
            repo_root=tmp_path,
            expected_split_map_sha256=split_sha,
            expected_cohort_counts=cohorts,
        )
        assert ds_cases["scope"] == "SIMULATION_ONLY"
        assert ds_cases["automated_approval"] is False
        assert ds_cases["shap_method"] == "lightgbm_pred_contrib_native"
        assert ds_cases["n_cases"] == 5 and len(ds_cases["cases"][0]["top_factors"]) == 3
        assert isinstance(json.dumps(ds_cases), str)  # must be pure JSON serializable without default=str
        assert classify_pd_simulation_tier(0.01) == "SIMULATION_ONLY_LOW_RISK"
        assert classify_pd_simulation_tier(0.10) == "SIMULATION_ONLY_MEDIUM_RISK"
        assert classify_pd_simulation_tier(0.20) == "SIMULATION_ONLY_HIGH_RISK"

        mon_out = tmp_path / "mon_report.json"
        mon = run_pure_p2_monitoring(
            con,
            pred_dir=pred_dir,
            cohort_dir=cohort_dir,
            split_map_path=split_map,
            y_reference_parquet=cache_dir / "y_train_stop.parquet",
            y_eval_parquet=cache_dir / "y_validation.parquet",
            data_lock_path=data_lock,
            repo_root=tmp_path,
            expected_split_map_sha256=split_sha,
            expected_cohort_counts=cohorts,
            out_report_path=mon_out,
        )
        assert mon["test_rows"] == 0
        assert mon["data_quality"]["ref_rows"] == 60
        assert mon["data_quality"]["cur_rows"] == 75
        assert mon["feature_drift_summary"]["max_psi"] > 0.0
        assert mon["performance"]["validation"]["calibrated"]["ece10"] >= 0.0
        assert mon["score_drift"]["psi"] >= 0.0
        assert mon_out.is_file()

        # Negative tests: TEST perimeter rejected everywhere, tampered prediction manifest rejected
        with pytest.raises(PermissionError, match="SAFE-01 Violation"):
            score_cohort_profile_to_prediction_store(
                con,
                bundle=loaded_bundle,
                cohort_dir=cohort_dir,
                split_map_path=split_map,
                output_dir=tmp_path / "bad_pred",
                splits=("QUARANTINED_INTERNAL_TEST",),
                data_lock_path=data_lock,
                repo_root=tmp_path,
                expected_split_map_sha256=split_sha,
                expected_cohort_counts=cohorts,
            )
        with pytest.raises(PermissionError, match="SAFE-01 Violation"):
            run_pure_p2_monitoring(
                con,
                pred_dir=pred_dir,
                cohort_dir=cohort_dir,
                split_map_path=split_map,
                y_reference_parquet=cache_dir / "y_train_stop.parquet",
                y_eval_parquet=cache_dir / "y_validation.parquet",
                eval_split="QUARANTINED_INTERNAL_TEST",
                data_lock_path=data_lock,
                repo_root=tmp_path,
                expected_split_map_sha256=split_sha,
                expected_cohort_counts=cohorts,
            )
        # Pre-publish verification gate failure must preserve existing pred_dir untouched
        keep_sentinel = pred_dir / "keep_old.txt"
        keep_sentinel.write_text("OLD_PRED_OK", encoding="utf-8")

        def _fail_pre_publish(_staging: Path) -> None:
            raise RuntimeError("simulated parity failure")

        with pytest.raises(RuntimeError, match="simulated parity failure"):
            score_cohort_profile_to_prediction_store(
                con,
                bundle=loaded_bundle,
                cohort_dir=cohort_dir,
                split_map_path=split_map,
                output_dir=pred_dir,
                profile_name="comp_106",
                splits=("VALIDATION",),
                data_lock_path=data_lock,
                repo_root=tmp_path,
                expected_split_map_sha256=split_sha,
                expected_cohort_counts=cohorts,
                allow_replace=True,
                pre_publish_verify_fn=_fail_pre_publish,
            )
        assert keep_sentinel.read_text(encoding="utf-8") == "OLD_PRED_OK"
        keep_sentinel.unlink()

        # Tamper manifest test_rows -> SAFE-01 failure
        m_path = pred_dir / "prediction_manifest.json"
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        m_data["test_rows"] = 1
        m_path.write_text(json.dumps(m_data), encoding="utf-8")
        with pytest.raises(ValueError, match="SAFE-01 Violation"):
            verify_prediction_manifest(pred_dir)
    finally:
        con.close()


def test_p2_4_never_imports_forbidden_monitoring_entrypoints_or_shap() -> None:
    """Enforce MAJOR-1 & MINOR-2 via AST: no monitoring.performance / monitoring.drift / shap."""
    src_path = Path(__file__).resolve().parents[3] / "src" / "credit_risk" / "models" / "batch_decision_adapter.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("credit_risk.monitoring.performance", "credit_risk.monitoring.drift.", "shap")), node.module
            if node.module == "credit_risk.monitoring":
                names = {a.name for a in node.names}
                assert "performance" not in names and "drift" not in names, names
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("credit_risk.monitoring.performance", "shap"))
                assert alias.name != "credit_risk.monitoring.drift"
