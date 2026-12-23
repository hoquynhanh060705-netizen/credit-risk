"""G1.5: verified V5 loader, isolated MLflow registration, 3-way benchmark and online/offline parity (synthetic data)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.api.service import DualModelEngine
from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.tracker import CreditRiskTracker
from credit_risk.models import dataset
from credit_risk.models.benchmark import delong_paired_test, evaluate_3way_benchmark
from credit_risk.models.dataset import get_feature_metadata
from credit_risk.models.matrix_builder import build_model_matrix_v5, cast_v5_numeric
from credit_risk.models.train_v5 import (
    BASE_CONFIG_PATH,
    MODEL_NAME,
    _load_params,
    _train_one,
    load_verified_v5_matrices,
    train_challenger_v5,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_ID = "GREL_SYNTH_V5"
SPLIT_ROWS = {"train_fit": 60, "train_stop": 30, "validation": 30}
CASE_BASE = {"train_fit": 1000, "train_stop": 2000, "validation": 3000}
META = get_feature_metadata(wave=4)
FAST_PARAMS = {"n_estimators": 6, "num_leaves": 4, "min_child_samples": 2, "n_jobs": 1, "learning_rate": 0.2}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_release(root: Path) -> Path:
    """Synthetic Gold release in which `housing_type` is entirely NULL (empty vocabulary), like the real data."""
    rel = root / RELEASE_ID
    for d in ("scaffolds", "labels", "feature_tables/d08_cashflow_liquidity"):
        (rel / d).mkdir(parents=True)
    rng = np.random.default_rng(3)
    labels = []
    for split, n in SPLIT_ROWS.items():
        ids = [CASE_BASE[split] + i for i in range(n)]
        dates = [f"2020-0{1 + i % 2}-{i % 27 + 1:02d}" for i in range(n)]
        targets = [int(i % 3 == 0) for i in range(n)]
        pq.write_table(pa.table({"case_id": ids, "date_decision": dates, "internal_subsplit": [split.upper()] * n}),
                       rel / "scaffolds" / f"{split}_scaffold.parquet")
        labels.append(pd.DataFrame({"case_id": ids, "target": targets, "date_decision": dates}))
        data: dict[str, list] = {"case_id": ids}
        for c in META.numeric_columns:
            data[c] = (rng.normal(size=n) + np.array(targets) * 0.5).round(3).tolist()
        for c in META.categorical_columns:
            data[c] = [None] * n if c == "housing_type" else [("A", "B", "C")[(i + j) % 3] for j, i in enumerate(range(n))]
        for c in META.boolean_columns:
            data[c] = [bool(i % 2) for i in range(n)]
        pq.write_table(pa.table(data), rel / "feature_tables" / "d08_cashflow_liquidity" / f"{split}.parquet")
    pq.write_table(pa.Table.from_pandas(pd.concat(labels, ignore_index=True), preserve_index=False),
                   rel / "labels" / "gold_labels.parquet")
    artifacts = {p.relative_to(rel).as_posix(): {"sha256": _sha(p)} for p in sorted(rel.rglob("*.parquet"))}
    (rel / "gold_release_manifest.json").write_text(json.dumps({"gold_release_id": RELEASE_ID, "artifacts": artifacts}),
                                                    encoding="utf-8")
    return rel


@pytest.fixture
def matrices(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    """(matrix_dir, data_lock_path) built through the real matrix_builder from the synthetic release."""
    for split, n in SPLIT_ROWS.items():
        monkeypatch.setitem(dataset.SPLIT_ROW_COUNTS, split, n)
    rel = _write_release(tmp_path)
    manifest_sha = _sha(rel / "gold_release_manifest.json")
    out = tmp_path / "matrix"
    build_model_matrix_v5(rel, RELEASE_ID, manifest_sha, out)
    lock = tmp_path / "DATA_LOCK.json"
    lock.write_text(json.dumps({"gold_rev1": {"release_id": RELEASE_ID, "manifest_sha256": manifest_sha}}), encoding="utf-8")
    return out, lock


def test_loader_restores_empty_categorical_dtype_from_parquet(matrices) -> None:
    matrix_dir, lock = matrices
    raw = pd.read_parquet(matrix_dir / "X_validation_v2.parquet")
    assert not isinstance(raw["housing_type"].dtype, pd.CategoricalDtype)  # the Parquet round-trip loses it

    ds = load_verified_v5_matrices(matrix_dir, lock)
    assert len(ds.feature_names) == 134 and "case_id" not in ds.X_fit.columns
    for frame in (ds.X_fit, ds.X_stop, ds.X_val):
        for col in META.categorical_columns:
            assert isinstance(frame[col].dtype, pd.CategoricalDtype)
    assert ds.X_fit["housing_type"].cat.categories.tolist() == []
    clf = lgb.LGBMClassifier(**FAST_PARAMS, verbosity=-1)
    clf.fit(ds.X_fit, ds.y_fit)  # must not raise on the empty-category column
    assert clf.predict_proba(ds.X_val).shape == (SPLIT_ROWS["validation"], 2)


def test_v5_trainer_fails_closed_on_tampered_matrix(matrices) -> None:
    matrix_dir, lock = matrices
    target = matrix_dir / "X_train_fit_v2.parquet"
    blob = bytearray(target.read_bytes())
    blob[len(blob) // 2] ^= 0x01  # flip one bit
    target.write_bytes(bytes(blob))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_v5_matrices(matrix_dir, lock)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        train_challenger_v5(matrix_dir, lock, output_dir=matrix_dir / "out", params=FAST_PARAMS)


def _real_challenger_alias() -> str | None:
    db = REPO_ROOT / "05_artifacts" / "mlflow" / "mlflow.db"
    if not db.exists():
        return None
    with sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True) as conn:
        row = conn.execute("SELECT version FROM registered_model_aliases WHERE alias = 'Challenger'").fetchall()
    return json.dumps(row)


def test_v5_mlflow_tracker_isolation(matrices, tmp_path: Path) -> None:
    matrix_dir, lock = matrices
    before = _real_challenger_alias()
    tracker = CreditRiskTracker(MLflowConfig(
        repo_root=tmp_path, sqlite_db_path=tmp_path / "iso_mlflow.db", artifact_root=tmp_path / "iso_artifacts",
        default_experiment_name="iso_v5"))
    results = train_challenger_v5(matrix_dir, lock, output_dir=tmp_path / "v5_out", params=FAST_PARAMS, tracker=tracker)

    assert set(results) == {"clean_3way", "sample_parity"}
    for name in ("model.txt", "model_clean_3way.pkl", "model_sample_parity.txt", "model_sample_parity.pkl", "feature_list.json",
                 "training_config_clean_3way.json", "metrics_sample_parity.json", "predictions_validation_clean_3way.parquet"):
        assert (tmp_path / "v5_out" / name).exists(), name
    cfg = json.loads((tmp_path / "v5_out" / "training_config_clean_3way.json").read_text(encoding="utf-8"))
    assert cfg["lightgbm"]["force_col_wise"] is True and cfg["lightgbm"]["learning_rate"] == 0.2  # base config + override
    assert isinstance(cfg["early_stopping_triggered"], bool)
    metrics = json.loads((tmp_path / "v5_out" / "metrics_clean_3way.json").read_text(encoding="utf-8"))
    assert metrics["early_stopping_triggered"] == (metrics["best_iteration"] < FAST_PARAMS["n_estimators"])

    assert tracker.get_model_version_by_alias(MODEL_NAME, "Challenger_V5_candidate").version
    assert tracker.get_model_version_by_alias(MODEL_NAME, "Challenger_V5_Parity_candidate").version
    for forbidden in ("Challenger", "Challenger_Parity"):
        with pytest.raises(Exception):
            tracker.get_model_version_by_alias(MODEL_NAME, forbidden)
    assert _real_challenger_alias() == before  # real registry untouched


def _preds(model: str, ids: np.ndarray, y: np.ndarray, dates: list[str], score: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"model": model, "case_id": ids, "date_decision": dates, "y_true": y, "y_score": score})


def test_3way_benchmark_filters_champion_lightgbm(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = 300
    ids = np.arange(5000, 5000 + n)
    y = (rng.random(n) < 0.2).astype(int)
    dates = [f"2020-0{1 + i % 3}-15" for i in range(n)]

    def noisy(scale: float) -> np.ndarray:
        return np.clip(0.1 + 0.3 * y + rng.normal(0, scale, n), 0.001, 0.999)

    s_lgbm, s_v4, s_v5, s_par = noisy(0.1), noisy(0.15), noisy(0.12), noisy(0.13)
    champion = pd.concat([
        _preds("naive", ids, y, dates, np.full(n, 0.2)),
        _preds("logistic_regression", ids, y, dates, rng.random(n)),
        _preds("lightgbm", ids, y, dates, s_lgbm),
    ])
    champion_path = tmp_path / "champion.parquet"
    champion.to_parquet(champion_path, index=False)
    v4, v5 = tmp_path / "v4", tmp_path / "v5"
    v4.mkdir(), v5.mkdir()
    _preds("v4", ids, y, dates, s_v4).to_parquet(v4 / "predictions_validation_clean_3way.parquet", index=False)
    _preds("v5", ids, y, dates, s_v5).to_parquet(v5 / "predictions_validation_clean_3way.parquet", index=False)
    _preds("v5p", ids, y, dates, s_par).to_parquet(v5 / "predictions_validation_sample_parity.parquet", index=False)
    x = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    for d in (v4, v5):
        lgb.train({"verbosity": -1, "num_leaves": 4, "min_data_in_leaf": 5}, lgb.Dataset(x, y), 5).save_model(str(d / "model.txt"))
        (d / "metrics_clean_3way.json").write_text(json.dumps({"best_iteration": 5, "early_stopping_triggered": False}), encoding="utf-8")
    y_val = tmp_path / "y_validation_v2.parquet"
    pd.DataFrame({"case_id": ids, "target": y.astype("int32"), "date_decision": dates}).to_parquet(y_val, index=False)

    out = tmp_path / "reports"
    report = evaluate_3way_benchmark(champion_path, v4, v5, y_val, out)

    assert report["validation_cases"] == n  # only the 'lightgbm' rows of the 3-model champion file
    assert report["metrics"]["champion_a"]["roc_auc"] == pytest.approx(roc_auc_score(y, s_lgbm), abs=1e-6)
    assert report["metrics"]["champion_a"]["roc_auc"] != pytest.approx(roc_auc_score(y, np.full(n, 0.2)))
    assert report["sha256"]["champion_a_predictions"] == _sha(champion_path)
    assert report["sha256"]["v5_model_txt"] == _sha(v5 / "model.txt") and len(report["sha256"]) == 7
    saved = json.loads((out / "challenger_v5_3way_audit.json").read_text(encoding="utf-8"))
    assert saved["sha256"] == report["sha256"]
    md = (out / "challenger_v5_3way_audit.md").read_text(encoding="utf-8")
    assert "SHA-256" in md and report["sha256"]["v4_model_txt"] in md and "early_stopping_triggered" in md

    # 1:1 alignment is enforced: a shuffled challenger file must be rejected
    _preds("v4", ids[::-1][:n - 1], y[::-1][:n - 1], dates[:n - 1], s_v4[:n - 1]).to_parquet(
        v4 / "predictions_validation_clean_3way.parquet", index=False)
    with pytest.raises(ValueError, match="rows"):
        evaluate_3way_benchmark(champion_path, v4, v5, y_val, out)


def test_v5_online_offline_parity_real_engine() -> None:
    """Serving path (_row_to_matrix on float32-cast rows) must match pandas-categorical scoring, incl. empty vocab."""
    rng = np.random.default_rng(5)
    n = 500
    vocab = {c: ["A", "B", "C"] for c in META.categorical_columns}
    vocab["housing_type"] = []  # real situation: never populated in train
    raw = pd.DataFrame({c: rng.normal(size=n) for c in META.numeric_columns})
    for c in META.categorical_columns:
        raw[c] = None if c == "housing_type" else rng.choice(["A", "B", "C", None], size=n)
    for c in META.boolean_columns:
        raw[c] = rng.random(n) < 0.5
    y = ((raw[META.numeric_columns[0]] + (raw["gender"] == "A") * 1.0 + rng.normal(0, 0.5, n)) > 0.8).astype(int)

    def offline_frame(frame: pd.DataFrame) -> pd.DataFrame:
        out = cast_v5_numeric(frame, META.numeric_columns)
        for c in META.categorical_columns:
            s = out[c].astype(object)
            out[c] = s.where(s.isin(vocab[c])).astype(pd.CategoricalDtype(categories=vocab[c], ordered=False))
        for c in META.boolean_columns:
            out[c] = out[c].astype(bool)
        return out[META.all_feature_columns]

    clf = lgb.LGBMClassifier(n_estimators=30, num_leaves=7, min_child_samples=5, verbosity=-1, n_jobs=1)
    clf.fit(offline_frame(raw), y)
    booster = lgb.Booster(model_str=clf.booster_.model_to_string())

    test = raw.head(80).copy()
    test.loc[test.index[:15], META.numeric_columns[:10]] = np.nan  # NULLs
    test.loc[test.index[:15], "marital_status"] = None
    test.loc[test.index[20:40], "gender"] = "UNSEEN_LEVEL"  # unseen category
    test.loc[test.index[20:40], "static_card_type"] = "UNSEEN_LEVEL"
    engine = DualModelEngine.__new__(DualModelEngine)
    cast = cast_v5_numeric(test, META.numeric_columns)
    online = np.array([
        float(booster.predict(engine._row_to_matrix(cast.iloc[i], META.all_feature_columns, vocab))[0]) for i in range(len(cast))
    ])
    offline = booster.predict(offline_frame(test))
    assert np.max(np.abs(online - offline)) <= 1e-6


def test_sample_parity_early_stopping_triggered_is_always_false(matrices, tmp_path: Path) -> None:
    """R15: Protocol B has no early stopping, even when its fixed tree budget is below n_estimators."""
    matrix_dir, lock = matrices
    ds = load_verified_v5_matrices(matrix_dir, lock)
    cfg = _load_params(FAST_PARAMS, BASE_CONFIG_PATH)  # n_estimators = 6
    tracker = CreditRiskTracker(MLflowConfig(
        repo_root=tmp_path, sqlite_db_path=tmp_path / "r15.db", artifact_root=tmp_path / "r15_art", default_experiment_name="r15"))
    res = _train_one("sample_parity", ds, cfg, tmp_path / "out", tracker, fixed_n_estimators=3)

    assert res.best_iteration == 3 < cfg["n_estimators"]
    assert res.early_stopping_triggered is False
    metrics = json.loads((tmp_path / "out" / "metrics_sample_parity.json").read_text(encoding="utf-8"))
    config = json.loads((tmp_path / "out" / "training_config_sample_parity.json").read_text(encoding="utf-8"))
    assert metrics["early_stopping_triggered"] is False and config["early_stopping_triggered"] is False


def test_3way_benchmark_detects_temporal_score_drift(tmp_path: Path) -> None:
    """R14: all models score ~0.05 in month 1 and ~0.95 in month 4 => cross-model PSI is 0 but time drift is CRITICAL."""
    rng = np.random.default_rng(21)
    per_month = 120
    months = ["2020-01", "2020-02", "2020-03", "2020-04"]
    ids = np.arange(9000, 9000 + per_month * 4)
    dates = [f"{m}-15" for m in months for _ in range(per_month)]
    y = (rng.random(len(ids)) < 0.2).astype(int)
    level = np.repeat([0.05, 0.05, 0.5, 0.95], per_month)
    score = np.clip(level + rng.normal(0, 0.01, len(ids)), 0.001, 0.999)  # identical for every model

    champion_path = tmp_path / "champion.parquet"
    _preds("lightgbm", ids, y, dates, score).to_parquet(champion_path, index=False)
    v4, v5 = tmp_path / "v4", tmp_path / "v5"
    v4.mkdir(), v5.mkdir()
    for d, names in ((v4, ("clean_3way",)), (v5, ("clean_3way", "sample_parity"))):
        for proto in names:
            _preds("m", ids, y, dates, score).to_parquet(d / f"predictions_validation_{proto}.parquet", index=False)
        x = pd.DataFrame(rng.normal(size=(len(ids), 3)), columns=list("abc"))
        lgb.train({"verbosity": -1, "num_leaves": 4, "min_data_in_leaf": 5}, lgb.Dataset(x, y), 3).save_model(str(d / "model.txt"))
    y_val = tmp_path / "y_validation_v2.parquet"
    pd.DataFrame({"case_id": ids, "target": y.astype("int32"), "date_decision": dates}).to_parquet(y_val, index=False)

    report = evaluate_3way_benchmark(champion_path, v4, v5, y_val, tmp_path / "reports")

    for cross in report["score_psi"].values():  # the blind spot of cross-model PSI
        assert cross["psi"] == 0.0 and cross["status"] == "STABLE"
    tp = report["temporal_psi"]
    assert tp["baseline_month"] == "2020-01"
    for model in ("v5_clean", "v4_clean", "champion_a"):
        by_month = {row["month"]: row for row in tp["models"][model]}
        assert by_month["2020-02"]["status"] != "CRITICAL"  # same level as the baseline month (noise only)
        assert by_month["2020-04"]["status"] == "CRITICAL" and by_month["2020-04"]["psi"] > 0.25
    md = (tmp_path / "reports" / "challenger_v5_3way_audit.md").read_text(encoding="utf-8")
    assert "Temporal Score PSI" in md and "CRITICAL" in md


def test_api_config_points_to_v5_serving_artifacts() -> None:
    from credit_risk.api.config import APIConfig

    cfg = APIConfig()
    assert cfg.gold_release_w4_dir.name == "GREL_20261118_foundation_w4_rev1"
    assert cfg.challenger_model_path == REPO_ROOT / "models" / "challenger_v5" / "model.txt"
    assert cfg.challenger_vocab_path.name == "categorical_vocabulary_v2.json"
    assert cfg.challenger_vocab_path.parent.name == "challenger_v5"
    assert cfg.challenger_predictions_path.parent.name == cfg.challenger_predictions_parity_path.parent.name == "challenger_v5"
    assert cfg.benchmark_report_json_path.name == "challenger_v5_3way_audit.json"
    lock = json.loads((REPO_ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))
    assert lock["gold"]["active_serving_release_id"] == lock["gold_rev1"]["release_id"] == cfg.gold_release_w4_dir.name
    assert lock["gold"]["manifest_sha256"] == lock["gold_rev1"]["manifest_sha256"]


def test_real_engine_scores_validation_cases_like_offline() -> None:
    from credit_risk.api.config import APIConfig

    cfg = APIConfig()
    if not (cfg.gold_release_w4_dir / "gold_release_manifest.json").exists() or not cfg.challenger_model_path.exists():
        pytest.skip("real Gold rev1 release / V5 model not available")
    engine = DualModelEngine(cfg)
    assert len(engine.challenger_predictors) == 134
    x, _, case_ids, _ = dataset.load_gold_split("validation", release_dir=cfg.gold_release_w4_dir)
    offline = pd.read_parquet(cfg.challenger_predictions_path).set_index("case_id")["y_score"]
    cast = cast_v5_numeric(x.head(40), get_feature_metadata(wave=4).numeric_columns)
    for i in range(len(cast)):
        online = engine.predict_challenger_raw(cast.iloc[[i]])  # raw path is what the offline file stores
        assert abs(online - float(offline.loc[case_ids.iloc[i]])) <= 1e-6


def test_delong_paired_auc_behavior() -> None:
    rng = np.random.default_rng(8)
    n = 6000
    y = (rng.random(n) < 0.2).astype(int)
    base = 0.3 * y + rng.normal(0, 0.25, n)
    near = base + rng.normal(0, 0.01, n)  # nearly identical ranking
    better = 0.9 * y + rng.normal(0, 0.25, n)  # clearly stronger
    same = delong_paired_test(y, base, near)
    assert same["p_value"] > 0.05
    diff = delong_paired_test(y, better, base)
    assert diff["p_value"] < 0.01 and diff["ci_95_low"] > 0 and diff["auc_diff"] > 0
    assert delong_paired_test(y, base, better)["auc_diff"] == pytest.approx(-diff["auc_diff"], abs=1e-6)
    assert diff["auc_a"] == pytest.approx(roc_auc_score(y, better), abs=1e-6)  # matches sklearn AUC


def test_benchmark_outputs_delong_calibration_and_stability(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    days = pd.date_range("2020-01-01", "2020-04-20")  # ~16 weeks, last weeks fall in the immature period
    per_day = 400
    dates = np.repeat(days.strftime("%Y-%m-%d").to_numpy(), per_day)
    n = len(dates)
    ids = np.arange(70000, 70000 + n)
    y = (rng.random(n) < 0.15).astype(int)

    def sc(strength: float) -> np.ndarray:
        return np.clip(0.08 + strength * y + rng.normal(0, 0.08, n), 0.001, 0.999)

    s_champ, s_v4, s_v5, s_par = sc(0.10), sc(0.12), sc(0.14), sc(0.15)
    champion_path = tmp_path / "champion.parquet"
    _preds("lightgbm", ids, y, dates, s_champ).to_parquet(champion_path, index=False)
    v4, v5 = tmp_path / "v4", tmp_path / "v5"
    v4.mkdir(), v5.mkdir()
    _preds("v4", ids, y, dates, s_v4).to_parquet(v4 / "predictions_validation_clean_3way.parquet", index=False)
    _preds("v5", ids, y, dates, s_v5).to_parquet(v5 / "predictions_validation_clean_3way.parquet", index=False)
    _preds("v5p", ids, y, dates, s_par).to_parquet(v5 / "predictions_validation_sample_parity.parquet", index=False)
    x = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    for d in (v4, v5):
        lgb.train({"verbosity": -1, "num_leaves": 4, "min_data_in_leaf": 5}, lgb.Dataset(x, y), 3).save_model(str(d / "model.txt"))
    y_val = tmp_path / "y_validation_v2.parquet"
    pd.DataFrame({"case_id": ids, "target": y.astype("int32"), "date_decision": dates}).to_parquet(y_val, index=False)

    out = tmp_path / "reports"
    report = evaluate_3way_benchmark(champion_path, v4, v5, y_val, out)

    assert set(report["delong_tests"]) == {"v5_clean_vs_champion_a", "v5_clean_vs_v4_clean", "v5_parity_vs_v5_clean"}
    for d in report["delong_tests"].values():
        assert {"auc_diff", "se", "ci_95_low", "ci_95_high", "z_score", "p_value"} <= set(d)
    cal = report["monthly_calibration"]
    assert [c["month"] for c in cal] == ["2020-01", "2020-02", "2020-03", "2020-04"]
    first = cal[0]
    assert set(first["models"]) == {"champion_a", "v4_clean", "v5_clean", "v5_parity"}
    assert first["actual_default_rate"] == pytest.approx(y[np.array([d.startswith("2020-01") for d in dates])].mean(), abs=1e-6)
    gap = first["models"]["v5_clean"]
    assert gap["relative_gap_pct"] == pytest.approx((gap["mean_pred_pd"] - first["actual_default_rate"]) / first["actual_default_rate"] * 100, abs=0.01)
    ws = report["weekly_gini_stability"]
    assert ws["all_weeks"]["n_weeks"] > ws["mature_weeks_only"]["n_weeks"] > 5  # April (immature) is excluded
    boot = ws["bootstrap_v5_clean_minus_v4_clean_mature"]
    assert boot["iterations"] == 1000 and boot["seed"] == 42 and boot["ci_95_low"] <= boot["ci_95_high"]
    # all prior keys preserved
    for key in ("metrics", "deltas", "score_psi", "temporal_psi", "monthly_auc", "top_features_v5", "sha256"):
        assert key in report
    md = (out / "challenger_v5_3way_audit.md").read_text(encoding="utf-8")
    assert "DeLong" in md and "Hiệu chỉnh theo tháng" in md and "Weekly Gini Stability" in md and "mature_weeks_only" in md
    saved = json.loads((out / "challenger_v5_3way_audit.json").read_text(encoding="utf-8"))
    assert {"delong_tests", "monthly_calibration", "weekly_gini_stability"} <= set(saved)


def test_v5_candidate_manifest_matches_disk_sha256() -> None:
    """R17: the audited candidate manifest must never drift silently from the files it vouches for."""
    manifest = json.loads((REPO_ROOT / "docs/audits/challenger_v5_training_20261118/candidate_manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    assert len(files) == manifest["n_files"] == 10
    digest = hashlib.sha256()
    for rel in sorted(files):
        path = REPO_ROOT / rel
        assert path.is_file(), f"missing: {rel}"
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == files[rel]["sha256"], f"stale sha256: {rel}"
        assert len(raw) == files[rel]["bytes"], f"stale size: {rel}"
        digest.update(f"{rel}:{files[rel]['sha256']}\n".encode("utf-8"))
    assert digest.hexdigest() == manifest["candidate_digest"]
