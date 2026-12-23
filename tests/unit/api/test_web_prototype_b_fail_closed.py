"""R05 step 4 (docs/plans/plan_web_prototype_b_integration.md): fail-closed serving for the web prototype model."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from credit_risk.api import decision_package as dp
from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.repository import CaseDataRepository, SourceUnavailableError
from credit_risk.api.schemas import DSRSimulationRequest
from credit_risk.api.service import DecisionSupportService, DualModelEngine, reason_code_of

CASE_ID = 42347
DROPPED = "has_d01_applprev_records"  # a predictor the What-If formulas never rewrite
REQUEST = DSRSimulationRequest(case_id=CASE_ID, requested_credit_amount=100000.0, term_months=24,
                               annual_interest_rate=0.18, verified_monthly_income=35000.0, existing_monthly_debt=0.0)


@pytest.fixture(scope="module")
def config(tmp_path_factory) -> APIConfig:
    return APIConfig(audit_db_path=tmp_path_factory.mktemp("web_b") / "audit.db")


@pytest.fixture(scope="module")
def service(config: APIConfig) -> DecisionSupportService:
    return DecisionSupportService(config)


@pytest.fixture(scope="module")
def client(config: APIConfig) -> TestClient:
    return TestClient(create_app(config))


def _row(service: DecisionSupportService):
    return service.case_repo.get_gold_feature_row(CASE_ID)


# ------------------------------------------------------------------------------------------ IR-1 missing predictor
def test_missing_predictor_fails_closed_on_every_scoring_path(service) -> None:
    dropped = _row(service).drop(columns=[DROPPED])
    with pytest.raises(SourceUnavailableError):
        service.dual_engine.predict_challenger_raw(dropped)
    with pytest.raises(SourceUnavailableError):
        service.dual_engine.predict_dual(dropped, champion_pd=0.04)
    with pytest.raises(SourceUnavailableError):
        service.dsr_simulator.simulate(REQUEST, dropped, 0.04)


def test_dual_detail_route_is_503_without_a_score_when_a_predictor_is_absent(client, monkeypatch) -> None:
    original = CaseDataRepository.get_gold_feature_row
    monkeypatch.setattr(CaseDataRepository, "get_gold_feature_row",
                        lambda self, case_id: original(self, case_id).drop(columns=[DROPPED]))
    res = client.get(f"/api/v1/cases/dual/{CASE_ID}")
    assert res.status_code == 503
    assert res.json() == {"detail": "SOURCE_UNAVAILABLE"}


def test_nan_in_a_present_column_is_scored_and_keeps_its_reason_code(service) -> None:
    row = _row(service).copy()
    row["bureau_total_debt"] = np.nan  # a NULL Gold value means "source absent", not a broken row
    assert 0.0 < service.dual_engine.predict_challenger(row) < 1.0
    assert reason_code_of("bureau_total_debt", is_missing=True) == "NO_BUREAU_RECORD"


def test_legacy_case_route_still_serves_shap(client) -> None:
    case_id = client.get("/api/cases?page=1&page_size=1").json()["cases"][0]["case_id"]
    assert client.get(f"/api/cases/{case_id}").status_code == 200  # H-8: the legacy replay row lacks Gold predictors


# ------------------------------------------------------------------------- startup guards keep the lazy-503 contract
def test_feature_list_not_matching_booster_leaves_challenger_unavailable(config, service, tmp_path) -> None:
    features = json.loads(config.challenger_feature_list_path.read_text(encoding="utf-8"))
    features[0], features[1] = features[1], features[0]
    path = tmp_path / "feature_list.json"
    path.write_text(json.dumps(features), encoding="utf-8")
    engine = DualModelEngine(replace(config, challenger_feature_list_path=path))
    assert engine.challenger_booster is None and not engine.challenger_predictors
    assert "feature list" in engine.challenger_load_error
    with pytest.raises(SourceUnavailableError):
        engine.predict_challenger_raw(_row(service))


def test_vocabulary_not_matching_booster_starts_the_app_and_returns_503(config, tmp_path) -> None:
    vocab = json.loads(config.challenger_vocab_path.read_text(encoding="utf-8"))
    vocab["education_level"] = vocab["education_level"][::-1]
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(vocab), encoding="utf-8")
    bad = TestClient(create_app(replace(config, challenger_vocab_path=path)))
    assert bad.get("/api/v1/health").json()["models"]["challenger"]["loaded"] is False
    assert bad.get(f"/api/v1/cases/dual/{CASE_ID}").status_code == 503


def test_null_vocabulary_starts_the_app_and_returns_503(config, tmp_path) -> None:
    path = tmp_path / "vocab.json"
    path.write_text("null", encoding="utf-8")
    bad = TestClient(create_app(replace(config, challenger_vocab_path=path)))
    assert bad.get("/api/v1/health").json()["models"]["challenger"]["loaded"] is False
    assert bad.get(f"/api/v1/cases/dual/{CASE_ID}").status_code == 503


@pytest.mark.parametrize("content", ["null", '["gender"]', '{"gender": 3}', "{not json"],
                         ids=["null", "list", "scalar-categories", "invalid-json"])
def test_malformed_vocabulary_leaves_challenger_unavailable_with_a_reason(config, tmp_path, content) -> None:
    path = tmp_path / "vocab.json"
    path.write_text(content, encoding="utf-8")
    engine = DualModelEngine(replace(config, challenger_vocab_path=path))
    assert engine.challenger_booster is None and not engine.challenger_predictors and engine.challenger_vocab == {}
    assert "vocabulary" in engine.challenger_load_error


# ------------------------------------------------------------------------------------------- identity and bundle
def test_health_identity_is_computed_from_the_served_model(client, config) -> None:
    challenger = client.get("/api/v1/health").json()["models"]["challenger"]
    assert challenger["version"] == dp.SERVING_VERSION == "web_prototype_b_lightgbm_gold_w4_rev1"
    assert dp.MODEL_ID == "WEB_PROTO_B_PLATT"
    assert challenger["digest"] == hashlib.sha256(config.challenger_model_path.read_bytes()).hexdigest()
    assert challenger["predictors_count"] == 130


def test_missing_model_file_does_not_crash_startup(config, tmp_path) -> None:
    app = create_app(replace(config, challenger_model_path=tmp_path / "absent.txt"))
    challenger = TestClient(app).get("/api/v1/health").json()["models"]["challenger"]
    assert challenger["loaded"] is False and challenger["digest"] is None


PLATT = {"method": "platt", "A": 0.9, "B": 0.1}


@pytest.mark.parametrize("payload", [PLATT, {"calibrators": {"platt": PLATT}}], ids=["flat", "nested"])
def test_bundle_reads_flat_and_nested_calibrator_files(service, tmp_path, monkeypatch, payload) -> None:
    path = tmp_path / "calibrator.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(service.config, "challenger_calibrator_params_path", path)
    monkeypatch.setattr(service, "_bundle_identity", None)
    assert service._bundle()["calibrator"] == PLATT


@pytest.mark.parametrize("payload", [
    [1, 2],
    {"calibrators": []},
    {"calibrators": {"platt": 3}},
    {"method": "isotonic", "A": 1.0, "B": 0.0},
    {"method": "platt", "A": "x", "B": 0.0},
], ids=["list", "calibrators-list", "platt-scalar", "not-platt", "non-numeric"])
def test_bundle_rejects_a_malformed_calibrator_with_503_not_500(service, tmp_path, monkeypatch, payload) -> None:
    path = tmp_path / "calibrator.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(service.config, "challenger_calibrator_params_path", path)
    monkeypatch.setattr(service, "_bundle_identity", None)
    with pytest.raises(HTTPException) as err:
        service._bundle()
    assert err.value.status_code == 503


# ------------------------------------------------------------------------------------------------- benchmark H-3(a)
def test_benchmark_serves_the_prototype_report_with_protocol_and_no_parity(client) -> None:
    res = client.get("/api/v1/models/benchmark")
    assert res.status_code == 200
    data = res.json()
    assert data["protocol"] == "clean_3way"
    assert data["parity_b_challenger_roc_auc"] is None and data["parity_b_protocol"] is None
    assert data["monthly_cohorts"] and {c["provenance_status"] for c in data["monthly_cohorts"]} == {"clean_3way"}
    assert data["challenger_roc_auc"] == pytest.approx(0.772942, abs=1e-6)
    assert data["challenger_predictors"] == 130
