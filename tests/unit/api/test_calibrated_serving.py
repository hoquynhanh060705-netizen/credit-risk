"""SPEC-API-CALIBRATION-SERVING-V1: Platt-calibrated Challenger V5 serving with raw/calibrated PD side by side."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.service import DecisionSupportService, DualModelEngine
from credit_risk.models.calibration import ProbabilityCalibrator

CASE_ID = 42347


@pytest.fixture(scope="module")
def config(tmp_path_factory) -> APIConfig:
    return APIConfig(audit_db_path=tmp_path_factory.mktemp("cal_serving") / "audit.db")


@pytest.fixture(scope="module")
def platt_params(config: APIConfig) -> dict:
    return ProbabilityCalibrator.load_json(config.challenger_calibrator_params_path).params  # flat or nested file


@pytest.fixture(scope="module")
def client(config: APIConfig) -> TestClient:
    return TestClient(create_app(config))


def test_engine_loads_platt_calibrator_from_json(config: APIConfig) -> None:
    assert config.challenger_calibrator_params_path.name == "calibrator_params.json"
    engine = DualModelEngine(config)
    assert isinstance(engine.challenger_calibrator, ProbabilityCalibrator)
    assert engine.challenger_calibrator.method == "platt"


def test_predict_dual_exposes_raw_and_calibrated_pd_matching_platt(config: APIConfig, platt_params: dict) -> None:
    service = DecisionSupportService(config)
    engine = service.dual_engine
    row = service.case_repo.get_gold_feature_row(CASE_ID)
    scores = service.case_repo.get_dual_case_scores(CASE_ID)
    score = engine.predict_dual(row, champion_pd=scores[0])

    ch = score.challenger
    assert ch.raw_pd is not None and ch.calibrated_pd is not None
    assert ch.pd == ch.calibrated_pd  # serving PD is the calibrated one
    assert score.champion.raw_pd == score.champion.pd and score.champion.calibrated_pd is None

    raw = engine.predict_challenger_raw(row)
    z = np.log(np.clip(raw, 1e-7, 1 - 1e-7) / (1 - np.clip(raw, 1e-7, 1 - 1e-7)))
    expected = 1.0 / (1.0 + np.exp(-(platt_params["A"] * z + platt_params["B"])))
    assert abs(engine.predict_challenger(row) - expected) <= 1e-4
    assert abs(ch.calibrated_pd - expected) <= 1e-4
    assert abs(ch.raw_pd - raw) <= 1e-4
    # offline queue value for the same case agrees with the online calibrated PD
    assert abs(scores[1] - engine.predict_challenger(row)) <= 1e-6


def test_missing_calibrator_falls_back_to_raw_without_crashing(tmp_path) -> None:
    cfg = APIConfig(audit_db_path=tmp_path / "audit.db", challenger_calibrator_params_path=tmp_path / "absent.json")
    engine = DualModelEngine(cfg)
    assert engine.challenger_calibrator is None
    service = DecisionSupportService(cfg)
    row = service.case_repo.get_gold_feature_row(CASE_ID)
    ch = engine.predict_dual(row, champion_pd=0.04).challenger
    assert ch.calibrated_pd == ch.raw_pd == ch.pd
    health = TestClient(create_app(cfg)).get("/api/v1/health").json()["models"]["challenger"]
    assert health["calibrated"] is False and health["calibrator_method"] is None


def test_health_reports_calibration_state(client: TestClient) -> None:
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    ch = res.json()["models"]["challenger"]
    assert ch["calibrated"] is True and ch["calibrator_method"] == "platt"


def test_case_queue_shows_pd_raw_pd_and_calibrated_pd(client: TestClient, config: APIConfig, platt_params: dict) -> None:
    for url in ("/api/v1/cases/dual?page=1&page_size=25", "/api/v1/cases?page=1&page_size=25"):
        assert client.get(url).status_code == 200
    res = client.get("/api/v1/cases/dual?page=1&page_size=25")
    assert res.status_code == 200
    assert res.json() == client.get("/api/v1/cases?page=1&page_size=25").json()  # same queue on both URLs
    cases = res.json()["cases"]
    assert cases
    for case in cases:
        ch = case["challenger"]
        assert {"pd", "raw_pd", "calibrated_pd"} <= set(ch)
        assert ch["calibrated_pd"] == ch["pd"] and ch["raw_pd"] is not None
        z = np.log(max(ch["raw_pd"], 1e-7) / (1 - ch["raw_pd"]))
        assert abs(ch["pd"] - 1 / (1 + np.exp(-(platt_params["A"] * z + platt_params["B"])))) <= 2e-4  # 4-dp rounding
        assert case["champion"]["raw_pd"] == case["champion"]["pd"] and case["champion"]["calibrated_pd"] is None

    assert client.get(f"/api/v1/cases/dual/{CASE_ID}").status_code == 200
    detail = client.get(f"/api/v1/cases/{CASE_ID}")
    assert detail.status_code == 200
    d_ch = detail.json()["dual_score"]["challenger"]
    assert d_ch["raw_pd"] is not None and d_ch["calibrated_pd"] == d_ch["pd"]


def test_legacy_payload_without_new_fields_still_validates() -> None:
    from credit_risk.api.schemas import ModelScoreDetail

    legacy = {"pd": 0.04, "score": 600, "risk_tier": "MEDIUM", "recommendation": "REVIEW_REQUIRED"}
    detail = ModelScoreDetail(**legacy)
    assert detail.raw_pd is None and detail.calibrated_pd is None


def test_model_score_detail_extreme_boundaries_never_zero_or_one():
    from credit_risk.api.repository import _build_model_score_detail

    detail_zero = _build_model_score_detail(1e-6, raw_pd=0.0, calibrated_pd=1e-6)
    assert detail_zero.pd >= 1e-6 and detail_zero.pd != 0.0
    assert detail_zero.calibrated_pd >= 1e-6 and detail_zero.calibrated_pd != 0.0
    assert detail_zero.raw_pd >= 1e-6 and detail_zero.raw_pd != 0.0

    detail_one = _build_model_score_detail(1.0 - 1e-6, raw_pd=1.0, calibrated_pd=1.0 - 1e-6)
    assert detail_one.pd <= 1.0 - 1e-6 and detail_one.pd != 1.0
    assert detail_one.calibrated_pd <= 1.0 - 1e-6 and detail_one.calibrated_pd != 1.0
    assert detail_one.raw_pd <= 1.0 - 1e-6 and detail_one.raw_pd != 1.0

    for value in (0.0, 1.0, 1e-6, 0.999999, 4e-7, 0.9999996):
        d = _build_model_score_detail(value, raw_pd=value, calibrated_pd=value)
        assert all(0.0 < x < 1.0 for x in (d.pd, d.raw_pd, d.calibrated_pd))
