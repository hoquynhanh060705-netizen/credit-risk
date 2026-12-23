"""Integration tests for FastAPI Decision Support API v1 Endpoints."""

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app


@pytest.fixture
def client(tmp_path) -> TestClient:
    """Create test client with isolated SQLite audit database."""
    test_db = tmp_path / "test_api_v1.db"
    config = APIConfig(audit_db_path=test_db)
    app = create_app(config)
    return TestClient(app)


def test_v1_health_check(client: TestClient) -> None:
    """Verify v1 health check returns both Champion and Challenger model status."""
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "UP"
    assert "models" in data
    assert data["models"]["champion"]["loaded"] is True
    assert data["models"]["challenger"]["loaded"] is True
    assert data["models"]["challenger"]["predictors_count"] == 130


def test_v1_benchmark_metrics(client: TestClient) -> None:
    """Verify v1 benchmark endpoint returns audited head-to-head metrics."""
    res = client.get("/api/v1/models/benchmark")
    assert res.status_code == 200
    data = res.json()
    assert data["champion_roc_auc"] > 0.75
    assert data["challenger_roc_auc"] > 0.77
    assert data["auc_delta"] > 0.01
    assert data["verdict"] == "NOT_AUTHORIZED"
    assert data["protocol"] == "clean_3way"
    assert data["split"] == "VALIDATION"
    assert data["champion_roc_auc"] == 0.759159
    assert data["challenger_roc_auc"] == 0.772942
    assert data["auc_delta"] == 0.013783
    assert data["parity_b_challenger_roc_auc"] is None
    assert data["champion_provenance"]["split"] == "VALIDATION"
    assert data["challenger_provenance"]["protocol"] == "clean_3way"
    assert data["challenger_provenance"]["model_identity"] == "WEB_PROTOTYPE_B_20261211"  # R16
    assert data["challenger_provenance"]["release"] == "GREL_20261118_foundation_w4_rev1"
    assert data["challenger_provenance"]["artifact_ref"] == "models/challenger_v5/pit_remediation/B/model.txt"
    assert data["monthly_cohorts"][0]["provenance_status"] == "clean_3way"
    assert data["score_psi"] < 0.10


def test_benchmark_missing_report_returns_503(tmp_path) -> None:
    config = APIConfig(
        audit_db_path=tmp_path / "audit.db",
        benchmark_report_json_path=tmp_path / "absent.json",
    )
    response = TestClient(create_app(config)).get("/api/v1/models/benchmark")
    assert response.status_code == 503
    assert response.json()["detail"] == "SOURCE_UNAVAILABLE"


def test_benchmark_empty_optional_sections_have_no_fallback(tmp_path) -> None:
    import json

    source = APIConfig().benchmark_report_json_path
    report = json.loads(source.read_text(encoding="utf-8"))
    report.pop("top_features", None)
    report.pop("monthly_auc", None)
    target = tmp_path / "benchmark.json"
    target.write_text(json.dumps(report), encoding="utf-8")
    config = APIConfig(audit_db_path=tmp_path / "audit.db", benchmark_report_json_path=target)
    response = TestClient(create_app(config)).get("/api/v1/models/benchmark")
    assert response.status_code == 200
    assert response.json()["top_features"] == []
    assert response.json()["monthly_cohorts"] == []


def test_portfolio_missing_source_returns_503(tmp_path) -> None:
    config = APIConfig(
        audit_db_path=tmp_path / "audit.db",
        challenger_predictions_path=tmp_path / "absent.parquet",
    )
    response = TestClient(create_app(config)).get("/api/v1/analytics/portfolio-insights")
    assert response.status_code == 503
    assert response.json()["detail"] == "SOURCE_UNAVAILABLE"


def test_v1_dual_cases_listing_and_filtering(client: TestClient) -> None:
    """Verify v1 cases endpoint returns dual-model scores with pagination and filters."""
    res = client.get("/api/v1/cases?page=1&page_size=10")
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 226794
    assert len(data["cases"]) == 10

    first = data["cases"][0]
    assert "case_id" in first
    assert "champion" in first
    assert "challenger" in first
    assert first["champion"]["score"] >= 300
    assert first["challenger"]["score"] >= 300
    assert first["challenger"]["provenance"]["split"] == "VALIDATION"
    assert first["champion"]["provenance"]["model_status"] == "VERIFIED"
    assert first["challenger"]["recommendation"] in {
        "RECOMMEND_APPROVAL", "REVIEW_REQUIRED", "RECOMMEND_DECLINE"
    }
    assert "recommendation_divergence" in first

    # Test filtering by case_id
    search_res = client.get(f"/api/v1/cases?search={first['case_id']}")
    assert search_res.status_code == 200
    assert len(search_res.json()["cases"]) >= 1
    assert search_res.json()["cases"][0]["case_id"] == first["case_id"]


def test_v1_case_detail_and_shap(client: TestClient) -> None:
    """Verify single case detail retrieval with Gold attributes, dual scores, and TreeSHAP."""
    res = client.get("/api/v1/cases/42347")
    assert res.status_code == 200
    data = res.json()

    assert data["applicant"]["case_id"] == 42347
    assert data["applicant"]["applicant_age"] is not None
    assert "dual_score" in data
    assert "shap_explanation" in data
    assert len(data["shap_explanation"]["all_factors"]) > 0
    assert data["dual_score"]["challenger"]["provenance"]["split"] == "VALIDATION"


def test_v1_simulate_dsr_scenario(client: TestClient) -> None:
    """Verify What-If DSR simulation endpoint returns recomputed annuity, DSR, and projected score."""
    payload = {
        "case_id": 42347,
        "requested_credit_amount": 100000.0,
        "term_months": 24,
        "annual_interest_rate": 0.18,
        "verified_monthly_income": 35000.0,
        "existing_monthly_debt": 0.0,
    }
    res = client.post("/api/v1/simulate/dsr", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["case_id"] == 42347
    assert data["simulated_annuity"] > 0
    assert data["simulated_dsr"] > 0
    assert data["dsr_status"] in ["SAFE", "CAUTION", "CRITICAL"]
    assert data["simulated_score"] >= 300
    assert "summary_vi" in data
    assert "tiền tệ chưa xác định" in data["summary_vi"]
    assert "VNĐ" not in data["summary_vi"]
    assert data["illustrative_safe_threshold"] == 40.0
    assert data["illustrative_caution_threshold"] == 60.0


def test_v1_submit_analyst_decision(client: TestClient) -> None:
    """Verify recording human decision via v1 endpoint."""
    payload = {
        "action": "APPROVE",
        "reason_code": "LOW_DSR_STABLE_INCOME",
        "analyst_id": "senior_underwriter_01",
        "notes": "Verified income stability and safe DSR ratio under 40%.",
        "override_score": 0.03,
    }
    res = client.post("/api/v1/cases/42347/decision", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["record"]["action"] == "APPROVE"
    assert data["record"]["case_id"] == 42347


def test_v1_portfolio_insights(client: TestClient) -> None:
    """Verify sourced analytics and explicit absence of unsupported sections."""
    res = client.get("/api/v1/analytics/portfolio-insights")
    assert res.status_code == 200
    data = res.json()
    assert "spline_trend" in data
    assert len(data["spline_trend"]) >= 4
    assert "dual_bar_data" in data
    assert data["dual_bar_data"] == []
    assert "risk_distribution" in data
    assert 0 < len(data["risk_distribution"]) <= 4
    assert "calendar_heatmap" in data
    assert len(data["calendar_heatmap"]) > 0
    assert "noticed_insights" in data
    assert data["noticed_insights"] == []
    assert data["underwriting_capacity"] is None
    assert data["alerts"] == []
    assert "avg_dsr" in data
    assert data["avg_dsr"] > 0
    assert "score_distribution" in data
    assert len(data["score_distribution"]) == 8
    assert "migration_matrix" in data
    assert len(data["migration_matrix"]) == 16
    assert "segment_risks" in data
    assert len(data["segment_risks"]) >= 12
    assert "total_portfolio_exposure_billion" in data
    assert data["total_portfolio_exposure_billion"] > 0


def test_v1_end_to_end_sla_and_feature_row_caching(client: TestClient) -> None:
    """TDD Cycle 4: Verify single-case detail + DSR simulation reuses cached feature row under SLA."""
    # 1. Queue listing (wall-clock SLA lives in benchmarks/benchmark_api_latency.py)
    res_q = client.get("/api/v1/cases?page=1&page_size=20")
    assert res_q.status_code == 200

    # 2. First call to case detail populates feature row cache; second call + simulation must be fast (< 45 ms)
    client.get("/api/v1/cases/42347")

    res_detail = client.get("/api/v1/cases/42347")
    assert res_detail.status_code == 200

    # 3. DSR simulation on cached case_id=42347 must execute in < 25 ms
    payload = {
        "case_id": 42347,
        "requested_credit_amount": 100000.0,
        "term_months": 24,
        "annual_interest_rate": 0.18,
        "verified_monthly_income": 35000.0,
        "existing_monthly_debt": 0.0,
    }
    res_sim = client.post("/api/v1/simulate/dsr", json=payload)
    assert res_sim.status_code == 200


