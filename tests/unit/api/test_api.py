"""Unit tests for FastAPI Decision Support API."""

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app


@pytest.fixture
def client(tmp_path) -> TestClient:
    """Create test client with isolated SQLite audit database."""
    test_db = tmp_path / "test_audit.db"
    config = APIConfig(audit_db_path=test_db)
    app = create_app(config)
    return TestClient(app)


def test_health_check(client: TestClient) -> None:
    """Verify system health endpoint returns UP status."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "UP"
    assert data["service"] == "credit-risk-decision-support"
    assert "champion_a" in data["model_version"]


def test_model_info(client: TestClient) -> None:
    """Verify model metadata endpoint returns champion performance."""
    response = client.get("/api/model/info")
    assert response.status_code == 200
    data = response.json()
    assert data["predictors_count"] == 108
    assert data["performance"]["validation_roc_auc"] > 0.75
    assert data["status"] == "HISTORICAL_VALIDATION_REPLAY"
    assert data["provenance"]["split"] == "VALIDATION"


def test_list_cases_pagination_and_filter(client: TestClient) -> None:
    """Verify case applications queue returns paginated results."""
    response = client.get("/api/cases?page=1&page_size=10")
    assert response.status_code == 200
    data = response.json()
    assert "total" in data
    assert data["page"] == 1
    assert data["page_size"] == 10
    assert len(data["cases"]) <= 10

    if data["total"] > 0:
        first_case = data["cases"][0]
        assert "case_id" in first_case
        assert "risk_score" in first_case
        assert "risk_tier" in first_case
        assert first_case["risk_tier"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        assert first_case["decision_status"] == "PENDING"


def test_get_case_detail_and_shap_explanation(client: TestClient) -> None:
    """Verify single case retrieval returns profile and exact SHAP explanation."""
    # Fetch first available case
    list_res = client.get("/api/cases?page=1&page_size=1")
    assert list_res.status_code == 200
    cases = list_res.json()["cases"]
    if not cases:
        pytest.skip("No cases available in parquet store.")

    target_case_id = cases[0]["case_id"]
    response = client.get(f"/api/cases/{target_case_id}")
    assert response.status_code == 200
    data = response.json()

    assert data["applicant"]["case_id"] == target_case_id
    assert "risk_score" in data["applicant"]
    assert "base_value" in data
    assert isinstance(data["shap_factors"], list)

    if data["shap_factors"]:
        top_factor = data["shap_factors"][0]
        assert "feature_name" in top_factor
        assert "display_name" in top_factor
        assert "shap_value" in top_factor
        assert top_factor["direction"] in ["RISK_INCREASING", "RISK_DECREASING"]
        assert top_factor["importance_rank"] == 1


def test_get_case_not_found(client: TestClient) -> None:
    """Verify non-existent case returns HTTP 404."""
    response = client.get("/api/cases/999999999")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_submit_analyst_decision_and_audit_history(client: TestClient) -> None:
    """Verify human-in-the-loop analyst review decision is persisted to audit database."""
    list_res = client.get("/api/cases?page=1&page_size=1")
    cases = list_res.json()["cases"]
    if not cases:
        pytest.skip("No cases available in parquet store.")

    target_case_id = cases[0]["case_id"]

    decision_payload = {
        "action": "APPROVE",
        "reason_code": "LOW_DTI_EXCELLENT_HISTORY",
        "analyst_id": "senior_analyst_01",
        "notes": "Verified stable primary income and zero active overdue debt. Approved loan.",
        "override_score": 0.025,
    }

    # Submit decision
    post_res = client.post(f"/api/cases/{target_case_id}/decision", json=decision_payload)
    assert post_res.status_code == 200
    post_data = post_res.json()
    assert post_data["success"] is True
    assert post_data["record"]["case_id"] == target_case_id
    assert post_data["record"]["action"] == "APPROVE"

    # Verify decision shows up in case detail audit history
    detail_res = client.get(f"/api/cases/{target_case_id}")
    assert detail_res.status_code == 200
    detail_data = detail_res.json()

    assert len(detail_data["decision_history"]) >= 1
    latest = detail_data["latest_decision"]
    assert latest is not None
    assert latest["action"] == "APPROVE"
    assert latest["analyst_id"] == "senior_analyst_01"


def test_monitoring_stability_endpoint(client: TestClient) -> None:
    """Verify domain stability endpoint returns PSI and CSI metrics."""
    response = client.get("/api/monitoring/stability")
    assert response.status_code == 200
    data = response.json()
    assert "mean_csi" in data
    assert "status" in data
    assert data["status"] in ["STABLE", "MODERATE_SHIFT", "SIGNIFICANT_DRIFT"]
    assert "total_features" in data
