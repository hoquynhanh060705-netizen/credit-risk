"""SPEC-UI-CLEANUP-POLISH-V1 API: /cases/queue-summary (session identity, counts match the dual queue), real CSI artifact
(no self-comparison, no invented fallback), live predictor counts, raw avg_credit_amount, per-date heatmap."""

import json

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.repository import AuditRepository

PASSWORD = "demo@2026"


def _client(tmp_path, **cfg) -> tuple[TestClient, AuditRepository]:
    db = tmp_path / "polish.db"
    return TestClient(create_app(APIConfig(audit_db_path=db, **cfg))), AuditRepository(db)


def _as(client: TestClient, username: str) -> TestClient:
    c = TestClient(client.app)
    assert c.post("/api/v1/auth/login", json={"username": username, "password": PASSWORD}).status_code == 200
    return c


def test_queue_summary_needs_a_session_and_is_not_parsed_as_a_case_id(tmp_path) -> None:
    client, _ = _client(tmp_path)
    res = client.get("/api/v1/cases/queue-summary")
    assert res.status_code == 401 and res.json()["detail"] == "AUTH_REQUIRED"
    # identity never comes from the query string
    assert _as(client, "maker_01").get("/api/v1/cases/queue-summary", params={"staff_id": "maker_02"}).json()["username"] == "maker_01"


def test_queue_summary_counts_follow_the_dual_queue(tmp_path) -> None:
    client, repo = _client(tmp_path)
    ids = [c["case_id"] for c in client.get("/api/v1/cases", params={"page_size": 3}).json()["cases"]]
    if len(ids) < 3:
        pytest.skip("not enough VALIDATION cases in the dual store")
    maker, other, checker = _as(client, "maker_01"), _as(client, "maker_02"), _as(client, "checker_a")
    before = maker.get("/api/v1/cases/queue-summary").json()
    assert before["pending_total"] == client.get("/api/v1/cases", params={"status": "PENDING", "page_size": 1}).json()["total"]

    for cid in ids[:2]:
        body = {"action": "APPROVE", "reason_code": "LOW_DTI", "analyst_id": "maker_01", "notes": "maker proposal"}
        assert maker.post(f"/api/v1/cases/{cid}/decision", json=body).status_code == 200
    other.post(f"/api/v1/cases/{ids[2]}/decision", json={"action": "REJECT", "reason_code": "HIGH_DTI", "analyst_id": "maker_02", "notes": "maker proposal"})
    returned = repo.get_decisions_for_case(ids[0])[0].decision_id
    assert checker.post(f"/api/v1/decisions/{returned}/approval", json={"checker_id": "checker_a", "verdict": "REJECT", "notes": "thiếu chứng từ thu nhập"}).status_code == 200
    # a decision on a case outside the dual queue must not move the KPIs
    repo.save_decision(case_id=-1, action="APPROVE", reason_code="X1", analyst_id="maker_01", notes="outside queue")

    me = maker.get("/api/v1/cases/queue-summary").json()
    assert me["pending_total"] == before["pending_total"] - 3
    assert me["pending_total"] == client.get("/api/v1/cases", params={"status": "PENDING", "page_size": 1}).json()["total"]
    assert (me["pending_approval"], me["pending_approval_by_me"], me["returned_to_me"], me["rejected_total"]) == (2, 1, 1, 1)
    assert me["pending_approval"] == client.get("/api/v1/cases", params={"status": "PENDING_APPROVAL", "page_size": 1}).json()["total"]
    them = other.get("/api/v1/cases/queue-summary").json()
    assert (them["returned_to_me"], them["pending_approval_by_me"]) == (0, 1)


def test_monitoring_reads_the_real_train_fit_vs_validation_artifact(tmp_path) -> None:
    client, _ = _client(tmp_path)
    for url in ("/api/v1/monitoring/stability", "/api/monitoring/stability"):
        res = client.get(url)
        assert res.status_code == 200
        data = res.json()
        assert (data["reference_split"], data["evaluation_split"], data["test_rows"]) == ("TRAIN_FIT", "VALIDATION", 0)
        assert [t["period"] for t in data["temporal_trend"]] == ["2020-01", "2020-02", "2020-03", "2020-04"]
        assert data["total_features"] == 130 and data["max_csi"] > 0  # self-comparison always gave 0
        assert data["stable_count"] + data["warning_count"] + data["critical_count"] == data["total_features"]


@pytest.mark.parametrize("content", [None, "{not json", json.dumps({"test_rows": 3, "reference_split": "TRAIN_FIT"})])
def test_monitoring_fails_closed_without_a_valid_artifact(tmp_path, content) -> None:
    path = tmp_path / "stability.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    client, _ = _client(tmp_path, stability_report_path=path)
    for url in ("/api/v1/monitoring/stability", "/api/monitoring/stability"):
        res = client.get(url)
        assert res.status_code == 503 and res.json()["detail"] == "SOURCE_UNAVAILABLE"


def test_benchmark_reports_live_predictor_counts(tmp_path) -> None:
    client, _ = _client(tmp_path)
    data = client.get("/api/v1/models/benchmark").json()
    health = client.get("/api/v1/health").json()["models"]
    assert data["challenger_predictors"] == health["challenger"]["predictors_count"] == 130
    assert data["champion_predictors"] == health["champion"]["predictors_count"] > 0


def test_portfolio_segments_keep_raw_amounts_and_heatmap_has_one_cell_per_date(tmp_path) -> None:
    client, _ = _client(tmp_path)
    data = client.get("/api/v1/analytics/portfolio-insights").json()
    for seg in data["segment_risks"]:
        assert seg["avg_credit_amount"] is not None
        assert abs(seg["avg_credit_amount"] / 1_000_000 - seg["avg_credit_amount_million"]) <= 0.05 + 1e-9
    days = data["calendar_heatmap"]
    dates = [d["date_str"] for d in days]
    assert len(dates) == len(set(dates)) and dates == sorted(dates)
    assert max(d["intensity_level"] for d in days) == 4  # the busiest real date reaches the top level
    assert all(int(d["date_str"][-2:]) == d["day"] for d in days)
