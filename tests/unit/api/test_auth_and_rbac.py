"""AC-UI2-01 (SPEC-UI-POLISH-AUTH-GRAPH-V1.1): HttpOnly-cookie login, /auth/me, /auth/logout, 3-role RBAC, session identity
overrides body ids (no quota bypass), auth_required=True blocks anonymous writes, and the 20 / 30 default limits."""

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.repository import AuditRepository

PASSWORD = "demo@2026"


def _client(tmp_path, **cfg) -> tuple[TestClient, AuditRepository]:
    db = tmp_path / "auth.db"
    return TestClient(create_app(APIConfig(audit_db_path=db, **cfg))), AuditRepository(db)


def _case_ids(client: TestClient, n: int) -> list[int]:
    ids = [c["case_id"] for c in client.get("/api/v1/cases", params={"page_size": n}).json()["cases"]]
    if len(ids) < n:
        pytest.skip("not enough VALIDATION cases in the dual store")
    return ids


def _login(client: TestClient, username: str, password: str = PASSWORD):
    return client.post("/api/v1/auth/login", json={"username": username, "password": password})


def _propose(client: TestClient, case_id: int, analyst_id: str = "maker_99", legacy: bool = False, headers: dict | None = None):
    url = f"/api/cases/{case_id}/decision" if legacy else f"/api/v1/cases/{case_id}/decision"
    body = {"action": "APPROVE", "reason_code": "LOW_DTI", "analyst_id": analyst_id, "notes": "maker proposal"}
    return client.post(url, json=body, headers=headers or {})


def _sign(client: TestClient, decision_id: int, checker_id: str = "checker_b", headers: dict | None = None):
    return client.post(f"/api/v1/decisions/{decision_id}/approval", json={"checker_id": checker_id, "verdict": "CONFIRM"}, headers=headers or {})


def test_default_limits_are_20_for_makers_and_30_for_checkers() -> None:
    cfg = APIConfig()
    assert (cfg.maker_daily_case_limit, cfg.checker_daily_case_limit, cfg.auth_required) == (20, 30, False)
    assert cfg.maker_roster == ("maker_01", "maker_02", "analyst_01")
    assert set(cfg.maker_roster) | set(cfg.checker_secrets) | {"risk_manager"} == set(cfg.demo_accounts)


def test_login_sets_httponly_cookie_and_never_returns_secrets(tmp_path) -> None:
    client, _ = _client(tmp_path)
    assert _login(client, "maker_01", "wrong").status_code == 401
    assert _login(client, "nobody", PASSWORD).json()["detail"] == "INVALID_CREDENTIALS"
    res = _login(client, "checker_a")
    assert res.status_code == 200
    assert res.json() == {"user": {"username": "checker_a", "display_name": "Kiểm soát viên A", "role": "checker", "daily_limit": 30}}
    cookie = res.headers["set-cookie"]
    assert cookie.startswith("cr_session=") and "HttpOnly" in cookie and "samesite=lax" in cookie.lower() and "Path=/" in cookie
    token = client.cookies.get("cr_session")
    assert token and token not in res.text and PASSWORD not in res.text
    assert client.get("/api/v1/auth/me").json()["role"] == "checker"
    # Bearer works for API clients and overrides the cookie
    rm = TestClient(client.app)
    _login(rm, "risk_manager")
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {rm.cookies.get('cr_session')}"}).json() == {
        "username": "risk_manager", "display_name": "Quản trị Rủi ro Mô hình", "role": "risk_manager", "daily_limit": None}


def test_logout_revokes_the_session_immediately(tmp_path) -> None:
    client, _ = _client(tmp_path)
    _login(client, "maker_01")
    token = client.cookies.get("cr_session")
    assert client.post("/api/v1/auth/logout").status_code == 204
    assert client.get("/api/v1/auth/me").status_code == 401
    res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})  # replaying the old token
    assert (res.status_code, res.json()["detail"]) == (401, "INVALID_SESSION")
    anon = TestClient(client.app)
    assert anon.get("/api/v1/auth/me").json()["detail"] == "AUTH_REQUIRED"


def test_role_matrix_is_enforced_on_both_write_paths(tmp_path) -> None:
    client, repo = _client(tmp_path)
    a, b = _case_ids(client, 2)
    fresh = repo.save_decision(case_id=b, action="APPROVE", reason_code="X1", analyst_id="maker_x", notes="seed proposal").decision_id
    for user in ("risk_manager", "checker_a"):
        _login(client, user)
        for legacy in (False, True):
            res = _propose(client, a, legacy=legacy)
            assert (res.status_code, res.json()["detail"]) == (403, "ROLE_FORBIDDEN"), (user, legacy)
    for user in ("risk_manager", "maker_01"):
        _login(client, user)
        res = _sign(client, fresh)
        assert (res.status_code, res.json()["detail"]) == (403, "ROLE_FORBIDDEN"), user
    assert repo.get_decisions_for_case(a) == []
    assert repo.get_decision(fresh).approval is None


def test_session_identity_overrides_body_ids(tmp_path) -> None:
    client, repo = _client(tmp_path, maker_daily_case_limit=1)
    a, b = _case_ids(client, 2)
    _login(client, "maker_01")
    res = _propose(client, a, analyst_id="maker_02")  # body claims another maker
    assert res.status_code == 200 and res.json()["record"]["analyst_id"] == "maker_01"
    res = _propose(client, b, analyst_id="someone_else")  # renaming cannot dodge the quota of 1
    assert (res.status_code, res.json()["detail"]) == (429, "DAILY_QUOTA_EXCEEDED")
    w = client.get("/api/v1/staff/workload", params={"role": "maker", "staff_id": "maker_01"}).json()
    assert (w["today_count"], w["daily_limit"]) == (1, 1)

    did = res_id = repo.get_decisions_for_case(a)[0].decision_id
    checker = TestClient(client.app)
    _login(checker, "checker_b")
    res = _sign(checker, did, checker_id="maker_01")  # no X-Checker-Token needed; body id is ignored
    assert res.status_code == 200 and res.json()["record"]["checker_id"] == "checker_b"
    assert repo.get_decision(res_id).approval.checker_id == "checker_b"


def test_four_eyes_still_holds_for_session_checkers(tmp_path) -> None:
    client, repo = _client(tmp_path)
    (a,) = _case_ids(client, 1)
    own = repo.save_decision(case_id=a, action="APPROVE", reason_code="X1", analyst_id="checker_a", notes="self proposal").decision_id
    _login(client, "checker_a")
    res = _sign(client, own)
    assert (res.status_code, res.json()["detail"]) == (403, "MAKER_CHECKER_VIOLATION")


def test_auth_required_blocks_anonymous_writes_and_bad_tokens(tmp_path) -> None:
    client, repo = _client(tmp_path, auth_required=True)
    a, b = _case_ids(client, 2)
    fresh = repo.save_decision(case_id=b, action="APPROVE", reason_code="X1", analyst_id="maker_x", notes="seed proposal").decision_id
    for legacy in (False, True):
        res = _propose(client, a, analyst_id="maker_01", legacy=legacy)
        assert (res.status_code, res.json()["detail"]) == (401, "AUTH_REQUIRED")
    res = client.post(f"/api/v1/decisions/{fresh}/approval", json={"checker_id": "checker_a", "verdict": "CONFIRM"},
                      headers={"X-Checker-Token": APIConfig().checker_secrets["checker_a"]})
    assert (res.status_code, res.json()["detail"]) == (401, "AUTH_REQUIRED")  # a valid legacy token is not a session
    res = _propose(client, a, headers={"Authorization": "Bearer forged"})
    assert (res.status_code, res.json()["detail"]) == (401, "INVALID_SESSION")
    assert repo.get_decisions_for_case(a) == []
    _login(client, "maker_02")
    assert _propose(client, a).json()["record"]["analyst_id"] == "maker_02"
    # reads stay open
    assert client.get("/api/v1/staff/workload", params={"role": "maker", "staff_id": "maker_02"}).json()["today_count"] == 1
