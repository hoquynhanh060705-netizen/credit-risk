"""Wave 3 Slice 3B end to end (needs the local Gold VALIDATION store; run via fast_verify / local pytest, not CI):
422 POLICY_GUARDRAIL_BLOCKED, 403 SENIOR_CHECKER_REQUIRED, senior_checker_02 CONFIRM, simulated bureau outage,
and the default (not enforced) mode keeping the pre-Wave-3 contract."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.service import DecisionSupportService

PASSWORD = "demo@2026"
CLEAN = "COALESCE(cba_active_overdue_max, 0) = 0 AND dsr <= 0.6"


@pytest.fixture(scope="module")
def cases(tmp_path_factory) -> dict[str, int]:
    """One real VALIDATION case per rule branch (tbl_dual_validation holds the same fields the detail endpoint shows)."""
    service = DecisionSupportService(APIConfig(audit_db_path=tmp_path_factory.mktemp("w3b") / "audit.db"))
    if not service.case_repo._has_dual_data:
        pytest.skip("dual VALIDATION store not available")
    cur = service.case_repo._cursor()

    def first(where: str) -> int:
        row = cur.execute(f"SELECT MIN(case_id) FROM tbl_dual_validation WHERE {where}").fetchone()
        if row[0] is None:
            pytest.skip(f"no VALIDATION case for {where}")
        return int(row[0])

    return {
        "overdue": first("cba_active_overdue_max > 0 AND dsr <= 0.6 AND credit_amount <= 100000 AND challenger_pd < 0.15"),
        "high_dsr": first("dsr > 0.6 AND COALESCE(cba_active_overdue_max, 0) = 0 AND credit_amount <= 100000 AND challenger_pd < 0.15"),
        "big": first(f"{CLEAN} AND credit_amount > 100000 AND challenger_pd >= 0.03 AND challenger_pd < 0.15"),
        "big_2": first(f"{CLEAN} AND credit_amount > 150000 AND challenger_pd >= 0.03 AND challenger_pd < 0.15"),
        "decline": first(f"{CLEAN} AND credit_amount <= 100000 AND challenger_pd >= 0.15"),
        "clean": first(f"{CLEAN} AND credit_amount <= 100000 AND challenger_pd >= 0.03 AND challenger_pd < 0.15"),
    }


def _app(tmp_path, **cfg):
    return create_app(APIConfig(audit_db_path=tmp_path / "audit.db", enforce_policy_guardrails=True, **cfg))


def _as(app, user: str) -> TestClient:
    c = TestClient(app)
    assert c.post("/api/v1/auth/login", json={"username": user, "password": PASSWORD}).status_code == 200
    return c


def _propose(c: TestClient, case_id: int, action: str = "APPROVE", score: float | None = None):
    body = {"action": action, "reason_code": "LOW_DTI", "analyst_id": "maker_01", "notes": "wave 3 proposal", "override_score": score}
    return c.post(f"/api/v1/cases/{case_id}/decision", json=body)


def _sign(c: TestClient, decision_id: int, checker: str, verdict: str = "CONFIRM"):
    return c.post(f"/api/v1/decisions/{decision_id}/approval", json={"checker_id": checker, "verdict": verdict})


def _policy(c: TestClient, case_id: int) -> dict:
    return c.get(f"/api/v1/cases/{case_id}").json()["policy_guardrails"]


# ---------------------------------------------------------------------------------------------------------------------
def test_default_mode_is_advisory_and_keeps_the_old_contract(tmp_path, cases) -> None:
    app = create_app(APIConfig(audit_db_path=tmp_path / "audit.db"))
    maker = _as(app, "maker_01")
    p = _policy(maker, cases["overdue"])
    assert (p["enforced"], p["blocks_straight_approve"], [t["code"] for t in p["triggers"]]) == (False, True, ["ACTIVE_OVERDUE_BLOCK"])
    res = _propose(maker, cases["overdue"])
    assert res.status_code == 200
    assert _sign(_as(app, "checker_a"), res.json()["decision_id"], "checker_a").status_code == 200


def test_case_42347_has_no_trigger_and_bureau_sources_are_present(tmp_path) -> None:
    p = _policy(TestClient(_app(tmp_path)), 42347)
    assert p["triggers"] == [] and p["bureau_outage_detected"] is False and p["senior_checker_ids"] == ["senior_checker_02"]


@pytest.mark.parametrize("key, code", [("overdue", "ACTIVE_OVERDUE_BLOCK"), ("high_dsr", "EXCESSIVE_DSR_BLOCK")])
def test_hard_guardrail_blocks_a_straight_approve_only(tmp_path, cases, key, code) -> None:
    app = _app(tmp_path)
    maker = _as(app, "maker_01")
    res = _propose(maker, cases[key])
    assert (res.status_code, res.json()["detail"]) == (422, f"POLICY_GUARDRAIL_BLOCKED:{code}")
    esc = _propose(maker, cases[key], action="ESCALATE")
    assert esc.status_code == 200
    # the exception route needs the senior checker; a level-1 checker may still return it
    p = _policy(maker, cases[key])
    assert (p["latest_proposal_requires_senior"], p["latest_proposal_senior_reasons"]) == (True, [code])
    assert (_sign(_as(app, "checker_a"), esc.json()["decision_id"], "checker_a").json()["detail"]) == "SENIOR_CHECKER_REQUIRED"
    assert _sign(_as(app, "senior_checker_02"), esc.json()["decision_id"], "senior_checker_02").status_code == 200


def test_amount_above_the_level_1_limit_needs_the_senior_checker(tmp_path, cases) -> None:
    app = _app(tmp_path)
    maker, checker_a, senior = _as(app, "maker_01"), _as(app, "checker_a"), _as(app, "senior_checker_02")
    did = _propose(maker, cases["big"]).json()["decision_id"]
    assert _policy(maker, cases["big"])["latest_proposal_senior_reasons"] == ["HIGH_CREDIT_AMOUNT_SENIOR"]
    res = _sign(checker_a, did, "checker_a")
    assert (res.status_code, res.json()["detail"]) == (403, "SENIOR_CHECKER_REQUIRED")
    res = _sign(senior, did, "senior_checker_02")
    assert res.status_code == 200 and res.json()["record"]["checker_id"] == "senior_checker_02"


def test_level_1_checker_may_return_a_senior_case_and_a_maker_reject_stays_level_1(tmp_path, cases) -> None:
    app = _app(tmp_path)
    maker, checker_b = _as(app, "maker_01"), _as(app, "checker_b")
    did = _propose(maker, cases["big"]).json()["decision_id"]
    assert _sign(checker_b, did, "checker_b", verdict="REJECT").status_code == 200
    rej = _propose(maker, cases["big_2"], action="REJECT").json()["decision_id"]
    assert _sign(checker_b, rej, "checker_b").status_code == 200


def test_low_side_override_needs_the_senior_checker(tmp_path, cases) -> None:
    app = _app(tmp_path)
    maker = _as(app, "maker_01")
    did = _propose(maker, cases["decline"]).json()["decision_id"]  # APPROVE on RECOMMEND_DECLINE, no hard block
    assert _policy(maker, cases["decline"])["latest_proposal_senior_reasons"] == ["LOW_SIDE_OVERRIDE"]
    assert _sign(_as(app, "checker_b"), did, "checker_b").json()["detail"] == "SENIOR_CHECKER_REQUIRED"
    assert _sign(_as(app, "senior_checker_02"), did, "senior_checker_02").status_code == 200


def test_clean_case_flows_through_level_1_when_enforced(tmp_path, cases) -> None:
    app = _app(tmp_path)
    did = _propose(_as(app, "maker_01"), cases["clean"]).json()["decision_id"]
    assert _sign(_as(app, "checker_a"), did, "checker_a").status_code == 200


def test_simulated_bureau_outage_blocks_straight_approve(tmp_path, cases) -> None:
    app = _app(tmp_path, simulate_bureau_outage=True)
    maker = _as(app, "maker_01")
    p = _policy(maker, cases["clean"])
    assert p["bureau_outage_detected"] is True and [t["code"] for t in p["triggers"]] == ["BUREAU_DATA_UNAVAILABLE"]
    res = _propose(maker, cases["clean"])
    assert (res.status_code, res.json()["detail"]) == (422, "POLICY_GUARDRAIL_BLOCKED:BUREAU_DATA_UNAVAILABLE")
