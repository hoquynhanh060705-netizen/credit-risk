"""Wave 1C (SPEC-WEB-UI-WAVE1-PA-A-V2 §3): role-aware queue sort, list_contains membership, exact-count drill-down, 1B leftover."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.repository import AuditRepository, _case_in_list
from credit_risk.api.service import DecisionSupportService, reason_code_of

PASSWORD = "demo@2026"
TIERS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    db = tmp_path_factory.mktemp("wave1c") / "audit.db"
    client = TestClient(create_app(APIConfig(audit_db_path=db)))
    repo = AuditRepository(db)
    pool = client.get("/api/v1/cases", params={"page_size": 40}).json()["cases"]
    by_pd = sorted(pool, key=lambda c: c["challenger"]["pd"])
    # mine_returned has the LOWEST pd: rank must beat pd. other_returned has the highest.
    seeded = {"mine_returned": by_pd[0]["case_id"], "other_returned": by_pd[-1]["case_id"],
              "pending_approval": by_pd[10]["case_id"], "approved": by_pd[20]["case_id"]}
    for key, maker in (("mine_returned", "maker_01"), ("other_returned", "maker_02"), ("pending_approval", "maker_02"), ("approved", "maker_02")):
        dec = repo.save_decision(case_id=seeded[key], action="APPROVE", reason_code="X1", analyst_id=maker, notes="wave 1c seed")
        if key in ("mine_returned", "other_returned"):
            repo.save_approval(dec.decision_id, "checker_a", "REJECT", "trả lại")
        elif key == "approved":
            repo.save_approval(dec.decision_id, "checker_a", "CONFIRM", None)
    return client, seeded


def _ids(res) -> list[int]:
    assert res.status_code == 200, res.text
    return [c["case_id"] for c in res.json()["cases"]]


def _as(client: TestClient, username: str) -> TestClient:
    c = TestClient(client.app)
    assert c.post("/api/v1/auth/login", json={"username": username, "password": PASSWORD}).status_code == 200
    return c


# ---------------------------------------------------------------------------------------------------------------- whitelist & simple orders
def test_unknown_sort_or_champion_tier_is_422_and_default_is_unchanged(env) -> None:
    client, _ = env
    assert client.get("/api/v1/cases", params={"sort_by": "pd; DROP TABLE x"}).status_code == 422
    assert client.get("/api/v1/cases", params={"champion_tier": "BOGUS"}).status_code == 422
    default = _ids(client.get("/api/v1/cases", params={"page_size": 30}))
    assert default == sorted(default) == _ids(client.get("/api/v1/cases", params={"page_size": 30, "sort_by": "case_id_asc"}))


def test_pd_and_amount_orders(env) -> None:
    client, _ = env
    for sort_by, key, reverse in (("pd_desc", lambda c: c["challenger"]["pd"], True), ("pd_asc", lambda c: c["challenger"]["pd"], False)):
        cases = client.get("/api/v1/cases", params={"page_size": 50, "sort_by": sort_by, "status": "ALL"}).json()["cases"]
        vals = [key(c) for c in cases]
        assert vals == sorted(vals, reverse=reverse), sort_by
    top = client.get("/api/v1/cases", params={"page_size": 50, "sort_by": "amount_desc"}).json()["cases"]
    amounts = [c["credit_amount"] for c in top]
    assert None not in amounts and amounts == sorted(amounts, reverse=True)  # NULLS LAST
    last_page = client.get("/api/v1/cases", params={"page_size": 50, "sort_by": "amount_desc"}).json()["total_pages"]
    tail = [c["credit_amount"] for c in client.get("/api/v1/cases", params={"page_size": 50, "page": last_page, "sort_by": "amount_desc"}).json()["cases"]]
    first_null = next((i for i, v in enumerate(tail) if v is None), len(tail))
    assert all(v is None for v in tail[first_null:])  # once NULL starts, only NULLs follow


# ---------------------------------------------------------------------------------------------------------------- role priorities
def test_maker_priority_puts_own_returned_then_other_returned_then_pending_by_pd(env) -> None:
    client, s = env
    maker = _as(client, "maker_01")
    head = maker.get("/api/v1/cases", params={"page_size": 5, "sort_by": "maker_priority", "status": "ALL"}).json()["cases"]
    assert [c["case_id"] for c in head[:2]] == [s["mine_returned"], s["other_returned"]]
    pending = [c for c in head[2:]]
    assert all(c["decision_status"] == "PENDING" for c in pending)
    assert [c["challenger"]["pd"] for c in pending] == sorted((c["challenger"]["pd"] for c in pending), reverse=True)
    top_pending = _ids(client.get("/api/v1/cases", params={"page_size": 1, "sort_by": "pd_desc", "status": "PENDING"}))
    assert pending[0]["case_id"] == top_pending[0]
    # rank 3 (PENDING_APPROVAL / APPROVE) comes after the returned cases, ordered by pd DESC
    decided = _ids(maker.get("/api/v1/cases", params=[("sort_by", "maker_priority"), ("status", "REJECTED_BY_CHECKER"),
                                                       ("status", "PENDING_APPROVAL"), ("status", "APPROVE")]))
    assert decided[:2] == [s["mine_returned"], s["other_returned"]]
    assert set(decided[2:]) == {s["pending_approval"], s["approved"]}
    # rank 0 is exactly `returned_to_me` of the desk KPIs
    assert maker.get("/api/v1/cases/queue-summary").json()["returned_to_me"] == 1
    # without a session nobody owns a returned case: both share rank 1 by pd DESC
    anon = _ids(client.get("/api/v1/cases", params={"page_size": 2, "sort_by": "maker_priority", "status": "ALL"}))
    assert anon == [s["other_returned"], s["mine_returned"]]


def test_checker_priority_puts_pending_approval_first(env) -> None:
    client, s = env
    checker = _as(client, "checker_a")
    head = checker.get("/api/v1/cases", params={"page_size": 3, "sort_by": "checker_priority", "status": "ALL"}).json()["cases"]
    assert head[0]["case_id"] == s["pending_approval"] and head[0]["decision_status"] == "PENDING_APPROVAL"
    assert all(c["decision_status"] != "PENDING_APPROVAL" for c in head[1:])
    assert [c["challenger"]["pd"] for c in head[1:]] == sorted((c["challenger"]["pd"] for c in head[1:]), reverse=True)


def test_invalid_cookie_does_not_break_the_open_listing(env) -> None:
    client, _ = env
    c = TestClient(client.app, cookies={"cr_session": "expired-token"})
    assert c.get("/api/v1/cases", params={"sort_by": "maker_priority", "page_size": 1}).status_code == 200


# ---------------------------------------------------------------------------------------------------------------- exact-count drill-down
def test_every_migration_cell_and_donut_tier_drills_down_to_the_exact_count(env) -> None:
    client, _ = env
    insights = client.get("/api/v1/analytics/portfolio-insights").json()
    cells = insights["migration_matrix"]
    assert len(cells) == 16 and sum(c["count"] for c in cells) == client.get("/api/v1/cases", params={"page_size": 1}).json()["total"]
    for cell in cells:
        res = client.get("/api/v1/cases", params={"champion_tier": cell["champion_tier"], "risk_tier": cell["challenger_tier"],
                                                  "status": "ALL", "page_size": 1})
        assert res.json()["total"] == cell["count"], cell
    for tier in insights["risk_distribution"]:
        res = client.get("/api/v1/cases", params={"risk_tier": tier["tier"], "status": "ALL", "page_size": 1})
        assert res.json()["total"] == tier["count"], tier
    assert client.get("/api/v1/cases", params={"champion_tier": "ALL", "page_size": 1}).json()["total"] == sum(c["count"] for c in cells)


# ---------------------------------------------------------------------------------------------------------------- list_contains & threads
def test_membership_is_one_list_parameter_and_empty_is_false() -> None:
    assert _case_in_list([]) == ("FALSE", [])
    sql, params = _case_in_list({3: None, 1: None})
    assert sql.count("?") == 1 and params == [[3, 1]]


def test_concurrent_sorted_and_filtered_listings_match_sequential(tmp_path) -> None:
    repo = DecisionSupportService(APIConfig(audit_db_path=tmp_path / "audit.db")).case_repo
    calls = [dict(sort_by=sb, champion_tier=ct, risk_tier=rt, status=st, page=pg, page_size=10, current_username="maker_01")
             for sb in ("pd_desc", "amount_desc", "maker_priority", "checker_priority") for ct, rt in (("HIGH", "LOW"), (None, None))
             for st, pg in (("ALL", 1), ("PENDING", 2))]

    def run(kw):
        total, cases = repo.list_dual_cases(**kw)
        return total, [c.case_id for c in cases]

    sequential = [run(kw) for kw in calls]
    assert all(total > 0 for total, _ in sequential)
    with ThreadPoolExecutor(max_workers=16) as pool:
        for _ in range(3):
            assert list(pool.map(run, calls)) == sequential


# ---------------------------------------------------------------------------------------------------------------- 1B leftover
def test_ratio_nan_follows_the_ratio_source() -> None:
    assert reason_code_of("ratio_avg_balance_to_annuity", True) == "NO_DEPOSIT_OR_CARD_DATA"
    assert reason_code_of("ratio_balance_to_current_debt", True) == "NO_DEPOSIT_OR_CARD_DATA"
    assert reason_code_of("ratio_overdue_to_credit_limit", True) == "NO_ACTIVE_BUREAU_CONTRACT"
    assert reason_code_of("ratio_query_intensity_30d", True) == "NO_BUREAU_RECORD"
    assert reason_code_of("ratio_current_debt_to_total_debt", True) == "NO_BUREAU_RECORD"
    assert reason_code_of("ratio_annuity_to_monthly_income", True) == "MISSING_APPLICANT_INFO"  # declared income missing
