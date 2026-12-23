"""P1.2: 4-eyes Maker-Checker control on the analyst audit trail."""

import sqlite3
import unicodedata

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.repository import AuditRepository

CASE_ID = 42347


@pytest.fixture
def env(tmp_path) -> tuple[TestClient, AuditRepository]:
    db = tmp_path / "maker_checker.db"
    client = TestClient(create_app(APIConfig(audit_db_path=db)))
    return client, AuditRepository(db)


def _propose(repo: AuditRepository, action: str = "APPROVE", maker: str = "Analyst01") -> int:
    return repo.save_decision(
        case_id=CASE_ID, action=action, reason_code="LOW_DTI", analyst_id=maker, notes="Maker proposal"
    ).decision_id


_TOKENS = APIConfig().checker_secrets


def _approve(
    client: TestClient, decision_id: int, checker: str, verdict: str = "CONFIRM", token: str | None = ...
):
    """Sign as `checker`; by default send that checker's own roster token (pass token=None for no header)."""
    if token is ...:
        token = _TOKENS.get(unicodedata.normalize("NFKC", checker).casefold().strip())
    headers = {"X-Checker-Token": token} if token is not None else {}
    return client.post(
        f"/api/v1/decisions/{decision_id}/approval",
        json={"checker_id": checker, "verdict": verdict},
        headers=headers,
    )


def _queue_status(client: TestClient) -> str:
    res = client.get("/api/v1/cases", params={"search": str(CASE_ID)})
    assert res.status_code == 200
    return res.json()["cases"][0]["decision_status"]


def test_distinct_checker_is_accepted(env) -> None:
    client, repo = env
    res = _approve(client, _propose(repo), "senior_checker_02")
    assert res.status_code == 200
    body = res.json()
    assert body["record"]["checker_id"] == "senior_checker_02"
    assert body["decision_status"] == "APPROVE"


@pytest.mark.parametrize("checker", ["checker_a", "Checker_A ", "  CHECKER_A", "ｃｈｅｃｋｅｒ＿ａ"])
def test_same_person_as_maker_is_forbidden(env, checker: str) -> None:
    client, repo = env
    res = _approve(client, _propose(repo, maker="checker_a"), checker)
    assert res.status_code == 403
    assert res.json()["detail"] == "MAKER_CHECKER_VIOLATION"


def test_second_verdict_is_conflict_and_single_row_kept(env, tmp_path) -> None:
    client, repo = env
    decision_id = _propose(repo)
    assert _approve(client, decision_id, "checker_a").status_code == 200
    res = _approve(client, decision_id, "checker_b", verdict="REJECT")
    assert res.status_code == 409
    assert res.json()["detail"] == "ALREADY_APPROVED"
    with sqlite3.connect(repo.db_path) as conn:
        rows = conn.execute(
            "SELECT checker_id, verdict FROM decision_approvals WHERE decision_id = ?", (decision_id,)
        ).fetchall()
    assert rows == [("checker_a", "CONFIRM")]


def test_unknown_decision_is_not_found(env) -> None:
    client, _ = env
    assert _approve(client, 999_999, "checker_a").status_code == 404


def test_queue_status_state_machine(env) -> None:
    client, repo = env
    assert _queue_status(client) == "PENDING"

    first = _propose(repo, action="APPROVE")
    assert _queue_status(client) == "PENDING_APPROVAL"  # unsigned proposal must not leak "APPROVE"
    assert _approve(client, first, "checker_a").status_code == 200
    assert _queue_status(client) == "APPROVE"

    second = _propose(repo, action="REJECT")
    assert _queue_status(client) == "PENDING_APPROVAL"
    assert _approve(client, second, "checker_a", verdict="REJECT").status_code == 200
    assert _queue_status(client) == "REJECTED_BY_CHECKER"

    detail = client.get(f"/api/v1/cases/{CASE_ID}").json()
    assert detail["decision_status"] == "REJECTED_BY_CHECKER"
    assert detail["latest_decision"]["approval"]["verdict"] == "REJECT"


def test_approvals_table_is_append_only(env) -> None:
    client, repo = env
    assert _approve(client, _propose(repo), "checker_a").status_code == 200
    with sqlite3.connect(repo.db_path) as conn:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE decision_approvals SET verdict = 'REJECT'")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM decision_approvals")


def test_legacy_db_gets_append_only_triggers_on_first_write(tmp_path) -> None:
    db = tmp_path / "legacy.db"
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE analyst_decisions (
            decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER NOT NULL, action TEXT NOT NULL,
            reason_code TEXT NOT NULL, analyst_id TEXT NOT NULL,
            notes TEXT NOT NULL, override_score REAL, created_at TEXT NOT NULL
        )""")
    repo = AuditRepository(db)
    assert repo.get_decisions_for_case(CASE_ID) == []  # read path works without approvals table
    _propose(repo)
    with sqlite3.connect(db) as conn:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE analyst_decisions SET action = 'REJECT'")


@pytest.mark.parametrize(
    "checker, token",
    [
        ("checker_a", None),  # roster id, no header
        ("checker_a", "wrong"),  # wrong token
        ("checker_a", _TOKENS["checker_b"]),  # another checker's token
        ("nobody", "token_chk_a_secret"),  # not in roster
    ],
)
def test_invalid_checker_credentials_are_unauthorized(env, checker: str, token: str | None) -> None:
    client, repo = env
    decision_id = _propose(repo)
    res = _approve(client, decision_id, checker, token=token)
    assert res.status_code == 401
    assert res.json()["detail"] == "INVALID_CHECKER_CREDENTIALS"
    with sqlite3.connect(repo.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM decision_approvals").fetchone()[0] == 0


def test_maker_cannot_impersonate_checker_via_body(env) -> None:
    """The BLOCKER: maker claims a roster checker's name in JSON but lacks that checker's token."""
    client, repo = env
    decision_id = _propose(repo, maker="Analyst01")
    assert _approve(client, decision_id, "checker_a", token=None).status_code == 401
    assert _approve(client, decision_id, "checker_a", token="Analyst01").status_code == 401


def test_unknown_decision_with_bad_token_is_unauthorized_not_404(env) -> None:
    client, _ = env
    assert _approve(client, 999_999, "checker_a", token="bad").status_code == 401


def _submit(client: TestClient, action: str = "APPROVE"):
    return client.post(
        f"/api/v1/cases/{CASE_ID}/decision",
        json={"action": action, "reason_code": "LOW_DTI", "analyst_id": "Analyst01", "notes": "Maker proposal"},
    )


def test_second_proposal_while_first_pending_is_conflict(env) -> None:
    client, repo = env
    first = _submit(client)
    assert first.status_code == 200
    res = _submit(client, action="REJECT")
    assert res.status_code == 409
    assert res.json()["detail"] == "PROPOSAL_PENDING"
    assert len(repo.get_decisions_for_case(CASE_ID)) == 1  # the rejected resubmission left no row

    # Once the checker signs (even REJECT), the maker may propose again.
    assert _approve(client, first.json()["decision_id"], "checker_a", verdict="REJECT").status_code == 200
    assert _submit(client).status_code == 200


def test_approving_superseded_proposal_is_stale_conflict(env) -> None:
    client, repo = env
    old = _propose(repo)
    _propose(repo, action="REJECT")  # newer proposal supersedes `old` (repo bypasses the pending guard)
    res = _approve(client, old, "checker_a")
    assert res.status_code == 409
    assert res.json()["detail"] == "STALE_PROPOSAL"
    with sqlite3.connect(repo.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM decision_approvals").fetchone()[0] == 0


def test_concurrent_proposals_only_one_wins(env) -> None:
    """Check-and-insert is atomic: N racing proposals leave exactly one row, the rest get PROPOSAL_PENDING."""
    import threading

    from credit_risk.api.repository import ProposalPendingError

    _, repo = env
    repo.save_decision(case_id=1, action="APPROVE", reason_code="X1", analyst_id="seed", notes="seed row")  # init schema
    n = 8
    barrier = threading.Barrier(n)
    outcomes: list[str] = []

    def worker() -> None:
        barrier.wait()
        try:
            repo.save_decision(
                case_id=CASE_ID, action="APPROVE", reason_code="LOW_DTI", analyst_id="Analyst01",
                notes="racing proposal", reject_if_pending=True,
            )
            outcomes.append("ok")
        except ProposalPendingError:
            outcomes.append("pending")

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(outcomes) == ["ok"] + ["pending"] * (n - 1)
    assert len(repo.get_decisions_for_case(CASE_ID)) == 1
