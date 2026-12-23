"""DI-02 end to end (needs the local Gold VALIDATION store; run via fast_verify / local pytest, not CI).

AC1-AC11 of SPEC-DI02-DECISION-PACKAGE-V1 Rev 1 on an isolated tmp audit DB: verification rules, server-derived terms and
DSR split, B1 original ∪ proposed guardrails, B3 bundle identity, atomic write + rollback, concurrency, append-only and
tamper detection, versioning, B2 legacy pending proposals, B4 SHA binding, backward compatibility and RBAC.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from credit_risk.api import decision_package as dp
from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.policy_guardrails import APPROVAL_PD_MAX, DECLINE_PD_MIN
from credit_risk.api.repository import AuditRepository
from credit_risk.api.schemas import DSRSimulationRequest, SubmitApprovalRequest, SubmitDecisionRequest
from credit_risk.api.service import DecisionSupportService, MakerCheckerViolationError

PASSWORD = "demo@2026"
CLEAN = "COALESCE(cba_active_overdue_max, 0) = 0 AND dsr <= 0.6 AND primary_income > 0"
OLD_TRIGGERS = {"no_update_analyst_decisions", "no_delete_analyst_decisions",
                "no_update_decision_approvals", "no_delete_decision_approvals"}


@pytest.fixture(scope="module")
def env(tmp_path_factory) -> SimpleNamespace:
    db = tmp_path_factory.mktemp("di02") / "audit.db"
    cfg = APIConfig(audit_db_path=db, enforce_policy_guardrails=True, auth_required=True,
                    maker_daily_case_limit=10_000, checker_daily_case_limit=10_000)
    app = create_app(cfg)
    # Reuse the app's own service (one DuckDB store per process keeps the tree well under 3.5 GB); direct calls for AC5/AC6.
    svc = next(c.cell_contents for r in app.routes if getattr(r, "path", "") == "/api/v1/health"
               for c in (r.endpoint.__closure__ or ()) if isinstance(c.cell_contents, DecisionSupportService))
    if not svc.case_repo._has_dual_data:
        pytest.skip("dual VALIDATION store not available")
    cur = svc.case_repo._cursor()

    def pick(where: str, n: int = 1) -> list[int]:
        rows = cur.execute(f"SELECT case_id FROM tbl_dual_validation WHERE {where} ORDER BY case_id LIMIT {n}").fetchall()
        if len(rows) < n:
            pytest.skip(f"not enough VALIDATION cases for {where}")
        return [int(r[0]) for r in rows]

    clean = pick(f"{CLEAN} AND credit_amount <= 100000 AND challenger_pd >= 0.03 AND challenger_pd < 0.15 "
                 "AND credit_amount / primary_income > 1.5", 20)
    cases = {
        "overdue": pick("cba_active_overdue_max > 0 AND dsr <= 0.6 AND credit_amount <= 100000 AND challenger_pd < 0.15 AND primary_income > 0")[0],
        "big": pick(f"{CLEAN} AND credit_amount > 100000 AND challenger_pd >= 0.03 AND challenger_pd < 0.15")[0],
    }

    def login(user: str) -> TestClient:
        c = TestClient(app)
        assert c.post("/api/v1/auth/login", json={"username": user, "password": PASSWORD}).status_code == 200
        return c

    def amount(case_id: int) -> float:
        return float(cur.execute("SELECT credit_amount FROM tbl_dual_validation WHERE case_id = ?", [case_id]).fetchone()[0])

    return SimpleNamespace(
        db=db, cfg=cfg, svc=svc, app=app, cur=cur, clean=iter(clean), cases=cases, amount=amount,
        maker=login("maker_01"), maker2=login("maker_02"), checker=login("checker_a"),
        senior=login("senior_checker_02"), rm=login("risk_manager"),
    )


def package(amount: float, *, income: str = "VERIFIED_PASS", term: int = 24, rate: float = 0.18,
            debt: float | None = None, items: list[str] | None = None, **extra) -> dict:
    codes = items if items is not None else list(dp.VERIFICATION_ITEMS)
    verification = []
    for code in codes:
        status = income if code == "INCOME" else "NOT_VERIFIED"
        verified = status in dp.VERIFIED_STATUSES
        verification.append({"item_code": code, "status": status,
                             "evidence_ref": "SAO-KE-LUONG-3T" if verified else None,
                             "source": "DOCUMENT_REF_MAKER_ENTERED" if verified else None})
    return {"verification": verification,
            "proposed_terms": {"amount": amount, "term_months": term, "annual_rate_assumed": rate,
                               "existing_monthly_debt": debt, "existing_debt_source": "MAKER_DECLARED" if debt is not None else None},
            **extra}


def propose(client: TestClient, case_id: int, pkg: dict | None, action: str = "APPROVE", analyst: str = "maker_01", score=None):
    body = {"action": action, "reason_code": "LOW_DSR_STABLE_INCOME", "analyst_id": analyst, "notes": "DI-02 proposal",
            "override_score": score}
    if pkg is not None:
        body["package"] = pkg
    return client.post(f"/api/v1/cases/{case_id}/decision", json=body)


def sign(client: TestClient, decision_id: int, checker: str, verdict: str = "CONFIRM", sha: str | None = None, notes: str | None = None):
    body = {"checker_id": checker, "verdict": verdict, "notes": notes}
    if sha is not None:
        body["package_sha256"] = sha
    return client.post(f"/api/v1/decisions/{decision_id}/approval", json=body)


def rows(db, sql: str, params=()) -> list[tuple]:
    with sqlite3.connect(db) as conn:
        return conn.execute(sql, params).fetchall()


def n_decisions(env, case_id: int) -> int:
    return rows(env.db, "SELECT COUNT(*) FROM analyst_decisions WHERE case_id = ?", (case_id,))[0][0]


def stored(res) -> dict:
    assert res.status_code == 200, res.text
    rec = res.json()["record"]
    assert rec["package_status"] == "OK"
    return rec


# ------------------------------------------------------------------------------------------------------ AC1 / AC2
def test_ac1_missing_verification_item_is_422_and_writes_nothing(env) -> None:
    case = next(env.clean)
    res = propose(env.maker, case, package(env.amount(case), items=["INCOME", "CIC", "RESIDENCE_PHONE"]))
    assert res.status_code == 422 and res.json()["detail"] == "VERIFICATION_ITEM_MISSING"
    assert n_decisions(env, case) == 0


def test_ac2_verified_without_evidence_and_unverified_income(env) -> None:
    case = next(env.clean)
    pkg = package(env.amount(case))
    pkg["verification"][0]["evidence_ref"] = None
    assert propose(env.maker, case, pkg).json()["detail"] == "VERIFICATION_EVIDENCE_REQUIRED"
    for action in ("APPROVE", "OVERRIDE"):
        res = propose(env.maker, case, package(env.amount(case), income="NOT_VERIFIED"), action=action, score=0.05)
        assert res.status_code == 422 and res.json()["detail"] == "INCOME_NOT_VERIFIED"
    assert n_decisions(env, case) == 0
    rec = stored(propose(env.maker, case, package(env.amount(case), income="DATA_UNAVAILABLE"), action="ESCALATE"))
    income = next(i for i in rec["package"]["content"]["verification"] if i["item_code"] == "INCOME")
    assert income["status"] == "DATA_UNAVAILABLE" and income["verified_by"] == "maker_01"  # stored as-is, not upgraded


# ------------------------------------------------------------------------------------------------------ AC3 / AC4
def test_ac3_dsr_split_matches_simulator_and_unknown_debt_stays_null(env) -> None:
    case = next(env.clean)
    amt = round(env.amount(case) / 2, 2)
    terms = stored(propose(env.maker, case, package(amt, term=36, rate=0.14)))["package"]["content"]["credit_terms"]
    income = terms["original"]["income"]
    sim = env.svc.dsr_simulator.simulate(
        DSRSimulationRequest(case_id=case, requested_credit_amount=amt, term_months=36, annual_interest_rate=0.14,
                             verified_monthly_income=income, existing_monthly_debt=0.0),
        env.svc.case_repo.get_gold_feature_row(case), 0.05)
    assert abs(terms["dsr_loan_only"] - sim.simulated_dsr) <= 1e-9
    assert terms["proposed"]["annuity"] == sim.simulated_annuity
    assert terms["proposed"]["existing_monthly_debt"] is None and terms["dsr_total"] is None
    assert dp.DSR_TOTAL_UNKNOWN_VI in terms["dsr_scope_note"]


def test_ac4_amount_cap_and_client_values_are_ignored(env) -> None:
    case = next(env.clean)
    res = propose(env.maker, case, package(env.amount(case) + 1))
    assert res.status_code == 422 and res.json()["detail"] == "PROPOSED_AMOUNT_EXCEEDS_REQUEST"
    pkg = package(env.amount(case), model_snapshot={"pd": 0.5}, dsr_loan_only=1.0)
    pkg["proposed_terms"].update(annuity=1.0, dsr_loan_only=1.0, simulated_pd=0.0001)
    content = stored(propose(env.maker, case, pkg))["package"]["content"]
    c_pd = env.cur.execute("SELECT challenger_pd FROM tbl_dual_validation WHERE case_id = ?", [case]).fetchone()[0]
    assert content["model_snapshot"]["pd"] == c_pd  # bit-for-bit C (DI-01 CP0)
    assert content["credit_terms"]["proposed"]["annuity"] != 1.0 and content["credit_terms"]["dsr_loan_only"] != 1.0
    assert content["whatif_annex"] is None


# ------------------------------------------------------------------------------------------------------ AC4b (B1)
def test_ac4b_a_original_hard_block_survives_a_clean_proposal(env) -> None:
    case = env.cases["overdue"]
    res = propose(env.maker, case, package(round(env.amount(case) / 2, 2)))
    assert res.status_code == 422 and res.json()["detail"] == "POLICY_GUARDRAIL_BLOCKED:ACTIVE_OVERDUE_BLOCK"
    assert n_decisions(env, case) == 0


def test_ac4b_b_proposed_loan_dsr_above_ceiling_blocks_approve(env) -> None:
    case = next(env.clean)  # original clean: dsr <= 60 %, no overdue, amount <= 100k
    res = propose(env.maker, case, package(env.amount(case), term=1, rate=0.01))  # one instalment ≈ amount > 1.5 × income
    assert res.status_code == 422 and res.json()["detail"] == "POLICY_GUARDRAIL_BLOCKED:EXCESSIVE_DSR_BLOCK"
    assert n_decisions(env, case) == 0


def test_ac4b_c_original_senior_authority_survives_a_reduced_amount(env) -> None:
    case = env.cases["big"]
    rec = stored(propose(env.maker, case, package(90_000.0)))  # proposal below the 100k level-1 limit
    snap = rec["package"]["content"]["policy_snapshot"]
    assert "HIGH_CREDIT_AMOUNT_SENIOR" in snap["triggers_original"] and snap["triggers_proposed"] == []
    assert snap["requires_senior"] is True
    detail = env.checker.get(f"/api/v1/cases/{case}").json()["policy_guardrails"]
    assert detail["latest_proposal_requires_senior"] is True
    sha = rec["package"]["package_sha256"]
    res = sign(env.checker, rec["decision_id"], "checker_a", sha=sha)
    assert res.status_code == 403 and res.json()["detail"] == "SENIOR_CHECKER_REQUIRED"
    assert sign(env.senior, rec["decision_id"], "senior_checker_02", sha=sha).status_code == 200


def test_ac4b_d_snapshot_thresholds_are_the_existing_constants(env) -> None:
    case = next(env.clean)
    snap = stored(propose(env.maker, case, package(env.amount(case))))["package"]["content"]["policy_snapshot"]
    assert snap["thresholds"] == {"approval_pd_max": APPROVAL_PD_MAX, "decline_pd_min": DECLINE_PD_MIN,
                                  "credit_amount_threshold": env.cfg.senior_approval_credit_amount_threshold,
                                  "dsr_block_threshold": env.cfg.guardrail_dsr_max_pct}
    assert (snap["thresholds"]["approval_pd_max"], snap["thresholds"]["decline_pd_min"]) == (0.03, 0.15)
    assert (snap["thresholds"]["credit_amount_threshold"], snap["thresholds"]["dsr_block_threshold"]) == (100_000.0, 60.0)
    assert snap["guardrail_version"] == dp.GUARDRAIL_VERSION and snap["enforce_policy_guardrails"] is True


def test_ac4b_e_total_dsr_and_simulated_pd_are_never_policy_inputs(env) -> None:
    case = next(env.clean)
    amt = round(env.amount(case) / 4, 2)
    huge_debt = 1_000_000.0
    rec = stored(propose(env.maker, case, package(amt, term=60, debt=huge_debt, include_whatif_annex=True)))
    content = rec["package"]["content"]
    assert content["credit_terms"]["dsr_total"] > 60 and content["credit_terms"]["dsr_loan_only"] <= 60
    assert content["policy_snapshot"]["inputs_proposed"]["dsr"] == content["credit_terms"]["dsr_loan_only"]
    assert content["policy_snapshot"]["hard_block_codes"] == []
    assert content["whatif_annex"]["label"] == dp.WHATIF_LABEL
    c_pd = env.cur.execute("SELECT challenger_pd FROM tbl_dual_validation WHERE case_id = ?", [case]).fetchone()[0]
    assert content["model_snapshot"]["pd"] == c_pd and "pd" not in content["whatif_annex"]  # the annex never replaces C


# ------------------------------------------------------------------------------------------------------ AC4c (B3)
def test_ac4c_bundle_identity_reuses_existing_manifest(env) -> None:
    case = next(env.clean)
    content = stored(propose(env.maker, case, package(env.amount(case))))["package"]["content"]
    bundle = content["bundle_identity"]
    manifest = json.loads(env.cfg.candidate_manifest_path.read_bytes())
    assert bundle["candidate_manifest_sha256"] == hashlib.sha256(env.cfg.candidate_manifest_path.read_bytes()).hexdigest()
    assert bundle["calibrator_params_sha256"] == hashlib.sha256(env.cfg.challenger_calibrator_params_path.read_bytes()).hexdigest()
    assert (bundle["candidate_id"], bundle["gold_release_id"]) == (manifest["candidate_id"], manifest["gold_release_id"])
    assert bundle["serving_version"] == env.maker.get("/api/v1/health").json()["models"]["challenger"]["version"]
    assert set(content) == {"schema_version", "data_context", "case_id", "maker_id", "model_snapshot", "bundle_identity",
                            "policy_snapshot", "verification", "credit_terms", "whatif_annex", "decision_id", "version",
                            "supersedes_decision_id", "created_at"}
    assert not {"action", "reason_code", "override_score"} & set(content)  # read through decision_id instead


# ------------------------------------------------------------------------------------------------------ AC5
def _request(case_id: int, amount: float) -> SubmitDecisionRequest:
    return SubmitDecisionRequest(action="APPROVE", reason_code="LOW_DSR_STABLE_INCOME", analyst_id="maker_01",
                                 notes="DI-02 service call", package=package(amount))


def test_ac5_failure_in_package_insert_rolls_back_the_proposal(env, monkeypatch) -> None:
    case = next(env.clean)

    def boom(*_a, **_k):
        raise RuntimeError("injected package failure")

    monkeypatch.setattr(dp, "finalize_package", boom)
    with pytest.raises(RuntimeError, match="injected"):
        env.svc.record_decision(case, _request(case, env.amount(case)))
    assert n_decisions(env, case) == 0
    assert rows(env.db, "SELECT COUNT(*) FROM decision_packages WHERE case_id = ?", (case,))[0][0] == 0


def test_ac5_twenty_concurrent_submits_create_one_proposal_and_one_package(env) -> None:
    case = next(env.clean)
    amt = env.amount(case)

    def submit(_):
        try:
            return env.svc.record_decision(case, _request(case, amt)).decision_id
        except HTTPException as exc:
            return exc.detail

    with ThreadPoolExecutor(20) as ex:
        results = list(ex.map(submit, range(20)))
    ok = [r for r in results if isinstance(r, int)]
    assert len(ok) == 1 and results.count("PROPOSAL_PENDING") == 19
    assert n_decisions(env, case) == 1
    assert rows(env.db, "SELECT COUNT(*), MAX(decision_id) FROM decision_packages WHERE case_id = ?", (case,))[0] == (1, ok[0])


# ------------------------------------------------------------------------------------------------------ AC6
def test_ac6_packages_are_append_only(env) -> None:
    case = next(env.clean)
    stored(propose(env.maker, case, package(env.amount(case))))
    with sqlite3.connect(env.db) as conn:
        for sql in ("UPDATE decision_packages SET version = 99 WHERE case_id = ?", "DELETE FROM decision_packages WHERE case_id = ?"):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                conn.execute(sql, (case,))


def test_ac6_tampered_package_is_flagged_and_cannot_be_signed(env, tmp_path) -> None:
    db = tmp_path / "tamper.db"
    repo = AuditRepository(db)
    body = {"case_id": 1, "verification": [{"item_code": "INCOME", "status": "NOT_VERIFIED"}]}
    rec = repo.save_decision(1, "APPROVE", "LOW_DSR_STABLE_INCOME", "maker_01", "tamper test", package_body=body)
    assert repo.get_decision(rec.decision_id).package_status == "OK"
    with sqlite3.connect(db) as conn:  # an attacker with file access drops the trigger and edits the JSON
        conn.execute("DROP TRIGGER no_update_decision_packages")
        conn.execute("UPDATE decision_packages SET package_json = replace(package_json, 'NOT_VERIFIED', 'VERIFIED_PASS')")
    tampered = repo.get_decision(rec.decision_id)
    assert tampered.package_status == "INTEGRITY_MISMATCH"
    original = env.svc.audit_repo
    env.svc.audit_repo = repo
    try:
        with pytest.raises(HTTPException) as err:
            env.svc.record_approval(rec.decision_id, SubmitApprovalRequest(
                checker_id="checker_a", verdict="CONFIRM", package_sha256=tampered.package.package_sha256), session_checker_id="checker_a")
        assert (err.value.status_code, err.value.detail) == (409, "PACKAGE_INTEGRITY")
    finally:
        env.svc.audit_repo = original
    assert rows(db, "SELECT COUNT(*) FROM decision_approvals")[0][0] == 0


# ------------------------------------------------------------------------------------------------------ AC7
def test_ac7_resubmission_after_reject_is_version_2_and_v1_is_unchanged(env) -> None:
    case = next(env.clean)
    v1 = stored(propose(env.maker, case, package(env.amount(case))))
    v1_bytes = rows(env.db, "SELECT package_json, package_sha256 FROM decision_packages WHERE decision_id = ?", (v1["decision_id"],))[0]
    assert sign(env.checker, v1["decision_id"], "checker_a", "REJECT", sha=v1["package"]["package_sha256"], notes="thiếu chứng từ").status_code == 200
    v2 = stored(propose(env.maker, case, package(round(env.amount(case) * 0.8, 2))))
    c2 = v2["package"]["content"]
    assert (c2["version"], c2["supersedes_decision_id"]) == (2, v1["decision_id"])
    assert rows(env.db, "SELECT package_json, package_sha256 FROM decision_packages WHERE decision_id = ?", (v1["decision_id"],))[0] == v1_bytes
    history = env.checker.get(f"/api/v1/cases/{case}").json()["decision_history"]
    assert [h["package"]["version"] for h in history] == [2, 1]


# ------------------------------------------------------------------------------------------------------ AC8 (B4)
def test_ac8_verdict_is_bound_to_the_stored_package_sha(env) -> None:
    case = next(env.clean)
    rec = stored(propose(env.maker, case, package(env.amount(case))))
    for sha in (None, "0" * 64):
        res = sign(env.checker, rec["decision_id"], "checker_a", sha=sha)
        assert res.status_code == 409 and res.json()["detail"] == "PACKAGE_MISMATCH"
    assert rows(env.db, "SELECT COUNT(*) FROM decision_approvals WHERE decision_id = ?", (rec["decision_id"],))[0][0] == 0
    with pytest.raises(MakerCheckerViolationError):  # 4-eyes still checked first
        env.svc.record_approval(rec["decision_id"], SubmitApprovalRequest(
            checker_id="maker_01", verdict="CONFIRM", package_sha256=rec["package"]["package_sha256"]), session_checker_id="maker_01")
    res = sign(env.checker, rec["decision_id"], "checker_a", sha=rec["package"]["package_sha256"])
    assert res.status_code == 200
    approval_row = rows(env.db, "SELECT decision_id FROM decision_approvals WHERE approval_id = ?", (res.json()["record"]["approval_id"],))[0]
    assert approval_row == (rec["decision_id"],)  # decision_id is 1:1 with the package that has this SHA


# ------------------------------------------------------------------------------------------------------ AC9 (B2)
def test_ac9_required_mode_blocks_packageless_paths_and_legacy_confirm(env) -> None:
    env.cfg.require_decision_package = True
    try:
        case = next(env.clean)
        res = propose(env.maker, case, None)
        assert res.status_code == 422 and res.json()["detail"] == "PACKAGE_REQUIRED"
        legacy = env.maker.post(f"/api/cases/{case}/decision", json={
            "action": "APPROVE", "reason_code": "LOW_DSR_STABLE_INCOME", "analyst_id": "maker_01", "notes": "legacy route"})
        assert legacy.status_code == 422 and legacy.json()["detail"] == "PACKAGE_REQUIRED"
        assert n_decisions(env, case) == 0

        old = AuditRepository(env.db).save_decision(case, "APPROVE", "LOW_DSR_STABLE_INCOME", "maker_01", "pre DI-02 proposal")
        res = sign(env.checker, old.decision_id, "checker_a")
        assert res.status_code == 409 and res.json()["detail"] == "PACKAGE_REQUIRED_FOR_CONFIRM"
        assert rows(env.db, "SELECT COUNT(*) FROM decision_approvals WHERE decision_id = ?", (old.decision_id,))[0][0] == 0
        assert sign(env.checker, old.decision_id, "checker_a", "REJECT", notes="trình lại kèm hồ sơ").status_code == 200
        content = stored(propose(env.maker, case, package(env.amount(case))))["package"]["content"]
        assert (content["version"], content["supersedes_decision_id"]) == (1, old.decision_id)
    finally:
        env.cfg.require_decision_package = False


# ------------------------------------------------------------------------------------------------------ AC10
def test_ac10_fresh_and_legacy_dbs_are_untouched_until_a_package_write(tmp_path) -> None:
    fresh = tmp_path / "fresh.db"
    AuditRepository(fresh)
    names = {r[0]: r[1] for r in rows(fresh, "SELECT name, type FROM sqlite_master")}
    assert {n for n, t in names.items() if t == "trigger"} == OLD_TRIGGERS and "decision_packages" not in names

    legacy = tmp_path / "legacy.db"
    with sqlite3.connect(legacy) as conn:
        conn.execute("""CREATE TABLE analyst_decisions (decision_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id INTEGER NOT NULL,
            action TEXT NOT NULL, reason_code TEXT NOT NULL, analyst_id TEXT NOT NULL, notes TEXT NOT NULL,
            override_score REAL, created_at TEXT NOT NULL)""")
        conn.execute("INSERT INTO analyst_decisions VALUES (NULL, 7, 'REJECT', 'X', 'maker_01', 'legacy', NULL, '2026-01-01')")
    before = rows(legacy, "SELECT name FROM sqlite_master ORDER BY name")
    recs = AuditRepository(legacy).get_decisions_for_case(7)
    assert [(r.package, r.package_status) for r in recs] == [(None, "LEGACY_NO_PACKAGE")]
    assert rows(legacy, "SELECT name FROM sqlite_master ORDER BY name") == before


# ------------------------------------------------------------------------------------------------------ AC11
def test_ac11_rbac_and_session_identity(env) -> None:
    case = next(env.clean)
    assert propose(env.rm, case, package(env.amount(case))).status_code == 403
    assert sign(env.rm, 1, "risk_manager", sha="0" * 64).status_code == 403
    content = stored(propose(env.maker2, case, package(env.amount(case)), analyst="someone_else"))["package"]["content"]
    assert content["maker_id"] == "maker_02"
    assert {i["verified_by"] for i in content["verification"]} == {"maker_02"}
