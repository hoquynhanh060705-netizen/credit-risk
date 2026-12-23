"""DI-02 pure rules (no data store needed): verification, credit terms / DSR split, policy merge, canonical JSON, integrity."""

from __future__ import annotations

import json
import math

import pytest

from credit_risk.api import decision_package as dp
from credit_risk.api.policy_guardrails import evaluate_case_policy


def _items(**status) -> list[dict]:
    base = {code: "NOT_VERIFIED" for code in dp.VERIFICATION_ITEMS}
    base.update(status)
    out = []
    for code, st in base.items():
        verified = st in dp.VERIFIED_STATUSES
        out.append({"item_code": code, "status": st, "evidence_ref": "REF-1" if verified else None,
                    "source": "DOCUMENT_REF_MAKER_ENTERED" if verified else None, "note": None})
    return out


# ------------------------------------------------------------------------------------------------- AC1 / AC2
def test_missing_item_is_rejected_and_never_defaulted() -> None:
    with pytest.raises(dp.PackageValidationError, match="VERIFICATION_ITEM_MISSING"):
        dp.validate_verification(_items(INCOME="VERIFIED_PASS")[:3], "REJECT")


def test_duplicate_item_is_rejected() -> None:
    items = _items()
    with pytest.raises(dp.PackageValidationError, match="VERIFICATION_ITEM_DUPLICATE"):
        dp.validate_verification(items + [items[0]], "REJECT")


@pytest.mark.parametrize("missing", ["evidence_ref", "source"])
def test_verified_status_requires_evidence_and_source(missing: str) -> None:
    items = _items(CIC="VERIFIED_FAIL")
    next(i for i in items if i["item_code"] == "CIC")[missing] = None
    with pytest.raises(dp.PackageValidationError, match="VERIFICATION_(EVIDENCE|SOURCE)_REQUIRED"):
        dp.validate_verification(items, "REJECT")


@pytest.mark.parametrize("action", ["APPROVE", "OVERRIDE"])
@pytest.mark.parametrize("income", ["NOT_VERIFIED", "DATA_UNAVAILABLE", "VERIFIED_FAIL"])
def test_approve_and_override_need_verified_pass_income(action: str, income: str) -> None:
    with pytest.raises(dp.PackageValidationError, match="INCOME_NOT_VERIFIED"):
        dp.validate_verification(_items(INCOME=income), action)


@pytest.mark.parametrize("action", ["REJECT", "ESCALATE"])
def test_unverified_income_is_recorded_as_is_for_non_granting_actions(action: str) -> None:
    dp.validate_verification(_items(), action)  # stored as NOT_VERIFIED, never upgraded


def test_verified_pass_income_allows_approve() -> None:
    dp.validate_verification(_items(INCOME="VERIFIED_PASS"), "APPROVE")


# ------------------------------------------------------------------------------------------------- AC3 / AC4
ORIGINAL = {"amount": 100_000.0, "annuity": 5_000.0, "income": 20_000.0}


def _terms(**over) -> dict:
    p = {"amount": 80_000.0, "term_months": 24, "annual_rate_assumed": 0.18, "existing_monthly_debt": None, "existing_debt_source": None}
    p.update(over)
    return dp.build_credit_terms(ORIGINAL, p, [], None)


def test_unknown_existing_debt_keeps_total_dsr_null() -> None:
    t = _terms()
    assert t["proposed"]["existing_monthly_debt"] is None and t["dsr_total"] is None
    assert dp.DSR_TOTAL_UNKNOWN_VI in t["dsr_scope_note"]
    r = 0.18 / 12
    annuity = 80_000 * (r * (1 + r) ** 24) / ((1 + r) ** 24 - 1)
    assert t["dsr_loan_only"] == round(annuity / 20_000 * 100, 2)
    assert t["proposed"]["annuity"] == round(annuity, 2)


def test_known_existing_debt_adds_to_total_only() -> None:
    t = _terms(existing_monthly_debt=1_000.0, existing_debt_source="MAKER_DECLARED")
    assert t["dsr_total"] == pytest.approx(t["dsr_loan_only"] + 5.0, abs=0.011)


def test_existing_debt_needs_a_source() -> None:
    with pytest.raises(dp.PackageValidationError, match="EXISTING_DEBT_SOURCE_REQUIRED"):
        _terms(existing_monthly_debt=1_000.0)


def test_zero_existing_debt_is_a_known_zero_not_unknown() -> None:
    t = _terms(existing_monthly_debt=0.0, existing_debt_source="DOCUMENT_REF")
    assert t["dsr_total"] == t["dsr_loan_only"]


def test_proposed_amount_cannot_exceed_original() -> None:
    with pytest.raises(dp.PackageValidationError, match="PROPOSED_AMOUNT_EXCEEDS_REQUEST"):
        _terms(amount=100_000.01)
    assert _terms(amount=100_000.0)["proposed"]["amount"] == 100_000.0  # equal is allowed


@pytest.mark.parametrize("amount", [None, float("nan")])
def test_missing_original_amount_is_not_a_baseline(amount) -> None:
    with pytest.raises(dp.PackageValidationError, match="PROPOSED_AMOUNT_BASELINE_UNAVAILABLE"):
        dp.build_credit_terms({**ORIGINAL, "amount": amount}, {"amount": 1.0, "term_months": 12, "annual_rate_assumed": 0.1}, [], None)


def test_unknown_income_gives_null_dsr_not_100_percent() -> None:
    t = dp.build_credit_terms({**ORIGINAL, "income": None}, {"amount": 1.0, "term_months": 12, "annual_rate_assumed": 0.1}, [], None)
    assert t["dsr_loan_only"] is None and t["dsr_total"] is None


# ------------------------------------------------------------------------------------------------- B1 merge
def _policy(**kw):
    args = dict(credit_amount=50_000.0, dsr=30.0, cba_active_overdue_max=0.0, bureau_unavailable=False)
    args.update(kw)
    return evaluate_case_policy(**args)


def test_merge_keeps_every_original_block_and_authority() -> None:
    orig = _policy(cba_active_overdue_max=10.0, credit_amount=150_000.0)
    merged = dp.merge_policies(orig, _policy())  # a clean proposal
    assert merged.blocks_straight_approve and merged.requires_senior_checker
    assert [t.code for t in merged.triggers] == [t.code for t in orig.triggers]


def test_merge_adds_proposed_triggers_without_duplicates() -> None:
    orig = _policy(cba_active_overdue_max=10.0)
    merged = dp.merge_policies(orig, _policy(cba_active_overdue_max=10.0, dsr=75.0))
    assert [t.code for t in merged.triggers] == ["ACTIVE_OVERDUE_BLOCK", "EXCESSIVE_DSR_BLOCK"]
    assert "EXCESSIVE_DSR_BLOCK" in merged.summary_vi


def test_clean_union_clean_stays_clean() -> None:
    merged = dp.merge_policies(_policy(), _policy())
    assert not merged.blocks_straight_approve and not merged.requires_senior_checker and merged.triggers == ()


# ------------------------------------------------------------------------------------------------- canonical / integrity
def test_canonical_json_is_order_independent_and_rejects_nan() -> None:
    assert dp.canonical_json({"b": 1, "a": "Đ"}) == dp.canonical_json({"a": "Đ", "b": 1}) == '{"a":"Đ","b":1}'
    with pytest.raises(ValueError):
        dp.canonical_json({"x": math.nan})


def test_finalize_stamps_identity_and_hashes_text() -> None:
    body = {"case_id": 1, "verification": [{"item_code": "INCOME", "status": "NOT_VERIFIED"}]}
    text, sha = dp.finalize_package(body, decision_id=7, version=2, supersedes_decision_id=5, created_at="T")
    content = json.loads(text)
    assert (content["decision_id"], content["version"], content["supersedes_decision_id"]) == (7, 2, 5)
    assert content["verification"][0]["verified_at"] == "T"
    assert sha == dp.sha256_text(text) and body["verification"][0].get("verified_at") is None  # input not mutated
    assert dp.package_status(7, text, sha) == "OK"


def test_package_status_detects_tampering() -> None:
    text, sha = dp.finalize_package({"verification": []}, decision_id=7, version=1, supersedes_decision_id=None, created_at="T")
    assert dp.package_status(7, text.replace('"version":1', '"version":9'), sha) == "INTEGRITY_MISMATCH"
    assert dp.package_status(8, text, sha) == "INTEGRITY_MISMATCH"  # package names another decision
    assert dp.package_status(7, "{not json", dp.sha256_text("{not json")) == "INTEGRITY_MISMATCH"
    assert dp.package_status(7, None, None) == "LEGACY_NO_PACKAGE"
