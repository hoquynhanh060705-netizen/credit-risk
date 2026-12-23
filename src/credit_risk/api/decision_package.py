"""DI-02 decision package (SPEC-DI02-DECISION-PACKAGE-V1 Rev 1): pure rules, no I/O, no duckdb.

The package binds verification results, proposed credit terms, the serving-model snapshot, the policy snapshot and the
bundle identity of one Maker proposal into a canonical JSON document with a SHA-256. It never certifies that a document
exists: `evidence_ref` is a reference typed by the Maker, and only the four explicit statuses are stored (no default).
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from credit_risk.api.policy_guardrails import PolicyEvaluation

SCHEMA_VERSION = 1
DATA_CONTEXT = "VALIDATION_HISTORICAL_REPLAY"
MODEL_ID = "WEB_PROTO_B_PLATT"
SERVING_VERSION = "web_prototype_b_lightgbm_gold_w4_rev1"  # same string as GET /api/v1/health models.challenger.version
GUARDRAIL_VERSION = "WAVE3_3B"
WHATIF_LABEL = "SIMULATION_ONLY"

VERIFICATION_ITEMS = ("INCOME", "CIC", "RESIDENCE_PHONE", "FRAUD_CHECK")
VERIFIED_STATUSES = frozenset({"VERIFIED_PASS", "VERIFIED_FAIL"})
INCOME_REQUIRED_ACTIONS = frozenset({"APPROVE", "OVERRIDE"})  # D2: only a VERIFIED_PASS income allows these

DSR_SCOPE_NOTE_VI = (
    "DSR khoản vay = trả góp của phương án đề xuất / thu nhập khai báo. "
    "DSR tổng cộng thêm nghĩa vụ nợ khác do chuyên viên nhập; hệ thống không tự suy ra nghĩa vụ này."
)
DSR_TOTAL_UNKNOWN_VI = "Chưa biết nghĩa vụ nợ khác: chưa đủ dữ liệu để kết luận tổng DSR."


class PackageValidationError(ValueError):
    """A business rule of the package failed; `code` is the stable 422 detail."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def finite_or_none(x: Any) -> float | None:
    """None for missing or non-finite values: a NaN must never be serialised or read as a number."""
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def amortized_annuity(amount: float, term_months: int, annual_rate: float) -> float:
    """Same amortization formula as DSRSimulator.simulate (service.py)."""
    r = annual_rate / 12.0
    if r > 0:
        return amount * (r * (1 + r) ** term_months) / ((1 + r) ** term_months - 1)
    return amount / term_months


def dsr_pct(monthly_obligation: float, income: float | None) -> float | None:
    """DSR in % rounded like DSRSimulator; None when income is unknown or not positive (never a fake 100%)."""
    if income is None or income <= 0:
        return None
    return round(monthly_obligation / income * 100, 2)


def validate_verification(items: list[dict[str, Any]], action: str) -> None:
    """Exactly the four items, evidence on every VERIFIED_* result, and a VERIFIED_PASS income for APPROVE/OVERRIDE."""
    codes = [i["item_code"] for i in items]
    for code in VERIFICATION_ITEMS:
        if code not in codes:
            raise PackageValidationError("VERIFICATION_ITEM_MISSING")
    if len(codes) != len(set(codes)):
        raise PackageValidationError("VERIFICATION_ITEM_DUPLICATE")
    for item in items:
        if item["status"] in VERIFIED_STATUSES and not (item.get("evidence_ref") or "").strip():
            raise PackageValidationError("VERIFICATION_EVIDENCE_REQUIRED")
        if item["status"] in VERIFIED_STATUSES and not item.get("source"):
            raise PackageValidationError("VERIFICATION_SOURCE_REQUIRED")
    income = next(i for i in items if i["item_code"] == "INCOME")
    if action in INCOME_REQUIRED_ACTIONS and income["status"] != "VERIFIED_PASS":
        raise PackageValidationError("INCOME_NOT_VERIFIED")


def build_credit_terms(
    original: dict[str, float | None],
    proposed: dict[str, Any],
    conditions: list[dict[str, Any]],
    deviation_reason: str | None,
) -> dict[str, Any]:
    """Server-authoritative terms: annuity and both DSRs are recomputed here, client values are never read."""
    orig_amount = finite_or_none(original.get("amount"))
    if orig_amount is None:
        raise PackageValidationError("PROPOSED_AMOUNT_BASELINE_UNAVAILABLE")
    amount = float(proposed["amount"])
    if amount > orig_amount:  # D3: a proposal may not exceed the requested amount (keeps the senior rule meaningful)
        raise PackageValidationError("PROPOSED_AMOUNT_EXCEEDS_REQUEST")
    debt = finite_or_none(proposed.get("existing_monthly_debt"))
    if debt is not None and not proposed.get("existing_debt_source"):
        raise PackageValidationError("EXISTING_DEBT_SOURCE_REQUIRED")
    income = finite_or_none(original.get("income"))
    annuity = amortized_annuity(amount, int(proposed["term_months"]), float(proposed["annual_rate_assumed"]))
    dsr_total = dsr_pct(annuity + debt, income) if debt is not None else None
    return {
        "original": {"amount": orig_amount, "annuity": finite_or_none(original.get("annuity")), "income": income},
        "proposed": {
            "amount": amount,
            "term_months": int(proposed["term_months"]),
            "annual_rate_assumed": float(proposed["annual_rate_assumed"]),
            "annuity": round(annuity, 2),
            "income_basis": "DECLARED_PRIMARY_INCOME_GOLD",
            "existing_monthly_debt": debt,  # None = unknown, never replaced by 0
            "existing_debt_source": proposed.get("existing_debt_source") if debt is not None else None,
        },
        "dsr_loan_only": dsr_pct(annuity, income),
        "dsr_total": dsr_total,
        "dsr_scope_note": DSR_SCOPE_NOTE_VI if dsr_total is not None else f"{DSR_SCOPE_NOTE_VI} {DSR_TOTAL_UNKNOWN_VI}",
        "conditions": conditions,
        "deviation_reason": deviation_reason,
    }


def merge_policies(original: PolicyEvaluation, proposed: PolicyEvaluation) -> PolicyEvaluation:
    """B1: original ∪ proposed. Every block and authority of the original application is kept; the proposal can only add."""
    seen = {t.code for t in original.triggers}
    added = tuple(t for t in proposed.triggers if t.code not in seen)
    summary = original.summary_vi
    if added:
        summary = f"{summary} Phương án đề xuất kích hoạt thêm: {', '.join(t.code for t in added)}."
    return PolicyEvaluation(
        blocks_straight_approve=original.blocks_straight_approve or proposed.blocks_straight_approve,
        requires_senior_checker=original.requires_senior_checker or proposed.requires_senior_checker,
        bureau_outage_detected=original.bureau_outage_detected,
        triggers=original.triggers + added,
        summary_vi=summary,
    )


def canonical_json(obj: dict[str, Any]) -> str:
    """Deterministic UTF-8 JSON (sorted keys, no whitespace, NaN rejected)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def finalize_package(
    body: dict[str, Any], *, decision_id: int, version: int, supersedes_decision_id: int | None, created_at: str
) -> tuple[str, str]:
    """Stamp the audit identity inside the write transaction and return (canonical_json, sha256)."""
    pkg = dict(body)
    pkg.update(
        decision_id=decision_id, version=version, supersedes_decision_id=supersedes_decision_id, created_at=created_at,
        verification=[{**item, "verified_at": created_at} for item in body["verification"]],
    )
    text = canonical_json(pkg)
    return text, sha256_text(text)


def package_status(decision_id: int, package_json: str | None, stored_sha256: str | None) -> str:
    """OK only if the stored text still hashes to the stored SHA and names its own decision_id."""
    if package_json is None:
        return "LEGACY_NO_PACKAGE"
    if stored_sha256 != sha256_text(package_json):
        return "INTEGRITY_MISMATCH"
    try:
        content = json.loads(package_json)
    except ValueError:
        return "INTEGRITY_MISMATCH"
    return "OK" if content.get("decision_id") == decision_id else "INTEGRITY_MISMATCH"
