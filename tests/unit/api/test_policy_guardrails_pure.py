"""Wave 3 Slice 3B: pure policy guardrail rules (fresh-clone safe: imports only credit_risk.api.policy_guardrails)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from credit_risk.api import policy_guardrails as G

CLEAN = dict(credit_amount=100_000.0, dsr=27.38, cba_active_overdue_max=0.0, bureau_unavailable=False)  # case 42347


def codes(ev: G.PolicyEvaluation) -> list[str]:
    return [t.code for t in ev.triggers]


def test_module_stays_pure() -> None:
    tree = ast.parse(Path(G.__file__).read_text(encoding="utf-8"))
    imported = {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    imported |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported <= {"__future__", "dataclasses"}, imported


def test_case_42347_fires_nothing_at_exactly_the_amount_limit() -> None:
    ev = G.evaluate_case_policy(**CLEAN)
    assert (ev.blocks_straight_approve, ev.requires_senior_checker, ev.bureau_outage_detected, codes(ev)) == (False, False, False, [])
    assert G.requires_senior_checker_for_decision(ev, "APPROVE", None, 0.0826) == (False, [])


@pytest.mark.parametrize("change, expected_code, blocks", [
    ({"cba_active_overdue_max": 1.0}, "ACTIVE_OVERDUE_BLOCK", True),
    ({"dsr": 60.01}, "EXCESSIVE_DSR_BLOCK", True),
    ({"bureau_unavailable": True}, "BUREAU_DATA_UNAVAILABLE", True),
    ({"credit_amount": 100_000.01}, "HIGH_CREDIT_AMOUNT_SENIOR", False),
])
def test_each_rule_fires_alone(change, expected_code, blocks) -> None:
    ev = G.evaluate_case_policy(**{**CLEAN, **change})
    assert codes(ev) == [expected_code]
    assert ev.blocks_straight_approve is blocks and ev.requires_senior_checker is True
    assert ev.hard_block_codes == ([expected_code] if blocks else [])
    assert ev.bureau_outage_detected is (expected_code == "BUREAU_DATA_UNAVAILABLE")


@pytest.mark.parametrize("change", [{"dsr": 60.0}, {"cba_active_overdue_max": None}, {"dsr": None}, {"credit_amount": None}])
def test_boundaries_and_missing_values_do_not_fire(change) -> None:
    assert codes(G.evaluate_case_policy(**{**CLEAN, **change})) == []


def test_thin_file_is_not_a_bureau_outage() -> None:
    # A client with no bureau contract has no overdue amount (None); only a missing d02/d05 source is an outage.
    ev = G.evaluate_case_policy(credit_amount=40_000.0, dsr=18.27, cba_active_overdue_max=None, bureau_unavailable=False)
    assert not ev.bureau_outage_detected and not ev.blocks_straight_approve


def test_all_rules_together() -> None:
    ev = G.evaluate_case_policy(credit_amount=250_000.0, dsr=75.0, cba_active_overdue_max=3_000.0, bureau_unavailable=True)
    assert codes(ev) == ["ACTIVE_OVERDUE_BLOCK", "EXCESSIVE_DSR_BLOCK", "BUREAU_DATA_UNAVAILABLE", "HIGH_CREDIT_AMOUNT_SENIOR"]
    assert ev.hard_block_codes == list(G.HARD_BLOCK_CODES)
    assert "3 quy tắc" in ev.summary_vi


@pytest.mark.parametrize("policy, action, score, pd, expected", [
    # W3-B5: APPROVE on a RECOMMEND_DECLINE case is a low-side override even with no override score
    (CLEAN, "APPROVE", None, 0.20, (True, ["LOW_SIDE_OVERRIDE"])),
    (CLEAN, "OVERRIDE", 0.0299, 0.083124, (True, ["LOW_SIDE_OVERRIDE"])),
    (CLEAN, "OVERRIDE", 0.03, 0.083124, (False, [])),  # Wave 2B: same-zone override is neutral
    (CLEAN, "ESCALATE", None, 0.20, (False, [])),
    # amount limit applies to every credit-granting action but never to a Maker REJECT
    ({**CLEAN, "credit_amount": 150_000.0}, "APPROVE", None, 0.05, (True, ["HIGH_CREDIT_AMOUNT_SENIOR"])),
    ({**CLEAN, "credit_amount": 150_000.0}, "ESCALATE", None, 0.05, (True, ["HIGH_CREDIT_AMOUNT_SENIOR"])),
    ({**CLEAN, "credit_amount": 150_000.0}, "REJECT", None, 0.20, (False, [])),
    # a hard guardrail makes any credit-granting proposal a senior exception
    ({**CLEAN, "cba_active_overdue_max": 5.0}, "OVERRIDE", None, 0.05, (True, ["ACTIVE_OVERDUE_BLOCK"])),
    ({**CLEAN, "bureau_unavailable": True}, "APPROVE", None, 0.20, (True, ["LOW_SIDE_OVERRIDE", "BUREAU_DATA_UNAVAILABLE"])),
    ({**CLEAN, "dsr": 80.0}, "REJECT", None, 0.01, (False, [])),
    (CLEAN, "APPROVE", None, None, (False, [])),  # unscored case
])
def test_senior_checker_requirement(policy, action, score, pd, expected) -> None:
    assert G.requires_senior_checker_for_decision(G.evaluate_case_policy(**policy), action, score, pd) == expected


@pytest.mark.parametrize("action, pd, score, expected", [
    ("APPROVE", 0.15, None, "LOW_SIDE_OVERRIDE"), ("APPROVE", 0.1499, None, "ALIGNED_OR_MANUAL_REVIEW"),
    ("REJECT", 0.0299, None, "HIGH_SIDE_OVERRIDE"), ("REJECT", 0.03, None, "ALIGNED_OR_MANUAL_REVIEW"),
    ("OVERRIDE", 0.01, 0.15, "HIGH_SIDE_OVERRIDE"), ("OVERRIDE", 0.01, 0.1499, "EXPLICIT_OVERRIDE_NEUTRAL"),
    ("ESCALATE", 0.5, None, "ALIGNED_OR_MANUAL_REVIEW"), ("OVERRIDE", None, 0.01, "UNSCORED"),
])
def test_override_direction_boundaries(action, pd, score, expected) -> None:
    assert G.classify_override_direction(action, pd, score) == expected
