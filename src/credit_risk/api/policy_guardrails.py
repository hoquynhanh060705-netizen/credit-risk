"""Wave 3 Slice 3B: enforced credit policy guardrails and the 2-tier approval authority; pure Python, no I/O.

No duckdb / pandas / pydantic / FastAPI import, so CI can test it on a fresh clone. `classify_override_direction` lives
here as the single source shared with the Wave 2B override governance (repository.py re-exports it).
"""

from __future__ import annotations

from dataclasses import dataclass

# Recommendation boundaries of the frozen V5 Clean serving policy (repository._classify_risk_and_recommendation uses them).
APPROVAL_PD_MAX = 0.03  # pd < 0.03 -> RECOMMEND_APPROVAL
DECLINE_PD_MIN = 0.15   # pd >= 0.15 -> RECOMMEND_DECLINE

HARD_BLOCK_CODES = ("ACTIVE_OVERDUE_BLOCK", "EXCESSIVE_DSR_BLOCK", "BUREAU_DATA_UNAVAILABLE")
# Proposals that lead to credit being granted; a Maker REJECT never needs the senior checker.
CREDIT_GRANTING_ACTIONS = frozenset({"APPROVE", "OVERRIDE", "ESCALATE"})


def classify_override_direction(action: str, challenger_pd: float | None, override_score: float | None) -> str:
    """Override direction vs the frozen V5 Clean recommendation (review B2); pure, no I/O.

    Only the listed boundary crossings are low/high side, so a same-tier OVERRIDE (e.g. 0.0831 typed for 0.083124)
    or one without a score stays EXPLICIT_OVERRIDE_NEUTRAL whatever the input rounding.
    """
    if challenger_pd is None:
        return "UNSCORED"
    decline, approval = challenger_pd >= DECLINE_PD_MIN, challenger_pd < APPROVAL_PD_MAX
    review = not decline and not approval
    if action in ("APPROVE", "OVERRIDE") and decline:
        return "LOW_SIDE_OVERRIDE"
    if action == "OVERRIDE" and review and override_score is not None and override_score < APPROVAL_PD_MAX:
        return "LOW_SIDE_OVERRIDE"
    if action == "REJECT" and approval:
        return "HIGH_SIDE_OVERRIDE"
    if action == "OVERRIDE" and approval and override_score is not None and override_score >= DECLINE_PD_MIN:
        return "HIGH_SIDE_OVERRIDE"
    if action == "OVERRIDE":
        return "EXPLICIT_OVERRIDE_NEUTRAL"
    return "ALIGNED_OR_MANUAL_REVIEW"


def _vi_amount(x: float) -> str:
    """Vietnamese thousands separator: 10601 -> '10.601'."""
    return f"{x:,.0f}".replace(",", ".")


@dataclass(frozen=True)
class PolicyRuleTrigger:
    code: str
    severity: str  # HARD_BLOCK | SENIOR_ONLY
    title_vi: str
    detail_vi: str
    threshold_desc: str


@dataclass(frozen=True)
class PolicyEvaluation:
    blocks_straight_approve: bool
    requires_senior_checker: bool  # case level: every credit-granting proposal on this case needs the senior checker
    bureau_outage_detected: bool
    triggers: tuple[PolicyRuleTrigger, ...]
    summary_vi: str

    @property
    def hard_block_codes(self) -> list[str]:
        return [t.code for t in self.triggers if t.severity == "HARD_BLOCK"]


def evaluate_case_policy(
    *,
    credit_amount: float | None,
    dsr: float | None,
    cba_active_overdue_max: float | None,
    bureau_unavailable: bool,
    credit_amount_threshold: float = 100_000.0,
    dsr_block_threshold: float = 60.0,
) -> PolicyEvaluation:
    """Case-level rules. `dsr` is in percent; `bureau_unavailable` means the Gold d02/d05 source (or a simulated outage),
    never a thin-file client (bureau_active_credits_count == 0 is data, not an outage)."""
    triggers: list[PolicyRuleTrigger] = []
    if cba_active_overdue_max is not None and cba_active_overdue_max > 0.0:
        triggers.append(PolicyRuleTrigger(
            "ACTIVE_OVERDUE_BLOCK", "HARD_BLOCK", "Đang có dư nợ quá hạn tại Bureau",
            f"Số tiền quá hạn lớn nhất trên hợp đồng Bureau A đang mở là {_vi_amount(cba_active_overdue_max)} (> 0).",
            "cba_active_overdue_max > 0"))
    if dsr is not None and dsr > dsr_block_threshold:
        triggers.append(PolicyRuleTrigger(
            "EXCESSIVE_DSR_BLOCK", "HARD_BLOCK", "Tỷ lệ trả nợ / thu nhập vượt trần",
            f"DSR {dsr:.2f}% vượt trần {dsr_block_threshold:.0f}%.".replace(".", ",", 1), f"dsr > {dsr_block_threshold:g}%"))
    if bureau_unavailable:
        triggers.append(PolicyRuleTrigger(
            "BUREAU_DATA_UNAVAILABLE", "HARD_BLOCK", "Mất nguồn dữ liệu Bureau",
            "Bảng Gold Bureau (d02 / d05) không sẵn sàng nên không xác minh được nợ quá hạn và tổng dư nợ.",
            "d02_bureau_summary và d05_bureau_a phải sẵn sàng"))
    if credit_amount is not None and credit_amount > credit_amount_threshold:
        triggers.append(PolicyRuleTrigger(
            "HIGH_CREDIT_AMOUNT_SENIOR", "SENIOR_ONLY", "Vượt hạn mức phê duyệt cấp 1",
            f"Số tiền đề nghị {_vi_amount(credit_amount)} vượt hạn mức {_vi_amount(credit_amount_threshold)} của Kiểm soát viên cấp 1.",
            f"credit_amount > {_vi_amount(credit_amount_threshold)}"))

    hard = [t for t in triggers if t.severity == "HARD_BLOCK"]
    senior = bool(triggers)  # any hard block or the amount limit
    if hard:
        summary = f"Chặn duyệt thẳng ({len(hard)} quy tắc); hồ sơ cần Kiểm soát viên cấp cao nếu đề xuất cho vay."
    elif senior:
        summary = "Không chặn duyệt thẳng; đề xuất cho vay cần Kiểm soát viên cấp cao xác nhận."
    else:
        summary = "Không kích hoạt quy tắc chính sách nào."
    return PolicyEvaluation(bool(hard), senior, bureau_unavailable, tuple(triggers), summary)


def requires_senior_checker_for_decision(
    policy: PolicyEvaluation, action: str, override_score: float | None, challenger_pd: float | None,
) -> tuple[bool, list[str]]:
    """(senior checker required, reason codes) for a CONFIRM of this Maker proposal.

    Only credit-granting proposals (APPROVE / OVERRIDE / ESCALATE) qualify: a low-side override (Wave 2B rule),
    an amount above the level-1 limit, or any hard guardrail on the case.
    """
    if action not in CREDIT_GRANTING_ACTIONS:
        return False, []
    reasons: list[str] = []
    if classify_override_direction(action, challenger_pd, override_score) == "LOW_SIDE_OVERRIDE":
        reasons.append("LOW_SIDE_OVERRIDE")
    reasons += [t.code for t in policy.triggers]
    return bool(reasons), reasons
