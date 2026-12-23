"""Model inference, dual-model comparison, exact TreeSHAP XAI, and What-If DSR simulation services."""

import hashlib
import hmac
import logging
import json
import math
import sqlite3
import threading
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import HTTPException

from credit_risk.api.config import APIConfig
from credit_risk.models.calibration import ProbabilityCalibrator
from credit_risk.api.repository import (
    AlreadyFinalizedError,
    AuditRepository,
    CaseDataRepository,
    DailyQuotaExceededError,
    ProposalPendingError,
    SourceUnavailableError,
    derive_decision_status,
    normalize_id,
    quota_window_utc,
    _build_model_score_detail,
    _calculate_fico_score,
    _clamp_pd,
    _classify_risk_and_recommendation,
)
from credit_risk.api import credit_history
from credit_risk.api import decision_package as dp
from credit_risk.api.policy_guardrails import APPROVAL_PD_MAX, DECLINE_PD_MIN
from credit_risk.api.policy_guardrails import PolicyEvaluation, evaluate_case_policy, requires_senior_checker_for_decision
from credit_risk.api.schemas import (
    CaseCreditHistoryResponse,
    CreditHistoryRecordItem,
    AnalystDecisionRecord,
    ApplicantDetail,
    ApplicantDetailW4,
    BenchmarkOverviewResponse,
    CaseDetailResponse,
    CaseListResponse,
    CreditReasonCode,
    CutoffSimulationResponse,
    OverrideGovernanceResponse,
    PolicyEvaluationSchema,
    PolicyRuleTriggerSchema,
    DSRSimulationRequest,
    DSRSimulationResponse,
    DualCaseDetailResponse,
    DualCaseListResponse,
    DualCaseSummary,
    DualModelScore,
    DualTreeSHAPResponse,
    GlobalFeatureGainItem,
    ModelScoreDetail,
    MonthlyCohortMetric,
    MonitoringStabilityOverview,
    PortfolioInsightsResponse,
    Recommendation,
    ReplayProvenance,
    RiskTier,
    SHAPFactor,
    StaffRosterResponse,
    QueueSummaryResponse,
    StaffWorkloadResponse,
    SubmitApprovalRequest,
    SubmitApprovalResponse,
    SubmitDecisionRequest,
    SubmitDecisionResponse,
    TreeSHAPFactor,
)
from credit_risk.models.dataset import (
    CATEGORICAL_COLUMNS_W4,
    WAVE4_ADDITIONAL_FEATURES,
    get_feature_metadata,
)


# ---------------------------------------------------------------------------
# 4-eyes (Maker-Checker) control
# ---------------------------------------------------------------------------


class DecisionNotFoundError(LookupError):
    """Maker proposal does not exist (HTTP 404)."""


class InvalidCheckerCredentialsError(PermissionError):
    """Checker id not in roster or token mismatch (HTTP 401 INVALID_CHECKER_CREDENTIALS)."""


class MakerCheckerViolationError(PermissionError):
    """Checker is the same person as the maker (HTTP 403 MAKER_CHECKER_VIOLATION)."""


class AlreadyApprovedError(RuntimeError):
    """Proposal already carries a checker verdict (HTTP 409 ALREADY_APPROVED)."""


# ---------------------------------------------------------------------------
# Comprehensive Feature Metadata Dictionary (Gold Wave 4 - 134 Features; the serving model uses a subset)
# ---------------------------------------------------------------------------

FEATURE_METADATA_W4: dict[str, dict[str, str]] = {
    # D03 Profile & Demographics
    "applicant_age": {
        "vi": "Tuổi Khách Hàng",
        "en": "Applicant Age",
        "group": "D03_PROFILE",
        "desc": "Độ tuổi của người nộp đơn vay. Khách hàng lớn tuổi thường có độ ổn định công việc và tài chính cao hơn.",
    },
    "gender": {
        "vi": "Giới Tính",
        "en": "Gender",
        "group": "D03_PROFILE",
        "desc": "Giới tính khai báo của người nộp hồ sơ vay.",
    },
    "education_level": {
        "vi": "Trình Độ Học Vấn",
        "en": "Education Level",
        "group": "D03_PROFILE",
        "desc": "Cấp bậc học vấn cao nhất đạt được, phản ánh tiềm năng thu nhập.",
    },
    "marital_status": {
        "vi": "Tình Trạng Hôn Nhân",
        "en": "Marital Status",
        "group": "D03_PROFILE",
        "desc": "Tình trạng gia đình hiện tại của người vay.",
    },
    "num_dependents": {
        "vi": "Số Người Phụ Thuộc",
        "en": "Number of Dependents",
        "group": "D03_PROFILE",
        "desc": "Số thành viên phụ thuộc tài chính trong hộ gia đình.",
    },
    "housing_type": {
        "vi": "Loại Hình Cư Trú",
        "en": "Housing Type",
        "group": "D03_PROFILE",
        "desc": "Tình trạng nhà ở (Sở hữu riêng, nhà thuê, ở cùng cha mẹ).",
    },
    "income_source_type": {
        "vi": "Nguồn Thu Nhập Chính",
        "en": "Income Source Type",
        "group": "D03_PROFILE",
        "desc": "Nguồn gốc tạo ra thu nhập (Hợp đồng lao động, tự doanh, hưu trí).",
    },
    "main_monthly_income": {
        "vi": "Thu Nhập Hàng Tháng",
        "en": "Main Monthly Income",
        "group": "D03_PROFILE",
        "desc": "Thu nhập khai báo hàng tháng (chưa xác minh).",
    },
    "employment_length": {
        "vi": "Thời Gian Làm Việc",
        "en": "Employment Length",
        "group": "D03_PROFILE",
        "desc": "Thâm niên công tác tại đơn vị hiện tại hoặc kinh nghiệm tích lũy.",
    },
    "requested_credit_amount": {
        "vi": "Hạn Mức Vay Đề Xuất",
        "en": "Requested Credit Amount",
        "group": "D03_PROFILE",
        "desc": "Số tiền vay vốn khách hàng đăng ký giải ngân ban đầu.",
    },
    "requested_annuity": {
        "vi": "Niên Kim Trả Góp Tháng",
        "en": "Requested Annuity",
        "group": "D03_PROFILE",
        "desc": "Khoản trả góp gốc và lãi dự kiến hàng tháng của khoản vay.",
    },
    "applications_past_30d": {
        "vi": "Số Đơn Vay 30 Ngày Qua",
        "en": "Applications in Past 30 Days",
        "group": "D03_PROFILE",
        "desc": "Tần suất nộp đơn vay vốn trong vòng 30 ngày gần nhất (tín hiệu rủi ro đói vốn).",
    },
    "debt_service_ratio": {
        "vi": "Tỷ Số Gánh Nặng Nợ (DSR)",
        "en": "Debt Service Ratio",
        "group": "D09_FINANCIAL_RATIOS",
        "desc": "Tỷ lệ nghĩa vụ trả góp hàng tháng so với thu nhập; ngưỡng 40%/60% chỉ dùng để minh họa.",
    },
    "credit_to_income_ratio": {
        "vi": "Tỷ Lệ Khoản Vay / Thu Nhập",
        "en": "Credit to Income Ratio",
        "group": "D09_FINANCIAL_RATIOS",
        "desc": "Tỷ lệ số tiền vay đề nghị so với thu nhập khai báo hàng tháng.",
    },
    # D05 Bureau A (Depth-1)
    "cba_active_overdue_max": {
        "vi": "Nợ Quá Hạn Bureau Cao Nhất",
        "en": "CBA Max Active Overdue",
        "group": "D05_BUREAU_A",
        "desc": "Số tiền nợ quá hạn cao nhất trên các hợp đồng tín dụng bureau đang hoạt động.",
    },
    "cba_active_total_amount_max": {
        "vi": "Hạn Mức Hợp Đồng Bureau Lớn Nhất",
        "en": "CBA Max Active Total Amount",
        "group": "D05_BUREAU_A",
        "desc": "Giá trị hạn mức tín dụng cao nhất đã được cấp bởi các tổ chức tín dụng khác.",
    },
    "cba_active_outstanding_max": {
        "vi": "Dư Nợ Bureau Đang Lưu Hành Lớn Nhất",
        "en": "CBA Max Active Outstanding",
        "group": "D05_BUREAU_A",
        "desc": "Dư nợ gốc thực tế còn lại cao nhất trên 1 hợp đồng tại bureau.",
    },
    "cba_record_count": {
        "vi": "Số Hợp Đồng Ghi Nhận Bureau",
        "en": "CBA Record Count",
        "group": "D05_BUREAU_A",
        "desc": "Tổng số lượng hợp đồng tín dụng trong lịch sử báo cáo của Trung tâm bureau.",
    },
    # D02 Bureau Summary
    "bureau_total_debt": {
        "vi": "Tổng Nghĩa Vụ Nợ Bureau",
        "en": "Bureau Total Debt",
        "group": "D02_BUREAU_SUMMARY",
        "desc": "Tổng dư nợ tín dụng tổng hợp trên toàn hệ thống ngân hàng.",
    },
    "bureau_active_credits_count": {
        "vi": "Số Khoản Vay Đang Hoạt Động",
        "en": "Bureau Active Credits Count",
        "group": "D02_BUREAU_SUMMARY",
        "desc": "Số hợp đồng vay vốn đang mở và chưa tất toán tại các tổ chức tín dụng.",
    },
    "bureau_queries_past_30d": {
        "vi": "Số Lượt Tra Cứu Bureau 30 Ngày",
        "en": "Bureau Queries Past 30 Days",
        "group": "D02_BUREAU_SUMMARY",
        "desc": "Số lần các tổ chức tín dụng tra cứu lịch sử khách hàng trong 30 ngày qua.",
    },
    # D01 Applprev (Home Credit History)
    "d01_applprev_record_count": {
        "vi": "Số Đơn Vay Home Credit Trước",
        "en": "Prior Applications Count",
        "group": "D01_APPLPREV",
        "desc": "Tổng số lượng hồ sơ khách hàng đã từng đăng ký vay tại Home Credit trong quá khứ.",
    },
    "d01_applprev_actualdpd_943P_max": {
        "vi": "Số Ngày Quá Hạn Lịch Sử Cao Nhất (DPD)",
        "en": "Prior Max Days Past Due",
        "group": "D01_APPLPREV",
        "desc": "Số ngày trễ hạn thanh toán kỷ lục từng ghi nhận tại các hợp đồng trước.",
    },
    "d01_applprev_credamount_590A_sum": {
        "vi": "Tổng Giá Trị Vay Trước Đây",
        "en": "Prior Total Credit Amount",
        "group": "D01_APPLPREV",
        "desc": "Tổng số tiền khách hàng đã từng vay và quản lý thành công tại Home Credit.",
    },
    # D08 Cashflow & Liquidity
    "has_debitcard": {
        "vi": "Sở Hữu Thẻ Ghi Nợ",
        "en": "Has Debit Card",
        "group": "D08_CASHFLOW_LIQUIDITY",
        "desc": "Khách hàng có tài khoản thanh toán / thẻ ghi nợ ngân hàng đang lưu hành.",
    },
    "has_deposit": {
        "vi": "Có Tiền Gửi Tiết Kiệm",
        "en": "Has Bank Deposit",
        "group": "D08_CASHFLOW_LIQUIDITY",
        "desc": "Khách hàng có số dư tiền gửi tiết kiệm, phản ánh năng lực dự phòng thanh khoản.",
    },
    "has_tax_records": {
        "vi": "Có Dữ Liệu Thuế Thu Nhập",
        "en": "Has Tax Records",
        "group": "D08_CASHFLOW_LIQUIDITY",
        "desc": "Khách hàng có mã số thuế cá nhân và lịch sử quyết toán thuế thu nhập hợp lệ.",
    },
    "tax_record_count": {
        "vi": "Số Lượt Khai Báo Thuế",
        "en": "Tax Records Count",
        "group": "D08_CASHFLOW_LIQUIDITY",
        "desc": "Số kỳ khai thuế được ghi nhận chính thức.",
    },
    # D07 Static App
    "static_rejected_applications_9m": {
        "vi": "Số Đơn Bị Từ Chối (9 Tháng)",
        "en": "Rejected Applications (Past 9 Months)",
        "group": "D07_STATIC_APP",
        "desc": "Số đơn vay bị hệ thống từ chối trong 9 tháng gần nhất.",
    },
    "static_same_phone_application_count": {
        "vi": "Số Đơn Dùng Chung Số Điện Thoại",
        "en": "Applications with Same Phone",
        "group": "D07_STATIC_APP",
        "desc": "Chỉ số phòng chống gian lận: Tần suất số điện thoại được nộp cho nhiều hồ sơ khác nhau.",
    },
    "static_same_mobile_person_count": {
        "vi": "Số Người Dùng Chung Số Di Động",
        "en": "Persons Sharing the Same Mobile",
        "group": "D07_STATIC_APP",
        "desc": "Chỉ số phòng chống gian lận: số người khác nhau khai cùng một số di động.",
    },
    "static_previous_rejected_credit_amount": {
        "vi": "Số Tiền Vay Bị Từ Chối Trước Đây",
        "en": "Previously Rejected Credit Amount",
        "group": "D07_STATIC_APP",
        "desc": "Số tiền của khoản vay từng bị từ chối trước thời điểm xét hồ sơ (đơn vị gốc).",
    },
    "static_previous_annuity_max": {
        "vi": "Khoản Trả Góp Kỳ Lớn Nhất Trước Đây",
        "en": "Max Previous Annuity",
        "group": "D07_STATIC_APP",
        "desc": "Khoản trả góp mỗi kỳ lớn nhất trong các khoản vay trước (đơn vị gốc).",
    },
    "static_historical_principal_debt_max": {
        "vi": "Dư Nợ Gốc Lịch Sử Lớn Nhất",
        "en": "Max Historical Principal Debt",
        "group": "D07_STATIC_APP",
        "desc": "Dư nợ gốc lớn nhất từng ghi nhận trước thời điểm xét hồ sơ (đơn vị gốc).",
    },
}

# Remaining Gold predictors (Gold W2-W4 SQL in src/credit_risk/gold/feature_wave*.py): (vi, en, group, desc).
_METADATA_ROWS: dict[str, tuple[str, str, str, str]] = {
    "has_d01_applprev_records": ("Có Lịch Sử Đơn Vay Nội Bộ", "Has Prior Internal Applications", "D01_APPLPREV",
                                 "Khách hàng từng nộp đơn vay tại đơn vị trước thời điểm xét hồ sơ."),
    # D02 Bureau summary
    "has_d02_bureau_records": ("Có Dữ Liệu Tra Cứu Bureau", "Has Bureau Query Records", "D02_BUREAU_SUMMARY",
                               "Có bản ghi tra cứu tín dụng tại Bureau trước thời điểm xét hồ sơ."),
    "bureau_current_debt": ("Dư Nợ Hiện Tại Bureau", "Bureau Current Debt", "D02_BUREAU_SUMMARY",
                            "Dư nợ hiện tại tổng hợp tại các tổ chức tín dụng theo Bureau (đơn vị gốc)."),
    "bureau_total_queries": ("Tổng Số Lượt Tra Cứu Bureau", "Bureau Total Queries", "D02_BUREAU_SUMMARY",
                             "Tổng số lần các tổ chức tín dụng tra cứu lịch sử của khách hàng."),
    "bureau_risk_score": ("Điểm Đánh Giá Rủi Ro Bureau", "Bureau Risk Assessment", "D02_BUREAU_SUMMARY",
                          "Điểm đánh giá rủi ro do Bureau cung cấp tại lần tra cứu."),
    # D03 Profile
    "has_d03_person_records": ("Có Hồ Sơ Nhân Thân", "Has Person Records", "D03_PROFILE",
                               "Hồ sơ có bản ghi thông tin nhân thân của người nộp đơn."),
    # D04 Bureau B
    "has_credit_bureau_b": ("Có Dữ Liệu Bureau (Nguồn B)", "Has Credit Bureau B Records", "D04_BUREAU_B",
                            "Có hợp đồng tín dụng báo cáo qua nguồn Bureau B trước thời điểm xét hồ sơ."),
    "cbb_record_count": ("Số Hợp Đồng Bureau (Nguồn B)", "Bureau B Record Count", "D04_BUREAU_B",
                         "Số hợp đồng tín dụng ghi nhận ở nguồn Bureau B."),
    "cbb_active_credit_amount_max": ("Số Tiền Vay Lớn Nhất — HĐ Bureau B Đang Mở", "Bureau B Max Active Credit Amount", "D04_BUREAU_B",
                                     "Số tiền vay lớn nhất trên các hợp đồng đang mở tại nguồn Bureau B (đơn vị gốc)."),
    "cbb_active_limit_observed_count": ("Số HĐ Bureau B Đang Mở Có Hạn Mức", "Bureau B Active Limit Observed Count", "D04_BUREAU_B",
                                        "Số hợp đồng đang mở tại Bureau B có ghi nhận hạn mức tín dụng."),
    "cbb_active_credit_limit_max": ("Hạn Mức Lớn Nhất — HĐ Bureau B Đang Mở", "Bureau B Max Active Credit Limit", "D04_BUREAU_B",
                                    "Hạn mức tín dụng lớn nhất trên các hợp đồng đang mở tại Bureau B."),
    "cbb_closed_credit_limit_max": ("Hạn Mức Lớn Nhất — HĐ Bureau B Đã Tất Toán", "Bureau B Max Closed Credit Limit", "D04_BUREAU_B",
                                    "Hạn mức tín dụng lớn nhất trên các hợp đồng đã tất toán tại Bureau B."),
    "cbb_outstanding_debt_max": ("Dư Nợ Lớn Nhất — Bureau B", "Bureau B Max Outstanding Debt", "D04_BUREAU_B",
                                 "Dư nợ lớn nhất ghi nhận trên một hợp đồng tại Bureau B."),
    "cbb_unpaid_debt_max": ("Nợ Quá Hạn Chưa Trả Lớn Nhất — Bureau B", "Bureau B Max Past-Due Debt", "D04_BUREAU_B",
                            "Giá trị nợ quá hạn chưa thanh toán lớn nhất trên một hợp đồng tại Bureau B."),
    "cbb_active_residual_amount_max": ("Số Tiền Còn Lại Lớn Nhất — HĐ Bureau B Đang Mở", "Bureau B Max Active Residual", "D04_BUREAU_B",
                                       "Số tiền còn phải trả lớn nhất trên hợp đồng đang mở tại Bureau B."),
    "cbb_active_guaranteed_residual_max": ("Số Dư Bảo Lãnh Còn Lại Lớn Nhất — Bureau B", "Bureau B Max Guaranteed Residual", "D04_BUREAU_B",
                                           "Số dư còn lại lớn nhất của các khoản bảo lãnh tại Bureau B."),
    "cbb_active_instalment_mean": ("Trả Góp Trung Bình — HĐ Bureau B Đang Mở", "Bureau B Mean Active Instalment", "D04_BUREAU_B",
                                   "Khoản trả góp trung bình mỗi kỳ trên các hợp đồng đang mở tại Bureau B."),
    "cbb_active_instalment_max": ("Trả Góp Lớn Nhất — HĐ Bureau B Đang Mở", "Bureau B Max Active Instalment", "D04_BUREAU_B",
                                  "Khoản trả góp lớn nhất mỗi kỳ trên các hợp đồng đang mở tại Bureau B."),
    "cbb_closed_secured_instalment_mean": ("Trả Góp Trung Bình — HĐ Có Bảo Đảm Đã Tất Toán (Bureau B)", "Bureau B Mean Closed Secured Instalment",
                                           "D04_BUREAU_B", "Khoản trả góp trung bình của hợp đồng có tài sản bảo đảm đã tất toán tại Bureau B."),
    "cbb_active_secured_total_amount_max": ("Giá Trị Lớn Nhất — HĐ Có Bảo Đảm Đang Mở (Bureau B)", "Bureau B Max Active Secured Amount",
                                            "D04_BUREAU_B", "Tổng giá trị lớn nhất của hợp đồng có tài sản bảo đảm đang mở tại Bureau B."),
    "cbb_closed_secured_total_amount_max": ("Giá Trị Lớn Nhất — HĐ Có Bảo Đảm Đã Tất Toán (Bureau B)", "Bureau B Max Closed Secured Amount",
                                            "D04_BUREAU_B", "Tổng giá trị lớn nhất của hợp đồng có tài sản bảo đảm đã tất toán tại Bureau B."),
    "cbb_active_overdue_amount_max": ("Nợ Quá Hạn Lớn Nhất — HĐ Bureau B Đang Mở", "Bureau B Max Active Overdue", "D04_BUREAU_B",
                                      "Số tiền quá hạn lớn nhất từng ghi nhận trên hợp đồng đang mở tại Bureau B."),
    "cbb_reported_credit_quantity_max": ("Số Khoản Tín Dụng Được Báo Cáo (Bureau B)", "Bureau B Reported Credit Quantity", "D04_BUREAU_B",
                                         "Số khoản tín dụng lớn nhất được Bureau B báo cáo cho khách hàng."),
    "cbb_reported_closed_credit_quantity_max": ("Số Khoản Tín Dụng Đã Đóng Được Báo Cáo (Bureau B)", "Bureau B Reported Closed Credit Quantity",
                                                "D04_BUREAU_B", "Số khoản tín dụng đã đóng lớn nhất được Bureau B báo cáo."),
    "cbb_contract_status_distinct_count": ("Số Trạng Thái Hợp Đồng Khác Nhau (Bureau B)", "Bureau B Distinct Contract Statuses", "D04_BUREAU_B",
                                           "Số loại trạng thái hợp đồng khác nhau tại Bureau B."),
    "cbb_active_credit_purpose_distinct_count": ("Số Mục Đích Vay Khác Nhau — HĐ Đang Mở (Bureau B)", "Bureau B Distinct Active Purposes",
                                                 "D04_BUREAU_B", "Số mục đích vay khác nhau trên các hợp đồng đang mở tại Bureau B."),
    # D05 Bureau A
    "has_credit_bureau_a": ("Có Dữ Liệu Bureau (Nguồn A)", "Has Credit Bureau A Records", "D05_BUREAU_A",
                            "Có hợp đồng tín dụng đang mở hoặc đã tất toán tại nguồn Bureau A trước thời điểm xét hồ sơ."),
    "cba_active_limit_observed_count": ("Số HĐ Bureau Đang Mở Có Hạn Mức", "Bureau A Active Limit Observed Count", "D05_BUREAU_A",
                                        "Số hợp đồng đang mở tại Bureau có ghi nhận hạn mức tín dụng."),
    "cba_closed_limit_observed_count": ("Số HĐ Bureau Đã Tất Toán Có Hạn Mức", "Bureau A Closed Limit Observed Count", "D05_BUREAU_A",
                                        "Số hợp đồng đã tất toán tại Bureau có ghi nhận hạn mức tín dụng."),
    "cba_active_credit_limit_max": ("Hạn Mức Lớn Nhất — HĐ Bureau Đang Mở", "Bureau A Max Active Credit Limit", "D05_BUREAU_A",
                                    "Hạn mức tín dụng lớn nhất trên các hợp đồng đang mở tại Bureau."),
    "cba_closed_credit_limit_max": ("Hạn Mức Lớn Nhất — HĐ Bureau Đã Tất Toán", "Bureau A Max Closed Credit Limit", "D05_BUREAU_A",
                                    "Hạn mức tín dụng lớn nhất trên các hợp đồng đã tất toán tại Bureau."),
    "cba_closed_total_amount_max": ("Giá Trị Hợp Đồng Lớn Nhất — HĐ Bureau Đã Tất Toán", "Bureau A Max Closed Total Amount", "D05_BUREAU_A",
                                    "Giá trị hợp đồng lớn nhất trong các hợp đồng đã tất toán tại Bureau."),
    "cba_closed_outstanding_max": ("Dư Nợ Ghi Nhận Lớn Nhất — HĐ Bureau Đã Tất Toán", "Bureau A Max Closed Outstanding", "D05_BUREAU_A",
                                   "Dư nợ ghi nhận lớn nhất trên các hợp đồng đã tất toán tại Bureau."),
    "cba_closed_overdue_max": ("Nợ Quá Hạn Lớn Nhất — HĐ Bureau Đã Tất Toán", "Bureau A Max Closed Overdue", "D05_BUREAU_A",
                               "Số tiền quá hạn lớn nhất từng ghi nhận trên hợp đồng đã tất toán tại Bureau."),
    "cba_active_monthly_instalment_mean": ("Trả Góp Tháng Trung Bình — HĐ Bureau Đang Mở", "Bureau A Mean Active Instalment", "D05_BUREAU_A",
                                           "Khoản trả góp tháng trung bình trên các hợp đồng đang mở tại Bureau."),
    "cba_active_monthly_instalment_max": ("Trả Góp Tháng Lớn Nhất — HĐ Bureau Đang Mở", "Bureau A Max Active Instalment", "D05_BUREAU_A",
                                          "Khoản trả góp tháng lớn nhất trên các hợp đồng đang mở tại Bureau."),
    "cba_closed_monthly_instalment_mean": ("Trả Góp Tháng Trung Bình — HĐ Bureau Đã Tất Toán", "Bureau A Mean Closed Instalment", "D05_BUREAU_A",
                                           "Khoản trả góp tháng trung bình trên các hợp đồng đã tất toán tại Bureau."),
    "cba_contract_status_distinct_count": ("Số Trạng Thái Khác Nhau — HĐ Bureau Đang Mở", "Bureau A Distinct Active Statuses", "D05_BUREAU_A",
                                           "Số loại trạng thái khác nhau của các hợp đồng đang mở tại Bureau."),
    "cba_closed_status_distinct_count": ("Số Trạng Thái Khác Nhau — HĐ Bureau Đã Tất Toán", "Bureau A Distinct Closed Statuses", "D05_BUREAU_A",
                                         "Số loại trạng thái khác nhau của các hợp đồng đã tất toán tại Bureau."),
    "cba_active_credit_purpose_distinct_count": ("Số Mục Đích Vay Khác Nhau — HĐ Bureau Đang Mở", "Bureau A Distinct Active Purposes",
                                                 "D05_BUREAU_A", "Số mục đích vay khác nhau trên các hợp đồng đang mở tại Bureau."),
    "cba_closed_credit_purpose_distinct_count": ("Số Mục Đích Vay Khác Nhau — HĐ Bureau Đã Tất Toán", "Bureau A Distinct Closed Purposes",
                                                 "D05_BUREAU_A", "Số mục đích vay khác nhau trên các hợp đồng đã tất toán tại Bureau."),
    # D06 Person (applicant and related contacts)
    "person_record_count": ("Số Bản Ghi Nhân Thân & Người Liên Hệ", "Person Record Count", "D06_PERSON",
                            "Số bản ghi thông tin người nộp đơn và người liên hệ trong hồ sơ."),
    "person_main_income_mean": ("Thu Nhập Khai Báo Trung Bình (Nhân Thân)", "Person Mean Declared Income", "D06_PERSON",
                                "Thu nhập khai báo trung bình trên các bản ghi nhân thân (chưa xác minh)."),
    "person_applicant_children_max": ("Số Con Khai Báo", "Declared Number of Children", "D06_PERSON",
                                      "Số con khai báo trong hồ sơ nhân thân (biến nhân khẩu học)."),
    "person_contact_role_nunique": ("Số Vai Trò Người Liên Hệ Khác Nhau", "Distinct Contact Roles", "D06_PERSON",
                                    "Số vai trò khác nhau của người liên hệ được khai báo."),
    "person_relationship_415_nunique": ("Số Quan Hệ Với Khách Hàng Khác Nhau", "Distinct Relationships to Client", "D06_PERSON",
                                        "Số loại quan hệ khác nhau giữa người liên hệ và khách hàng."),
    "person_education_nunique": ("Số Mức Học Vấn Khác Nhau Được Khai Báo", "Distinct Education Levels", "D06_PERSON",
                                 "Số mức học vấn khác nhau trên các bản ghi nhân thân (biến nhân khẩu học)."),
    "person_reference_contact_observed_count": ("Số Người Tham Chiếu Có Ghi Nhận", "Reference Contacts Observed", "D06_PERSON",
                                                "Số bản ghi có thông tin người tham chiếu."),
    "person_remitter_observed_count": ("Số Bản Ghi Người Chuyển Tiền", "Remitter Records Observed", "D06_PERSON",
                                       "Số bản ghi có thông tin người chuyển tiền."),
    "person_main_income_missing_ratio": ("Tỷ Lệ Bản Ghi Thiếu Thu Nhập", "Missing Income Ratio", "D06_PERSON",
                                         "Tỷ lệ bản ghi nhân thân không khai báo thu nhập."),
    # D07 Static application
    "static_card_type": ("Loại Thẻ", "Card Type", "D07_STATIC_APP", "Loại thẻ gắn với hồ sơ vay."),
    "static_credit_type": ("Loại Sản Phẩm Tín Dụng", "Credit Type", "D07_STATIC_APP", "Loại sản phẩm tín dụng của đơn vay."),
    "static_application_process_type": ("Hình Thức Nộp Hồ Sơ", "Application Process Type", "D07_STATIC_APP",
                                        "Hình thức tiếp nhận và điền hồ sơ vay."),
    "static_cross_sell_flag": ("Cờ Bán Chéo Sản Phẩm", "Cross-Sell Flag", "D07_STATIC_APP",
                               "Đơn vay phát sinh từ chào bán chéo sản phẩm."),
    "static_demographic_change_flag": ("Cờ Thông Tin Khai Báo Khớp Lần Trước", "Declared Data Matches Previous", "D07_STATIC_APP",
                                       "Thông tin khai báo có trùng khớp với lần nộp đơn trước hay không."),
    "static_employment_length_change_flag": ("Cờ Thâm Niên Làm Việc Khớp Lần Trước", "Employment Length Matches Previous", "D07_STATIC_APP",
                                             "Thâm niên làm việc khai báo có trùng khớp với lần nộp đơn trước hay không."),
    "static_same_email_application_count": ("Số Đơn Dùng Chung Email", "Applications with Same Email", "D07_STATIC_APP",
                                            "Chỉ số phòng chống gian lận: số đơn vay dùng cùng địa chỉ email."),
    "static_client_applications_30d": ("Số Đơn Của Khách Hàng 30 Ngày Qua", "Client Applications Past 30 Days", "D07_STATIC_APP",
                                       "Số đơn vay khách hàng đã nộp trong 30 ngày trước thời điểm xét hồ sơ."),
    "static_same_employer_applications_30d": ("Số Đơn Cùng Nơi Làm Việc 30 Ngày", "Same Employer Applications 30d", "D07_STATIC_APP",
                                              "Số đơn vay khai cùng nơi làm việc trong 30 ngày qua."),
    "static_same_employer_applications_7d": ("Số Đơn Cùng Nơi Làm Việc 7 Ngày", "Same Employer Applications 7d", "D07_STATIC_APP",
                                             "Số đơn vay khai cùng nơi làm việc trong 7 ngày qua."),
    "static_same_mobile_application_count": ("Số Đơn Dùng Chung Số Di Động", "Applications with Same Mobile", "D07_STATIC_APP",
                                             "Chỉ số phòng chống gian lận: số đơn vay dùng cùng số di động."),
    "static_home_phone_count": ("Số Đơn Dùng Chung Số Điện Thoại Bàn", "Home Phone Count", "D07_STATIC_APP",
                                "Số đơn vay khai cùng số điện thoại bàn."),
    # D08 Cashflow & liquidity
    "debitcard_record_count": ("Số Thẻ Ghi Nợ / Tài Khoản Thanh Toán", "Debit Card Count", "D08_CASHFLOW_LIQUIDITY",
                               "Số thẻ ghi nợ hoặc tài khoản thanh toán của khách hàng."),
    "debitcard_avg_balance_180d_mean": ("Số Dư Bình Quân 180 Ngày — Trung Bình", "Mean 180d Average Balance", "D08_CASHFLOW_LIQUIDITY",
                                        "Trung bình số dư bình quân 180 ngày trên các thẻ ghi nợ."),
    "debitcard_avg_balance_180d_max": ("Số Dư Bình Quân 180 Ngày — Cao Nhất", "Max 180d Average Balance", "D08_CASHFLOW_LIQUIDITY",
                                       "Số dư bình quân 180 ngày cao nhất trên các thẻ ghi nợ."),
    "debitcard_turnover_30d_mean": ("Doanh Số Giao Dịch 30 Ngày — Trung Bình", "Mean 30d Turnover", "D08_CASHFLOW_LIQUIDITY",
                                    "Doanh số giao dịch 30 ngày trung bình trên các thẻ ghi nợ."),
    "debitcard_turnover_30d_max": ("Doanh Số Giao Dịch 30 Ngày — Cao Nhất", "Max 30d Turnover", "D08_CASHFLOW_LIQUIDITY",
                                   "Doanh số giao dịch 30 ngày cao nhất trên các thẻ ghi nợ."),
    "debitcard_turnover_180d_mean": ("Doanh Số Giao Dịch 180 Ngày — Trung Bình", "Mean 180d Turnover", "D08_CASHFLOW_LIQUIDITY",
                                     "Doanh số giao dịch 180 ngày trung bình trên các thẻ ghi nợ."),
    "debitcard_turnover_180d_max": ("Doanh Số Giao Dịch 180 Ngày — Cao Nhất", "Max 180d Turnover", "D08_CASHFLOW_LIQUIDITY",
                                    "Doanh số giao dịch 180 ngày cao nhất trên các thẻ ghi nợ."),
    "deposit_record_count": ("Số Khoản Tiền Gửi", "Deposit Count", "D08_CASHFLOW_LIQUIDITY", "Số khoản tiền gửi của khách hàng."),
    "deposit_amount_sum": ("Tổng Số Tiền Gửi", "Total Deposit Amount", "D08_CASHFLOW_LIQUIDITY", "Tổng số tiền gửi (đơn vị gốc)."),
    "deposit_amount_max": ("Khoản Tiền Gửi Lớn Nhất", "Max Deposit Amount", "D08_CASHFLOW_LIQUIDITY", "Khoản tiền gửi lớn nhất (đơn vị gốc)."),
    "tax_employer_pmt_mean": ("Khoản Nộp Thuế Qua Đơn Vị Sử Dụng Lao Động — Trung Bình", "Mean Employer Tax Payment", "D08_CASHFLOW_LIQUIDITY",
                              "Biến thuế TIME_EXTINCT (độ phủ về 0% từ 10/2019): khoản thuế trung bình nộp qua đơn vị sử dụng lao động."),
    "tax_employer_pmt_max": ("Khoản Nộp Thuế Qua Đơn Vị Sử Dụng Lao Động — Cao Nhất", "Max Employer Tax Payment", "D08_CASHFLOW_LIQUIDITY",
                             "Biến thuế TIME_EXTINCT (độ phủ về 0% từ 10/2019): khoản thuế lớn nhất nộp qua đơn vị sử dụng lao động."),
    "tax_employer_distinct_count": ("Số Đơn Vị Sử Dụng Lao Động Khai Thuế", "Distinct Tax Employers", "D08_CASHFLOW_LIQUIDITY",
                                    "Biến thuế TIME_EXTINCT (độ phủ về 0% từ 10/2019): số đơn vị sử dụng lao động khác nhau trong dữ liệu thuế."),
    # D09 Financial ratios (feature_wave4.py:247-253)
    "ratio_overdue_to_credit_limit": ("Tỷ Lệ Nợ Quá Hạn / Hạn Mức (Bureau)", "Overdue to Credit Limit", "D09_FINANCIAL_RATIOS",
                                      "Nợ quá hạn lớn nhất so với hạn mức lớn nhất trên hợp đồng Bureau đang mở."),
    "ratio_total_debt_to_annual_income": ("Tỷ Lệ Tổng Nợ / Thu Nhập Năm Khai Báo", "Total Debt to Annual Income", "D09_FINANCIAL_RATIOS",
                                          "(Tổng nợ Bureau + số tiền vay đề nghị) so với 12 tháng thu nhập khai báo."),
    "ratio_annuity_to_monthly_income": ("Tỷ Lệ Trả Góp / Thu Nhập Tháng Khai Báo", "Annuity to Monthly Income", "D09_FINANCIAL_RATIOS",
                                        "Khoản trả góp đề nghị so với thu nhập khai báo hàng tháng."),
    "ratio_query_intensity_30d": ("Cường Độ Tra Cứu Bureau 30 Ngày", "Query Intensity 30d", "D09_FINANCIAL_RATIOS",
                                  "Tỷ trọng lượt tra cứu Bureau trong 30 ngày gần nhất trên tổng số lượt tra cứu."),
    "ratio_current_debt_to_total_debt": ("Tỷ Lệ Dư Nợ Hiện Tại / Tổng Nợ", "Current Debt to Total Debt", "D09_FINANCIAL_RATIOS",
                                         "Dư nợ hiện tại so với tổng nghĩa vụ nợ theo Bureau."),
    "ratio_avg_balance_to_annuity": ("Tỷ Lệ Số Dư Bình Quân / Trả Góp Tháng", "Average Balance to Annuity", "D09_FINANCIAL_RATIOS",
                                     "Số dư bình quân 180 ngày cao nhất so với khoản trả góp đề nghị."),
    "ratio_balance_to_current_debt": ("Tỷ Lệ Số Dư Bình Quân / Dư Nợ Hiện Tại", "Average Balance to Current Debt", "D09_FINANCIAL_RATIOS",
                                      "Số dư bình quân 180 ngày cao nhất so với dư nợ hiện tại theo Bureau."),
}

# D01 prior internal applications: 4 measures x 5 aggregations (feature_wave1.py).
_D01_MEASURES = {"annuity_853A": ("Trả Góp Tháng", "Annuity"), "credamount_590A": ("Số Tiền Vay", "Credit Amount"),
                 "currdebt_94A": ("Dư Nợ Hiện Tại", "Current Debt"), "actualdpd_943P": ("Số Ngày Quá Hạn (DPD)", "Actual DPD")}
_D01_AGGS = {"nonnull_count": ("Số Đơn Có Dữ Liệu", "Observed Count"), "sum": ("Tổng", "Sum"), "avg": ("Trung Bình", "Mean"),
             "min": ("Thấp Nhất", "Min"), "max": ("Cao Nhất", "Max")}
for _m, (_m_vi, _m_en) in _D01_MEASURES.items():
    for _a, (_a_vi, _a_en) in _D01_AGGS.items():
        _METADATA_ROWS.setdefault(f"d01_applprev_{_m}_{_a}", (
            f"{_m_vi} Đơn Vay Nội Bộ Trước — {_a_vi}", f"Prior {_m_en} {_a_en}", "D01_APPLPREV",
            f"{_a_vi} của {_m_vi.lower()} trên các đơn vay nội bộ trước thời điểm xét hồ sơ."))
for _name, (_vi, _en, _group, _desc) in _METADATA_ROWS.items():
    FEATURE_METADATA_W4.setdefault(_name, {"vi": _vi, "en": _en, "group": _group, "desc": _desc})

# ---------------------------------------------------------------------------
# Layer-1 credit reason codes (stable taxonomy; Wave 2 override dashboard refers to these codes)
# ---------------------------------------------------------------------------

# Governance list, separate from v5_sr11_7_clean.py: never a business reason to decline.
SENSITIVE_DEMOGRAPHIC_FEATURES = frozenset({
    "gender", "applicant_age", "marital_status", "num_dependents", "education_level", "income_source_type",
    "person_applicant_children_max", "person_education_nunique",
})
# Exactly DROPPED_TAX5 in src/credit_risk/models/v5_sr11_7_clean.py (TIME_EXTINCT, R-P0-01).
EXTINCT_TAX_FEATURES = frozenset({
    "has_tax_records", "tax_record_count", "tax_employer_pmt_mean", "tax_employer_pmt_max", "tax_employer_distinct_count",
})

REASON_CODE_LABEL_VI: dict[str, str] = {
    "OVERDUE_BUREAU": "Nợ quá hạn tại tổ chức tín dụng khác (Bureau)",
    "REJECTION_AND_INQUIRY_VELOCITY": "Tần suất nộp đơn, bị từ chối và tra cứu tín dụng gần đây",
    "DSR_AND_DEBT_BURDEN": "Gánh nặng nợ và nghĩa vụ trả góp so với thu nhập khai báo",
    "CREDIT_LIMIT_UTILIZATION": "Hạn mức và quy mô tín dụng tại tổ chức tín dụng khác",
    "LIQUIDITY_BUFFER": "Đệm thanh khoản (số dư tài khoản, thẻ ghi nợ, tiền gửi)",
    "INTERNAL_HISTORY_RISK": "Lịch sử vay và trả nợ nội bộ trước đây",
    "OTHER_CREDIT_SIGNALS": "Tín hiệu tín dụng và hồ sơ khác",
    "NO_ACTIVE_BUREAU_CONTRACT": "Không có hợp đồng Bureau đang mở",
    "NO_CLOSED_BUREAU_CONTRACT": "Không có hợp đồng Bureau đã tất toán",
    "NO_BUREAU_RECORD": "Không có dữ liệu tra cứu/dư nợ Bureau",
    "NO_INTERNAL_APPL_HISTORY": "Không có lịch sử nộp đơn nội bộ trước đây",
    "NO_DEPOSIT_OR_CARD_DATA": "Không có dữ liệu số dư tài khoản/thẻ ghi nợ",
    "MISSING_APPLICANT_INFO": "Thiếu thông tin khai báo hồ sơ",
}
NO_RECORD_CODES = frozenset(c for c in REASON_CODE_LABEL_VI if c.startswith(("NO_", "MISSING_")))

_REASON_GROUP_MEMBERS: dict[str, tuple[str, ...]] = {
    "OVERDUE_BUREAU": ("cba_active_overdue_max", "cba_closed_overdue_max", "cbb_active_overdue_amount_max", "cbb_unpaid_debt_max",
                       "ratio_overdue_to_credit_limit"),
    "REJECTION_AND_INQUIRY_VELOCITY": (
        "applications_past_30d", "static_client_applications_30d", "static_rejected_applications_9m", "static_previous_rejected_credit_amount",
        "bureau_total_queries", "bureau_queries_past_30d", "ratio_query_intensity_30d", "static_same_email_application_count",
        "static_same_phone_application_count", "static_same_mobile_application_count", "static_same_mobile_person_count",
        "static_same_employer_applications_30d", "static_same_employer_applications_7d"),
    "DSR_AND_DEBT_BURDEN": (
        "debt_service_ratio", "credit_to_income_ratio", "ratio_total_debt_to_annual_income", "ratio_annuity_to_monthly_income",
        "requested_credit_amount", "requested_annuity", "main_monthly_income", "person_main_income_mean", "bureau_total_debt",
        "bureau_current_debt", "ratio_current_debt_to_total_debt", "bureau_active_credits_count", "cbb_outstanding_debt_max",
        "cbb_active_residual_amount_max", "cbb_active_guaranteed_residual_max", "cbb_active_instalment_mean", "cbb_active_instalment_max",
        "cba_active_outstanding_max", "cba_active_monthly_instalment_mean", "cba_active_monthly_instalment_max"),
    "CREDIT_LIMIT_UTILIZATION": (
        "cba_active_credit_limit_max", "cba_closed_credit_limit_max", "cba_active_total_amount_max", "cba_closed_total_amount_max",
        "cba_closed_outstanding_max", "cba_closed_monthly_instalment_mean", "cba_active_limit_observed_count", "cba_closed_limit_observed_count",
        "cbb_active_credit_limit_max", "cbb_closed_credit_limit_max", "cbb_active_credit_amount_max", "cbb_active_limit_observed_count",
        "cbb_active_secured_total_amount_max", "cbb_closed_secured_total_amount_max", "cbb_closed_secured_instalment_mean"),
}
_REASON_GROUP_OF = {f: g for g, members in _REASON_GROUP_MEMBERS.items() for f in members}


# NaN of a ratio means its source is absent (feature_wave4.py:247-253), not a missing declaration.
_RATIO_NAN_CODE = {
    "ratio_avg_balance_to_annuity": "NO_DEPOSIT_OR_CARD_DATA",
    "ratio_balance_to_current_debt": "NO_DEPOSIT_OR_CARD_DATA",
    "ratio_overdue_to_credit_limit": "NO_ACTIVE_BUREAU_CONTRACT",
    "ratio_query_intensity_30d": "NO_BUREAU_RECORD",
    "ratio_current_debt_to_total_debt": "NO_BUREAU_RECORD",
}


def policy_flag_of(feature_name: str) -> str:
    if feature_name in SENSITIVE_DEMOGRAPHIC_FEATURES:
        return "SENSITIVE_DEMOGRAPHIC"
    return "EXTINCT_TAX" if feature_name in EXTINCT_TAX_FEATURES else "NONE"


def reason_code_of(feature_name: str, is_missing: bool) -> str:
    """Layer-1 code of a non-excluded feature: NaN maps by feature family (never one MISSING bucket), values by domain."""
    f = feature_name
    if is_missing:
        if f.startswith("cba_active_"):
            return "NO_ACTIVE_BUREAU_CONTRACT"
        if f.startswith("cba_closed_"):
            return "NO_CLOSED_BUREAU_CONTRACT"
        if f.startswith(("cba_", "cbb_", "bureau_")):
            return "NO_BUREAU_RECORD"
        if f.startswith(("d01_applprev_", "static_rejected_", "static_previous_", "static_historical_")):
            return "NO_INTERNAL_APPL_HISTORY"
        if f.startswith(("debitcard_", "deposit_")):
            return "NO_DEPOSIT_OR_CARD_DATA"
        return _RATIO_NAN_CODE.get(f, "MISSING_APPLICANT_INFO")
    if f in _REASON_GROUP_OF:
        return _REASON_GROUP_OF[f]
    if f.startswith(("debitcard_", "deposit_", "has_debitcard", "has_deposit", "ratio_avg_balance", "ratio_balance")):
        return "LIQUIDITY_BUFFER"
    if f.startswith(("d01_applprev_", "has_d01_")) or f in ("static_previous_annuity_max", "static_historical_principal_debt_max"):
        return "INTERNAL_HISTORY_RISK"
    return "OTHER_CREDIT_SIGNALS"


def _is_missing(value: Any) -> bool:
    return value is None or (not isinstance(value, str) and bool(pd.isna(value)))


def build_reason_codes(shap_by_feature: dict[str, float], raw_by_feature: dict[str, Any]) -> dict[str, Any]:
    """Layer 1 over the FULL SHAP vector: drop sensitive/extinct-tax features, sum log-odds per code (never a PD share)."""
    total_pos = sum(v for v in shap_by_feature.values() if v > 0)
    excluded_pos = sum(v for f, v in shap_by_feature.items() if v > 0 and policy_flag_of(f) != "NONE")
    share = round(excluded_pos / total_pos * 100.0, 2) if total_pos > 0 else 0.0

    groups: dict[str, list[tuple[str, float]]] = {}
    for f, v in shap_by_feature.items():
        if policy_flag_of(f) == "NONE":
            groups.setdefault(reason_code_of(f, _is_missing(raw_by_feature.get(f))), []).append((f, v))

    codes = []
    for code, members in groups.items():
        total = sum(v for _, v in members)
        if abs(total) < 1e-4:
            continue
        sign = 1.0 if total > 0 else -1.0
        top = sorted((m for m in members if m[1] * sign > 0), key=lambda m: m[1] * sign, reverse=True)[:3]
        codes.append(CreditReasonCode(
            code=code, label_vi=REASON_CODE_LABEL_VI[code], kind="NO_RECORD" if code in NO_RECORD_CODES else "CREDIT_BEHAVIOUR",
            shap_sum=round(total, 4), feature_count=len(members),
            contributing_features_vi=[_get_feature_metadata(f)["vi"] for f, _ in top],
        ))
    risk = sorted((c for c in codes if c.shap_sum > 0), key=lambda c: c.shap_sum, reverse=True)[:5]
    protective = sorted((c for c in codes if c.shap_sum < 0), key=lambda c: c.shap_sum)[:3]
    disclosure = (
        f"{share:.1f}% tổng đóng góp tăng rủi ro (log-odds SHAP) của mô hình cho hồ sơ này đến từ các biến nhân khẩu học "
        f"hoặc 5 biến thuế TIME_EXTINCT đã được loại khỏi mã lý do nghiệp vụ. Xem đầy đủ tại tab Chi tiết SHAP (kỹ thuật) "
        f"và đối chứng với biến thể nghiên cứu V5-SR11-7-Clean (đã bỏ 5 biến thuế)."
    )
    return {"reason_codes_risk": risk, "reason_codes_protective": protective,
            "excluded_risk_share_pct": share, "reason_code_disclosure_vi": disclosure}


# Vietnamese labels of the Gold feature domains (same wording as the frontend TreeSHAP domain labels).
DOMAIN_LABEL_VI: dict[str, str] = {
    "D01_APPLPREV": "Lịch sử đơn vay nội bộ",
    "D02_BUREAU_SUMMARY": "Tổng hợp Bureau",
    "D03_PROFILE": "Hồ sơ khai báo",
    "D04_BUREAU_B": "Bureau (nguồn B)",
    "D05_BUREAU_A": "Bureau (nguồn A)",
    "D06_PERSON": "Nhân thân & liên hệ",
    "D07_STATIC_APP": "Thông tin đơn vay",
    "D08_CASHFLOW_LIQUIDITY": "Dòng tiền & thanh khoản",
    "D09_FINANCIAL_RATIOS": "Tỷ số tài chính",
}


def _get_feature_metadata(feature_name: str) -> dict[str, str]:
    """Retrieve metadata for a feature name with automatic fallback."""
    if feature_name in FEATURE_METADATA_W4:
        return FEATURE_METADATA_W4[feature_name]
    clean_title = feature_name.replace("_", " ").title()
    return {
        "vi": clean_title,
        "en": clean_title,
        "group": "GENERAL",
        "desc": f"Đặc trưng định lượng hồ sơ: {feature_name}.",
    }


# ---------------------------------------------------------------------------
# Dual-Model Engine
# ---------------------------------------------------------------------------


def _adapt_benchmark_report(data: dict[str, Any]) -> dict[str, Any]:
    """Map the serving benchmark report (scripts/benchmark_web_prototype_b.py) onto the response fields."""
    metrics = data["metrics"]
    psi = data["score_psi"]["champion_a_vs_serving"]
    return {
        "protocol": data["protocol"],
        "validation_cases": data["validation_cases"],
        "champion_metrics": metrics["champion_a"],
        "challenger_metrics_clean": metrics["serving"],
        "challenger_metrics_parity": metrics.get("parity"),
        "score_psi": psi["psi"],
        "psi_status": psi["status"],
        "top_features": data.get("top_features", []),
        "monthly_auc": [
            {"month": m["month"], "rows": m["rows"], "defaults": m["defaults"],
             "auc_champion": m["auc_champion_a"], "auc_challenger": m["auc_serving"],
             "delta": round(m["auc_serving"] - m["auc_champion_a"], 4)}
            for m in data.get("monthly_auc", [])
        ],
    }


def _platt_params(cal: Any) -> dict[str, Any]:
    """Platt parameters from a flat calibrator file or {"calibrators": {"platt": ...}}; ValueError otherwise."""
    node = cal.get("calibrators", cal) if isinstance(cal, dict) else None
    platt = node.get("platt", node) if isinstance(node, dict) else None
    if (not isinstance(platt, dict) or platt.get("method") != "platt"
            or not all(isinstance(platt.get(k), (int, float)) for k in ("A", "B"))):
        raise ValueError("calibrator file does not hold a Platt calibrator")
    return platt


class DualModelEngine:
    """Manages simultaneous inference for Champion A (108 vars) and the serving Challenger."""

    def __init__(self, config: APIConfig) -> None:
        self.config = config
        self.champion_booster: lgb.Booster | None = None
        self.champion_predictors: list[str] = []
        self.champion_vocab: dict[str, list[str]] = {}

        self.challenger_booster: lgb.Booster | None = None
        self.challenger_predictors: list[str] = []
        self.challenger_vocab: dict[str, list[str]] = {}
        self.challenger_calibrator: ProbabilityCalibrator | None = None
        self.challenger_load_error: str | None = None

        self._load_models()
        self._load_calibrator()

    def _load_models(self) -> None:
        """Load LightGBM model strings and predictor manifests."""
        # 1. Champion A
        if self.config.champion_model_path.exists():
            c_str = self.config.champion_model_path.read_text(encoding="utf-8")
            self.champion_booster = lgb.Booster(model_str=c_str)
            if self.config.champion_prep_manifest_path.exists():
                with open(self.config.champion_prep_manifest_path, "r", encoding="utf-8") as f:
                    prep = json.load(f)
                self.champion_predictors = prep.get("predictors", [])
                self.champion_vocab = prep.get("categorical_vocabulary", {})

        # 2. Challenger (serving model)
        if self.config.challenger_model_path.exists():
            try:
                self._load_challenger()
                reason = self._challenger_mismatch()
            except (OSError, ValueError, TypeError, lgb.basic.LightGBMError) as exc:
                reason = f"artifact unreadable: {type(exc).__name__}: {exc}"
            if reason:  # lazy fail-closed: the app starts, every scoring route answers 503
                logging.getLogger(__name__).warning("Challenger unavailable: %s", reason)
                self.challenger_booster, self.challenger_predictors, self.challenger_vocab = None, [], {}
                self.challenger_load_error = reason

    def _load_challenger(self) -> None:
        """Read booster, feature list and vocabulary; raises on an unreadable or wrongly shaped artifact."""
        ch_str = self.config.challenger_model_path.read_text(encoding="utf-8")
        self.challenger_booster = lgb.Booster(model_str=ch_str)
        if self.config.challenger_feature_list_path.exists():
            with open(self.config.challenger_feature_list_path, "r", encoding="utf-8") as f:
                self.challenger_predictors = json.load(f)
        if hasattr(self.config, "challenger_vocab_path") and self.config.challenger_vocab_path.exists():
            try:
                with open(self.config.challenger_vocab_path, "r", encoding="utf-8") as f:
                    vocab = json.load(f)
            except ValueError as exc:
                raise ValueError(f"categorical vocabulary is not valid JSON: {exc}") from exc
            if not (isinstance(vocab, dict) and all(isinstance(v, list) for v in vocab.values())):
                raise ValueError("categorical vocabulary must be an object mapping each feature to a list")
            self.challenger_vocab = vocab
        elif self.challenger_booster.pandas_categorical:
            from credit_risk.models.dataset import get_feature_metadata
            meta = get_feature_metadata(wave=4)
            self.challenger_vocab = dict(
                zip(meta.categorical_columns, self.challenger_booster.pandas_categorical)
            )

    def _challenger_mismatch(self) -> str | None:
        """Why booster, feature list and vocabulary do not belong together; None when they do."""
        booster, predictors = self.challenger_booster, self.challenger_predictors
        if booster.feature_name() != predictors:
            return "feature list does not match the booster's feature names"
        if [self.challenger_vocab[p] for p in predictors if p in self.challenger_vocab] != (booster.pandas_categorical or []):
            return "categorical vocabulary does not match the booster's pandas_categorical"
        return None

    def _load_calibrator(self) -> None:
        """Fail-safe: a missing or unreadable calibrator JSON leaves the Challenger on raw probabilities."""
        path = getattr(self.config, "challenger_calibrator_params_path", None)
        try:
            if path is not None and Path(path).is_file():
                self.challenger_calibrator = ProbabilityCalibrator.load_json(path)
        except (OSError, ValueError, KeyError) as exc:
            logging.getLogger(__name__).warning("Calibrator at %s unreadable (%s); serving raw PD", path, exc)
            self.challenger_calibrator = None

    def _row_to_matrix(
        self,
        row: pd.Series,
        predictors: list[str],
        vocab: dict[str, list[str]],
    ) -> np.ndarray:
        """Convert a pandas row into a float32 numpy matrix matching model vocabulary."""
        matrix = np.zeros((1, len(predictors)), dtype=np.float32)
        for i, p in enumerate(predictors):
            if p not in row:
                matrix[0, i] = np.nan
                continue

            val = row[p]
            if p in vocab:
                cats = vocab[p]
                v_map = {cat: idx for idx, cat in enumerate(cats)}
                matrix[0, i] = v_map.get(val, -2) if pd.notna(val) else -1
            else:
                try:
                    matrix[0, i] = float(val) if pd.notna(val) else np.nan
                except (ValueError, TypeError):
                    matrix[0, i] = np.nan
        return matrix

    def predict_challenger_raw(self, feature_df: pd.DataFrame) -> float:
        """Raw (uncalibrated) Challenger probability of default."""
        if self.challenger_booster is None or not self.challenger_predictors or feature_df.empty:
            raise SourceUnavailableError("Challenger score source unavailable")
        row = feature_df.iloc[0]
        # An absent column is a broken source, never a silent NaN (R05 IR-1). A NULL value in a present column is data.
        missing = [p for p in self.challenger_predictors if p not in row.index]
        if missing:
            raise SourceUnavailableError(f"{len(missing)} predictor(s) absent from serving row: {missing[:5]}")
        matrix = self._row_to_matrix(row, self.challenger_predictors, self.challenger_vocab)
        return float(self.challenger_booster.predict(matrix)[0])

    def calibrate(self, raw_pd: float) -> float:
        """Calibrated PD in [1e-6, 1-1e-6]; identity when no calibrator is loaded."""
        if self.challenger_calibrator is None:
            return raw_pd
        return float(self.challenger_calibrator.predict_proba(np.array([raw_pd]))[0])

    def predict_challenger(self, feature_df: pd.DataFrame) -> float:
        """Serving Challenger PD: the calibrated probability (raw when no calibrator is available)."""
        return self.calibrate(self.predict_challenger_raw(feature_df))

    def predict_champion(self, feature_df: pd.DataFrame) -> float:
        """Predict Probability of Default (PD) using Champion A (108 legacy features)."""
        if self.champion_booster is None or not self.champion_predictors or feature_df.empty:
            raise SourceUnavailableError("Champion score source unavailable")
        row = feature_df.iloc[0]
        matrix = self._row_to_matrix(row, self.champion_predictors, self.champion_vocab)
        raw_pred = self.champion_booster.predict(matrix)[0]
        return float(raw_pred)

    def predict_dual(
        self, feature_df: pd.DataFrame, champion_pd: float | None = None
    ) -> DualModelScore:
        """Run simultaneous prediction and construct DualModelScore comparison.

        If champion_pd is provided (e.g. from validated offline predictions), it is used directly
        to avoid evaluating Champion A against Gold W4 features where 42 variables are absent.
        If champion_pd is omitted, Champion prediction is only permitted if feature_df contains
        all Champion predictors; otherwise, SourceUnavailableError is raised to fail closed.
        """
        if champion_pd is not None:
            c_pd = champion_pd
        elif self.champion_predictors and set(self.champion_predictors).issubset(feature_df.columns):
            c_pd = self.predict_champion(feature_df)
        else:
            raise SourceUnavailableError(
                "Champion legacy predictors unavailable in feature set; offline champion_pd required."
            )
        ch_raw_pd = self.predict_challenger_raw(feature_df)
        ch_cal_pd = self.calibrate(ch_raw_pd)

        c_detail = _build_model_score_detail(c_pd, raw_pd=c_pd)
        ch_detail = _build_model_score_detail(ch_cal_pd, raw_pd=ch_raw_pd, calibrated_pd=ch_cal_pd)

        score_delta = ch_detail.score - c_detail.score
        pd_delta = round(ch_detail.pd - c_detail.pd, 4)
        divergence = c_detail.recommendation != ch_detail.recommendation

        return DualModelScore(
            champion=c_detail,
            challenger=ch_detail,
            score_delta=score_delta,
            pd_delta=pd_delta,
            recommendation_divergence=divergence,
        )


# ---------------------------------------------------------------------------
# Exact TreeSHAP Explainer
# ---------------------------------------------------------------------------


class TreeSHAPExplainer:
    """Exact TreeSHAP local explainer for the serving Challenger."""

    def __init__(self, dual_engine: DualModelEngine) -> None:
        self.engine = dual_engine

    def explain(self, case_id: int, feature_df: pd.DataFrame, top_k: int = 8) -> DualTreeSHAPResponse:
        """Compute exact TreeSHAP feature contributions for a single applicant."""
        booster = self.engine.challenger_booster
        predictors = self.engine.challenger_predictors
        vocab = self.engine.challenger_vocab

        if booster is None or not predictors or feature_df.empty:
            raise SourceUnavailableError("TreeSHAP source unavailable")

        row = feature_df.iloc[0]
        matrix = self.engine._row_to_matrix(row, predictors, vocab)

        # Exact TreeSHAP in LightGBM returns (1, num_features + 1)
        contribs = booster.predict(matrix, pred_contrib=True)[0]
        base_log_odds = float(contribs[-1])
        feature_shap = contribs[:-1]

        # Layer 1 is computed on all predictors BEFORE the display cut below (factors[:20]).
        reason_layer = build_reason_codes({p: float(feature_shap[i]) for i, p in enumerate(predictors)}, {p: row.get(p) for p in predictors})

        factors: list[TreeSHAPFactor] = []
        for i, p in enumerate(predictors):
            shap_val = float(feature_shap[i])
            if abs(shap_val) < 1e-4:
                continue

            meta = _get_feature_metadata(p)
            raw_val = row.get(p)
            missing = _is_missing(raw_val)
            val_repr = "N/A" if missing else str(raw_val)

            factors.append(
                TreeSHAPFactor(
                    feature_name=p,
                    display_name_vi=meta["vi"],
                    display_name_en=meta["en"],
                    feature_value=val_repr,
                    shap_value=round(shap_val, 4),
                    direction="RISK_INCREASING" if shap_val > 0 else "RISK_DECREASING",
                    importance_rank=0,
                    domain_group=meta["group"],
                    description_vi=meta["desc"],
                    policy_flag=policy_flag_of(p),
                    is_missing_value=missing,
                )
            )

        # Sort all factors by absolute magnitude descending
        factors.sort(key=lambda x: abs(x.shap_value), reverse=True)
        for rank, f in enumerate(factors, start=1):
            f.importance_rank = rank

        increasing = [f for f in factors if f.direction == "RISK_INCREASING"][:top_k]
        decreasing = [f for f in factors if f.direction == "RISK_DECREASING"][:top_k]

        return DualTreeSHAPResponse(
            case_id=case_id,
            base_value=round(base_log_odds, 4),
            top_risk_increasing=increasing,
            top_risk_decreasing=decreasing,
            all_factors=factors[:20],
            **reason_layer,
        )


# ---------------------------------------------------------------------------
# What-If DSR Simulator
# ---------------------------------------------------------------------------


_DSR_STATUS_VI = {"SAFE": "an toàn", "CAUTION": "cảnh báo", "CRITICAL": "rủi ro cao"}
_TIER_VI = {"LOW": "rủi ro thấp", "MEDIUM": "rủi ro vừa", "HIGH": "rủi ro cao", "CRITICAL": "rủi ro rất cao"}


def _gold_round4(x: float) -> float:
    """ROUND(x, 4) as DuckDB computes the Gold ratios: half away from zero (Python round() differs on ties)."""
    scaled = abs(x) * 10_000.0
    whole = math.floor(scaled)
    return math.copysign(whole + (scaled - whole >= 0.5), x) / 10_000.0


def _apply_what_if_features(original_df: pd.DataFrame, p: float, annuity: float, income: float) -> pd.DataFrame:
    """Copy of the case row with amount / annuity / income and every ratio derived from them recomputed exactly as Gold does.

    debt_service_ratio uses the annuity alone (no other monthly debt), like Gold; NULLIF(x, 0) -> NaN, COALESCE(debt, 0).
    """
    sim_df = original_df.copy() if not original_df.empty else pd.DataFrame([{}])
    nan = float("nan")
    sim_df["requested_credit_amount"] = p
    sim_df["requested_annuity"] = annuity
    sim_df["main_monthly_income"] = income
    sim_df["debt_service_ratio"] = _gold_round4(annuity / income) if income > 0 else nan
    sim_df["credit_to_income_ratio"] = _gold_round4(p / income) if income > 0 else nan
    sim_df["ratio_annuity_to_monthly_income"] = annuity / income if income > 0 else nan
    debt = pd.to_numeric(sim_df.get("bureau_total_debt", pd.Series([nan] * len(sim_df))), errors="coerce").fillna(0.0)
    sim_df["ratio_total_debt_to_annual_income"] = (debt + p) / (income * 12.0) if income > 0 else nan
    if "debitcard_avg_balance_180d_max" in sim_df.columns:
        bal = pd.to_numeric(sim_df["debitcard_avg_balance_180d_max"], errors="coerce")
        if bal.notna().all() and annuity > 0:
            sim_df["ratio_avg_balance_to_annuity"] = bal / annuity
    return sim_df


class DSRSimulator:
    """Dynamic What-If DSR recalculation and re-scoring engine."""

    def __init__(self, dual_engine: DualModelEngine, safe_threshold: float = 40.0, caution_threshold: float = 60.0) -> None:
        self.engine = dual_engine
        if not 0 < safe_threshold < caution_threshold <= 100:
            raise ValueError("Invalid illustrative DSR thresholds")
        self.safe_threshold = safe_threshold
        self.caution_threshold = caution_threshold

    def simulate(
        self,
        request: DSRSimulationRequest,
        original_df: pd.DataFrame,
        original_pd: float,
    ) -> DSRSimulationResponse:
        """Simulate debt service ratio and project updated credit score under What-If scenario."""
        p = float(request.requested_credit_amount)
        n = int(request.term_months)
        annual_rate = float(request.annual_interest_rate)
        income = float(request.verified_monthly_income)
        other_debt = float(request.existing_monthly_debt)

        # 1. Monthly annuity: the given installment as-is (e.g. the case's own annuity), else the amortization formula
        if request.requested_annuity is not None:
            annuity = float(request.requested_annuity)
        else:
            r_month = annual_rate / 12.0
            if r_month > 0:
                annuity = p * (r_month * (1 + r_month) ** n) / ((1 + r_month) ** n - 1)
            else:
                annuity = p / n

        # 2. Displayed DSR includes other monthly debt; the model features below follow the Gold formulas instead
        total_monthly_obligation = annuity + other_debt
        dsr_ratio = (total_monthly_obligation / income) if income > 0 else 1.0
        dsr_pct = round(dsr_ratio * 100, 2)

        # 3. Status classification
        if dsr_pct <= self.safe_threshold:
            dsr_status = "SAFE"
        elif dsr_pct <= self.caution_threshold:
            dsr_status = "CAUTION"
        else:
            dsr_status = "CRITICAL"

        # 4. Re-derive every amount/income feature with the Gold formulas (feature_wave2.py:142-143, feature_wave4.py:248-252)
        sim_df = _apply_what_if_features(original_df, p, annuity, income)

        sim_pd = self.engine.predict_challenger(sim_df)

        orig_score = _calculate_fico_score(original_pd)
        sim_score = _calculate_fico_score(sim_pd)
        score_delta = sim_score - orig_score

        orig_tier, _ = _classify_risk_and_recommendation(original_pd)
        sim_tier, sim_rec = _classify_risk_and_recommendation(sim_pd)

        # Original data units; currency is not established by this source.
        p_raw_str = f"{p:,.0f}".replace(",", ".")
        annuity_raw_str = f"{annuity:,.0f}".replace(",", ".")
        term_text = (
            "giữ nguyên khoản trả góp gốc của hồ sơ"
            if request.requested_annuity is not None
            else f"trong {n} tháng (lãi suất giả định {annual_rate * 100:.1f}%/năm)"
        )
        summary_vi = (
            f"Kịch bản mô phỏng trên dữ liệu VALIDATION: Khoản vay {p_raw_str} đơn vị gốc (tiền tệ chưa xác định) {term_text}, "
            f"nghĩa vụ trả góp {annuity_raw_str} đơn vị gốc/tháng. "
            f"DSR mô phỏng {dsr_pct}% (mức tham khảo {self.safe_threshold:g}%/{self.caution_threshold:g}%, trạng thái: {_DSR_STATUS_VI[dsr_status]}). "
            f"Điểm tín dụng Challenger dự phóng: {sim_score} ({'+' if score_delta >= 0 else ''}{score_delta} điểm), "
            f"nhóm rủi ro: {_TIER_VI[sim_tier.value]}."
        )

        return DSRSimulationResponse(
            case_id=request.case_id,
            simulated_annuity=round(annuity, 2),
            simulated_dsr=dsr_pct,
            dsr_status=dsr_status,
            illustrative_safe_threshold=self.safe_threshold,
            illustrative_caution_threshold=self.caution_threshold,
            original_pd=round(original_pd, 4),
            simulated_pd=round(sim_pd, 4),
            original_score=orig_score,
            simulated_score=sim_score,
            score_delta=score_delta,
            original_tier=orig_tier,
            simulated_tier=sim_tier,
            simulated_recommendation=sim_rec,
            summary_vi=summary_vi,
        )


# ---------------------------------------------------------------------------
# Coordinating Business Service
# ---------------------------------------------------------------------------


class DecisionSupportService:
    """Coordinating business service for Decision Support API v1."""

    def __init__(self, config: APIConfig) -> None:
        self.config = config
        self.config.ensure_audit_dir()
        self.audit_repo = AuditRepository(self.config.audit_db_path)
        self.case_repo = CaseDataRepository(self.config, self.audit_repo)
        self.dual_engine = DualModelEngine(self.config)
        self.shap_explainer = TreeSHAPExplainer(self.dual_engine)
        self.dsr_simulator = DSRSimulator(self.dual_engine, config.dsr_safe_threshold_pct, config.dsr_caution_threshold_pct)
        self._case_eval_cache: dict[int, tuple[DualModelScore, DualTreeSHAPResponse]] = {}
        self._case_eval_cache_max_size: int = 256
        self._case_eval_lock = threading.Lock()  # endpoints run on a thread pool
        self._bundle_identity: dict[str, Any] | None = None  # DI-02 B3: hashed once per process

    def _replay_provenance(self) -> tuple[ReplayProvenance, ReplayProvenance]:
        """Read pinned metadata only; missing fields remain unavailable."""
        def read(path: Path) -> dict[str, Any]:
            try:
                with path.open("r", encoding="utf-8") as stream:
                    value = json.load(stream)
                return value if isinstance(value, dict) else {}
            except (OSError, ValueError, TypeError):
                return {}

        release = read(self.config.gold_release_w4_dir / "gold_release_manifest.json")
        champion = read(self.config.champion_manifest_path)
        training = read(self.config.challenger_training_config_path)
        candidate = read(self.config.candidate_manifest_path)
        release_id = release.get("gold_release_id")
        source = release.get("source_silver_release_id")
        dataset = source if source else None
        def relative_artifact(path: Path) -> str | None:
            try:
                return path.resolve().relative_to(self.config.root_dir.resolve()).as_posix()
            except ValueError:
                return None
        common = {"dataset_source": dataset, "release": release_id,
                  "pit_status": release.get("temporal_pit_status", "NOT_VERIFIED")}
        return (
            ReplayProvenance(**common, model_identity=champion.get("model_version"),
                             protocol=None,
                             model_status=champion.get("status", "UNAVAILABLE"),
                             artifact_ref=relative_artifact(self.config.champion_model_path) if champion else None),
            ReplayProvenance(**common, model_identity=candidate.get("candidate_id"),
                             protocol=training.get("protocol") or candidate.get("protocol"),
                             model_status="HISTORICAL_CANDIDATE" if candidate and training else "UNAVAILABLE",
                             artifact_ref=relative_artifact(self.config.challenger_model_path) if candidate else None),
        )

    def _attach_score_provenance(self, score: DualModelScore) -> DualModelScore:
        score.champion.provenance, score.challenger.provenance = self._replay_provenance()
        return score

    def _legacy_replay_provenance(self) -> ReplayProvenance:
        """Legacy week-010 replay has no evidenced VALIDATION split or Gold release."""
        try:
            source = self.config.features_parquet_path.resolve().relative_to(
                self.config.root_dir.resolve()
            ).as_posix()
        except ValueError:
            source = None
        champion = self._replay_provenance()[0]
        return ReplayProvenance(
            dataset_source=source, split="UNAVAILABLE", release=None,
            model_identity=champion.model_identity, protocol=None,
            model_status=champion.model_status, artifact_ref=source,
            pit_status="NOT_VERIFIED",
        )

    @property
    def explainer(self) -> Any:
        """Backward compatibility wrapper for legacy API endpoints."""
        class _LegacyWrapper:
            def __init__(self, engine: DualModelEngine):
                self.booster = engine.champion_booster
                self.predictors = engine.champion_predictors
        return _LegacyWrapper(self.dual_engine)

    def get_benchmark_overview(self) -> BenchmarkOverviewResponse:
        """Return only benchmark values supplied by the audited JSON report."""
        path = self.config.benchmark_report_json_path
        try:
            with path.open("r", encoding="utf-8") as report:
                data = json.load(report)
            data = _adapt_benchmark_report(data)
            champion = data["champion_metrics"]
            challenger = data["challenger_metrics_clean"]
            parity = data["challenger_metrics_parity"]
            protocol = str(data["protocol"])
            c_auc = float(champion["roc_auc"])
            ch_auc = float(challenger["roc_auc"])
            c_gini = float(champion["gini"])
            ch_gini = float(challenger["gini"])
            psi = float(data["score_psi"])
            sample_size = int(data["validation_cases"])
            if sample_size <= 0 or any(
                not math.isfinite(value)
                for value in (c_auc, ch_auc, c_gini, ch_gini, psi)
            ):
                raise ValueError("Invalid benchmark metrics")
            top_features = []
            for item in data.get("top_features", [])[:12]:
                name = str(item["feature"])
                meta = FEATURE_METADATA_W4.get(name, {})
                group = meta.get("group", "")
                top_features.append(GlobalFeatureGainItem(
                    feature_name=name,
                    display_name_vi=meta.get("vi", name),
                    domain_code=group[:3] if group.startswith("D0") else "GEN",
                    gain=float(item["gain"]),
                    split_count=int(item["split_count"]),
                ))
            cohorts = []
            for item in data.get("monthly_auc", []):
                rows = int(item["rows"])
                defaults = int(item["defaults"])
                if rows <= 0:
                    raise ValueError("Invalid monthly cohort")
                cohorts.append(MonthlyCohortMetric(
                    month=str(item["month"]),
                    rows=rows,
                    defaults=defaults,
                    default_rate_pct=round(defaults / rows * 100, 2),
                    auc_champion=float(item["auc_champion"]),
                    auc_challenger=float(item["auc_challenger"]),
                    auc_delta=float(item["delta"]),
                    provenance_status=protocol,
                ))
            return BenchmarkOverviewResponse(
                champion_roc_auc=c_auc,
                challenger_roc_auc=ch_auc,
                auc_delta=round(ch_auc - c_auc, 6),
                champion_gini=c_gini,
                challenger_gini=ch_gini,
                gini_delta=round(ch_gini - c_gini, 6),
                score_psi=psi,
                psi_status=str(data["psi_status"]),
                verdict="NOT_AUTHORIZED",
                protocol=protocol,
                champion_provenance=self._replay_provenance()[0],
                challenger_provenance=self._replay_provenance()[1],
                parity_b_challenger_roc_auc=float(parity["roc_auc"]) if parity else None,
                parity_b_protocol="sample_parity" if parity else None,
                validation_sample_size=sample_size,
                champion_predictors=len(self.dual_engine.champion_predictors) or None,
                challenger_predictors=len(self.dual_engine.challenger_predictors) or None,
                champion_ks=champion.get("ks_statistic"),
                challenger_ks=challenger.get("ks_statistic"),
                champion_brier=champion.get("brier_score"),
                challenger_brier=challenger.get("brier_score"),
                champion_pr_auc=champion.get("pr_auc"),
                challenger_pr_auc=challenger.get("pr_auc"),
                top_features=top_features,
                monthly_cohorts=cohorts,
            )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise SourceUnavailableError("Benchmark report unavailable or invalid") from exc

    def get_dual_cases(
        self,
        page: int = 1,
        page_size: int = 20,
        risk_tier: str | None = None,
        status: str | list[str] | None = None,
        search: str | None = None,
        divergence_only: bool = False,
        sort_by: str = "case_id_asc",
        champion_tier: str | None = None,
        current_username: str | None = None,
    ) -> DualCaseListResponse:
        """Retrieve paginated underwriting queue with dual-model scores."""
        total, cases = self.case_repo.list_dual_cases(
            page=page,
            page_size=page_size,
            risk_tier=risk_tier,
            status=status,
            search=search,
            divergence_only=divergence_only,
            sort_by=sort_by,
            champion_tier=champion_tier,
            current_username=current_username,
        )
        total_pages = (total + page_size - 1) // page_size if total > 0 else 1
        champion_prov, challenger_prov = self._replay_provenance()
        for case in cases:
            case.champion.provenance = champion_prov
            case.challenger.provenance = challenger_prov
        return DualCaseListResponse(
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            cases=cases,
        )

    def get_dual_case_detail(self, case_id: int) -> DualCaseDetailResponse | None:
        """Fetch full applicant details, dual score, TreeSHAP explanation, and audit trail."""
        # Fetch feature vector first (uses LRU cache in CaseDataRepository)
        df_row = self.case_repo.get_gold_feature_row(case_id)
        applicant = self.case_repo.get_dual_applicant_detail(case_id, df_row=df_row)
        if not applicant:
            return None

        with self._case_eval_lock:
            hit = self._case_eval_cache.get(case_id)
        if hit is not None:
            dual_score, shap_explanation = hit
        else:
            if df_row is not None and not df_row.empty:
                scores = self.case_repo.get_dual_case_scores(case_id)
                if scores is None or scores[0] is None:
                    raise SourceUnavailableError(f"Champion score unavailable for case {case_id}")
                champ_pd = scores[0]
                dual_score = self.dual_engine.predict_dual(df_row, champion_pd=champ_pd)
                shap_explanation = self.shap_explainer.explain(case_id, df_row)
            else:
                raise SourceUnavailableError("Gold VALIDATION feature row unavailable")
            with self._case_eval_lock:
                if case_id not in self._case_eval_cache and len(self._case_eval_cache) >= self._case_eval_cache_max_size:
                    del self._case_eval_cache[next(iter(self._case_eval_cache))]
                self._case_eval_cache[case_id] = (dual_score, shap_explanation)

        history = self.audit_repo.get_decisions_for_case(case_id)
        latest = history[0] if history else None
        policy = self._case_policy(applicant)
        senior, senior_reasons = (
            requires_senior_checker_for_decision(
                self._proposal_policy(latest, applicant), latest.action, latest.override_score, self._challenger_pd(case_id))
            if latest is not None else (False, [])
        )

        self._attach_score_provenance(dual_score)
        return DualCaseDetailResponse(
            policy_guardrails=PolicyEvaluationSchema(
                enforced=self.config.enforce_policy_guardrails,
                blocks_straight_approve=policy.blocks_straight_approve,
                requires_senior_checker=policy.requires_senior_checker,
                bureau_outage_detected=policy.bureau_outage_detected,
                triggers=[PolicyRuleTriggerSchema(**t.__dict__) for t in policy.triggers],
                summary_vi=policy.summary_vi,
                senior_checker_ids=list(self.config.senior_checker_ids),
                latest_proposal_requires_senior=senior,
                latest_proposal_senior_reasons=senior_reasons,
            ),
            applicant=applicant,
            dual_score=dual_score,
            shap_explanation=shap_explanation,
            decision_history=history,
            latest_decision=latest,
            decision_status=derive_decision_status(latest),
        )

    def simulate_dsr(self, request: DSRSimulationRequest) -> DSRSimulationResponse:
        """Execute What-If scenario DSR simulation for an applicant."""
        df_row = self.case_repo.get_gold_feature_row(request.case_id)
        if df_row is not None and not df_row.empty:
            original_pd = self.dual_engine.predict_challenger(df_row)
        else:
            raise SourceUnavailableError("Gold VALIDATION feature row unavailable")

        return self.dsr_simulator.simulate(request, df_row, original_pd)

    def get_cutoff_simulation(self) -> CutoffSimulationResponse:
        """Read-only retention-rate simulation, serving model vs Champion A (never changes the serving threshold)."""
        return self.case_repo.get_cutoff_simulation()

    def get_override_summary(self) -> OverrideGovernanceResponse:
        """Override governance dashboard (risk_manager): read-only over the SQLite audit log."""
        return self.case_repo.get_override_summary()

    def get_portfolio_insights(self) -> PortfolioInsightsResponse:
        """Retrieve aggregated portfolio analytics, spline forecast, dual-bar cashflow, and AI insights."""
        insights = self.case_repo.get_portfolio_insights()
        insights.champion_provenance, insights.challenger_provenance = self._replay_provenance()
        if insights.sample_case_score is not None:
            self._attach_score_provenance(insights.sample_case_score)
        return insights

    # -----------------------------------------------------------------------
    # Legacy Methods (Preserved for Backward Compatibility)
    # -----------------------------------------------------------------------

    def get_cases(
        self,
        page: int = 1,
        page_size: int = 20,
        risk_tier: str | None = None,
        status: str | None = None,
        search: str | None = None,
    ) -> CaseListResponse:
        """List paginated legacy case applications."""
        total, cases = self.case_repo.list_cases(
            page=page,
            page_size=page_size,
            risk_tier=risk_tier,
            status=status,
            search=search,
        )
        total_pages = (total + page_size - 1) // page_size if total > 0 else 1
        champion_provenance = self._legacy_replay_provenance()
        for case in cases:
            case.provenance = champion_provenance
        return CaseListResponse(
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            cases=cases,
        )

    def get_case_detail(self, case_id: int) -> CaseDetailResponse | None:
        """Get applicant details, live SHAP explanation, and decision audit trail (Legacy)."""
        applicant = self.case_repo.get_applicant_detail(case_id)
        if not applicant:
            return None
        applicant.provenance = self._legacy_replay_provenance()

        df_row = self.case_repo.get_feature_row_as_df(case_id)
        if df_row is None or df_row.empty:
            raise SourceUnavailableError("Legacy feature row unavailable")
        shap_resp = self.shap_explainer.explain(case_id, df_row)
        base_val = shap_resp.base_value
        factors: list[SHAPFactor] = [
            SHAPFactor(
                feature_name=f.feature_name,
                display_name=f.display_name_en,
                feature_value=str(f.feature_value) if f.feature_value is not None else None,
                shap_value=f.shap_value,
                direction=f.direction,
                importance_rank=f.importance_rank,
                description=f.description_vi,
            ) for f in shap_resp.all_factors
        ]

        history = self.audit_repo.get_decisions_for_case(case_id)
        latest = history[0] if history else None

        return CaseDetailResponse(
            applicant=applicant,
            base_value=base_val,
            shap_factors=factors[:8],
            decision_history=history,
            latest_decision=latest,
            decision_status=derive_decision_status(latest),
        )

    def _case_policy(self, applicant: ApplicantDetailW4 | None) -> PolicyEvaluation:
        """Policy guardrails of a case; an unknown case has no applicant data, so only a bureau outage can fire."""
        return evaluate_case_policy(
            credit_amount=applicant.credit_amount if applicant else None,
            dsr=applicant.dsr if applicant else None,
            cba_active_overdue_max=applicant.cba_active_overdue_max if applicant else None,
            bureau_unavailable=self.config.simulate_bureau_outage or not self.case_repo.has_bureau_sources(),
            credit_amount_threshold=self.config.senior_approval_credit_amount_threshold,
            dsr_block_threshold=self.config.guardrail_dsr_max_pct,
        )

    def _challenger_pd(self, case_id: int) -> float | None:
        """Same challenger_pd source as the Wave 2B override governance (tbl_dual_validation)."""
        scores = self.case_repo.get_dual_case_scores(case_id)
        return scores[1] if scores else None

    # ------------------------------------------------------------------------------------------------ DI-02 package
    def _proposed_policy(self, applicant: ApplicantDetailW4 | None, base: PolicyEvaluation, amount: float, dsr: float | None) -> PolicyEvaluation:
        """The unchanged Wave 3 rules on the proposed terms (amount, loan-only DSR); bureau inputs stay the original's."""
        return evaluate_case_policy(
            credit_amount=amount,
            dsr=dsr,
            cba_active_overdue_max=applicant.cba_active_overdue_max if applicant else None,
            bureau_unavailable=base.bureau_outage_detected,
            credit_amount_threshold=self.config.senior_approval_credit_amount_threshold,
            dsr_block_threshold=self.config.guardrail_dsr_max_pct,
        )

    def _proposal_policy(self, proposal: AnalystDecisionRecord, applicant: ApplicantDetailW4 | None = None) -> PolicyEvaluation:
        """B1: original case policy ∪ the proposed terms stored in the package (never read from the request)."""
        if applicant is None:
            applicant = self.case_repo.get_dual_applicant_detail(proposal.case_id)
        base = self._case_policy(applicant)
        content = proposal.package.content if proposal.package is not None else None
        if not content:
            return base
        terms = content["credit_terms"]
        return dp.merge_policies(base, self._proposed_policy(applicant, base, terms["proposed"]["amount"], terms["dsr_loan_only"]))

    def _bundle(self) -> dict[str, Any]:
        """B3: immutable bundle identity from the existing candidate manifest + calibrator JSON (no new manifest)."""
        if self._bundle_identity is None:
            manifest_path = Path(self.config.candidate_manifest_path)
            cal_path = Path(self.config.challenger_calibrator_params_path)
            try:
                manifest_bytes, cal_bytes = manifest_path.read_bytes(), cal_path.read_bytes()
                manifest, cal = json.loads(manifest_bytes), json.loads(cal_bytes)
                if not isinstance(manifest, dict):
                    raise ValueError("candidate manifest is not an object")
                platt = _platt_params(cal)
            except (OSError, ValueError, KeyError) as exc:
                raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc
            self._bundle_identity = {
                "serving_version": dp.SERVING_VERSION,
                "candidate_id": manifest.get("candidate_id"),
                "gold_release_id": manifest.get("gold_release_id"),
                "candidate_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "calibrator_params_sha256": hashlib.sha256(cal_bytes).hexdigest(),
                "calibrator": {"method": "platt", "A": platt["A"], "B": platt["B"]},
            }
        return self._bundle_identity

    def _build_package_body(self, case_id: int, request: SubmitDecisionRequest) -> tuple[dict[str, Any], PolicyEvaluation]:
        """Server-authoritative package body + the merged (original ∪ proposed) policy used by the submit guard."""
        pkg = request.package
        assert pkg is not None
        action = request.action.value
        applicant = self.case_repo.get_dual_applicant_detail(case_id)
        pd_c = self._challenger_pd(case_id)  # DI-01 CP0: C == offline == live, bit for bit
        if applicant is None or pd_c is None:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE")
        items = [i.model_dump() for i in pkg.verification]
        try:
            dp.validate_verification(items, action)
            terms = dp.build_credit_terms(
                {"amount": applicant.credit_amount, "annuity": applicant.annuity, "income": applicant.primary_income},
                pkg.proposed_terms.model_dump(),
                [c.model_dump() for c in pkg.conditions],
                pkg.deviation_reason,
            )
        except dp.PackageValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.code) from exc

        base = self._case_policy(applicant)
        proposed = self._proposed_policy(applicant, base, terms["proposed"]["amount"], terms["dsr_loan_only"])
        merged = dp.merge_policies(base, proposed)
        senior, senior_reasons = requires_senior_checker_for_decision(merged, action, request.override_score, pd_c)
        tier, rec = _classify_risk_and_recommendation(pd_c)
        bundle = self._bundle()

        annex = None
        if pkg.include_whatif_annex and terms["original"]["income"]:
            df_row = self.case_repo.get_gold_feature_row(case_id)
            if df_row is not None and not df_row.empty:
                sim = self.dsr_simulator.simulate(
                    DSRSimulationRequest(
                        case_id=case_id,
                        requested_credit_amount=terms["proposed"]["amount"],
                        term_months=terms["proposed"]["term_months"],
                        annual_interest_rate=terms["proposed"]["annual_rate_assumed"],
                        verified_monthly_income=terms["original"]["income"],
                        existing_monthly_debt=terms["proposed"]["existing_monthly_debt"] or 0.0,
                    ),
                    df_row,
                    pd_c,
                )
                annex = {
                    "label": dp.WHATIF_LABEL,
                    "simulated_pd": sim.simulated_pd,
                    "simulated_tier": sim.simulated_tier.value,
                    "simulated_score": sim.simulated_score,
                    "note_vi": "Phụ lục mô phỏng, không phải PD quyết định; PD quyết định là model_snapshot.pd.",
                }

        body = {
            "schema_version": dp.SCHEMA_VERSION,
            "data_context": dp.DATA_CONTEXT,
            "case_id": case_id,
            "maker_id": request.analyst_id,
            "model_snapshot": {
                "model_id": dp.MODEL_ID,
                "pd": pd_c,
                "pd_serialized": _clamp_pd(pd_c),
                "pd_source": "tbl_dual_validation.challenger_pd (C, DI-01 CP0)",
                "risk_tier": tier.value,
                "recommendation": rec.value,
                "calibrator": bundle["calibrator"],
            },
            "bundle_identity": {k: v for k, v in bundle.items() if k != "calibrator"},
            "policy_snapshot": {
                "enforce_policy_guardrails": self.config.enforce_policy_guardrails,
                "guardrail_version": dp.GUARDRAIL_VERSION,
                "thresholds": {
                    "approval_pd_max": APPROVAL_PD_MAX,
                    "decline_pd_min": DECLINE_PD_MIN,
                    "credit_amount_threshold": self.config.senior_approval_credit_amount_threshold,
                    "dsr_block_threshold": self.config.guardrail_dsr_max_pct,
                },
                "inputs_original": {
                    "credit_amount": dp.finite_or_none(applicant.credit_amount),
                    "dsr": dp.finite_or_none(applicant.dsr),
                    "cba_active_overdue_max": dp.finite_or_none(applicant.cba_active_overdue_max),
                    "bureau_unavailable": base.bureau_outage_detected,
                },
                "inputs_proposed": {"credit_amount": terms["proposed"]["amount"], "dsr": terms["dsr_loan_only"]},
                "triggers_original": [t.code for t in base.triggers],
                "triggers_proposed": [t.code for t in proposed.triggers],
                "hard_block_codes": merged.hard_block_codes,
                "blocks_straight_approve": merged.blocks_straight_approve,
                "requires_senior": senior,
                "senior_reasons": senior_reasons,
            },
            "verification": [{**i, "verified_by": request.analyst_id} for i in items],
            "credit_terms": terms,
            "whatif_annex": annex,
        }
        return body, merged

    def _authenticate_checker(self, checker_id: str, token: str | None) -> str:
        """Return the canonical roster id if the token matches; otherwise raise (no hint which part failed)."""
        for roster_id, secret in self.config.checker_secrets.items():
            if normalize_id(roster_id) == normalize_id(checker_id):
                if token is not None and hmac.compare_digest(token.encode(), secret.encode()):
                    return roster_id
                break
        raise InvalidCheckerCredentialsError(checker_id)

    def record_approval(
        self, decision_id: int, request: SubmitApprovalRequest, checker_token: str | None = None,
        session_checker_id: str | None = None,
    ) -> SubmitApprovalResponse:
        """Checker verdict on a stored maker proposal; maker identity comes from the DB, never the request.

        `session_checker_id` is the username of a checker already authenticated by a login session (no X-Checker-Token needed).
        """
        checker_id = session_checker_id or self._authenticate_checker(request.checker_id, checker_token)
        proposal = self.audit_repo.get_decision(decision_id)
        if proposal is None:
            raise DecisionNotFoundError(decision_id)
        if normalize_id(checker_id) == normalize_id(proposal.analyst_id):
            raise MakerCheckerViolationError(decision_id)
        # DI-02: the verdict is bound to the stored package version (B4: this proves the binding, not that it was read).
        if proposal.package_status == "INTEGRITY_MISMATCH":
            raise HTTPException(status_code=409, detail="PACKAGE_INTEGRITY")
        if proposal.package is not None:
            if request.package_sha256 != proposal.package.package_sha256:
                raise HTTPException(status_code=409, detail="PACKAGE_MISMATCH")
        elif self.config.require_decision_package and request.verdict == "CONFIRM":
            raise HTTPException(status_code=409, detail="PACKAGE_REQUIRED_FOR_CONFIRM")  # B2: a legacy proposal can only be rejected
        if self.config.enforce_policy_guardrails and request.verdict == "CONFIRM":
            policy = self._proposal_policy(proposal)
            senior, _ = requires_senior_checker_for_decision(
                policy, proposal.action, proposal.override_score, self._challenger_pd(proposal.case_id))
            if senior and normalize_id(checker_id) not in {normalize_id(c) for c in self.config.senior_checker_ids}:
                raise HTTPException(status_code=403, detail="SENIOR_CHECKER_REQUIRED")
        latest = self.audit_repo.get_decisions_for_case(proposal.case_id)[0]  # newest first; proposal exists
        if latest.decision_id != decision_id:
            raise HTTPException(status_code=409, detail="STALE_PROPOSAL")
        try:
            record = self.audit_repo.save_approval(
                decision_id, checker_id, request.verdict, request.notes,
                daily_limit=self.config.checker_daily_case_limit,
                window_utc=quota_window_utc(self.config.quota_timezone),
            )
        except sqlite3.IntegrityError as exc:
            raise AlreadyApprovedError(decision_id) from exc
        except DailyQuotaExceededError as exc:
            raise HTTPException(status_code=429, detail="DAILY_QUOTA_EXCEEDED") from exc
        proposal.approval = record
        return SubmitApprovalResponse(
            success=True, decision_status=derive_decision_status(proposal), record=record
        )

    def record_decision(
        self, case_id: int, request: SubmitDecisionRequest
    ) -> SubmitDecisionResponse:
        """Store analyst human-in-the-loop decision (DI-02: with its immutable decision package when one is sent)."""
        if request.package is None and self.config.require_decision_package:
            raise HTTPException(status_code=422, detail="PACKAGE_REQUIRED")
        package_body: dict[str, Any] | None = None
        if request.package is not None:
            package_body, policy = self._build_package_body(case_id, request)  # B1: original ∪ proposed
        elif self.config.enforce_policy_guardrails and request.action.value == "APPROVE":
            policy = self._case_policy(self.case_repo.get_dual_applicant_detail(case_id))
        else:
            policy = None
        if self.config.enforce_policy_guardrails and request.action.value == "APPROVE" and policy is not None:
            if policy.blocks_straight_approve:
                raise HTTPException(status_code=422, detail=f"POLICY_GUARDRAIL_BLOCKED:{','.join(policy.hard_block_codes)}")
        try:
            record = self.audit_repo.save_decision(
                case_id=case_id,
                action=request.action.value,
                reason_code=request.reason_code,
                analyst_id=request.analyst_id,
                notes=request.notes,
                override_score=request.override_score,
                reject_if_pending=True,
                reject_if_finalized=True,
                daily_limit=self.config.maker_daily_case_limit,
                window_utc=quota_window_utc(self.config.quota_timezone),
                package_body=package_body,
            )
        except ProposalPendingError as exc:
            raise HTTPException(status_code=409, detail="PROPOSAL_PENDING") from exc
        except AlreadyFinalizedError as exc:
            raise HTTPException(status_code=409, detail="ALREADY_FINALIZED") from exc
        except DailyQuotaExceededError as exc:
            raise HTTPException(status_code=429, detail="DAILY_QUOTA_EXCEEDED") from exc
        return SubmitDecisionResponse(
            success=True,
            decision_id=record.decision_id,
            message=f"Decision '{record.action}' recorded successfully for case {case_id}.",
            record=record,
        )

    def get_staff_roster(self) -> StaffRosterResponse:
        """Staff ids only; checker secrets never leave the server."""
        return StaffRosterResponse(makers=list(self.config.maker_roster), checkers=list(self.config.checker_secrets))

    def get_staff_workload(self, role: str, staff_id: str) -> StaffWorkloadResponse:
        """Today's case count (local quota day) against the role's daily limit."""
        window = quota_window_utc(self.config.quota_timezone)
        limit = self.config.maker_daily_case_limit if role == "maker" else self.config.checker_daily_case_limit
        count = self.audit_repo.count_staff_cases(role, staff_id, window)
        return StaffWorkloadResponse(
            staff_id=staff_id, role=role, timezone=self.config.quota_timezone,
            window_start_utc=window[0], window_end_utc=window[1], today_count=count, daily_limit=limit,
            remaining=max(0, limit - count), utilization_pct=round(100.0 * count / limit, 1) if limit else 100.0,
            quota_exceeded=count >= limit,
        )

    def get_case_credit_history(self, case_id: int) -> CaseCreditHistoryResponse | None:
        """PIT credit history of one VALIDATION case (None = not a VALIDATION case); available=False when the offline index is absent."""
        notes = {"snapshot_timing_note_vi": credit_history.SNAPSHOT_TIMING_NOTE_VI, "rule_signal_disclaimer_vi": credit_history.RULE_SIGNAL_DISCLAIMER_VI}
        store = credit_history.get_store(self.config.credit_history_path, self.config.credit_history_cases_path)
        if store is None:
            return CaseCreditHistoryResponse(case_id=case_id, available=False, **notes)
        hit = store.lookup(case_id)
        if hit is None:
            return None
        t0, records = hit
        shown = records[: credit_history.MAX_RECORDS]
        return CaseCreditHistoryResponse(
            case_id=case_id, available=True, date_decision=t0, returned_records=len(shown), truncated=len(records) > len(shown),
            records=[CreditHistoryRecordItem(**r) for r in shown], **credit_history.summarize(records), **notes,
        )

    def get_queue_summary(self, username: str, role: str) -> QueueSummaryResponse:
        """Desk KPIs for one logged-in user (identity comes from the session, never from the query)."""
        return QueueSummaryResponse(username=username, role=role, **self.case_repo.count_dual_queue(username))

    def get_monitoring_stability(self) -> MonitoringStabilityOverview:
        """Real CSI (TRAIN_FIT reference vs VALIDATION 2020-01..04) from the offline artifact; no fallback numbers."""
        try:
            data = json.loads(self.config.stability_report_path.read_text(encoding="utf-8"))
            if data.get("test_rows") != 0 or data.get("reference_split") != "TRAIN_FIT":
                raise ValueError("stability report is not a TRAIN_FIT -> VALIDATION report")
            overview = MonitoringStabilityOverview.model_validate(data)
            # Vietnamese names for the CSI table (Wave 3 Slice 3C); the artifact on disk is never rewritten.
            for f in overview.top_drifting_features:
                meta = FEATURE_METADATA_W4.get(f.get("feature", ""))
                f["display_name_vi"] = meta["vi"] if meta else None
                f["domain_vi"] = DOMAIN_LABEL_VI.get(meta["group"]) if meta else None
            return overview
        except (OSError, ValueError, TypeError) as exc:
            raise SourceUnavailableError("Stability report unavailable or invalid") from exc
