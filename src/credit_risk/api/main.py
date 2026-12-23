"""FastAPI application entry point for Credit Risk Decision Support API v1 & Legacy."""

import hashlib
from typing import Any, Literal
from fastapi import Cookie, FastAPI, Header, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware

from credit_risk.api import decision_package as dp
from credit_risk.api.auth import SESSION_COOKIE, SessionStore, SessionUser, presented_token, verify_login
from credit_risk.api.config import APIConfig
from credit_risk.api.schemas import (
    BenchmarkOverviewResponse,
    CaseCreditHistoryResponse,
    CaseDetailResponse,
    CaseListResponse,
    CutoffSimulationResponse,
    OverrideGovernanceResponse,
    DSRSimulationRequest,
    DSRSimulationResponse,
    DualCaseDetailResponse,
    DualCaseListResponse,
    AuthUser,
    LoginRequest,
    LoginResponse,
    MonitoringStabilityOverview,
    PortfolioInsightsResponse,
    StaffRosterResponse,
    QueueSummaryResponse,
    StaffWorkloadResponse,
    SubmitApprovalRequest,
    SubmitApprovalResponse,
    SubmitDecisionRequest,
    SubmitDecisionResponse,
)
from credit_risk.api.service import (
    AlreadyApprovedError,
    DecisionNotFoundError,
    DecisionSupportService,
    InvalidCheckerCredentialsError,
    MakerCheckerViolationError,
)
from credit_risk.api.repository import SourceUnavailableError


def create_app(config: APIConfig | None = None) -> FastAPI:
    """Application factory for Decision Support API."""
    cfg = config or APIConfig()
    service = DecisionSupportService(cfg)
    try:  # identity of the served model file; a missing file must not stop startup (routes answer 503 instead)
        challenger_digest = (
            hashlib.sha256(cfg.challenger_model_path.read_bytes()).hexdigest() if cfg.challenger_model_path.is_file() else None
        )
    except OSError:
        challenger_digest = None
    sessions = SessionStore(cfg.session_ttl_seconds)

    def session_for(authorization: str | None, cookie: str | None) -> SessionUser | None:
        """None when no session is presented; 401 INVALID_SESSION for an unknown / expired token."""
        token = presented_token(authorization, cookie)
        if token is None:
            return None
        user = sessions.get(token)
        if user is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="INVALID_SESSION")
        return user

    def require_role(authorization: str | None, cookie: str | None, role: str) -> SessionUser | None:
        """RBAC for the two write paths: session role must match; without a session only legacy mode (auth_required=False) passes."""
        user = session_for(authorization, cookie)
        if user is None:
            if cfg.auth_required:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="AUTH_REQUIRED")
            return None
        if user.role != role:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="ROLE_FORBIDDEN")
        return user

    def auth_user(user: SessionUser) -> AuthUser:
        limit = {"maker": cfg.maker_daily_case_limit, "checker": cfg.checker_daily_case_limit}.get(user.role)
        return AuthUser(username=user.username, display_name=user.display_name, role=user.role, daily_limit=limit)

    app = FastAPI(
        title="Credit Risk Decision Support API",
        description="FastAPI service for Dual-Model Underwriting Queue, TreeSHAP XAI, and What-If DSR Simulator.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # =======================================================================
    # API v1 Endpoints (Dual-Model Comparator, TreeSHAP & What-If DSR)
    # =======================================================================

    @app.post("/api/v1/auth/login", response_model=LoginResponse, tags=["Auth v1"])
    def v1_login(request: LoginRequest, response: Response) -> LoginResponse:
        """Password login; the session token travels only in an HttpOnly cookie (never in the JSON body)."""
        account = verify_login(cfg.demo_accounts, request.username, request.password)
        if account is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="INVALID_CREDENTIALS")
        token = sessions.create(account)
        response.set_cookie(SESSION_COOKIE, token, max_age=cfg.session_ttl_seconds, httponly=True, samesite="lax", path="/")
        return LoginResponse(user=auth_user(sessions.get(token)))

    @app.post("/api/v1/auth/logout", status_code=status.HTTP_204_NO_CONTENT, tags=["Auth v1"])
    def v1_logout(
        authorization: str | None = Header(default=None),
        cr_session: str | None = Cookie(default=None),
    ) -> Response:
        """Revoke the presented session (idempotent) and clear the cookie."""
        token = presented_token(authorization, cr_session)
        if token is not None:
            sessions.revoke(token)
        out = Response(status_code=status.HTTP_204_NO_CONTENT)
        out.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="lax")
        return out

    @app.get("/api/v1/auth/me", response_model=AuthUser, tags=["Auth v1"])
    def v1_me(
        authorization: str | None = Header(default=None),
        cr_session: str | None = Cookie(default=None),
    ) -> AuthUser:
        user = session_for(authorization, cr_session)
        if user is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="AUTH_REQUIRED")
        return auth_user(user)

    @app.get("/api/v1/health", tags=["System v1"])
    def v1_health_check() -> dict[str, Any]:
        """API liveness, dual-model status, and dataset connectivity probe."""
        champ_loaded = service.dual_engine.champion_booster is not None
        chal_loaded = service.dual_engine.challenger_booster is not None
        return {
            "status": "UP",
            "service": "credit-risk-decision-support",
            "models": {
                "champion": {
                    "loaded": champ_loaded,
                    "version": "champion_a_20261005T185700_73caf4be66_f35dce3fb93e",
                    "predictors_count": len(service.dual_engine.champion_predictors),
                },
                "challenger": {
                    "loaded": chal_loaded,
                    "version": dp.SERVING_VERSION,
                    "digest": challenger_digest,
                    "predictors_count": len(service.dual_engine.challenger_predictors),
                    "calibrated": service.dual_engine.challenger_calibrator is not None,
                    "calibrator_method": (
                        service.dual_engine.challenger_calibrator.method
                        if service.dual_engine.challenger_calibrator is not None else None
                    ),
                },
            },
            "database": {
                "gold_release": "GREL_20261118_foundation_w4_rev1",
                "validation_records": 226794,
                "audit_db_ready": True,
            },
        }

    @app.get("/api/v1/models/benchmark", response_model=BenchmarkOverviewResponse, tags=["Benchmark v1"])
    def v1_get_benchmark() -> BenchmarkOverviewResponse:
        """Retrieve audited head-to-head benchmark metrics between Champion A and Challenger V4."""
        try:
            return service.get_benchmark_overview()
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc

    @app.get("/api/v1/cases/dual", response_model=DualCaseListResponse, tags=["Applications v1"])
    @app.get("/api/v1/cases", response_model=DualCaseListResponse, tags=["Applications v1"])
    def v1_list_cases(
        page: int = Query(default=1, ge=1, description="Page number"),
        page_size: int = Query(default=20, ge=1, le=100, description="Items per page"),
        risk_tier: str | None = Query(default=None, description="Filter by Challenger risk tier: LOW, MEDIUM, HIGH, CRITICAL"),
        status: list[str] | None = Query(default=None, description="Filter by status (repeatable, OR-ed): PENDING, PENDING_APPROVAL, APPROVE, REJECT, OVERRIDE, ESCALATE, REJECTED_BY_CHECKER"),
        search: str | None = Query(default=None, description="Search by case_id"),
        divergence_only: bool = Query(default=False, description="Filter only cases where model recommendations diverge"),
        sort_by: Literal["case_id_asc", "pd_desc", "pd_asc", "amount_desc", "maker_priority", "checker_priority"] = Query(
            default="case_id_asc", description="Queue order; maker_priority puts the session Maker's own returned cases first"),
        champion_tier: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL", "ALL"] | None = Query(
            default=None, description="Filter by Champion A tier (Risk Migration Matrix drill-down)"),
        authorization: str | None = Header(default=None),
        cr_session: str | None = Cookie(default=None),
    ) -> DualCaseListResponse:
        """Query paginated dual-model credit application queue from 226k validation cases."""
        try:  # the session only personalises maker_priority; listing stays open as before (no 401 here)
            user = session_for(authorization, cr_session)
        except HTTPException:
            user = None
        return service.get_dual_cases(
            page=page,
            page_size=page_size,
            risk_tier=risk_tier,
            status=status,
            search=search,
            divergence_only=divergence_only,
            sort_by=sort_by,
            champion_tier=champion_tier,
            current_username=user.username if user else None,
        )

    # Registered before /cases/{case_id} (int) so "queue-summary" is not parsed as a case id.
    @app.get("/api/v1/cases/queue-summary", response_model=QueueSummaryResponse, tags=["Applications v1"])
    def v1_queue_summary(
        authorization: str | None = Header(default=None),
        cr_session: str | None = Cookie(default=None),
    ) -> QueueSummaryResponse:
        """Desk KPIs for the session user: pending / returned to me / awaiting 4-eyes / decided."""
        user = session_for(authorization, cr_session)
        if user is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="AUTH_REQUIRED")
        try:
            return service.get_queue_summary(user.username, user.role)
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc

    @app.get("/api/v1/cases/{case_id}/credit-history", response_model=CaseCreditHistoryResponse, tags=["Applications v1"])
    def v1_case_credit_history(
        case_id: int,
        authorization: str | None = Header(default=None),
        cr_session: str | None = Cookie(default=None),
    ) -> CaseCreditHistoryResponse:
        """All PIT records (< T0) of a VALIDATION case in underwriting priority order + reference rule signals (never added to the PD)."""
        if session_for(authorization, cr_session) is None and cfg.auth_required:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="AUTH_REQUIRED")
        result = service.get_case_credit_history(case_id)
        if result is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Case '{case_id}' is not a VALIDATION case.")
        return result

    @app.get("/api/v1/cases/dual/{case_id}", response_model=DualCaseDetailResponse, tags=["Applications v1"])
    @app.get("/api/v1/cases/{case_id}", response_model=DualCaseDetailResponse, tags=["Applications v1"])
    def v1_get_case(case_id: int) -> DualCaseDetailResponse:
        """Get full applicant attributes (Gold Wave 4), dual-model score, TreeSHAP, and audit history."""
        try:
            case_data = service.get_dual_case_detail(case_id)
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc
        if not case_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Application case '{case_id}' was not found in validation feature stores.",
            )
        return case_data

    @app.post("/api/v1/simulate/dsr", response_model=DSRSimulationResponse, tags=["Simulation v1"])
    def v1_simulate_dsr(request: DSRSimulationRequest) -> DSRSimulationResponse:
        """Run interactive What-If scenario simulation: adjust loan amount, term, interest, and income."""
        # Verify case exists
        try:
            case_data = service.get_dual_case_detail(request.case_id)
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc
        if not case_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cannot simulate: case '{request.case_id}' not found.",
            )
        try:
            return service.simulate_dsr(request)
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc

    @app.post("/api/v1/cases/{case_id}/decision", response_model=SubmitDecisionResponse, tags=["Decisions v1"])
    def v1_submit_decision(
        case_id: int, request: SubmitDecisionRequest,
        authorization: str | None = Header(default=None),
        cr_session: str | None = Cookie(default=None),
    ) -> SubmitDecisionResponse:
        """Submit analyst human-in-the-loop review decision into immutable audit trail."""
        user = require_role(authorization, cr_session, "maker")
        if user is not None:  # the session identity is authoritative: a body analyst_id cannot dodge the maker quota
            request = request.model_copy(update={"analyst_id": user.username})
        try:
            case_data = service.get_dual_case_detail(case_id)
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc
        if not case_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cannot submit decision: case '{case_id}' not found.",
            )
        return service.record_decision(case_id, request)

    @app.post(
        "/api/v1/decisions/{decision_id}/approval",
        response_model=SubmitApprovalResponse,
        tags=["Decisions v1"],
    )
    def v1_submit_approval(
        decision_id: int,
        request: SubmitApprovalRequest,
        x_checker_token: str | None = Header(default=None, alias="X-Checker-Token"),
        authorization: str | None = Header(default=None),
        cr_session: str | None = Cookie(default=None),
    ) -> SubmitApprovalResponse:
        """Checker signs (CONFIRM/REJECT) a maker proposal; maker and checker must differ (4-eyes)."""
        user = require_role(authorization, cr_session, "checker")
        if user is not None:
            request = request.model_copy(update={"checker_id": user.username})
        try:
            return service.record_approval(decision_id, request, x_checker_token, session_checker_id=user.username if user else None)
        except InvalidCheckerCredentialsError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="INVALID_CHECKER_CREDENTIALS"
            ) from exc
        except DecisionNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Decision '{decision_id}' not found.",
            ) from exc
        except MakerCheckerViolationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="MAKER_CHECKER_VIOLATION"
            ) from exc
        except AlreadyApprovedError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail="ALREADY_APPROVED"
            ) from exc

    @app.get("/api/v1/staff/roster", response_model=StaffRosterResponse, tags=["Staff v1"])
    def v1_staff_roster() -> StaffRosterResponse:
        """Maker and checker ids for the role switcher; tokens are never returned."""
        return service.get_staff_roster()

    @app.get("/api/v1/staff/workload", response_model=StaffWorkloadResponse, tags=["Staff v1"])
    def v1_staff_workload(
        role: Literal["maker", "checker"] = Query(..., description="maker or checker"),
        staff_id: str = Query(..., min_length=2, max_length=100),
    ) -> StaffWorkloadResponse:
        """Read-only per-staff case count for the current quota day (safe on legacy DBs)."""
        return service.get_staff_workload(role, staff_id)

    @app.get("/api/v1/monitoring/stability", response_model=MonitoringStabilityOverview, tags=["Monitoring v1"])
    def v1_get_monitoring_stability() -> MonitoringStabilityOverview:
        """Retrieve population and characteristic stability metrics (PSI/CSI)."""
        try:
            return service.get_monitoring_stability()
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc

    @app.get("/api/v1/analytics/portfolio-insights", response_model=PortfolioInsightsResponse, tags=["Analytics v1"])
    def v1_get_portfolio_insights() -> PortfolioInsightsResponse:
        """Retrieve aggregated portfolio analytics, spline forecast, dual-bar cashflow, and AI insights."""
        try:
            return service.get_portfolio_insights()
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc

    @app.get("/api/v1/analytics/cutoff-simulation", response_model=CutoffSimulationResponse, tags=["Analytics v1"])
    def v1_get_cutoff_simulation(
        authorization: str | None = Header(default=None),
        cr_session: str | None = Cookie(default=None),
    ) -> CutoffSimulationResponse:
        """Model-risk view (Line 2): read-only retention-rate simulation, serving model vs Champion A on 01-03/2020."""
        require_role(authorization, cr_session, "risk_manager")
        try:
            return service.get_cutoff_simulation()
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc

    @app.get("/api/v1/analytics/override-summary", response_model=OverrideGovernanceResponse, tags=["Analytics v1"])
    def v1_get_override_summary(
        authorization: str | None = Header(default=None),
        cr_session: str | None = Cookie(default=None),
    ) -> OverrideGovernanceResponse:
        """Override governance (Line 2): low/high-side overrides from the local audit log, read-only."""
        require_role(authorization, cr_session, "risk_manager")
        try:
            return service.get_override_summary()
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc

    # =======================================================================
    # Legacy Endpoints (Preserved for Backward Compatibility)
    # =======================================================================

    @app.get("/api/health", tags=["System Legacy"])
    def health_check() -> dict[str, str]:
        """API liveness and model status probe (Legacy)."""
        return {
            "status": "UP",
            "service": "credit-risk-decision-support",
            "model_status": "CHAMPION_LOADED" if service.explainer.booster is not None else "STANDBY",
            "model_version": "champion_a_20261005T185700_73caf4be66_f35dce3fb93e",
        }

    @app.get("/api/cases", response_model=CaseListResponse, tags=["Applications Legacy"])
    def list_cases(
        page: int = Query(default=1, ge=1, description="Page number"),
        page_size: int = Query(default=20, ge=1, le=100, description="Items per page"),
        risk_tier: str | None = Query(default=None, description="Filter by risk tier: LOW, MEDIUM, HIGH, CRITICAL"),
        status: str | None = Query(default=None, description="Filter by status: PENDING, APPROVE, REJECT, OVERRIDE, ESCALATE"),
        search: str | None = Query(default=None, description="Search by case_id"),
    ) -> CaseListResponse:
        """Query paginated credit application cases (Legacy)."""
        return service.get_cases(
            page=page,
            page_size=page_size,
            risk_tier=risk_tier,
            status=status,
            search=search,
        )

    @app.get("/api/cases/{case_id}", response_model=CaseDetailResponse, tags=["Applications Legacy"])
    def get_case(case_id: int) -> CaseDetailResponse:
        """Get applicant profile, local SHAP explanation factors, and decision history (Legacy)."""
        try:
            case_data = service.get_case_detail(case_id)
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc
        if not case_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Application case '{case_id}' was not found in active feature stores.",
            )
        return case_data

    @app.post("/api/cases/{case_id}/decision", response_model=SubmitDecisionResponse, tags=["Decisions Legacy"])
    def submit_decision(
        case_id: int, request: SubmitDecisionRequest,
        authorization: str | None = Header(default=None),
        cr_session: str | None = Cookie(default=None),
    ) -> SubmitDecisionResponse:
        """Submit analyst human-in-the-loop review decision (Legacy)."""
        user = require_role(authorization, cr_session, "maker")
        if cfg.require_decision_package:  # DI-02: the legacy route must not become a package-less bypass
            raise HTTPException(status_code=422, detail="PACKAGE_REQUIRED")
        if user is not None:
            request = request.model_copy(update={"analyst_id": user.username})
        try:
            case_data = service.get_case_detail(case_id)
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc
        if not case_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Cannot submit decision: case '{case_id}' not found.",
            )
        return service.record_decision(case_id, request)

    @app.get("/api/monitoring/stability", response_model=MonitoringStabilityOverview, tags=["Monitoring Legacy"])
    def get_monitoring_stability() -> MonitoringStabilityOverview:
        """Retrieve population and characteristic stability metrics (Legacy)."""
        try:
            return service.get_monitoring_stability()
        except SourceUnavailableError as exc:
            raise HTTPException(status_code=503, detail="SOURCE_UNAVAILABLE") from exc

    @app.get("/api/model/info", tags=["Monitoring Legacy"])
    def get_model_info() -> dict[str, Any]:
        """Model provenance, champion metrics, and architecture specifications (Legacy)."""
        benchmark = service.get_benchmark_overview()
        provenance = service._replay_provenance()[0]
        return {
            "model_version": provenance.model_identity,
            "algorithm": "LightGBM GBDT (binary:sigmoid)",
            "predictors_count": len(service.explainer.predictors),
            "performance": {
                "validation_roc_auc": benchmark.champion_roc_auc,
                "validation_gini": benchmark.champion_gini,
                "validation_brier": benchmark.champion_brier,
            },
            "provenance": provenance.model_dump(),
            "status": "HISTORICAL_VALIDATION_REPLAY",
        }

    return app


app = create_app()
