"""Data access and audit storage repositories."""

import json
import logging
import math
import sqlite3
import threading
import unicodedata
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

from credit_risk.api import decision_package as dp
from credit_risk.api.config import APIConfig
from credit_risk.api.policy_guardrails import APPROVAL_PD_MAX, DECLINE_PD_MIN, classify_override_direction  # noqa: F401 (re-export, Wave 2B)
from credit_risk.models.calibration import ProbabilityCalibrator
from credit_risk.api.schemas import (
    AlertItem,
    AnalystDecisionRecord,
    ApplicantDetail,
    ApplicantDetailW4,
    CaseSummary,
    DecileCalibrationPoint,
    DecisionApprovalRecord,
    DecisionPackageRecord,
    DecisionStatus,
    DualBarPeriod,
    DualCaseSummary,
    DualModelScore,
    HeatmapDay,
    MigrationCell,
    ModelScoreDetail,
    NoticedInsight,
    OverrideGovernanceResponse,
    OverrideReasonCount,
    OverrideMakerStat,
    OverrideRecentItem,
    PortfolioInsightsResponse,
    CutoffGridPoint,
    CutoffSimulationResponse,
    MonthlyLossPoint,
    Recommendation,
    RiskAnalyticsBucket,
    RiskTier,
    RiskTierBreakdown,
    ScoreDistributionBin,
    SegmentRiskMetric,
    SplineTrendPoint,
    UnderwritingCapacity,
)


class ProposalPendingError(RuntimeError):
    """The case's latest proposal has no checker verdict yet (mapped to HTTP 409 PROPOSAL_PENDING)."""


class AlreadyFinalizedError(RuntimeError):
    """The case's latest proposal is a final action confirmed by a checker (HTTP 409 ALREADY_FINALIZED)."""


class DailyQuotaExceededError(RuntimeError):
    """The staff member reached the per-day case limit (HTTP 429 DAILY_QUOTA_EXCEEDED)."""


# ESCALATE + CONFIRM only hands the case to a higher level, so a final proposal must still be possible.
FINAL_ACTIONS = ("APPROVE", "REJECT", "OVERRIDE")


def normalize_id(val: str) -> str:
    """Canonical identity for maker/checker comparison (width, case and padding insensitive)."""
    return unicodedata.normalize("NFKC", val).casefold().strip()


def quota_window_utc(tz_name: str, now: datetime | None = None) -> tuple[str, str]:
    """[start, end) of the current local calendar day, as ISO UTC strings comparable with `created_at`."""
    try:
        tz: Any = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        if tz_name != "Asia/Ho_Chi_Minh":
            raise
        tz = timezone(timedelta(hours=7))  # no tz database on a clean Windows install; Vietnam has no DST
    local = (now or datetime.now(timezone.utc)).astimezone(tz)
    start = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.astimezone(timezone.utc).isoformat(), (start + timedelta(days=1)).astimezone(timezone.utc).isoformat()


def _count_in_window(conn: sqlite3.Connection, table: str, id_col: str, staff_id: str, window: tuple[str, str]) -> int:
    conn.create_function("norm_id", 1, normalize_id, deterministic=True)
    return int(conn.execute(
        f"SELECT COUNT(*) FROM {table} WHERE norm_id({id_col}) = ? AND created_at >= ? AND created_at < ?",
        (normalize_id(staff_id), window[0], window[1]),
    ).fetchone()[0])


class AuditRepository:
    """SQLite-backed immutable audit trail for human analyst review decisions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        """Create a fresh audit DB; an existing (possibly legacy) file is left untouched until a write."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            return
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA journal_mode = WAL;")
            self._ensure_write_schema(conn)
            conn.commit()

    @staticmethod
    def _ensure_write_schema(conn: sqlite3.Connection) -> None:
        """Idempotently create tables + append-only triggers; also hardens legacy DBs on first write."""
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS analyst_decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                reason_code TEXT NOT NULL,
                analyst_id TEXT NOT NULL,
                notes TEXT NOT NULL,
                override_score REAL,
                created_at TEXT NOT NULL
            );
            """
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_decisions_case_id ON analyst_decisions(case_id);"
        )
        cursor.execute(
            """
            CREATE TRIGGER IF NOT EXISTS no_update_analyst_decisions
            BEFORE UPDATE ON analyst_decisions
            BEGIN
                SELECT RAISE(ABORT, 'analyst_decisions is append-only: UPDATE is prohibited');
            END;
            """
        )
        cursor.execute(
            """
            CREATE TRIGGER IF NOT EXISTS no_delete_analyst_decisions
            BEFORE DELETE ON analyst_decisions
            BEGIN
                SELECT RAISE(ABORT, 'analyst_decisions is append-only: DELETE is prohibited');
            END;
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS decision_approvals (
                approval_id INTEGER PRIMARY KEY AUTOINCREMENT,
                decision_id INTEGER NOT NULL UNIQUE,
                checker_id TEXT NOT NULL,
                verdict TEXT NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_approvals_decision_id ON decision_approvals(decision_id);"
        )
        cursor.execute(
            """
            CREATE TRIGGER IF NOT EXISTS no_update_decision_approvals
            BEFORE UPDATE ON decision_approvals
            BEGIN
                SELECT RAISE(ABORT, 'decision_approvals is append-only');
            END;
            """
        )
        cursor.execute(
            """
            CREATE TRIGGER IF NOT EXISTS no_delete_decision_approvals
            BEFORE DELETE ON decision_approvals
            BEGIN
                SELECT RAISE(ABORT, 'decision_approvals is append-only');
            END;
            """
        )

    @staticmethod
    def _ensure_package_schema(conn: sqlite3.Connection) -> None:
        """DI-02 append-only `decision_packages`; created lazily on the first package write only (fresh and legacy DBs
        keep exactly the four pre-DI-02 triggers until then). The DDL of the two existing tables is never touched."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS decision_packages (
                package_id INTEGER PRIMARY KEY AUTOINCREMENT,
                decision_id INTEGER NOT NULL UNIQUE,
                case_id INTEGER NOT NULL,
                version INTEGER NOT NULL,
                schema_version INTEGER NOT NULL,
                package_json TEXT NOT NULL,
                package_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE (case_id, version)
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_packages_case_id ON decision_packages(case_id);")
        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS no_update_decision_packages
            BEFORE UPDATE ON decision_packages
            BEGIN
                SELECT RAISE(ABORT, 'decision_packages is append-only');
            END;
            """
        )
        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS no_delete_decision_packages
            BEFORE DELETE ON decision_packages
            BEGIN
                SELECT RAISE(ABORT, 'decision_packages is append-only');
            END;
            """
        )

    def _connect_ro(self) -> sqlite3.Connection:
        """Read-only connection; as_uri() percent-encodes '#', '%', spaces and non-ASCII path chars."""
        return sqlite3.connect(self.db_path.resolve().as_uri() + "?mode=ro", uri=True)

    @staticmethod
    def _select_decisions(
        conn: sqlite3.Connection, where_sql: str, params: tuple[Any, ...]
    ) -> list[AnalystDecisionRecord]:
        """Single decision+approval query used by every read path (legacy DBs have no approvals table)."""
        has_approvals = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'decision_approvals'"
        ).fetchone() is not None
        approval_cols = (
            "a.approval_id, a.checker_id, a.verdict, a.notes, a.created_at" if has_approvals
            else "NULL, NULL, NULL, NULL, NULL"
        )
        join_sql = (
            "LEFT JOIN decision_approvals a ON a.decision_id = d.decision_id" if has_approvals else ""
        )
        # DI-02: packages join the same way (absent table = every proposal is LEGACY_NO_PACKAGE).
        has_packages = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'decision_packages'"
        ).fetchone() is not None
        package_cols = (
            "p.package_id, p.version, p.schema_version, p.package_json, p.package_sha256, p.created_at" if has_packages
            else "NULL, NULL, NULL, NULL, NULL, NULL"
        )
        if has_packages:
            join_sql += " LEFT JOIN decision_packages p ON p.decision_id = d.decision_id"
        rows = conn.execute(
            f"""
            SELECT d.decision_id, d.case_id, d.action, d.reason_code, d.analyst_id, d.notes,
                   d.override_score, d.created_at, {approval_cols}, {package_cols}
            FROM analyst_decisions d
            {join_sql}
            WHERE {where_sql}
            ORDER BY d.decision_id DESC
            """,
            params,
        ).fetchall()
        return [
            AnalystDecisionRecord(
                decision_id=r[0],
                case_id=r[1],
                action=r[2],
                reason_code=r[3],
                analyst_id=r[4],
                notes=r[5],
                override_score=r[6],
                created_at=r[7],
                approval=DecisionApprovalRecord(
                    approval_id=r[8], decision_id=r[0], checker_id=r[9],
                    verdict=r[10], notes=r[11], created_at=r[12],
                ) if r[8] is not None else None,
                **AuditRepository._package_fields(r[0], r[13:19]),
            )
            for r in rows
        ]

    @staticmethod
    def _package_fields(decision_id: int, cols: tuple[Any, ...]) -> dict[str, Any]:
        """(package, package_status) for one decision row; a tampered or unparseable package is INTEGRITY_MISMATCH."""
        package_id, version, schema_version, package_json, package_sha, created_at = cols
        if package_id is None:
            return {"package": None, "package_status": "LEGACY_NO_PACKAGE"}
        status = dp.package_status(decision_id, package_json, package_sha)
        try:
            content = json.loads(package_json)
        except (TypeError, ValueError):
            content = None
        return {
            "package": DecisionPackageRecord(
                package_id=package_id, decision_id=decision_id, version=version, schema_version=schema_version,
                package_sha256=package_sha, created_at=created_at, content=content,
            ),
            "package_status": status,
        }

    def save_decision(
        self,
        case_id: int,
        action: str,
        reason_code: str,
        analyst_id: str,
        notes: str,
        override_score: float | None = None,
        reject_if_pending: bool = False,
        reject_if_finalized: bool = False,
        daily_limit: int | None = None,
        window_utc: tuple[str, str] | None = None,
        package_body: dict[str, Any] | None = None,
    ) -> AnalystDecisionRecord:
        """Persist a new analyst decision (Append-Only, never mutates prior records).

        Opt-in guards, all checked inside ONE BEGIN IMMEDIATE write transaction with the INSERT (so concurrent
        requests cannot both pass), in priority order: reject_if_pending (ProposalPendingError: latest proposal
        unsigned) -> reject_if_finalized (AlreadyFinalizedError: latest proposal is a CONFIRMed final action)
        -> daily_limit within window_utc (DailyQuotaExceededError). Raw audit writes (tests, imports) skip them.

        DI-02: with `package_body` the decision row and its immutable package (version, supersedes, SHA-256) are written
        in that same transaction; any failure rolls back both, so a packaged proposal never exists without its package.
        """
        created_at = datetime.now(timezone.utc).isoformat()
        package: DecisionPackageRecord | None = None
        with sqlite3.connect(self.db_path) as conn:
            self._ensure_write_schema(conn)
            if package_body is not None:
                self._ensure_package_schema(conn)
            cursor = conn.cursor()
            if package_body is not None and not conn.in_transaction:
                cursor.execute("BEGIN IMMEDIATE")
            if reject_if_pending or reject_if_finalized or daily_limit is not None:
                if not conn.in_transaction:
                    cursor.execute("BEGIN IMMEDIATE")  # take the write lock before reading
                # Latest proposal only: an older superseded row must not decide the case's state.
                latest = cursor.execute(
                    """
                    SELECT d.action, a.approval_id, a.verdict FROM analyst_decisions d
                    LEFT JOIN decision_approvals a ON a.decision_id = d.decision_id
                    WHERE d.decision_id = (SELECT MAX(decision_id) FROM analyst_decisions WHERE case_id = ?)
                    """,
                    (case_id,),
                ).fetchone()
                if latest is not None and reject_if_pending and latest[1] is None:
                    raise ProposalPendingError(case_id)
                if latest is not None and reject_if_finalized and latest[2] == "CONFIRM" and latest[0] in FINAL_ACTIONS:
                    raise AlreadyFinalizedError(case_id)
                if daily_limit is not None:
                    if window_utc is None:
                        raise ValueError("daily_limit requires window_utc")
                    if _count_in_window(conn, "analyst_decisions", "analyst_id", analyst_id, window_utc) >= daily_limit:
                        raise DailyQuotaExceededError(analyst_id)
            cursor.execute(
                """
                INSERT INTO analyst_decisions (
                    case_id, action, reason_code, analyst_id, notes, override_score, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (case_id, action, reason_code, analyst_id, notes, override_score, created_at),
            )
            decision_id = cursor.lastrowid
            if package_body is not None:
                supersedes = cursor.execute(
                    "SELECT MAX(decision_id) FROM analyst_decisions WHERE case_id = ? AND decision_id < ?",
                    (case_id, decision_id),
                ).fetchone()[0]
                version = cursor.execute(
                    "SELECT COUNT(*) FROM decision_packages WHERE case_id = ?", (case_id,)
                ).fetchone()[0] + 1
                text, sha = dp.finalize_package(
                    package_body, decision_id=int(decision_id), version=int(version),
                    supersedes_decision_id=int(supersedes) if supersedes is not None else None, created_at=created_at,
                )
                package_id = cursor.execute(
                    """
                    INSERT INTO decision_packages (
                        decision_id, case_id, version, schema_version, package_json, package_sha256, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (decision_id, case_id, version, dp.SCHEMA_VERSION, text, sha, created_at),
                ).lastrowid
                package = DecisionPackageRecord(
                    package_id=int(package_id), decision_id=int(decision_id), version=int(version),
                    schema_version=dp.SCHEMA_VERSION, package_sha256=sha, created_at=created_at, content=json.loads(text),
                )
            conn.commit()

        return AnalystDecisionRecord(
            decision_id=int(decision_id),
            case_id=case_id,
            action=action,
            reason_code=reason_code,
            analyst_id=analyst_id,
            notes=notes,
            override_score=override_score,
            created_at=created_at,
            package=package,
            package_status="OK" if package is not None else "LEGACY_NO_PACKAGE",
        )

    def save_approval(
        self,
        decision_id: int,
        checker_id: str,
        verdict: str,
        notes: str | None,
        daily_limit: int | None = None,
        window_utc: tuple[str, str] | None = None,
    ) -> DecisionApprovalRecord:
        """Append a checker verdict in one BEGIN IMMEDIATE transaction.

        Raises sqlite3.IntegrityError if the proposal already has a verdict (checked first: 409 before 429),
        then DailyQuotaExceededError if `daily_limit` verdicts were already signed by this checker in window_utc.
        """
        created_at = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            self._ensure_write_schema(conn)
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")  # take the write lock before reading
            if conn.execute("SELECT 1 FROM decision_approvals WHERE decision_id = ?", (decision_id,)).fetchone():
                raise sqlite3.IntegrityError(f"decision {decision_id} already has a checker verdict")
            if daily_limit is not None:
                if window_utc is None:
                    raise ValueError("daily_limit requires window_utc")
                if _count_in_window(conn, "decision_approvals", "checker_id", checker_id, window_utc) >= daily_limit:
                    raise DailyQuotaExceededError(checker_id)
            cursor = conn.execute(
                """
                INSERT INTO decision_approvals (decision_id, checker_id, verdict, notes, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (decision_id, checker_id, verdict, notes, created_at),
            )
            approval_id = cursor.lastrowid
        return DecisionApprovalRecord(
            approval_id=int(approval_id),
            decision_id=decision_id,
            checker_id=checker_id,
            verdict=verdict,
            notes=notes,
            created_at=created_at,
        )

    def count_staff_cases(self, role: str, staff_id: str, window_utc: tuple[str, str]) -> int:
        """Read-only workload count; 0 when the (legacy) DB has no table for that role yet."""
        table, col = ("analyst_decisions", "analyst_id") if role == "maker" else ("decision_approvals", "checker_id")
        with closing(self._connect_ro()) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone() is None:
                return 0
            return _count_in_window(conn, table, col, staff_id, window_utc)

    def get_decision(self, decision_id: int) -> AnalystDecisionRecord | None:
        """Fetch one maker proposal with its checker verdict, if any."""
        with closing(self._connect_ro()) as conn:
            rows = self._select_decisions(conn, "d.decision_id = ?", (decision_id,))
        return rows[0] if rows else None

    def get_decisions_for_case(self, case_id: int) -> list[AnalystDecisionRecord]:
        """Fetch all historical decisions for a specific application case (Timeline)."""
        with closing(self._connect_ro()) as conn:
            return self._select_decisions(conn, "d.case_id = ?", (case_id,))

    def get_all_decisions(self) -> list[AnalystDecisionRecord]:
        """Every proposal, newest first; [] when the DB has no analyst_decisions table yet (never creates it)."""
        with closing(self._connect_ro()) as conn:
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'analyst_decisions'"
            ).fetchone() is None:
                return []
            return self._select_decisions(conn, "1 = 1", ())

    def get_latest_decisions_map(self) -> dict[int, AnalystDecisionRecord]:
        """Fetch latest active decision for each case for queue badge display."""
        with closing(self._connect_ro()) as conn:
            rows = self._select_decisions(
                conn,
                "d.decision_id IN (SELECT MAX(decision_id) FROM analyst_decisions GROUP BY case_id)",
                (),
            )
        return {r.case_id: r for r in rows}


def derive_decision_status(dec: AnalystDecisionRecord | None) -> DecisionStatus:
    """Queue status from maker proposal + checker verdict; an unsigned proposal never leaks its action."""
    if dec is None:
        return DecisionStatus.PENDING
    if dec.approval is None:
        return DecisionStatus.PENDING_APPROVAL
    if dec.approval.verdict == "REJECT":
        return DecisionStatus.REJECTED_BY_CHECKER
    return DecisionStatus(dec.action)


def _calculate_fico_score(pd_score: float) -> int:
    """Transform PD to an internal illustrative score (300 to 850)."""
    eps = 1e-6
    p = min(max(float(pd_score), eps), 1.0 - eps)
    odds = (1.0 - p) / p
    # Offset 515.0416, Factor 28.8539008
    score = round(515.0416 + 28.8539008 * math.log(odds))
    return max(300, min(850, score))


def _classify_risk_and_recommendation(
    pd_score: float,
) -> tuple[RiskTier, Recommendation]:
    """Map probability of default (PD) to standard credit risk tier and recommendation."""
    if pd_score < APPROVAL_PD_MAX:
        return RiskTier.LOW, Recommendation.RECOMMEND_APPROVAL
    elif pd_score < 0.08:
        return RiskTier.MEDIUM, Recommendation.REVIEW_REQUIRED
    elif pd_score < DECLINE_PD_MIN:
        return RiskTier.HIGH, Recommendation.REVIEW_REQUIRED
    else:
        return RiskTier.CRITICAL, Recommendation.RECOMMEND_DECLINE


OVERRIDE_DIRECTIONS = ("LOW_SIDE_OVERRIDE", "HIGH_SIDE_OVERRIDE", "EXPLICIT_OVERRIDE_NEUTRAL")


def _pct(num: int, den: int) -> float:
    return round(num / den * 100.0, 2) if den else 0.0


def _clamp_pd(p: float | None, precision: int = 6) -> float | None:
    """Format a probability while enforcing [1e-6, 1 - 1e-6]: 1e-6 never rounds to 0.0, 0.999999 never to 1.0."""
    if p is None:
        return None
    val = round(float(p), precision)
    return float(max(1e-6, min(1.0 - 1e-6, val)))


def _load_calibrator(path: Path) -> ProbabilityCalibrator | None:
    """Fail-safe JSON load: a missing/invalid calibrator means serving raw PD, never a crash."""
    try:
        return ProbabilityCalibrator.load_json(path) if Path(path).is_file() else None
    except (OSError, ValueError, KeyError) as exc:
        logging.getLogger(__name__).warning("Calibrator at %s unreadable (%s); serving raw PD", path, exc)
        return None


def _build_model_score_detail(
    pd_val: float,
    raw_pd: float | None = None,
    calibrated_pd: float | None = None,
) -> ModelScoreDetail:
    """Construct ModelScoreDetail; `pd_val` drives score/tier/recommendation (calibrated PD for the Challenger)."""
    score = _calculate_fico_score(pd_val)
    tier, rec = _classify_risk_and_recommendation(pd_val)
    return ModelScoreDetail(
        pd=_clamp_pd(pd_val),
        raw_pd=_clamp_pd(raw_pd),
        calibrated_pd=_clamp_pd(calibrated_pd),
        score=score,
        risk_tier=tier,
        recommendation=rec,
    )


class SourceUnavailableError(RuntimeError):
    """Required source data is absent or unusable."""


# 2020-04 holds only 01-09/04 in VALIDATION; the cut-off simulator uses the 3 full months only.
PARTIAL_VALIDATION_MONTHS = frozenset({"2020-04"})
CUTOFF_SIM_MONTHS = ("2020-01", "2020-02", "2020-03")

QUEUE_SORT_KEYS: dict[str, str] = {
    "case_id_asc": "case_id ASC",
    "pd_desc": "challenger_pd DESC, case_id ASC",
    "pd_asc": "challenger_pd ASC, case_id ASC",
    "amount_desc": "credit_amount DESC NULLS LAST, case_id ASC",
    "maker_priority": "",  # built per request in _queue_order
    "checker_priority": "",
}


def _case_in_list(ids: Any) -> tuple[str, list[Any]]:
    """`case_id` membership as ONE DuckDB list parameter (no O(n) placeholder chain); an empty list is the constant FALSE."""
    ids = [int(i) for i in ids]
    if not ids:
        return "FALSE", []
    return "list_contains(CAST(? AS BIGINT[]), case_id)", [ids]


class CaseDataRepository:
    """DuckDB-powered reader over historical features, predictions, and Gold Wave 4 releases."""

    def __init__(self, config: APIConfig, audit_repo: AuditRepository) -> None:
        self.config = config
        self.audit_repo = audit_repo
        self.con = duckdb.connect(database=":memory:")
        self._has_real_data = False
        self._has_dual_data = False
        self._portfolio_insights_cache: PortfolioInsightsResponse | None = None
        self._feature_row_cache: dict[int, pd.DataFrame] = {}
        self._available_feature_tables: dict[str, bool] = {}  # set by _ensure_views when the dual queue loads
        # FastAPI runs sync endpoints on a thread pool and one DuckDB connection must not be shared across threads:
        # every read goes through a per-thread cursor (same in-memory database); the caches have their own locks.
        self._lock = threading.RLock()
        self._insights_lock = threading.Lock()
        self._cutoff_sim_cache: CutoffSimulationResponse | None = None
        self._cutoff_lock = threading.Lock()
        self._local = threading.local()
        self.challenger_calibrator = _load_calibrator(config.challenger_calibrator_params_path)
        self._ensure_views()

    def _cursor(self) -> duckdb.DuckDBPyConnection:
        """This thread's DuckDB cursor, created once from the shared in-memory connection."""
        cur = getattr(self._local, "cur", None)
        if cur is None:
            with self._lock:
                cur = self._local.cur = self.con.cursor()
        return cur

    def _cache_feature_row(self, case_id: int, df: pd.DataFrame) -> None:
        with self._lock:
            if case_id not in self._feature_row_cache and len(self._feature_row_cache) >= 256:
                del self._feature_row_cache[next(iter(self._feature_row_cache))]
            self._feature_row_cache[case_id] = df

    def invalidate_cache(self) -> None:
        """Clear cached portfolio insights snapshot and single-case feature row cache."""
        with self._insights_lock, self._cutoff_lock, self._lock:
            self._portfolio_insights_cache = None
            self._cutoff_sim_cache = None
            self._feature_row_cache.clear()

    def _ensure_views(self) -> None:
        """Create DuckDB views and materialized in-memory tables over parquet datasets."""
        # 1. Legacy views
        f_path = str(self.config.features_parquet_path).replace("\\", "/")
        p_path = str(self.config.predictions_parquet_path).replace("\\", "/")

        if self.config.features_parquet_path.exists() and self.config.predictions_parquet_path.exists():
            self.con.execute(
                f"""
                CREATE OR REPLACE VIEW v_features AS
                SELECT * FROM read_parquet('{f_path}');
                """
            )
            self.con.execute(
                f"""
                CREATE OR REPLACE VIEW v_predictions AS
                SELECT * FROM read_parquet('{p_path}');
                """
            )
            self.con.execute(
                """
                CREATE OR REPLACE VIEW v_cases_joined AS
                SELECT 
                    f.case_id,
                    CAST(f.date_decision AS VARCHAR) as date_decision,
                    f.WEEK_NUM as week_num,
                    p.risk_score,
                    f.static_credit_amount,
                    f.static_annuity,
                    f.static_primary_income,
                    f.static_demographic_change_flag,
                    f.static_same_phone_application_count,
                    f.prev_application_count,
                    f.cba_record_count,
                    f.cba_active_overdue_max
                FROM v_features f
                JOIN v_predictions p ON f.case_id = p.case_id;
                """
            )
            self._has_real_data = True

        # 2. Dual-Model Validation Materialized Table (226,794 OOT Validation cases)
        c_pred_path = str(self.config.challenger_predictions_path).replace("\\", "/")
        champ_pred_path = str(self.config.champion_predictions_path).replace("\\", "/")
        profile_path = str(
            self.config.gold_release_w4_dir / "feature_tables" / "d03_profile" / "validation.parquet"
        ).replace("\\", "/")

        if (
            self.config.challenger_predictions_path.exists()
            and self.config.champion_predictions_path.exists()
            and (self.config.gold_release_w4_dir / "feature_tables" / "d03_profile" / "validation.parquet").exists()
        ):
            d01_path = self.config.gold_release_w4_dir / "feature_tables" / "d01_applprev" / "validation.parquet"
            d02_path = self.config.gold_release_w4_dir / "feature_tables" / "d02_bureau_summary" / "validation.parquet"
            d05_path = self.config.gold_release_w4_dir / "feature_tables" / "d05_bureau_a" / "validation.parquet"
            d07_path = self.config.gold_release_w4_dir / "feature_tables" / "d07_static_app" / "validation.parquet"
            d08_path = self.config.gold_release_w4_dir / "feature_tables" / "d08_cashflow_liquidity" / "validation.parquet"

            self._available_feature_tables = {
                "d01": d01_path.exists(),
                "d02": d02_path.exists(),
                "d05": d05_path.exists(),
                "d07": d07_path.exists(),
                "d08": d08_path.exists(),
            }
            extra_selects = []
            extra_joins = []

            if d01_path.exists():
                extra_joins.append(f"LEFT JOIN read_parquet('{str(d01_path).replace(chr(92), '/')}') d1 ON c.case_id = d1.case_id")
                extra_selects.append("d1.d01_applprev_record_count as d01_applprev_record_count")
                extra_selects.append("d1.d01_applprev_actualdpd_943P_max as prev_max_dpd")
            else:
                extra_selects.append("NULL as d01_applprev_record_count")
                extra_selects.append("NULL as prev_max_dpd")

            if d02_path.exists():
                extra_joins.append(f"LEFT JOIN read_parquet('{str(d02_path).replace(chr(92), '/')}') d2 ON c.case_id = d2.case_id")
                extra_selects.append("d2.bureau_queries_past_30d as bureau_queries_past_30d")
                extra_selects.append("d2.bureau_total_debt as bureau_total_debt")
            else:
                extra_selects.append("NULL as bureau_queries_past_30d")
                extra_selects.append("NULL as bureau_total_debt")

            if d05_path.exists():
                extra_joins.append(f"LEFT JOIN read_parquet('{str(d05_path).replace(chr(92), '/')}') d5 ON c.case_id = d5.case_id")
                extra_selects.append("d5.cba_active_overdue_max as cba_active_overdue_max")
            else:
                extra_selects.append("NULL as cba_active_overdue_max")

            if d07_path.exists():
                extra_joins.append(f"LEFT JOIN read_parquet('{str(d07_path).replace(chr(92), '/')}') d7 ON c.case_id = d7.case_id")
                extra_selects.append("d7.static_rejected_applications_9m as static_rejected_applications_9m")
                extra_selects.append("d7.static_same_mobile_person_count as static_same_mobile_person_count")
            else:
                extra_selects.append("NULL as static_rejected_applications_9m")
                extra_selects.append("NULL as static_same_mobile_person_count")

            if d08_path.exists():
                extra_joins.append(f"LEFT JOIN read_parquet('{str(d08_path).replace(chr(92), '/')}') d8 ON c.case_id = d8.case_id")
                extra_selects.append("d8.has_debitcard as has_debitcard")
                extra_selects.append("d8.has_deposit as has_deposit")
                extra_selects.append("d8.has_tax_records as has_tax_records")
            else:
                extra_selects.append("NULL as has_debitcard")
                extra_selects.append("NULL as has_deposit")
                extra_selects.append("NULL as has_tax_records")

            extra_select_sql = ",\n                    " + ",\n                    ".join(extra_selects)
            extra_join_sql = "\n                ".join(extra_joins)

            # Serving PD = calibrated PD (raw kept alongside); every tier/analytic below uses the serving PD.
            raw_scores = pd.read_parquet(self.config.challenger_predictions_path, columns=["case_id", "y_score"])
            raw_arr = raw_scores["y_score"].to_numpy(dtype=np.float64)
            serving_arr = self.challenger_calibrator.predict_proba(raw_arr) if self.challenger_calibrator else raw_arr
            self.con.register(
                "_chal_scores",
                pa.table({"case_id": raw_scores["case_id"].to_numpy(), "raw": raw_arr, "cal": serving_arr}),
            )
            self.con.execute(
                f"""
                CREATE OR REPLACE TABLE tbl_dual_validation AS
                SELECT 
                    c.case_id,
                    CAST(c.date_decision AS DATE) as date_decision,
                    strftime(CAST(c.date_decision AS DATE), '%Y-%m') as ym,
                    c.y_true as actual_default,
                    champ.y_score as champion_pd,
                    cs.cal as challenger_pd, cs.raw as challenger_raw_pd,
                    CASE 
                        WHEN champ.y_score < 0.03 THEN 'LOW'
                        WHEN champ.y_score < 0.08 THEN 'MEDIUM'
                        WHEN champ.y_score < 0.15 THEN 'HIGH'
                        ELSE 'CRITICAL'
                    END as champion_tier,
                    CASE 
                        WHEN cs.cal < 0.03 THEN 'LOW'
                        WHEN cs.cal < 0.08 THEN 'MEDIUM'
                        WHEN cs.cal < 0.15 THEN 'HIGH'
                        ELSE 'CRITICAL'
                    END as challenger_tier,
                    (
                        (CASE WHEN champ.y_score < 0.03 THEN 'RECOMMEND_APPROVAL' WHEN champ.y_score < 0.15 THEN 'REVIEW_REQUIRED' ELSE 'RECOMMEND_DECLINE' END)
                        !=
                        (CASE WHEN cs.cal < 0.03 THEN 'RECOMMEND_APPROVAL' WHEN cs.cal < 0.15 THEN 'REVIEW_REQUIRED' ELSE 'RECOMMEND_DECLINE' END)
                    ) as recommendation_divergence,
                    p.requested_credit_amount as credit_amount,
                    p.requested_annuity as annuity,
                    p.main_monthly_income as primary_income,
                    p.debt_service_ratio as dsr,
                    p.credit_to_income_ratio as credit_to_income,
                    p.applicant_age,
                    p.gender,
                    p.education_level,
                    p.marital_status,
                    p.num_dependents,
                    p.housing_type,
                    p.income_source_type,
                    p.employment_length{extra_select_sql}
                FROM read_parquet('{c_pred_path}') c
                JOIN _chal_scores cs ON c.case_id = cs.case_id
                JOIN (
                    SELECT case_id, y_score 
                    FROM read_parquet('{champ_pred_path}') 
                    WHERE model = 'lightgbm'
                ) champ ON c.case_id = champ.case_id
                LEFT JOIN read_parquet('{profile_path}') p ON c.case_id = p.case_id
                {extra_join_sql};

                CREATE OR REPLACE VIEW v_dual_validation AS
                SELECT * FROM tbl_dual_validation;

                CREATE INDEX IF NOT EXISTS idx_dual_case_id ON tbl_dual_validation(case_id);
                """
            )
            self._has_dual_data = True

            # 3. Materialize Gold VALIDATION features into in-memory table with case_id index
            scaffold_file = self.config.gold_release_w4_dir / "scaffolds" / "validation_scaffold.parquet"
            if scaffold_file.exists():
                groups = [
                    "d01_applprev", "d02_bureau_summary", "d03_profile", "d04_bureau_b",
                    "d05_bureau_a", "d06_person", "d07_static_app", "d08_cashflow_liquidity",
                    "d09_financial_ratios",
                ]
                select_parts = ["s.case_id"]
                join_parts = []
                scaffold_path = str(scaffold_file).replace("\\", "/")

                for g in groups:
                    p_file = self.config.gold_release_w4_dir / "feature_tables" / g / "validation.parquet"
                    if p_file.exists():
                        p_sql = str(p_file).replace("\\", "/")
                        join_parts.append(f"LEFT JOIN read_parquet('{p_sql}') {g} ON s.case_id = {g}.case_id")
                        select_parts.append(f"{g}.* EXCLUDE (case_id)")

                self.con.execute(
                    f"""
                    CREATE OR REPLACE TABLE tbl_gold_validation AS
                    SELECT {', '.join(select_parts)}
                    FROM read_parquet('{scaffold_path}') s
                    {' '.join(join_parts)};

                    CREATE INDEX IF NOT EXISTS idx_gold_case_id ON tbl_gold_validation(case_id);
                    """
                )

    def count_dual_queue(self, username: str) -> dict[str, int]:
        """Status counts over tbl_dual_validation from the latest decision per case (same source as list_dual_cases)."""
        if not self._has_dual_data:
            raise SourceUnavailableError("Dual queue source unavailable")
        cur = self._cursor()
        row = cur.execute("SELECT COUNT(*) FROM tbl_dual_validation").fetchone()
        total = int(row[0]) if row is not None else 0
        latest = self.audit_repo.get_latest_decisions_map()
        in_queue: set[int] = set()
        if latest:
            in_sql, in_params = _case_in_list(latest)
            rows = cur.execute(f"SELECT case_id FROM tbl_dual_validation WHERE {in_sql}", in_params).fetchall()
            in_queue = {int(r[0]) for r in rows}
        me = normalize_id(username)
        counts = {"total_cases": total, "pending_total": total, "pending_approval": 0, "returned_to_me": 0,
                  "pending_approval_by_me": 0, "approved_total": 0, "rejected_total": 0, "escalated_total": 0}
        for cid in in_queue:
            dec = latest[cid]
            st = derive_decision_status(dec)
            counts["pending_total"] -= 1  # any decision row means it left the PENDING worklist
            mine = normalize_id(dec.analyst_id or "") == me
            if st == DecisionStatus.PENDING_APPROVAL:
                counts["pending_approval"] += 1
                counts["pending_approval_by_me"] += mine
            elif st == DecisionStatus.REJECTED_BY_CHECKER:
                counts["rejected_total"] += 1
                counts["returned_to_me"] += mine
            elif st == DecisionStatus.ESCALATE:
                counts["escalated_total"] += 1
            elif st in (DecisionStatus.APPROVE, DecisionStatus.OVERRIDE):
                counts["approved_total"] += 1
            elif st == DecisionStatus.REJECT:
                counts["rejected_total"] += 1
        return counts

    def get_override_summary(self) -> OverrideGovernanceResponse:
        """Override governance from the SQLite audit log (read-only) + challenger_pd from tbl_dual_validation; never cached."""
        if not self._has_dual_data:
            raise SourceUnavailableError("Dual queue source unavailable")
        rows = self.audit_repo.get_all_decisions()  # newest first
        pd_of: dict[int, float] = {}
        if rows:
            in_sql, in_params = _case_in_list({r.case_id for r in rows})
            pd_of = {int(c): float(p) for c, p in self._cursor().execute(
                f"SELECT case_id, challenger_pd FROM tbl_dual_validation WHERE {in_sql} AND challenger_pd IS NOT NULL", in_params,
            ).fetchall()}
        direction = {r.decision_id: classify_override_direction(r.action, pd_of.get(r.case_id), r.override_score) for r in rows}
        is_ovr = {d: v in OVERRIDE_DIRECTIONS for d, v in direction.items()}

        # Portfolio view: the latest proposal per case (same rule as QueueSummary)
        latest: dict[int, AnalystDecisionRecord] = {}
        for r in rows:
            latest.setdefault(r.case_id, r)
        latest_scored = [r for r in latest.values() if direction[r.decision_id] != "UNSCORED"]
        latest_ovr = [r for r in latest_scored if is_ovr[r.decision_id]]
        latest_status = [derive_decision_status(r) for r in latest_ovr]

        # Historical view: every row
        hist_ovr = [r for r in rows if is_ovr[r.decision_id]]
        reasons: dict[str, int] = {}
        for r in hist_ovr:
            reasons[r.reason_code] = reasons.get(r.reason_code, 0) + 1
        makers: dict[str, dict[str, Any]] = {}
        for r in rows:
            m = makers.setdefault(normalize_id(r.analyst_id), {"analyst_id": r.analyst_id, "total": 0, "scored": 0, "ovr": 0, "returned": 0})
            m["total"] += 1
            m["scored"] += direction[r.decision_id] != "UNSCORED"
            m["ovr"] += is_ovr[r.decision_id]
            m["returned"] += r.approval is not None and r.approval.verdict == "REJECT"

        return OverrideGovernanceResponse(
            latest_scored_cases=len(latest_scored),
            latest_unscored_cases=len(latest) - len(latest_scored),
            latest_override_cases=len(latest_ovr),
            latest_override_rate_pct=_pct(len(latest_ovr), len(latest_scored)),
            latest_low_side=sum(direction[r.decision_id] == "LOW_SIDE_OVERRIDE" for r in latest_ovr),
            latest_high_side=sum(direction[r.decision_id] == "HIGH_SIDE_OVERRIDE" for r in latest_ovr),
            latest_neutral=sum(direction[r.decision_id] == "EXPLICIT_OVERRIDE_NEUTRAL" for r in latest_ovr),
            latest_override_pending_approval=latest_status.count(DecisionStatus.PENDING_APPROVAL),
            latest_override_confirmed=sum(s not in (DecisionStatus.PENDING_APPROVAL, DecisionStatus.REJECTED_BY_CHECKER) for s in latest_status),
            latest_override_rejected_by_checker=latest_status.count(DecisionStatus.REJECTED_BY_CHECKER),
            all_historical_decisions=len(rows),
            unscored_decisions=sum(v == "UNSCORED" for v in direction.values()),
            historical_override_decisions=len(hist_ovr),
            checker_rejected_overrides=sum(r.approval is not None and r.approval.verdict == "REJECT" for r in hist_ovr),
            reason_breakdown=[
                OverrideReasonCount(reason_code=k, count=v, share_pct=_pct(v, len(hist_ovr)))
                for k, v in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))
            ],
            makers=[
                OverrideMakerStat(analyst_id=m["analyst_id"], total_decisions=m["total"], scored_decisions=m["scored"],
                                  override_decisions=m["ovr"], override_rate_pct=_pct(m["ovr"], m["scored"]),
                                  returned_by_checker=m["returned"])
                for m in sorted(makers.values(), key=lambda m: (-m["ovr"], -m["total"], m["analyst_id"]))
            ],
            recent_overrides=[
                OverrideRecentItem(
                    decision_id=r.decision_id, case_id=r.case_id, analyst_id=r.analyst_id, action=r.action,
                    direction=direction[r.decision_id], challenger_pd=_clamp_pd(pd_of[r.case_id]),
                    override_score=r.override_score,
                    model_recommendation=_classify_risk_and_recommendation(pd_of[r.case_id])[1],
                    reason_code=r.reason_code, decision_status=derive_decision_status(r),
                    checker_id=r.approval.checker_id if r.approval else None, created_at=r.created_at,
                )
                for r in hist_ovr[:25]
            ],
            thresholds_note_vi=(
                "Khuyến nghị gốc theo PD đã hiệu chỉnh của mô hình đang phục vụ: < 3% đề xuất duyệt, 3–15% cần thẩm định, ≥ 15% đề xuất từ chối. "
                "Ngoại lệ = quyết định đi ngược khuyến nghị (nới lỏng / siết chặt) hoặc ghi nhận ngoại lệ PD giữ nguyên vùng. "
                "Hồ sơ không có điểm mô hình được báo riêng, không tính vào mẫu số."
            ),
            demo_audit_disclaimer_vi=(
                "Số liệu lấy từ nhật ký kiểm toán SQLite cục bộ của bản demo: đây là thao tác thử nghiệm trên hồ sơ lịch sử, "
                "không phải số liệu vận hành thực tế."
            ),
        )

    @staticmethod
    def _queue_order(sort_by: str, latest: dict[int, AnalystDecisionRecord], username: str | None) -> tuple[str, list[Any]]:
        """ORDER BY for the queue. Ownership rule (locked for Wave 2): a Maker's own REJECTED_BY_CHECKER cases are rank 0,
        exactly the cases counted as `returned_to_me` in count_dual_queue."""
        if sort_by not in ("maker_priority", "checker_priority"):
            return QUEUE_SORT_KEYS[sort_by], []
        status_of = {cid: derive_decision_status(dec) for cid, dec in latest.items()}
        if sort_by == "checker_priority":
            in_sql, p = _case_in_list([c for c, st in status_of.items() if st == DecisionStatus.PENDING_APPROVAL])
            return f"CASE WHEN {in_sql} THEN 0 ELSE 1 END, challenger_pd DESC, case_id ASC", p
        me = normalize_id(username) if username else None
        returned = [c for c, st in status_of.items() if st == DecisionStatus.REJECTED_BY_CHECKER]
        mine = {c for c in returned if me is not None and normalize_id(latest[c].analyst_id or "") == me}
        others = [c for c in returned if c not in mine]
        sql_mine, p_mine = _case_in_list(mine)
        sql_others, p_others = _case_in_list(others)
        sql_decided, p_decided = _case_in_list(latest)
        return (f"CASE WHEN {sql_mine} THEN 0 WHEN {sql_others} THEN 1 WHEN NOT {sql_decided} THEN 2 ELSE 3 END, "
                "challenger_pd DESC, case_id ASC", [*p_mine, *p_others, *p_decided])

    def list_dual_cases(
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
    ) -> tuple[int, list[DualCaseSummary]]:
        """Query paginated dual-model cases from 226k validation set using SQL push-down."""
        if sort_by not in QUEUE_SORT_KEYS:
            raise ValueError(f"Unsupported sort_by: {sort_by}")
        if not self._has_dual_data:
            return 0, []

        latest_decisions = self.audit_repo.get_latest_decisions_map()

        where_clauses = ["1=1"]
        params: list[Any] = []

        if search:
            try:
                cid = int(search.strip())
                where_clauses.append("case_id = ?")
                params.append(cid)
            except ValueError:
                return 0, []

        if divergence_only:
            where_clauses.append("recommendation_divergence = TRUE")

        if risk_tier and risk_tier != "ALL":
            where_clauses.append("challenger_tier = ?")
            params.append(risk_tier)

        if champion_tier and champion_tier != "ALL":  # Risk Migration Matrix drill-down: same column as the matrix GROUP BY
            where_clauses.append("champion_tier = ?")
            params.append(champion_tier)

        wanted = {status} if isinstance(status, str) else set(status or ())
        if wanted and "ALL" not in wanted:
            # PENDING = no decision row at all (NOT IN latest); every other status matches the latest decision.
            ors: list[str] = []
            if "PENDING" in wanted:
                in_sql, in_params = _case_in_list(latest_decisions)
                ors.append(f"NOT {in_sql}")
                params.extend(in_params)
            matching_ids = [cid for cid, dec in latest_decisions.items() if derive_decision_status(dec) in wanted - {"PENDING"}]
            if matching_ids:
                in_sql, in_params = _case_in_list(matching_ids)
                ors.append(in_sql)
                params.extend(in_params)
            if not ors:
                return 0, []
            where_clauses.append("(" + " OR ".join(ors) + ")")

        where_sql = " AND ".join(where_clauses)
        offset = max(0, (page - 1) * page_size)
        order_sql, order_params = self._queue_order(sort_by, latest_decisions, current_username)

        query_sql = f"""
            SELECT 
                case_id, date_decision, champion_pd, challenger_pd,
                credit_amount, annuity, primary_income, dsr, challenger_raw_pd
            FROM tbl_dual_validation
            WHERE {where_sql}
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
        """
        rows = self._cursor().execute(query_sql, [*params, *order_params, page_size, offset]).fetchall()

        if not rows and offset == 0:
            return 0, []

        cnt_row = self._cursor().execute(
            f"SELECT COUNT(*) FROM tbl_dual_validation WHERE {where_sql}", params
        ).fetchone()
        total = int(cnt_row[0]) if cnt_row and cnt_row[0] is not None else 0

        if not rows:
            return total, []

        paginated: list[DualCaseSummary] = []

        for r in rows:
            cid = int(r[0])
            c_date = str(r[1])
            champ_pd = float(r[2])
            chal_pd = float(r[3])
            c_amt = float(r[4]) if r[4] is not None else None
            a_amt = float(r[5]) if r[5] is not None else None
            i_amt = float(r[6]) if r[6] is not None else None
            dsr_val = round(float(r[7]) * 100, 2) if r[7] is not None else None

            champ_detail = _build_model_score_detail(champ_pd, raw_pd=champ_pd)
            chal_detail = _build_model_score_detail(chal_pd, raw_pd=float(r[8]), calibrated_pd=chal_pd)
            divergence = champ_detail.recommendation != chal_detail.recommendation

            dec = latest_decisions.get(cid)
            dec_status = derive_decision_status(dec)

            paginated.append(
                DualCaseSummary(
                    case_id=cid,
                    date_decision=c_date,
                    credit_amount=c_amt,
                    annuity=a_amt,
                    primary_income=i_amt,
                    dsr=dsr_val,
                    champion=champ_detail,
                    challenger=chal_detail,
                    recommendation_divergence=divergence,
                    decision_status=dec_status,
                    decision_action=dec.action if dec else None,
                    decision_analyst=dec.analyst_id if dec else None,
                    decided_at=dec.created_at if dec else None,
                )
            )

        return total, paginated

    def get_dual_applicant_detail(
        self, case_id: int, df_row: pd.DataFrame | None = None
    ) -> ApplicantDetailW4 | None:
        """Fetch detailed applicant profile with Gold Wave 4 attributes."""
        if not self._has_dual_data:
            return None

        row = self._cursor().execute(
            """
            SELECT 
                case_id, date_decision, credit_amount, annuity, primary_income,
                dsr, credit_to_income, applicant_age, gender, education_level,
                marital_status, num_dependents, housing_type, income_source_type,
                employment_length
            FROM tbl_dual_validation
            WHERE case_id = ?
            """,
            [case_id],
        ).fetchone()

        if not row:
            return None

        if df_row is None:
            df_row = self.get_gold_feature_row(case_id)

        b_active_credits, b_total_debt = None, None
        cba_overdue = None
        applprev_count = None
        has_card, has_dep, has_tax = None, None, None

        if df_row is not None and not df_row.empty:
            s0 = df_row.iloc[0]

            def _safe_float(col_name: str) -> float | None:
                if col_name in s0 and pd.notna(s0[col_name]):
                    return float(s0[col_name])
                return None

            def _safe_bool(col_name: str) -> bool | None:
                if col_name in s0 and pd.notna(s0[col_name]):
                    return bool(s0[col_name])
                return None

            b_active_credits = _safe_float("bureau_active_credits_count")
            b_total_debt = _safe_float("bureau_total_debt")
            cba_overdue = _safe_float("cba_active_overdue_max")
            applprev_count = _safe_float("d01_applprev_record_count")
            has_card = _safe_bool("has_debitcard")
            has_dep = _safe_bool("has_deposit")
            has_tax = _safe_bool("has_tax_records")

        return ApplicantDetailW4(
            case_id=int(row[0]),
            date_decision=str(row[1]),
            credit_amount=float(row[2]) if row[2] is not None else None,
            annuity=float(row[3]) if row[3] is not None else None,
            primary_income=float(row[4]) if row[4] is not None else None,
            dsr=round(float(row[5]) * 100, 2) if row[5] is not None else None,
            credit_to_income=round(float(row[6]), 2) if row[6] is not None else None,
            applicant_age=float(row[7]) if row[7] is not None else None,
            gender=str(row[8]) if row[8] is not None else None,
            education_level=str(row[9]) if row[9] is not None else None,
            marital_status=str(row[10]) if row[10] is not None else None,
            num_dependents=float(row[11]) if row[11] is not None else None,
            housing_type=str(row[12]) if row[12] is not None else None,
            income_source_type=str(row[13]) if row[13] is not None else None,
            employment_length=str(row[14]) if row[14] is not None else None,
            bureau_active_credits_count=b_active_credits,
            bureau_total_debt=b_total_debt,
            cba_active_overdue_max=cba_overdue,
            d01_applprev_record_count=applprev_count,
            has_debitcard=has_card,
            has_deposit=has_dep,
            has_tax_records=has_tax,
            attributes_by_group={
                "Demographics & Profile (D03, D06)": {
                    "Age": row[7],
                    "Gender": row[8],
                    "Education": row[9],
                    "Marital Status": row[10],
                    "Dependents": row[11],
                    "Employment Length": row[14],
                },
                "Credit Bureau (D02, D04, D05)": {
                    "Active Bureau Credits": b_active_credits,
                    "Total Bureau Debt": b_total_debt,
                    "Max Overdue Amount": cba_overdue,
                },
                "Cashflow & Liquidity (D08, D09)": {
                    "Has Debit Card": has_card,
                    "Has Bank Deposit": has_dep,
                    "Has Tax Records": has_tax,
                    "Debt Service Ratio (%)": round(float(row[5]) * 100, 2) if row[5] is not None else None,
                },
            },
        )

    def has_bureau_sources(self) -> bool:
        """Both Gold bureau tables (d02_bureau_summary, d05_bureau_a) were found when the dual queue loaded."""
        tbls = getattr(self, "_available_feature_tables", {})
        return bool(tbls.get("d02")) and bool(tbls.get("d05"))

    def get_dual_case_scores(self, case_id: int) -> tuple[float, float] | None:
        """Fetch precomputed (champion_pd, challenger_pd) from tbl_dual_validation."""
        if not self._has_dual_data:
            return None
        row = self._cursor().execute(
            "SELECT champion_pd, challenger_pd FROM tbl_dual_validation WHERE case_id = ?",
            [case_id],
        ).fetchone()
        if not row or row[0] is None or row[1] is None:
            return None
        return float(row[0]), float(row[1])

    def get_gold_feature_row(self, case_id: int) -> pd.DataFrame | None:
        """Fetch all 134 Gold Wave 4 feature columns for a case as a single-row DataFrame (with LRU cache)."""
        with self._lock:
            hit = self._feature_row_cache.get(case_id)
        if hit is not None:
            return hit.copy()

        # Fast path: in-memory materialized Gold table
        try:
            df = self._cursor().execute(
                "SELECT * FROM tbl_gold_validation WHERE case_id = ?", [case_id]
            ).fetchdf()
            if not df.empty:
                self._cache_feature_row(case_id, df)
                return df.copy()
        except Exception:
            pass

        w4_dir = self.config.gold_release_w4_dir
        if not w4_dir.exists():
            return None

        # Build join query for this single case_id across 9 tables
        groups = [
            "d01_applprev",
            "d02_bureau_summary",
            "d03_profile",
            "d04_bureau_b",
            "d05_bureau_a",
            "d06_person",
            "d07_static_app",
            "d08_cashflow_liquidity",
            "d09_financial_ratios",
        ]
        select_parts = ["s.case_id"]
        join_parts = []
        scaffold_path = str(w4_dir / "scaffolds" / "validation_scaffold.parquet").replace("\\", "/")

        for g in groups:
            p_file = w4_dir / "feature_tables" / g / "validation.parquet"
            if p_file.exists():
                p_sql = str(p_file).replace("\\", "/")
                join_parts.append(f"LEFT JOIN read_parquet('{p_sql}') {g} ON s.case_id = {g}.case_id")
                select_parts.append(f"{g}.* EXCLUDE (case_id)")

        query = f"""
            SELECT {', '.join(select_parts)}
            FROM read_parquet('{scaffold_path}') s
            {' '.join(join_parts)}
            WHERE s.case_id = ?
        """
        df = self._cursor().execute(query, [case_id]).fetchdf()
        if df.empty:
            return None

        self._cache_feature_row(case_id, df)
        return df.copy()

    # -----------------------------------------------------------------------
    # Legacy Methods (Preserved for Backward Compatibility)
    # -----------------------------------------------------------------------

    def list_cases(
        self,
        page: int = 1,
        page_size: int = 20,
        risk_tier: str | None = None,
        status: str | None = None,
        search: str | None = None,
    ) -> tuple[int, list[CaseSummary]]:
        """Query paginated legacy case list with filters."""
        if not self._has_real_data:
            return 0, []

        latest_decisions = self.audit_repo.get_latest_decisions_map()

        where_clauses = ["1=1"]
        params: list[Any] = []

        if search:
            try:
                cid = int(search.strip())
                where_clauses.append("case_id = ?")
                params.append(cid)
            except ValueError:
                pass

        query_sql = f"""
            SELECT 
                case_id, date_decision, week_num, risk_score,
                static_credit_amount, static_annuity, static_primary_income
            FROM v_cases_joined
            WHERE {' AND '.join(where_clauses)}
            ORDER BY case_id ASC
        """
        all_rows = self._cursor().execute(query_sql, params).fetchall()

        matched_cases: list[CaseSummary] = []
        for r in all_rows:
            cid = int(r[0])
            score = float(r[3])
            tier, rec = _classify_risk_and_recommendation(score)

            dec = latest_decisions.get(cid)
            dec_status = derive_decision_status(dec)

            if risk_tier and tier.value != risk_tier:
                continue
            if status:
                if status == "PENDING" and dec_status != "PENDING":
                    continue
                elif status != "PENDING" and dec_status != status:
                    continue

            matched_cases.append(
                CaseSummary(
                    case_id=cid,
                    date_decision=str(r[1]),
                    week_num=int(r[2]),
                    risk_score=score,
                    risk_tier=tier,
                    recommendation=rec,
                    decision_status=dec_status,
                    credit_amount=float(r[4]) if r[4] is not None else None,
                    annuity=float(r[5]) if r[5] is not None else None,
                    primary_income=float(r[6]) if r[6] is not None else None,
                    decision_action=dec.action if dec else None,
                    decision_analyst=dec.analyst_id if dec else None,
                    decided_at=dec.created_at if dec else None,
                )
            )

        total = len(matched_cases)
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        paginated = matched_cases[start_idx:end_idx]

        return total, paginated

    def get_applicant_detail(self, case_id: int) -> ApplicantDetail | None:
        """Fetch complete attributes for single applicant (Legacy)."""
        if not self._has_real_data:
            return None

        row = self._cursor().execute(
            """
            SELECT 
                case_id, date_decision, week_num, risk_score,
                static_credit_amount, static_annuity, static_primary_income,
                static_demographic_change_flag, static_same_phone_application_count,
                prev_application_count, cba_record_count, cba_active_overdue_max
            FROM v_cases_joined
            WHERE case_id = ?
            """,
            [case_id],
        ).fetchone()

        if not row:
            return None

        score = float(row[3])
        tier, rec = _classify_risk_and_recommendation(score)
        credit_amt = float(row[4]) if row[4] is not None else None
        annuity_amt = float(row[5]) if row[5] is not None else None
        income_amt = float(row[6]) if row[6] is not None else None

        dti = None
        if credit_amt is not None and income_amt and income_amt > 0:
            dti = round(credit_amt / income_amt, 2)

        ati = None
        if annuity_amt is not None and income_amt and income_amt > 0:
            ati = round(annuity_amt / income_amt, 4)

        return ApplicantDetail(
            case_id=int(row[0]),
            date_decision=str(row[1]),
            week_num=int(row[2]),
            risk_score=score,
            risk_tier=tier,
            recommendation=rec,
            credit_amount=credit_amt,
            annuity=annuity_amt,
            primary_income=income_amt,
            debt_to_income=dti,
            annuity_to_income=ati,
            employment_change_flag=float(row[7]) if row[7] is not None else None,
            same_phone_count=float(row[8]) if row[8] is not None else None,
            prev_applications_count=float(row[9]) if row[9] is not None else None,
            credit_bureau_records=float(row[10]) if row[10] is not None else None,
            active_overdue_max=float(row[11]) if row[11] is not None else None,
            key_attributes={
                "Employment Flag": row[7],
                "Phone Application Count": row[8],
                "Previous Applications": row[9],
                "Credit Bureau A Records": row[10],
                "Max Overdue Amount": row[11],
            },
        )

    def get_feature_row_as_df(self, case_id: int) -> pd.DataFrame | None:
        """Fetch all feature columns for a case as a pandas single-row DataFrame (Legacy)."""
        if not self._has_real_data:
            return None
        df = self._cursor().execute(
            "SELECT * FROM v_features WHERE case_id = ?", [case_id]
        ).fetchdf()
        return df if not df.empty else None

    def get_portfolio_insights(self) -> PortfolioInsightsResponse:
        """Portfolio analytics snapshot, computed once (concurrent first callers wait for the same result)."""
        cached = self._portfolio_insights_cache
        if cached is not None and self._has_dual_data:
            return cached
        with self._insights_lock:
            if self._portfolio_insights_cache is not None and self._has_dual_data:
                return self._portfolio_insights_cache
            return self._compute_portfolio_insights()

    def _compute_portfolio_insights(self) -> PortfolioInsightsResponse:
        """Calculate real-world portfolio analytics, spline forecast, dual-bar cashflow, and AI insights."""
        if not self._has_dual_data:
            raise SourceUnavailableError("Portfolio source unavailable")

        # Real DuckDB queries against v_dual_validation
        # 1. Total exposure & EL = PD x EAD x LGD (LGD assumed, see APIConfig.default_lgd; EAD = requested credit amount)
        lgd = float(self.config.default_lgd)
        summary_row = self._cursor().execute(
            """
            SELECT 
                COUNT(*) as total_cases,
                COALESCE(SUM(credit_amount), 0) / 1000000000.0 as total_exp_billion,
                COALESCE(SUM(credit_amount * challenger_pd), 0) * ? / 1000000000.0 as total_el_billion,
                AVG(challenger_pd) as avg_pd,
                AVG(dsr) as avg_dsr
            FROM v_dual_validation
            """,
            [lgd],
        ).fetchone()

        total_cases = int(summary_row[0]) if summary_row and summary_row[0] is not None else 0
        if total_cases == 0:
            raise SourceUnavailableError("Portfolio source contains no cases")
        total_exp = float(summary_row[1]) if summary_row[1] is not None else 0.0
        total_el = float(summary_row[2]) if summary_row[2] is not None else 0.0
        cum_el_pct = round(total_el / total_exp * 100.0, 2) if total_exp > 0 else None

        # 2. Monthly Trend for Spline & Dual-Bar
        monthly_rows = self._cursor().execute(
            """
            SELECT 
                ym,
                COUNT(*) as cnt,
                COALESCE(SUM(credit_amount), 0) / 1000000000.0 as disbursed,
                COALESCE(SUM(credit_amount * challenger_pd), 0) * ? / 1000000000.0 as el,
                AVG(challenger_pd) as avg_pd,
                SUM(actual_default) as defaults,
                COALESCE(SUM(credit_amount), 0) as amt,
                COALESCE(SUM(credit_amount * challenger_pd), 0) as el_lgd1,
                COALESCE(SUM(credit_amount * actual_default), 0) as loss_lgd1
            FROM v_dual_validation
            WHERE date_decision IS NOT NULL
            GROUP BY ym
            ORDER BY ym
            """,
            [lgd],
        ).fetchall()

        spline_points: list[SplineTrendPoint] = []
        dual_bars: list[DualBarPeriod] = []
        monthly_loss: list[MonthlyLossPoint] = []

        for r in monthly_rows:
            spline_points.append(
                SplineTrendPoint(
                    label=str(r[0]),
                    actual_disbursed=round(float(r[2]), 1),
                    expected_loss=round(float(r[3]), 1),
                    is_forecast=False,
                )
            )
            cnt, amt, defaults = int(r[1]), float(r[6]), int(r[5] or 0)
            monthly_loss.append(
                MonthlyLossPoint(
                    month=str(r[0]),
                    rows=cnt,
                    is_full_month=str(r[0]) not in PARTIAL_VALIDATION_MONTHS,
                    defaults=defaults,
                    disbursed_billion=round(amt / 1e9, 4),
                    expected_loss_million_at_lgd1=round(float(r[7]) / 1e6, 4),
                    actual_loss_million_at_lgd1=round(float(r[8]) / 1e6, 4),
                    expected_loss_rate_pct=round(float(r[7]) / amt * 100.0, 2) if amt > 0 else 0.0,
                    actual_loss_rate_pct=round(float(r[8]) / amt * 100.0, 2) if amt > 0 else 0.0,
                    avg_pd_pct=round(float(r[4]) * 100.0, 2),
                    actual_default_rate_pct=round(defaults / cnt * 100.0, 2) if cnt else 0.0,
                )
            )
        # Collections and forecasts have no source in the validation view.
        dual_bars = []

        # 3. Risk Tier Distribution
        tier_rows = self._cursor().execute(
            """
            SELECT 
                CASE 
                    WHEN challenger_pd < 0.03 THEN 'LOW'
                    WHEN challenger_pd < 0.08 THEN 'MEDIUM'
                    WHEN challenger_pd < 0.15 THEN 'HIGH'
                    ELSE 'CRITICAL'
                END as tier_str,
                COUNT(*) as cnt,
                COALESCE(SUM(credit_amount), 0) / 1000000000.0 as exp_b,
                AVG(challenger_pd) as avg_pd
            FROM v_dual_validation
            GROUP BY tier_str
            """
        ).fetchall()

        tier_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
        color_map = {
            "LOW": "#34d399",
            "MEDIUM": "#f2c770",
            "HIGH": "#f97316",
            "CRITICAL": "#f43f5e",
        }

        tier_dict = {
            r[0]: (int(r[1]), round(float(r[2]), 1), float(r[3]))
            for r in tier_rows
        }

        risk_dist: list[RiskTierBreakdown] = []
        for t_name in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
            if t_name in tier_dict:
                cnt, exp_val, avg_pd_val = tier_dict[t_name]
                pct = round(cnt / total_cases * 100.0, 1)
                score_val = _calculate_fico_score(avg_pd_val)
                risk_dist.append(
                    RiskTierBreakdown(
                        tier=RiskTier(t_name),
                        count=cnt,
                        percentage=pct,
                        total_exposure=exp_val,
                        avg_score=score_val,
                        color_token=color_map[t_name],
                    )
                )
        # 4. Calendar Activity Heatmap: one cell per real date; intensity relative to the busiest single date
        day_rows = self._cursor().execute("""
            SELECT strftime(date_decision, '%Y-%m-%d') AS day_date,
                   COUNT(*) AS cnt, AVG(challenger_pd) AS avg_pd
            FROM v_dual_validation
            WHERE date_decision IS NOT NULL
            GROUP BY day_date ORDER BY day_date
        """).fetchall()
        max_daily_cnt = max((int(r[1]) for r in day_rows), default=0)
        calendar_heatmap: list[HeatmapDay] = [
            HeatmapDay(
                day=int(str(r[0])[-2:]),
                date_str=str(r[0]),
                application_count=int(r[1]),
                avg_pd=round(float(r[2]), 4),
                intensity_level=min(4, int(int(r[1]) / max_daily_cnt * 4)) if max_daily_cnt else 0,
            )
            for r in day_rows
        ]

        # 5. Model Divergence Count & DSR count
        div_row = self._cursor().execute(
            """
            SELECT 
                SUM(CASE 
                    WHEN (champion_pd < 0.03 AND challenger_pd >= 0.03)
                      OR (champion_pd < 0.15 AND challenger_pd >= 0.15)
                      OR (champion_pd >= 0.15 AND challenger_pd < 0.15)
                    THEN 1 ELSE 0 END) as divergence_count,
                SUM(CASE WHEN dsr > 0.40 THEN 1 ELSE 0 END) as dsr_warning_count,
                SUM(CASE WHEN dsr > 0.60 THEN 1 ELSE 0 END) as dsr_critical_count
            FROM v_dual_validation
            """
        ).fetchone()

        # Divergence and DSR counts are query-derived; editorial insight cards,
        # underwriting capacity and notifications have no verified source.
        div_cnt = int(div_row[0]) if div_row and div_row[0] is not None else 0
        dsr_warn_cnt = int(div_row[1]) if div_row and div_row[1] is not None else 0
        dsr_crit_cnt = int(div_row[2]) if div_row and div_row[2] is not None else 0
        noticed_insights = []
        underwriting_capacity = None
        alerts = []

        # 6. Score Distribution Bins (Single-Pass GROUP BY over tbl_dual_validation)
        score_bins_meta = [
            (0, "300-449", 300, 449),
            (1, "450-499", 450, 499),
            (2, "500-549", 500, 549),
            (3, "550-599", 550, 599),
            (4, "600-649", 600, 649),
            (5, "650-699", 650, 699),
            (6, "700-749", 700, 749),
            (7, "750-850", 750, 850),
        ]

        bin_rows = self._cursor().execute(
            """
            SELECT 
                CASE 
                    WHEN challenger_pd >= 0.20 THEN 0
                    WHEN challenger_pd >= 0.15 THEN 1
                    WHEN challenger_pd >= 0.10 THEN 2
                    WHEN challenger_pd >= 0.06 THEN 3
                    WHEN challenger_pd >= 0.04 THEN 4
                    WHEN challenger_pd >= 0.025 THEN 5
                    WHEN challenger_pd >= 0.015 THEN 6
                    ELSE 7
                END as bin_idx,
                COUNT(*) as total_c,
                SUM(CASE WHEN challenger_pd >= 0.08 THEN 1 ELSE 0 END) as bad_c,
                SUM(CASE WHEN challenger_pd < 0.08 THEN 1 ELSE 0 END) as good_c
            FROM tbl_dual_validation
            GROUP BY bin_idx
            """
        ).fetchall()
        bin_map = {int(r[0]): (int(r[1]), int(r[2] or 0), int(r[3] or 0)) for r in bin_rows}

        score_distribution: list[ScoreDistributionBin] = []
        for b_idx, s_label, s_min, s_max in score_bins_meta:
            tot, bad, good = bin_map.get(b_idx, (0, 0, 0))
            b_rate = round((bad / tot * 100.0) if tot > 0 else 0.0, 1)
            share = round((tot / total_cases * 100.0) if total_cases > 0 else 0.0, 1)
            score_distribution.append(
                ScoreDistributionBin(
                    score_range=s_label,
                    min_score=s_min,
                    max_score=s_max,
                    good_count=good,
                    bad_count=bad,
                    total_count=tot,
                    bad_rate_pct=b_rate,
                    approval_share_pct=share,
                )
            )

        # 7. Risk Migration Matrix 4x4 (Uses pre-computed tiers)
        mig_rows = self._cursor().execute(
            """
            SELECT 
                champion_tier as champ_tier,
                challenger_tier as chall_tier,
                COUNT(*) as cnt,
                COALESCE(SUM(credit_amount), 0) / 1000000000.0 as exp_b
            FROM tbl_dual_validation
            GROUP BY champ_tier, chall_tier
            """
        ).fetchall()

        tier_weights = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
        mig_dict = {(r[0], r[1]): (int(r[2]), round(float(r[3]), 1)) for r in mig_rows}
        migration_matrix: list[MigrationCell] = []
        for c1 in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
            for c2 in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
                cnt, exp_b = mig_dict.get((c1, c2), (0, 0.0))
                pct = round((cnt / total_cases * 100.0) if total_cases > 0 else 0.0, 1)
                if tier_weights[c1] == tier_weights[c2]:
                    m_type = "AGREED"
                elif tier_weights[c2] > tier_weights[c1]:
                    m_type = "DOWNGRADE"
                else:
                    m_type = "UPGRADE"
                migration_matrix.append(
                    MigrationCell(
                        champion_tier=c1,
                        challenger_tier=c2,
                        count=cnt,
                        percentage=pct,
                        total_exposure_billion=exp_b,
                        migration_type=m_type,
                    )
                )

        # 8. Demographic & Financial Segment Risks (Single-Pass UNION ALL over tbl_dual_validation)
        seg_rows = self._cursor().execute(
            """
            (
                SELECT 
                    'AGE' as cat,
                    CASE 
                        WHEN applicant_age < 25 THEN 'Dưới 25 tuổi'
                        WHEN applicant_age < 35 THEN '25 - 34 tuổi'
                        WHEN applicant_age < 50 THEN '35 - 49 tuổi'
                        ELSE 'Từ 50 tuổi trở lên'
                    END as seg_name,
                    COUNT(*) as cnt,
                    AVG(challenger_pd) as avg_pd,
                    AVG(credit_amount) as avg_amt,
                    AVG(dsr) * 100.0 as avg_dsr,
                    SUM(CASE WHEN challenger_pd >= 0.08 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as hr_pct
                FROM tbl_dual_validation
                WHERE applicant_age IS NOT NULL
                GROUP BY seg_name
                ORDER BY cnt DESC
            )
            UNION ALL
            (
                SELECT 
                    'INCOME' as cat,
                    CASE 
                        WHEN primary_income < 35000 THEN 'Dưới 35.000 đơn vị gốc'
                        WHEN primary_income < 50000 THEN '35.000 - 50.000 đơn vị gốc'
                        WHEN primary_income < 70000 THEN '50.000 - 70.000 đơn vị gốc'
                        ELSE 'Từ 70.000 đơn vị gốc'
                    END as seg_name,
                    COUNT(*) as cnt,
                    AVG(challenger_pd) as avg_pd,
                    AVG(credit_amount) as avg_amt,
                    AVG(dsr) * 100.0 as avg_dsr,
                    SUM(CASE WHEN challenger_pd >= 0.08 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as hr_pct
                FROM tbl_dual_validation
                WHERE primary_income IS NOT NULL
                GROUP BY seg_name
                ORDER BY cnt DESC
            )
            UNION ALL
            (
                SELECT 
                    'EDUCATION' as cat,
                    CASE 
                        WHEN education_level = 'a55475b1' THEN 'Phổ thông trung học'
                        WHEN education_level = 'P97_36_170' THEN 'Cao đẳng / Trung cấp'
                        WHEN education_level = 'P33_146_175' THEN 'Đại học & Sau ĐH'
                        WHEN education_level = 'P106_81_188' THEN 'Dưới phổ thông'
                        ELSE 'Khác / Chưa xác định'
                    END as seg_name,
                    COUNT(*) as cnt,
                    AVG(challenger_pd) as avg_pd,
                    AVG(credit_amount) as avg_amt,
                    AVG(dsr) * 100.0 as avg_dsr,
                    SUM(CASE WHEN challenger_pd >= 0.08 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as hr_pct
                FROM tbl_dual_validation
                GROUP BY seg_name
                ORDER BY cnt DESC
                LIMIT 5
            )
            UNION ALL
            (
                SELECT 
                    'HOUSING' as cat,
                    CASE 
                        WHEN income_source_type = 'PRIVATE_SECTOR_EMPLOYEE' THEN 'Nhân viên tư nhân'
                        WHEN income_source_type = 'SALARIED_GOVT' THEN 'Công chức / Nhà nước'
                        WHEN income_source_type = 'EMPLOYED' THEN 'Lao động có hợp đồng'
                        WHEN income_source_type = 'RETIRED_PENSIONER' THEN 'Hưu trí'
                        WHEN income_source_type = 'SELFEMPLOYED' THEN 'Kinh doanh tự do'
                        ELSE 'Khác / Tự do'
                    END as seg_name,
                    COUNT(*) as cnt,
                    AVG(challenger_pd) as avg_pd,
                    AVG(credit_amount) as avg_amt,
                    AVG(dsr) * 100.0 as avg_dsr,
                    SUM(CASE WHEN challenger_pd >= 0.08 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as hr_pct
                FROM tbl_dual_validation
                WHERE income_source_type IS NOT NULL
                GROUP BY seg_name
                ORDER BY cnt DESC
                LIMIT 5
            )
            """
        ).fetchall()

        segment_risks: list[SegmentRiskMetric] = []
        for r in seg_rows:
            cnt = int(r[2])
            segment_risks.append(
                SegmentRiskMetric(
                    segment_category=str(r[0]),
                    segment_name=str(r[1]),
                    count=cnt,
                    percentage=round(cnt / total_cases * 100.0, 1),
                    avg_pd=round(float(r[3]), 4),
                    avg_score=_calculate_fico_score(float(r[3])),
                    avg_credit_amount_million=round(float(r[4] or 0) / 1_000_000.0, 1),
                    avg_credit_amount=round(float(r[4] or 0)),
                    avg_dsr=round(float(r[5] or 0.0), 1),
                    high_risk_share_pct=round(float(r[6] or 0), 1),
                )
            )

        # Real Average DSR from summary_row (converted from unit ratio to percentage)
        actual_avg_dsr = round(float(summary_row[4]) * 100.0, 1) if summary_row[4] is not None else None

        # Real first sample case score from database
        sample_case_score = None
        sample_row = self._cursor().execute(
            """
            SELECT case_id, champion_pd, challenger_pd, challenger_raw_pd 
            FROM tbl_dual_validation 
            WHERE case_id IS NOT NULL 
            ORDER BY case_id ASC 
            LIMIT 1
            """
        ).fetchone()
        if sample_row:
            s_cid = int(sample_row[0])
            s_cpd = float(sample_row[1])
            s_chpd = float(sample_row[2])
            champ_det = _build_model_score_detail(s_cpd, raw_pd=s_cpd)
            chall_det = _build_model_score_detail(s_chpd, raw_pd=float(sample_row[3]), calibrated_pd=s_chpd)
            sample_case_score = DualModelScore(
                case_id=s_cid,
                champion=champ_det,
                challenger=chall_det,
                score_delta=chall_det.score - champ_det.score,
                pd_delta=round(s_chpd - s_cpd, 4),
                recommendation_divergence=champ_det.recommendation != chall_det.recommendation,
            )

        # 9. Liquidity Buffer Tiers (D08 Cashflow & D01 Credit History)
        liq_rows = self._cursor().execute(
            f"""
            SELECT 
                CASE 
                    WHEN has_deposit = 1 OR has_debitcard = 1 THEN 'Tầng 1: Đệm thanh khoản (Có Sổ tiết kiệm/Thẻ ghi nợ)'
                    WHEN d01_applprev_record_count >= 2 THEN 'Tầng 2: Thâm niên cao (>=2 khoản vay trước)'
                    WHEN d01_applprev_record_count = 1 THEN 'Tầng 3: Thâm niên cơ bản (1 khoản vay trước)'
                    ELSE 'Tầng 4: Hồ sơ mới (0 quan hệ tín dụng cũ)'
                END as tier,
                COUNT(*) as cnt,
                ROUND(COUNT(*) * 100.0 / {total_cases}, 1) as pct,
                ROUND(AVG(challenger_pd) * 100.0, 2) as pd,
                ROUND(AVG(actual_default) * 100.0, 2) as actual_dr
            FROM tbl_dual_validation
            WHERE has_deposit IS NOT NULL AND has_debitcard IS NOT NULL
              AND d01_applprev_record_count IS NOT NULL
            GROUP BY 1
            ORDER BY 4 ASC
            """
        ).fetchall() if (self._available_feature_tables.get("d01") and self._available_feature_tables.get("d08")) else []
        liquidity_tiers: list[RiskAnalyticsBucket] = [
            RiskAnalyticsBucket(
                bucket_label=str(r[0]),
                count=int(r[1]),
                percentage=float(r[2]),
                predicted_pd_pct=float(r[3]),
                actual_default_pct=float(r[4]),
            )
            for r in liq_rows
        ]

        # 10. Bureau Query Velocity & Overdue (D02 Bureau Summary & D05 Bureau A)
        bureau_rows = self._cursor().execute(
            f"""
            SELECT 
                CASE 
                    WHEN bureau_queries_past_30d = 0 THEN '0 lượt tra cứu (Bình thường)'
                    WHEN bureau_queries_past_30d BETWEEN 1 AND 2 THEN '1 - 2 lượt tra cứu (Trung bình)'
                    WHEN bureau_queries_past_30d BETWEEN 3 AND 5 THEN '3 - 5 lượt tra cứu (Đáng chú ý)'
                    ELSE 'Trên 5 lượt (Khát tín dụng cấp tính)'
                END as q_bucket,
                COUNT(*) as cnt,
                ROUND(COUNT(*) * 100.0 / {total_cases}, 1) as pct,
                ROUND(AVG(challenger_pd) * 100.0, 2) as pd,
                ROUND(AVG(actual_default) * 100.0, 2) as actual_dr,
                ROUND(SUM(CASE WHEN cba_active_overdue_max > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as overdue_pct
            FROM tbl_dual_validation
            WHERE bureau_queries_past_30d IS NOT NULL AND cba_active_overdue_max IS NOT NULL
            GROUP BY 1
            ORDER BY MIN(bureau_queries_past_30d) ASC
            """
        ).fetchall() if (self._available_feature_tables.get("d02") and self._available_feature_tables.get("d05")) else []
        bureau_velocity: list[RiskAnalyticsBucket] = [
            RiskAnalyticsBucket(
                bucket_label=str(r[0]),
                count=int(r[1]),
                percentage=float(r[2]),
                predicted_pd_pct=float(r[3]),
                actual_default_pct=float(r[4]),
                secondary_metric_pct=float(r[5]),
            )
            for r in bureau_rows
        ]

        # 11. Anti-Fraud & Rejection Signals (D07 Static App & D01 Prev DPD)
        fraud_rows = self._cursor().execute(
            f"""
            SELECT 
                CASE 
                    WHEN static_rejected_applications_9m >= 2 OR static_same_mobile_person_count > 2 THEN 'Cảnh báo Gian lận cao (Từ chối >=2 hoặc Trùng SĐT >2)'
                    WHEN static_rejected_applications_9m = 1 OR static_same_mobile_person_count = 2 THEN 'Cảnh báo Nhẹ (Từ chối 1 lần / Trùng SĐT = 2)'
                    WHEN prev_max_dpd > 5 THEN 'Lịch sử Trễ hạn Nội bộ (DPD > 5 ngày)'
                    ELSE 'Hồ sơ Chuẩn (Không phát hiện cảnh báo)'
                END as sig,
                COUNT(*) as cnt,
                ROUND(COUNT(*) * 100.0 / {total_cases}, 1) as pct,
                ROUND(AVG(challenger_pd) * 100.0, 2) as pd,
                ROUND(AVG(actual_default) * 100.0, 2) as actual_dr
            FROM tbl_dual_validation
            WHERE static_rejected_applications_9m IS NOT NULL
              AND static_same_mobile_person_count IS NOT NULL AND prev_max_dpd IS NOT NULL
            GROUP BY 1
            ORDER BY 4 ASC
            """
        ).fetchall() if (self._available_feature_tables.get("d01") and self._available_feature_tables.get("d07")) else []
        antifraud_signals: list[RiskAnalyticsBucket] = [
            RiskAnalyticsBucket(
                bucket_label=str(r[0]),
                count=int(r[1]),
                percentage=float(r[2]),
                predicted_pd_pct=float(r[3]),
                actual_default_pct=float(r[4]),
            )
            for r in fraud_rows
        ]

        # 12. 10-Decile Lift & Calibration Curve (Challenger vs Champion vs Actual)
        decile_rows = self._cursor().execute(
            """
            WITH deciles AS (
                SELECT 
                    NTILE(10) OVER (ORDER BY challenger_pd ASC) as decile,
                    champion_pd,
                    challenger_pd,
                    actual_default
                FROM tbl_dual_validation
            )
            SELECT 
                decile,
                COUNT(*) as cnt,
                ROUND(AVG(champion_pd) * 100.0, 2) as champ_pd,
                ROUND(AVG(challenger_pd) * 100.0, 2) as chall_pd,
                ROUND(AVG(actual_default) * 100.0, 2) as actual_dr,
                SUM(actual_default) as bad_cnt
            FROM deciles
            GROUP BY decile
            ORDER BY decile ASC
            """
        ).fetchall()
        total_bads = sum(int(r[5] or 0) for r in decile_rows) or 1
        cum_bads = 0
        decile_calibration: list[DecileCalibrationPoint] = []
        for r in decile_rows:
            b_cnt = int(r[5] or 0)
            cum_bads += b_cnt
            decile_calibration.append(
                DecileCalibrationPoint(
                    decile=int(r[0]),
                    count=int(r[1]),
                    champion_pd_pct=float(r[2]),
                    challenger_pd_pct=float(r[3]),
                    actual_default_pct=float(r[4]),
                    actual_defaults_count=b_cnt,
                    cumulative_bad_capture_pct=round(cum_bads / total_bads * 100.0, 2),
                )
            )

        response = PortfolioInsightsResponse(
            total_portfolio_exposure_billion=round(total_exp, 1),
            cumulative_expected_loss_pct=cum_el_pct,
            assumed_lgd=lgd,
            avg_dsr=actual_avg_dsr,
            sample_case_score=sample_case_score,
            spline_trend=spline_points,
            dual_bar_data=dual_bars,
            risk_distribution=risk_dist,
            calendar_heatmap=calendar_heatmap,
            noticed_insights=noticed_insights,
            underwriting_capacity=underwriting_capacity,
            alerts=alerts,
            score_distribution=score_distribution,
            migration_matrix=migration_matrix,
            segment_risks=segment_risks,
            liquidity_tiers=liquidity_tiers,
            bureau_velocity=bureau_velocity,
            antifraud_signals=antifraud_signals,
            decile_calibration=decile_calibration,
            monthly_loss_trend=monthly_loss,
        )
        self._portfolio_insights_cache = response
        return response

    def get_cutoff_simulation(self) -> CutoffSimulationResponse:
        """Retention-rate simulation, computed once (concurrent first callers wait for the same result)."""
        cached = self._cutoff_sim_cache
        if cached is not None:
            return cached
        with self._cutoff_lock:
            if self._cutoff_sim_cache is None:
                self._cutoff_sim_cache = self._compute_cutoff_simulation()
            return self._cutoff_sim_cache

    def _compute_cutoff_simulation(self) -> CutoffSimulationResponse:
        """Keep the k lowest-PD cases per model, k = (N*r + 50) // 100, order (pd ASC, case_id ASC); read-only."""
        if not self._has_dual_data:
            raise SourceUnavailableError("Cut-off simulation source unavailable")
        months = list(CUTOFF_SIM_MONTHS)
        cols = self._cursor().execute(
            f"""
            SELECT case_id, challenger_pd, champion_pd, actual_default, credit_amount
            FROM tbl_dual_validation
            WHERE ym IN ({', '.join(['?'] * len(months))})
            """,
            months,
        ).fetchnumpy()
        case_id = np.asarray(cols["case_id"], dtype=np.int64)
        y = np.asarray(cols["actual_default"], dtype=np.float64)
        amt = np.asarray(cols["credit_amount"], dtype=np.float64)
        n = int(case_id.size)
        if n == 0 or np.isnan(amt).any():
            raise SourceUnavailableError("Cut-off simulation source has no rows or a null credit amount")
        total_defaults = int(y.sum())
        total_exposure = float(amt.sum())
        total_loss = float((amt * y).sum())

        def curve(pd_arr: np.ndarray) -> list[CutoffGridPoint]:
            order = np.lexsort((case_id, pd_arr))  # primary key pd, tie-break case_id
            p, yy, a = pd_arr[order], y[order], amt[order]
            c_def, c_amt = np.cumsum(yy), np.cumsum(a)
            c_el, c_loss = np.cumsum(a * p), np.cumsum(a * yy)
            points = []
            for r in range(1, 101):
                k = (n * r + 50) // 100  # integer half-up: identical in Python, DuckDB and JS
                kept_def = int(c_def[k - 1])
                kept_loss = float(c_loss[k - 1])
                points.append(CutoffGridPoint(
                    retention_pct=r, pd_cutoff=round(float(p[k - 1]), 6), kept_cases=k, rejected_cases=n - k,
                    kept_defaults=kept_def, caught_defaults=total_defaults - kept_def,
                    bad_capture_rate_pct=round((total_defaults - kept_def) / total_defaults * 100.0, 4) if total_defaults else 0.0,
                    kept_default_rate_pct=round(kept_def / k * 100.0, 4),
                    kept_exposure=round(float(c_amt[k - 1]), 2), rejected_exposure=round(total_exposure - float(c_amt[k - 1]), 2),
                    kept_el_lgd1=round(float(c_el[k - 1]), 2), kept_actual_loss_lgd1=round(kept_loss, 2),
                    avoided_actual_loss_lgd1=round(total_loss - kept_loss, 2),
                ))
            return points

        return CutoffSimulationResponse(
            months=months,
            total_cases=n,
            total_defaults=total_defaults,
            total_exposure=round(total_exposure, 2),
            total_actual_loss_lgd1=round(total_loss, 2),
            default_lgd=float(self.config.default_lgd),
            retention_rule="k = (N * r + 50) // 100; order (pd ASC, case_id ASC)",
            challenger=curve(np.asarray(cols["challenger_pd"], dtype=np.float64)),
            champion=curve(np.asarray(cols["champion_pd"], dtype=np.float64)),
            ranking_note_vi=(
                "So sánh hai mô hình chỉ bằng chỉ số dựa trên vỡ nợ thực tế (tỷ lệ bắt nợ xấu, tổn thất thực tế giữ lại/tránh được). "
                "Tổn thất dự kiến (EL) là ước tính riêng theo hiệu chỉnh của từng mô hình — không dùng để xếp hạng."
            ),
            selection_bias_note_vi=(
                "Tỷ lệ giữ lại được tính trên danh mục đã giải ngân trong lịch sử (có selection bias): "
                "không biết kết quả của hồ sơ từng bị từ chối, nên đây không phải tỷ lệ phê duyệt thực tế."
            ),
            readonly_policy_note_vi=(
                "Chỉ đọc (DEC-FINAL-TEST-001): giả lập không thay đổi ngưỡng, mô hình hay khuyến nghị đang phục vụ. "
                "Tính trên 3 tháng đủ ngày 01–03/2020 của tập VALIDATION."
            ),
        )

