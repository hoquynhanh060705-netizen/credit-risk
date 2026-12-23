"""API configuration and file paths."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from credit_risk.api.auth import DemoAccount, default_demo_accounts


@dataclass
class APIConfig:
    """Decision Support API settings."""

    # Project root
    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[3])
    dsr_safe_threshold_pct: float = 40.0
    dsr_caution_threshold_pct: float = 60.0
    # Assumed LGD for EL = PD x EAD x LGD: Basel IRB foundation value for senior unsecured retail, NOT measured on Home Credit data.
    default_lgd: float = 0.45

    # Backward compatibility paths for Champion A
    model_txt_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "champion_a" / "model.txt"
    )
    feature_list_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "champion_a" / "feature_list.json"
    )

    # Historical replay stores (fallback / legacy)
    features_parquet_path: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[3]
            / "data"
            / "processed"
            / "historical_replay_champion"
            / "features"
            / "week_010"
            / "20261007T045435_68243d650776"
            / "features.parquet"
        )
    )
    predictions_parquet_path: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[3]
            / "data"
            / "processed"
            / "historical_replay_champion"
            / "predictions"
            / "week_010"
            / "20261007T045435_68243d650776"
            / "predictions.parquet"
        )
    )

    # Champion A artifacts
    champion_model_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "champion_a" / "model.txt"
    )
    champion_feature_list_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "champion_a" / "feature_list.json"
    )
    champion_prep_manifest_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "champion_a" / "preprocessing_manifest.json"
    )
    champion_manifest_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "champion_a" / "manifest.json"
    )
    challenger_training_config_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "challenger_v5" / "pit_remediation" / "B" / "training_config.json"
    )
    champion_predictions_path: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[3]
            / "data"
            / "processed"
            / "model_runs"
            / "20261005T185700_73caf4be66"
            / "predictions_validation.parquet"
        )
    )

    # Serving Challenger: WEB_PROTOTYPE_MODEL = B (Gold W4 rev1, 130 features, promotion NONE)
    challenger_model_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "challenger_v5" / "pit_remediation" / "B" / "model.txt"
    )
    challenger_feature_list_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "challenger_v5" / "pit_remediation" / "B" / "feature_list.json"
    )
    challenger_vocab_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "web_prototype_b" / "categorical_vocabulary.json"
    )
    challenger_predictions_path: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[3]
            / "models"
            / "web_prototype_b"
            / "predictions_validation_serving.parquet"
        )
    )
    challenger_predictions_parity_path: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[3]
            / "models"
            / "challenger_v5"
            / "predictions_validation_sample_parity.parquet"
        )
    )

    # Serving Platt calibrator (pure JSON; optional - serving falls back to raw PD when absent)
    challenger_calibrator_params_path: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[3]
            / "models"
            / "challenger_v5"
            / "pit_remediation"
            / "B"
            / "calibrator_params.json"
        )
    )

    # Gold Wave 4 Release directory
    gold_release_w4_dir: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[4]
            / "credit-risk-data"
            / "03_gold"
            / "foundation"
            / "releases"
            / "GREL_20261118_foundation_w4_rev1"
        )
    )

    # Real CSI artifact built offline by scripts/build_stability_report.py (TRAIN_FIT vs VALIDATION 2020-01..04)
    stability_report_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "models" / "web_prototype_b" / "stability_report_train_vs_val.json"
    )

    # Per-case PIT credit history index (VALIDATION) built offline by scripts/build_validation_credit_history_index.py; absent -> available=False
    credit_history_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "data" / "processed" / "serving" / "validation_credit_history.parquet"
    )
    credit_history_cases_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "data" / "processed" / "serving" / "validation_credit_history_cases.parquet"
    )

    # Benchmark report & Candidate audit manifest
    benchmark_report_md_path: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[3]
            / "reports"
            / "benchmarks"
            / "web_prototype_b_audit.md"
        )
    )
    benchmark_report_json_path: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[3]
            / "reports"
            / "benchmarks"
            / "web_prototype_b_audit.json"
        )
    )
    candidate_manifest_path: Path = field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[3]
            / "models"
            / "web_prototype_b"
            / "candidate_manifest.json"
        )
    )

    # SQLite audit database
    audit_db_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "05_artifacts" / "audit" / "analyst_decisions.db"
    )

    # Static checker roster (checker_id -> secret token). Demo defaults; override per deployment.
    # shortcut: plaintext static roster, replace with real identity provider before production.
    checker_secrets: dict[str, str] = field(
        default_factory=lambda: {
            "checker_a": "token_chk_a_secret",
            "checker_b": "token_chk_b_secret",
            "senior_checker_02": "token_senior_02_secret",
        }
    )

    # Maker roster (ids only). Without a login session makers are not authenticated (legacy mode, auth_required=False).
    maker_roster: tuple[str, ...] = ("maker_01", "maker_02", "analyst_01")

    # Per-staff daily case limits (retail benchmark 15-30/day), counted over the local calendar day of `quota_timezone`
    maker_daily_case_limit: int = field(default_factory=lambda: int(os.environ.get("CREDIT_RISK_MAKER_DAILY_LIMIT", "20")))
    checker_daily_case_limit: int = field(default_factory=lambda: int(os.environ.get("CREDIT_RISK_CHECKER_DAILY_LIMIT", "30")))

    # Login sessions (SPEC-UI-POLISH-AUTH-GRAPH-V1.1). auth_required=True blocks decision/approval POSTs without a session (401 AUTH_REQUIRED).
    auth_required: bool = field(default_factory=lambda: os.environ.get("CREDIT_RISK_AUTH_REQUIRED", "0").strip().lower() in ("1", "true", "yes"))
    # Wave 3 Slice 3B policy guardrails. Off by default (like auth_required) so the pre-Wave-3 API tests keep their
    # contract; the demo turns them on with CREDIT_RISK_ENFORCE_GUARDRAILS=1.
    enforce_policy_guardrails: bool = field(default_factory=lambda: os.environ.get("CREDIT_RISK_ENFORCE_GUARDRAILS", "0").strip().lower() in ("1", "true", "yes"))
    # Demo switch for a CIC / Bureau source outage (BUREAU_DATA_UNAVAILABLE on every case).
    # DI-02: when on, every Maker proposal must carry a decision package and a package-less pending proposal can only be
    # rejected (B2). Off by default so the pre-DI-02 API contract and its tests are unchanged.
    require_decision_package: bool = field(default_factory=lambda: os.environ.get("CREDIT_RISK_REQUIRE_DECISION_PACKAGE", "0").strip().lower() in ("1", "true", "yes"))
    simulate_bureau_outage: bool = field(default_factory=lambda: os.environ.get("CREDIT_RISK_SIMULATE_BUREAU_OUTAGE", "0").strip().lower() in ("1", "true", "yes"))
    senior_checker_ids: tuple[str, ...] = ("senior_checker_02",)
    senior_approval_credit_amount_threshold: float = 100_000.0  # strict ">": case 42347 (100,000) stays level 1
    guardrail_dsr_max_pct: float = 60.0
    session_ttl_seconds: int = field(default_factory=lambda: int(os.environ.get("CREDIT_RISK_SESSION_TTL_SECONDS", str(8 * 3600))))
    # Demo accounts (PBKDF2 hashes only). shortcut: one shared demo password, replace with a real identity provider before production.
    demo_accounts: dict[str, DemoAccount] = field(
        default_factory=lambda: {a.username: a for a in default_demo_accounts(os.environ.get("CREDIT_RISK_DEMO_PASSWORD", "demo@2026"))}
    )
    quota_timezone: str = field(default_factory=lambda: os.environ.get("CREDIT_RISK_QUOTA_TIMEZONE", "Asia/Ho_Chi_Minh"))

    # CORS allowed origins
    cors_origins: list[str] = field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )

    def ensure_audit_dir(self) -> None:
        """Ensure audit storage directory exists."""
        self.audit_db_path.parent.mkdir(parents=True, exist_ok=True)
