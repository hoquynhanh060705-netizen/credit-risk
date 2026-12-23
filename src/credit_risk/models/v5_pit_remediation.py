"""V5 PIT remediation experiment (SPEC-V5-PIT-REMEDIATION-V3, DEC-EXP-010). POST-LOCKBOX EXPLORATORY, promotion: NONE.

Pre-registered constants (predictor groups, configurations, the single reconstructed predictor), the fail-closed checks the runner
performs before any output (AC-0 DEC/plan pin, immutable working-tree baseline, output guard), and descriptive metric helpers.
TRAIN_FIT / TRAIN_STOP / VALIDATION only: the Lockbox TEST split is never read here.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from credit_risk.models.benchmark import _weekly_stability_block, delong_paired_test
from credit_risk.models.calibration import (
    PROB_MAX, PROB_MIN, compute_brier_score, compute_ece, compute_log_loss, compute_monthly_calibration_summary,
)
from credit_risk.models.ensemble import holm_bonferroni_correction

SPEC_ID = "SPEC-V5-PIT-REMEDIATION-V3"
DEC_ID = "DEC-EXP-010"
PLAN_PATH = "docs/plans/plan_r_p0_02_pit_remediation.md"
BASELINE_PATH = "docs/handoffs/v5_pit_remediation_baseline_working_tree.json"
OUT_DIR = "models/challenger_v5/pit_remediation"
REPORT_STEM = "reports/experiments/v5_pit_remediation_audit"
CANDIDATE = "docs/handoffs/cr_v5_pit_remediation_candidate.json"
RECON = "pit_applprev_applications_30d"
RECON_WINDOW_DAYS = 30

CONFIRMED4: tuple[str, ...] = (
    "applications_past_30d", "static_client_applications_30d", "static_rejected_applications_9m", "static_previous_rejected_credit_amount",
)
UNRESOLVED18: tuple[str, ...] = (
    "static_same_mobile_person_count", "static_previous_annuity_max", "static_historical_principal_debt_max",
    "ratio_total_debt_to_annual_income", "static_home_phone_count", "static_same_mobile_application_count", "bureau_total_debt",
    "ratio_current_debt_to_total_debt", "static_same_phone_application_count", "bureau_current_debt", "bureau_active_credits_count",
    "static_same_employer_applications_30d", "static_demographic_change_flag", "num_dependents", "static_employment_length_change_flag",
    "static_same_employer_applications_7d", "static_same_email_application_count", "ratio_balance_to_current_debt",
)
AVAILABLE10: tuple[str, ...] = (
    "requested_credit_amount", "static_credit_type", "requested_annuity", "credit_to_income_ratio", "debt_service_ratio",
    "ratio_annuity_to_monthly_income", "static_card_type", "static_application_process_type", "static_cross_sell_flag",
    "ratio_avg_balance_to_annuity",
)
FIT_CONFIGS: tuple[str, ...] = ("A_repro", "B", "B_R", "C")  # at most 4 fits, in this order
EXPECTED_N: dict[str, int] = {"A_repro": 134, "B": 130, "B_R": 131, "C": 113}
C_NAME = "Conservative Feature Subset — within R-P0-02 scope"
HOLM_PAIRS: tuple[tuple[str, str], ...] = (("B", "A"), ("B_R", "A"), ("C", "A"), ("B_R", "B"), ("C", "B_R"))
PARITY_TOL = 1e-6
# 11 static_0 date columns that define the R-P0-02 subgroups (r_p0_02_diag.py)
SUBGROUP_DATES: tuple[str, ...] = (
    "datefirstoffer_1144D", "datelastunpaid_3546854D", "dtlastpmtallstes_4499206D", "firstclxcampaign_1125D", "lastactivateddate_801D",
    "lastapplicationdate_877D", "lastapprdate_640D", "lastdelinqdate_224D", "lastrejectdate_50D", "lastrepayingdate_696D",
    "maxdpdinstldate_3546855D",
)
# Protected paths of the immutable baseline (plan §5.1); same lists as the pinned snippet.
PROTECTED_GIT: tuple[str, ...] = (
    "frontend", "src/credit_risk/api", "src/credit_risk/gold", "src/credit_risk/silver", "src/credit_risk/lockbox", "DATA_LOCK.json",
)
PROTECTED_TOP = "models/challenger_v5"
PROTECTED_REC: tuple[str, ...] = ("models/challenger_v5/sr11_7_clean", "models/challenger_v5/calibrated")


# ---------------------------------------------------------------- hashing (M1)
def plan_sha256(plan_bytes: bytes) -> str:
    """Canonical PLAN hash: CRLF -> LF, then SHA-256. Used for the plan file only."""
    return hashlib.sha256(plan_bytes.replace(b"\r\n", b"\n")).hexdigest()


def raw_sha256(data: bytes) -> str:
    """Data / model / baseline / audit artifacts: SHA-256 of the raw bytes, never normalised."""
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- AC-0, baseline, output guard
def check_dec(decisions_text: str, plan_sha: str) -> str:
    """AC-0: DEC-EXP-010 is ACCEPTED, pins this plan's canonical SHA-256 and carries a 64-hex baseline pin. Returns the pin."""
    m = re.search(rf"^## {DEC_ID} .*?(?=^## |\Z)", decisions_text, flags=re.M | re.S)
    if not m:
        raise ValueError(f"AC-0: {DEC_ID} not found in DECISIONS.md")
    sec = m.group(0)
    if not re.search(r"^- Status: ACCEPTED\b", sec, flags=re.M):
        raise ValueError(f"AC-0: {DEC_ID} status is not ACCEPTED")
    if f"`{plan_sha}`" not in sec:
        raise ValueError(f"AC-0: canonical plan SHA-256 {plan_sha} is not the one pinned in {DEC_ID}")
    pin = re.search(r"^- Baseline pin: `([0-9a-f]{64})`", sec, flags=re.M)
    if not pin:
        raise ValueError(f"AC-0: {DEC_ID} has no 64-hex Baseline pin")
    return pin.group(1)


def snapshot_protected(repo: Path) -> dict[str, Any]:
    """In-memory snapshot of the protected paths; the same algorithm as the pinned plan §5.1 snippet. Writes nothing."""
    def git(*args: str, paths: Sequence[str] = PROTECTED_GIT) -> str:
        cmd = ["git", *args] + (["--", *paths] if paths else [])
        return subprocess.run(cmd, cwd=repo, check=True, capture_output=True).stdout.decode("utf-8")

    files = sorted(set(git("ls-files", "-z", "-c", "-o", "--exclude-standard").split("\0")) - {""})
    top = repo / PROTECTED_TOP
    arts = [p for p in top.iterdir() if p.is_file()] if top.is_dir() else []
    arts += [p for d in PROTECTED_REC if (repo / d).is_dir() for p in (repo / d).rglob("*") if p.is_file()]
    return {
        "head": git("rev-parse", "HEAD", paths=[]).strip(),
        "status_porcelain_z": git("status", "--porcelain=v1", "-z", "--untracked-files=all"),
        "index_entries_z": git("ls-files", "-s", "-z"),
        "worktree_sha256": {f: file_sha256(repo / f) for f in files if (repo / f).is_file()},
        "artifact_sha256": {p.relative_to(repo).as_posix(): file_sha256(p) for p in sorted(arts)},
    }


def diff_snapshot(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Keys whose value differs; for the two SHA maps, the paths added / removed / changed."""
    out: dict[str, Any] = {}
    for key in sorted(set(baseline) | set(current)):
        b, c = baseline.get(key), current.get(key)
        if b == c:
            continue
        if isinstance(b, dict) and isinstance(c, dict):
            out[key] = {"added": sorted(set(c) - set(b)), "removed": sorted(set(b) - set(c)),
                        "changed": sorted(k for k in set(b) & set(c) if b[k] != c[k])}
        else:
            out[key] = {"baseline": b, "current": c}
    return out


def verify_baseline(repo: Path, pin: str) -> dict[str, Any]:
    """Baseline exists, its raw SHA-256 equals the DEC pin, and the protected paths still match it. Read-only."""
    path = repo / BASELINE_PATH
    if not path.is_file():
        raise ValueError(f"baseline missing: {BASELINE_PATH}")
    data = path.read_bytes()
    if raw_sha256(data) != pin:
        raise ValueError(f"baseline raw SHA-256 {raw_sha256(data)} != pin {pin} (baseline modified)")
    diff = diff_snapshot(json.loads(data.decode("utf-8")), snapshot_protected(repo))
    if diff:
        raise ValueError(f"protected paths differ from baseline: {json.dumps(diff, ensure_ascii=False)[:2000]}")
    return {"baseline_sha256": pin, "match": True}


def check_output_guard(repo: Path) -> None:
    """Output folder absent or empty; report and candidate files absent. Never deletes anything."""
    out = repo / OUT_DIR
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output guard: {OUT_DIR} is not empty")
    for rel in (REPORT_STEM + ".md", REPORT_STEM + ".json", CANDIDATE):
        if (repo / rel).exists():
            raise ValueError(f"output guard: {rel} already exists")


def preflight(repo: Path) -> dict[str, Any]:
    """Step 5 of plan §4.2, in order: AC-0 -> baseline -> output guard. Raises ValueError; creates and deletes nothing."""
    plan_sha = plan_sha256((repo / PLAN_PATH).read_bytes())
    pin = check_dec((repo / "DECISIONS.md").read_text(encoding="utf-8"), plan_sha)
    verify_baseline(repo, pin)
    check_output_guard(repo)
    return {"plan_sha256_canonical": plan_sha, "baseline_pin": pin}


# ---------------------------------------------------------------- predictors
def select_features(all_features: Sequence[str], config: str) -> list[str]:
    """Locked predictor list of a configuration: original V5 order kept, the reconstructed predictor appended last."""
    feats = list(all_features)
    if len(feats) != 134 or len(set(feats)) != 134:
        raise ValueError("expected the 134 unique V5 predictors")
    missing = [c for c in CONFIRMED4 + UNRESOLVED18 + AVAILABLE10 if c not in feats]
    if missing:
        raise ValueError(f"predictor(s) {missing} not among the V5 predictors")
    if config in ("A", "A_repro"):
        out = feats
    elif config in ("B", "B_R"):
        out = [c for c in feats if c not in CONFIRMED4] + ([RECON] if config == "B_R" else [])
    elif config == "C":
        out = [c for c in feats if c not in CONFIRMED4 and c not in UNRESOLVED18] + [RECON]
    else:
        raise ValueError(f"unknown configuration {config!r}")
    if len(out) != EXPECTED_N.get(config, 134) or len(set(out)) != len(out):
        raise ValueError(f"{config}: {len(out)} predictors, expected {EXPECTED_N.get(config, 134)}")
    return out


# ---------------------------------------------------------------- reconstruction SQL (structural PIT: creation date < T0)
# `ids(case_id, t0 DATE)` and `src(case_id, creationdate_885D)` are DuckDB relations. Only the creation date is used:
# no status, amount or balance column is read (plan §2.1).
RECON_ROWS_SQL = f"""
SELECT a.case_id, i.t0, TRY_CAST(a.creationdate_885D AS DATE) AS cd
FROM src a JOIN ids i ON a.case_id = i.case_id
WHERE TRY_CAST(a.creationdate_885D AS DATE) >= i.t0 - {RECON_WINDOW_DAYS}
  AND TRY_CAST(a.creationdate_885D AS DATE) < i.t0
"""
RECON_SQL = f"""
SELECT i.case_id, CAST(COALESCE(r.n, 0) AS BIGINT) AS {RECON}
FROM ids i LEFT JOIN (SELECT case_id, count(*) AS n FROM ({RECON_ROWS_SQL}) GROUP BY case_id) r ON r.case_id = i.case_id
"""
LEAK_SQL = f"SELECT count(*) FROM ({RECON_ROWS_SQL}) WHERE cd >= t0 OR cd IS NULL"
# AC-3 source fidelity (TRAIN_FIT only): vendor window [T0-16, T0+14] recomputed from every applprev_1 row vs applications30d_658L.
SOURCE_EQUIV_SQL = """
WITH r AS (SELECT a.case_id, count(*) FILTER (WHERE TRY_CAST(a.creationdate_885D AS DATE) BETWEEN i.t0 - 16 AND i.t0 + 14) AS c
           FROM src a JOIN ids i ON a.case_id = i.case_id GROUP BY a.case_id)
SELECT count(*), avg(CAST(COALESCE(r.c, 0) = s.applications30d_658L AS INT))
FROM ids i JOIN st s ON s.case_id = i.case_id LEFT JOIN r ON r.case_id = i.case_id
"""


def reconstruct(con: Any, ids: pd.DataFrame) -> pd.DataFrame:
    """`pit_applprev_applications_30d` for `ids` (case_id, t0) in the same row order; `src` must be registered on `con`."""
    con.register("ids_df", ids[["case_id", "t0"]])
    con.execute("CREATE OR REPLACE TEMP TABLE ids AS SELECT case_id, CAST(t0 AS DATE) AS t0 FROM ids_df")
    con.unregister("ids_df")
    rec = con.execute(RECON_SQL).df()
    leak = int(con.execute(LEAK_SQL).fetchone()[0])
    if leak:
        raise ValueError(f"AC-3: {leak} reconstructed rows with creationdate >= T0")
    out = ids[["case_id"]].merge(rec, on="case_id", how="left", validate="one_to_one")
    if len(out) != len(ids) or out[RECON].isna().any():
        raise ValueError("reconstruction lost or duplicated case_ids")
    out[RECON] = out[RECON].astype(np.int64)
    return out


# ---------------------------------------------------------------- descriptive metrics (no thresholds, no selection)
def metric_block(y: np.ndarray, pd_: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int32)
    p = np.asarray(pd_, dtype=np.float64)
    out = {"n": int(len(y)), "defaults": int(y.sum()), "default_rate": float(y.mean()), "mean_pd": float(p.mean())}
    if 0 < y.sum() < len(y):
        out.update(roc_auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)),
                   log_loss=compute_log_loss(y, p), brier=compute_brier_score(y, p), ece_10=compute_ece(y, p, 10))
        out["gini"] = 2 * out["roc_auc"] - 1
    return out


def decile_table(y: np.ndarray, pd_: np.ndarray) -> list[dict[str, float]]:
    """10 equal-count bins of the predicted PD (rank order, ties broken by position)."""
    order = np.argsort(np.asarray(pd_), kind="stable")
    rows = []
    for k, idx in enumerate(np.array_split(order, 10), start=1):
        rows.append({"decile": k, "n": int(len(idx)), "mean_pd": float(np.mean(pd_[idx])), "default_rate": float(np.mean(y[idx]))})
    return rows


def weekly_gini(y: np.ndarray, scores: dict[str, np.ndarray], dates: pd.Series) -> dict[str, Any]:
    d = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    week = ((d - d.min()).dt.days // 7).to_numpy()
    return _weekly_stability_block(np.asarray(y, dtype=int), scores, week, np.ones(len(week), dtype=bool))


def monthly_calibration(y: np.ndarray, pds: dict[str, np.ndarray], dates: pd.Series) -> list[dict[str, Any]]:
    return compute_monthly_calibration_summary(y, pds, dates)


def delong_holm(y: np.ndarray, scores: dict[str, np.ndarray]) -> dict[str, Any]:
    """Paired two-sided DeLong for the 5 pre-registered pairs, Holm family m = 5 (descriptive: VALIDATION was seen before)."""
    tests = {f"{a}-{b}": delong_paired_test(y, scores[a], scores[b]) for a, b in HOLM_PAIRS}
    holm = holm_bonferroni_correction({k: v["p_value"] for k, v in tests.items()})
    return {k: {**tests[k], "holm": holm[k]} for k in tests}


def technical_invariants(pd_: np.ndarray) -> bool:
    p = np.asarray(pd_, dtype=np.float64)
    return bool(np.isfinite(p).all() and p.min() >= PROB_MIN and p.max() <= PROB_MAX)
