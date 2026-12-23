"""SPEC-V5-PIT-REMEDIATION-V3 / DEC-EXP-010, AC-2: predictor contract, reconstruction SQL, fail-closed preflight, canonical plan hash.

Synthetic data and temporary git repositories only; no real matrix, Silver table or VALIDATION row is read.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from credit_risk.models import v5_pit_remediation as R
from credit_risk.models import v5_sr11_7_clean as S
from credit_risk.models.dataset import get_feature_metadata

FEATURES = list(get_feature_metadata(wave=4).all_feature_columns)


# ---------------------------------------------------------------- (a) predictor contract
def test_feature_counts_and_membership() -> None:
    lists = {c: R.select_features(FEATURES, c) for c in R.FIT_CONFIGS}
    assert {c: len(v) for c, v in lists.items()} == {"A_repro": 134, "B": 130, "B_R": 131, "C": 113}
    assert lists["A_repro"] == FEATURES
    for c, feats in lists.items():
        assert len(set(feats)) == len(feats)
        assert set(R.AVAILABLE10) <= set(feats)
        assert (R.RECON in feats) == (c in ("B_R", "C"))
        if c != "A_repro":
            assert not set(R.CONFIRMED4) & set(feats)
    assert not set(R.UNRESOLVED18) & set(lists["C"])
    assert set(R.UNRESOLVED18) <= set(lists["B"]) and set(R.UNRESOLVED18) <= set(lists["B_R"])
    assert lists["B_R"] == lists["B"] + [R.RECON]
    assert len(R.CONFIRMED4) == 4 and len(R.UNRESOLVED18) == 18 and len(R.AVAILABLE10) == 10


def test_select_features_rejects_unknown_config_and_bad_input() -> None:
    with pytest.raises(ValueError):
        R.select_features(FEATURES, "D")
    with pytest.raises(ValueError):
        R.select_features(FEATURES[:-1], "B")


# ---------------------------------------------------------------- (b) reconstruction SQL on synthetic rows
T0 = date(2019, 6, 15)


def _recon(rows: list[tuple[int, date | None, str]], ids: list[int]) -> pd.DataFrame:
    con = duckdb.connect()
    src = pd.DataFrame(rows, columns=["case_id", "creationdate_885D", "status_219L"])
    src["creationdate_885D"] = src["creationdate_885D"].astype(str)  # Silver stores dates as text; TRY_CAST in SQL
    con.register("src", src)
    out = R.reconstruct(con, pd.DataFrame({"case_id": ids, "t0": [T0] * len(ids)}))
    con.close()
    return out


def test_reconstruction_window_boundaries_and_statuses() -> None:
    d = lambda k: T0 + timedelta(days=k)  # noqa: E731
    rows = [(1, d(0), "K"), (1, d(1), "D"), (1, d(-30), "D"), (1, d(-31), "A"), (1, d(-1), "T"), (1, d(-15), "N"),
            (2, d(5), "K"), (3, None, "D"), (99, d(-1), "K")]
    out = _recon(rows, [3, 1, 2, 4])
    assert out["case_id"].tolist() == [3, 1, 2, 4]  # same order as ids; id 99 is not in the list and does not appear
    assert dict(zip(out["case_id"], out[R.RECON])) == {1: 3, 2: 0, 3: 0, 4: 0}  # T0-30, T0-15, T0-1 counted, every status
    assert out[R.RECON].dtype == np.int64


def test_reconstruction_sql_reads_only_creation_date() -> None:
    for sql in (R.RECON_ROWS_SQL, R.RECON_SQL):
        src_cols = set(re.findall(r"\ba\.(\w+)", sql))
        assert src_cols == {"case_id", "creationdate_885D"}
        assert not re.search(r"status|amount|_\d+A\b|debt|balance|rejectreason", sql, flags=re.I)


# ---------------------------------------------------------------- (c) fail-closed preflight on a temporary repository
def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    for rel in ("frontend/a.ts", "src/credit_risk/api/x.py", "DATA_LOCK.json", "models/challenger_v5/model.txt",
                "models/challenger_v5/calibrated/c.json", "docs/plans/.keep", "docs/handoffs/.keep"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(rel, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    (repo / R.PLAN_PATH).write_bytes(b"# plan\nbody\n")
    snap = R.snapshot_protected(repo)
    blob = (json.dumps(snap, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")
    (repo / R.BASELINE_PATH).write_bytes(blob)
    plan_sha = R.plan_sha256((repo / R.PLAN_PATH).read_bytes())
    (repo / "DECISIONS.md").write_text(
        f"# D\n\n## {R.DEC_ID} - test\n\n- Choice: plan `{plan_sha}`.\n- Baseline pin: `{R.raw_sha256(blob)}`\n- Status: ACCEPTED\n\n## OTHER\n",
        encoding="utf-8")
    return repo


def _listing(repo: Path) -> set[str]:
    return {p.relative_to(repo).as_posix() for p in repo.rglob("*") if ".git" not in p.parts}


def _refuses(repo: Path) -> None:
    before = _listing(repo)
    with pytest.raises(ValueError):
        R.preflight(repo)
    assert _listing(repo) == before  # nothing created, nothing deleted


def test_preflight_passes_on_untouched_repo(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    assert R.preflight(repo)["baseline_pin"] == R.raw_sha256((repo / R.BASELINE_PATH).read_bytes())


def test_preflight_refuses_non_empty_output(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / R.OUT_DIR).mkdir(parents=True)
    (repo / R.OUT_DIR / "old.txt").write_text("x", encoding="utf-8")
    _refuses(repo)
    assert (repo / R.OUT_DIR / "old.txt").exists()


def test_preflight_refuses_existing_report(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / R.REPORT_STEM).parent.mkdir(parents=True)
    (repo / (R.REPORT_STEM + ".json")).write_text("{}", encoding="utf-8")
    _refuses(repo)


@pytest.mark.parametrize("mutate", ["status", "plan", "pin_missing"])
def test_preflight_refuses_bad_dec(tmp_path: Path, mutate: str) -> None:
    repo = _repo(tmp_path)
    p = repo / "DECISIONS.md"
    text = p.read_text(encoding="utf-8")
    if mutate == "status":
        text = text.replace("Status: ACCEPTED", "Status: PROPOSED")
    elif mutate == "plan":
        (repo / R.PLAN_PATH).write_bytes(b"# plan\nbody changed\n")
    else:
        text = re.sub(r"- Baseline pin: `[0-9a-f]{64}`", "- Baseline pin: PENDING", text)
    p.write_text(text, encoding="utf-8")
    _refuses(repo)


def test_preflight_refuses_missing_or_modified_baseline(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    b = repo / R.BASELINE_PATH
    blob = b.read_bytes()
    b.write_bytes(blob.replace(b'"head"', b'"head" ', 1))
    _refuses(repo)
    b.unlink()
    _refuses(repo)


@pytest.mark.parametrize("change", ["modified", "staged", "untracked", "artifact"])
def test_preflight_refuses_protected_path_change(tmp_path: Path, change: str) -> None:
    repo = _repo(tmp_path)
    if change == "modified":
        (repo / "frontend/a.ts").write_text("edited", encoding="utf-8")
    elif change == "staged":
        (repo / "src/credit_risk/api/x.py").write_text("staged", encoding="utf-8")
        _git(repo, "add", "src/credit_risk/api/x.py")
    elif change == "untracked":
        (repo / "frontend/new.ts").write_text("new", encoding="utf-8")
    else:
        (repo / "models/challenger_v5/calibrated/c.json").write_text("{}", encoding="utf-8")
    _refuses(repo)


def test_test_rows_must_be_zero() -> None:
    manifest = {"test_rows": 5, "files": {}, "categorical_vocabulary_file": "v.json", "categorical_vocabulary_file_sha256": "x"}
    with pytest.raises(ValueError, match="test_rows"):
        S.check_manifest_against_spec(manifest)


# ---------------------------------------------------------------- (d) canonical plan hash vs raw artifact hash
def test_plan_sha256_is_line_ending_invariant_and_content_sensitive() -> None:
    lf = b"# PLAN\nline one\nline two\n"
    crlf = lf.replace(b"\n", b"\r\n")
    assert R.plan_sha256(lf) == R.plan_sha256(crlf)
    assert R.plan_sha256(lf) != R.plan_sha256(b"# PLAN\nline one\nline 2\n")
    assert R.raw_sha256(lf) != R.raw_sha256(crlf)  # data / artifact hashes are never normalised


def test_real_plan_hash_matches_its_crlf_copy() -> None:
    plan = (Path(__file__).resolve().parents[2] / R.PLAN_PATH).read_bytes()
    assert R.plan_sha256(plan) == R.plan_sha256(plan.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))


# ---------------------------------------------------------------- descriptive helpers
def test_metric_helpers_and_holm_family() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.1).astype(np.int32)
    base = rng.random(4000) * 0.3 + y * 0.2
    scores = {k: np.clip(base + rng.normal(0, s, 4000), 1e-6, 1 - 1e-6) for k, s in
              (("A", 0.01), ("B", 0.05), ("B_R", 0.04), ("C", 0.08))}
    res = R.delong_holm(y, scores)
    assert list(res) == ["B-A", "B_R-A", "C-A", "B_R-B", "C-B_R"]
    assert all(v["holm"]["p_adj"] >= v["p_value"] for v in res.values())
    dec = R.decile_table(y, scores["A"])
    assert len(dec) == 10 and sum(r["n"] for r in dec) == 4000
    m = R.metric_block(y, scores["A"])
    assert 0 <= m["roc_auc"] <= 1 and 0 <= m["ece_10"] <= 1 and m["n"] == 4000
    assert R.technical_invariants(scores["A"]) and not R.technical_invariants(np.array([np.nan]))
