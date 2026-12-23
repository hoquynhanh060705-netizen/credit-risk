"""PIT1-I02: report artifacts are built in staging and published atomically; existing artifacts survive repeats and mid-way failures (no fit)."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "experiments" / "run_gold_pit1_experiments.py"
_spec = importlib.util.spec_from_file_location("run_gold_pit1_experiments_publish", _PATH)
M = importlib.util.module_from_spec(_spec)
sys.modules["run_gold_pit1_experiments_publish"] = M
_spec.loader.exec_module(M)

from credit_risk.gold import release_pit1 as rp  # noqa: E402

N = 3000
MODELS = ("A", "B", "C125", "D126", "E108")


def synthetic_context(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y = {s: (rng.random(N) < 0.06).astype(int) for s in M.SPLITS}
    dates = {"train_stop": pd.Series(pd.to_datetime("2019-11-01") + pd.to_timedelta(rng.integers(0, 60, N), unit="D")),
             "validation": pd.Series(pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 98, N), unit="D"))}
    ids = {s: np.arange(N) + (1000 if s == "validation" else 0) for s in M.SPLITS}
    scores = {m: {"raw": {s: np.clip(rng.random(N) * 0.3 + 0.1 * y[s] + k * 0.001, 0.001, 0.999) for s in M.SPLITS}} for k, m in enumerate(MODELS)}
    for m in scores:
        scores[m]["cal"] = scores[m]["raw"]
    fits = {n: {"name": n, "profile": p, "n_features": 1, "fit_info": {}, "platt": {}, "checks": {"ok": True}} for n, p in M.CONFIGS}
    parity = {s: {"max_abs": 0.0, "pass": True} for s in M.SPLITS}
    previous = {"fits": fits, "serialization_parity": {n: parity for n, _ in M.CONFIGS}, "meta": {"peak_uss_gb": 1.0, "runtime_seconds": 2.0}}
    return {"scores": scores, "y": y, "dates": dates, "case_id": ids, "comparability": {"comparable": True, "aux_dropped": {}},
            "previous": previous, "g0_dir": Path("unused"), "model_root": None}


def make_metrics(seed: int = 0, peak: float = 1.0) -> dict:
    ctx = synthetic_context(seed)
    evaluation = M.evaluate(ctx["scores"], ctx["y"], ctx["dates"], ctx["case_id"])
    return {"labels": M.LABELS, "comparability": ctx["comparability"], "pit_status": M.pit_status_by_profile(), "evaluation": evaluation,
            "fits": ctx["previous"]["fits"], "serialization_parity": ctx["previous"]["serialization_parity"],
            "meta": {"peak_uss_gb": peak, "runtime_seconds": 2.0}, "main_repo_state_vs_g0": {"problems": [], "pass": True}}


def digest(directory: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob("*")) if p.is_file()}


def no_staging(directory: Path) -> bool:
    return not [p for p in directory.iterdir() if p.name.startswith("_staging")]


@pytest.fixture
def report_dir(tmp_path) -> Path:
    d = tmp_path / "report"
    d.mkdir()
    (d / "metrics.json").write_text('{"previous": "live metrics"}', encoding="utf-8")
    (d / "report.md").write_text("previous live report", encoding="utf-8")
    (d / "comparability.json").write_text('{"comparable": true}', encoding="utf-8")
    return d


def test_first_publication_creates_the_pair_and_keeps_the_previous_metrics_as_run1(report_dir):
    old = (report_dir / "metrics.json").read_bytes()
    M.publish_report_artifacts(report_dir, make_metrics())
    assert (report_dir / "metrics_run1_incomplete.json").read_bytes() == old
    assert "raw" in json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))["evaluation"]["per_model"]["A"]["validation"]
    assert "POST-LOCKBOX EXPLORATORY" in (report_dir / "report.md").read_text(encoding="utf-8") and no_staging(report_dir)


def test_publication_into_an_empty_directory_creates_no_run1(tmp_path):
    d = tmp_path / "fresh"
    M.publish_report_artifacts(d, make_metrics())
    assert sorted(digest(d)) == ["metrics.json", "report.md"] and no_staging(d)


def test_publishing_repeatedly_never_changes_run1_and_is_stable(report_dir):
    M.publish_report_artifacts(report_dir, make_metrics(0))
    run1, first = digest(report_dir)["metrics_run1_incomplete.json"], digest(report_dir)
    M.publish_report_artifacts(report_dir, make_metrics(0))
    again = digest(report_dir)
    assert again["metrics_run1_incomplete.json"] == run1 and again == first  # same input -> same bytes
    M.publish_report_artifacts(report_dir, make_metrics(1))
    changed = digest(report_dir)
    assert changed["metrics_run1_incomplete.json"] == run1 and changed["metrics.json"] != first["metrics.json"] and no_staging(report_dir)


def test_an_existing_run1_is_never_overwritten(report_dir):
    (report_dir / "metrics_run1_incomplete.json").write_text("ORIGINAL RUN 1", encoding="utf-8")
    before = digest(report_dir)["metrics_run1_incomplete.json"]
    for seed in (0, 1):
        M.publish_report_artifacts(report_dir, make_metrics(seed))
    assert digest(report_dir)["metrics_run1_incomplete.json"] == before


def test_failure_while_building_leaves_every_existing_file_byte_identical(report_dir):
    (report_dir / "metrics_run1_incomplete.json").write_text("ORIGINAL RUN 1", encoding="utf-8")
    before = digest(report_dir)
    missing_model = make_metrics()
    del missing_model["evaluation"]["per_model"]["C125"]  # renders fine, but the staged metrics are incomplete
    with pytest.raises(M.Blocked, match="raw-score blocks"):
        M.publish_report_artifacts(report_dir, missing_model)
    no_raw = make_metrics()
    del no_raw["evaluation"]["per_model"]["A"]["validation"]["raw"]  # the staged report cannot even be rendered
    with pytest.raises(KeyError):
        M.publish_report_artifacts(report_dir, no_raw)
    with pytest.raises(KeyError):
        M.publish_report_artifacts(report_dir, {"labels": "x"})
    assert digest(report_dir) == before and no_staging(report_dir)


def test_inconsistent_staged_pair_is_not_published(report_dir, monkeypatch):
    before = digest(report_dir)
    real, calls = M.render_report, {"n": 0}

    def flaky(metrics):  # the staged report no longer equals the rendering of the staged metrics
        calls["n"] += 1
        return real(metrics) + ("\nextra" if calls["n"] == 2 else "")

    monkeypatch.setattr(M, "render_report", flaky)
    with pytest.raises(M.Blocked, match="not consistent"):
        M.publish_report_artifacts(report_dir, make_metrics())
    assert digest(report_dir) == before and no_staging(report_dir)


def test_failure_between_the_two_replacements_restores_the_previous_files(report_dir, monkeypatch):
    (report_dir / "metrics_run1_incomplete.json").write_text("ORIGINAL RUN 1", encoding="utf-8")
    before = digest(report_dir)
    real, calls = os.replace, {"n": 0}

    def failing_second(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated failure after the first replacement")
        return real(src, dst)

    monkeypatch.setattr(M.os, "replace", failing_second)
    with pytest.raises(OSError, match="simulated"):
        M.publish_report_artifacts(report_dir, make_metrics())
    assert calls["n"] == 2
    assert digest(report_dir) == before and no_staging(report_dir)


def test_failed_first_publication_removes_the_half_published_file(tmp_path, monkeypatch):
    d = tmp_path / "fresh"
    real, calls = os.replace, {"n": 0}

    def failing_second(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated")
        return real(src, dst)

    monkeypatch.setattr(M.os, "replace", failing_second)
    with pytest.raises(OSError):
        M.publish_report_artifacts(d, make_metrics())
    assert digest(d) == {} and no_staging(d)


# ------------------------------------------------------------------------------------------- report_only itself
@pytest.fixture
def root(tmp_path, report_dir) -> Path:
    r = tmp_path / "wt"
    (r / "docs" / "handoffs").mkdir(parents=True)
    (r / rp.APPROVAL_REL).write_text("{}", encoding="utf-8")
    (r / "reports" / "experiments").mkdir(parents=True)
    report_dir.rename(r / rp.REPORT_REL)
    (r / rp.REPORT_REL / "metrics_run1_incomplete.json").write_text("ORIGINAL RUN 1", encoding="utf-8")
    (r / "models").mkdir()
    return r


def test_report_only_validates_everything_before_any_write(root):
    before = digest(root / rp.REPORT_REL)
    with pytest.raises(rp.Pit1AuthorizationError, match="no pin record"):  # the pin record for the G4 inputs does not exist in this root
        M.report_only(Path("unused-source"), root)
    assert digest(root / rp.REPORT_REL) == before and no_staging(root / rp.REPORT_REL)


def test_report_only_stops_when_validation_fails_midway(root, monkeypatch):
    before = digest(root / rp.REPORT_REL)
    monkeypatch.setattr(M.rp, "load_g4_input_pins", lambda r: {})
    monkeypatch.setattr(M.rp, "require_pit1_authorization", lambda *a, **k: (_ for _ in ()).throw(rp.Pit1AuthorizationError("tampered input")))
    with pytest.raises(rp.Pit1AuthorizationError, match="tampered"):
        M.report_only(Path("unused-source"), root)
    assert digest(root / rp.REPORT_REL) == before and no_staging(root / rp.REPORT_REL)


def test_report_only_called_repeatedly_keeps_run1_and_is_stable(root, monkeypatch):
    ctx = synthetic_context()
    ctx["model_root"] = root / "models"
    monkeypatch.setattr(M, "validate_report_inputs", lambda source, r=None: copy.deepcopy(ctx))
    monkeypatch.setattr(M, "_g0_state", lambda *a, **k: [])
    report_dir = root / rp.REPORT_REL
    run1 = digest(report_dir)["metrics_run1_incomplete.json"]
    assert M.report_only(Path("unused-source"), root) == 0
    first = digest(report_dir)
    assert M.report_only(Path("unused-source"), root) == 0
    assert M.report_only(Path("unused-source"), root) == 0
    assert digest(report_dir) == first and first["metrics_run1_incomplete.json"] == run1 and no_staging(report_dir)
    assert json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))["meta"]["report_rebuilt_from_stored_predictions"] is True


def test_report_only_failing_in_the_middle_of_publication_keeps_all_files(root, monkeypatch):
    ctx = synthetic_context()
    ctx["model_root"] = root / "models"
    monkeypatch.setattr(M, "validate_report_inputs", lambda source, r=None: copy.deepcopy(ctx))
    monkeypatch.setattr(M, "_g0_state", lambda *a, **k: [])
    report_dir = root / rp.REPORT_REL
    before = digest(report_dir)
    real, calls = os.replace, {"n": 0}

    def failing_second(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated")
        return real(src, dst)

    monkeypatch.setattr(M.os, "replace", failing_second)
    with pytest.raises(OSError):
        M.report_only(Path("unused-source"), root)
    assert digest(report_dir) == before and no_staging(report_dir)
