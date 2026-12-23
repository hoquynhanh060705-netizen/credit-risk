"""TASK 03B-EXT, AC-1/AC-2: expected values of PLAN §8 on synthetic data. No model is fitted, no real prediction file is read."""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from credit_risk.evaluation import fundamentals_diagnostics as F
from credit_risk.evaluation import multimodel_diagnostics as M
from credit_risk.models.benchmark import delong_paired_test
from credit_risk.models.calibration import compute_ece, compute_log_loss

P = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 0.70, 0.90])  # the 8-record addendum example
Y = np.array([0, 0, 1, 0, 0, 1, 0, 1], dtype=np.int32)


# ---------------------------------------------------------------- top-q
def test_topq_with_ties_and_row_order() -> None:
    s, y = np.array([0.9, 0.5, 0.5, 0.5, 0.1]), np.array([1, 1, 0, 0, 0])
    r = M.topq_capture(y, s, 0.4)
    assert r["captured"] == pytest.approx(4 / 3, abs=1e-12) and r["capture"] == pytest.approx(2 / 3, abs=1e-12)
    assert r["precision"] == pytest.approx(2 / 3, abs=1e-12) and r["lift"] == pytest.approx(5 / 3, abs=1e-12)
    assert r["n_tied_at_cutoff"] == 3 and r["weight_sum"] == pytest.approx(2.0, abs=1e-12)
    perm = np.array([3, 0, 4, 2, 1])
    r2 = M.topq_capture(y[perm], s[perm], 0.4)
    assert (r2["captured"], r2["capture"], r2["lift"]) == (r["captured"], r["capture"], r["lift"])


def test_topq_no_ties() -> None:
    r = M.topq_capture(Y, P, 0.25)
    assert r["captured"] == 1.0 and r["capture"] == pytest.approx(1 / 3, abs=1e-12) and r["lift"] == pytest.approx(4 / 3, abs=1e-12)


def test_topq_integer_k_at_boundary() -> None:
    r = M.topq_capture(np.array([1, 0, 1, 0]), np.array([0.8, 0.6, 0.4, 0.2]), 0.5)
    assert r["weight_sum"] == 2.0 and r["capture"] == 0.5 and r["n_tied_at_cutoff"] == 1


def test_topq_no_positives_is_undefined() -> None:
    assert M.topq_capture(np.zeros(4), np.array([0.1, 0.2, 0.3, 0.4]), 0.5)["reason_code"] == "NO_POSITIVES"


# ---------------------------------------------------------------- bootstrap
def _toy(seed: int = 3, n: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = np.round(rng.random(n) * 0.4, 3)
    b = np.round(np.clip(a + rng.normal(0, 0.05, n), 0, 1), 3)
    y = (rng.random(n) < a).astype(np.int32)
    months = np.where(np.arange(n) % 2 == 0, "2020-01", "2020-02")
    return y, a, b, months


_SETS = {"a": ("ap", "log_loss", "brier", "ece", "gap_all", "gap_m", "capture10"), "b": ("ap", "log_loss", "brier", "ece", "gap_all", "gap_m", "capture10")}


def test_bootstrap_identical_vectors_and_reproducible() -> None:
    y, a, _, months = _toy()
    r1 = M.paired_bootstrap(y, {"a": a, "b": a}, months, _SETS, 30, 20261208)
    r2 = M.paired_bootstrap(y, {"a": a, "b": a}, months, _SETS, 30, 20261208)
    for m in r1["draws"]["a"]:
        d = M.delta_draws(r1["draws"], "a", "b", m)
        assert np.all(d == 0.0) and M.percentile_ci(d) == (0.0, 0.0)
        assert r1["draws"]["a"][m].tobytes() == r2["draws"]["a"][m].tobytes()
    assert r1["degenerate"] == 0


def test_bootstrap_antisymmetry_and_point_estimates() -> None:
    y, a, b, months = _toy()
    r = M.paired_bootstrap(y, {"a": a, "b": b}, months, _SETS, 40, 7)
    for m in r["draws"]["a"]:
        assert all(M.pairing_checks(r["draws"], "a", "b", m).values())
    assert r["point"]["a"]["ap"] == pytest.approx(average_precision_score(y, a), abs=1e-15)
    assert r["point"]["a"]["capture10"] == pytest.approx(M.topq_capture(y, a, 0.10)["capture"], abs=1e-15)
    assert r["point"]["a"]["log_loss"] == pytest.approx(compute_log_loss(y, a), abs=1e-15)


def test_validate_ci_accepts_ci_not_containing_the_estimate() -> None:
    assert M.validate_ci(0.0, 0.001, 0.002) == {"valid": True, "reasons": []}


def test_validate_ci_rejects_bad_intervals() -> None:
    assert not M.validate_ci(0.15, 0.2, 0.1)["valid"]
    assert not M.validate_ci(0.15, float("nan"), 0.2)["valid"]


def test_abs_mean_counterexample_needs_no_containment() -> None:
    x = np.repeat([-1.0, 1.0], 5000)
    rng = np.random.default_rng(20261208)
    t = np.array([abs(x[rng.integers(0, len(x), len(x))].mean()) for _ in range(2000)])
    low, high = M.percentile_ci(t)
    assert abs(x.mean()) == 0.0 and np.isfinite([low, high]).all() and M.validate_ci(0.0, low, high)["valid"]


# ---------------------------------------------------------------- ECE / Murphy for constants and not
def test_ece_safe_constant_perfect_and_imperfect() -> None:
    p = np.full(8, 0.25)
    assert M.ece_safe(np.array([1, 1, 0, 0, 0, 0, 0, 0]), p) == pytest.approx(0.0, abs=1e-15)
    y3 = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    assert M.ece_safe(y3, p) == pytest.approx(0.125, abs=1e-15)
    assert compute_ece(y3, p) == 0.0  # known limit of the project helper


def test_ece_safe_non_constant_equals_helpers() -> None:
    assert M.ece_safe(Y, P, 2) == pytest.approx(0.11875, abs=1e-12) == pytest.approx(F.ece_from_bins(Y, P, 2), abs=1e-12)
    rng = np.random.default_rng(1)
    p = np.round(rng.random(5000), 2)
    y = (rng.random(5000) < p).astype(np.int32)
    assert round(M.ece_safe(y, p), 6) == compute_ece(y, p)


def test_murphy_safe_constant() -> None:
    m = M.murphy_safe(np.array([1, 1, 1, 0, 0, 0, 0, 0]), np.full(8, 0.25))
    assert (m["reliability"], m["resolution"], m["uncertainty"]) == pytest.approx((0.015625, 0.0, 0.234375), abs=1e-15)
    assert m["residual"] == pytest.approx(0.0, abs=1e-15)
    assert M.murphy_safe(Y, P, 2)["reliability"] == pytest.approx(F.murphy_decomposition(Y, P, 2)["reliability"], abs=1e-15)


# ---------------------------------------------------------------- subgroup, seeds, legacy filter
def test_subgroup_single_class_is_null_with_reason() -> None:
    y, s = np.array([0, 0, 0, 1]), np.array([0.1, 0.2, 0.3, 0.4])
    t = M.subgroup_table(y, s, s, {"only_zero": np.array([True, True, True, False]), "all": np.ones(4, bool)})
    row = t["rows"][0]
    assert row["auc"] is None and row["ap"] is None and t["nonfinite_count"] == 0
    assert {u["reason_code"] for u in t["undefined"] if u["group"] == "only_zero"} == {"SINGLE_CLASS"}
    assert t["rows"][1]["auc"] == pytest.approx(1.0)


def test_subgroup_partition_and_low_n_flag() -> None:
    rng = np.random.default_rng(0)
    n = 30_000
    s = rng.random(n)
    y = (rng.random(n) < 0.05).astype(np.int32)
    big = np.arange(n) < 25_000
    t = M.subgroup_table(y, s, s, {"big": big, "small": ~big})
    assert sum(r["n"] for r in t["rows"]) == n and sum(r["defaults"] for r in t["rows"]) == y.sum()
    assert [r["flag"] for r in t["rows"]] == ["", "LOW_N"]


def test_mean_of_seeds_and_order_check() -> None:
    ids = np.array([1, 2, 3])
    out = M.mean_of_seeds([ids, ids, ids], [np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.2, 0.3]), np.array([0.3, 0.2, 0.3])])
    assert np.allclose(out, [0.2, 0.2, 0.3], atol=1e-15)
    with pytest.raises(ValueError):
        M.mean_of_seeds([ids, ids[::-1]], [np.zeros(3), np.zeros(3)])


def test_legacy_filter() -> None:
    df = pd.DataFrame({"model": ["a", "b", "a", "c"], "case_id": [1, 1, 2, 1], "y_score": [0.1, 0.2, 0.3, 0.4]})
    assert M.legacy_filter(df, "a", 2)["case_id"].tolist() == [1, 2]
    with pytest.raises(ValueError):
        M.legacy_filter(df, "a", 3)
    with pytest.raises(ValueError):
        M.legacy_filter(pd.DataFrame({"model": ["a", "a"], "case_id": [1, 1]}), "a", 2)


# ---------------------------------------------------------------- legacy parity (V3 patch 2)
def test_legacy_metrics_follow_baseline_formulas_and_clipping_mechanism() -> None:
    from sklearn.metrics import brier_score_loss, log_loss

    m = M.legacy_probability_metrics(Y, P)
    assert m["LOG_LOSS"] == pytest.approx(log_loss(Y, P, labels=[0, 1]), abs=1e-15)
    assert m["BRIER"] == pytest.approx(brier_score_loss(Y, P), abs=1e-15)
    s = np.array([1e-9, 0.2, 0.9, 0.5])
    y = np.array([1, 0, 1, 0])
    assert M.legacy_probability_metrics(y, s)["LOG_LOSS"] != compute_log_loss(y, s)  # clipping is a protocol difference


def _published(y: np.ndarray, s: np.ndarray, shift: float = 0.0, dtype: Any = np.float64) -> dict[str, float]:
    base = M.legacy_probability_metrics(y, s.astype(dtype))
    return {k: v + shift for k, v in base.items()}


def _synthetic() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    s = rng.random(1000) * 0.3
    return (rng.random(1000) < s).astype(np.int8), s


def test_parity_f64_f32_and_unexplained() -> None:
    y, s = _synthetic()
    before = s.tobytes()
    r64 = M.legacy_parity(y, s, _published(y, s))
    assert r64["model_status"] == "PARITY_EXACT_F64" and all(v["status"] == "PARITY_EXACT_F64" for v in r64["metrics"].values())
    r32 = M.legacy_parity(y, s, _published(y, s, dtype=np.float32))
    assert r32["metrics"]["LOG_LOSS"]["status"] == "PARITY_EXACT_F32" and r32["metrics"]["BRIER"]["status"] == "PARITY_EXACT_F32"
    assert r32["metrics"]["LOG_LOSS"]["dtype_effect"] != 0 and r32["model_status"] == "PARITY_EXACT_F32"
    ru = M.legacy_parity(y, s, _published(y, s, shift=1e-6))
    assert ru["model_status"] == "PARITY_UNEXPLAINED" and ru["metrics"]["LOG_LOSS"]["status"] == "PARITY_UNEXPLAINED"
    assert s.tobytes() == before and s.dtype == np.float64 and r32["source_unchanged"]


def test_parity_numerical_band_and_clip_effect() -> None:
    y, s = _synthetic()
    r = M.legacy_parity(y, s, _published(y, s, shift=5e-10))
    assert r["model_status"] == "PARITY_NUMERICAL"
    s2 = s.copy()
    s2[0] = 1e-9
    rc = M.legacy_parity(y, s2, _published(y, s2))
    assert rc["n_clipped_low"] == 1 and rc["metrics"]["LOG_LOSS"]["clip_effect"] != 0
    assert abs(rc["metrics"]["ROC_AUC"]["clip_effect"]) <= 1e-12


# ---------------------------------------------------------------- report guard
def test_report_guard_passes_allowed_identifiers() -> None:
    assert M.report_guard("`champion_a_legacy`, Champion A và Champion A legacy; `promotion: NONE`. " + M.NOTE_NOT_SELECT)["pass"]


@pytest.mark.parametrize("phrase", ["nên chọn E08", "champion mới", "tốt nhất", "kỳ hạn 12 tháng", "thăng hạng mô hình", "mô hình thắng"])
def test_report_guard_rejects(phrase: str) -> None:
    assert not M.report_guard(f"Kết luận: {phrase}.")["pass"]


# ---------------------------------------------------------------- snapshot, layers
def _tree(root: Path) -> None:
    for rel, data in {"src/normal.py": b"a", "a/lockbox_x.bin": b"L", "b/predictions_test.parquet": b"T", "05_artifacts/mlflow.db": b"M",
                      "reports/experiments/task03b_ext_multimodel/out.json": b"O", "mlruns/0/x.yaml": b"Y"}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)


def test_snapshot_layers_and_open_is_never_called_on_restricted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _tree(tmp_path)
    opened: list[str] = []
    real = builtins.open

    def spy(file, *a, **k):  # noqa: ANN001
        opened.append(str(file).replace("\\", "/"))
        return real(file, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    cands = ["src/normal.py", "a/lockbox_x.bin", "b/predictions_test.parquet", "05_artifacts/mlflow.db",
             "reports/experiments/task03b_ext_multimodel/out.json", "mlruns/0/x.yaml"]
    snap = M.protected_snapshot(tmp_path, cands, write_scope=["reports/experiments/task03b_ext_multimodel"])
    by = {e[0]: e for e in snap}
    assert all(len(e) == 3 for e in snap)
    assert by["src/normal.py"][1] == "sha256" and len(by["src/normal.py"][2]) == 64
    for rel in ("a/lockbox_x.bin", "b/predictions_test.parquet", "05_artifacts/mlflow.db", "mlruns/0/x.yaml"):
        assert by[rel][1] == "stat" and by[rel][2].split(":")[0] == "1"
    assert "reports/experiments/task03b_ext_multimodel/out.json" not in by
    assert not any(("lockbox" in o or "predictions_test" in o or "mlflow" in o or "mlruns" in o) for o in opened)
    (tmp_path / "src/normal.py").write_bytes(b"b")
    assert M.compare_snapshots(snap, M.protected_snapshot(tmp_path, cands, write_scope=["reports/experiments/task03b_ext_multimodel"]))["changed"] == ["src/normal.py"]


def test_restricted_set_has_priority_and_layer_check_fails() -> None:
    assert all(M.is_restricted(p) for p in ("a/lockbox_x.bin", "b/predictions_test.parquet", "05_artifacts/mlflow.db", "tests/unit/x.py", "x/Latest.json"))
    assert not M.is_restricted("models/challenger_v5/predictions_validation_clean_3way.parquet")
    bad = M.check_layers(["models/x/mlflow_registry.json", "models/y/ok.parquet"], ["src/a.py"])
    assert bad["A_in_R"] == ["models/x/mlflow_registry.json"] and bad["Z1_in_R"] == []
    assert M.check_layers(["models/y/ok.parquet"], ["src/a.py"]) == {"A_in_R": [], "Z1_in_R": []}


def _deny(monkeypatch: pytest.MonkeyPatch, module: Any, name: str, suffix: str) -> None:
    """Make `module.name(path)` raise PermissionError for one path; Windows chmod cannot deny reads."""
    real = getattr(module, name)

    def guarded(path: Any = ".", *a: Any, **k: Any) -> Any:
        if str(path).replace("\\", "/").endswith(suffix):
            raise PermissionError(13, "denied", str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(module, name, guarded)


@pytest.mark.parametrize(("module", "name"), [(builtins, "open"), (os, "stat")])
def test_unreadable_file_is_recorded_and_is_an_evidence_gap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: Any, name: str) -> None:
    _tree(tmp_path)
    _deny(monkeypatch, module, name, "src/normal.py")
    snap = M.protected_snapshot(tmp_path, ["src/normal.py", "src/deleted.py"])
    assert snap == [("src/deleted.py", "missing", ""), ("src/normal.py", "unreadable", "PermissionError")]
    assert M.compare_snapshots(snap, snap)["equal"]  # equal snapshots are NOT evidence
    assert M.evidence_gaps(snap) == [("src/normal.py", "unreadable", "PermissionError")]


def test_unreadable_dir_keeps_path_and_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _tree(tmp_path)
    (tmp_path / "src/locked").mkdir()
    (tmp_path / "tests/.tmp_x").mkdir(parents=True)
    _deny(monkeypatch, os, "scandir", "src/locked")
    _deny(monkeypatch, os, "scandir", "tests/.tmp_x")
    found, errors = M.collect_candidates(tmp_path, ["git/listed.py"], ["src", "tests", "missing_dir"])
    assert "src/normal.py" in found and "git/listed.py" in found
    assert sorted(errors) == [("missing_dir", "unreadable_dir", "FileNotFoundError"), ("src/locked", "unreadable_dir", "PermissionError"),
                              ("tests/.tmp_x", "unreadable_dir", "PermissionError")]
    assert [e[0] for e in M.evidence_gaps(sorted(errors))] == ["missing_dir", "src/locked"]  # tests/.tmp* is excluded by §7.3


def test_runner_fails_ac0_and_ac8_when_equal_snapshots_lack_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
    import run_task03b_ext_multimodel as R

    gap = ("reports/x.json", "unreadable", "PermissionError")
    monkeypatch.setattr(R, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(R, "preflight", lambda: {})
    monkeypatch.setattr(R, "worktree_status", set)
    monkeypatch.setattr(R, "input_mismatches", list)
    monkeypatch.setattr(R, "take_snapshot", lambda: [gap])
    monkeypatch.setattr(R, "load_all", lambda: pytest.fail("analysis ran without Z1 evidence"))
    assert R.main() == 1
    res = json.loads((tmp_path / R.OUT / "run_blocked.json").read_text(encoding="utf-8"))
    assert res["blocked"].startswith("AC-0e")
    assert res["checks"]["AC-0"]["pass"] is False and res["checks"]["AC-0"]["evidence_gaps_s0"] == [list(gap)]
    assert res["checks"]["AC-8"]["snapshot_equal"] is True and res["checks"]["AC-8"]["pass"] is False


def test_git_listing_warning_is_a_collection_error() -> None:
    err = "warning: could not open directory 'docs/locked/': Permission denied\n"
    assert M.git_warnings(err) == [("docs/locked", "unreadable_git", err.strip())]
    assert M.git_warnings("") == []


# ---------------------------------------------------------------- DeLong precision (B1) and Holm
def test_delong_helper_precision() -> None:
    const = np.full(8, 0.5)
    d = M.delong_pair(Y, P, const)
    assert d["delta_auc_internal"] == pytest.approx(7 / 30, abs=1e-15)
    assert delong_paired_test(Y, P, const)["auc_diff"] == round(7 / 30, 6) == 0.233333
    assert abs(7 / 30 - d["auc_diff"]) <= 5e-7 + 1e-12 and d["helper_precision_ok"]
    assert roc_auc_score(Y, P) - roc_auc_score(Y, const) == pytest.approx(7 / 30, abs=1e-15)


def test_holm_keeps_m_with_not_evaluated() -> None:
    out = M.holm_family({"H1": 0.001, "H2": None, "H3": 0.02, "H4": 0.5, "H5": 0.01})
    assert len(out) == 5 and out["H2"]["p_raw"] == 1.0 and out["H1"]["p_adj"] == pytest.approx(0.005, abs=1e-15)
