"""T5: comparability gate, stop-before-fit, serialization parity, output guard, report labels (PLAN V3 §4.1-4.3, R04, R07)."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "experiments" / "run_gold_pit1_experiments.py"
_spec = importlib.util.spec_from_file_location("run_gold_pit1_experiments", _PATH)
M = importlib.util.module_from_spec(_spec)
sys.modules["run_gold_pit1_experiments"] = M
_spec.loader.exec_module(M)

from credit_risk.gold import feature_contract as fc  # noqa: E402
from credit_risk.gold import release_pit1 as rp  # noqa: E402
from credit_risk.models.calibration import ProbabilityCalibrator  # noqa: E402

N = 6
LGB = {"n_estimators": 400, "learning_rate": 0.04, "num_leaves": 45, "random_state": 42}
FEATURES = [c for c in fc.V5_ORDER if c not in fc.CONFIRMED4]


def make_art(name: str = "B", **over) -> "M.Artifact":
    raw = {s: np.linspace(0.02, 0.4, N) for s in M.SPLITS}
    cal = ProbabilityCalibrator.from_dict({"method": "platt", "A": 0.98, "B": 0.03})
    art = M.Artifact(name, list(FEATURES), list(FEATURES),
                     {"lightgbm": dict(LGB), "early_stopping": "train_stop binary_logloss patience=30",
                      "gold_release_id": "GREL_20261118_foundation_w4_rev1", "best_iteration": 400},
                     {"method": "platt", "A": 0.98, "B": 0.03, "fit_dataset": "TRAIN_STOP", "fit_rows": N}, raw,
                     {s: cal.predict_proba(raw[s]) for s in M.SPLITS}, {"train_stop": np.arange(N) + 100, "validation": np.arange(N) + 200},
                     {s: None for s in M.SPLITS}, {s: None for s in M.SPLITS}, "model", {"pin:x": ("a" * 64, "a" * 64)})
    for k, v in over.items():
        setattr(art, k, v)
    return art


def make_ref() -> "M.Reference":
    ids = {"train_stop": np.arange(N) + 100, "validation": np.arange(N) + 200}
    return M.Reference(ids, {s: np.zeros(N, dtype=int) for s in M.SPLITS}, {s: np.array(["2020-01-01"] * N) for s in M.SPLITS}, dict(LGB),
                       {"train_stop": N, "validation": N})


def rescore(art, split):
    return art.raw[split]


def compare(main, aux=None):
    return M.compare_artifacts(main, aux or {}, make_ref(), rescore, [])


def failed_codes(report) -> set[str]:
    return {f["code"] for f in report["failures"]}


def test_clean_artifact_is_comparable():
    report = compare({"B": make_art()})
    assert report["comparable"] and report["failures"] == []


def test_comparability_fails_on_case_id_order():
    art = make_art()
    art.case_id["validation"] = art.case_id["validation"][::-1].copy()
    assert "CMP-2" in failed_codes(compare({"B": art}))


def test_comparability_fails_on_hyperparameter_drift():
    art = make_art()
    art.config["lightgbm"]["num_leaves"] = 46
    assert failed_codes(compare({"B": art})) == {"CMP-5"}


def test_comparability_fails_on_calibration_mismatch():
    art = make_art()
    art.cal_stored["validation"] = art.cal_stored["validation"] + 1e-9  # > 1e-12
    assert failed_codes(compare({"B": art})) == {"CMP-8"}


def test_comparability_fails_on_nonfinite_prediction():
    art = make_art()
    art.raw["train_stop"] = art.raw["train_stop"].copy()
    art.raw["train_stop"][0] = np.nan
    assert "CMP-4" in failed_codes(compare({"B": art}))


def test_comparability_fails_on_pin_label_nature_and_raw_rescoring():
    assert failed_codes(compare({"B": make_art(pins={"pin:x": ("a" * 64, "b" * 64)})})) == {"CMP-1"}
    art = make_art()
    off = lambda a, s: a.raw[s] + 1e-5  # noqa: E731
    assert failed_codes(M.compare_artifacts({"B": art}, {}, make_ref(), off, [])) == {"CMP-9"}
    assert failed_codes(compare({"B": make_art(feature_list=FEATURES[:-1])})) == {"CMP-6"}
    assert failed_codes(compare({"B": make_art(calibrator={"method": "platt", "A": -0.1, "B": 0.0, "fit_dataset": "TRAIN_STOP", "fit_rows": N})})) >= {"CMP-7"}


def test_comparability_failure_stops_before_fit(tmp_path):
    art = make_art()
    art.config["lightgbm"]["num_leaves"] = 46
    report = compare({"B": art})
    boom = lambda: (_ for _ in ()).throw(AssertionError("a fit was started although A/B are not comparable"))  # noqa: E731
    with pytest.raises(M.NotComparable):
        M.run_fits_if_comparable(report, boom, tmp_path / "x" / "comparability_failure.json")
    written = json.loads((tmp_path / "x" / "comparability_failure.json").read_text(encoding="utf-8"))
    assert written["status"] == "NOT_COMPARABLE" and written["failures"][0]["code"] == "CMP-5"
    assert M.run_fits_if_comparable(compare({"B": make_art()}), lambda: "fitted", tmp_path / "unused.json") == "fitted"


def test_br_failure_drops_auxiliary_only():
    bad = make_art("B_R", pins={"pin:x": ("a" * 64, "c" * 64)})
    report = compare({"B": make_art()}, {"B_R": bad})
    assert report["comparable"] and set(report["aux_dropped"]) == {"B_R"} and report["aux_dropped"]["B_R"][0]["code"] == "CMP-1"
    broken = make_art("B_R")
    broken.calibrator = {}  # malformed auxiliary artifact: dropped with a reason, the main pair is unaffected
    report = compare({"B": make_art()}, {"B_R": broken})
    assert report["comparable"] and "B_R" in report["aux_dropped"]


# ------------------------------------------------------------------------------------ serialization parity (R07)
def _model(seed: int = 0, categorical: bool = False):
    import lightgbm as lgb
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"a": rng.normal(size=400).astype("float32"), "b": rng.normal(size=400).astype("float32")})
    if categorical:
        x["c"] = pd.Categorical(rng.choice(["u", "v", "w"], size=400), categories=["u", "v", "w"])
    y = (x["a"] + rng.normal(scale=0.5, size=400) > 0.8).astype(int)
    clf = lgb.LGBMClassifier(n_estimators=20, num_leaves=7, verbosity=-1, random_state=seed).fit(x, y)
    return clf, x


@pytest.mark.parametrize("categorical", [False, True])
def test_serialization_parity_full_rows(tmp_path, categorical):
    clf, x = _model(categorical=categorical)
    path = tmp_path / "model.txt"
    path.write_text(clf.booster_.model_to_string(), encoding="utf-8")
    res = M.serialization_parity(clf.predict_proba(x)[:, 1], path.read_text(encoding="utf-8"), x)
    assert res["n_rows"] == len(x) == 400 and res["finite"] and res["pass"] and res["max_abs"] <= 1e-6


def test_serialization_parity_detects_mismatch():
    clf, x = _model(seed=0)
    other, _ = _model(seed=1)
    res = M.serialization_parity(clf.predict_proba(x)[:, 1], other.booster_.model_to_string(), x)
    assert not res["pass"] and res["max_abs"] > 1e-6
    nan = clf.predict_proba(x)[:, 1].copy()
    nan[3] = np.nan
    assert not M.serialization_parity(nan, clf.booster_.model_to_string(), x)["pass"]


# ----------------------------------------------------------------------------------------------- guards, labels
def test_runner_does_not_import_mlflow():
    code = f"import sys; sys.path.insert(0, r'{_PATH.parent}'); import run_gold_pit1_experiments; assert 'mlflow' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
    assert "mlflow" not in _PATH.read_text(encoding="utf-8").replace("No MLflow", "")


def test_output_guard_refuses_existing_dir(tmp_path):
    auth = rp.Pit1Authorization.synthetic(tmp_path / "root", stage="G3")
    (tmp_path / "root").mkdir()
    fresh = tmp_path / "root" / "new"
    M.guard_outputs(auth, [fresh])
    fresh.mkdir()
    with pytest.raises(FileExistsError):
        M.guard_outputs(auth, [fresh])
    with pytest.raises(rp.Pit1AuthorizationError):
        M.guard_outputs(auth, [tmp_path / "elsewhere"])


def test_report_labels():
    rng = np.random.default_rng(0)
    n = 3000
    y = {s: (rng.random(n) < 0.06).astype(int) for s in M.SPLITS}
    dates = {"train_stop": pd.Series(pd.to_datetime("2019-11-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D")),
             "validation": pd.Series(pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 98, n), unit="D"))}
    ids = {s: np.arange(n) + (1000 if s == "validation" else 0) for s in M.SPLITS}
    scores = {m: {"raw": {s: np.clip(rng.random(n) * 0.3 + 0.1 * y[s] + k * 0.001, 0.001, 0.999) for s in M.SPLITS}} for k, m in enumerate(("A", "B", "C125", "D126", "E108"))}
    for m in scores:
        scores[m]["cal"] = scores[m]["raw"]
    ev = M.evaluate(scores, y, dates, ids)
    parity = {s: {"max_abs": 0.0, "pass": True} for s in M.SPLITS}
    metrics = {"evaluation": ev, "comparability": {"comparable": True, "aux_dropped": {}}, "serialization_parity": {m: parity for m in ("C125", "D126", "E108")},
               "pit_status": M.pit_status_by_profile(), "meta": {"peak_uss_gb": 1.0, "runtime_seconds": 1.0}}
    clean = M._jsonable(metrics)
    assert "raw" in clean["evaluation"]["per_model"]["A"]["validation"]  # regression: the serializer once dropped every key named 'raw'
    text = M.render_report(clean)
    for needle in ("POST-LOCKBOX EXPLORATORY", "promotion: NONE", "policy_change: NONE", "test_rows = 0", "pit_certification: NONE"):
        assert needle in text
    assert "PIT-clean" not in text and "PIT-sạch" not in text
    assert set(ev["delong_holm_validation"]) == {"B-A", "C125-B", "D126-C125", "E108-D126", "D126-A", "E108-A"}
    assert all("low_n" in row for row in ev["monthly"]["validation"])


def test_pit_status_by_profile_counts():
    st = M.pit_status_by_profile()
    assert (st["CONTROL_C125"]["n_columns"], st["REMEDIATED_126"]["n_columns"], st["CONSERVATIVE_108"]["n_columns"]) == (125, 126, 108)
    assert st["STRICT"]["columns"] == list(fc.strict_features()) and all(d["pit_certification"] == "NONE" for d in st.values())
