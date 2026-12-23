"""V5-SR11-7-Clean (SPEC-V5-SR11-7-CLEAN-V1, DEC-EXP-009): V5 Clean minus 5 dead tax features, plus 9 monotone `+1` constraints.

One pre-registered LightGBM fit on the locked `v5_rev1` matrices (TRAIN_FIT / TRAIN_STOP / VALIDATION only; TEST is never read), unchanged V5
hyper-parameters, early stopping on TRAIN_STOP Log-Loss, Platt calibration fitted on TRAIN_STOP (A > 0). VALIDATION is used only by three
technical sanity gates (finite + in-range PD, ROC-AUC > 0.70, 0 empirical monotonicity violations) and never to select or tune anything.
No pickle is written; the booster is stored as UTF-8 text (LightGBM's native path writer fails on non-ASCII paths such as "ĐA2").
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from credit_risk.models.calibration import PROB_MAX, PROB_MIN, ProbabilityCalibrator
from credit_risk.models.dataset import DatasetMatrices

SPEC_ID = "SPEC-V5-SR11-7-CLEAN-V1"
DROPPED_TAX5: tuple[str, ...] = (
    "has_tax_records", "tax_record_count", "tax_employer_pmt_mean", "tax_employer_pmt_max", "tax_employer_distinct_count",
)
MONOTONE_PLUS_ONE: tuple[str, ...] = (
    "d01_applprev_actualdpd_943P_sum", "d01_applprev_actualdpd_943P_avg", "d01_applprev_actualdpd_943P_min",
    "d01_applprev_actualdpd_943P_max", "cbb_active_overdue_amount_max", "cba_active_overdue_max", "cba_closed_overdue_max",
    "ratio_overdue_to_credit_limit", "static_rejected_applications_9m",
)
MONOTONE_METHOD = "intermediate"  # pre-registered; never switch to "basic" / "advanced" after seeing results
NAN_NOTE = (
    "LightGBM does not constrain the missing-value (NaN) branch. This keeps the MNAR semantics ('no overdue data' != '0 days overdue'); "
    "monotonicity is therefore verified empirically on non-null perturbations only."
)
PATIENCE = 30
SAMPLE_ROWS, SAMPLE_SEED = 5000, 42
PERTURB_DELTAS: tuple[float, ...] = (1.0, 10.0, 100.0)
P99_QUANTILE = 0.99  # 4th perturbation: raise to max(x, P99 of the TRAIN_FIT non-null values of that feature)
MONO_TOL = 1e-12
AUC_FLOOR = 0.70
MODEL_STR_TOL = 1e-12
V5_HYPERPARAMETERS: dict[str, Any] = {  # SPEC section 3, locked 1:1 with models/challenger_v5/training_config_clean_3way.json
    "n_estimators": 400, "learning_rate": 0.04, "num_leaves": 45, "min_child_samples": 200, "colsample_bytree": 0.8825,
    "subsample": 0.7816, "subsample_freq": 1, "reg_alpha": 5.08904, "reg_lambda": 0.81113, "random_state": 42, "n_jobs": 2,
    "deterministic": True, "force_col_wise": True, "verbosity": -1, "class_weight": None,
}
# SPEC section 1 pins (matrix_manifest.json files + vocabulary); the manifest must agree with them or the run stops.
SPEC_INPUT_SHA256: dict[str, str] = {
    "X_train_fit_v2.parquet": "f012285a412221db41fb588dd0458733b592bfe39e4acac384ff924f1bb5ba05",
    "y_train_fit_v2.parquet": "2488f6b599382066fb5d8e0d3dc1782754cf60ed06d922df039f9bdaefc88934",
    "X_train_stop_v2.parquet": "ce14972386399d6079920e59614df006484d14802e45cd247f5efa561a3db632",
    "y_train_stop_v2.parquet": "82fb5b3aebcf8aa309c16392527c0a0b369e59143152b02814e174f6b823dad9",
    "X_validation_v2.parquet": "af89a3da68455aaa3ddc64091e4763caf5346307335a1e29dc7396447c85db7f",
    "y_validation_v2.parquet": "b4d1324803e3067610e3b1c8feb802b584d1c9c4303d1fdc921e1a8c973068f6",
    "categorical_vocabulary_v2.json": "03c1387519bcbc9cb7f3ad87412fe5bc4f79ef32bcfdc5480b0f0bed94309fc1",
}


def check_manifest_against_spec(manifest: dict[str, Any], pins: dict[str, str] = SPEC_INPUT_SHA256) -> None:
    """Fail closed unless the matrix manifest declares test_rows == 0 and exactly the SHA-256 pins written in the spec."""
    if manifest.get("test_rows") != 0:
        raise ValueError(f"SAFE-01: matrix_manifest test_rows={manifest.get('test_rows')!r} != 0")
    declared = {name: meta["sha256"] for name, meta in manifest["files"].items()}
    declared[manifest["categorical_vocabulary_file"]] = manifest["categorical_vocabulary_file_sha256"]
    for name, sha in pins.items():
        if declared.get(name) != sha:
            raise ValueError(f"matrix_manifest SHA-256 for '{name}' differs from SPEC-V5-SR11-7-CLEAN-V1 section 1")


def select_features(all_features: Sequence[str]) -> list[str]:
    """The 134 V5 predictors minus the 5 tax features, original order kept (129 left)."""
    feats = list(all_features)
    missing = [c for c in DROPPED_TAX5 if c not in feats]
    if missing:
        raise ValueError(f"tax feature(s) {missing} are not among the input predictors")
    kept = [c for c in feats if c not in DROPPED_TAX5]
    if len(kept) != len(feats) - len(DROPPED_TAX5):
        raise ValueError("duplicate predictor names")
    return kept


def build_monotone_vector(features: Sequence[str]) -> list[int]:
    """`+1` for the 9 locked delinquency / rejection features, `0` (unconstrained) for every other column."""
    missing = [c for c in MONOTONE_PLUS_ONE if c not in features]
    if missing:
        raise ValueError(f"monotone feature(s) {missing} are not among the predictors")
    return [1 if c in MONOTONE_PLUS_ONE else 0 for c in features]


def make_params(base_lightgbm: dict[str, Any], constraints: Sequence[int]) -> dict[str, Any]:
    """V5 hyper-parameters verbatim (checked against the spec values) + the pre-registered monotone constraints."""
    cfg = dict(base_lightgbm)
    drift = {k: (cfg.get(k), v) for k, v in V5_HYPERPARAMETERS.items() if cfg.get(k) != v}
    if drift:
        raise ValueError(f"base hyper-parameters differ from SPEC section 3: {drift}")
    cfg["monotone_constraints"] = list(constraints)
    cfg["monotone_constraints_method"] = MONOTONE_METHOD
    return cfg


def fit_model(
    x_fit: pd.DataFrame, y_fit: np.ndarray, x_stop: pd.DataFrame, y_stop: np.ndarray, params: dict[str, Any], patience: int = PATIENCE,
) -> tuple[lgb.LGBMClassifier, dict[str, Any]]:
    """Early stopping on TRAIN_STOP Log-Loss. The trigger flag compares the rounds actually run with the cap (best + patience must fit)."""
    clf = lgb.LGBMClassifier(**params)
    clf.fit(
        x_fit, y_fit, eval_set=[(x_stop, y_stop)], eval_names=["train_stop"], eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=patience, verbose=False), lgb.log_evaluation(period=0)],
    )
    iterations_run = len(clf.evals_result_["train_stop"]["binary_logloss"])
    info = {
        "best_iteration": int(clf.best_iteration_ or params["n_estimators"]), "iterations_run": iterations_run,
        "early_stopping_triggered": iterations_run < params["n_estimators"], "stopping_rounds": patience,
    }
    return clf, info


def fit_platt(raw_stop: np.ndarray, y_stop: np.ndarray) -> ProbabilityCalibrator:
    """Platt fitted on TRAIN_STOP; A > 0 keeps calibrated PD monotone in the raw score."""
    cal = ProbabilityCalibrator(method="platt").fit(raw_stop, y_stop)
    assert cal.params["A"] > 0.0, f"Platt A={cal.params['A']} must be > 0"
    return cal


def monotonicity_audit(
    predict_raw: Callable[[pd.DataFrame], np.ndarray], calibrator: ProbabilityCalibrator, x_sample: pd.DataFrame,
    p99: dict[str, float], features: Sequence[str] = MONOTONE_PLUS_ONE, deltas: Sequence[float] = PERTURB_DELTAS,
) -> dict[str, Any]:
    """Raise one feature at a time on its non-null rows (+1, +10, +100, to P99) and count pairs where raw or calibrated PD drops.

    A pair is a violation when `perturbed < base - 1e-12`. NaN rows are excluded: LightGBM leaves the missing branch unconstrained.
    """
    base_raw = np.asarray(predict_raw(x_sample), dtype=np.float64)
    base_cal = calibrator.predict_proba(base_raw)
    per_feature: dict[str, dict[str, int]] = {}
    for col in features:
        values = x_sample[col].to_numpy(dtype=np.float64)
        keep = ~np.isnan(values)
        variants = {f"+{d:g}": values + d for d in deltas} | {"p99": np.fmax(values, p99[col])}
        pairs = viol_raw = viol_cal = 0
        for new_vals in variants.values():
            frame = x_sample.copy()
            frame[col] = new_vals.astype(x_sample[col].dtype)
            new_raw = np.asarray(predict_raw(frame), dtype=np.float64)
            new_cal = calibrator.predict_proba(new_raw)
            pairs += int(keep.sum())
            viol_raw += int(np.sum(keep & (new_raw < base_raw - MONO_TOL)))
            viol_cal += int(np.sum(keep & (new_cal < base_cal - MONO_TOL)))
        per_feature[col] = {"pairs": pairs, "violations_raw": viol_raw, "violations_calibrated": viol_cal}
    return {
        "per_feature": per_feature, "pairs": sum(v["pairs"] for v in per_feature.values()),
        "violations_raw": sum(v["violations_raw"] for v in per_feature.values()),
        "violations_calibrated": sum(v["violations_calibrated"] for v in per_feature.values()),
    }


def sample_rows(n_rows: int, size: int = SAMPLE_ROWS, seed: int = SAMPLE_SEED) -> np.ndarray:
    """Fixed random sample (seed 42) of row positions, sorted; the whole split when it has fewer rows than `size`."""
    if n_rows <= size:
        return np.arange(n_rows)
    return np.sort(np.random.default_rng(seed).choice(n_rows, size=size, replace=False))


def model_str_parity(model_str: str, x_by_split: dict[str, pd.DataFrame], reference: dict[str, np.ndarray]) -> dict[str, float]:
    """Max |diff| between the in-memory fit and the booster reloaded from its text form (`model_str`, never a path)."""
    booster = lgb.Booster(model_str=model_str)
    return {sp: float(np.max(np.abs(booster.predict(x) - reference[sp]))) for sp, x in x_by_split.items()}


def technical_gates(
    y_val: np.ndarray, raw: dict[str, np.ndarray], cal: dict[str, np.ndarray], audits: dict[str, dict[str, Any]], parity: dict[str, float],
) -> dict[str, Any]:
    """The 3 pre-registered sanity gates (+ model_str parity). Reports pass/fail only; nothing here is a selection criterion."""
    allv = np.concatenate([a for d in (raw, cal) for a in d.values()])
    finite = bool(np.isfinite(allv).all())
    in_range = bool(finite and allv.min() >= PROB_MIN and allv.max() <= PROB_MAX)
    auc = float(roc_auc_score(y_val, raw["validation"]))
    violations = sum(a["violations_raw"] + a["violations_calibrated"] for a in audits.values())
    gates = {
        "G1_finite_and_in_range": {"pass": in_range, "n_values": int(allv.size), "min": float(np.nanmin(allv)), "max": float(np.nanmax(allv))},
        "G2_validation_roc_auc_gt_0.70": {"pass": bool(math.isfinite(auc) and auc > AUC_FLOOR), "validation_roc_auc": round(auc, 6)},
        "G3_zero_monotonicity_violations": {"pass": violations == 0, "violations": int(violations), "pairs": int(sum(a["pairs"] for a in audits.values()))},
        "G4_model_str_parity_lt_1e-12": {"pass": max(parity.values()) < MODEL_STR_TOL, "max_abs_diff": parity},
    }
    gates["all_pass"] = all(g["pass"] for g in gates.values())
    return gates


def train_sr11_7_clean(ds: DatasetMatrices, base_lightgbm: dict[str, Any], out_dir: Path, patience: int = PATIENCE) -> dict[str, Any]:
    """Fit, calibrate, audit, and write the 7 artifacts into `out_dir`. Returns the numbers for the audit report."""
    features = select_features(ds.feature_names)
    constraints = build_monotone_vector(features)
    params = make_params(base_lightgbm, constraints)
    x = {"fit": ds.X_fit[features], "stop": ds.X_stop[features], "validation": ds.X_val[features]}
    y = {"fit": ds.y_fit, "stop": ds.y_stop, "validation": ds.y_val}

    clf, info = fit_model(x["fit"], y["fit"], x["stop"], y["stop"], params, patience)
    raw = {"train_stop": clf.predict_proba(x["stop"])[:, 1], "validation": clf.predict_proba(x["validation"])[:, 1]}
    calibrator = fit_platt(raw["train_stop"], y["stop"])
    cal = {sp: calibrator.predict_proba(v) for sp, v in raw.items()}

    p99 = {c: float(x["fit"][c].quantile(P99_QUANTILE)) for c in MONOTONE_PLUS_ONE}  # train-only reference level
    audits = {}
    for sp, key in (("train_stop", "stop"), ("validation", "validation")):
        sample = x[key].iloc[sample_rows(len(x[key]))].reset_index(drop=True)
        audits[sp] = monotonicity_audit(lambda f: clf.booster_.predict(f), calibrator, sample, p99)
        audits[sp]["sample_rows"] = len(sample)

    model_str = clf.booster_.model_to_string()
    parity = model_str_parity(model_str, {"train_stop": x["stop"], "validation": x["validation"]}, raw)
    gates = technical_gates(y["validation"], raw, cal, audits, parity)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.txt").write_text(model_str, encoding="utf-8")
    _write_json(out_dir / "feature_list.json", features)
    _write_json(out_dir / "monotone_constraints.json", {
        "method": MONOTONE_METHOD, "plus_one_features": list(MONOTONE_PLUS_ONE), "n_features": len(features),
        "vector": constraints, "nan_note": NAN_NOTE,
    })
    _write_json(out_dir / "calibrator_params.json", {**calibrator.params, "fit_dataset": "TRAIN_STOP", "fit_rows": len(y["stop"]), "clip": [PROB_MIN, PROB_MAX]})
    _write_json(out_dir / "training_config.json", {
        "spec_id": SPEC_ID, "lightgbm": params, "dropped_features": list(DROPPED_TAX5), "n_features": len(features),
        "early_stopping": f"train_stop binary_logloss patience={patience}", **info, "gold_release_id": ds.release_id,
    })
    for sp, ids in (("train_stop", ds.case_ids_stop), ("validation", ds.case_ids_val)):
        pd.DataFrame({"case_id": ids.to_numpy(), "raw_pd": raw[sp], "calibrated_pd": cal[sp]}).to_parquet(out_dir / f"predictions_{sp}.parquet", index=False)

    return {
        "features": features, "n_monotone": int(sum(constraints)), "params": params, "fit_info": info, "platt": dict(calibrator.params),
        "audits": audits, "parity": parity, "gates": gates, "rows": {k: len(v) for k, v in y.items()}, "p99_reference": p99,
        "train_stop_log_loss_raw": float(-np.mean(y["stop"] * np.log(raw["train_stop"]) + (1 - y["stop"]) * np.log1p(-raw["train_stop"]))),
    }


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
