"""Serving artifacts for WEB_PROTOTYPE_MODEL = B, built only from saved files: no model load, no scoring, no TEST.

Writes models/web_prototype_b/:
  predictions_validation_serving.parquet  B raw_pd as y_score + VALIDATION date_decision / y_true (schema repository.py reads)
  categorical_vocabulary.json             pandas_categorical of B/model.txt, keyed by feature name
  candidate_manifest.json                 identity + SHA-256 of every input and output

    .venv\\Scripts\\python.exe scripts/build_web_prototype_b_serving.py          # write
    .venv\\Scripts\\python.exe scripts/build_web_prototype_b_serving.py --check  # exit 1 if the files on disk are stale
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from credit_risk.models.calibration import ProbabilityCalibrator  # noqa: E402

B_DIR = REPO_ROOT / "models" / "challenger_v5" / "pit_remediation" / "B"
V5_PREDICTIONS = REPO_ROOT / "models" / "challenger_v5" / "predictions_validation_clean_3way.parquet"  # labels only
V5_VOCAB = REPO_ROOT / "models" / "challenger_v5" / "categorical_vocabulary_v2.json"
OUT_DIR = REPO_ROOT / "models" / "web_prototype_b"
SERVING = OUT_DIR / "predictions_validation_serving.parquet"
VOCAB = OUT_DIR / "categorical_vocabulary.json"
MANIFEST = OUT_DIR / "candidate_manifest.json"

# Pinned in docs/plans/plan_web_prototype_b_integration.md §1.1
PINS = {
    "model.txt": "9bfdf79830cf1430193b277c90830ad61ea7082e02e9be7cf1448876b0b0b9ec",
    "feature_list.json": "87a3e74db474120764132cb2767499b50229e75d3a2ea19dee8820a2184fe0f3",
}
N_VALIDATION = 226_794
N_FEATURES = 130


def fail(msg: str) -> None:
    raise SystemExit(f"FAIL: {msg}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def dumps(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2) + "\n"


def build_vocabulary() -> dict[str, list]:
    features = json.loads((B_DIR / "feature_list.json").read_text(encoding="utf-8"))
    if len(features) != N_FEATURES or len(set(features)) != N_FEATURES:
        fail(f"B feature_list must hold {N_FEATURES} unique names")
    lines = (B_DIR / "model.txt").read_text(encoding="utf-8").splitlines()
    pandas_categorical = json.loads(next(x for x in lines if x.startswith("pandas_categorical:")).split(":", 1)[1])
    v5 = json.loads(V5_VOCAB.read_text(encoding="utf-8"))
    columns = [f for f in features if f in v5]  # categorical columns in training (feature list) order
    if len(columns) != len(pandas_categorical):
        fail(f"{len(columns)} categorical columns but {len(pandas_categorical)} pandas_categorical lists")
    vocab = dict(zip(columns, pandas_categorical))
    if vocab != v5:
        fail("B vocabulary differs from the V5 vocabulary (compared by feature name)")
    return vocab


def build_serving_frame() -> pd.DataFrame:
    scores = pd.read_parquet(B_DIR / "predictions_validation.parquet", columns=["case_id", "raw_pd", "calibrated_pd"])
    labels = pd.read_parquet(V5_PREDICTIONS, columns=["case_id", "date_decision", "y_true"])
    for name, frame in (("B predictions", scores), ("V5 labels", labels)):
        if len(frame) != N_VALIDATION or not frame["case_id"].is_unique:
            fail(f"{name}: expected {N_VALIDATION} unique case_id, got {len(frame)}")
    merged = scores.merge(labels, on="case_id", how="inner", validate="1:1").sort_values("case_id").reset_index(drop=True)
    if len(merged) != N_VALIDATION:
        fail(f"case_id sets differ: {len(merged)} matched")
    dates = pd.to_datetime(merged["date_decision"])
    if dates.isna().any() or dates.min() < pd.Timestamp("2020-01-01") or dates.max() > pd.Timestamp("2020-04-09"):
        fail(f"date_decision outside VALIDATION ({dates.min()}..{dates.max()})")
    if merged[["raw_pd", "calibrated_pd"]].isna().any().any():
        fail("NaN in B predictions")
    platt = ProbabilityCalibrator.load_json(B_DIR / "calibrator_params.json")
    gap = float(np.max(np.abs(platt.predict_proba(merged["raw_pd"].to_numpy()) - merged["calibrated_pd"].to_numpy())))
    if gap > 1e-12:
        fail(f"Platt(raw_pd) differs from the saved calibrated_pd by {gap}")
    return pd.DataFrame({
        "model": "web_prototype_b",
        "case_id": merged["case_id"],
        "date_decision": merged["date_decision"],
        "y_true": merged["y_true"],
        "y_score": merged["raw_pd"],
    })


def build_manifest() -> dict:
    inputs = [B_DIR / n for n in ("model.txt", "feature_list.json", "calibrator_params.json", "training_config.json",
                                  "predictions_validation.parquet")] + [V5_PREDICTIONS]
    return {
        "candidate_id": "WEB_PROTOTYPE_B_20261211",
        "label": "WEB_PROTOTYPE_MODEL",
        "model_id": "WEB_PROTO_B_PLATT",
        "serving_version": "web_prototype_b_lightgbm_gold_w4_rev1",
        "promotion": "NONE",
        "protocol": "clean_3way",
        "gold_release_id": "GREL_20261118_foundation_w4_rev1",
        "n_features": N_FEATURES,
        "source_decision": "Human instruction 2026-12-11 (H-0..H-8) on docs/plans/plan_web_prototype_b_integration.md Rev 2",
        "model_dir": rel(B_DIR),
        "offline_predictions": rel(B_DIR / "predictions_validation.parquet"),
        "serving_predictions": rel(SERVING),
        "categorical_vocabulary": rel(VOCAB),
        "files": {rel(p): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in [*inputs, SERVING, VOCAB]},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="do not write; exit 1 if the files on disk are stale")
    args = parser.parse_args()

    for name, pin in PINS.items():
        if sha256(B_DIR / name) != pin:
            fail(f"B/{name} sha256 does not match the pinned value")
    vocab, frame = build_vocabulary(), build_serving_frame()

    if args.check:
        if not (SERVING.is_file() and VOCAB.is_file() and MANIFEST.is_file()):
            fail("serving artifacts are missing")
        if VOCAB.read_text(encoding="utf-8") != dumps(vocab):
            fail(f"{rel(VOCAB)} is stale")
        try:
            pd.testing.assert_frame_equal(pd.read_parquet(SERVING), frame, check_dtype=False, check_exact=True)
        except AssertionError as exc:
            fail(f"{rel(SERVING)} is stale: {exc}")
        if MANIFEST.read_text(encoding="utf-8") != dumps(build_manifest()):
            fail(f"{rel(MANIFEST)} is stale")
        print(f"PASS: {rel(OUT_DIR)} matches its inputs ({len(frame)} rows)")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VOCAB.write_text(dumps(vocab), encoding="utf-8", newline="\n")
    frame.to_parquet(SERVING, index=False)
    MANIFEST.write_text(dumps(build_manifest()), encoding="utf-8", newline="\n")
    print(f"wrote {rel(OUT_DIR)}: {len(frame)} rows, {len(vocab)} categorical columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
