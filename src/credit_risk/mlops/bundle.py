"""Immutable, pickle-free Model Bundle for LightGBM.

A bundle is a directory of text files plus `bundle_manifest.json` with the SHA-256 of each one. The booster is stored
and loaded as a string (`model_str`) because LightGBM's `model_file=` fails on non-ASCII Windows paths.
`preprocessing` is stored and verified but not applied here: LightGBM consumers need only order and vocabulary.
The SHA-256 manifest checks file integrity only. It is not signed, so it gives no cryptographic provenance: whoever can
rewrite the files can rewrite the manifest. Load bundles from trusted locations only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from credit_risk.models.calibration import ProbabilityCalibrator

MANIFEST = "bundle_manifest.json"
FILES = ("model.txt", "feature_order.json", "categorical_vocabulary.json", "preprocessing.json", "calibrator.json",
         "metadata.json")


def _check_structure(booster: lgb.Booster, feature_order: list[str], vocabulary: dict[str, list[str]]) -> None:
    if list(feature_order) != booster.feature_name():
        raise ValueError("feature_order differs from the booster's feature names")
    # LightGBM records one category list per categorical column: fewer vocabulary entries means a lost vocabulary.
    n_categorical = len(booster.pandas_categorical or [])
    if len(vocabulary) != n_categorical or set(vocabulary) - set(feature_order):
        raise ValueError(f"vocabulary must cover exactly the {n_categorical} categorical features of the booster")


@dataclass
class ModelBundle:
    booster: lgb.Booster
    feature_order: list[str]
    vocabulary: dict[str, list[str]]
    preprocessing: dict[str, Any]
    calibrator: ProbabilityCalibrator | None
    metadata: dict[str, Any]
    manifest_sha256: str

    def predict_raw(self, frame: pd.DataFrame) -> np.ndarray:
        """Raw PD. Columns are taken by name; a category outside the vocabulary becomes missing."""
        x = frame[self.feature_order].copy()
        for column, categories in self.vocabulary.items():
            x[column] = x[column].astype(object).astype(pd.CategoricalDtype(categories=categories))
        return self.booster.predict(x)

    def predict_pd(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw(frame)
        return raw if self.calibrator is None else self.calibrator.predict_proba(raw)


def save_model_bundle(directory: Path | str, booster: lgb.Booster, *, feature_order: list[str],
                      vocabulary: dict[str, list[str]], preprocessing: dict[str, Any],
                      calibrator: dict[str, Any] | None, metadata: dict[str, Any]) -> dict[str, Any]:
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Bundle directory is not empty: {directory}")
    _check_structure(booster, feature_order, vocabulary)
    model = booster.model_to_string()
    if calibrator is not None:
        ProbabilityCalibrator.from_dict(calibrator)

    payloads = {"model.txt": model, "feature_order.json": list(feature_order), "categorical_vocabulary.json": vocabulary,
                "preprocessing.json": preprocessing, "calibrator.json": calibrator, "metadata.json": metadata}
    encoded = {name: (value if name == "model.txt" else json.dumps(value, ensure_ascii=False, indent=2)).encode("utf-8")
               for name, value in payloads.items()}
    manifest = {"schema_version": 1, "model_family": "lightgbm",
                "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                          for name, data in encoded.items()}}
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in encoded.items():
        (directory / name).write_bytes(data)
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")  # last: marks completion
    return manifest


def load_model_bundle(directory: Path | str) -> ModelBundle:
    """Verify every file against the manifest, then build from the verified bytes (no second read)."""
    directory = Path(directory)
    manifest_bytes = (directory / MANIFEST).read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1 or set(manifest.get("files", {})) != set(FILES):
        raise ValueError("Unsupported bundle schema or unexpected manifest file list")
    data = {}
    for name in FILES:
        data[name] = (directory / name).read_bytes()
        if hashlib.sha256(data[name]).hexdigest() != manifest["files"][name]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for bundle file: {name}")
    parsed = {name: json.loads(data[name]) for name in FILES if name != "model.txt"}
    calibrator = parsed["calibrator.json"]
    booster = lgb.Booster(model_str=data["model.txt"].decode("utf-8"))
    _check_structure(booster, parsed["feature_order.json"], parsed["categorical_vocabulary.json"])
    return ModelBundle(
        booster=booster,
        feature_order=parsed["feature_order.json"],
        vocabulary=parsed["categorical_vocabulary.json"],
        preprocessing=parsed["preprocessing.json"],
        calibrator=None if calibrator is None else ProbabilityCalibrator.from_dict(calibrator),
        metadata=parsed["metadata.json"],
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )
