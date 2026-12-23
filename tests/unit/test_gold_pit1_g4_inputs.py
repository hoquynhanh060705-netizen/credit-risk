"""PIT1-I01: G4 / --report-only verify EVERY consumed payload against authoritative pins before any evaluation or write (no fit, synthetic data)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "gold"))
from pit1_fixtures import N, publish  # noqa: E402

from credit_risk.gold import feature_contract as fc  # noqa: E402
from credit_risk.gold import release_pit1 as rp  # noqa: E402
from credit_risk.models import matrix_pit1 as mp  # noqa: E402

SPLITS = ("train_stop", "validation")
Error = rp.Pit1AuthorizationError


def sha(path: Path) -> str:
    return rp.compute_file_sha256(path)


class G4Env:
    """Synthetic matrix + three synthetic fits (files only, nothing is fitted) + the lock and pins that G4 verifies against."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        _, _, release, _ = publish(tmp_path, monkeypatch)
        self.data, self.root = tmp_path / "data", tmp_path / "wt"
        self.matrix = self.data / "03_gold" / "model_matrices" / "v5_pit1"
        mp.build_model_matrix_pit1(release, "PIT1_TEST", sha(release / "gold_release_manifest.json"), self.matrix,
                                   rp.Pit1Authorization.synthetic(self.data, stage="G3"), expected_rows={"train_fit": N, "train_stop": N, "validation": N})
        self.ids = {s: pd.read_parquet(self.matrix / f"y_{s}_pit1.parquet")["case_id"].to_numpy() for s in SPLITS}
        rng = np.random.default_rng(0)
        for name, profile in rp.FIT_PROFILES.items():
            folder = self.root / rp.MODEL_ROOT_REL / name
            folder.mkdir(parents=True)
            columns = list(fc.PROFILES[profile])
            (folder / "feature_list.json").write_text(json.dumps(columns), encoding="utf-8")
            (folder / "training_config.json").write_text(json.dumps({"config": name, "profile": profile, "n_features": len(columns)}), encoding="utf-8")
            (folder / "calibrator_params.json").write_text(json.dumps({"method": "platt", "A": 1.0, "B": 0.0}), encoding="utf-8")
            (folder / "model.txt").write_text(f"model {name}", encoding="utf-8")
            for s in SPLITS:
                pd.DataFrame({"case_id": self.ids[s], "raw_pd": rng.uniform(0.01, 0.4, N), "calibrated_pd": rng.uniform(0.01, 0.4, N)}).to_parquet(
                    folder / f"predictions_{s}.parquet", index=False)
        report = self.root / rp.REPORT_REL
        report.mkdir(parents=True)
        (report / "comparability.json").write_text('{"comparable": true}', encoding="utf-8")
        (report / "metrics_run1_incomplete.json").write_text('{"meta": {}}', encoding="utf-8")
        self.repin()

    def file(self, name: str, f: str) -> Path:
        return self.root / rp.MODEL_ROOT_REL / name / f

    def repin(self) -> None:
        """What a consistent tamperer (or a legitimate refit) would do: recompute lock and pins from the files as they are now."""
        self.lock = {"matrix": {"manifest_sha256": sha(self.matrix / "matrix_manifest.json")},
                     "fits": {n: sha(self.file(n, "predictions_validation.parquet")) for n in rp.FIT_PROFILES}}
        self.pins = {f"{rp.MODEL_ROOT_REL}/{n}/{f}": sha(self.file(n, f)) for n in rp.FIT_PROFILES for f in rp.MODEL_FILES}
        self.pins.update({f"{rp.REPORT_REL}/{f}": sha(self.root / rp.REPORT_REL / f) for f in ("comparability.json", "metrics_run1_incomplete.json")})

    def verify(self, pins="default") -> None:
        rp.verify_g4_inputs(self.root, self.data, self.lock, self.pins if isinstance(pins, str) else pins)

    def mutate_predictions(self, name: str, split: str, column: str, row: int, value: float) -> None:
        path = self.file(name, f"predictions_{split}.parquet")
        df = pd.read_parquet(path)
        df.loc[row, column] = value  # case_id untouched
        df.to_parquet(path, index=False)


@pytest.fixture
def env(tmp_path, monkeypatch) -> G4Env:
    return G4Env(tmp_path, monkeypatch)


def test_valid_inputs_pass(env):
    env.verify()


def test_train_stop_value_changed_with_same_case_id_is_blocked(env):
    env.mutate_predictions("C125", "train_stop", "calibrated_pd", 0, 0.5)
    assert np.array_equal(pd.read_parquet(env.file("C125", "predictions_train_stop.parquet"))["case_id"].to_numpy(), env.ids["train_stop"])
    with pytest.raises(Error, match="pinned SHA-256"):
        env.verify()


def test_validation_value_changed_with_same_case_id_is_blocked(env):
    env.mutate_predictions("E108", "validation", "raw_pd", 2, 0.123)
    with pytest.raises(Error):
        env.verify()
    stale_pins = {k: v for k, v in env.pins.items() if "predictions_validation" not in k or "E108" not in k}
    stale_pins[f"{rp.MODEL_ROOT_REL}/E108/predictions_validation.parquet"] = "0" * 64
    with pytest.raises(Error):
        env.verify(stale_pins)


def test_matrix_label_changed_with_same_case_id_is_blocked(env):
    path = env.matrix / "y_validation_pit1.parquet"
    y = pd.read_parquet(path)
    y.loc[0, "target"] = 1 - int(y.loc[0, "target"])  # case_id untouched
    y.to_parquet(path, index=False)
    with pytest.raises(Error, match="manifest SHA-256"):
        env.verify()
    manifest_path = env.matrix / "matrix_manifest.json"  # a consistent rewrite of the manifest is caught by the lock pin
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["y_validation_pit1.parquet"]["sha256"] = sha(path)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(Error, match="does not match the lock"):
        env.verify()


@pytest.mark.parametrize("name,file", [(n, f) for n in ("C125", "D126", "E108") for f in rp.MODEL_FILES])
def test_missing_model_payload_is_blocked(env, name, file):
    env.file(name, file).unlink()
    with pytest.raises(Error, match="missing"):
        env.verify()


@pytest.mark.parametrize("victim", ["y_train_stop_pit1.parquet", "y_validation_pit1.parquet", "X_validation_pit1.parquet",
                                    "categorical_vocabulary_pit1.json", "matrix_manifest.json"])
def test_missing_matrix_payload_is_blocked(env, victim):
    (env.matrix / victim).unlink()
    with pytest.raises(Error, match="missing"):
        env.verify()


def test_wrong_missing_or_absent_pins_are_blocked(env):
    wrong = {**env.pins, f"{rp.MODEL_ROOT_REL}/D126/model.txt": "0" * 64}
    with pytest.raises(Error, match="pinned SHA-256"):
        env.verify(wrong)
    unpinned = {k: v for k, v in env.pins.items() if not k.endswith("C125/predictions_train_stop.parquet")}
    with pytest.raises(Error, match="no authoritative pin"):
        env.verify(unpinned)
    with pytest.raises(Error, match="no authoritative pin"):
        env.verify(None)
    wrong_report = {**env.pins, f"{rp.REPORT_REL}/comparability.json": "f" * 64}
    with pytest.raises(Error, match="comparability.json"):
        env.verify(wrong_report)
    (env.root / rp.REPORT_REL / "metrics_run1_incomplete.json").unlink()
    with pytest.raises(Error, match="metrics_run1_incomplete.json"):
        env.verify()


def test_swapped_identity_is_blocked_even_with_consistent_pins(env):
    d, e = env.root / rp.MODEL_ROOT_REL / "D126", env.root / rp.MODEL_ROOT_REL / "E108"
    tmp = env.root / "swap"
    shutil.move(d, tmp)
    shutil.move(e, d)
    shutil.move(tmp, e)  # D126 now holds E108's files and vice versa
    env.repin()  # lock and pins recomputed from the swapped files: only the identity check can catch it
    with pytest.raises(Error, match="identity of"):
        env.verify()


def test_wrong_config_name_or_profile_or_feature_list_is_blocked(env):
    cfg_path = env.file("C125", "training_config.json")
    good = json.loads(cfg_path.read_text(encoding="utf-8"))
    for bad in ({"config": "D126"}, {"profile": "REMEDIATED_126"}, {"n_features": 126}):
        cfg_path.write_text(json.dumps({**good, **bad}), encoding="utf-8")
        env.repin()
        with pytest.raises(Error, match="identity of C125"):
            env.verify()
    cfg_path.write_text(json.dumps(good), encoding="utf-8")
    env.file("C125", "feature_list.json").write_text(json.dumps(list(fc.PROFILES["REMEDIATED_126"])), encoding="utf-8")
    env.repin()
    with pytest.raises(Error, match="identity of C125"):
        env.verify()


def test_missing_or_extra_fit_in_lock_is_blocked(env):
    del env.lock["fits"]["E108"]
    with pytest.raises(Error, match="exactly the recorded fits"):
        env.verify()
    env.repin()
    env.lock["fits"]["X999"] = "0" * 64
    with pytest.raises(Error, match="exactly the recorded fits"):
        env.verify()


def test_wrong_order_row_count_and_range_are_blocked_even_with_consistent_pins(env):
    path = env.file("D126", "predictions_validation.parquet")
    good = pd.read_parquet(path)
    good.iloc[::-1].reset_index(drop=True).to_parquet(path, index=False)
    env.repin()
    with pytest.raises(Error, match="not in the order"):
        env.verify()
    good.iloc[:-1].to_parquet(path, index=False)
    env.repin()
    with pytest.raises(Error, match="incomplete"):
        env.verify()
    out_of_range = good.copy()
    out_of_range.loc[0, "calibrated_pd"] = 1.0
    out_of_range.to_parquet(path, index=False)
    env.repin()
    with pytest.raises(Error, match="out-of-range"):
        env.verify()


def test_load_g4_input_pins_uses_the_pinned_candidate_only(tmp_path):
    root = tmp_path / "wt"
    (root / "docs" / "handoffs").mkdir(parents=True)
    inventory = {f"{rp.MODEL_ROOT_REL}/C125/model.txt": {"sha256": "a" * 64}, f"{rp.REPORT_REL}/comparability.json": {"sha256": "b" * 64},
                 f"{rp.REPORT_REL}/metrics_run1_incomplete.json": {"sha256": "c" * 64}, "docs/handoffs/gold_pit1_lock.json": {"sha256": "d" * 64}}
    candidate = root / rp.CANDIDATE_REL
    candidate.write_text(json.dumps({"file_inventory": inventory}), encoding="utf-8")
    with pytest.raises(Error, match="no pin record"):
        rp.load_g4_input_pins(root)
    (root / rp.G4_PINS_REL).write_text(json.dumps({"candidate_sha256": sha(candidate)}), encoding="utf-8")
    pins = rp.load_g4_input_pins(root)
    assert set(pins) == {f"{rp.MODEL_ROOT_REL}/C125/model.txt", f"{rp.REPORT_REL}/comparability.json", f"{rp.REPORT_REL}/metrics_run1_incomplete.json"}
    candidate.write_text(json.dumps({"file_inventory": {**inventory, f"{rp.MODEL_ROOT_REL}/C125/model.txt": {"sha256": "e" * 64}}}), encoding="utf-8")
    with pytest.raises(Error, match="differs from its pinned"):
        rp.load_g4_input_pins(root)
