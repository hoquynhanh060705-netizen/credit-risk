"""Wave 2C (SPEC-WEB-UI-WAVE2-PA-A V3 section 3): 4-model economic cut-off benchmark + 12-month COVID shift block in the research snapshot."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
N, DEFAULTS = 222_681, 9_829  # 01-03/2020 VALIDATION
MODEL_IDS = ["champion_a", "v5_clean_platt", "p2_lgbm_seq", "e08_ens_p2_gnn_tabm"]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load("build_e08_economic_benchmark")
S = _load("build_ui_research_snapshot")


@pytest.fixture(scope="module")
def bench() -> dict:
    return json.loads((REPO_ROOT / E.OUT).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def curves(bench: dict) -> dict:
    return {m["id"]: {p["retention_pct"]: p for p in m["points"]} for m in bench["models"]}


# ---------------------------------------------------------------------------------------------------------------- committed benchmark JSON
def test_benchmark_has_4_models_11_steps_and_the_2a_population(bench: dict, curves: dict) -> None:
    assert (bench["status"], bench["serving_api_bound"], bench["split"]) == ("SIMULATION_ONLY", False, "VALIDATION")
    assert (bench["total_cases"], bench["total_defaults"], bench["null_credit_amount"]) == (N, DEFAULTS, 0)
    assert bench["months"] == ["2020-01", "2020-02", "2020-03"] and bench["retention_grid_pct"] == list(range(50, 101, 5))
    assert [m["id"] for m in bench["models"]] == MODEL_IDS
    for pts in curves.values():
        assert list(pts) == list(range(50, 101, 5))
        assert pts[50]["kept_cases"] == 111_341  # (N*50 + 50) // 100, not Python round()
        assert all(p["kept_cases"] == (N * r + 50) // 100 and p["kept_cases"] + p["rejected_cases"] == N
                   and p["kept_defaults"] + p["caught_defaults"] == DEFAULTS for r, p in pts.items())
        assert (pts[100]["caught_defaults"], pts[100]["avoided_actual_loss_lgd1"]) == (0, 0.0)


def test_champion_a_reads_only_the_lightgbm_rows(bench: dict) -> None:
    src = bench["sources"]["data/processed/model_runs/20261005T185700_73caf4be66/predictions_validation.parquet"]
    assert src["filter"] == "model == 'lightgbm'" and src["column"] == "y_score"
    assert bench["sources"]["models/challenger_v5/calibrated/predictions_validation_calibrated.parquet"]["column"] == "y_prob_platt"


def test_realised_loss_ladder_at_85pct(curves: dict) -> None:
    avoided = [curves[m][85]["avoided_actual_loss_lgd1"] for m in MODEL_IDS]
    assert avoided == sorted(avoided)  # Champion A < V5 < P2 < E08 on realised loss
    assert round(0.45 * curves["v5_clean_platt"][85]["avoided_actual_loss_lgd1"] / 1e6, 2) == 152.77  # same as the 2A API test
    assert round(0.45 * curves["champion_a"][85]["avoided_actual_loss_lgd1"] / 1e6, 2) == 149.76


def test_p2_attribution_at_85pct_range_and_null_at_100(bench: dict) -> None:
    att = {p["retention_pct"]: p for p in bench["attribution"]["points"]}
    a85 = att[85]
    assert round(a85["p2_share_of_avoided_loss_pct"], 1) == 70.1 and round(a85["p2_share_of_bad_capture_pct"], 1) == 78.5
    assert a85["v5_to_p2_extra_caught_defaults"] + a85["p2_to_e08_extra_caught_defaults"] == a85["v5_to_e08_extra_caught_defaults"]
    assert (att[100]["p2_share_of_avoided_loss_pct"], att[100]["p2_share_of_bad_capture_pct"]) == (None, None)  # no 0/0
    rng = bench["attribution"]["range_50_95"]["p2_share_of_avoided_loss_pct"]
    assert (round(rng["min_pct"], 1), round(rng["max_pct"], 1)) == (56.5, 88.0)
    assert "E08 Hybrid (GATv2 + TabM + ghép mô hình)" in bench["attribution"]["note_vi"]


def test_share_guard() -> None:
    assert E.share(1.0, 0.0, 1e-9) is None and E.share(1.0, -5.0, 1e-9) is None and E.share(7.0, 10.0, 1e-9) == 70.0


def test_builder_scripts_never_spell_the_holdout_split_name() -> None:
    for rel in ("scripts/build_e08_economic_benchmark.py", "scripts/build_ui_research_snapshot.py"):
        assert "QUARANTINED_INTERNAL_TEST" not in (REPO_ROOT / rel).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------- rebuild + 2A <-> 2C parity
def _local_inputs_present() -> bool:
    return E.MATRIX_DIR.joinpath("X_validation_v2.parquet").is_file() and all((REPO_ROOT / rel).is_file() for _, _, rel, *_ in E.MODELS)


@pytest.mark.skipif(not _local_inputs_present(), reason="gitignored VALIDATION parquets / Gold matrix not present (fresh clone)")
def test_committed_benchmark_is_byte_exact_with_a_fresh_build(bench: dict) -> None:
    assert E.render(E.build()) == (REPO_ROOT / E.OUT).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from credit_risk.api.config import APIConfig
    from credit_risk.api.service import DecisionSupportService

    # The 2C benchmark is a locked V5 study, so the 2A algorithm is compared on the V5 scores, not on whatever model serves.
    v5 = REPO_ROOT / "models" / "challenger_v5"
    try:
        config = APIConfig(audit_db_path=tmp_path_factory.mktemp("wave2c") / "audit.db",
                           challenger_predictions_path=v5 / "predictions_validation_clean_3way.parquet",
                           challenger_calibrator_params_path=v5 / "calibrated" / "calibrator_params.json")
        return DecisionSupportService(config).get_cutoff_simulation()
    except Exception as exc:  # noqa: BLE001 - serving data absent on a fresh clone
        pytest.skip(f"serving data unavailable: {type(exc).__name__}: {exc}")


def test_2a_api_and_2c_benchmark_agree_point_by_point(curves: dict, bench: dict, sim) -> None:
    assert (sim.total_cases, sim.total_defaults) == (bench["total_cases"], bench["total_defaults"])
    assert sim.total_actual_loss_lgd1 == pytest.approx(bench["total_actual_loss_lgd1"], abs=1e-6)
    for mid, api_curve in (("v5_clean_platt", sim.challenger), ("champion_a", sim.champion)):
        for r, p in curves[mid].items():
            api = api_curve[r - 1].model_dump()
            assert api["retention_pct"] == r
            for k, v in p.items():
                assert api[k] == pytest.approx(v, abs=1e-6), (mid, r, k)


# ---------------------------------------------------------------------------------------------------------------- research snapshot
@pytest.fixture(scope="module")
def snap() -> dict:
    return S.build_snapshot(REPO_ROOT)


def test_snapshot_monthly_shift_covers_12_months_with_the_april_boundary(snap: dict) -> None:
    ms = snap["lockbox_test"]["monthly_shift"]
    assert [m["month"] for m in ms] == S.SHIFT_MONTHS and len(ms) == 12 and ms[0]["month"] == "2019-11" and ms[-1]["month"] == "2020-10"
    bands = [m["period_band"] for m in ms]
    assert bands == ["TRAIN_STOP"] * 2 + ["VALIDATION"] * 3 + ["BOUNDARY_VAL_TEST"] + ["LOCKBOX_TEST"] * 6
    apr = ms[5]
    assert (apr["month"], apr["period_band"], apr["rows"], apr["n_pos"], round(apr["default_rate_pct"], 2)) == ("2020-04", "BOUNDARY_VAL_TEST", 8_289, 179, 2.16)
    assert all(m["e08_auc"] > m["v5_auc"] for m in ms)  # E08 lead holds before and through COVID
    assert "10–30/04" in snap["lockbox_test"]["monthly_shift_note_vi"]


def test_snapshot_economic_block_is_simulation_only(snap: dict, bench: dict) -> None:
    eb = snap["economic_benchmark"]
    assert (eb["status"], eb["serving_api_bound"]) == ("SIMULATION_ONLY", False)
    assert "sources" not in eb and eb["models"] == bench["models"] and eb["attribution"] == bench["attribution"]
    text = (REPO_ROOT / S.OUT).read_text(encoding="utf-8")
    assert '"economic_benchmark": {' in text and '"BOUNDARY_VAL_TEST"' in text
