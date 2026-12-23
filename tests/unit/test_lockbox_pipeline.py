"""SPEC-LOCKBOX-EVAL-V1.1 (Step 3): perimeter, blind barrier, OOD patches, statistics and the synthetic smoke test of the quarantined branch.

The smoke test builds a small synthetic Silver release in tmp_path (schemas from silver.contracts._CANONICAL_SCHEMAS) whose split map labels
40 cases QUARANTINED_INTERNAL_TEST, then runs the real 4-phase scorer on it with the real locked model artifacts. No byte of the real
quarantined data is read anywhere in this file.
"""

from __future__ import annotations

import ast
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sklearn.metrics import average_precision_score

from credit_risk.lockbox import contracts as C
from credit_risk.lockbox import evaluate as EV
from credit_risk.lockbox import pipeline as P
from credit_risk.silver.contracts import _CANONICAL_SCHEMAS
from credit_risk.silver.lifecycle import MANDATORY_QUALITY_GATES, WAVE_TABLES, SilverLifecycleManager
from credit_risk.silver.storage import SilverStorageResolver
from credit_risk.silver.validation import is_date_column

QUARANTINED = "QUARANTINED_INTERNAL_TEST"
SYNTH_RELEASE = "SREL_SYNTH_LOCKBOX"
LOCKBOX_SRC = Path(C.__file__).resolve().parent
ARROW = {"BIGINT": pa.int64(), "DOUBLE": pa.float64(), "VARCHAR": pa.string(), "BOOLEAN": pa.bool_()}
META_COLS = [("_silver_source_shard", pa.string()), ("_silver_file_row_number", pa.int64()), ("_silver_dq_status", pa.string()),
             ("_silver_dq_flags", pa.list_(pa.string())), ("_silver_nonfinite_count", pa.int32())]
CATEGORY_VALUES = {"status_219L": ["A", "D", "K", "T"], "empl_employedtotal_800L": ["LESS_ONE", "MORE_ONE", "MORE_FIVE"]}


# ---------------------------------------------------------------------------------------------------------------------
# synthetic Silver release
# ---------------------------------------------------------------------------------------------------------------------
def _cases() -> pd.DataFrame:
    rows = [(9001 + i, QUARANTINED, QUARANTINED, date(2020, 5 + i % 5, 10 + i % 15)) for i in range(40)]
    rows += [(1001 + i, "TRAIN", "TRAIN_FIT", date(2019, 3 + i % 6, 5 + i)) for i in range(10)]
    rows += [(2001 + i, "TRAIN", "TRAIN_STOP", date(2019, 11, 5 + i)) for i in range(5)]
    rows += [(3001 + i, "VALIDATION", "VALIDATION", date(2020, 2, 3 + i)) for i in range(5)]
    return pd.DataFrame(rows, columns=["case_id", "split", "subsplit", "t0"])


def _value(col: str, typ: str, rng: np.random.Generator, t0: date) -> object:
    if rng.random() < 0.12:
        return None
    if typ == "BOOLEAN":
        return bool(rng.integers(0, 2))
    if typ == "BIGINT":
        return int(rng.integers(0, 50))
    if typ == "DOUBLE":
        if "month" in col.lower():
            return float(rng.integers(1, 13))
        if "year" in col.lower():
            return float(rng.integers(2016, 2021))
        return float(np.round(rng.uniform(0, 5000), 2))
    if is_date_column(col):  # mostly before T0, ~10% on/after T0 so the PIT filters have work to do
        return str(t0 + timedelta(days=int(rng.integers(1, 120)))) if rng.random() < 0.1 else str(t0 - timedelta(days=int(rng.integers(1, 2500))))
    return str(rng.choice(CATEGORY_VALUES.get(col, ["a", "b", "c"])))


def _table(name: str, cases: pd.DataFrame, rng: np.random.Generator) -> pa.Table:
    schema = _CANONICAL_SCHEMAS[name]
    records: list[dict[str, object]] = []
    for c in cases.itertuples():
        if name == "base":
            records.append({"case_id": c.case_id, "date_decision": str(c.t0), "MONTH": c.t0.year * 100 + c.t0.month, "WEEK_NUM": int(rng.integers(0, 90)),
                            "target": int(rng.integers(0, 2))})
            continue
        depth1 = name.endswith("_1") or name.endswith("_2")
        n1 = 25 if (name == "applprev_1" and c.case_id == 9001) else (int(rng.integers(0, 4)) if depth1 else 1)
        for g1 in range(n1):
            n2 = int(rng.integers(1, 4)) if name.endswith("_2") else 1
            for g2 in range(n2):
                r = {col: _value(col, typ, rng, c.t0) for col, typ in schema.items() if col not in ("case_id", "num_group1", "num_group2")}
                if name == "applprev_1" and c.case_id == 9001:
                    r["creationdate_885D"] = str(c.t0 - timedelta(days=30 * (g1 + 1)))  # 25 events strictly before T0 (cap patch)
                r["case_id"] = c.case_id
                if "num_group1" in schema:
                    r["num_group1"] = g1
                if "num_group2" in schema:
                    r["num_group2"] = g2
                records.append(r)
    n = len(records)
    cols = {col: [r.get(col) for r in records] for col in schema}
    cols |= {"_silver_source_shard": [f"train_{name}.parquet"] * n, "_silver_file_row_number": list(range(n)), "_silver_dq_status": ["VALID"] * n,
             "_silver_dq_flags": [[] for _ in range(n)], "_silver_nonfinite_count": [0] * n}
    fields = [(col, ARROW[typ]) for col, typ in schema.items()] + META_COLS
    return pa.Table.from_pydict(cols, schema=pa.schema(fields))


def build_synthetic_silver(root: Path, release_id: str = SYNTH_RELEASE) -> tuple[SilverStorageResolver, pd.DataFrame]:
    resolver = SilverStorageResolver(base_dir=root)
    mgr = SilverLifecycleManager(resolver)
    mgr.create_release(release_id, bronze_batch_id="B_SYNTH_LOCKBOX")
    cases, rng = _cases(), np.random.default_rng(7)
    for i, wave in enumerate(("WAVE_1", "WAVE_2", "WAVE_3"), start=1):
        batch = f"SBATCH_LB_W{i}"
        mgr.create_batch(release_id, batch, wave)
        mgr.start_batch(release_id, batch)
        staging = resolver.get_staging_dir(release_id, batch)
        counts = {}
        for tbl in WAVE_TABLES[wave]:
            t = _table(tbl, cases, rng)
            (staging / "tables" / tbl).mkdir(parents=True, exist_ok=True)
            pq.write_table(t, staging / "tables" / tbl / "part_0.parquet")
            counts[tbl] = {"source": t.num_rows, "accepted": t.num_rows, "quarantined": 0}
        if wave == "WAVE_1":
            path = resolver.get_pinned_case_split_map_path(release_id=release_id, batch_id=batch, is_staging=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(cases[["case_id"]].assign(internal_split=cases["split"], internal_subsplit=cases["subsplit"]),
                                                preserve_index=False), path)
        mgr.verify_batch(release_id, batch, gate_results={g: True for g in MANDATORY_QUALITY_GATES}, row_counts=counts)
        mgr.commit_batch(release_id, batch)
    # like the real release: a release-level copy serves the tables of WAVE_2 / WAVE_3 (the reader's fallback location)
    release_map = resolver.get_pinned_case_split_map_path(release_id=release_id)
    release_map.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(resolver.get_pinned_case_split_map_path(release_id=release_id, batch_id="SBATCH_LB_W1"), release_map)
    return resolver, cases


@pytest.fixture(scope="module")
def synthetic_silver(tmp_path_factory) -> tuple[Path, pd.DataFrame]:
    root = tmp_path_factory.mktemp("lockbox_silver")
    _, cases = build_synthetic_silver(root)
    return root, cases


# ---------------------------------------------------------------------------------------------------------------------
# 1. smoke test of the quarantined branch (synthetic) + perimeter
# ---------------------------------------------------------------------------------------------------------------------
def test_smoke_quarantined_branch_runs_all_four_phases_on_synthetic_silver(synthetic_silver, tmp_path: Path) -> None:
    root, cases = synthetic_silver
    res = P.score_split(QUARANTINED, silver_release_id=SYNTH_RELEASE, data_root=root, work_dir=tmp_path / "work", blind=True)
    q_ids = np.sort(cases.loc[cases["subsplit"] == QUARANTINED, "case_id"].to_numpy())
    assert res["split"] == QUARANTINED and res["phases"][1]["outside_count"] == 0 and res["phases"][1]["rows"] == 40
    for name in C.STREAMS:
        df = pd.read_parquet(res["streams"][name])
        assert list(df.columns) == ["case_id", "date_decision", "y_score"], name  # M5: blind files
        assert np.array_equal(df["case_id"].to_numpy(), q_ids), name  # only the requested split, never TRAIN / VALIDATION cases
        assert np.isfinite(df["y_score"]).all() and df["y_score"].between(0, 1).all(), name
    e06 = pd.read_parquet(tmp_path / "work" / "features" / "e06.parquet")
    assert res["phases"][3]["n_ev_gt_cap"] == 1 and e06.loc[e06["case_id"] == 9001, "seq_capped"].item() == 1.0  # 25 events -> capped to 20
    for f in (tmp_path / "work").rglob("*.parquet"):
        C.assert_blind(pq.read_schema(f).names, str(f))  # no label column anywhere in the work folder


def test_real_quarantined_split_is_refused_while_dec_is_proposed(tmp_path: Path) -> None:
    text = (C.REPO_ROOT / "DECISIONS.md").read_text(encoding="utf-8")
    proposed = tmp_path / "DECISIONS.md"
    proposed.write_text(text.replace("- Status: ACCEPTED (explicitly signed off by Human on 2026-12-02 after Step 2", "- Status: PROPOSED (test copy; awaiting Step 2"), encoding="utf-8")
    assert C.decision_status(decisions_path=proposed) == "PROPOSED"
    with pytest.raises(C.LockboxPerimeterError, match="not ACCEPTED"):
        C.authorize_split(QUARANTINED, C.LOCKED_SILVER_RELEASE, C.real_data_root(), proposed)
    with pytest.raises(C.LockboxPerimeterError):  # another release id on the real data root is still real data
        C.authorize_split(QUARANTINED, "SREL_OTHER", C.real_data_root(), proposed)
    for split in ("VALIDATION", "train_stop"):
        assert C.authorize_split(split, C.LOCKED_SILVER_RELEASE, C.real_data_root(), proposed) in C.DRY_RUN_SPLITS


def test_accepted_decision_opens_the_gate() -> None:
    assert C.decision_status() == "ACCEPTED"
    assert C.authorize_split(QUARANTINED, C.LOCKED_SILVER_RELEASE, C.real_data_root()) == QUARANTINED


def test_blind_barrier_and_no_labelled_mode(tmp_path: Path) -> None:
    for cols in (["case_id", "target"], ["case_id", "y_true", "y_score"]):
        with pytest.raises(C.LockboxPerimeterError, match="label"):
            C.assert_blind(cols, "x")
        with pytest.raises(C.LockboxPerimeterError):
            P.write_blind(pd.DataFrame({c: [1] for c in cols}), tmp_path / "x.parquet")
    assert not (tmp_path / "x.parquet").exists()
    with pytest.raises(C.LockboxPerimeterError, match="labelled"):
        P.score_split("VALIDATION", silver_release_id=C.LOCKED_SILVER_RELEASE, data_root=C.real_data_root(), work_dir=tmp_path, blind=False)


def test_lockbox_package_has_no_fit_call_and_no_quarantine_literal() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("fast_check", C.REPO_ROOT / "scripts" / "fast_check.py")
    fc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fc)
    for path in sorted(LOCKBOX_SRC.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        calls = [n.func.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        assert not {"fit", "fit_transform", "partial_fit"} & set(calls), path.name
        rel = path.relative_to(C.REPO_ROOT).as_posix()
        assert fc.find_quarantine_violations(src, rel) == [], rel
        if rel == "src/credit_risk/lockbox/pipeline.py":
            assert rel in fc.AUTHORIZED_QUARANTINE_FILES
        else:
            assert rel not in fc.AUTHORIZED_QUARANTINE_FILES
    assert "scripts/run_lockbox_evaluation.py" in fc.AUTHORIZED_QUARANTINE_FILES


def test_remove_tree_clears_read_only_folders(tmp_path: Path) -> None:
    import os
    import stat

    work = tmp_path / "work"
    (work / "features").mkdir(parents=True)
    (work / "features" / "a.parquet").write_bytes(b"x")
    os.chmod(work / "features" / "a.parquet", stat.S_IREAD)
    os.chmod(work / "features", stat.S_IREAD)  # Windows: read-only attribute on the folder (os.rmdir refuses it)
    P.remove_tree(work)
    assert not work.exists()


def test_work_folder_guard_never_wipes_foreign_folders(tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(C.LockboxPerimeterError, match="context.json"):
        P.score_split("VALIDATION", silver_release_id=C.LOCKED_SILVER_RELEASE, data_root=C.real_data_root(), work_dir=tmp_path)
    assert (tmp_path / "keep.txt").exists()


# ---------------------------------------------------------------------------------------------------------------------
# 2. locked artifacts and OOD patches
# ---------------------------------------------------------------------------------------------------------------------
def test_artifact_pins_and_e08_scalers(tmp_path: Path) -> None:
    C.verify_pins(C.ARTIFACT_PINS)
    scalers = C.load_e08_scalers()
    assert len(scalers["cba_scaler"]["mean"]) == 10 and len(scalers["case_scaler"]["std"]) == 8
    rel = C.V5 + "e10_routing/gated_lr_e10.json"
    (tmp_path / rel).parent.mkdir(parents=True)
    shutil.copy(C.REPO_ROOT / rel, tmp_path / rel)
    (tmp_path / rel).write_bytes((tmp_path / rel).read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        C.verify_pins({rel: C.ARTIFACT_PINS[rel]}, root=tmp_path)


def test_seq_cap_keeps_the_20_most_recent_events_and_flags_n_ge_20() -> None:
    from credit_risk.models import sequence_e06_e07 as S

    n = np.array([25, 20, 19, 0])
    off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    e = int(off[-1])
    store = S.RaggedSequences(np.arange(4), off, np.arange(e * 16, dtype=np.float32).reshape(e, 16), np.arange(e, dtype=np.int32),
                              np.zeros(4, np.int32), np.zeros((e, 5), np.float32))
    capped, flag = P.cap_sequences(store)
    assert capped.n_ev.tolist() == [20, 20, 19, 0] and flag.tolist() == [1.0, 1.0, 0.0, 0.0]
    assert capped.cdays[:20].tolist() == list(range(5, 25))  # the last 20 of case 0, in chronological order
    same, flag2 = P.cap_sequences(S.RaggedSequences(np.arange(2), np.array([0, 3, 5]), store.x[:5], store.cdays[:5], np.zeros(2, np.int32), store.raw[:5]))
    assert same.n_ev.tolist() == [3, 2] and flag2.tolist() == [0.0, 0.0]


def test_unseen_employment_length_becomes_nan_instead_of_raising() -> None:
    from credit_risk.models import hetero_gnn_e08 as G

    frame = pd.DataFrame({c: [1.0, 2.0, 3.0] for c in G.CASE_COLS})
    frame["employment_length"] = ["MORE_ONE", "NEW_LABEL_2020", None]
    with pytest.raises(ValueError, match="unknown employment_length"):
        G.case_transform(frame)
    out = P.lockbox_case_transform(frame)
    emp = G.CASE_COLS.index("employment_length")
    assert out[0, emp] == 1.0 and np.isnan(out[1, emp]) and np.isnan(out[2, emp])


# ---------------------------------------------------------------------------------------------------------------------
# 3. statistics (Q1 / Q2, Holm m = 2, bootstrap PR-AUC, shift, mature months, sensitivity)
# ---------------------------------------------------------------------------------------------------------------------
def _scores(n: int = 6000, seed: int = 3) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    e1, e2 = rng.normal(0, 0.8, n), rng.normal(0, 0.6, n)
    expit = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    return y, {"v5_clean_platt": expit(y + e1 + e2 - 2),
               "e08_ens_p2_gnn_tabm": expit(y + e1 - 2),  # same case noise minus e2: strictly better ranking
               "v5_sr11_7_clean_platt": expit(y + e1 + e2 + rng.normal(0, 0.01, n) - 2)}  # near-identical to V5


def test_delong_components_match_the_pinned_benchmark_implementation() -> None:
    from credit_risk.models.benchmark import delong_paired_test

    y, s = _scores()
    mine, ref = EV.delong_components(y, s["e08_ens_p2_gnn_tabm"], s["v5_clean_platt"]), delong_paired_test(y, s["e08_ens_p2_gnn_tabm"], s["v5_clean_platt"])
    assert abs(mine["auc_diff"] - ref["auc_diff"]) <= 5e-7 and abs(mine["se"] - ref["se"]) <= 5e-7


def test_confirmatory_family_q1_q2_holm_m2() -> None:
    y, s = _scores()
    fam = EV.confirmatory_family(y, s)
    assert fam["family_size"] == 2 and set(EV.CONFIRMATORY) == {"Q1", "Q2"}
    q1, q2 = fam["Q1"], fam["Q2"]
    assert q1["auc_diff"] > 0 and q1["reject_h0"]  # clearly better model: superiority shown
    assert q2["margin"] == 0.005 and q2["reject_h0"]  # near-identical model: non-inferior within 0.005
    lo, hi = sorted((q1["p_one_sided"], q2["p_one_sided"]))
    p_adj = sorted((q1["p_holm"], q2["p_holm"]))
    assert p_adj[0] == pytest.approx(min(1.0, 2 * lo)) and p_adj[1] == pytest.approx(max(min(1.0, 2 * lo), min(1.0, hi)))
    worse = dict(s, v5_sr11_7_clean_platt=1 / (1 + np.exp(-(y + np.random.default_rng(9).normal(0, 3.0, len(y)) - 2))))
    assert not EV.confirmatory_family(y, worse)["Q2"]["reject_h0"]  # a much worse model is not declared non-inferior


def test_weighted_average_precision_matches_sklearn() -> None:
    rng = np.random.default_rng(5)
    y = (rng.random(3000) < 0.2).astype(int)
    s = np.round(rng.random(3000), 2)  # many ties
    w = rng.integers(0, 4, 3000).astype(float)
    prep = EV._ap_prep(y, s)
    assert EV._weighted_ap(*prep, np.ones(3000)) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert EV._weighted_ap(*prep, w) == pytest.approx(average_precision_score(y, s, sample_weight=w), abs=1e-12)


def test_pr_auc_bootstrap_is_paired_reproducible_and_gates_q2() -> None:
    y, s = _scores(3000)
    a = EV.pr_auc_paired_bootstrap(y, s["v5_sr11_7_clean_platt"], s["v5_clean_platt"], n_boot=200, seed=1)
    assert a == EV.pr_auc_paired_bootstrap(y, s["v5_sr11_7_clean_platt"], s["v5_clean_platt"], n_boot=200, seed=1)
    same = EV.pr_auc_paired_bootstrap(y, s["v5_clean_platt"], s["v5_clean_platt"], n_boot=50)
    assert same["delta_pr_auc"] == 0.0 and same["ci_95_low"] == 0.0 == same["ci_95_high"]  # paired: identical scores never differ
    gate = EV.q2_business_gate(y, s["v5_sr11_7_clean_platt"], s["v5_clean_platt"], monotonicity_violations=0, n_boot=200)
    assert gate["pass"] and not EV.q2_business_gate(y, s["v5_sr11_7_clean_platt"], s["v5_clean_platt"], monotonicity_violations=1, n_boot=50)["pass"]


def test_frozen_shift_mature_months_and_sensitivity_subset() -> None:
    p = np.array([0.01, 0.2, 0.5, 0.9])
    z = np.log(p / (1 - p)) + 0.7
    assert np.allclose(EV.apply_shift(p, 0.7), 1 / (1 + np.exp(-z)))
    dates = pd.Series(["2020-05-01"] * 10_000 + ["2020-06-15"] * 12_000 + ["2020-10-05"] * 5)
    assert EV.mature_months(dates) == ["2020-05", "2020-06"]  # the 5-day October tail is excluded
    keep = EV.sensitivity_mask(dates)
    assert keep[:22_000].all() and not keep[22_000:].any()  # max date - 30 days drops only the tail


def test_phase5b_metric_blocks() -> None:
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.05, 0.04, 0.03, 0.02, 0.01])
    assert EV.top_capture(y, s) == 0.5  # top 10% = 1 case (0.9, a default) out of 2 defaults
    assert EV.ranking_block(y, s)["evaluable"] and not EV.ranking_block(y[2:4], s[2:4])["evaluable"]
    policy = {"zones_by_capacity": {"capacity_10pct": {"AUTO_APPROVE": {"pd_lt": 0.1}, "MAKER_CHECKER_REVIEW": {"pd_ge": 0.1, "pd_le": 0.5},
                                                       "AUTO_REJECT": {"pd_gt": 0.5}}}}
    z = EV.grey_zone_block(y, s, policy)["capacity_10pct"]
    assert (z["AUTO_APPROVE"]["n"], z["MAKER_CHECKER_REVIEW"]["n"], z["AUTO_REJECT"]["n"]) == (5, 3, 2)  # 0.1 and 0.5 fall in the review band
    assert z["AUTO_REJECT"]["bad_rate"] == 0.5 and z["MAKER_CHECKER_REVIEW"]["bad_rate"] == pytest.approx(1 / 3)
    meta = pd.DataFrame({"regime": ["BOTH", "NEITHER", "ONLY_CBA"], "is_no_history_total": [False, True, True], "is_no_graph_neighbors": [False, True, False]})
    m = EV.thin_file_masks(meta)
    assert set(m) == set(EV.THIN_FILE_GROUPS) and m["NEITHER"].tolist() == [False, True, False] and m["NO_HISTORY_TOTAL"].sum() == 2
    rng = np.random.default_rng(0)
    n = 4000
    dates = pd.Series(pd.to_datetime("2020-05-01") + pd.to_timedelta(rng.integers(0, 61, n), unit="D")).dt.strftime("%Y-%m-%d")
    week = pd.to_datetime(dates).dt.isocalendar().week.to_numpy()
    yy = (rng.random(n) < 0.2).astype(int)
    w = EV.weekly_gini(yy, yy + rng.normal(0, 1, n), week, dates, min_rows=1000)
    assert w["mature_months"] == ["2020-05", "2020-06"] and w["n_weeks"] >= 8 and 0 < w["mean_gini"] < 1 and w["theil_sen_slope"] is not None


def test_phase5a_then_phase5b_end_to_end_on_synthetic_silver(synthetic_silver, tmp_path: Path) -> None:
    """The real runner code paths, outputs into a temporary git repo: 5A blind export + manifest, one-shot guards, commit gate, 5B report."""
    import importlib.util
    import subprocess

    spec = importlib.util.spec_from_file_location("run_lockbox_evaluation", C.REPO_ROOT / "scripts" / "run_lockbox_evaluation.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    root, cases = synthetic_silver
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-c", "user.name=lockbox-test", "-c", "user.email=lockbox@test", *a], cwd=repo, capture_output=True, text=True, check=True)  # noqa: E731
    git("init", "-q")
    for rel in (C.SPEC_PATH, C.VAL_SHIFTS, C.E08_SCALERS, R.ROUTING_POLICY):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(C.REPO_ROOT / rel, repo / rel)
    kw = {"repo_root": repo, "split": QUARANTINED, "silver_release_id": SYNTH_RELEASE, "data_root": root}

    m = R.phase5a(**kw, work_dir=tmp_path / "work", expected_rows=40)
    q_ids = np.sort(cases.loc[cases["subsplit"] == QUARANTINED, "case_id"].to_numpy())
    assert m["labels_read"] == 0 and m["rows"] == 40 and m["outside_count"] == 0 and set(m["phases"]) == {"1", "2", "3", "4"}
    outputs = [C.phase5a_prediction_file(s) for s in C.STREAMS] + [C.BLIND_METADATA]
    assert set(m["files"]) == set(outputs) | {C.SPEC_PATH, C.VAL_SHIFTS, C.E08_SCALERS, R.ROUTING_POLICY}
    assert all(C.sha256_file(repo / rel) == sha for rel, sha in m["files"].items())
    for rel in outputs:
        cols = pq.read_schema(repo / rel).names
        assert cols == (C.BLIND_METADATA_COLUMNS if rel == C.BLIND_METADATA else C.PREDICTION_COLUMNS), rel
        assert np.array_equal(pd.read_parquet(repo / rel, columns=["case_id"])["case_id"].to_numpy(), q_ids), rel
    meta = pd.read_parquet(repo / C.BLIND_METADATA)
    assert set(meta["regime"]) <= set(EV.THIN_FILE_GROUPS[:4]) and (meta["is_no_graph_neighbors"] == (meta["regime"] == "NEITHER")).all()
    mono = m["monotonicity_x_test"]
    assert mono["violations"] == 0 and mono["sample_rows"] == 40 and mono["labels_read"] == 0 and len(mono["per_feature"]) == 9
    assert set(m["silver_coverage"]) == {"applprev", "cba", "cbb", "person", "static"}

    with pytest.raises(SystemExit, match="already exists"):  # one-shot: the manifest is never overwritten
        R.phase5a(**kw, work_dir=tmp_path / "work2", expected_rows=40)
    with pytest.raises(C.LockboxPerimeterError, match="committed"):  # no label before the manifest is in git
        R.phase5b(**kw, n_boot=50, min_rows=5)
    git("add", C.TEST_MANIFEST)
    git("commit", "-q", "-m", "phase 5A manifest")
    pred = repo / C.phase5a_prediction_file(C.STREAMS[0])
    original = pred.read_bytes()
    pred.write_bytes(original + b"\0")
    with pytest.raises(C.LockboxPerimeterError, match="SHA-256"):  # a prediction changed after 5A
        R.phase5b(**kw, n_boot=50, min_rows=5)
    pred.write_bytes(original)

    rep = R.phase5b(**kw, n_boot=50, min_rows=5)
    prim = rep["results"]["primary"]
    assert prim["rows"] == 40 and set(prim["confirmatory"]) >= {"Q1", "Q2"} and prim["confirmatory"]["family_size"] == 2
    assert prim["q2_business_gate"]["monotonicity_violations"] == 0 and set(prim["streams"]) == set(C.STREAMS)
    for s in C.STREAMS:
        v = prim["streams"][s]
        assert set(v["thin_file"]) == set(EV.THIN_FILE_GROUPS) and v["calibration_shift"]["b"] == EV.load_val_shifts()[s]
        assert {"log_loss", "brier_score", "expected_calibration_error", "sla_2pct"} <= set(v["calibration_frozen"])
    assert prim["grey_zone"]["stream"] == "e10_ens_e10_gated_lr" and rep["results"]["sensitivity"]["rows"] < 40
    assert "not part of the One-Shot" in rep["champion_a_historical"]["label"]
    md = (repo / (C.FINAL_REPORT + ".md")).read_text(encoding="utf-8")
    assert "Champion A" in md and "Q2 business gate" in md
    with pytest.raises(SystemExit, match="revealed once"):
        R.phase5b(**kw, n_boot=50, min_rows=5)


def test_label_entry_point_is_gated_for_non_dry_run_splits(synthetic_silver, tmp_path: Path) -> None:
    root, cases = synthetic_silver
    q = cases.loc[cases["subsplit"] == QUARANTINED, "case_id"].to_numpy()
    with pytest.raises(C.LockboxPerimeterError, match="Phase 5A manifest"):
        EV.load_lockbox_labels_phase_5b(QUARANTINED, q, silver_release_id=SYNTH_RELEASE, data_root=root)
    proposed = tmp_path / "DECISIONS.md"
    proposed.write_text(
        (C.REPO_ROOT / "DECISIONS.md").read_text(encoding="utf-8").replace(
            "- Status: ACCEPTED (explicitly signed off by Human on 2026-12-02 after Step 2",
            "- Status: PROPOSED (test copy; awaiting Step 2",
        ),
        encoding="utf-8",
    )
    with pytest.raises(C.LockboxPerimeterError, match="not ACCEPTED"):
        EV.load_lockbox_labels_phase_5b(QUARANTINED, q, silver_release_id=C.LOCKED_SILVER_RELEASE, data_root=C.real_data_root(), decisions_path=proposed)
    with pytest.raises(C.LockboxPerimeterError, match="Phase 5A manifest"):
        EV.load_lockbox_labels_phase_5b(QUARANTINED, q, silver_release_id=C.LOCKED_SILVER_RELEASE, data_root=C.real_data_root())
    v = cases.loc[cases["subsplit"] == "VALIDATION", "case_id"].to_numpy()
    y = EV.load_lockbox_labels_phase_5b("VALIDATION", v, silver_release_id=SYNTH_RELEASE, data_root=root)
    assert y.shape == (5,) and set(np.unique(y)) <= {0, 1}
