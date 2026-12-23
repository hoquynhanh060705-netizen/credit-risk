"""TASK 05 (SPEC-TASK05-MODEL-SELECTION-V3) unit tests, plan §9.1. Synthetic data only; no project file is read."""

from __future__ import annotations

import importlib.util
import inspect
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from credit_risk.evaluation import model_selection as M

CFG = {"RANK": (M.Rep("r", 1),), "PROB": (M.Rep("p", 1),), "STAB": (M.Rep("s", -1),), "BUS": (M.Rep("b", 1),)}
PASS_ALL = {g: "PASS" for g in M.GATES}
FAIL_ONE = {**PASS_ALL, "SP-2": "FAIL"}  # a candidate outside E that only contributes observed values


def cell(r=None, p=None, s=None, b=None):
    return {"r": r, "p": p, "s": s, "b": b}


def label(model):
    return (model, "SELECTED_ROBUST")


NONE_ROBUST = ("NONE", "NONE_ROBUST")
NOT_PROVED = lambda E_by_gate_combo, cells, config: {"status": "NOT_PROVED", "label": None, "combos": []}


# ------------------------------------------------------------------ Pareto
def test_pareto_basic_and_ties():
    values = {"a": (0.9, 0.1), "b": (0.8, 0.2), "c": (0.9, 0.1), "d": (0.95, 0.3)}
    assert M.pareto_front(values, (1, -1)) == {"a", "c", "d"}
    with pytest.raises(ValueError):
        M.pareto_front({"a": (float("nan"), 0.1)}, (1, -1))
    with pytest.raises(ValueError):
        M.pareto_front({"a": (None, 0.1)}, (1, -1))


def test_pareto_cycle_example_no_epsilon():
    values = {"A": (2, 1, 0), "B": (0, 2, 1), "C": (1, 0, 2)}
    assert M.pareto_front(values, (1, 1, 1)) == {"A", "B", "C"}
    assert list(inspect.signature(M.pareto_front).parameters) == ["values", "directions"]


def test_pareto_matches_bruteforce():
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = int(rng.integers(1, 13))
        mat = rng.integers(0, 4, size=(n, 3))
        values = {f"m{i}": tuple(int(v) for v in mat[i]) for i in range(n)}
        brute = {k for k, a in values.items()
                 if not any(all(x >= y for x, y in zip(b, a)) and any(x > y for x, y in zip(b, a)) for b in values.values())}
        front = M.pareto_front(values, (1, 1, 1))
        assert front == brute and front


# ------------------------------------------------------------------ uncertainty, CI reuse
def test_uncertainty_annotation():
    assert M.uncertainty_annotation(0.2, (0.1, 0.3), None) == "BEYOND_UNCERTAINTY"
    assert M.uncertainty_annotation(0.1, (-0.1, 0.3), None) == "WITHIN_UNCERTAINTY"
    assert M.uncertainty_annotation(0.02, None, 0.01) == "BEYOND_EPS_APPROX"
    assert M.uncertainty_annotation(-0.005, None, 0.01) == "WITHIN_EPS_APPROX"
    assert M.uncertainty_annotation(0.02, None, None) == "UNCERTAINTY_MISSING"


def test_pair_ci_reuse_direction():
    row = {"a": "B_R", "b": "B", "metric": "delta_auc", "status": "EVALUATED", "ci_valid": "", "delta": "0.0005", "ci_low": "0.0001",
           "ci_high": "0.0009"}
    tables = {"pairs": [row], "mode_r": [], "mode_r_reference": "v5_platt"}
    got = M.match_pair_ci("B", "B_R", "roc_auc", tables)
    assert (got["delta"], got["ci_low"], got["ci_high"]) == (-0.0005, -0.0009, -0.0001)
    assert M.uncertainty_annotation(got["delta"], (got["ci_low"], got["ci_high"]), None) == "BEYOND_UNCERTAINTY"
    assert M.match_pair_ci("B_R", "B", "roc_auc", tables)["delta"] == 0.0005
    assert M.match_pair_ci("B", "B_R", "abs_mean_pd_minus_rate", tables) is None
    assert M.match_pair_ci("B", "B_R", "roc_auc", {**tables, "pairs": [{**row, "ci_valid": "False"}]}) is None
    assert M.match_pair_ci("B", "B_R", "roc_auc", {**tables, "pairs": [{**row, "status": "UNDEFINED"}]}) is None
    boot = {"model_id": "B", "metric": "bad_rate_approved", "delta_vs_v5_platt": "0.002", "ci_low": "0.001", "ci_high": "0.003"}
    t2 = {"pairs": [], "mode_r": [boot], "mode_r_reference": "v5_platt"}
    assert M.match_pair_ci("B", "v5_platt", "mode_r_bad_rate_approved", t2)["delta"] == 0.002
    assert M.match_pair_ci("v5_platt", "B", "mode_r_bad_rate_approved", t2)["ci_low"] == -0.003
    assert M.match_pair_ci("B", "B_R", "mode_r_bad_rate_approved", t2) is None


# ------------------------------------------------------------------ MCDA primitives
def test_minmax_direction_and_no_spread():
    z, flat = M.minmax_normalize({"a": 1.0, "b": 3.0, "c": 2.0}, -1)
    assert z == {"a": 1.0, "b": 0.0, "c": 0.5} and not flat
    z, flat = M.minmax_normalize({"a": 2.0, "b": 2.0}, 1)
    assert z == {"a": 0.0, "b": 0.0} and flat


def test_simplex_grid():
    for k, n in ((4, 1771), (3, 231), (2, 21), (1, 1)):
        grid = M.simplex_grid(k)
        assert len(grid) == n == len(set(grid))
        assert all(sum(w) == Fraction(1) and min(w) >= 0 for w in grid)


def test_competition_ranks_ties():
    assert M.competition_ranks({"a": 0.9, "b": 0.9, "c": 0.5}) == {"a": 1, "b": 1, "c": 3}
    assert M.competition_ranks({"a": 0.9, "b": 0.9 - 1e-13}) == {"a": 1, "b": 1}


def test_structure_frequency_equal_mass():
    got = M.structure_frequency([{"c": 10, "d": 0}, {"c": 0, "d": 10}], 10)
    assert got["c"]["freq"] == Fraction(1, 2) and got["c"]["min_r"] == 0
    assert M.decide({"c", "d"}, "c", {"SEPARATE": {"c": got["c"]["freq"]}}) == NONE_ROBUST
    assert M.decide({"c"}, "c", {"SEPARATE": {"c": Fraction(1)}, "MERGED_RANK_BUS": {"c": Fraction(2, 5)}}) == NONE_ROBUST


def test_family_config_rejects_double_counting():
    M.check_family_config([("RANK", "roc_auc"), ("PROB", "ece")])
    for bad in ([("RANK", "roc_auc"), ("RANK", "ap")], [("RANK", "gini")], [("PROB", "log_loss")], [("PROB", "brier")], [("RANK", "ks")]):
        with pytest.raises(ValueError):
            M.check_family_config(bad)
    for family, reps in M.DEFAULT_CONFIG.items():
        for rep in reps:
            M.check_family_config([(family, rep.metric)])
    assert len(M.DEFAULT_CONFIG["RANK"]) * len(M.DEFAULT_CONFIG["PROB"]) * len(M.DEFAULT_CONFIG["STAB"]) * len(M.DEFAULT_CONFIG["BUS"]) == 96


def test_mcda_excludes_family_with_missing():
    cells = {"A": cell(1, 1, 0.1, 1), "B": cell(0, 0, None, 0)}
    got = M.evaluate_mcda(["A", "B"], cells, CFG)
    assert got["not_scored"] == {"STAB": ["B"]} and got["scored"] == ["RANK", "PROB", "BUS"]
    assert len(got["structures"]["SEPARATE"]["slots"]) == 3
    assert cells["B"]["s"] is None


def test_select_core_outcomes():
    cells = {"A": cell(1, 1, 0.1, 1), "B": cell(0, 0, 0.2, 0)}
    assert M.select_core([], cells, CFG) == ("NONE", "NO_ELIGIBLE_CANDIDATE")
    assert M.select_core(["A"], cells, CFG) == ("NONE", "SINGLE_ELIGIBLE_REQUIRES_HUMAN_DECISION")
    assert M.select_core(["A", "B"], cells, CFG) == label("A")
    assert M.decide({"A"}, "A", {"SEPARATE": {"A": Fraction(1, 2)}}) == NONE_ROBUST
    assert M.decide({"B"}, "A", {"SEPARATE": {"A": Fraction(1)}}) == NONE_ROBUST  # not on the front


# ------------------------------------------------------------------ gates and provenance
GOOD_ROW = {"log_loss": 0.15, "brier": 0.039, "ece": 0.005, "mean_pd_minus_rate": -0.005, "n_clipped_low": 0, "n_clipped_high": 0}
NAIVE = {"log_loss": 0.18, "brier": 0.042, "ece": 0.013, "mean_pd_minus_rate": -0.013, "n_clipped_low": 0, "n_clipped_high": 0}


def test_probability_validity_name_independent():
    def status(row, split=("train_stop",)):
        return M.probability_validity(row, NAIVE, list(split) if split else None)["status"]

    assert status({**GOOD_ROW, "prob_type": "raw"}) == "PASS"
    assert status({**GOOD_ROW, "prob_type": "Platt", "n_clipped_low": 1}) == "FAIL"
    assert status({**GOOD_ROW, "ece": 0.013}) == "FAIL"
    assert status({**GOOD_ROW, "mean_pd_minus_rate": 0.02}) == "FAIL"
    assert status({**GOOD_ROW, "log_loss": 0.19}) == "FAIL"
    assert status({**GOOD_ROW, "brier": 0.043}) == "FAIL"
    assert status(GOOD_ROW, ("validation",)) == "FAIL"
    assert status({**GOOD_ROW, "brier": None}) == "MISSING"
    assert status(GOOD_ROW, None) == "MISSING"


def test_fit_split_provenance():
    sha = "a" * 64
    chain = {"ens_p2_tabm": {"spec_id": "SPEC-E03-GRAND-ENSEMBLE-V1"}, "inputs": {M.E03_PLAN_PATH: sha},
             "selection_rule": "lowest TRAIN_STOP Log-Loss; VALIDATION never used"}
    src = {"I23": {"fit_dataset": "TRAIN_STOP (2019-11 to 2019-12)"}, "I32": {"fitted_on": "TRAIN_STOP"}, "I29": chain, "I34_sha256": sha,
           "T-E03": True, "I33": {"data": {"preprocessor_fit_split": "train_fit", "early_stopping_split": "train_stop"}},
           "I24": {"fit_dataset": "VALIDATION"}}
    assert M.read_fit_split("v5_platt", src)["value"] == ["train_stop"]
    assert M.read_fit_split("ens_e10_gated_lr", src)["value"] == ["train_stop"]
    assert M.read_fit_split("tabm_avg3", src)["value"] == ["train_fit", "train_stop"]
    assert M.read_fit_split("ens_p2_tabm", src)["value"] == ["train_stop"]
    for broken in ({**src, "I29": {**chain, "inputs": {}}}, {**src, "T-E03": False}, {**src, "I34_sha256": "b" * 64},
                   {**src, "I29": {**chain, "ens_p2_tabm": {"spec_id": "OTHER"}}}):
        assert M.read_fit_split("ens_p2_tabm", broken)["value"] is None
    got = M.read_fit_split("lgbm_p2_seq", src)  # selection_rule "VALIDATION never used" is not a source
    assert got["value"] is None and got["reason_code"] == "FIT_SPLIT_SOURCE_MISSING"
    assert M.read_fit_split("sr11_7_platt", {})["value"] is None
    bad = M.read_fit_split("sr11_7_platt", src)["value"]
    assert M.probability_validity(GOOD_ROW, NAIVE, bad)["status"] == "FAIL"


DOC = """# T
## C. Section
| I1 | not available timestamp |
| I4 | no clean set |
### sub
text
## G. Other
| I1 | repeated here |
"""


def test_anchored_token():
    got = M.find_anchored(DOC, "## C. Section", "| I1 |", "timestamp")
    assert got["status"] == "FOUND" and got["line"] == 3 and len(got["line_sha256"]) == 64
    assert M.find_anchored(DOC, "## C. Section", "| I", "timestamp")["status"] == "NOT_FOUND"  # two lines match the prefix
    assert M.find_anchored(DOC, "## C. Section", "| I1 |", "no clean set")["status"] == "NOT_FOUND"
    assert M.find_anchored(DOC, "## Missing", "| I1 |", "timestamp")["status"] == "NOT_FOUND"
    assert M.find_anchored(DOC, "## C. Section", None, None)["status"] == "FOUND"
    assert M.find_anchored(DOC, "## G. ", "| I1 |", "repeated", heading_is_prefix=True)["status"] == "FOUND"


def test_pe_global_never_pass():
    found = M.pe_global({f"T-G{i}": True for i in range(1, 7)})
    assert set(found.values()) == {"FAIL"}
    absent = M.pe_global({f"T-G{i}": False for i in range(1, 7)})
    assert set(absent.values()) == {"MISSING"}
    model_gates = {"A": {"PE-M1": "PASS", "PE-M2": "PASS", "PE-M3": "PASS"}}
    assert M.production_eligible(found, model_gates) == []
    assert M.production_eligible(absent, model_gates) == []


def test_compatibility_not_a_gate():
    facts = {"v": "VERIFIED", "p": "SUSPECTED", "note": "x", "validity": "PASS", "cc": "NOT_COMPATIBLE", "if": "IF-3"}
    gates = M.evaluate_gates(facts)
    assert list(gates) == list(M.GATES) and set(gates.values()) == {"PASS"}
    assert M.eligible({"X": gates}) == ["X"]
    assert M.evaluate_gates({**facts, "p": "CONFIRMED"})["SP-2"] == "FAIL"
    assert M.evaluate_gates({**facts, "p": "CONFIRMED"}, retrospective=True)["SP-2"] == "PASS"
    assert M.evaluate_gates({**facts, "note": "POST-PROBE; x"}, retrospective=True)["SP-4"] == "FAIL"
    assert M.evaluate_gates({**facts, "v": "REPORTED"})["SP-1"] == "FAIL"
    assert M.evaluate_gates({**facts, "validity": "MISSING"})["SP-3"] == "MISSING"


def test_min_level_provenance():
    assert M.min_level(["VERIFIED", "REPORTED"], "V") == "REPORTED"
    assert M.min_level(["L2", "L3"], "L") == "L3"
    assert M.min_level(["SUSPECTED", "CONFIRMED"], "P") == "CONFIRMED"
    assert M.min_level(["VERIFIED", "VERIFIED"], "V") == "VERIFIED"
    assert M.min_level(["—", "L5"], "L") == "L5"
    assert M.min_level(["—"], "P") == "—"


def test_parse_md_table():
    text = "## X\n### D.1. VALIDATION (a)\n\nintro\n\n| model_id | AUC | note |\n|---|---:|---|\n| `a` | 0,5 | — |\n| b | 0.7 | x \\| y |\n\n## Y\n"
    rows = M.parse_md_table(text, "### D.1. VALIDATION")
    assert rows[0] == {"model_id": "`a`", "AUC": "0,5", "note": "—"}
    assert rows[1]["note"] == "x | y" and len(rows) == 2
    with pytest.raises(ValueError):
        M.parse_md_table(text, "### D.9")


def test_report_guard_t05():
    limits = "1. giới hạn production-ready horizon."
    ok = f"<!-- LIMITS:BEGIN -->\n{limits}\n<!-- LIMITS:END -->\nNhãn `SELECTED_PROTOTYPE_MODEL` = `NONE`.\n"
    assert M.check_report_t05(ok, limits)["pass"]
    for phrase in ("production-ready", "sẵn sàng triển khai", "Mô hình phục vụ mới", "đã chứng minh không đổi", "tốt nhất"):
        assert not M.check_report_t05(ok + phrase, limits)["pass"], phrase
    assert not M.check_report_t05(ok.replace("giới hạn", "giới han"), limits)["pass"]


def test_path_guard_and_extension():
    for rel in ("a/lockbox/x.json", "tests/unit/x.md", "data/quarantine/x.csv", "mlflow/x.json", "05_artifacts/x.json", "a/x.parquet", "a/x.py"):
        with pytest.raises(PermissionError):
            M.guard_input(rel)
    assert M.guard_input("docs/x.md") == "docs/x.md"


# ------------------------------------------------------------------ S5: bounds
def test_bounds_sign_preserved_when_both_observed():
    cells = {"c": cell(s=0.01), "r": cell(s=0.03), "t": cell(s=None)}
    lb, ub = M.pair_bounds(cells, ["c", "r", "t"], M.Rep("s", -1))
    assert (lb[0, 1], ub[0, 1]) == (0.0, 1.0)
    assert (lb[1, 0], ub[1, 0]) == (-1.0, 0.0)
    assert (lb[0, 2], ub[0, 2]) == (-1.0, 1.0) and (lb[2, 1], ub[2, 1]) == (-1.0, 1.0)
    assert (lb[0, 0], ub[0, 0]) == (0.0, 0.0)
    lb, ub = M.pair_bounds(cells, ["c", "r"], M.Rep("s", -1))  # complete in E: exact difference
    assert (lb[0, 1], ub[0, 1]) == (1.0, 1.0)


def _counts(info, structure, model):
    s = info["structures"][structure]
    return sum(c[model] for c in s["alone"]), s["n_weights"] * len(s["alone"])


def test_ce1_bound_proof_not_critical():
    cells = {"A": cell(1, 1, None, 1), "B": cell(0, 0, None, 0), "X": cell(s=0.005), "Y": cell(s=0.010)}
    gates = {"A": PASS_ALL, "B": PASS_ALL, "X": FAIL_ONE, "Y": FAIL_ONE}
    L0 = M.select_core(["A", "B"], cells, CFG)
    assert L0 == label("A")
    proof = M.bound_check([["A", "B"]], cells, CFG)
    assert proof["status"] == "PROVED" and proof["label"] == label("A")
    assert proof["combos"][0]["freq_lb"]["SEPARATE"]["A"] == Fraction(1485, 1771)
    assert proof["combos"][0]["freq_lb"]["MERGED_RANK_BUS"]["A"] == Fraction(165, 231)
    got = M.classify_gap(L0, gates, cells, CFG)
    assert got["s5_class"] == "NOT_DECISION_CRITICAL" and got["followup_cells"] == []


def test_ce2_corner_counterexample_critical():
    cells = {"A": cell(1, 1, None, 0), "B": cell(0, 0, None, 1), "X": cell(s=0.005), "Y": cell(s=0.010)}
    gates = {"A": PASS_ALL, "B": PASS_ALL, "X": FAIL_ONE, "Y": FAIL_ONE}
    L0 = M.select_core(["A", "B"], cells, CFG)
    info = M.evaluate_mcda(["A", "B"], cells, CFG)
    assert L0 == label("A")
    assert _counts(info, "SEPARATE", "A") == (165, 231) and _counts(info, "MERGED_RANK_BUS", "A") == (20, 21)
    filled = {**cells, "A": cell(1, 1, 0.010, 0), "B": cell(0, 0, 0.005, 1)}
    info = M.evaluate_mcda(["A", "B"], filled, CFG)
    assert _counts(info, "SEPARATE", "A") == (825, 1771) and _counts(info, "MERGED_RANK_BUS", "A") == (110, 231)
    got = M.classify_gap(L0, gates, cells, CFG)
    assert got["s5_class"] == "DECISION_CRITICAL"
    assert M.final_prototype_label(L0, got["s5_class"]) == ("NONE", "PENDING_DECISION_CRITICAL_EVIDENCE")
    assert any(c["assignment"] == {("A", "s"): 0.010, ("B", "s"): 0.005} and c["label"] == NONE_ROBUST for c in got["search"]["counterexamples"])


def test_ce3_corners_agree_is_not_proof():
    cells = {"A": cell(s=0.3), "B": cell(s=None), "X": cell(s=0.0), "Y": cell(s=1.0)}
    gates = {"A": PASS_ALL, "B": PASS_ALL, "X": FAIL_ONE, "Y": FAIL_ONE}

    def select(E, c, config):
        return label("B") if 0.4 < c["B"]["s"] < 0.6 else label("A")

    got = M.classify_gap(label("A"), gates, cells, {"STAB": CFG["STAB"]}, select_fn=select, bound_fn=NOT_PROVED)
    assert got["s5_class"] == "UNDETERMINED" and got["search"]["n_evaluated"] == 2
    assert M.final_prototype_label(label("A"), got["s5_class"]) == ("NONE", "UNDETERMINED_EVIDENCE_GAP")


def test_ce4_joint_interaction_two_families():
    cells = {"A": cell(s=None, b=None), "B": cell(s=0.5, b=0.5), "X": cell(s=0.0, b=0.0), "Y": cell(s=1.0, b=1.0)}
    gates = {"A": PASS_ALL, "B": PASS_ALL, "X": FAIL_ONE, "Y": FAIL_ONE}

    def select(E, c, config):
        return label("B") if (c["A"]["s"], c["A"]["b"]) == (1.0, 1.0) else label("A")

    got = M.classify_gap(label("A"), gates, cells, {"STAB": CFG["STAB"], "BUS": CFG["BUS"]}, select_fn=select, bound_fn=NOT_PROVED)
    assert got["s5_class"] == "DECISION_CRITICAL" and got["search"]["n_evaluated"] == 4
    assert len(got["search"]["counterexamples"]) == 1


def test_ce5_gate_and_value_interaction():
    cells = {"A": cell(s=None), "B": cell(s=0.5), "D": cell(s=0.5), "X": cell(s=0.0), "Y": cell(s=1.0)}
    gates = {"A": PASS_ALL, "B": PASS_ALL, "D": {**PASS_ALL, "SP-3": "MISSING"}, "X": FAIL_ONE, "Y": FAIL_ONE}

    def select(E, c, config):
        return NONE_ROBUST if "D" in E and c["A"]["s"] == 1.0 else label("A")

    got = M.classify_gap(label("A"), gates, cells, {"STAB": CFG["STAB"]}, select_fn=select, bound_fn=NOT_PROVED)
    assert got["s5_class"] == "DECISION_CRITICAL"
    assert {("D", "SP-3"), ("A", "s")} <= set(got["unknowns"])


def test_ce6_no_recursion_and_budget(monkeypatch):
    calls = []
    real_classify = M.classify_gap

    def forbidden(*a, **k):
        raise AssertionError("select_core must not call classify_gap")

    monkeypatch.setattr(M, "classify_gap", forbidden)

    def counting(E, c, config):
        calls.append(1)
        return M.select_core(E, c, config)

    def build(n_missing):
        cells = {f"c{i}": cell(r=i / 20, p=i / 20, s=None if i < n_missing else 0.5, b=i / 20) for i in range(max(n_missing, 2))}
        cells |= {"X": cell(s=0.0), "Y": cell(s=1.0)}
        gates = {m: (FAIL_ONE if m in ("X", "Y") else PASS_ALL) for m in cells}
        return cells, gates

    cells, gates = build(6)
    got = real_classify(NONE_ROBUST, gates, cells, CFG, select_fn=counting, bound_fn=NOT_PROVED)
    assert len(calls) == 64 == got["search"]["n_evaluated"]
    calls.clear()
    cells, gates = build(13)
    got = real_classify(NONE_ROBUST, gates, cells, CFG, select_fn=counting, bound_fn=NOT_PROVED)
    assert calls == [] and got["search"]["status"] == "SEARCH_SKIPPED_BUDGET" and got["s5_class"] == "UNDETERMINED"
    cells = {f"c{i}": cell(0.5, 0.5, 0.5, 0.5) for i in range(11)}
    gates = {m: {**PASS_ALL, "SP-3": "MISSING"} for m in cells}
    got = real_classify(NONE_ROBUST, gates, cells, CFG, select_fn=lambda E, c, cfg: NONE_ROBUST)
    assert got["proof"]["status"] == "PROOF_SKIPPED_BUDGET"


def test_consistency_guard():
    cells = {"A": cell(s=None), "B": cell(s=0.5), "X": cell(s=0.0), "Y": cell(s=1.0)}
    gates = {"A": PASS_ALL, "B": PASS_ALL, "X": FAIL_ONE, "Y": FAIL_ONE}
    proved = lambda *a: {"status": "PROVED", "label": label("A"), "combos": []}
    with pytest.raises(RuntimeError):
        M.classify_gap(label("A"), gates, cells, {"STAB": CFG["STAB"]}, select_fn=lambda *a: label("B"), bound_fn=proved)


def test_missing_ci_never_opens_05b():
    cells = {"A": cell(1, 1, 0.1, 1), "B": cell(0, 0, 0.2, 0)}
    gates = {"A": PASS_ALL, "B": PASS_ALL}
    got = M.classify_gap(label("A"), gates, cells, CFG)
    assert got["s5_class"] == "NO_GAP" and got["followup_cells"] == [] and got["unknowns"] == []


# ------------------------------------------------------------------ reviewer counterexamples (Codex Plan Review Round 1, real select_core)
def test_rce1_interior_value_blocks_spm():
    base = {"A": cell(1, 1, 0.06, 1), "B": cell(0.6, 0.6, 0.04, 0.6), "C": cell(0, 0, None, 0)}
    E = ["A", "B", "C"]

    def run(s_c):
        cells = {**base, "C": cell(0, 0, s_c, 0)}
        info = M.evaluate_mcda(E, cells, CFG)
        sep = info["structures"]["SEPARATE"]["freq"]["A"]
        mer = info["structures"]["MERGED_RANK_BUS"]["freq"]["A"]
        return M.select_core(E, cells, CFG), sep, mer

    assert run(None) == (label("A"), Fraction(1), Fraction(1))
    assert run(0.0) == (label("A"), Fraction(1485, 1771), Fraction(165, 231))
    got = run(0.10)
    assert got[0] == label("A") and round(float(got[1]) * 100, 2) == 87.58 and round(float(got[2]) * 100, 2) == 76.19
    assert run(0.05) == (NONE_ROBUST, Fraction(1091, 1771), Fraction(111, 231))
    cells = {**base, "X": cell(s=0.0), "Y": cell(s=0.10)}
    gates = {"A": PASS_ALL, "B": PASS_ALL, "C": PASS_ALL, "X": FAIL_ONE, "Y": FAIL_ONE}
    L0 = M.select_core(E, cells, CFG)
    got = M.classify_gap(L0, gates, cells, CFG)
    assert got["search"]["n_evaluated"] == 2 and got["search"]["counterexamples"] == []
    assert got["proof"]["status"] == "NOT_PROVED"
    assert got["s5_class"] == "UNDETERMINED" != "NOT_DECISION_CRITICAL"
    assert M.final_prototype_label(L0, got["s5_class"]) == ("NONE", "UNDETERMINED_EVIDENCE_GAP") and L0 == label("A")


def test_rce2_joint_missing_families():
    # benefit vector (A; B; C) = (4; 6; x): STAB is lower-is-better so it is stored raw as 10 - benefit.
    def cells_for(x_stab, x_bus):
        return {"A": cell(1, 1, 6, 4), "B": cell(0.65, 0.65, 4, 6),
                "C": cell(0, 0, None if x_stab is None else 10 - x_stab, x_bus)}

    E = ["A", "B", "C"]
    for x in (0, 10):
        assert M.select_core(E, cells_for(x, None), CFG) == label("A")
        assert M.select_core(E, cells_for(None, x), CFG) == label("A")
    for pair in ((0, 0), (0, 10), (10, 0)):
        assert M.select_core(E, cells_for(*pair), CFG) == label("A")
    info = M.evaluate_mcda(E, cells_for(10, 10), CFG)
    assert abs(info["reference"]["scores"]["A"] - info["reference"]["scores"]["C"]) <= 1e-12
    assert M.select_core(E, cells_for(10, 10), CFG) == NONE_ROBUST
    cells = {**cells_for(None, None), "X": cell(s=0, b=0), "Y": cell(s=10, b=10)}
    gates = {"A": PASS_ALL, "B": PASS_ALL, "C": PASS_ALL, "X": FAIL_ONE, "Y": FAIL_ONE}
    L0 = M.select_core(E, cells, CFG)
    got = M.classify_gap(L0, gates, cells, CFG)
    assert L0 == label("A") and got["search"]["n_evaluated"] == 4
    assert [c["assignment"] for c in got["search"]["counterexamples"]] == [{("C", "s"): 0, ("C", "b"): 10}]
    assert got["s5_class"] == "DECISION_CRITICAL"
    assert set(got["unknowns"]) == {("C", "s"), ("C", "b")} == set(got["followup_cells"])


def test_rce3_joint_missing_gates():
    cells = {"A": cell(1, 1, 0.01, 1), "B": cell(0.5, 0.5, 0.02, 0.5), "D": cell(2, 2, 0.0, 2)}

    def gates_for(g1, g3):
        return {"A": PASS_ALL, "B": PASS_ALL, "D": {**PASS_ALL, "SP-1": g1, "SP-3": g3}}

    for combo in (("PASS", "MISSING"), ("MISSING", "PASS"), ("FAIL", "PASS"), ("PASS", "FAIL")):
        E = M.eligible(gates_for(*combo))
        assert E == ["A", "B"] and M.select_core(E, cells, CFG) == label("A")
    E = M.eligible(gates_for("PASS", "PASS"))
    assert E == ["A", "B", "D"] and M.select_core(E, cells, CFG) == label("D")
    got = M.classify_gap(label("A"), gates_for("MISSING", "MISSING"), cells, CFG)
    assert got["search"]["n_evaluated"] == 4
    assert [c["assignment"] for c in got["search"]["counterexamples"]] == [{("D", "SP-1"): "PASS", ("D", "SP-3"): "PASS"}]
    assert got["s5_class"] == "DECISION_CRITICAL" and set(got["unknowns"]) == {("D", "SP-1"), ("D", "SP-3")}


# ------------------------------------------------------------------ self-contained invariance
def test_invariance_harness():
    base = {"A": cell(1, 1, 0.1, 1), "B": cell(0, 0, 0.2, 0), "C": cell(1, 1, 0.1, 1), "D": cell(0.5, 0.5, 0.15, 0.5)}

    def make(buggy):
        def run(order, alias):
            cells = {alias.get(m, m): base[m] for m in order}
            E = list(cells)
            lab = M.select_core(E, cells, CFG)
            if buggy:
                lab = (max(E, key=lambda m: cells[m]["r"]), "FIRST_OF_TIE")
            rows = [{"model_id": m, "r": cells[m]["r"], "peers": "|".join(x for x in E if x != m)} for m in E]
            return {"labels": {"SPM": list(lab)}, "tables": {"t": rows}}

        return run

    good = M.check_invariance(make(False), list(base), seed=20261210)
    assert good["pass"], good["variants"]
    assert {v["variant"] for v in good["variants"]} == {"V1_PERMUTED", "V2_PERMUTED_ALIASED"}
    assert not M.check_invariance(make(True), list(base), seed=20261210)["pass"]


# ------------------------------------------------------------------ Review Round 1 remediation (B1, M1, M2)
@pytest.mark.parametrize("bad", [[], (), "validation", "train_stop", [""], ["   "], ["train_stop", ""], [None], [1], 5, {"train_stop"}])
def test_fit_split_fail_closed(bad):
    assert M.probability_validity(GOOD_ROW, NAIVE, bad)["status"] == "MISSING"


@pytest.mark.parametrize("split", ["VALIDATION", " validation ", "Train_Stop|Validation"])
def test_fit_split_validation_detected_despite_case_and_whitespace(split):
    assert M.probability_validity(GOOD_ROW, NAIVE, [split])["status"] == "FAIL"


@pytest.mark.parametrize("raw, want", [(" VALIDATION", ["validation"]), ("\tVALIDATION", ["validation"]), ("TRAIN_STOP\n(x)", ["train_stop"]),
                                       ("   ", None), ("", None), (None, None), (7, None), (["train_stop"], None)])
def test_read_fit_split_whitespace_and_type(raw, want):
    assert M.read_fit_split("sr11_7_platt", {"I24": {"fit_dataset": raw}})["value"] == want


def _runner():
    path = Path(__file__).resolve().parents[2] / "scripts" / "experiments" / "run_task05_model_selection.py"
    spec = importlib.util.spec_from_file_location("t05_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic(R, stab_bus_for=("v5_platt",)):
    """All registered ids with made-up numbers. `stab_bus_for`: the models that have STAB and BUS data."""
    ids = R.CANDIDATES + R.REFERENCES
    d1 = {m: {"model_id": m, "V": "VERIFIED", "L": "L2", "P": "SUSPECTED" if m in ("B", "B_R") else "CONFIRMED", "Lớp PIT": "G1", "Ghi chú": ""}
          for m in ids}
    prob = {m: {k: str(v) for k, v in GOOD_ROW.items()} for m in ids}
    prob["naive"] = {k: str(v) for k, v in NAIVE.items()}
    eq_columns = ["bad_rate_approved", "capture_decline_review", "utility_per_case_base"] + [
        f"utility_per_case_lgd{a}_m{b}" for a in ("0.30", "0.60") for b in ("0.02", "0.10")]
    return {
        "d1": d1, "d3": {}, "prob": prob,
        "ranking": {m: {"roc_auc": str(0.7 + i / 1000), "ap": str(0.1 + i / 1000)} for i, m in enumerate(ids)},
        "ci_boot": [{"model": "B", "metric": "ece", "ci_valid": "True", "ci_low": "0.001", "ci_high": "0.002"}],
        "pairs": [{"pair": "S2", "a": "B_R", "b": "B", "metric": "delta_auc", "status": "EVALUATED", "ci_valid": "", "delta": "0.001",
                   "se_helper_6dp": "0.0004", "helper_precision_ok": "True", "ci_low": "0.0002", "ci_high": "0.0018"}],
        "mode_r_boot": [{"model_id": "B", "metric": n, "delta_vs_v5_platt": "0", "ci_low": "-0.001", "ci_high": "0.001"} for n in M.MODE_R_METRIC.values()],
        "psi": {m: 0.005 for m in stab_bus_for}, "gap": {m: 0.006 for m in stab_bus_for},
        "pdp": {m: 0.03 for m in stab_bus_for}, "eq": {m: {c: "0.02" for c in eq_columns} for m in stab_bus_for},
        "weekly": {}, "features": {}, "serving_features": [], "monotone": {}, "unresolved": [],
        "fit_sources": {"I25": {"fit_dataset": "TRAIN_STOP"}, "I26": {"fit_dataset": "TRAIN_STOP"}}, "fit_specs": dict(M.FIT_SPLIT_SPECS),
        "registry": {m: {"serving": m == "v5_platt", "single_booster": False, "if3": False, "batch_parity": False, "treeshap": "NOT_AVAILABLE"}
                     for m in R.CANDIDATES},
        "tokens": {t[0]: {"status": "NOT_FOUND", "line": None, "line_sha256": None} for t in R.TOKENS},
        "tabm_seed": [], "v5_seed": [{"split": "validation", "metric": "roc_auc", "min": "0.7", "max": "0.7"}],
        "seed_actions": [{"seed": "ALL_tiers", "n_not_unanimous": "0"}],
    }


def _section_rows(text, start, end):
    body = text.split(start, 1)[1].split(end, 1)[0]
    return [[c.strip() for c in line.split("|")[1:-1]] for line in body.split("\n") if line.startswith("| `")]


def test_missing_criteria_use_metric_level_v():
    """B1: a missing cell carries the level of its metric source (plan §5.6), not the level of the model row."""
    R = _runner()
    data = _synthetic(R)
    result = R.run_pipeline(data, list(R.CANDIDATES), {})
    levels = {r["criterion"]: r["V"] for r in result["tables"]["missing_criteria"] if r["model_id"] == "B"}
    want = {"psi": "REPORTED", "max_abs_gap_month": "VERIFIED", "mode_p_utility": "REPORTED", "test_auc_context": "—", "batch_parity": "REPORTED"}
    assert {k: levels[k] for k in want} == want
    rows = [r for r in _section_rows(R.report(data, result, "1. x", None, None), "## 8. Tiêu chí thiếu dữ liệu", "## 9.") if r[0] == "`B`"]
    for criterion, level in want.items():
        assert [r[3] for r in rows if f"{criterion} (" in r[2]] == [level], criterion


def test_runner_handles_family_without_any_data():
    """M1: no candidate has STAB or BUS data."""
    R = _runner()
    data = _synthetic(R, stab_bus_for=())
    result = R.run_pipeline(data, list(R.CANDIDATES), {})
    leaders = result["labels"]["BEST_EMPIRICAL_MODEL"]["family_leaders"]
    assert leaders["STAB"]["leaders"] == "" and leaders["BUS"]["coverage"] == "0/13"
    assert "| STAB | psi | 0/13 | không có | — |" in R.report(data, result, "1. x", None, None)


def test_runner_handles_no_scored_family(monkeypatch):
    """M1: two eligible candidates and not one family with complete data: no crash, no MCDA, no selection."""
    R = _runner()
    data = _synthetic(R)
    monkeypatch.setattr(R, "metric_value", lambda d, model, metric: None)
    result = R.run_pipeline(data, list(R.CANDIDATES), {})
    assert result["extra"]["E_SP"] == ["B", "B_R"]
    assert result["tables"]["mcda_reference"] == [] == result["tables"]["mcda_sensitivity"]
    assert result["labels"]["SELECTED_PROTOTYPE_MODEL"]["value"] == "NONE"
    assert result["labels"]["BEST_EMPIRICAL_MODEL"]["value"] == "NONE"
    assert "không họ tiêu chí nào đủ dữ liệu" in R.report(data, result, "1. x", None, None)
